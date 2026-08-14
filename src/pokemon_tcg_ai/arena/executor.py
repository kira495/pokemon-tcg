"""Multiprocessing match executor with crash isolation and a watchdog.

Design constraints (verified against ``search/native.py`` and the engine
build): the CABT native library is process-global, so isolation is achieved
with *processes*, never threads, and the ``spawn`` start method avoids
fork-inheriting native state.  Each worker loads the card database, link
index, and decks once, then plays matches serially, appending every result
to its own ``results-<pid>.jsonl`` (a crash loses at most the in-flight
match).  A hung native call cannot be interrupted in-worker, so the parent
watchdog terminates and rebuilds the whole pool on timeout.
"""

from __future__ import annotations

import importlib
import json
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

from .game import ARENA_RESULT_VERSION, play_game
from .harness import WORKER_TIMEOUT_ISSUE
from .results import append_result_row
from .schedule import ArenaValidationError, MatchJob

_POOL_REBUILD_JOIN_SECONDS = 30.0

# Per-process state installed by _worker_init (spawn re-imports this module
# in every worker, so plain module globals are process-local).
_WORKER_STATE: dict[str, Any] = {}


def resolve_env_factory(ref: str | None) -> Callable[..., Any] | None:
    """Resolve a ``"package.module:callable"`` reference, or None."""

    if ref is None:
        return None
    module_name, separator, attribute = ref.partition(":")
    if not separator or not module_name or not attribute:
        raise ArenaValidationError(
            f"env factory reference {ref!r} must look like 'pkg.mod:name'"
        )
    module = importlib.import_module(module_name)
    return getattr(module, attribute)


def _worker_init(
    card_db_path: str,
    deck_paths: Mapping[str, str],
    env_factory_ref: str | None,
    out_dir: str,
    manifest_fingerprint: str,
) -> None:
    import os

    from pokemon_tcg_ai.card_db import load_card_db
    from pokemon_tcg_ai.decks import load_deck, validate_deck
    from pokemon_tcg_ai.links import build_definition_link_index

    cards = load_card_db(card_db_path)
    decks: dict[str, tuple[int, ...]] = {}
    for label, path in deck_paths.items():
        deck = load_deck(path)
        issues = validate_deck(deck, cards)
        if issues:
            raise ArenaValidationError(
                f"deck {label!r} failed validation: {issues}"
            )
        decks[label] = tuple(deck)
    _WORKER_STATE.update(
        {
            "cards": cards,
            "definition_index": build_definition_link_index(cards),
            "decks": decks,
            "env_factory": resolve_env_factory(env_factory_ref),
            "results_path": (
                Path(out_dir) / f"results-{os.getpid()}.jsonl"
            ),
            "manifest_fingerprint": manifest_fingerprint,
            "worker_id": os.getpid(),
        }
    )


def _execute_job(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Play one job inside a worker process and persist its result row."""

    job = MatchJob.from_data(payload["job"])
    result = play_game(
        job,
        cards=_WORKER_STATE["cards"],
        definition_index=_WORKER_STATE["definition_index"],
        decks=_WORKER_STATE["decks"],
        env_factory=_WORKER_STATE["env_factory"],
        manifest_fingerprint=_WORKER_STATE["manifest_fingerprint"],
    )
    result["attempt_index"] = payload["attempt_index"]
    result["worker_id"] = _WORKER_STATE["worker_id"]
    # Any returned result is terminal: the match ran and was recorded.
    # Only non-returning attempts (timeout, crash) are retried, so retry
    # policy can never bias completed-game statistics.
    result["terminal_attempt"] = True
    append_result_row(_WORKER_STATE["results_path"], result)
    return result


def _failure_row(
    job: MatchJob,
    *,
    manifest_fingerprint: str,
    attempt_index: int,
    terminal: bool,
    issue: str,
    error: Mapping[str, str] | None,
) -> dict[str, Any]:
    """Synthesize a parent-owned row for an attempt that produced nothing."""

    return {
        "result_version": ARENA_RESULT_VERSION,
        "manifest_fingerprint": manifest_fingerprint,
        "job_id": job.job_id,
        "job": job.to_data(),
        "attempt_index": attempt_index,
        "worker_id": None,
        "terminal_attempt": terminal,
        "statuses": [],
        "rewards": [],
        "rewards_are_valid": False,
        "outcome_a": None,
        "step_count": 0,
        "episode_step_limit": job.episode_step_limit,
        "episode_limit_reached": False,
        "elapsed_seconds": None,
        "legal_completion": False,
        "completion_issues": [issue],
        "environment_exception": dict(error) if error else None,
        "telemetry_a": None,
        "telemetry_b": None,
    }


@dataclass
class ExecutionSummary:
    total_jobs: int
    legal_completions: int = 0
    illegal_completions: int = 0
    terminal_failures: int = 0
    retried_attempts: int = 0
    pool_rebuilds: int = 0
    elapsed_seconds: float = 0.0
    results: list[dict[str, Any]] = field(default_factory=list)


@dataclass
class _Pending:
    job: MatchJob
    attempt_index: int
    submitted_at: float
    handle: Any


def run_jobs(
    jobs: Sequence[MatchJob],
    *,
    out_dir: Path,
    manifest_fingerprint: str,
    card_db_path: str,
    deck_paths: Mapping[str, str],
    workers: int,
    match_timeout_seconds: float = 120.0,
    max_attempts: int = 2,
    env_factory_ref: str | None = None,
    env_factory: Callable[..., Any] | None = None,
    mp_context: str = "spawn",
    progress: Callable[[int, int, Mapping[str, Any]], None] | None = None,
) -> ExecutionSummary:
    """Execute ``jobs``, appending rows under ``out_dir``; resumable.

    ``workers=0`` runs inline in this process (test/debug mode) and accepts
    a real ``env_factory`` callable.  Worker processes only accept the
    picklable ``env_factory_ref`` dotted reference.
    """

    if max_attempts < 1:
        raise ArenaValidationError("max_attempts must be at least one")
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    summary = ExecutionSummary(total_jobs=len(jobs))
    started = time.perf_counter()

    def record(result: Mapping[str, Any]) -> None:
        summary.results.append(dict(result))
        if result.get("legal_completion"):
            summary.legal_completions += 1
        elif result.get("terminal_attempt"):
            if result.get("statuses"):
                summary.illegal_completions += 1
            else:
                summary.terminal_failures += 1
        if progress is not None:
            done = len(summary.results)
            progress(done, summary.total_jobs, result)

    if workers == 0:
        _run_inline(
            jobs,
            out_path=out_path,
            manifest_fingerprint=manifest_fingerprint,
            card_db_path=card_db_path,
            deck_paths=deck_paths,
            env_factory=(
                env_factory
                if env_factory is not None
                else resolve_env_factory(env_factory_ref)
            ),
            record=record,
        )
        summary.elapsed_seconds = time.perf_counter() - started
        return summary
    if env_factory is not None:
        raise ArenaValidationError(
            "worker processes need env_factory_ref, not a live callable"
        )

    context = get_context(mp_context)
    initargs = (
        card_db_path,
        dict(deck_paths),
        env_factory_ref,
        str(out_path),
        manifest_fingerprint,
    )

    def make_pool() -> Any:
        return context.Pool(
            processes=workers,
            initializer=_worker_init,
            initargs=initargs,
        )

    pool = make_pool()
    queue: list[tuple[MatchJob, int]] = [(job, 0) for job in jobs]
    in_flight: list[_Pending] = []
    try:
        while queue or in_flight:
            while queue and len(in_flight) < workers:
                job, attempt_index = queue.pop(0)
                payload = {
                    "job": job.to_data(),
                    "attempt_index": attempt_index,
                }
                in_flight.append(
                    _Pending(
                        job=job,
                        attempt_index=attempt_index,
                        submitted_at=time.perf_counter(),
                        handle=pool.apply_async(_execute_job, (payload,)),
                    )
                )

            time.sleep(0.02)
            now = time.perf_counter()
            still_running: list[_Pending] = []
            timed_out: list[_Pending] = []
            for pending in in_flight:
                if pending.handle.ready():
                    try:
                        record(pending.handle.get())
                    except Exception as exc:
                        _handle_failed_attempt(
                            pending,
                            queue=queue,
                            summary=summary,
                            record=record,
                            out_path=out_path,
                            manifest_fingerprint=manifest_fingerprint,
                            max_attempts=max_attempts,
                            issue="environment_exception",
                            error={
                                "type": type(exc).__name__,
                                "message": str(exc),
                            },
                        )
                elif (
                    now - pending.submitted_at > match_timeout_seconds
                ):
                    timed_out.append(pending)
                else:
                    still_running.append(pending)

            if timed_out:
                # A hung native call cannot be interrupted in-worker; kill
                # the whole pool and restart. In-flight (non-timed-out)
                # matches are lost mid-run and retried like timeouts, but
                # without consuming one of their attempts unfairly: they
                # are requeued at the same attempt index.
                pool.terminate()
                pool.join()
                summary.pool_rebuilds += 1
                for pending in timed_out:
                    _handle_failed_attempt(
                        pending,
                        queue=queue,
                        summary=summary,
                        record=record,
                        out_path=out_path,
                        manifest_fingerprint=manifest_fingerprint,
                        max_attempts=max_attempts,
                        issue=WORKER_TIMEOUT_ISSUE,
                        error=None,
                    )
                for pending in still_running:
                    queue.append((pending.job, pending.attempt_index))
                in_flight = []
                pool = make_pool()
            else:
                in_flight = still_running
    finally:
        pool.terminate()
        pool.join()

    summary.elapsed_seconds = time.perf_counter() - started
    return summary


def _handle_failed_attempt(
    pending: _Pending,
    *,
    queue: list[tuple[MatchJob, int]],
    summary: ExecutionSummary,
    record: Callable[[Mapping[str, Any]], None],
    out_path: Path,
    manifest_fingerprint: str,
    max_attempts: int,
    issue: str,
    error: Mapping[str, str] | None,
) -> None:
    terminal = pending.attempt_index + 1 >= max_attempts
    row = _failure_row(
        pending.job,
        manifest_fingerprint=manifest_fingerprint,
        attempt_index=pending.attempt_index,
        terminal=terminal,
        issue=issue,
        error=error,
    )
    append_result_row(out_path / "results-parent.jsonl", row)
    record(row)
    if not terminal:
        summary.retried_attempts += 1
        queue.append((pending.job, pending.attempt_index + 1))


def _run_inline(
    jobs: Sequence[MatchJob],
    *,
    out_path: Path,
    manifest_fingerprint: str,
    card_db_path: str,
    deck_paths: Mapping[str, str],
    env_factory: Callable[..., Any] | None,
    record: Callable[[Mapping[str, Any]], None],
) -> None:
    from pokemon_tcg_ai.card_db import load_card_db
    from pokemon_tcg_ai.decks import load_deck, validate_deck
    from pokemon_tcg_ai.links import build_definition_link_index

    cards = load_card_db(card_db_path)
    decks: dict[str, tuple[int, ...]] = {}
    for label, path in deck_paths.items():
        deck = load_deck(path)
        issues = validate_deck(deck, cards)
        if issues:
            raise ArenaValidationError(
                f"deck {label!r} failed validation: {issues}"
            )
        decks[label] = tuple(deck)
    definition_index = build_definition_link_index(cards)
    results_path = out_path / "results-inline.jsonl"
    for job in jobs:
        result = play_game(
            job,
            cards=cards,
            definition_index=definition_index,
            decks=decks,
            env_factory=env_factory,
            manifest_fingerprint=manifest_fingerprint,
        )
        result["attempt_index"] = 0
        result["worker_id"] = "inline"
        result["terminal_attempt"] = True
        append_result_row(results_path, result)
        record(result)


__all__ = [
    "ExecutionSummary",
    "resolve_env_factory",
    "run_jobs",
]
