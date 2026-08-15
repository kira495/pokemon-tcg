"""Executor behavior: inline mode, spawn workers, crashes, timeouts."""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from pokemon_tcg_ai.arena.executor import (
    HEURISTIC_TRACE_ENVELOPE_VERSION,
    _persist_heuristic_traces,
    resolve_env_factory,
    run_jobs,
)
from pokemon_tcg_ai.arena.results import load_result_rows
from pokemon_tcg_ai.arena.schedule import ArenaValidationError, pending_jobs
from tests.arena.support import small_manifest

CARD_DB = "data/EN_Card_Data.csv"


def _deck_paths(manifest, tmp_path: Path) -> dict[str, str]:
    # Materialize each synthetic deck as a real deck file so worker
    # validation loads it; card ids must exist in the real card database.
    from pokemon_tcg_ai.card_db import load_card_db

    cards = load_card_db(CARD_DB)
    known = sorted(cards)
    paths: dict[str, str] = {}
    for index, policy in enumerate(manifest.policies):
        path = tmp_path / f"deck-{index}.csv"
        # 15 distinct known ids x4 copies = a structurally valid 60 list.
        chosen = known[index * 15 : index * 15 + 15]
        path.write_text(
            "\n".join(str(card) for card in chosen for _ in range(4)) + "\n"
        )
        paths[policy.deck_path] = str(path)
    return paths


def test_resolve_env_factory_validates_reference() -> None:
    factory = resolve_env_factory("tests.arena.fake_env:make")
    assert callable(factory)
    assert resolve_env_factory(None) is None
    with pytest.raises(ArenaValidationError):
        resolve_env_factory("not-a-reference")


def test_trace_persistence_separates_full_records_from_result(
    tmp_path: Path,
) -> None:
    path = tmp_path / "traces-inline.jsonl"
    result = {
        "_heuristic_trace_records_by_role": {
            "a": (
                json.dumps({"trace_fingerprint": "fingerprint-a"}),
            ),
            "b": (),
        }
    }

    _persist_heuristic_traces(
        result,
        path=path,
        manifest_fingerprint="manifest",
        job_id="job",
        attempt_index=2,
    )

    assert "_heuristic_trace_records_by_role" not in result
    assert result["heuristic_trace_counts"] == {"a": 1, "b": 0}
    assert result["heuristic_trace_fingerprints"] == {
        "a": ["fingerprint-a"],
        "b": [],
    }
    envelope = json.loads(path.read_text(encoding="utf-8"))
    assert envelope["envelope_version"] == HEURISTIC_TRACE_ENVELOPE_VERSION
    assert envelope["job_id"] == "job"
    assert envelope["attempt_index"] == 2
    assert envelope["decision_index"] == 0
    assert envelope["trace"]["trace_fingerprint"] == "fingerprint-a"


def test_trace_persistence_writes_streamable_gzip_members(
    tmp_path: Path,
) -> None:
    path = tmp_path / "traces-inline.jsonl.gz"
    for fingerprint in ("first", "second"):
        result = {
            "_heuristic_trace_records_by_role": {
                "a": (json.dumps({"trace_fingerprint": fingerprint}),)
            }
        }
        _persist_heuristic_traces(
            result,
            path=path,
            manifest_fingerprint="manifest",
            job_id=f"job-{fingerprint}",
            attempt_index=0,
        )

    with gzip.open(path, "rt", encoding="utf-8") as handle:
        envelopes = [json.loads(line) for line in handle]
    assert [row["trace"]["trace_fingerprint"] for row in envelopes] == [
        "first",
        "second",
    ]


def test_inline_mode_records_and_resumes(tmp_path: Path) -> None:
    from tests.arena.fake_env import make

    manifest = small_manifest(games_per_pairing=4)
    summary = run_jobs(
        manifest.jobs,
        out_dir=tmp_path,
        manifest_fingerprint=manifest.fingerprint,
        card_db_path=CARD_DB,
        deck_paths=_deck_paths(manifest, tmp_path),
        workers=0,
        env_factory=make,
    )
    assert summary.legal_completions == len(manifest.jobs)
    rows = load_result_rows(tmp_path, manifest)
    assert len(rows) == len(manifest.jobs)
    assert pending_jobs(manifest, rows) == ()
    # The fake environment always awards seat 0 the win.
    for row in rows:
        seat_a = row["job"]["policy_a_seat"]
        assert row["outcome_a"] == ("win" if seat_a == 0 else "loss")


def test_inline_mode_honors_resumed_attempt_index(tmp_path: Path) -> None:
    from tests.arena.fake_env import make

    manifest = small_manifest(games_per_pairing=2)
    job = manifest.jobs[0]
    run_jobs(
        (job,),
        out_dir=tmp_path,
        manifest_fingerprint=manifest.fingerprint,
        card_db_path=CARD_DB,
        deck_paths=_deck_paths(manifest, tmp_path),
        workers=0,
        env_factory=make,
        max_attempts=2,
        initial_attempt_indices={job.job_id: 1},
    )

    rows = load_result_rows(tmp_path, manifest)
    assert len(rows) == 1
    assert rows[0]["attempt_index"] == 1


def test_worker_pool_executes_with_env_factory_ref(tmp_path: Path) -> None:
    manifest = small_manifest(games_per_pairing=8)
    summary = run_jobs(
        manifest.jobs,
        out_dir=tmp_path,
        manifest_fingerprint=manifest.fingerprint,
        card_db_path=CARD_DB,
        deck_paths=_deck_paths(manifest, tmp_path),
        workers=2,
        env_factory_ref="tests.arena.fake_env:make",
        match_timeout_seconds=120.0,
    )
    assert summary.legal_completions == len(manifest.jobs)
    assert summary.pool_rebuilds == 0
    rows = load_result_rows(tmp_path, manifest)
    assert pending_jobs(manifest, rows) == ()
    worker_files = list(tmp_path.glob("results-*.jsonl"))
    assert worker_files, "workers must append their own result files"


def test_worker_pool_rejects_live_callable() -> None:
    manifest = small_manifest()
    with pytest.raises(ArenaValidationError):
        run_jobs(
            manifest.jobs,
            out_dir=Path("unused"),
            manifest_fingerprint=manifest.fingerprint,
            card_db_path=CARD_DB,
            deck_paths={},
            workers=2,
            env_factory=lambda: None,
        )


def test_crashing_factory_exhausts_attempts_and_records(
    tmp_path: Path,
) -> None:
    manifest = small_manifest(games_per_pairing=2)
    progress: list[tuple[int, int]] = []
    summary = run_jobs(
        manifest.jobs,
        out_dir=tmp_path,
        manifest_fingerprint=manifest.fingerprint,
        card_db_path=CARD_DB,
        deck_paths=_deck_paths(manifest, tmp_path),
        workers=2,
        env_factory_ref="tests.arena.fake_env:make_flaky",
        match_timeout_seconds=60.0,
        max_attempts=2,
        progress=lambda done, total, _result: progress.append((done, total)),
    )
    assert summary.terminal_failures == len(manifest.jobs)
    assert summary.retried_attempts == len(manifest.jobs)
    rows = load_result_rows(tmp_path, manifest)
    # Two attempts recorded per job, all synthesized failure rows.
    assert len(rows) == 2 * len(manifest.jobs)
    assert pending_jobs(manifest, rows) == ()
    assert all(
        row["completion_issues"] == ["environment_exception"]
        for row in rows
    )
    assert progress[-1] == (len(manifest.jobs), len(manifest.jobs))
    assert all(done <= total for done, total in progress)


def test_watchdog_times_out_hung_matches(tmp_path: Path) -> None:
    manifest = small_manifest(games_per_pairing=2)
    summary = run_jobs(
        manifest.jobs,
        out_dir=tmp_path,
        manifest_fingerprint=manifest.fingerprint,
        card_db_path=CARD_DB,
        deck_paths=_deck_paths(manifest, tmp_path),
        workers=2,
        env_factory_ref="tests.arena.fake_env:make_slow",
        match_timeout_seconds=3.0,
        max_attempts=1,
    )
    assert summary.terminal_failures == len(manifest.jobs)
    assert summary.pool_rebuilds >= 1
    rows = load_result_rows(tmp_path, manifest)
    assert pending_jobs(manifest, rows) == ()
    assert all(
        row["completion_issues"] == ["worker_timeout"] for row in rows
    )
