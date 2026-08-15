"""Prepare, run, resume, and analyze the frozen heuristic discovery plan.

The default plan schedules 1,004 strategic-heuristic games and explicitly
excludes search.  ``--prepare-only`` validates every deck and freezes the
execution manifest without starting CABT.  Runs are append-only and resumable.

Examples:
  PYTHONPATH=src:. .venv/bin/python scripts/arena/run_heuristic_discovery.py \
    --prepare-only --out outputs/heuristic/discovery-v1

  PYTHONPATH=src:. .venv/bin/python scripts/arena/run_heuristic_discovery.py \
    --resume --workers 7 --out outputs/heuristic/discovery-v1
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.arena.executor import run_jobs
from pokemon_tcg_ai.arena.results import (
    load_result_rows,
    next_attempt_indices,
    select_job_results,
)
from pokemon_tcg_ai.arena.schedule import pending_jobs
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck, validate_deck
from pokemon_tcg_ai.heuristic_discovery import (
    HeuristicDiscoveryError,
    build_discovery_execution,
    build_discovery_report,
    build_review_queue,
    load_discovery_traces,
    load_heuristic_discovery_plan,
    read_discovery_execution,
    render_discovery_markdown,
    write_discovery_execution,
)


DEFAULT_PLAN = "configs/evaluation/heuristic_discovery_v1.json"


def _repo_path(raw: str | Path) -> Path:
    path = Path(raw)
    return path if path.is_absolute() else _REPO_ROOT / path


def _resolve_decks(plan: object, card_db_path: str) -> dict[str, tuple[int, ...]]:
    cards = load_card_db(_repo_path(card_db_path))
    paths = {
        path
        for job in plan.jobs
        for path in (job.candidate_deck, job.reference_deck)
    }
    decks: dict[str, tuple[int, ...]] = {}
    for path in sorted(paths):
        deck = tuple(load_deck(_repo_path(path)))
        issues = validate_deck(deck, cards)
        if issues:
            raise HeuristicDiscoveryError(
                f"deck {path!r} failed validation: {'; '.join(issues)}"
            )
        decks[path] = deck
    return decks


def _write_reports(out_dir: Path, execution: object) -> dict:
    rows = load_result_rows(out_dir, execution)
    selected = select_job_results(rows)
    traces = load_discovery_traces(out_dir, execution, selected)
    report = build_discovery_report(execution, selected, traces)
    review_queue = build_review_queue(execution, selected)
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        render_discovery_markdown(report), encoding="utf-8"
    )
    (out_dir / "review_queue.json").write_text(
        json.dumps(review_queue, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--plan", default=DEFAULT_PLAN)
    parser.add_argument("--out", required=True)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--episode-steps", type=int, default=10_000)
    parser.add_argument("--match-timeout", type=float, default=300.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument("--max-matches", type=int, default=None)
    parser.add_argument("--card-db", default="data/EN_Card_Data.csv")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument(
        "--retry-terminal-failures",
        action="store_true",
        help=(
            "with --resume, reschedule recorded terminal attempts that never "
            "played; increase --max-attempts above their next attempt index"
        ),
    )
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--report-only", action="store_true")
    args = parser.parse_args(argv)

    if args.workers < 0:
        parser.error("--workers must be non-negative")
    if args.episode_steps < 1:
        parser.error("--episode-steps must be positive")
    if args.max_matches is not None and args.max_matches < 1:
        parser.error("--max-matches must be positive")
    if args.prepare_only and (args.resume or args.report_only):
        parser.error("--prepare-only cannot be combined with resume/report-only")
    if args.report_only and not args.resume:
        parser.error("--report-only requires --resume")
    if args.retry_terminal_failures and not args.resume:
        parser.error("--retry-terminal-failures requires --resume")

    out_dir = Path(args.out)
    if args.resume:
        execution = read_discovery_execution(out_dir)
        if execution.card_db_path != args.card_db:
            parser.error(
                "--card-db differs from the frozen execution manifest: "
                f"{execution.card_db_path}"
            )
        rows = load_result_rows(out_dir, execution)
        jobs = pending_jobs(execution, rows)
        attempt_indices = next_attempt_indices(rows)
        if args.retry_terminal_failures:
            selected = select_job_results(rows)
            retry_ids = {
                job_id
                for job_id, row in selected.items()
                if row.get("terminal_attempt")
                and not row.get("statuses")
                and not row.get("legal_completion")
            }
            scheduled_ids = {job.job_id for job in jobs}
            jobs = (
                *jobs,
                *(
                    job
                    for job in execution.jobs
                    if job.job_id in retry_ids
                    and job.job_id not in scheduled_ids
                ),
            )
        print(
            f"resuming {execution.evaluation_id}: "
            f"{len(jobs)} of {len(execution.jobs)} games pending"
        )
    else:
        if (out_dir / "manifest.json").exists():
            parser.error(f"{out_dir} is already prepared; use --resume")
        plan = load_heuristic_discovery_plan(_repo_path(args.plan))
        decks = _resolve_decks(plan, args.card_db)
        execution = build_discovery_execution(
            plan,
            deck_card_ids=decks,
            card_db_path=args.card_db,
            episode_step_limit=args.episode_steps,
        )
        write_discovery_execution(execution, out_dir)
        jobs = execution.jobs
        attempt_indices = {}
        print(
            f"prepared {execution.evaluation_id}: {len(jobs)} games, "
            f"{len(execution.deck_paths)} decks, "
            f"manifest {execution.fingerprint[:12]}…"
        )

    if args.prepare_only:
        return 0
    if args.report_only:
        report = _write_reports(out_dir, execution)
        print(
            f"report refreshed: {report['health']['legal_completions']}/"
            f"{report['health']['scheduled_games']} legal"
        )
        return 0
    if args.max_matches is not None:
        jobs = jobs[: args.max_matches]

    deck_paths = {
        path: str(_repo_path(path)) for path in execution.deck_paths
    }
    started = time.perf_counter()
    last_print = [0.0]

    def progress(done: int, total: int, _result: dict) -> None:
        now = time.perf_counter()
        if done == total or now - last_print[0] > 15.0:
            last_print[0] = now
            rate = done / (now - started) if now > started else 0.0
            remaining = (total - done) / rate if rate else float("inf")
            print(
                f"  {done}/{total} games "
                f"({rate:.2f}/s, ~{remaining / 60:.0f}m left)",
                flush=True,
            )

    summary = run_jobs(
        jobs,
        out_dir=out_dir,
        manifest_fingerprint=execution.fingerprint,
        card_db_path=str(_repo_path(execution.card_db_path)),
        deck_paths=deck_paths,
        workers=args.workers,
        match_timeout_seconds=args.match_timeout,
        max_attempts=args.max_attempts,
        progress=progress,
        capture_heuristic_traces=True,
        initial_attempt_indices={
            job.job_id: attempt_indices[job.job_id]
            for job in jobs
            if job.job_id in attempt_indices
        },
    )
    print(
        f"executed {len(summary.results)} attempts in "
        f"{summary.elapsed_seconds:.0f}s | legal {summary.legal_completions} "
        f"| illegal {summary.illegal_completions} "
        f"| failures {summary.terminal_failures} "
        f"| rebuilds {summary.pool_rebuilds}"
    )
    report = _write_reports(out_dir, execution)
    health = report["health"]
    print(
        f"report written to {out_dir}/report.md — "
        f"{health['legal_completions']}/{health['scheduled_games']} legal"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
