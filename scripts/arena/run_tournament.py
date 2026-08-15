"""Run a round-robin arena tournament between registered policies.

Fresh runs build and persist a manifest, execute every job across worker
processes, and write ``report.json`` + ``report.md``.  ``--resume`` reloads
the stored manifest (scheduling flags are rejected — the manifest is the
schedule) and executes only the jobs without a terminal recorded attempt.

Examples:
  PYTHONPATH=src:. .venv/bin/python scripts/arena/run_tournament.py \
    --preset non_strategic_v1 --games-per-pairing 96 --workers 7 \
    --out outputs/arena/stage1

  PYTHONPATH=src:. .venv/bin/python scripts/arena/run_tournament.py \
    --policies first random generic --games-per-pairing 6 --workers 2 \
    --out outputs/arena/smoke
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
from pokemon_tcg_ai.arena.reports import build_report, render_markdown
from pokemon_tcg_ai.arena.results import (
    load_result_rows,
    next_attempt_indices,
    read_manifest,
    write_manifest,
)
from pokemon_tcg_ai.arena.schedule import (
    ArenaPolicy,
    ArenaValidationError,
    build_round_robin_manifest,
    pending_jobs,
)
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck, validate_deck
from pokemon_tcg_ai.policies import RUNNABLE_POLICIES
from pokemon_tcg_ai.policies.registry import POLICY_REGISTRY

# The Stage-1 participant pool, pinned explicitly: the 14 stable non-
# strategic registry policies.  Deliberately NOT derived from the live
# registry — policies under active development (strategic,
# strategic_search, and any newly registered keys) must be added here by
# hand once they are stable, so registry churn never silently changes
# tournament composition.
NON_STRATEGIC_V1 = (
    "abomasnow",
    "alakazam",
    "archaludon",
    "crustle",
    "dragapult",
    "first",
    "garchomp",
    "generic",
    "iono",
    "kiyotah_dragapult",
    "kiyotah_lucario",
    "library_out",
    "lucario",
    "random",
)

# Policies whose registry entry has no default deck need an explicit one.
DEFAULT_FALLBACK_DECKS = {
    "first": "configs/decks/mega_lucario_ex.csv",
    "random": "configs/decks/mega_lucario_ex.csv",
    "generic": "configs/decks/dragapult_ex.csv",
    "strategic": "configs/decks/mega_lucario_ex.csv",
    "strategic_search": "configs/decks/mega_lucario_ex.csv",
}

PRESETS = {"non_strategic_v1": NON_STRATEGIC_V1}


def resolve_participants(
    policy_keys: list[str],
    *,
    fallback_decks: dict[str, str],
    card_db_path: str,
) -> tuple[ArenaPolicy, ...]:
    cards = load_card_db(card_db_path)
    participants = []
    for key in policy_keys:
        registration = POLICY_REGISTRY.get(key)
        if registration is None:
            raise ArenaValidationError(f"unknown policy {key!r}")
        deck_path = fallback_decks.get(key) or registration.default_deck
        if deck_path is None:
            raise ArenaValidationError(
                f"policy {key!r} has no default deck; pass "
                f"--fallback-deck {key}=<path>"
            )
        deck = load_deck(str(_REPO_ROOT / deck_path))
        issues = validate_deck(deck, cards)
        if issues:
            raise ArenaValidationError(
                f"deck for {key!r} failed validation: {issues}"
            )
        participants.append(
            ArenaPolicy(
                policy_key=key,
                deck_path=deck_path,
                deck_card_ids=tuple(deck),
            )
        )
    return tuple(participants)


def generate_reports(out_dir: Path) -> dict:
    manifest = read_manifest(out_dir)
    rows = load_result_rows(out_dir, manifest)
    report = build_report(manifest, rows)
    (out_dir / "report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "report.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    return report


def _parse_fallback_decks(raw_items: list[str]) -> dict[str, str]:
    fallbacks = dict(DEFAULT_FALLBACK_DECKS)
    for item in raw_items:
        key, separator, path = item.partition("=")
        if not separator or not key or not path:
            raise ArenaValidationError(
                f"--fallback-deck expects key=path, got {item!r}"
            )
        fallbacks[key] = path
    return fallbacks


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--preset", choices=sorted(PRESETS))
    group.add_argument(
        "--policies",
        nargs="+",
        metavar="KEY",
        help=f"policy registry keys ({', '.join(sorted(RUNNABLE_POLICIES))})",
    )
    parser.add_argument("--games-per-pairing", type=int, default=6)
    parser.add_argument(
        "--deck-plan",
        choices=("default", "default_plus_swap"),
        default="default",
    )
    parser.add_argument(
        "--no-mirrors",
        action="store_true",
        help="skip same-policy mirror pairings",
    )
    parser.add_argument(
        "--fallback-deck",
        action="append",
        default=[],
        metavar="KEY=PATH",
        help="deck for policies without a registry default",
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--workers", type=int, default=7)
    parser.add_argument("--episode-steps", type=int, default=10_000)
    parser.add_argument("--match-timeout", type=float, default=120.0)
    parser.add_argument("--max-attempts", type=int, default=2)
    parser.add_argument(
        "--max-matches",
        type=int,
        default=None,
        help="run only the first N pending jobs (smoke/partial runs)",
    )
    parser.add_argument(
        "--card-db", default="data/EN_Card_Data.csv"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--tournament-id", default=None)
    args = parser.parse_args(argv)

    out_dir = Path(args.out)
    schedule_flags_used = bool(
        args.preset or args.policies
    )
    if args.resume:
        if schedule_flags_used:
            parser.error(
                "--resume uses the stored manifest; do not pass "
                "--preset/--policies"
            )
        manifest = read_manifest(out_dir)
        rows = load_result_rows(out_dir, manifest)
        jobs = pending_jobs(manifest, rows)
        attempt_indices = next_attempt_indices(rows)
        print(
            f"resuming {manifest.tournament_id}: "
            f"{len(jobs)} of {len(manifest.jobs)} jobs pending"
        )
    else:
        if out_dir.exists() and any(out_dir.glob("results-*.jsonl")):
            parser.error(
                f"{out_dir} already has results; use --resume or a new "
                "--out directory"
            )
        policy_keys = list(
            PRESETS[args.preset] if args.preset else (args.policies or ())
        )
        if len(policy_keys) < 2:
            parser.error("need --preset or at least two --policies")
        participants = resolve_participants(
            policy_keys,
            fallback_decks=_parse_fallback_decks(args.fallback_deck),
            card_db_path=args.card_db,
        )
        manifest = build_round_robin_manifest(
            policies=participants,
            games_per_pairing=args.games_per_pairing,
            include_mirrors=not args.no_mirrors,
            deck_plan=args.deck_plan,
            base_seed=args.seed,
            episode_step_limit=args.episode_steps,
            tournament_id=args.tournament_id or out_dir.name,
        )
        write_manifest(manifest, out_dir)
        jobs = manifest.jobs
        attempt_indices = {}
        print(
            f"tournament {manifest.tournament_id}: "
            f"{len(manifest.policies)} policies, {len(jobs)} matches, "
            f"manifest {manifest.fingerprint[:12]}…"
        )

    if args.max_matches is not None:
        jobs = jobs[: args.max_matches]

    deck_paths = {
        policy.deck_path: str(_REPO_ROOT / policy.deck_path)
        for policy in manifest.policies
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
                f"  {done}/{total} matches "
                f"({rate:.2f}/s, ~{remaining / 60:.0f}m left)",
                flush=True,
            )

    summary = run_jobs(
        jobs,
        out_dir=out_dir,
        manifest_fingerprint=manifest.fingerprint,
        card_db_path=args.card_db,
        deck_paths=deck_paths,
        workers=args.workers,
        match_timeout_seconds=args.match_timeout,
        max_attempts=args.max_attempts,
        progress=progress,
        initial_attempt_indices={
            job.job_id: attempt_indices[job.job_id]
            for job in jobs
            if job.job_id in attempt_indices
        },
    )
    print(
        f"executed {len(summary.results)} attempts in "
        f"{summary.elapsed_seconds:.0f}s | legal {summary.legal_completions}"
        f" | illegal {summary.illegal_completions}"
        f" | failures {summary.terminal_failures}"
        f" | rebuilds {summary.pool_rebuilds}"
    )

    report = generate_reports(out_dir)
    health = report["health"]
    print(
        f"report written to {out_dir}/report.md — "
        f"{health['legal_completions']}/{health['scheduled_jobs']} legal"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
