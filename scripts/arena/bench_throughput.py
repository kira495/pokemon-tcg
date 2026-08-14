"""Measure matches/second for policy pairs to size tournament runs.

Runs each requested pair for a fixed number of games at each worker count
through the real arena executor (so this doubles as an integration smoke),
then projects wall-clock for a Stage-1 style tournament.

Example:
  PYTHONPATH=src:. .venv/bin/python scripts/arena/bench_throughput.py \
    --pair first random --pair generic lucario --pair dragapult crustle \
    --games 8 --workers 1 --workers 4 --workers 7
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import tempfile
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.arena.executor import run_jobs
from pokemon_tcg_ai.arena.schedule import build_round_robin_manifest
from scripts.arena.run_tournament import resolve_participants

STAGE1_MATCH_ESTIMATE = 10_080  # 91 pairings + 14 mirrors, 96 games each


def bench_pair(
    pair: tuple[str, str],
    *,
    games: int,
    workers: int,
    card_db_path: str,
    episode_steps: int,
) -> dict:
    participants = resolve_participants(
        list(dict.fromkeys(pair)),
        fallback_decks={},
        card_db_path=card_db_path,
    )
    manifest = build_round_robin_manifest(
        policies=participants,
        games_per_pairing=games,
        include_mirrors=len(set(pair)) == 1,
        deck_plan="default",
        base_seed=1,
        episode_step_limit=episode_steps,
        tournament_id=f"bench-{pair[0]}-{pair[1]}",
    )
    with tempfile.TemporaryDirectory(prefix="arena-bench-") as tmp:
        summary = run_jobs(
            manifest.jobs,
            out_dir=Path(tmp),
            manifest_fingerprint=manifest.fingerprint,
            card_db_path=card_db_path,
            deck_paths={
                policy.deck_path: str(_REPO_ROOT / policy.deck_path)
                for policy in manifest.policies
            },
            workers=workers,
            match_timeout_seconds=300.0,
        )
    match_seconds = [
        row["elapsed_seconds"]
        for row in summary.results
        if row.get("elapsed_seconds") is not None
    ]
    steps = [
        row["step_count"] for row in summary.results if row.get("statuses")
    ]
    matches_per_second = (
        len(summary.results) / summary.elapsed_seconds
        if summary.elapsed_seconds
        else None
    )
    return {
        "pair": list(pair),
        "workers": workers,
        "games": len(summary.results),
        "legal_completions": summary.legal_completions,
        "wall_seconds": summary.elapsed_seconds,
        "matches_per_second": matches_per_second,
        "match_seconds_p50": (
            statistics.median(match_seconds) if match_seconds else None
        ),
        "match_seconds_max": max(match_seconds) if match_seconds else None,
        "step_count_p50": statistics.median(steps) if steps else None,
        "projected_stage1_hours": (
            STAGE1_MATCH_ESTIMATE / matches_per_second / 3600
            if matches_per_second
            else None
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--pair",
        nargs=2,
        action="append",
        required=True,
        metavar=("POLICY_A", "POLICY_B"),
    )
    parser.add_argument("--games", type=int, default=8)
    parser.add_argument(
        "--workers", type=int, action="append", default=None
    )
    parser.add_argument("--episode-steps", type=int, default=10_000)
    parser.add_argument("--card-db", default="data/EN_Card_Data.csv")
    parser.add_argument(
        "--out", default="outputs/arena/bench/bench.json"
    )
    args = parser.parse_args(argv)
    worker_counts = args.workers or [1, 4, 7]

    results = []
    for pair in args.pair:
        for workers in worker_counts:
            record = bench_pair(
                (pair[0], pair[1]),
                games=args.games,
                workers=workers,
                card_db_path=args.card_db,
                episode_steps=args.episode_steps,
            )
            results.append(record)
            mps = record["matches_per_second"]
            projected = record["projected_stage1_hours"]
            print(
                f"{pair[0]} vs {pair[1]} @ {workers} workers: "
                f"{record['games']} games in "
                f"{record['wall_seconds']:.1f}s "
                f"({'—' if mps is None else f'{mps:.2f}'}/s, "
                f"stage1 ≈ "
                f"{'—' if projected is None else f'{projected:.1f}'}h)",
                flush=True,
            )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(
        json.dumps({"benchmarks": results}, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
