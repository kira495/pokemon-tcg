"""Iteration-1 gate report: v1 (legacy CABT-index ties) vs v1-stable-ties.

Reads two eval runs' games.jsonl + trace-v2 files and reports:
* clean-win rates with Wilson CIs per run,
* the Newcombe CI for the win-rate difference (stable - legacy),
* tie-group-size telemetry (how often, and how wide, score ties are),
* fallback and error counts.

Usage:
    python scripts/report_tie_experiment.py outputs/evals/it1_gate_v1_cabt \
        outputs/evals/it1_gate_v1_stable [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research.analysis.stats import newcombe_diff_ci, wilson_interval
from research.stores.game_store import read_games
from research.stores.trace_v2 import read_decisions


def run_stats(run_dir: Path) -> dict:
    games = list(read_games(run_dir / "games.jsonl"))
    outcomes = Counter(game["winner"] for game in games)
    clean_wins = outcomes.get("p0", 0)
    clean_games = outcomes.get("p0", 0) + outcomes.get("p1", 0) + outcomes.get("draw", 0)

    tie_sizes: Counter[int] = Counter()
    decision_count = 0
    for trace_path in sorted(run_dir.glob("battle_*/p0_trace_v2.jsonl.gz")):
        for decision in read_decisions(trace_path):
            decision_count += 1
            tie_sizes[int(decision["selection"]["sampler"]["tie_group_size"])] += 1

    tied = sum(count for size, count in tie_sizes.items() if size > 1)
    low, high = wilson_interval(clean_wins, clean_games) if clean_games else (0.0, 1.0)
    return {
        "run": run_dir.name,
        "games": len(games),
        "outcomes": dict(sorted(outcomes.items())),
        "clean_wins": clean_wins,
        "clean_games": clean_games,
        "clean_win_rate": clean_wins / clean_games if clean_games else None,
        "clean_win_rate_ci95": [low, high],
        "decisions": decision_count,
        "tie_group_histogram": {str(k): v for k, v in sorted(tie_sizes.items())},
        "tied_decision_fraction": tied / decision_count if decision_count else None,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("legacy_run", type=Path)
    parser.add_argument("stable_run", type=Path)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    legacy = run_stats(args.legacy_run)
    stable = run_stats(args.stable_run)
    delta, low, high = newcombe_diff_ci(
        stable["clean_wins"], stable["clean_games"],
        legacy["clean_wins"], legacy["clean_games"],
    )
    report = {
        "legacy": legacy,
        "stable": stable,
        "stable_minus_legacy": {"delta": delta, "ci95": [low, high]},
        "interpretation": (
            "tie mode changed strength beyond noise"
            if low > 0 or high < 0
            else "no detectable strength change from tie mode (CI spans 0)"
        ),
    }
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
