"""Dev-tier interim strength probe gate (outcome_weighted_stage_v2).

Compares a probe arm (direct run_battles batches) against a recorded
baseline arm with the authoritative unified_gate at the INTERIM phase —
verdicts continue_positive_signal / inconclusive / futility_stop; an interim
look can NEVER promote. Dev tier: no compat enforcement, no ledger entry —
the stage prereg's decision rule consumes the verdict.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research.analysis.failure_taxonomy import (
    CATEGORY_CANDIDATE_AGENT_ERROR,
    classify_game,
    load_games_from_run,
)
from research.analysis.promotion import PHASE_INTERIM, unified_gate


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--probe-run", type=Path, action="append", required=True)
    parser.add_argument("--probe-agent", required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    probe_games = []
    for run in args.probe_run:
        probe_games.extend(load_games_from_run(run, candidate_agent=args.probe_agent))
    baseline_games = load_games_from_run(args.baseline_run)

    candidate_errors = sum(
        1 for g in probe_games
        if classify_game(g)["category"] == CATEGORY_CANDIDATE_AGENT_ERROR
    )
    metrics = {"our_error_rate": candidate_errors / len(probe_games) if probe_games else 0}
    gate = unified_gate(metrics, probe_games, baseline_games, phase=PHASE_INTERIM)

    print(json.dumps({k: gate[k] for k in ("decision", "reason", "gate_logic_version")}, indent=2))
    if "iut" in gate:
        aggregate = gate["iut"]["aggregate"]
        print(f"aggregate delta: {aggregate['delta']:.4f} CI95 {[round(x, 4) for x in aggregate['ci95']]}")
        for stratum in gate["iut"]["strata"]:
            print(
                f"  {stratum['name']}: probe {stratum['candidate']} "
                f"baseline {stratum['baseline']}"
            )
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"INTERIM VERDICT: {gate['decision'].upper()} ({gate.get('reason')})")


if __name__ == "__main__":
    main()
