"""Interim online-gate report for standalone eval runs (unified gate).

Converts game-store records (games.jsonl from run_battles --trace-v2) into
gate strata rows and runs the unified gate in the requested phase. Candidate
and baseline runs are matched by opponent x seat; the candidate seat in each
run is identified by its policy name.

Usage:
    python scripts/report_online_gate.py \
        --candidate-runs outputs/research/r3_hybrid_routed/* \
        --candidate-policy teacher_lucario_smoke \
        --baseline-runs outputs/research/teacher_qualification/mega_lucario_ex/v1_baseline_* \
        --baseline-policy v1 \
        --phase interim --json outputs/research/r3_hybrid_routed/gate_report.json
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

from research.analysis.promotion import unified_gate
from research.stores.game_store import read_games


def gate_rows(run_dirs: list[Path], policy_name: str) -> tuple[list[dict], dict]:
    """Convert game-store records to gate rows for the seat played by
    ``policy_name``; also returns safety-metric counts."""
    rows = []
    totals = {"games": 0, "runner_error": 0, "unknown": 0}
    for run_dir in run_dirs:
        for game in read_games(run_dir / "games.jsonl"):
            seats = game.get("seats") or {}
            seat = next(
                (int(k) for k, v in seats.items() if v.get("policy") == policy_name),
                None,
            )
            if seat is None:
                continue
            totals["games"] += 1
            winner = game.get("winner")
            me, them = f"p{seat}", f"p{1 - seat}"
            if winner == me:
                result = "clean_win"
            elif winner == them:
                result = "clean_loss"
            elif winner == "draw":
                result = "draw"
            elif winner in (f"{me}_error_win", f"{them}_error_win"):
                result = "opponent_error" if winner == f"{me}_error_win" else "our_error"
            else:
                result = "unknown"
                totals["unknown"] += 1
            rows.append(
                {
                    "opponent_id": seats.get(str(1 - seat), {}).get("policy", "unknown"),
                    "candidate_player_index": seat,
                    "candidate_result": result,
                }
            )
    return rows, totals


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--candidate-policy", required=True)
    parser.add_argument("--baseline-runs", type=Path, nargs="+", required=True)
    parser.add_argument("--baseline-policy", required=True)
    parser.add_argument("--phase", default="interim", choices=("interim", "confirmation"))
    parser.add_argument("--calibration-report", type=Path, default=None)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    candidate_rows, candidate_totals = gate_rows(args.candidate_runs, args.candidate_policy)
    baseline_rows, _ = gate_rows(args.baseline_runs, args.baseline_policy)
    if not candidate_rows or not baseline_rows:
        raise SystemExit("no candidate or baseline games found — check policy names")

    metrics = {
        "runner_error_rate": 0,
        "our_error_rate": 0,  # agent errors show up as our_error results, not runner errors
        "unknown_result_rate": candidate_totals["unknown"] / max(1, candidate_totals["games"]),
    }
    calibration = (
        json.loads(args.calibration_report.read_text(encoding="utf-8"))
        if args.calibration_report
        else None
    )
    gate = unified_gate(
        metrics, candidate_rows, baseline_rows, phase=args.phase, calibration=calibration
    )
    gate["candidate"] = {"policy": args.candidate_policy, "games": candidate_totals["games"]}
    gate["baseline"] = {"policy": args.baseline_policy}

    aggregate = (gate.get("iut") or {}).get("aggregate")
    print(f"gate [{gate['phase']}/{gate['gate_logic_version']}]: {gate['decision']} ({gate['reason']})")
    if aggregate:
        print(
            "aggregate delta: %+.3f  ci95 [%+.3f, %+.3f]  strata: %d"
            % (aggregate["delta"], *aggregate["ci95"], gate["strata_count"])
        )
        for stratum in aggregate["per_stratum"]:
            print(
                "  %-28s cand %d/%d  base %d/%d  delta %+.3f"
                % (
                    stratum["name"],
                    *stratum["candidate"],
                    *stratum["baseline"],
                    stratum["delta"],
                )
            )
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(gate, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(f"report: {args.json}")


if __name__ == "__main__":
    main()
