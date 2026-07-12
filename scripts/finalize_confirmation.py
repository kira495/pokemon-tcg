"""Finalize a confirmation attempt from two completed arms (Step 7.4–7.5).

The two arms (fresh frozen-v1 baseline and frozen candidate) ran
concurrently as independent schedule executions; this script applies the
SAME authoritative code path run_research_loop uses inline — compat
enforcement (_load_baseline), unified_gate at the confirmation phase, and
the ledger writers — against the completed run directories.

Every verdict lands in confirmation_attempts.jsonl (authoritative);
promoted verdicts additionally materialize into promotions.jsonl.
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

from research.analysis.promotion import PHASE_CONFIRMATION, unified_gate
from research.records.frozen_config import load_frozen_config
from research.stores.trace_store import write_json

from scripts.run_research_loop import (
    _ledger_confirmation_attempt,
    _load_baseline,
    _read_games,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate-run", type=Path, required=True)
    parser.add_argument("--baseline-run", type=Path, required=True)
    parser.add_argument("--calibration-report", type=Path, required=True)
    parser.add_argument("--prereg", type=Path, required=True)
    parser.add_argument("--bundle", type=Path, required=True)
    args = parser.parse_args()

    prereg = load_frozen_config(args.prereg)
    bundle = load_frozen_config(args.bundle)
    manifest = json.loads((args.candidate_run / "manifest.json").read_text(encoding="utf-8"))
    metrics = json.loads((args.candidate_run / "metrics.json").read_text(encoding="utf-8"))
    calibration = json.loads(args.calibration_report.read_text(encoding="utf-8"))

    baseline_games, compat = _load_baseline(args.baseline_run, manifest, PHASE_CONFIRMATION)
    candidate_games = _read_games(args.candidate_run)

    gate = unified_gate(
        metrics,
        candidate_games,
        baseline_games,
        phase=PHASE_CONFIRMATION,
        calibration=calibration,
        noninferiority_margin=float(prereg["noninferiority_margin"]),
        compat=compat,
    )
    write_json(args.candidate_run / "gate_result.json", gate)

    # The candidate-bundle provenance rides in the experiment config slot the
    # ledger writer reads (populated for confirmation attempts).
    manifest.setdefault("experiment_config", {})["candidate_bundle"] = {
        "holdout_ledger_ref": bundle["holdout_ledger_ref"],
        "intended_context_prereg_sha256": bundle["candidate_config_hash"],
        "fingerprint_schema_version": bundle["fingerprint_schema_version"],
        "primary_opponent_set_hash": bundle["primary_opponent_set_hash"],
        "candidate_bundle_hash": bundle["content_hash"],
        "prereg_hash": prereg["content_hash"],
    }
    _ledger_confirmation_attempt(manifest, gate, calibration, args.baseline_run)

    print(json.dumps({k: gate[k] for k in ("decision", "reason", "gate_logic_version", "phase")}, indent=2))
    if "iut" in gate:
        aggregate = gate["iut"]["aggregate"]
        print(f"aggregate delta: {aggregate['delta']:.4f} CI95 {[round(x, 4) for x in aggregate['ci95']]}")
        for stratum in gate["iut"]["strata"]:
            print(
                f"  {stratum['name']}: candidate {stratum['candidate']} "
                f"baseline {stratum['baseline']} noninferior={stratum['noninferior']}"
            )
    print(f"CONFIRMATION VERDICT: {gate['decision'].upper()} ({gate.get('reason')})")


if __name__ == "__main__":
    main()
