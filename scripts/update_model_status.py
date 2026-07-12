"""Change a model's lifecycle status — with evidence, or not at all.

Statuses: experimental / candidate / promoted / rejected / archived.
The status lives in the append-only event log (models/<name>.events.jsonl);
model artifacts are never modified. Evidence (a gate report, an offline eval,
a written rationale) is content-addressed into models/evidence/ and the event
references its hash. ``promoted`` requires a confirmation-phase unified-gate
report whose decision is ``promoted``.

Usage:
    python scripts/update_model_status.py --model teacher_lucario \
        --status experimental --evidence outputs/research/it5_online/gate_report.json \
        --note "Lucario-specialist prototype; interim aggregate +27pts, gate rejected (underpowered strata)"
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

from research.records.model_records import STATUSES, ModelRecords


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="artifact name (models/<name>.policy.json)")
    parser.add_argument("--status", required=True, choices=STATUSES)
    parser.add_argument("--evidence", type=Path, nargs="+", required=True)
    parser.add_argument("--note", default="")
    parser.add_argument("--models-dir", type=Path, default=ROOT / "models")
    args = parser.parse_args()

    if not (args.models_dir / f"{args.model}.policy.json").exists():
        raise SystemExit(f"no artifact models/{args.model}.policy.json")

    records = ModelRecords(args.models_dir)
    digests = []
    gate_decisions = []
    for evidence_path in args.evidence:
        payload = json.loads(evidence_path.read_text(encoding="utf-8"))
        kind = "gate_report" if "decision" in payload and "phase" in payload else "report"
        digests.append(records.store_evidence(payload, kind=kind))
        if kind == "gate_report":
            gate_decisions.append((payload.get("phase"), payload.get("decision")))

    if args.status == "promoted":
        if ("confirmation", "promoted") not in gate_decisions:
            raise SystemExit(
                "status 'promoted' requires a confirmation-phase unified-gate report "
                "with decision 'promoted' among the evidence"
            )

    event = records.append_event(
        args.model,
        kind="status_change",
        status=args.status,
        evidence_sha256s=tuple(digests),
        note=args.note,
    )
    summary = records.regenerate_summary(args.model)
    print(f"status: {args.model} -> {args.status}")
    print(f"evidence: {', '.join(d[:12] for d in digests)}")
    print(f"event at {event['at']}; summary regenerated: {summary}")


if __name__ == "__main__":
    main()
