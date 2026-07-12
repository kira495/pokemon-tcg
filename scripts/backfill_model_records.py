"""One-time backfill of experiment records for pre-R2 artifacts (Amendment A7).

Creates evidence blobs, append-only event logs, and regenerable summaries for
every committed policy artifact. Where original gitignored inputs can no
longer be hashed, the record says so explicitly instead of guessing.

Classification (complete inventory, Amendment A7):
* teacher_lucario — experimental Lucario-specialist prototype (positive
  interim aggregate signal; unified gate did NOT promote).
* everything else — archived (pipeline diagnostics, ablation studies,
  learning-curve checkpoints).
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research.records.model_records import ModelRecords
from research.records.provenance import file_sha256


CLASSIFICATION = {
    "distill_v1": (
        "archived",
        "pipeline diagnostic: first v1 distillation (93.95% val top-set agreement)",
    ),
    "distill_v1_hi": (
        "archived",
        "pipeline diagnostic: v1 distillation, 1200 epochs / l2=1e-6 (96.9% val "
        "top-set agreement — distillation gate PASSED); superseded as a playing "
        "candidate by teacher-trained models",
    ),
    "teacher_lucario": (
        "experimental",
        "Lucario-specialist prototype trained by imitating mega_lucario_ex. "
        "Interim online run vs frozen v1 (lucario deck, dev opponents): aggregate "
        "+27.4pts CI [+4.7,+50.1] — a positive interim signal ONLY; the unified "
        "gate did not promote (per-stratum non-inferiority failed on thin "
        "abomasnow strata). Under routing-eligibility config v1, NO context is "
        "eligible (main val agreement 60.7%). Not a champion; not promoted.",
    ),
    "teacher_lucario_ablate": (
        "archived",
        "ablation study: HEURISTIC features removed (agreement 71.4% -> 59.5%)",
    ),
    "teacher_lucario_ow0": (
        "archived",
        "ablation study: outcome-weighted labels, loser weight 0 (heuristic "
        "reweighting — biased at any scale; labeled ablation per D.2)",
    ),
    "teacher_lucario_ow03": (
        "archived",
        "ablation study: outcome-weighted labels, loser weight 0.3",
    ),
    "curve/distill_v1_g25": (
        "archived",
        "learning-curve checkpoint (25-game budget). CAVEAT: budget admits whole "
        "runs in file order, not random game samples — composition-biased",
    ),
    "curve/distill_v1_g50": ("archived", "learning-curve checkpoint (50 games; same sampler caveat)"),
    "curve/distill_v1_g100": ("archived", "learning-curve checkpoint (100 games; same sampler caveat)"),
}

# Reports that still exist locally and belong on specific records.
EVIDENCE_SOURCES = {
    "distill_v1": [("outputs/research/offline_eval_distill_v1.json", "offline_eval")],
    "teacher_lucario": [
        ("outputs/research/it5_online/gate_report.json", "gate_report_legacy_iut"),
        ("outputs/research/it5_online/gate_calibration.json", "gate_calibration_legacy"),
        (
            "outputs/research/teacher_qualification/mega_lucario_ex/qualification_report.json",
            "teacher_qualification",
        ),
    ],
}


def main() -> None:
    models_dir = ROOT / "models"
    records = ModelRecords(models_dir)

    for name, (status, note) in CLASSIFICATION.items():
        artifact = models_dir / f"{name}.policy.json"
        if not artifact.exists():
            print(f"SKIP {name}: artifact missing")
            continue
        if records.read_events(name):
            print(f"SKIP {name}: events already exist")
            continue

        digests = []
        provenance_note = {
            "artifact_sha256": file_sha256(artifact),
            "backfilled": True,
            "training_meta": json.loads(artifact.read_text())["training"],
            "caveat": (
                "backfilled record: the training dataset lives in gitignored "
                "outputs/ and its shards may no longer be re-hashable; the "
                "artifact's embedded training metadata is the source of truth "
                "for how it was produced"
            ),
        }
        digests.append(records.store_evidence(provenance_note, kind="backfill_provenance"))
        for rel_path, kind in EVIDENCE_SOURCES.get(name, []):
            path = ROOT / rel_path
            if path.exists():
                payload = json.loads(path.read_text(encoding="utf-8"))
                digests.append(records.store_evidence(payload, kind=kind))
            else:
                missing = {"missing_report": rel_path, "reason": "not present at backfill time"}
                digests.append(records.store_evidence(missing, kind=f"{kind}_missing"))

        records.append_event(
            name, kind="backfill", status=status, evidence_sha256s=tuple(digests), note=note
        )
        records.regenerate_summary(name)
        print(f"{name}: status={status} evidence={len(digests)}")


if __name__ == "__main__":
    main()
