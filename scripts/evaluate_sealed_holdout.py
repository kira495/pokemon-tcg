"""Consume a sealed holdout EXACTLY ONCE for the G3 admission verdict.

Ledger discipline (ADR-0013 §7–8, enforced by research/records/ledger.py):

1. ``require_holdout_available`` — the holdout id must be globally unused
   and the candidate artifact hash must never have consumed any holdout;
2. an fsynced ``started`` event precedes ANY holdout data access — a crash
   or failure after this point burns the holdout permanently;
3. the frozen G3 runs (stratified game-cluster bootstrap, preregistered
   weights, seed derived from (holdout_id, artifact_hash));
4. EVERY intended context must pass (CI-low >= floor, valid replicates >=
   95%) — dropping failing contexts after inspection is prohibited;
5. a ``completed`` event records the verdict and report hash either way.

On a PASS, generate the deploy manifest next (Step 6.5); on a FAIL, the
holdout becomes disclosed development evidence and a revised candidate
(new artifact hash) requires a fresh fingerprint-disjoint holdout.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.policies import load_policy_artifact
from pokemon_tcg_ai.policies.deploy import file_sha256

from research.analysis.imitation_bootstrap import (
    decision_agreements,
    derive_seed,
    game_cluster_agreement,
)
from research.datasets.fingerprint import read_split_rows
from research.records.frozen_config import load_frozen_config
from research.records.ledger import (
    record_holdout_event,
    require_holdout_available,
)
from research.records.model_records import ModelRecords


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sealed-manifest", type=Path, required=True)
    parser.add_argument("--candidate", type=Path, required=True, help="Frozen candidate config.")
    parser.add_argument(
        "--eligibility",
        type=Path,
        default=ROOT / "research/configs/routing_eligibility/v2.json",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    sealed = load_frozen_config(args.sealed_manifest)
    candidate = load_frozen_config(args.candidate)
    eligibility = load_frozen_config(args.eligibility)
    g3 = eligibility["g3_imitation_admission"]

    artifact_path = ROOT / candidate["candidate_artifact"]
    actual_sha = file_sha256(artifact_path)
    if actual_sha != candidate["candidate_artifact_sha256"]:
        raise SystemExit(
            f"candidate artifact hash mismatch: frozen "
            f"{candidate['candidate_artifact_sha256'][:12]}…, actual {actual_sha[:12]}…"
        )
    holdout_id = sealed["id"]
    intended = list(candidate["intended_routed_contexts"])
    weights = g3["stratum_weights"]

    # 1-2. Reuse rules, then the fsynced point of no return.
    require_holdout_available(holdout_id, actual_sha)
    record_holdout_event(
        holdout_id,
        "started",
        {
            "at": datetime.now().isoformat(timespec="seconds"),
            "candidate_artifact_hash": actual_sha,
            "candidate_config_hash": candidate["content_hash"],
            "sealed_manifest_hash": sealed["content_hash"],
            "intended_contexts": intended,
        },
    )

    # 3. Holdout data access begins only now.
    designations = sealed["designations"]

    def designation_for(game_id: str):
        for key, spec in designations.items():
            if key in game_id:
                return spec
        return None

    dataset = Path(sealed["dataset"])
    rows = []
    for split in ("train", "val", "test"):
        for row in read_split_rows(dataset, split):
            if row["behavior"]["policy"] != "mega_lucario_ex":
                continue
            spec = designation_for(row["game_id"])
            if spec is None or int(row["seat"]) != int(spec["designated_seat"]):
                continue
            rows.append((row, spec["stratum"]))

    artifact = load_policy_artifact(artifact_path)
    stratum_by_id = {id(row): stratum for row, stratum in rows}
    records = decision_agreements(
        [row for row, _ in rows], artifact, stratum_of=lambda r: stratum_by_id[id(r)]
    )
    report = game_cluster_agreement(
        records,
        intended,
        stratum_weights=weights,
        n_replicates=max(2000, int(g3["min_valid_replicates"])),
        seed=derive_seed(holdout_id, actual_sha),
        min_valid_fraction=float(g3["min_valid_replicate_fraction"]),
        percentiles=tuple(g3["interval_percentiles"]),
    )

    # 4. Every intended context must pass; no post-hoc dropping.
    floor = float(g3["min_agreement_ci_low"])
    verdicts = {}
    for context in intended:
        entry = report["per_context"][context]
        passed = (
            entry["status"] == "ok"
            and entry["ci"] is not None
            and entry["ci"][0] >= floor
        )
        verdicts[context] = {
            "point": entry["point"],
            "ci": entry["ci"],
            "valid_replicate_fraction": entry["valid_replicate_fraction"],
            "decisions": entry["decisions"],
            "unique_games": entry["unique_games"],
            "status": entry["status"],
            "passed": passed,
        }
    overall_pass = all(v["passed"] for v in verdicts.values())

    result = {
        "gate": "g3_imitation_admission",
        "holdout_id": holdout_id,
        "sealed_manifest_hash": sealed["content_hash"],
        "candidate_artifact_hash": actual_sha,
        "candidate_config_hash": candidate["content_hash"],
        "eligibility_config_hash": eligibility["content_hash"],
        "floor_ci_low": floor,
        "seed": report["seed"],
        "strata_games": report["strata"],
        "intended_contexts": intended,
        "per_context": verdicts,
        "verdict": "PASSED" if overall_pass else "FAILED",
        "bootstrap": {
            "n_replicates": report["n_replicates"],
            "stratum_weights": report["stratum_weights"],
        },
    }

    # 5. Completed event + evidence, either way.
    records_store = ModelRecords(ROOT / "models")
    evidence_sha = records_store.store_evidence(result, kind="g3_sealed_holdout_verdict")
    record_holdout_event(
        holdout_id,
        "completed",
        {
            "at": datetime.now().isoformat(timespec="seconds"),
            "candidate_artifact_hash": actual_sha,
            "verdict": result["verdict"],
            "evidence_sha256": evidence_sha,
        },
    )
    model_name = Path(candidate["candidate_artifact"]).stem.replace(".policy", "")
    records_store.append_event(
        model_name,
        kind="g3_sealed_holdout",
        evidence_sha256s=(evidence_sha,),
        note=f"sealed holdout {holdout_id}: {result['verdict']}",
    )
    records_store.regenerate_summary(model_name)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(result["per_context"], indent=2, sort_keys=True))
    print(f"G3 VERDICT: {result['verdict']} (evidence {evidence_sha[:12]}…)")
    if not overall_pass:
        raise SystemExit(
            "G3 FAILED — the holdout is consumed and becomes disclosed "
            "development evidence; a revised candidate needs a fresh holdout"
        )


if __name__ == "__main__":
    main()
