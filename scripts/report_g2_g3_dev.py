"""G2 support report + DEV-split G3 estimates for a linear artifact (R5 Step 5).

Produces, against the frozen routing_eligibility/v2.json:

* the G2 model-support report (data sufficiency per context), and
* DEVELOPMENT-split game-cluster bootstrap agreement estimates per context.

The G3 estimates here are development evidence for choosing the intended
routed-context set — they are NOT the G3 admission verdict, which happens
exactly once per candidate on a sealed single-use holdout (Step 6). Strata
here are the observed (opponent, seat) pairs with equal weights; the sealed
evaluation uses the frozen primary strata and weights.

Both reports are attached to the model's experiment record as evidence.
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

from pokemon_tcg_ai.policies import load_policy_artifact

from research.analysis.eligibility import g2_support_report, row_stratum
from research.analysis.imitation_bootstrap import (
    decision_agreements,
    game_cluster_agreement,
)
from research.datasets.fingerprint import read_split_rows
from research.records.frozen_config import load_frozen_config
from research.records.model_records import ModelRecords
from research.records.primary_opponents import (
    load_primary_opponent_set,
    primary_stratum_keys,
)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--behavior", nargs="+", required=True)
    parser.add_argument("--dev-split", default="val")
    parser.add_argument(
        "--eligibility",
        type=Path,
        default=ROOT / "research/configs/routing_eligibility/v2.json",
    )
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260712, help="Dev estimate only; the sealed G3 seed derives from (holdout_id, artifact hash).")
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    eligibility = load_frozen_config(args.eligibility)
    primary = load_primary_opponent_set()
    primary_keys = primary_stratum_keys(primary)
    behaviors = set(args.behavior)
    artifact = load_policy_artifact(args.artifact)

    g2 = g2_support_report(args.dataset, behaviors, eligibility, primary_keys)

    rows = [
        row
        for row in read_split_rows(args.dataset, args.dev_split)
        if row["behavior"]["policy"] in behaviors
    ]
    records = decision_agreements(rows, artifact, stratum_of=row_stratum)
    contexts = sorted(
        {record["context"] for record in records}
        - set(eligibility.get("never_routed") or ())
    )
    g3_dev = game_cluster_agreement(
        records,
        contexts,
        stratum_weights=None,  # equal over observed dev strata (estimate only)
        n_replicates=args.replicates,
        seed=args.seed,
    )
    g3_dev["_role"] = (
        "development estimate for intended-context selection; NOT the sealed "
        "G3 admission verdict"
    )
    g3_dev["floor_min_agreement_ci_low"] = eligibility["g3_imitation_admission"][
        "min_agreement_ci_low"
    ]
    for context, entry in g3_dev["per_context"].items():
        if entry["ci"] is not None:
            entry["dev_meets_floor"] = entry["ci"][0] >= g3_dev["floor_min_agreement_ci_low"]

    report = {
        "artifact": str(args.artifact),
        "artifact_sha256": __import__("hashlib").sha256(args.artifact.read_bytes()).hexdigest(),
        "eligibility_config": str(args.eligibility),
        "eligibility_content_hash": eligibility["content_hash"],
        "primary_opponent_set_hash": primary["content_hash"],
        "g2_support": g2,
        "g3_dev_estimate": g3_dev,
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    else:
        print(text)

    if args.artifact.parent.name == "models":
        records_store = ModelRecords(args.artifact.parent)
        digest = records_store.store_evidence(report, kind="g2_g3_dev_report")
        name = args.artifact.stem.replace(".policy", "")
        records_store.append_event(name, kind="g2_g3_dev_report", evidence_sha256s=(digest,))
        records_store.regenerate_summary(name)
        print(f"attached g2/g3-dev report to experiment record ({digest[:12]})")

    supported = [c for c, e in g2["per_context"].items() if e["supported"]]
    print(f"G2-supported contexts: {supported}")
    for context, entry in sorted(g3_dev["per_context"].items()):
        ci = entry.get("ci")
        print(
            f"G3-dev {context}: point={entry['point']:.4f} "
            f"ci={[round(x, 4) for x in ci] if ci else None} "
            f"decisions={entry['decisions']} games={entry['unique_games']} "
            f"status={entry['status']}"
        )


if __name__ == "__main__":
    main()
