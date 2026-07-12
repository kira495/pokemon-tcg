"""Generate a deployment manifest under eligibility v2 (Step 6.5).

Unlike the v1 generator (which computed decision-level Wilson agreement
itself), v2 eligibility separates the gates: G2 comes from the dataset
support report, G3 comes ONLY from a sealed-holdout verdict of record. This
script verifies the frozen chain — candidate config, sealed G3 evidence,
per-context passes — and packages the routing manifest for the FIXED
intended context set. It never computes agreement.

Hard failures: any intended context missing a G3 pass, artifact hash drift,
G1 head missing for an intended context, never-routed contexts in the set.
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

from pokemon_tcg_ai.policies import (
    DeployManifest,
    load_policy,
    save_deploy_manifest,
    v1_behavior_fingerprint,
)
from pokemon_tcg_ai.policies.deploy import file_sha256
from pokemon_tcg_ai.policies.encoding import CONTEXT_KEYS

from research.records.frozen_config import load_frozen_config
from research.records.model_records import ModelRecords


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", type=Path, required=True)
    parser.add_argument("--g3-verdict", type=Path, required=True)
    parser.add_argument(
        "--eligibility",
        type=Path,
        default=ROOT / "research/configs/routing_eligibility/v2.json",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    candidate = load_frozen_config(args.candidate)
    eligibility = load_frozen_config(args.eligibility)
    verdict = json.loads(args.g3_verdict.read_text(encoding="utf-8"))

    artifact_path = ROOT / candidate["candidate_artifact"]
    artifact_sha = file_sha256(artifact_path)
    if artifact_sha != candidate["candidate_artifact_sha256"]:
        raise SystemExit("candidate artifact hash drift — regenerate nothing, investigate")
    if verdict["candidate_artifact_hash"] != artifact_sha:
        raise SystemExit("G3 verdict is for a different artifact")
    if verdict["candidate_config_hash"] != candidate["content_hash"]:
        raise SystemExit("G3 verdict is for a different candidate config")
    if verdict["verdict"] != "PASSED":
        raise SystemExit("G3 verdict is not a PASS — no deploy manifest for a failed candidate")

    # The evidence must be of record (content-addressed under models/evidence).
    records = ModelRecords(ROOT / "models")
    evidence_matches = [
        digest
        for digest in [e.name.removesuffix(".json") for e in (ROOT / "models" / "evidence").glob("*.json")]
        if records.load_evidence(digest).get("payload", {}).get("holdout_id") == verdict["holdout_id"]
        and records.load_evidence(digest).get("evidence_kind") == "g3_sealed_holdout_verdict"
    ]
    if not evidence_matches:
        raise SystemExit("no content-addressed g3_sealed_holdout_verdict evidence found")

    intended = set(candidate["intended_routed_contexts"])
    never = set(eligibility["never_routed"])
    if intended & never:
        raise SystemExit(f"never-routed contexts in the intended set: {sorted(intended & never)}")
    failed = [
        ctx
        for ctx in sorted(intended)
        if not verdict["per_context"].get(ctx, {}).get("passed")
    ]
    if failed:
        raise SystemExit(f"intended contexts without a sealed G3 pass: {failed}")

    policy = load_policy(artifact_path)
    headless = [ctx for ctx in sorted(intended) if not policy.has_head(ctx)]
    if headless:
        raise SystemExit(f"G1: no usable learned head for: {headless}")

    intentional = dict(candidate["intended_fallback_contexts"])
    for context in CONTEXT_KEYS:
        if context not in intended and context not in intentional:
            intentional[context] = "not in the frozen intended set"

    fingerprint = v1_behavior_fingerprint(
        ROOT / "configs/features/v1_state.txt",
        ROOT / "configs/features/v1_action.txt",
    )
    out = args.out or artifact_path.with_name(
        artifact_path.name.replace(".policy.json", ".deploy.json")
    )
    manifest = DeployManifest(
        model_artifact=artifact_path.name,
        model_artifact_sha256=artifact_sha,
        eligible_contexts=frozenset(intended),
        intentional_fallback=intentional,
        fallback_policy={
            "name": "v1-lexicographic",
            "tie_mode": fingerprint["tie_mode"],
            "fingerprint": fingerprint["fingerprint"],
        },
        eligibility={
            "eligibility_config_hash": eligibility["content_hash"],
            "candidate_config_hash": candidate["content_hash"],
            "g3_holdout_id": verdict["holdout_id"],
            "g3_evidence_sha256": evidence_matches[0],
            "g3_per_context": {
                ctx: {
                    "point": verdict["per_context"][ctx]["point"],
                    "ci": verdict["per_context"][ctx]["ci"],
                }
                for ctx in sorted(intended)
            },
            "primary_opponent_set_hash": candidate["references"]["primary_opponent_set_hash"],
        },
    )
    save_deploy_manifest(out, manifest)
    print(f"deploy manifest: {out}")
    print(f"eligible contexts: {sorted(intended)}")
    print(f"g3 evidence: {evidence_matches[0][:12]}…")


if __name__ == "__main__":
    main()
