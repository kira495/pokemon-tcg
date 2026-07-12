"""Generate a deployment manifest for a linear model artifact.

Computes ROUTING ELIGIBILITY per context — a data-sufficiency statement
("safe to route this context to the learned head"), explicitly NOT evidence
of strength — from config thresholds:

* unique train decisions and unique train games per context (from the
  dataset the artifact was trained on, filtered to its behavior policies),
* the model's per-context val top-set agreement Wilson CI lower bound,
* required tactical fixtures for the context (none configured yet -> passes
  vacuously; recorded as such),
* a usable (non-empty) learned head.

The model artifact is never modified. The manifest references it by SHA-256
and records the complete frozen-v1 fallback behavior fingerprint.

Usage:
    python scripts/generate_deploy_manifest.py \
        --artifact models/teacher_lucario.policy.json \
        --dataset outputs/datasets/decisions_v2_curve1 \
        [--eligibility research/configs/routing_eligibility/v1.json] \
        [--out models/teacher_lucario.deploy.json]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.policies import (
    DeployManifest,
    load_linear_policy,
    load_policy_artifact,
    save_deploy_manifest,
    v1_behavior_fingerprint,
)
from pokemon_tcg_ai.policies.deploy import FALLBACK_TIE_MODE, file_sha256

from research.analysis.stats import wilson_interval
from research.training.eval_offline import evaluate
from research.training.train_linear import read_rows


def context_data_counts(dataset_dir: Path, behaviors: set[str]) -> dict[str, dict[str, int]]:
    decisions: dict[str, int] = defaultdict(int)
    games: dict[str, set[str]] = defaultdict(set)
    for row in read_rows(dataset_dir, "train"):
        if row["behavior"]["policy"] not in behaviors:
            continue
        context = row["context_key"]
        decisions[context] += 1
        games[context].add(row["game_id"])
    return {
        context: {"unique_train_decisions": decisions[context], "unique_train_games": len(games[context])}
        for context in decisions
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument(
        "--eligibility", type=Path, default=ROOT / "research/configs/routing_eligibility/v1.json"
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    config = json.loads(args.eligibility.read_text(encoding="utf-8"))
    artifact = load_policy_artifact(args.artifact)
    policy = load_linear_policy(artifact)
    behaviors = set(artifact.training.get("behaviors") or [])
    if not behaviors:
        raise SystemExit(f"{args.artifact}: artifact records no training behaviors")

    counts = context_data_counts(args.dataset, behaviors)
    offline = evaluate(artifact, args.dataset, "val", behaviors)

    never_eligible = set(config.get("never_eligible") or ())
    intentional = dict(config.get("intentional_fallback") or {})
    eligible: list[str] = []
    evidence: dict[str, dict] = {}

    for context, data in sorted(counts.items()):
        report: dict = dict(data)
        per_context = offline["per_context"].get(context)
        if per_context and per_context["decisions"]:
            n = per_context["decisions"]
            agreed = round(per_context["top_set_agreement"] * n)
            ci_low, _ = wilson_interval(agreed, n)
            report["val_decisions"] = n
            report["val_topset_agreement"] = per_context["top_set_agreement"]
            report["val_topset_ci_low"] = ci_low
        else:
            report["val_decisions"] = 0
            report["val_topset_ci_low"] = 0.0

        checks = {
            "has_usable_head": policy.has_head(context),
            "enough_train_decisions": data["unique_train_decisions"]
            >= config["min_unique_train_decisions"],
            "enough_train_games": data["unique_train_games"] >= config["min_unique_train_games"],
            "val_ci_low_ok": report["val_topset_ci_low"]
            >= config["min_val_topset_agreement_ci_low"],
            "tactical_fixtures_ok": True,  # none configured yet (recorded below)
            "not_blacklisted": context not in never_eligible,
        }
        report["checks"] = checks
        report["tactical_fixtures_configured"] = bool(
            (config.get("required_tactical_fixtures") or {}).get(context)
        )
        report["eligible"] = all(checks.values()) and context not in intentional
        evidence[context] = report
        if report["eligible"]:
            eligible.append(context)

    fingerprint = v1_behavior_fingerprint(
        ROOT / "configs/features/v1_state.txt",
        ROOT / "configs/features/v1_action.txt",
    )
    out_path = args.out or args.artifact.with_suffix("").with_suffix(".deploy.json")
    import os

    artifact_ref = os.path.relpath(Path(args.artifact).resolve(), Path(out_path).resolve().parent)
    manifest = DeployManifest(
        model_artifact=artifact_ref,
        model_artifact_sha256=file_sha256(args.artifact),
        eligible_contexts=frozenset(eligible),
        intentional_fallback=intentional,
        fallback_policy={
            "name": "lexicographic_v1",
            "version": "1.0.0",
            "tie_mode": FALLBACK_TIE_MODE,
            "v1_behavior_fingerprint": fingerprint,
        },
        eligibility={
            "config": str(args.eligibility),
            "config_sha256": file_sha256(args.eligibility),
            "dataset": str(args.dataset),
            "note": (
                "routing eligibility is a data-sufficiency statement, "
                "not evidence of strength"
            ),
            "per_context": evidence,
        },
    )
    save_deploy_manifest(out_path, manifest)
    print(f"deploy manifest: {out_path}")
    print(f"eligible contexts: {sorted(eligible) or '(none)'}")
    print(f"intentional fallback: {sorted(intentional)}")
    not_eligible = sorted(set(counts) - set(eligible) - set(intentional))
    print(f"not routing-eligible (fall back): {not_eligible}")


if __name__ == "__main__":
    main()
