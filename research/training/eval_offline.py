"""Offline evaluation of a linear ranker against dataset splits.

Primary metric: tie-aware TOP-SET agreement — the model's argmax option lies
in the behavior policy's top tie group (equal max scores) when behavior
scores exist, else in the chosen set. Exact agreement (model argmax == the
actually chosen option, which for v1 embeds arbitrary CABT-index tie
resolution) is reported but never gated (D.2.1).

Usage:
    python -m research.training.eval_offline --model models/distill_v1.policy.json \
        --dataset outputs/datasets/decisions_v2_curve1 --split val --behavior v1 v1-stable-ties
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.policies import load_policy_artifact

from research.analysis.stats import wilson_interval
from research.training.train_linear import read_rows


def weight_vector(artifact, context: str, names: list[str]) -> np.ndarray:
    contexts = artifact.params["contexts"]
    weights = contexts.get(context) or contexts.get("__default__") or {}
    vector = np.zeros(len(names), dtype=np.float32)
    position = {name: index for index, name in enumerate(names)}
    for name, value in weights.items():
        vector[position[name]] = value
    return vector


def evaluate(
    artifact,
    dataset_dir: Path,
    split: str,
    behaviors: set[str],
) -> dict:
    names = list(artifact.params["feature_order"])
    cached_weights: dict[str, np.ndarray] = {}
    totals = defaultdict(lambda: {"decisions": 0, "top_set": 0, "exact": 0})

    for row in read_rows(dataset_dir, split):
        if row["behavior"]["policy"] not in behaviors:
            continue
        options = row["options"]
        if len(options) <= 1:
            continue
        joint = np.asarray(row["features"]["joint"], dtype=np.float32)
        context = row["context_key"]
        if context not in cached_weights:
            cached_weights[context] = weight_vector(artifact, context, names)
        scores = joint @ cached_weights[context]
        model_position = int(np.argmax(scores))

        behavior_scores = row["behavior"].get("scores")
        index_to_position = {option["index"]: pos for pos, option in enumerate(options)}
        chosen_positions = {
            index_to_position[i]
            for i in row["behavior"]["chosen_indices"]
            if i in index_to_position
        }
        if behavior_scores:
            top = max(behavior_scores)
            top_set = {pos for pos, s in enumerate(behavior_scores) if s == top}
        else:
            top_set = chosen_positions
        if not top_set:
            continue

        bucket = totals[context]
        bucket["decisions"] += 1
        bucket["top_set"] += int(model_position in top_set)
        bucket["exact"] += int(model_position in chosen_positions)

    report: dict = {"per_context": {}, "overall": {}}
    total_decisions = sum(bucket["decisions"] for bucket in totals.values())
    total_top = sum(bucket["top_set"] for bucket in totals.values())
    total_exact = sum(bucket["exact"] for bucket in totals.values())
    for context, bucket in sorted(totals.items()):
        n = bucket["decisions"]
        low, high = wilson_interval(bucket["top_set"], n) if n else (0.0, 1.0)
        report["per_context"][context] = {
            "decisions": n,
            "top_set_agreement": bucket["top_set"] / n if n else None,
            "top_set_ci95": [low, high],
            "exact_agreement": bucket["exact"] / n if n else None,
        }
    low, high = wilson_interval(total_top, total_decisions) if total_decisions else (0.0, 1.0)
    report["overall"] = {
        "decisions": total_decisions,
        "top_set_agreement": total_top / total_decisions if total_decisions else None,
        "top_set_ci95": [low, high],
        "exact_agreement": total_exact / total_decisions if total_decisions else None,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="val")
    parser.add_argument("--behavior", nargs="+", required=True)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    artifact = load_policy_artifact(args.model)
    report = evaluate(artifact, args.dataset, args.split, set(args.behavior))
    report["_model"] = str(args.model)
    report["_dataset"] = str(args.dataset)
    report["_split"] = args.split
    report["_behaviors"] = sorted(args.behavior)
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")

    # Attach the report to the model's experiment record when the artifact
    # lives under models/ (evidence blob + append-only event + regenerated
    # summary) so eval results are never orphaned from their model again.
    if args.model.parent.name == "models" or args.model.parent.parent.name == "models":
        from research.records.model_records import ModelRecords

        models_dir = args.model.parent if args.model.parent.name == "models" else args.model.parent.parent
        records = ModelRecords(models_dir)
        digest = records.store_evidence(report, kind="offline_eval")
        name = args.model.stem.replace(".policy", "")
        records.append_event(name, kind="offline_eval", evidence_sha256s=(digest,))
        records.regenerate_summary(name)
        print(f"attached offline eval to experiment record ({digest[:12]})")


if __name__ == "__main__":
    main()
