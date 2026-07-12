"""Generic offline evaluation for any policy artifact type (linear / mlp).

Same metric as eval_offline (tie-aware TOP-SET agreement, per context and
overall) via the shared row scorer. Used for the mlp_stage_v1 capacity proof
(overall val agreement vs the 0.95 floor).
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

from research.training.scoring import row_scorer
from research.training.train_linear import read_rows


def evaluate(artifact, dataset_dir: Path, split: str, behaviors: set[str]) -> dict:
    score_row = row_scorer(artifact)
    totals = defaultdict(lambda: {"decisions": 0, "top_set": 0, "exact": 0})
    for row in read_rows(dataset_dir, split):
        if row["behavior"]["policy"] not in behaviors:
            continue
        options = row["options"]
        if len(options) <= 1:
            continue
        model_position = int(np.argmax(score_row(row)))
        behavior_scores = row["behavior"].get("scores")
        index_to_position = {option["index"]: pos for pos, option in enumerate(options)}
        chosen = {
            index_to_position[i]
            for i in row["behavior"]["chosen_indices"]
            if i in index_to_position
        }
        if behavior_scores:
            top = max(behavior_scores)
            top_set = {pos for pos, s in enumerate(behavior_scores) if s == top}
        else:
            top_set = chosen
        if not top_set:
            continue
        bucket = totals[row["context_key"]]
        bucket["decisions"] += 1
        bucket["top_set"] += int(model_position in top_set)
        bucket["exact"] += int(model_position in chosen)

    report: dict = {"per_context": {}, "overall": {}}
    total = sum(b["decisions"] for b in totals.values())
    top = sum(b["top_set"] for b in totals.values())
    exact = sum(b["exact"] for b in totals.values())
    for context, bucket in sorted(totals.items()):
        n = bucket["decisions"]
        report["per_context"][context] = {
            "decisions": n,
            "top_set_agreement": bucket["top_set"] / n if n else None,
            "exact_agreement": bucket["exact"] / n if n else None,
        }
    report["overall"] = {
        "decisions": total,
        "top_set_agreement": top / total if total else None,
        "exact_agreement": exact / total if total else None,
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
    report["_policy_type"] = artifact.policy_type
    report["_dataset"] = str(args.dataset)
    report["_split"] = args.split
    report["_behaviors"] = sorted(args.behavior)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()


__all__ = ["evaluate"]
