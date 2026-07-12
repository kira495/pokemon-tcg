"""Disagreement mining for interaction authoring (R5 Step 6, ADR-0013).

Ranks decisions where the model's argmax falls OUTSIDE the teacher's tie
group, aggregated into actionable patterns: which option kinds the model
picks when it should pick something else, and which φ / action features
separate the teacher's choice from the model's.

Mining data rule (linear_falsifier_v1, frozen): out-of-fold training
predictions or a dedicated development partition ONLY — by default this
module mines the trainer's early-stop fold games (held out from training),
recomputed from the recorded seed. The sealed holdout is never read here.

The output is a feature-authoring aid; every InteractionSpec written from it
still needs a semantic explanation and a targeted fixture (frozen rule).
"""

from __future__ import annotations

import json
from collections import Counter, defaultdict
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

import numpy as np

if __name__ == "__main__":  # direct-script bootstrap must precede package imports
    import sys as _sys

    _root = Path(__file__).resolve().parents[2]
    for _p in (str(_root), str(_root / "src")):
        if _p not in _sys.path:
            _sys.path.insert(0, _p)

from research.datasets.fingerprint import read_split_rows


def mine_disagreements(
    rows: Iterable[Mapping[str, Any]],
    artifact: Any,
    *,
    contexts: set[str] | None = None,
    max_examples: int = 5,
) -> dict[str, Any]:
    from research.training.eval_offline import weight_vector

    names = list(artifact.params["feature_order"])
    action_names = [n for n in names if n.startswith("action_")]
    cached: dict[str, np.ndarray] = {}

    totals: Counter[str] = Counter()
    disagreements: Counter[str] = Counter()
    kind_confusion: Counter[tuple[str, str, str]] = Counter()
    feature_gaps: dict[str, np.ndarray] = defaultdict(lambda: np.zeros(len(names)))
    gap_counts: Counter[str] = Counter()
    examples: dict[str, list[dict[str, Any]]] = defaultdict(list)

    for row in rows:
        context = row["context_key"]
        if contexts is not None and context not in contexts:
            continue
        options = row["options"]
        if len(options) <= 1:
            continue
        if context not in cached:
            cached[context] = weight_vector(artifact, context, names)
        joint = np.asarray(row["features"]["joint"], dtype=np.float32)
        scores = joint @ cached[context]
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
        totals[context] += 1
        if model_position in top_set:
            continue

        disagreements[context] += 1
        teacher_position = (
            min(chosen_positions & top_set) if chosen_positions & top_set else min(top_set)
        )
        model_kind = options[model_position].get("kind")
        teacher_kind = options[teacher_position].get("kind")
        kind_confusion[(context, str(model_kind), str(teacher_kind))] += 1
        feature_gaps[context] += joint[teacher_position] - joint[model_position]
        gap_counts[context] += 1
        if len(examples[context]) < max_examples:
            examples[context].append(
                {
                    "game_id": row["game_id"],
                    "decision_id": row["decision_id"],
                    "turn": row.get("turn"),
                    "model_pick": {"kind": model_kind, "raw": options[model_position].get("raw")},
                    "teacher_pick": {"kind": teacher_kind, "raw": options[teacher_position].get("raw")},
                    "replay_path": (row.get("provenance") or {}).get("replay_path"),
                }
            )

    report: dict[str, Any] = {"per_context": {}}
    for context in sorted(totals):
        n, d = totals[context], disagreements[context]
        gaps = feature_gaps[context] / max(1, gap_counts[context])
        ranked_gaps = sorted(
            zip(names, gaps.tolist()), key=lambda item: -abs(item[1])
        )
        report["per_context"][context] = {
            "decisions": n,
            "disagreements": d,
            "disagreement_rate": round(d / n, 4) if n else None,
            "kind_confusion": [
                {"model_picked": mk, "teacher_picked": tk, "count": count}
                for (ctx, mk, tk), count in kind_confusion.most_common()
                if ctx == context
            ][:12],
            # Mean φ(teacher_pick) − φ(model_pick): positive values mark
            # features the teacher's choice has MORE of — candidate raw
            # material for separating interactions.
            "top_feature_gaps": [
                {"feature": name, "mean_gap": round(gap, 4)}
                for name, gap in ranked_gaps[:25]
                if abs(gap) > 1e-4
            ],
            "examples": examples[context],
        }
    return report


def oof_fold_rows(
    dataset_dir: Path,
    behaviors: set[str],
    *,
    split: str = "train",
    fraction: float = 0.15,
    seed: int = 29,
) -> list[dict[str, Any]]:
    """Rows of the trainer's early-stop fold games (out-of-fold by seed)."""
    from research.training.train_linear import early_stop_fold_games

    fold = early_stop_fold_games(dataset_dir, split, behaviors, fraction, seed)
    return [
        row
        for row in read_split_rows(dataset_dir, split)
        if row["behavior"]["policy"] in behaviors and row["game_id"] in fold
    ]


def main() -> None:
    import argparse

    from pokemon_tcg_ai.policies import load_policy_artifact

    parser = argparse.ArgumentParser(description="Mine model-vs-teacher disagreements (OOF fold).")
    parser.add_argument("--artifact", type=Path, required=True)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--behavior", nargs="+", required=True)
    parser.add_argument("--contexts", nargs="*", default=None)
    parser.add_argument("--fold-fraction", type=float, default=0.15)
    parser.add_argument("--fold-seed", type=int, default=29)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    artifact = load_policy_artifact(args.artifact)
    rows = oof_fold_rows(
        args.dataset,
        set(args.behavior),
        fraction=args.fold_fraction,
        seed=args.fold_seed,
    )
    report = mine_disagreements(
        rows,
        artifact,
        contexts=set(args.contexts) if args.contexts else None,
    )
    report["_source"] = "oof_early_stop_fold"
    report["_fold"] = {"fraction": args.fold_fraction, "seed": args.fold_seed}
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    for context, entry in sorted(report["per_context"].items()):
        print(
            f"{context}: {entry['disagreements']}/{entry['decisions']} "
            f"({entry['disagreement_rate']}) disagreements"
        )


if __name__ == "__main__":
    main()


__all__ = ["mine_disagreements", "oof_fold_rows"]
