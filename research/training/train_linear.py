"""Pairwise logistic trainer for the context-conditioned linear ranker.

Trains per-context weight vectors w[ctx] over φ(s, a, ctx) with the pairwise
objective  sum_i weight_i * log(1 + exp(-(w·φ_pos - w·φ_neg))) + l2*|w|².
Per-context bias terms cancel in the pairwise difference and are omitted.

numpy is a research-layer dependency only (ADR: the deployed LinearPolicy is
pure Python); a fixtures test pins trainer-scorer == LinearPolicy.score.

Usage:
    python -m research.training.train_linear --dataset outputs/datasets/decisions_v2_curve1 \
        --behavior v1 v1-stable-ties --label-scheme imitation \
        --name distill_v1 --out models/distill_v1.policy.json
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.feature_schema import heuristic_features, load_manifest
from pokemon_tcg_ai.policies import PolicyArtifact, save_policy_artifact

from research.training.pairs import PAIRING_SCHEME, PairingConfig, pairs_for_decision


def read_rows(dataset_dir: Path, split: str) -> Iterator[dict]:
    path = dataset_dir / f"{split}.jsonl.gz"
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                yield json.loads(line)


def phi_names(manifest: Mapping) -> tuple[str, ...]:
    return tuple(entry["name"] for entry in manifest["action"]) + tuple(
        entry["name"] for entry in manifest["interactions"]
    )


def outcome_weight(row: Mapping, scheme: str, w_win: float, w_loss: float) -> float | None:
    if scheme == "imitation":
        return 1.0
    if scheme == "outcome_weighted":
        outcome = row["outcome"]
        if not outcome.get("usable_for_outcome_labels"):
            return None  # adjudicated/unknown outcomes never feed outcome labels (H8)
        if outcome["result"] == "clean_win":
            return w_win
        if outcome["result"] == "clean_loss":
            return w_loss if w_loss > 0 else None
        return None  # draws carry no preference signal under this scheme
    raise ValueError(f"unknown label scheme {scheme!r}")


def sample_game_ids(
    dataset_dir: Path,
    split: str,
    behaviors: set[str],
    max_games: int,
    seed: int,
) -> set[str]:
    """Seeded RANDOM sample of game ids for learning-curve budgets.

    First-seen order admits whole runs and biases curve composition (the
    pre-R3 checkpoints carry that caveat); random game sampling fixes it.
    """
    import random

    game_ids = sorted(
        {
            row["game_id"]
            for row in read_rows(dataset_dir, split)
            if row["behavior"]["policy"] in behaviors
        }
    )
    if len(game_ids) <= max_games:
        return set(game_ids)
    return set(random.Random(seed).sample(game_ids, max_games))


def collect_training_arrays(
    rows: Iterable[Mapping],
    behaviors: set[str],
    scheme: str,
    w_win: float,
    w_loss: float,
    feature_mask: np.ndarray,
    pairing: PairingConfig,
    allowed_game_ids: set[str] | None = None,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict]:
    diffs: dict[str, list[np.ndarray]] = defaultdict(list)
    weights: dict[str, list[float]] = defaultdict(list)
    counts = Counter()

    for row in rows:
        if row["behavior"]["policy"] not in behaviors:
            continue
        if allowed_game_ids is not None and row["game_id"] not in allowed_game_ids:
            continue
        weight_scale = outcome_weight(row, scheme, w_win, w_loss)
        if weight_scale is None:
            counts["rows_skipped_outcome"] += 1
            continue
        pairs = pairs_for_decision(row, pairing)
        if not pairs:
            counts["rows_without_pairs"] += 1
            continue
        joint = row["features"]["joint"]
        counts["rows_used"] += 1
        for pair in pairs:
            positive = np.asarray(joint[pair.positive_position], dtype=np.float32)
            negative = np.asarray(joint[pair.negative_position], dtype=np.float32)
            diffs[pair.context_key].append((positive - negative) * feature_mask)
            weights[pair.context_key].append(pair.weight * weight_scale)
            counts["pairs"] += 1

    x_by_context = {ctx: np.stack(vectors) for ctx, vectors in diffs.items()}
    w_by_context = {ctx: np.asarray(values, dtype=np.float32) for ctx, values in weights.items()}
    return x_by_context, w_by_context, dict(counts)


def train_weights(
    x_by_context: dict[str, np.ndarray],
    pair_weights: dict[str, np.ndarray],
    l2: float = 1e-4,
    epochs: int = 300,
    lr: float = 0.5,
) -> dict[str, np.ndarray]:
    """Full-batch Adam per context on the weighted pairwise logistic loss."""
    weights: dict[str, np.ndarray] = {}
    for context, x in x_by_context.items():
        pw = pair_weights[context]
        pw = pw / max(pw.sum(), 1e-9)
        dim = x.shape[1]
        w = np.zeros(dim, dtype=np.float32)
        m = np.zeros(dim, dtype=np.float32)
        v = np.zeros(dim, dtype=np.float32)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        for step in range(1, epochs + 1):
            margin = x @ w
            # sigmoid(-margin) = d/dmargin log(1+exp(-margin)) * -1
            sig = 1.0 / (1.0 + np.exp(np.clip(margin, -30, 30)))
            grad = -(x * (pw * sig)[:, None]).sum(axis=0) + 2 * l2 * w
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad * grad
            m_hat = m / (1 - beta1**step)
            v_hat = v / (1 - beta2**step)
            w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
        weights[context] = w
    return weights


# The pairwise logistic loss is only loosely coupled to the deployed metric
# (tie-aware top-set agreement): the R5 epoch study showed agreement is
# NON-MONOTONE and data-dependent in epochs, so a fixed epoch budget is an
# uncontrolled hyperparameter. This scheme replaces it with a preregistered
# rule: hold out a seeded fraction of TRAIN games (never the dev/val split,
# never any sealed holdout), evaluate agreement per context on that fold at a
# fixed interval, and keep each context's weights at its best-agreement
# checkpoint (earliest on ties).
EARLY_STOP_SCHEME = "per_context_train_fold_agreement.v1"


def early_stop_fold_games(
    dataset_dir: Path,
    split: str,
    behaviors: set[str],
    fraction: float,
    seed: int,
    allowed_game_ids: set[str] | None = None,
) -> set[str]:
    import random

    game_ids = sorted(
        {
            row["game_id"]
            for row in read_rows(dataset_dir, split)
            if row["behavior"]["policy"] in behaviors
            and (allowed_game_ids is None or row["game_id"] in allowed_game_ids)
        }
    )
    count = max(1, round(len(game_ids) * fraction))
    return set(random.Random(seed).sample(game_ids, min(count, len(game_ids))))


def collect_fold_eval(
    rows: Iterable[Mapping],
    behaviors: set[str],
    fold_game_ids: set[str],
    feature_mask: np.ndarray,
) -> dict[str, tuple[list[np.ndarray], list[set[int]]]]:
    """Per-context (joint matrices, behavior top-set positions) for the fold."""
    fold: dict[str, tuple[list[np.ndarray], list[set[int]]]] = defaultdict(
        lambda: ([], [])
    )
    for row in rows:
        if row["behavior"]["policy"] not in behaviors:
            continue
        if row["game_id"] not in fold_game_ids:
            continue
        options = row["options"]
        if len(options) <= 1:
            continue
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
        joints, top_sets = fold[row["context_key"]]
        joints.append(np.asarray(row["features"]["joint"], dtype=np.float32) * feature_mask)
        top_sets.append(top_set)
    return dict(fold)


def _fold_agreement(
    w: np.ndarray, joints: list[np.ndarray], top_sets: list[set[int]]
) -> float:
    agree = sum(
        1 for joint, top in zip(joints, top_sets) if int(np.argmax(joint @ w)) in top
    )
    return agree / len(joints)


def train_weights_early_stop(
    x_by_context: dict[str, np.ndarray],
    pair_weights: dict[str, np.ndarray],
    fold_eval: dict[str, tuple[list[np.ndarray], list[set[int]]]],
    l2: float = 1e-4,
    max_epochs: int = 12000,
    interval: int = 200,
    lr: float = 0.5,
) -> tuple[dict[str, np.ndarray], dict[str, dict]]:
    """Adam with per-context early stopping on the train-fold agreement.

    A context with no fold decisions falls back to its ``max_epochs`` weights
    (recorded as such). Ties in agreement keep the EARLIEST checkpoint.
    """
    weights: dict[str, np.ndarray] = {}
    stopping: dict[str, dict] = {}
    for context, x in x_by_context.items():
        pw = pair_weights[context]
        pw = pw / max(pw.sum(), 1e-9)
        dim = x.shape[1]
        w = np.zeros(dim, dtype=np.float32)
        m = np.zeros(dim, dtype=np.float32)
        v = np.zeros(dim, dtype=np.float32)
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        joints, top_sets = fold_eval.get(context, ([], []))
        best_agreement = -1.0
        best_epoch = 0
        best_w = w.copy()
        for step in range(1, max_epochs + 1):
            margin = x @ w
            sig = 1.0 / (1.0 + np.exp(np.clip(margin, -30, 30)))
            grad = -(x * (pw * sig)[:, None]).sum(axis=0) + 2 * l2 * w
            m = beta1 * m + (1 - beta1) * grad
            v = beta2 * v + (1 - beta2) * grad * grad
            m_hat = m / (1 - beta1**step)
            v_hat = v / (1 - beta2**step)
            w = w - lr * m_hat / (np.sqrt(v_hat) + eps)
            if joints and step % interval == 0:
                agreement = _fold_agreement(w, joints, top_sets)
                if agreement > best_agreement:
                    best_agreement, best_epoch, best_w = agreement, step, w.copy()
        if joints:
            weights[context] = best_w
            stopping[context] = {
                "chosen_epoch": best_epoch,
                "fold_agreement": round(best_agreement, 6),
                "fold_decisions": len(joints),
            }
        else:
            weights[context] = w
            stopping[context] = {
                "chosen_epoch": max_epochs,
                "fold_agreement": None,
                "fold_decisions": 0,
            }
    return weights, stopping


def build_artifact(
    name: str,
    weights: dict[str, np.ndarray],
    names: tuple[str, ...],
    feature_set_id: str,
    training_meta: dict,
) -> PolicyArtifact:
    contexts = {
        context: {
            feature_name: round(float(value), 8)
            for feature_name, value in zip(names, vector)
            if float(value) != 0.0
        }
        for context, vector in weights.items()
    }
    return PolicyArtifact(
        policy_type="linear",
        name=name,
        version="1.0.0",
        feature_set_id=feature_set_id,
        params={"contexts": contexts, "feature_order": list(names)},
        training=training_meta,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--behavior", nargs="+", required=True)
    parser.add_argument("--label-scheme", default="imitation",
                        choices=("imitation", "outcome_weighted"))
    parser.add_argument("--w-win", type=float, default=1.0)
    parser.add_argument("--w-loss", type=float, default=0.3)
    parser.add_argument("--ablate-heuristic", action="store_true")
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--early-stop", action="store_true",
                        help="Per-context early stopping on a held-out train fold "
                        "(replaces --epochs with --early-stop-max-epochs).")
    parser.add_argument("--early-stop-fraction", type=float, default=0.15)
    parser.add_argument("--early-stop-seed", type=int, default=29)
    parser.add_argument("--early-stop-max-epochs", type=int, default=12000)
    parser.add_argument("--early-stop-interval", type=int, default=200)
    parser.add_argument("--max-games", type=int, default=None)
    parser.add_argument("--curve-seed", type=int, default=17,
                        help="Seed for the RANDOM game sample under --max-games.")
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path,
                        default=ROOT / "configs/features/manifests")
    args = parser.parse_args()

    dataset_manifest = json.loads(
        (args.dataset / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    manifest, set_id = load_manifest(args.manifests_dir, dataset_manifest["feature_set_id"])
    names = phi_names(manifest)
    mask = np.ones(len(names), dtype=np.float32)
    ablated: list[str] = []
    if args.ablate_heuristic:
        heuristic = set(heuristic_features(manifest))
        for column, feature_name in enumerate(names):
            if feature_name in heuristic:
                mask[column] = 0.0
                ablated.append(feature_name)

    allowed_game_ids = None
    if args.max_games is not None:
        allowed_game_ids = sample_game_ids(
            args.dataset, args.split, set(args.behavior), args.max_games, args.curve_seed
        )
    fold_game_ids: set[str] = set()
    if args.early_stop:
        fold_game_ids = early_stop_fold_games(
            args.dataset,
            args.split,
            set(args.behavior),
            args.early_stop_fraction,
            args.early_stop_seed,
            allowed_game_ids=allowed_game_ids,
        )
        train_game_ids = {
            row["game_id"]
            for row in read_rows(args.dataset, args.split)
            if row["behavior"]["policy"] in set(args.behavior)
            and (allowed_game_ids is None or row["game_id"] in allowed_game_ids)
        } - fold_game_ids
        allowed_game_ids = train_game_ids

    rows = read_rows(args.dataset, args.split)
    x_by_context, pair_weights, counts = collect_training_arrays(
        rows,
        behaviors=set(args.behavior),
        scheme=args.label_scheme,
        w_win=args.w_win,
        w_loss=args.w_loss,
        feature_mask=mask,
        pairing=PairingConfig(),
        allowed_game_ids=allowed_game_ids,
    )
    if not x_by_context:
        raise SystemExit("no training pairs — check --behavior filter and dataset")

    early_stop_meta = None
    if args.early_stop:
        fold_eval = collect_fold_eval(
            read_rows(args.dataset, args.split), set(args.behavior), fold_game_ids, mask
        )
        weights, stopping = train_weights_early_stop(
            x_by_context,
            pair_weights,
            fold_eval,
            l2=args.l2,
            max_epochs=args.early_stop_max_epochs,
            interval=args.early_stop_interval,
        )
        early_stop_meta = {
            "scheme": EARLY_STOP_SCHEME,
            "fraction": args.early_stop_fraction,
            "seed": args.early_stop_seed,
            "max_epochs": args.early_stop_max_epochs,
            "interval": args.early_stop_interval,
            "fold_games": len(fold_game_ids),
            "per_context": stopping,
        }
    else:
        weights = train_weights(x_by_context, pair_weights, l2=args.l2, epochs=args.epochs)

    training_meta = {
        "dataset": str(args.dataset),
        "dataset_feature_set_id": set_id,
        "split": args.split,
        "behaviors": sorted(args.behavior),
        "label_scheme": args.label_scheme,
        "w_win": args.w_win,
        "w_loss": args.w_loss,
        "pairing_scheme": PAIRING_SCHEME,
        "ablated_heuristic_features": ablated,
        "l2": args.l2,
        "epochs": None if args.early_stop else args.epochs,
        "early_stop": early_stop_meta,
        "max_games": args.max_games,
        "curve_seed": args.curve_seed if args.max_games is not None else None,
        "curve_sampling": "random_game_sample" if args.max_games is not None else None,
        "counts": counts,
        "contexts_trained": sorted(x_by_context),
    }
    artifact = build_artifact(args.name, weights, names, set_id, training_meta)
    save_policy_artifact(args.out, artifact)
    print(f"model: {args.out}")
    print(f"contexts: { {ctx: int(x.shape[0]) for ctx, x in x_by_context.items()} } pairs")
    print(f"counts: {counts}")
    if ablated:
        print(f"ablated {len(ablated)} HEURISTIC features")

    # Experiment record: artifacts born under models/ get a creation event
    # (training config + dataset provenance as evidence) and start life as
    # 'experimental'. The artifact itself is immutable from this point on.
    if args.out.parent.name == "models" or args.out.parent.parent.name == "models":
        from research.records.model_records import ModelRecords
        from research.records.provenance import file_sha256

        models_dir = args.out.parent if args.out.parent.name == "models" else args.out.parent.parent
        records = ModelRecords(models_dir)
        evidence = {
            "training_meta": training_meta,
            "artifact_sha256": file_sha256(args.out),
            "dataset_manifest_sha256": file_sha256(args.dataset / "dataset_manifest.json")
            if (args.dataset / "dataset_manifest.json").exists()
            else None,
            "argv": sys.argv[1:],
        }
        digest = records.store_evidence(evidence, kind="training_record")
        name = args.out.stem.replace(".policy", "")
        records.append_event(
            name, kind="created", status="experimental", evidence_sha256s=(digest,)
        )
        records.regenerate_summary(name)
        print(f"experiment record: {models_dir / (name + '.experiment.json')}")


if __name__ == "__main__":
    main()
