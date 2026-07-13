"""Pairwise MLP trainer (mlp_stage_v1, frozen 2d8ab8df...).

Trains a single shared ReLU network over state ⊕ action ⊕ φ ⊕ context
one-hot with the weighted pairwise logistic objective, minibatch Adam, and
the frozen early-stop rule (global best OVERALL fold top-set agreement on
the seeded 15% train-game fold, evaluated every 500 steps).

The output-layer bias is omitted — it cancels in pairwise score differences.
numpy is research-side only; the deployed forward pass is the pure-Python
``pokemon_tcg_ai.policies.mlp.MLPPolicy`` (a fixtures test pins parity).

Usage:
    python -m research.training.train_mlp --dataset outputs/datasets/decisions_v2_r5_round2 \
        --behavior v1 v1-stable-ties --name mlp_distill_v1 --out models/mlp_distill_v1.policy.json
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

from pokemon_tcg_ai.feature_schema import load_manifest
from pokemon_tcg_ai.policies import PolicyArtifact, save_policy_artifact
from pokemon_tcg_ai.policies.encoding import CONTEXT_KEYS

from research.training.pairs import PAIRING_SCHEME, PairingConfig, pairs_for_decision
from research.training.train_linear import early_stop_fold_games, read_rows


TRAIN_SCHEME = "mlp_pairwise.v1"
HIDDEN = 32
LR = 1e-3
BATCH = 1024
MAX_STEPS = 30000
EVAL_INTERVAL = 500
TRAIN_SEED = 41


ADVANTAGE_MIN_WEIGHT = 0.05
TD_ADVANTAGE_MIN_WEIGHT = 0.02


def td_advantages(rows, value_model: dict) -> dict[str, float]:
    """decision_id -> per-ACTION TD advantage (td_advantage_stage_v1).

    A_t = V(s_{t+1}) − V(s_t) over consecutive decisions of the same
    (game, seat); the seat's final decision bootstraps to the outcome,
    A_T = R − V(s_T). Positive-TD moves inside LOST games teach — the
    per-action credit both prior weighting schemes lacked.
    """
    from collections import defaultdict as _dd

    from research.training.train_value import outcome_label, value_of_state

    groups: dict = _dd(list)
    for row in rows:
        label = outcome_label(row)
        if label is None:
            continue
        state = np.asarray(row["features"]["state"], dtype=np.float32)
        groups[(row["game_id"], row["seat"])].append(
            (int(row["decision_ordinal"]), row["decision_id"], state, label)
        )
    advantages: dict[str, float] = {}
    for items in groups.values():
        items.sort(key=lambda t: t[0])
        values = [value_of_state(value_model, state) for _, _, state, _ in items]
        label = items[0][3]
        for i, (_, decision_id, _, _) in enumerate(items):
            if i + 1 < len(items):
                advantages[decision_id] = values[i + 1] - values[i]
            else:
                advantages[decision_id] = float(label) - values[i]
    return advantages


def _advantage_weight(row: dict, value_model: dict) -> float | None:
    """max(0, R − V(state)) — per-decision credit (value_model_stage_v1).

    Upset wins (R=1 from low-value states) weigh most; decisions in
    already-won states weigh ~0 even inside winning games — the exact
    correction the outcome_weighted negative demanded. Rows below
    ``ADVANTAGE_MIN_WEIGHT`` are skipped.
    """
    from research.training.train_value import outcome_label, value_of_state

    label = outcome_label(row)
    if label is None:
        return None
    if label == 0:
        return None  # losses carry no cloning signal under this scheme
    value = value_of_state(value_model, np.asarray(row["features"]["state"], dtype=np.float32))
    weight = max(0.0, 1.0 - value)
    return weight if weight >= ADVANTAGE_MIN_WEIGHT else None


def _outcome_weight(row: dict, scheme: str, w_win: float, w_loss: float) -> float | None:
    """Per-row weight; None skips the row.

    ``outcome_weighted_v2`` (outcome_weighted_stage_v2, ADR-0013-aligned):
    verified opponent-error games are real Kaggle wins for the surviving
    seat, so they carry w_win — crash-induction behavior is signal, not
    noise. ``imitation`` weighs everything 1. The legacy clean-only scheme
    lives in train_linear for reproducibility.
    """
    if scheme == "imitation":
        return 1.0
    if scheme == "outcome_weighted_v2":
        result = (row.get("outcome") or {}).get("result")
        if result in ("clean_win", "opponent_error"):
            return w_win
        if result in ("clean_loss", "our_error"):
            return w_loss if w_loss > 0 else None
        return None  # draws / unknown / runner errors carry no signal
    if scheme == "outcome_weighted":
        from research.training.train_linear import outcome_weight

        return outcome_weight(row, scheme, w_win, w_loss)
    raise ValueError(f"unknown label scheme {scheme!r}")


DEVIATION_MARGIN = 0.05
BALLAST_WEIGHT = 0.3


def collect_deviation_pairs(
    rows,
    behaviors: set[str],
    context_index: dict[str, int],
    value_model: dict,
    allowed_game_ids: set[str] | None,
    *,
    margin: float = DEVIATION_MARGIN,
    ballast_weight: float = BALLAST_WEIGHT,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    """Counterfactual deviation pairs (flywheel_gen1).

    For each EXPLORED decision we hold both the explored option and v1's
    greedy counterfactual, plus the game outcome R and the value baseline
    V(s). Advantage A = R − V(s): if A > margin the exploration beat what v1
    would have gotten (prefer explored over greedy, weight A); if A < −margin
    prefer greedy over explored (weight −A). Greedy decisions contribute
    low-weight v1-imitation ballast so un-explored structure stays anchored.
    """
    from research.training.pairs import PairingConfig, pairs_for_decision
    from research.training.train_value import outcome_label, value_of_state

    positives, negatives, weights = [], [], []
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        if row["behavior"]["policy"] not in behaviors:
            continue
        if allowed_game_ids is not None and row["game_id"] not in allowed_game_ids:
            continue
        ann = row["behavior"].get("annotations") or {}
        index_to_pos = {opt["index"]: pos for pos, opt in enumerate(row["options"])}

        if ann.get("explored"):
            label = outcome_label(row)
            if label is None:
                counts["deviation_skipped_no_outcome"] += 1
                continue
            explored_pos = index_to_pos.get(ann.get("chosen_index"))
            greedy_pos = index_to_pos.get(ann.get("greedy_counterfactual_index"))
            if explored_pos is None or greedy_pos is None or explored_pos == greedy_pos:
                counts["deviation_skipped_bad_index"] += 1
                continue
            value = value_of_state(
                value_model, np.asarray(row["features"]["state"], dtype=np.float32)
            )
            advantage = float(label) - value
            if advantage > margin:
                pos, neg, w = explored_pos, greedy_pos, advantage
            elif advantage < -margin:
                pos, neg, w = greedy_pos, explored_pos, -advantage
            else:
                counts["deviation_skipped_small_advantage"] += 1
                continue
            positives.append(option_input(row, pos, context_index))
            negatives.append(option_input(row, neg, context_index))
            weights.append(w)
            counts["deviation_pairs"] += 1
        else:
            # v1-imitation ballast on greedy decisions.
            for pair in pairs_for_decision(row, PairingConfig()):
                positives.append(option_input(row, pair.positive_position, context_index))
                negatives.append(option_input(row, pair.negative_position, context_index))
                weights.append(pair.weight * ballast_weight)
                counts["ballast_pairs"] += 1
    if not positives:
        raise SystemExit("no deviation or ballast pairs — check the exploration corpus")
    return (
        np.stack(positives),
        np.stack(negatives),
        np.asarray(weights, dtype=np.float32),
        dict(counts),
    )


def option_input(row: dict, position: int, context_index: dict[str, int]) -> np.ndarray:
    onehot = np.zeros(len(context_index), dtype=np.float32)
    slot = context_index.get(row["context_key"])
    if slot is not None:
        onehot[slot] = 1.0
    return np.concatenate(
        [
            np.asarray(row["features"]["state"], dtype=np.float32),
            np.asarray(row["features"]["actions"][position], dtype=np.float32),
            np.asarray(row["features"]["joint"][position], dtype=np.float32),
            onehot,
        ]
    )


def collect_pairs(
    rows,
    behaviors: set[str],
    pairing: PairingConfig,
    context_index: dict[str, int],
    allowed_game_ids: set[str] | None,
    *,
    scheme: str = "imitation",
    w_win: float = 1.0,
    w_loss: float = 0.3,
    value_model: dict | None = None,
    td_advantage_map: dict[str, float] | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict]:
    positives, negatives, weights = [], [], []
    counts: dict[str, int] = defaultdict(int)
    for row in rows:
        if row["behavior"]["policy"] not in behaviors:
            continue
        if allowed_game_ids is not None and row["game_id"] not in allowed_game_ids:
            continue
        if scheme == "advantage_weighted":
            if value_model is None:
                raise ValueError("advantage_weighted needs a value model")
            weight_scale = _advantage_weight(row, value_model)
        elif scheme == "td_advantage":
            if td_advantage_map is None:
                raise ValueError("td_advantage needs a precomputed advantage map")
            advantage = td_advantage_map.get(row["decision_id"])
            weight_scale = (
                advantage
                if advantage is not None and advantage >= TD_ADVANTAGE_MIN_WEIGHT
                else None
            )
        else:
            weight_scale = _outcome_weight(row, scheme, w_win, w_loss)
        if weight_scale is None:
            counts["rows_skipped_outcome"] += 1
            continue
        pairs = pairs_for_decision(row, pairing)
        if not pairs:
            counts["rows_without_pairs"] += 1
            continue
        counts["rows_used"] += 1
        for pair in pairs:
            positives.append(option_input(row, pair.positive_position, context_index))
            negatives.append(option_input(row, pair.negative_position, context_index))
            weights.append(pair.weight * weight_scale)
            counts["pairs"] += 1
    if not positives:
        raise SystemExit("no training pairs — check --behavior filter and dataset")
    return (
        np.stack(positives),
        np.stack(negatives),
        np.asarray(weights, dtype=np.float32),
        dict(counts),
    )


def collect_fold_eval(rows, behaviors: set[str], fold_game_ids: set[str], context_index) -> list[dict]:
    """Per-decision eval units: option-input matrix + behavior top-set."""
    units = []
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
        units.append(
            {
                "x": np.stack(
                    [option_input(row, pos, context_index) for pos in range(len(options))]
                ),
                "top_set": top_set,
            }
        )
    return units


def forward_scores(params: dict[str, np.ndarray], x: np.ndarray) -> np.ndarray:
    h = np.maximum(x @ params["w1"].T + params["b1"], 0.0)
    return h @ params["w2"][0]


def fold_agreement(params: dict[str, np.ndarray], units: list[dict]) -> float:
    agree = sum(
        1 for unit in units if int(np.argmax(forward_scores(params, unit["x"]))) in unit["top_set"]
    )
    return agree / len(units)


def train(
    positives: np.ndarray,
    negatives: np.ndarray,
    weights: np.ndarray,
    fold_units: list[dict],
    *,
    hidden: int = HIDDEN,
    lr: float = LR,
    batch: int = BATCH,
    max_steps: int = MAX_STEPS,
    eval_interval: int = EVAL_INTERVAL,
    seed: int = TRAIN_SEED,
) -> tuple[dict[str, np.ndarray], dict]:
    rng = np.random.default_rng(seed)
    dim = positives.shape[1]
    weights_sum = float(weights.sum())
    params = {
        "w1": (rng.standard_normal((hidden, dim)) * np.sqrt(2.0 / dim)).astype(np.float32),
        "b1": np.zeros(hidden, dtype=np.float32),
        "w2": (rng.standard_normal((1, hidden)) * np.sqrt(2.0 / hidden)).astype(np.float32),
    }
    adam_m = {k: np.zeros_like(v) for k, v in params.items()}
    adam_v = {k: np.zeros_like(v) for k, v in params.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best = {"agreement": -1.0, "step": 0, "params": {k: v.copy() for k, v in params.items()}}
    n = positives.shape[0]
    for step in range(1, max_steps + 1):
        idx = rng.integers(0, n, size=min(batch, n))
        xp, xn, w = positives[idx], negatives[idx], weights[idx]
        w = w / max(w.sum(), 1e-9)

        pre_p = xp @ params["w1"].T + params["b1"]
        pre_n = xn @ params["w1"].T + params["b1"]
        h_p, h_n = np.maximum(pre_p, 0.0), np.maximum(pre_n, 0.0)
        margin = (h_p - h_n) @ params["w2"][0]
        g = -w / (1.0 + np.exp(np.clip(margin, -30, 30)))  # dL/dmargin

        grad_w2 = (g[:, None] * (h_p - h_n)).sum(axis=0)[None, :]
        dh_p = g[:, None] * params["w2"][0][None, :] * (pre_p > 0)
        dh_n = -g[:, None] * params["w2"][0][None, :] * (pre_n > 0)
        grad_w1 = dh_p.T @ xp + dh_n.T @ xn
        grad_b1 = (dh_p + dh_n).sum(axis=0)
        grads = {"w1": grad_w1, "b1": grad_b1, "w2": grad_w2}

        for key in params:
            adam_m[key] = beta1 * adam_m[key] + (1 - beta1) * grads[key]
            adam_v[key] = beta2 * adam_v[key] + (1 - beta2) * grads[key] ** 2
            m_hat = adam_m[key] / (1 - beta1**step)
            v_hat = adam_v[key] / (1 - beta2**step)
            params[key] = params[key] - lr * m_hat / (np.sqrt(v_hat) + eps)

        if fold_units and step % eval_interval == 0:
            agreement = fold_agreement(params, fold_units)
            if agreement > best["agreement"]:
                best = {
                    "agreement": agreement,
                    "step": step,
                    "params": {k: v.copy() for k, v in params.items()},
                }

    if fold_units:
        stopping = {
            "scheme": "global_train_fold_agreement.v1",
            "chosen_step": best["step"],
            "fold_agreement": round(best["agreement"], 6),
            "fold_decisions": len(fold_units),
        }
        return best["params"], stopping
    return params, {
        "scheme": "global_train_fold_agreement.v1",
        "chosen_step": max_steps,
        "fold_agreement": None,
        "fold_decisions": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--split", default="train")
    parser.add_argument("--behavior", nargs="+", required=True)
    parser.add_argument("--label-scheme", default="imitation",
                        choices=("imitation", "outcome_weighted", "outcome_weighted_v2",
                                 "advantage_weighted", "td_advantage", "deviation_pair"))
    parser.add_argument("--w-win", type=float, default=1.0)
    parser.add_argument("--w-loss", type=float, default=0.0)
    parser.add_argument("--value-model", type=Path, default=None,
                        help="Calibrated value model (required for advantage_weighted; "
                        "its calibration gate must have PASSED).")
    parser.add_argument("--hidden", type=int, default=HIDDEN)
    parser.add_argument("--lr", type=float, default=LR)
    parser.add_argument("--batch", type=int, default=BATCH)
    parser.add_argument("--max-steps", type=int, default=MAX_STEPS)
    parser.add_argument("--eval-interval", type=int, default=EVAL_INTERVAL)
    parser.add_argument("--seed", type=int, default=TRAIN_SEED)
    parser.add_argument("--early-stop-fraction", type=float, default=0.15)
    parser.add_argument("--early-stop-seed", type=int, default=29)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--manifests-dir", type=Path, default=ROOT / "configs/features/manifests")
    args = parser.parse_args()

    dataset_manifest = json.loads(
        (args.dataset / "dataset_manifest.json").read_text(encoding="utf-8")
    )
    manifest, set_id = load_manifest(args.manifests_dir, dataset_manifest["feature_set_id"])
    state_order = [entry["name"] for entry in manifest["state"]]
    action_order = [entry["name"] for entry in manifest["action"]]
    joint_order = action_order + [entry["name"] for entry in manifest["interactions"]]
    context_index = {key: i for i, key in enumerate(CONTEXT_KEYS)}

    behaviors = set(args.behavior)
    fold_game_ids = early_stop_fold_games(
        args.dataset, args.split, behaviors, args.early_stop_fraction, args.early_stop_seed
    )
    # Exclude fold games from training (they are the stopping signal).
    train_rows = (
        row
        for row in read_rows(args.dataset, args.split)
        if row["game_id"] not in fold_game_ids
    )
    value_model = None
    value_model_meta = None
    td_advantage_map = None
    if args.label_scheme in ("advantage_weighted", "td_advantage", "deviation_pair"):
        from research.training.train_value import load_value_model

        if args.value_model is None:
            raise SystemExit(f"--label-scheme {args.label_scheme} requires --value-model")
        value_model = load_value_model(args.value_model)
        calibration = value_model["artifact"]["calibration_val"]
        # Mandatory gate (ADR-0006): no advantage weighting on an
        # uncalibrated value model.
        if calibration["ece"] > 0.05 or calibration["brier"] > 0.23:
            raise SystemExit(
                f"value model fails the calibration gate (ECE {calibration['ece']}, "
                f"Brier {calibration['brier']}) — stage rules forbid advantage weighting"
            )
        value_model_meta = {
            "path": str(args.value_model),
            "calibration_val": calibration,
            "min_weight": (
                TD_ADVANTAGE_MIN_WEIGHT
                if args.label_scheme == "td_advantage"
                else ADVANTAGE_MIN_WEIGHT
            ),
        }
        if args.label_scheme == "td_advantage":
            td_advantage_map = td_advantages(
                (
                    row
                    for row in read_rows(args.dataset, args.split)
                    if row["behavior"]["policy"] in behaviors
                    and row["game_id"] not in fold_game_ids
                ),
                value_model,
            )
            value_model_meta["td_decisions_scored"] = len(td_advantage_map)

    if args.label_scheme == "deviation_pair":
        # Deviation pairs deliberately move AWAY from v1 where exploration
        # won, so v1-agreement is the wrong stopping signal: use a fixed
        # step budget over the whole corpus and no fold early stop.
        positives, negatives, weights, counts = collect_deviation_pairs(
            (row for row in read_rows(args.dataset, args.split)),
            behaviors,
            context_index,
            value_model,
            allowed_game_ids=None,
        )
        fold_units = []
    else:
        positives, negatives, weights, counts = collect_pairs(
            train_rows,
            behaviors,
            PairingConfig(),
            context_index,
            allowed_game_ids=None,
            scheme=args.label_scheme,
            w_win=args.w_win,
            w_loss=args.w_loss,
            value_model=value_model,
            td_advantage_map=td_advantage_map,
        )
        fold_units = collect_fold_eval(
            read_rows(args.dataset, args.split), behaviors, fold_game_ids, context_index
        )

    params, stopping = train(
        positives,
        negatives,
        weights,
        fold_units,
        hidden=args.hidden,
        lr=args.lr,
        batch=args.batch,
        max_steps=args.max_steps,
        eval_interval=args.eval_interval,
        seed=args.seed,
    )

    training_meta = {
        "scheme": TRAIN_SCHEME,
        "stage_config": "research/configs/promotion/mlp_stage_v1.json",
        "dataset": str(args.dataset),
        "dataset_feature_set_id": set_id,
        "split": args.split,
        "behaviors": sorted(behaviors),
        "label_scheme": args.label_scheme,
        "w_win": args.w_win,
        "w_loss": args.w_loss,
        "value_model": value_model_meta,
        "pairing_scheme": PAIRING_SCHEME,
        "hidden": args.hidden,
        "lr": args.lr,
        "batch": args.batch,
        "max_steps": args.max_steps,
        "seed": args.seed,
        "early_stop": {
            **stopping,
            "fraction": args.early_stop_fraction,
            "fold_seed": args.early_stop_seed,
            "eval_interval_steps": args.eval_interval,
            "fold_games": len(fold_game_ids),
        },
        "counts": counts,
    }
    artifact = PolicyArtifact(
        policy_type="mlp",
        name=args.name,
        version="1.0.0",
        feature_set_id=set_id,
        params={
            "layers": [
                {
                    "weights": [[round(float(v), 8) for v in row] for row in params["w1"]],
                    "bias": [round(float(v), 8) for v in params["b1"]],
                },
                {
                    "weights": [[round(float(v), 8) for v in params["w2"][0]]],
                    "bias": [0.0],
                },
            ],
            "state_order": state_order,
            "action_order": action_order,
            "joint_order": joint_order,
            "context_keys": list(CONTEXT_KEYS),
        },
        training=training_meta,
    )
    save_policy_artifact(args.out, artifact)
    print(f"model: {args.out}")
    print(f"counts: {counts}")
    print(f"early_stop: {stopping}")

    if args.out.parent.name == "models":
        from research.records.model_records import ModelRecords
        from research.records.provenance import file_sha256

        records = ModelRecords(args.out.parent)
        evidence = {
            "training_meta": training_meta,
            "artifact_sha256": file_sha256(args.out),
            "argv": sys.argv[1:],
        }
        digest = records.store_evidence(evidence, kind="training_record")
        name = args.out.stem.replace(".policy", "")
        records.append_event(name, kind="created", status="experimental", evidence_sha256s=(digest,))
        records.regenerate_summary(name)
        print(f"experiment record: {args.out.parent / (name + '.experiment.json')}")


if __name__ == "__main__":
    main()


__all__ = ["collect_pairs", "fold_agreement", "forward_scores", "option_input", "train"]
