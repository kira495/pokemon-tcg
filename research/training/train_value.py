"""Calibrated state-value model (value_model_stage_v1, ADR-0006 level 5).

Logistic regression over the state features predicting P(acting seat wins)
under iut.v2 outcome labels (verified opponent-error survivals are wins).
Research-side only: numpy training, JSON artifact, never deployed — its one
consumer is advantage weighting in train_mlp, and that consumer is gated on
the MANDATORY calibration report this trainer emits (val reliability curve,
ECE, Brier).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research.training.train_linear import read_rows


WIN_RESULTS = frozenset({"clean_win", "opponent_error"})
LOSS_RESULTS = frozenset({"clean_loss", "our_error"})


def outcome_label(row: dict) -> int | None:
    result = (row.get("outcome") or {}).get("result")
    if result in WIN_RESULTS:
        return 1
    if result in LOSS_RESULTS:
        return 0
    return None


def collect_states(dataset_dir: Path, split: str, behaviors: set[str] | None) -> tuple[np.ndarray, np.ndarray, int]:
    xs, ys = [], []
    skipped = 0
    for row in read_rows(dataset_dir, split):
        if behaviors is not None and row["behavior"]["policy"] not in behaviors:
            continue
        label = outcome_label(row)
        if label is None:
            skipped += 1
            continue
        xs.append(np.asarray(row["features"]["state"], dtype=np.float32))
        ys.append(label)
    return np.stack(xs), np.asarray(ys, dtype=np.float32), skipped


def standardize(x: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std[std < 1e-6] = 1.0
    return (x - mean) / std, mean, std


def train_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    l2: float = 1e-4,
    epochs: int = 2000,
    lr: float = 0.05,
    seed: int = 47,
) -> tuple[np.ndarray, float]:
    rng = np.random.default_rng(seed)
    dim = x.shape[1]
    w = np.zeros(dim, dtype=np.float32)
    b = 0.0
    m = np.zeros(dim + 1)
    v = np.zeros(dim + 1)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n = x.shape[0]
    for step in range(1, epochs + 1):
        p = 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -30, 30)))
        err = (p - y) / n
        grad_w = x.T @ err + 2 * l2 * w
        grad_b = err.sum()
        grad = np.concatenate([grad_w, [grad_b]])
        m = beta1 * m + (1 - beta1) * grad
        v = beta2 * v + (1 - beta2) * grad * grad
        m_hat = m / (1 - beta1**step)
        v_hat = v / (1 - beta2**step)
        update = lr * m_hat / (np.sqrt(v_hat) + eps)
        w = w - update[:-1].astype(np.float32)
        b = float(b - update[-1])
    return w, b


def predict(w: np.ndarray, b: float, x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-np.clip(x @ w + b, -30, 30)))


def calibration_report(p: np.ndarray, y: np.ndarray, bins: int = 10) -> dict:
    edges = np.linspace(0.0, 1.0, bins + 1)
    rows = []
    ece = 0.0
    for i in range(bins):
        mask = (p >= edges[i]) & (p < edges[i + 1] if i < bins - 1 else p <= edges[i + 1])
        count = int(mask.sum())
        if count == 0:
            rows.append({"bin": [float(edges[i]), float(edges[i + 1])], "count": 0})
            continue
        mean_predicted = float(p[mask].mean())
        empirical = float(y[mask].mean())
        ece += (count / len(p)) * abs(mean_predicted - empirical)
        rows.append(
            {
                "bin": [float(edges[i]), float(edges[i + 1])],
                "count": count,
                "mean_predicted": round(mean_predicted, 4),
                "empirical_win_rate": round(empirical, 4),
            }
        )
    return {
        "bins": rows,
        "ece": round(float(ece), 6),
        "brier": round(float(((p - y) ** 2).mean()), 6),
        "base_rate": round(float(y.mean()), 6),
        "n": int(len(p)),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, required=True)
    parser.add_argument("--behavior", nargs="*", default=None, help="Default: all behaviors.")
    parser.add_argument("--l2", type=float, default=1e-4)
    parser.add_argument("--epochs", type=int, default=2000)
    parser.add_argument("--lr", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=47)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()

    behaviors = set(args.behavior) if args.behavior else None
    x_train, y_train, skipped_train = collect_states(args.dataset, "train", behaviors)
    x_val, y_val, _ = collect_states(args.dataset, "val", behaviors)
    x_std, mean, std = standardize(x_train)
    w, b = train_logistic(x_std, y_train, l2=args.l2, epochs=args.epochs, lr=args.lr, seed=args.seed)

    p_val = predict(w, b, (x_val - mean) / std)
    report = calibration_report(p_val, y_val)
    p_train = predict(w, b, x_std)
    report_train = calibration_report(p_train, y_train)

    dataset_manifest = json.loads((args.dataset / "dataset_manifest.json").read_text(encoding="utf-8"))
    artifact = {
        "value_model_schema": 1,
        "name": args.name,
        "kind": "state_value_logistic",
        "feature_set_id": dataset_manifest["feature_set_id"],
        "outcome_semantics": "iut.v2 (clean_win + verified opponent_error survivals = win)",
        "params": {
            "weights": [round(float(v), 8) for v in w],
            "bias": round(float(b), 8),
            "mean": [round(float(v), 8) for v in mean],
            "std": [round(float(v), 8) for v in std],
        },
        "training": {
            "dataset": str(args.dataset),
            "behaviors": sorted(behaviors) if behaviors else "all",
            "l2": args.l2,
            "epochs": args.epochs,
            "lr": args.lr,
            "seed": args.seed,
            "train_rows": int(len(y_train)),
            "rows_skipped_no_outcome": skipped_train,
        },
        "calibration_val": report,
        "calibration_train": report_train,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(artifact, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(f"value model: {args.out}")
    print(f"train rows: {len(y_train)} (base rate {report_train['base_rate']})")
    print(f"VAL calibration: ECE={report['ece']} Brier={report['brier']} n={report['n']}")


def load_value_model(path: str | Path) -> dict:
    artifact = json.loads(Path(path).read_text(encoding="utf-8"))
    params = artifact["params"]
    return {
        "artifact": artifact,
        "w": np.asarray(params["weights"], dtype=np.float32),
        "b": float(params["bias"]),
        "mean": np.asarray(params["mean"], dtype=np.float32),
        "std": np.asarray(params["std"], dtype=np.float32),
    }


def value_of_state(model: dict, state: np.ndarray) -> float:
    x = (state - model["mean"]) / model["std"]
    return float(1.0 / (1.0 + np.exp(-np.clip(x @ model["w"] + model["b"], -30, 30))))


if __name__ == "__main__":
    main()


__all__ = [
    "calibration_report",
    "collect_states",
    "load_value_model",
    "outcome_label",
    "predict",
    "train_logistic",
    "value_of_state",
]
