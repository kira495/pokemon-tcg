"""Dataset-row scorers for any policy artifact type (linear or mlp).

Research-side numpy mirror of the deployed pure-Python scorers, operating on
exported dataset rows instead of EncodedDecision objects. Parity between
this mirror and the deployed forward pass is pinned by fixtures tests.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import numpy as np

from pokemon_tcg_ai.policies.encoding import CONTEXT_KEYS


RowScorer = Callable[[Mapping[str, Any]], np.ndarray]


def _linear_scorer(artifact) -> RowScorer:
    from research.training.eval_offline import weight_vector

    names = list(artifact.params["feature_order"])
    cached: dict[str, np.ndarray] = {}

    def score(row: Mapping[str, Any]) -> np.ndarray:
        context = row["context_key"]
        if context not in cached:
            cached[context] = weight_vector(artifact, context, names)
        return np.asarray(row["features"]["joint"], dtype=np.float32) @ cached[context]

    return score


def _mlp_scorer(artifact) -> RowScorer:
    params = artifact.params
    w1 = np.asarray(params["layers"][0]["weights"], dtype=np.float32)
    b1 = np.asarray(params["layers"][0]["bias"], dtype=np.float32)
    w2 = np.asarray(params["layers"][1]["weights"], dtype=np.float32)[0]
    context_keys = list(params.get("context_keys") or CONTEXT_KEYS)
    context_index = {key: i for i, key in enumerate(context_keys)}

    def score(row: Mapping[str, Any]) -> np.ndarray:
        state = np.asarray(row["features"]["state"], dtype=np.float32)
        actions = np.asarray(row["features"]["actions"], dtype=np.float32)
        joint = np.asarray(row["features"]["joint"], dtype=np.float32)
        onehot = np.zeros(len(context_keys), dtype=np.float32)
        slot = context_index.get(row["context_key"])
        if slot is not None:
            onehot[slot] = 1.0
        n = actions.shape[0]
        x = np.concatenate(
            [np.tile(state, (n, 1)), actions, joint, np.tile(onehot, (n, 1))], axis=1
        )
        h = np.maximum(x @ w1.T + b1, 0.0)
        return h @ w2

    return score


def row_scorer(artifact) -> RowScorer:
    if artifact.policy_type == "linear":
        return _linear_scorer(artifact)
    if artifact.policy_type == "mlp":
        return _mlp_scorer(artifact)
    raise ValueError(f"no dataset-row scorer for policy_type {artifact.policy_type!r}")


__all__ = ["RowScorer", "row_scorer"]
