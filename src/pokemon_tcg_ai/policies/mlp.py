"""Small MLP scoring policy — pure Python, stdlib only (mlp_stage_v1).

Scores each option from the concatenation state ⊕ action ⊕ φ ⊕ context
one-hot through ReLU hidden layers to a scalar. Unlike the linear ranker,
state features do NOT cancel here: the nonlinearity lets them modulate
per-option preferences. Weights live name-free in the JSON artifact as dense
lists; the feature ORDERS are recorded and validated against the encoder
layouts at score time (ADR-0007: JSON only, never pickle; this module ships
in the Kaggle bundle, so no numpy).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .base import EncodedDecision
from .encoding import CONTEXT_KEYS


class MLPPolicy:
    name = "mlp"
    version = "1.0.0"

    def __init__(
        self,
        layers: Sequence[Mapping[str, object]],
        state_order: Sequence[str],
        action_order: Sequence[str],
        joint_order: Sequence[str],
        context_keys: Sequence[str] = CONTEXT_KEYS,
        name: str = "mlp",
        version: str = "1.0.0",
        feature_set_id: str | None = None,
    ) -> None:
        self.name = name
        self.version = version
        self.feature_set_id = feature_set_id
        self.state_order = tuple(state_order)
        self.action_order = tuple(action_order)
        self.joint_order = tuple(joint_order)
        self.context_keys = tuple(context_keys)
        self.layers: list[tuple[tuple[tuple[float, ...], ...], tuple[float, ...]]] = []
        expected = (
            len(self.state_order)
            + len(self.action_order)
            + len(self.joint_order)
            + len(self.context_keys)
        )
        for depth, layer in enumerate(layers):
            weights = tuple(tuple(float(v) for v in row) for row in layer["weights"])
            bias = tuple(float(v) for v in layer.get("bias") or [0.0] * len(weights))
            if not weights:
                raise ValueError(f"layer {depth} has no weights")
            if any(len(row) != expected for row in weights):
                raise ValueError(
                    f"layer {depth} expects input width {expected}, got rows of "
                    f"{sorted({len(row) for row in weights})}"
                )
            if len(bias) != len(weights):
                raise ValueError(f"layer {depth} bias/width mismatch")
            self.layers.append((weights, bias))
            expected = len(weights)
        if expected != 1:
            raise ValueError(f"final layer must output a scalar, got width {expected}")

    def has_head(self, context_key: str) -> bool:
        return context_key in self.context_keys

    def _forward(self, x: list[float]) -> float:
        last = len(self.layers) - 1
        for depth, (weights, bias) in enumerate(self.layers):
            out = []
            for row, b in zip(weights, bias):
                value = b + sum(w * v for w, v in zip(row, x))
                if depth != last and value < 0.0:
                    value = 0.0  # ReLU on hidden layers only
                out.append(value)
            x = out
        return x[0]

    def score(self, enc: EncodedDecision) -> tuple[float, ...]:
        if enc.joint is None:
            raise ValueError(
                "MLPPolicy requires joint feature vectors — build the "
                "DecisionEncoder with a JointFeatureEncoder"
            )
        if enc.state.names != self.state_order:
            raise ValueError("state vector layout does not match the artifact")
        if enc.context_key not in self.context_keys:
            raise ValueError(
                f"MLPPolicy has no context slot for {enc.context_key!r}; "
                f"route this context to a fallback policy instead"
            )
        onehot = [1.0 if key == enc.context_key else 0.0 for key in self.context_keys]
        state_values = list(enc.state.values)
        scores = []
        for action, joint in zip(enc.actions, enc.joint):
            if action.names != self.action_order:
                raise ValueError("action vector layout does not match the artifact")
            if joint.names != self.joint_order:
                raise ValueError("joint vector layout does not match the artifact")
            x = state_values + list(action.values) + list(joint.values) + onehot
            scores.append(self._forward(x))
        return tuple(scores)


def load_mlp_policy(artifact) -> MLPPolicy:
    params = artifact.params
    required = ("layers", "state_order", "action_order", "joint_order")
    missing = [key for key in required if not params.get(key)]
    if missing:
        raise ValueError(f"mlp artifact missing params: {', '.join(missing)}")
    return MLPPolicy(
        layers=params["layers"],
        state_order=params["state_order"],
        action_order=params["action_order"],
        joint_order=params["joint_order"],
        context_keys=params.get("context_keys") or CONTEXT_KEYS,
        name=artifact.name,
        version=artifact.version,
        feature_set_id=artifact.feature_set_id,
    )


__all__ = ["MLPPolicy", "load_mlp_policy"]
