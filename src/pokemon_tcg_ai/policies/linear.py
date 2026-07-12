"""Context-conditioned linear scoring policy — pure Python, stdlib only.

Deployment target for the pairwise-trained ranker: for a linear model,
pairwise training and pointwise inference coincide, so inference is one dot
product per option over φ(s, a, context). Weights are name-keyed in the JSON
artifact and resolved to φ positions once at load; unknown feature names or a
feature-set mismatch are hard errors (ADR-0007).
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from .base import EncodedDecision


DEFAULT_CONTEXT = "__default__"


class LinearPolicy:
    name = "linear"
    version = "1.0.0"

    def __init__(
        self,
        contexts: Mapping[str, Mapping[str, float]],
        feature_order: Sequence[str],
        name: str = "linear",
        version: str = "1.0.0",
        feature_set_id: str | None = None,
    ) -> None:
        self.name = name
        self.version = version
        self.feature_set_id = feature_set_id
        self.feature_order = tuple(feature_order)
        position = {feature_name: index for index, feature_name in enumerate(self.feature_order)}
        self.context_weights: dict[str, tuple[tuple[int, float], ...]] = {}
        for context, weights in contexts.items():
            resolved = []
            for feature_name, weight in weights.items():
                if feature_name not in position:
                    raise ValueError(
                        f"context {context!r} references unknown feature {feature_name!r}"
                    )
                resolved.append((position[feature_name], float(weight)))
            self.context_weights[context] = tuple(sorted(resolved))

    def has_head(self, context_key: str) -> bool:
        """True when this context has a usable (non-empty) learned head."""
        head = self.context_weights.get(context_key)
        if head:
            return True
        return bool(self.context_weights.get(DEFAULT_CONTEXT))

    def _weights_for(self, context_key: str) -> tuple[tuple[int, float], ...]:
        head = self.context_weights.get(context_key)
        if head:
            return head
        default = self.context_weights.get(DEFAULT_CONTEXT)
        if default:
            return default
        # Never silently score zeros: a missing OR empty head is a routing
        # error — a hybrid policy must send this context to its fallback.
        kind = "empty" if context_key in self.context_weights else "missing"
        raise ValueError(
            f"LinearPolicy has no usable head for context {context_key!r} ({kind}); "
            f"route this context to a fallback policy instead of scoring it"
        )

    def score(self, enc: EncodedDecision) -> tuple[float, ...]:
        if enc.joint is None:
            raise ValueError(
                "LinearPolicy requires joint feature vectors — build the "
                "DecisionEncoder with a JointFeatureEncoder"
            )
        weights = self._weights_for(enc.context_key)
        scores = []
        for vector in enc.joint:
            if vector.names != self.feature_order:
                raise ValueError(
                    "joint vector layout does not match the artifact's feature order"
                )
            values = vector.values
            scores.append(sum(weight * values[index] for index, weight in weights))
        return tuple(scores)

    def attribution(self, enc: EncodedDecision, pos: int) -> tuple[tuple[str, float], ...]:
        if enc.joint is None:
            return ()
        values = enc.joint[pos].values
        contributions = [
            (self.feature_order[index], weight * values[index])
            for index, weight in self._weights_for(enc.context_key)
            if weight * values[index] != 0.0
        ]
        contributions.sort(key=lambda pair: abs(pair[1]), reverse=True)
        return tuple(contributions[:8])


def load_linear_policy(artifact) -> LinearPolicy:
    params = artifact.params
    contexts = params.get("contexts")
    feature_order = params.get("feature_order")
    if not isinstance(contexts, Mapping) or not feature_order:
        raise ValueError("linear artifact missing params.contexts / params.feature_order")
    return LinearPolicy(
        contexts=contexts,
        feature_order=feature_order,
        name=artifact.name,
        version=artifact.version,
        feature_set_id=artifact.feature_set_id,
    )


__all__ = ["DEFAULT_CONTEXT", "LinearPolicy", "load_linear_policy"]
