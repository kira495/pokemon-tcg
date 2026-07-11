"""Frozen v1 lexicographic policy behind the ScoringPolicy interface.

``pokemon_tcg_ai.policy`` is frozen (ADR-0003); this adapter is the only
module that imports it. The predictor's priority tuples are converted to
scalars by within-decision rank so that the induced ordering — including
which options tie — is preserved exactly. Combined with the selector's
``"cabt_index"`` tie mode this reproduces the legacy agent bit-for-bit
(pinned by the parity test suite).
"""

from __future__ import annotations

from ..policy import LexicographicPriorityPredictor
from .base import EncodedDecision


class LexicographicScoringPolicy:
    """Rank-as-scalar adapter over the frozen v1 predictor."""

    name = "lexicographic_v1"
    version = "1.0.0"

    def __init__(self, predictor: LexicographicPriorityPredictor | None = None) -> None:
        self.predictor = predictor or LexicographicPriorityPredictor()

    def score(self, enc: EncodedDecision) -> tuple[float, ...]:
        tuples = [self.predictor.predict(enc.state, action) for action in enc.actions]
        # Scalar = number of options this one strictly beats. Equal tuples get
        # equal scalars, so tie groups survive the conversion exactly.
        return tuple(
            float(sum(1 for other in tuples if other < mine)) for mine in tuples
        )

    def attribution(self, enc: EncodedDecision, pos: int) -> tuple[tuple[str, float], ...]:
        reasons = self.predictor.reasons(enc.state, enc.actions[pos])
        return tuple((reason, 1.0) for reason in reasons)

    def priority_tuple(self, enc: EncodedDecision, pos: int) -> tuple[float, ...]:
        """The raw v1 priority tuple (legacy trace format support)."""
        return self.predictor.predict(enc.state, enc.actions[pos])


__all__ = ["LexicographicScoringPolicy"]
