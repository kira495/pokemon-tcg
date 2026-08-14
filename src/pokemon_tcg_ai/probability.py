"""Shared immutable probability contracts.

This module intentionally sits below both heuristics and search.  A probability
interval is evidence, not a policy score, and callers must keep the authority
that produced it beside the value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass


PROBABILITY_REL_TOLERANCE = 1e-12
PROBABILITY_ABS_TOLERANCE = 1e-12


@dataclass(frozen=True, kw_only=True)
class ProbabilityBound:
    """An explicit probability interval; exact results have equal endpoints."""

    lower: float
    upper: float

    def __post_init__(self) -> None:
        if any(
            isinstance(value, bool)
            or not isinstance(value, (int, float))
            for value in (self.lower, self.upper)
        ):
            raise ValueError("probability bounds must be finite real numbers")
        lower = float(self.lower)
        upper = float(self.upper)
        if (
            not math.isfinite(lower)
            or not math.isfinite(upper)
            or not 0.0 <= lower <= upper <= 1.0
        ):
            raise ValueError(
                "probability bounds must satisfy 0 <= lower <= upper <= 1"
            )
        object.__setattr__(self, "lower", lower)
        object.__setattr__(self, "upper", upper)

    @classmethod
    def exact(cls, probability: float) -> ProbabilityBound:
        if isinstance(probability, bool) or not isinstance(
            probability,
            (int, float),
        ):
            raise ValueError("exact probability must be a finite real number")
        value = float(probability)
        if not math.isfinite(value):
            raise ValueError("exact probability must be a finite real number")
        if -PROBABILITY_ABS_TOLERANCE <= value < 0.0:
            value = 0.0
        elif 1.0 < value <= 1.0 + PROBABILITY_ABS_TOLERANCE:
            value = 1.0
        return cls(lower=value, upper=value)

    @property
    def is_exact(self) -> bool:
        return math.isclose(
            self.lower,
            self.upper,
            rel_tol=PROBABILITY_REL_TOLERANCE,
            abs_tol=PROBABILITY_ABS_TOLERANCE,
        )


__all__ = [
    "PROBABILITY_ABS_TOLERANCE",
    "PROBABILITY_REL_TOLERANCE",
    "ProbabilityBound",
]
