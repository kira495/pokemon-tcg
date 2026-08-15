"""Deterministic and stochastic action selection with unbiased tie-breaking.

Tie-break modes (ADR-0004):

* ``"cabt_index"`` — legacy: ties resolve to the lowest CABT option index.
  Reserved for the frozen v1 baseline so its historical behavior is
  bit-for-bit reproducible.
* ``"stable"`` — production default: ties ordered by the SHA-256 digest of
  each option's canonical semantic identity, so equal-scored options do not
  inherit CABT presentation order. Identical duplicates (equal digests) fall
  back to option index, which is behaviorally irrelevant.
* ``"seeded"`` — exploration/measurement: ties shuffled by a seeded RNG whose
  seed is a SHA-256 digest over (seed_key, seat, decision ordinal, sorted
  identity digests). Python's ``hash()`` is never used — it is process-salted
  for strings.

``temperature > 0`` switches to softmax sampling over all options and records
per-option probabilities (required for any later off-policy use).
"""

from __future__ import annotations

import hashlib
import math
import random

from .base import (
    ActionSelection,
    EncodedDecision,
    PROPENSITY_DETERMINISTIC,
    PROPENSITY_INITIAL_DISTRIBUTION,
    PROPENSITY_SINGLE_DRAW,
    SamplerInfo,
)


TIE_BREAK_CABT_INDEX = "cabt_index"
TIE_BREAK_STABLE = "stable"
TIE_BREAK_SEEDED = "seeded"

TIE_BREAK_MODES = (TIE_BREAK_CABT_INDEX, TIE_BREAK_STABLE, TIE_BREAK_SEEDED)


class ActionSelector:
    def __init__(
        self,
        tie_break: str = TIE_BREAK_STABLE,
        temperature: float = 0.0,
        seed_key: str = "",
    ) -> None:
        if tie_break not in TIE_BREAK_MODES:
            raise ValueError(f"unknown tie_break {tie_break!r}; expected one of {TIE_BREAK_MODES}")
        if temperature < 0.0:
            raise ValueError("temperature must be >= 0")
        self.tie_break = tie_break
        self.temperature = temperature
        self.seed_key = seed_key

    def select(
        self,
        enc: EncodedDecision,
        scores: tuple[float, ...],
        decision_ordinal: int,
    ) -> ActionSelection:
        if len(scores) != len(enc.options):
            raise ValueError(f"got {len(scores)} scores for {len(enc.options)} options")
        if not enc.options:
            raise ValueError("cannot select from an empty option list")

        count = max(1, min(enc.max_count, len(enc.options))) if enc.max_count else 1

        if self.temperature > 0.0:
            return self._sample(enc, scores, decision_ordinal, count)

        order = self._deterministic_order(enc, scores, decision_ordinal)
        top_score = scores[order[0]]
        tie_group_size = sum(1 for score in scores if score == top_score)
        seed_digest = (
            self._seed_digest(enc, decision_ordinal) if self.tie_break == TIE_BREAK_SEEDED else None
        )
        return ActionSelection(
            indices=tuple(order[:count]),
            scores=scores,
            probabilities=None,
            sampler=SamplerInfo(
                mode=self.tie_break,
                temperature=0.0,
                seed_digest=seed_digest,
                tie_group_size=tie_group_size,
                propensity_semantics=PROPENSITY_DETERMINISTIC,
            ),
        )

    def _deterministic_order(
        self,
        enc: EncodedDecision,
        scores: tuple[float, ...],
        decision_ordinal: int,
    ) -> list[int]:
        positions = list(range(len(enc.options)))
        if self.tie_break == TIE_BREAK_CABT_INDEX:
            return sorted(positions, key=lambda p: (-scores[p], enc.options[p].index))
        if self.tie_break == TIE_BREAK_STABLE:
            return sorted(
                positions,
                key=lambda p: (-scores[p], enc.identity_digests[p], enc.options[p].index),
            )
        # seeded: shuffle within equal-score groups.
        rng = random.Random(int(self._seed_digest(enc, decision_ordinal), 16))
        jitter = {p: rng.random() for p in positions}
        return sorted(positions, key=lambda p: (-scores[p], jitter[p]))

    def _sample(
        self,
        enc: EncodedDecision,
        scores: tuple[float, ...],
        decision_ordinal: int,
        count: int,
    ) -> ActionSelection:
        rng = random.Random(int(self._seed_digest(enc, decision_ordinal), 16))
        max_score = max(scores)
        weights = [math.exp((score - max_score) / self.temperature) for score in scores]
        total = sum(weights)
        probabilities = tuple(weight / total for weight in weights)

        chosen: list[int] = []
        remaining = list(range(len(enc.options)))
        remaining_weights = list(weights)
        for _ in range(count):
            pick = rng.choices(range(len(remaining)), weights=remaining_weights, k=1)[0]
            chosen.append(remaining.pop(pick))
            remaining_weights.pop(pick)
        return ActionSelection(
            indices=tuple(chosen),
            scores=scores,
            probabilities=probabilities,
            sampler=SamplerInfo(
                mode="softmax",
                temperature=self.temperature,
                seed_digest=self._seed_digest(enc, decision_ordinal),
                tie_group_size=1,
                # For a single draw the stored vector IS the selection
                # probability; for maxCount > 1 it is only the first draw's
                # distribution — never the set propensity (addendum §11).
                propensity_semantics=(
                    PROPENSITY_SINGLE_DRAW if count == 1 else PROPENSITY_INITIAL_DISTRIBUTION
                ),
            ),
        )

    def _seed_digest(self, enc: EncodedDecision, decision_ordinal: int) -> str:
        payload = "|".join(
            (
                self.seed_key,
                str(enc.seat),
                str(decision_ordinal),
                *sorted(enc.identity_digests),
            )
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()[:16]


__all__ = [
    "ActionSelector",
    "TIE_BREAK_CABT_INDEX",
    "TIE_BREAK_MODES",
    "TIE_BREAK_SEEDED",
    "TIE_BREAK_STABLE",
]
