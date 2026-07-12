"""Pairwise training-example construction (roadmap D.1, addendum §3).

Rules, all enforced here and unit-tested:

* Each decision contributes total weight 1 regardless of legal-action count.
* Semantic-duplicate options (equal canonical identity digests) collapse into
  equivalence classes first; no pair ever crosses members of one class.
* Tie-aware labels: the positive side T is the behavior policy's whole top
  tie group when scores are available (equal top scores), else the chosen
  set. Pairs are (t in T) x (r in R = other classes); none within T.
* Pair weights: ``context_multiplier / (|T| * |R̂|)`` — summing to the
  context multiplier per decision. Under negative sampling R̂ replaces R.
* Negative sampling above ``max_negatives`` classes: the behavior runner-up
  (hardest negative, when scores exist) + uniform draws, seeded by
  SHA-256(decision_id). This is a HARD-NEGATIVE-MIXTURE objective, not an
  unbiased uniform one — recorded in the dataset/training manifests.
* Forced decisions (one equivalence class) are excluded from ranking loss.
* Multi-select: T = chosen classes, same construction (1/(|S| x |R̂|)).
"""

from __future__ import annotations

import hashlib
import random
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass


PAIRING_SCHEME = "tie_aware_hard_negative_mixture.v1"


@dataclass(frozen=True)
class Pair:
    decision_id: str
    context_key: str
    positive_position: int   # option position (into features.joint / options)
    negative_position: int
    weight: float


@dataclass(frozen=True)
class PairingConfig:
    max_negatives: int = 8
    context_multipliers: Mapping[str, float] | None = None  # default 1.0 each

    def multiplier(self, context_key: str) -> float:
        if self.context_multipliers is None:
            return 1.0
        return float(self.context_multipliers.get(context_key, 1.0))


def _equivalence_classes(digests: Sequence[str]) -> list[list[int]]:
    """Group option positions by identity digest, preserving first-seen order."""
    by_digest: dict[str, list[int]] = {}
    order: list[str] = []
    for position, digest in enumerate(digests):
        if digest not in by_digest:
            by_digest[digest] = []
            order.append(digest)
        by_digest[digest].append(position)
    return [by_digest[digest] for digest in order]


def _positive_classes(
    classes: list[list[int]],
    chosen_positions: set[int],
    scores: Sequence[float] | None,
) -> list[int]:
    """Class indices forming T. With behavior scores: the top tie group
    (any class whose representative holds the max score). Without: classes
    containing a chosen option."""
    if scores:
        top = max(scores)
        return [
            class_index
            for class_index, members in enumerate(classes)
            if any(scores[position] == top for position in members)
        ]
    return [
        class_index
        for class_index, members in enumerate(classes)
        if any(position in chosen_positions for position in members)
    ]


def pairs_for_decision(row: Mapping, config: PairingConfig = PairingConfig()) -> list[Pair]:
    options = row["options"]
    digests = [option["identity_digest"] for option in options]
    classes = _equivalence_classes(digests)
    if len(classes) <= 1:
        return []  # forced decision: excluded from ranking loss

    index_to_position = {option["index"]: position for position, option in enumerate(options)}
    chosen_positions = {
        index_to_position[index]
        for index in row["behavior"]["chosen_indices"]
        if index in index_to_position
    }
    if not chosen_positions:
        return []

    scores = row["behavior"].get("scores")
    positive_class_indices = _positive_classes(classes, chosen_positions, scores)
    if not positive_class_indices or len(positive_class_indices) == len(classes):
        return []  # nothing rejected (all options tied/chosen): no signal

    negative_class_indices = [
        class_index
        for class_index in range(len(classes))
        if class_index not in set(positive_class_indices)
    ]

    negative_class_indices = _sample_negatives(
        row, classes, negative_class_indices, scores, config.max_negatives
    )

    weight = config.multiplier(str(row["context_key"])) / (
        len(positive_class_indices) * len(negative_class_indices)
    )
    decision_id = str(row["decision_id"])
    context_key = str(row["context_key"])
    return [
        Pair(
            decision_id=decision_id,
            context_key=context_key,
            positive_position=classes[positive_class][0],
            negative_position=classes[negative_class][0],
            weight=weight,
        )
        for positive_class in positive_class_indices
        for negative_class in negative_class_indices
    ]


def _sample_negatives(
    row: Mapping,
    classes: list[list[int]],
    negative_class_indices: list[int],
    scores: Sequence[float] | None,
    max_negatives: int,
) -> list[int]:
    if len(negative_class_indices) <= max_negatives:
        return negative_class_indices
    seed = int(hashlib.sha256(str(row["decision_id"]).encode("utf-8")).hexdigest()[:12], 16)
    rng = random.Random(seed)
    kept: list[int] = []
    remaining = list(negative_class_indices)
    if scores:
        # Hardest negative: the highest-scored rejected class.
        hardest = max(remaining, key=lambda ci: max(scores[p] for p in classes[ci]))
        kept.append(hardest)
        remaining.remove(hardest)
    while len(kept) < max_negatives and remaining:
        pick = rng.randrange(len(remaining))
        kept.append(remaining.pop(pick))
    return sorted(kept)


def build_pairs(
    rows: Iterable[Mapping],
    config: PairingConfig = PairingConfig(),
) -> Iterator[Pair]:
    for row in rows:
        yield from pairs_for_decision(row, config)


__all__ = ["Pair", "PairingConfig", "PAIRING_SCHEME", "build_pairs", "pairs_for_decision"]
