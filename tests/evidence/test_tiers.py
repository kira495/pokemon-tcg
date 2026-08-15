from __future__ import annotations

import itertools

from pokemon_tcg_ai.evidence.tiers import (
    BEHAVIOUR_CHANGE_FLOOR,
    EXPERIMENT_FLOOR,
    EvidenceTier,
)

ASCENDING = (
    EvidenceTier.DESCRIPTIVE,
    EvidenceTier.MATCHED_ASSOCIATION,
    EvidenceTier.HELD_OUT_PREDICTIVE,
    EvidenceTier.SIMULATOR_VALIDATED,
)


def test_ladder_is_totally_ordered() -> None:
    assert [tier.rank for tier in ASCENDING] == [0, 1, 2, 3]
    for lower, higher in itertools.combinations(ASCENDING, 2):
        assert lower < higher
        assert higher > lower
        assert lower <= higher
        assert higher >= lower


def test_only_the_top_rung_is_causal() -> None:
    causal = [tier for tier in EvidenceTier if tier.is_causal]
    assert causal == [EvidenceTier.SIMULATOR_VALIDATED]


def test_at_least_compares_against_a_floor() -> None:
    assert EvidenceTier.HELD_OUT_PREDICTIVE.at_least(EvidenceTier.MATCHED_ASSOCIATION)
    assert not EvidenceTier.DESCRIPTIVE.at_least(EvidenceTier.HELD_OUT_PREDICTIVE)
    assert EvidenceTier.DESCRIPTIVE.at_least(EvidenceTier.DESCRIPTIVE)


def test_behaviour_change_requires_the_causal_rung() -> None:
    assert BEHAVIOUR_CHANGE_FLOOR is EvidenceTier.SIMULATOR_VALIDATED
    assert BEHAVIOUR_CHANGE_FLOOR.is_causal


def test_experiments_are_worth_running_below_the_causal_rung() -> None:
    """Otherwise nothing could ever be promoted to causal."""

    assert EXPERIMENT_FLOOR < BEHAVIOUR_CHANGE_FLOOR


def test_comparison_with_other_types_is_not_implemented() -> None:
    assert EvidenceTier.DESCRIPTIVE.__lt__("descriptive") is NotImplemented
