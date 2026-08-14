from __future__ import annotations

from collections import Counter
from math import comb

import pytest

from pokemon_tcg_ai.heuristics import (
    ControlledDeckBelief,
    DrawRequirement,
    probability_by_deadline,
)
from pokemon_tcg_ai.models import PlayerIndex


def _belief(
    unknown: dict[int, int],
    *,
    hand: dict[int, int] | None = None,
    known_positions: dict[int, int] | None = None,
    deck_size: int | None = None,
    prize_size: int = 0,
) -> ControlledDeckBelief:
    hand_counts = Counter(hand or {})
    position_counts = Counter((known_positions or {}).values())
    known_total = 60 - sum(unknown.values())
    known_counts = Counter({99_999: known_total})
    known_counts.update(hand_counts)
    known_counts.update(position_counts)
    # Hand/top cards are part of the known 60, so reduce the filler count.
    known_counts[99_999] -= sum(hand_counts.values()) + sum(position_counts.values())
    submitted = Counter(unknown)
    submitted.update(known_counts)
    resolved_deck_size = (
        sum(unknown.values()) + sum(position_counts.values())
        if deck_size is None
        else deck_size
    )
    return ControlledDeckBelief(
        player=PlayerIndex.PLAYER_0,
        submitted_counts=submitted,
        known_counts=known_counts,
        unknown_counts=Counter(unknown),
        current_hand_counts=hand_counts,
        known_deck_positions=known_positions or {},
        deck_size=resolved_deck_size,
        prize_size=prize_size,
        unknown_zone_sizes={
            "deck": sum(unknown.values()) - prize_size,
            "prize": prize_size,
            "hand": 0,
            "attachments": 0,
        },
        diagnostics=(),
        fingerprint="belief:test",
    )


def test_exact_hypergeometric_raw_draw_probability() -> None:
    belief = _belief({1: 4, 2: 6})
    estimate = probability_by_deadline(
        belief,
        (DrawRequirement(requirement_id="target", accepted_card_ids=frozenset({1})),),
        guaranteed_draws=2,
    )
    expected = 1.0 - comb(6, 2) / comb(10, 2)
    assert estimate.exact
    assert estimate.lower_probability == pytest.approx(expected)
    assert estimate.upper_probability == pytest.approx(expected)


def test_prize_uncertainty_is_part_of_the_unknown_pool() -> None:
    belief = _belief({1: 4, 2: 6}, deck_size=4, prize_size=6)
    estimate = probability_by_deadline(
        belief,
        (DrawRequirement(requirement_id="target", accepted_card_ids=frozenset({1})),),
        guaranteed_draws=1,
    )
    assert estimate.exact
    assert estimate.lower_probability == pytest.approx(0.4)


def test_exact_multivariate_multi_piece_requirement() -> None:
    belief = _belief({1: 2, 2: 2, 3: 6})
    estimate = probability_by_deadline(
        belief,
        (
            DrawRequirement(requirement_id="piece-a", accepted_card_ids=frozenset({1})),
            DrawRequirement(requirement_id="piece-b", accepted_card_ids=frozenset({2})),
        ),
        guaranteed_draws=2,
    )
    assert estimate.lower_probability == pytest.approx(4 / comb(10, 2))


def test_overlapping_satisfiers_cannot_double_spend_one_physical_card() -> None:
    belief = _belief({1: 1, 2: 1, 3: 8})
    requirements = (
        DrawRequirement(
            requirement_id="flexible-piece",
            accepted_card_ids=frozenset({1, 2}),
        ),
        DrawRequirement(
            requirement_id="specific-piece",
            accepted_card_ids=frozenset({1}),
        ),
    )
    one_draw = probability_by_deadline(
        belief,
        requirements,
        guaranteed_draws=1,
    )
    two_draws = probability_by_deadline(
        belief,
        requirements,
        guaranteed_draws=2,
    )
    assert one_draw.lower_probability == 0.0
    assert two_draws.lower_probability == pytest.approx(1 / comb(10, 2))


def test_known_top_deck_and_current_hand_are_deterministic_inputs() -> None:
    top = _belief(
        {2: 10},
        known_positions={0: 1},
        deck_size=11,
    )
    top_estimate = probability_by_deadline(
        top,
        (DrawRequirement(requirement_id="known-top", accepted_card_ids=frozenset({1})),),
        guaranteed_draws=1,
    )
    assert top_estimate.exact
    assert top_estimate.known_draw_cards == (1,)
    assert top_estimate.lower_probability == 1.0

    in_hand = _belief({2: 10}, hand={1: 1})
    hand_estimate = probability_by_deadline(
        in_hand,
        (DrawRequirement(requirement_id="held", accepted_card_ids=frozenset({1})),),
        guaranteed_draws=0,
    )
    assert hand_estimate.lower_probability == 1.0


def test_enumeration_bound_returns_interval_and_diagnostic() -> None:
    belief = _belief({card_id: 2 for card_id in range(1, 11)})
    estimate = probability_by_deadline(
        belief,
        (
            DrawRequirement(
                requirement_id="several-outs",
                accepted_card_ids=frozenset({1, 2, 3}),
                quantity=2,
            ),
        ),
        guaranteed_draws=5,
        maximum_outcomes=1,
    )
    assert not estimate.exact
    assert estimate.lower_probability <= estimate.upper_probability
    assert estimate.lower_probability != estimate.upper_probability
    assert "multivariate_enumeration_bound_exhausted" in estimate.diagnostics
