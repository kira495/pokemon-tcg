"""Primitive-prompt decision scenarios pinned from discovery-v1 evidence.

The 1,004-game campaign showed every sampled DRAW_COUNT and IS_FIRST
decision selecting index 0 at zero confidence by stable tie-break (arena job
1031df08f534... decision 2 and the 19/19 + 51/51 streaming audit).  These
scenarios assert the baseline decision itself, under option-order
permutation, so index position can never again decide a primitive prompt.
"""

from __future__ import annotations

from tests.heuristics import test_planners as planner_fixtures

from .support import run_baseline, selection_prompt


def _primitive_raw(context: int, options: list[dict]) -> dict:
    raw = planner_fixtures._raw_main([])
    raw["select"] = selection_prompt(options, context=context)
    return raw


def test_draw_count_selects_larger_value_regardless_of_order() -> None:
    for options, larger_index in (
        ([{"type": 0, "number": 1}, {"type": 0, "number": 3}], 1),
        ([{"type": 0, "number": 3}, {"type": 0, "number": 1}], 0),
    ):
        raw = _primitive_raw(38, options)
        _, baseline = run_baseline(raw)
        assert baseline.selected_indices == (larger_index,)
        assert (
            "draw_count_valued_by_card_advantage"
            in baseline.selected_assessment.reason_codes
        )


def test_draw_count_avoids_concrete_deck_out() -> None:
    raw = _primitive_raw(
        38,
        [{"type": 0, "number": 2}, {"type": 0, "number": 6}],
    )
    raw["current"]["players"][0]["deckCount"] = 4
    _, baseline = run_baseline(raw)
    assert baseline.selected_indices == (0,)


def test_is_first_follows_deck_tempo_rule_not_option_order() -> None:
    # The fixture profile has no stage-2 line and no turn-one attack
    # blueprint, so the tempo rule prefers going first in both orders.
    for options, first_index in (
        ([{"type": 1}, {"type": 2}], 0),
        ([{"type": 2}, {"type": 1}], 1),
    ):
        raw = _primitive_raw(41, options)
        _, baseline = run_baseline(raw)
        assert baseline.selected_indices == (first_index,)
        assert (
            "is_first_resolved_by_deck_tempo_rule"
            in baseline.selected_assessment.reason_codes
        )


def test_mulligan_extra_draw_is_accepted() -> None:
    for options, yes_index in (
        ([{"type": 1}, {"type": 2}], 0),
        ([{"type": 2}, {"type": 1}], 1),
    ):
        raw = _primitive_raw(42, options)
        _, baseline = run_baseline(raw)
        assert baseline.selected_indices == (yes_index,)
        assert (
            "mulligan_extra_draw_accepted"
            in baseline.selected_assessment.reason_codes
        )
