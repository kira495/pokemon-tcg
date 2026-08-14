from __future__ import annotations

from unittest.mock import patch

from pokemon_tcg_ai.heuristics import strategic_state as strategic_state_module
from pokemon_tcg_ai.heuristics.knowledge import (
    ActionWindow,
    ActionWindowQuery,
    CardSetQuery,
    build_resource_ledger,
)
from pokemon_tcg_ai.heuristics.plans import (
    PlanKind,
    ReachabilityRoute,
    ReachabilityStatus,
    RequirementUse,
)
from pokemon_tcg_ai.models import PlayerIndex, Zone
from pokemon_tcg_ai.observation import parse_observation

from tests.heuristics.test_planners import (
    _definitions,
    _in_play,
    _profile,
    _raw_main,
)


_WINDOWS = (
    ActionWindow.ATTACHMENT,
    ActionWindow.EVOLUTION,
    ActionWindow.RETREAT,
)


def _ledger(raw: dict):
    cards, _, links = _definitions()
    parsed = parse_observation(raw, definition_index=links)
    return build_resource_ledger(
        parsed,
        definitions=cards,
        controlled_profile=_profile(cards),
        controlled_player=PlayerIndex.PLAYER_0,
    )


def _window(ledger, window: ActionWindow):
    return ledger.query(
        ActionWindowQuery(
            window=window,
            owner=PlayerIndex.PLAYER_0,
        )
    )


def _all_window_options() -> list[dict]:
    return [
        {
            "type": 8,
            "area": 2,
            "index": 0,
            "inPlayArea": 5,
            "inPlayIndex": 0,
        },
        {
            "type": 9,
            "area": 2,
            "index": 0,
            "inPlayArea": 5,
            "inPlayIndex": 0,
        },
        {"type": 12},
    ]


def test_action_windows_require_cabt_legality_not_only_unused_quota():
    outside_main = _raw_main([])
    outside_main.pop("select")
    ledger = _ledger(outside_main)

    for window in _WINDOWS:
        count = _window(ledger, window)
        assert count.proven_available == 0
        assert count.possibly_available == 1
        assert count.unavailable == 0
        assert {item.code for item in count.evidence} == {
            "action_window_legality_unproven"
        }


def test_main_prompt_options_prove_exact_unused_windows_and_absence_closes_them():
    offered = _ledger(_raw_main(_all_window_options()))
    absent = _ledger(_raw_main([{"type": 14}]))

    for window in _WINDOWS:
        available = _window(offered, window)
        unavailable = _window(absent, window)
        assert available.proven_available == 1
        assert available.possibly_available == 1
        assert available.unavailable == 0
        assert unavailable.proven_available == 0
        assert unavailable.possibly_available == 0
        assert unavailable.unavailable == 1


def test_offered_cabt_windows_override_unknown_usage_flags():
    raw = _raw_main(_all_window_options())
    raw["current"]["energyAttached"] = None
    raw["current"]["retreated"] = None
    ledger = _ledger(raw)

    for window in (ActionWindow.ATTACHMENT, ActionWindow.RETREAT):
        count = _window(ledger, window)
        assert count.proven_available == 1
        assert count.possibly_available == 1
        assert count.confidence == 1.0
        assert {item.code for item in count.evidence} == {
            "action_window_offered_by_cabt"
        }

    # Evolution has no global CABT usage flag; its offered legal option is
    # sufficient evidence for the concrete target CABT exposed.
    assert _window(ledger, ActionWindow.EVOLUTION).proven_available == 1


def test_unknown_usage_flags_stay_uncertain_without_a_cabt_offer():
    raw = _raw_main([])
    raw.pop("select")
    raw["current"]["energyAttached"] = None
    raw["current"]["retreated"] = None
    ledger = _ledger(raw)

    for window in (ActionWindow.ATTACHMENT, ActionWindow.RETREAT):
        count = _window(ledger, window)
        assert count.proven_available == 0
        assert count.possibly_available == 1
        assert count.unavailable == 0
        assert count.confidence == 0.0
        assert {item.code for item in count.evidence} == {
            "action_window_usage_unknown"
        }


def test_unknown_supporter_and_stadium_quota_flags_stay_uncertain():
    raw = _raw_main([{"type": 14}])
    raw["current"]["supporterPlayed"] = None
    raw["current"]["stadiumPlayed"] = None
    ledger = _ledger(raw)

    for window in (ActionWindow.SUPPORTER, ActionWindow.STADIUM):
        count = _window(ledger, window)
        assert count.proven_available == 0
        assert count.possibly_available == 1
        assert count.unavailable == 0
        assert count.confidence == 0.0
        assert {item.code for item in count.evidence} == {
            "action_window_usage_unknown"
        }


def test_used_quota_is_unavailable_even_if_a_conflicting_option_is_present():
    raw = _raw_main(_all_window_options())
    raw["current"]["energyAttached"] = True
    raw["current"]["retreated"] = True
    ledger = _ledger(raw)

    for window in (ActionWindow.ATTACHMENT, ActionWindow.RETREAT):
        count = _window(ledger, window)
        assert count.proven_available == 0
        assert count.possibly_available == 0
        assert count.unavailable == 1
        assert {item.code for item in count.evidence} == {
            "action_window_quota_used"
        }


def test_each_actor_plans_and_obligations_use_its_observer_ledger():
    cards, index, links = _definitions()
    parsed = parse_observation(
        _raw_main([{"type": 14}]),
        definition_index=links,
    )
    real_build_plans = strategic_state_module.build_plans
    real_build_obligations = strategic_state_module.build_obligations
    plan_calls: list[tuple[PlayerIndex, object]] = []
    obligation_calls: list[tuple[tuple[PlayerIndex, ...], object]] = []

    def capture_plans(*args, **kwargs):
        plan_calls.append((kwargs["actor"], kwargs["ledger"]))
        return real_build_plans(*args, **kwargs)

    def capture_obligations(plans, ledger):
        obligation_calls.append(
            (tuple(sorted({plan.actor for plan in plans}, key=int)), ledger)
        )
        return real_build_obligations(plans, ledger)

    with (
        patch.object(
            strategic_state_module,
            "build_plans",
            side_effect=capture_plans,
        ),
        patch.object(
            strategic_state_module,
            "build_obligations",
            side_effect=capture_obligations,
        ),
    ):
        state = strategic_state_module.build_strategic_state(
            parsed,
            definitions=index,
            controlled_deck_profile=_profile(cards),
            root_player=PlayerIndex.PLAYER_0,
        )

    assert [(actor, ledger) for actor, ledger in plan_calls] == [
        (PlayerIndex.PLAYER_0, state.resource_ledgers[0]),
        (PlayerIndex.PLAYER_1, state.resource_ledgers[1]),
    ]
    assert [ledger for _, ledger in obligation_calls] == [
        state.resource_ledgers[0],
        state.resource_ledgers[1],
    ]
    assert all(
        not actors or actors == (PlayerIndex(index),)
        for index, (actors, _) in enumerate(obligation_calls)
    )

    root_private_hand = CardSetQuery(
        card_ids=frozenset({300}),
        owner=PlayerIndex.PLAYER_0,
        allowed_zones=frozenset({Zone.HAND}),
    )
    assert state.resource_ledgers[0].query(
        root_private_hand
    ).proven_available == 1
    assert state.resource_ledgers[1].query(
        root_private_hand
    ).proven_available == 0


def test_opponent_plan_cannot_consume_root_switch_prompt_agency():
    cards, index, links = _definitions()
    raw = _raw_main([])
    raw["current"]["players"][1]["bench"] = [
        _in_play(101, 5, player=1, energy=True)
    ]
    raw["select"].update(
        {
            "type": 1,
            "context": 3,
            "option": [
                {
                    "type": 3,
                    "area": 5,
                    "index": 0,
                    "playerIndex": 1,
                }
            ],
        }
    )
    parsed = parse_observation(raw, definition_index=links)
    assert parsed.actionable_prompt is not None

    state = strategic_state_module.build_strategic_state(
        parsed,
        definitions=index,
        controlled_deck_profile=_profile(cards),
        root_player=PlayerIndex.PLAYER_0,
    )
    opponent_plan = next(
        plan
        for plan in state.plans
        if plan.actor == PlayerIndex.PLAYER_1
        and plan.kind == PlanKind.PREPARE_NEXT_ATTACKER
        and "card:101:serial:5" in plan.target_entities
    )
    movement = next(
        requirement
        for requirement in opponent_plan.requirements
        if requirement.use == RequirementUse.MOVE_TO_ACTIVE
    )

    assert movement.reachability is not None
    assert movement.reachability.status == ReachabilityStatus.UNKNOWN
    assert ReachabilityRoute.SWITCH_SELECTION not in movement.reachability.routes
    assert (
        "matching_current_cabt_switch_target"
        not in movement.reachability.evidence
    )
