from __future__ import annotations

from dataclasses import replace

import pytest

from pokemon_tcg_ai.heuristics.contracts import MechanicRole
from pokemon_tcg_ai.heuristics.knowledge import (
    ActionWindow,
    ActionWindowQuery,
    CardSetQuery,
    EnergyResourceQuery,
    EvolutionPathQuery,
    QuantityBasis,
    ResourceCount,
)
from pokemon_tcg_ai.heuristics.planners import acquisition_impact
from pokemon_tcg_ai.heuristics.plans import (
    GoalProofAuthority,
    PlanKind,
    PlanStatus,
    ReachabilityRoute,
    ReachabilityStatus,
    Requirement,
    RequirementUse,
    SemanticDeadline,
    assess_requirement_reachability,
    create_goal_certificate,
    estimate_plan_deadline_probability,
    goal_transition_reachability_strength,
    reachability_selection_strength,
)
from pokemon_tcg_ai.models import CardReference, EnergyType, PlayerIndex, Zone

from tests.heuristics import test_phase6_planners as phase6
from tests.heuristics.test_deck_probability import _belief
from tests.heuristics.test_planners import _card, _context, _raw_main


def _bench_attack_plan(context):
    return next(
        plan
        for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
        if "card:101:serial:2" in plan.target_entities
    )


def _active_attack_plan(context):
    return next(
        plan
        for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
        if "card:100:serial:1" in plan.target_entities
    )


def test_matching_attach_option_is_an_exact_typed_target_route():
    raw = _raw_main(
        [
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 5,
                "inPlayIndex": 0,
            },
            {"type": 12},
        ]
    )
    _, context = _context(raw)
    requirement = next(
        item
        for item in _bench_attack_plan(context).requirements
        if isinstance(item.resource_query, EnergyResourceQuery)
    )

    assert requirement.use == RequirementUse.ATTACH_TO_POKEMON
    assert requirement.target is not None
    assert requirement.target.serial == 2
    assert requirement.reachability is not None
    assert (
        requirement.reachability.status
        == ReachabilityStatus.GUARANTEED_BY_DEADLINE
    )
    assert requirement.reachability.routes == (
        ReachabilityRoute.MANUAL_ATTACHMENT,
    )
    assert tuple(
        dependency.provider_id
        for dependency in requirement.reachability.route_dependencies
    ) == ("card:300:serial:3",)


def test_one_manual_window_cannot_satisfy_two_current_energy_units():
    raw = _raw_main(
        [
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 5,
                "inPlayIndex": 0,
            },
            {"type": 12},
        ]
    )
    _, context = _context(
        raw,
        bench_cost=(EnergyType.FIRE, EnergyType.FIRE),
    )
    requirement = next(
        item
        for item in _bench_attack_plan(context).requirements
        if isinstance(item.resource_query, EnergyResourceQuery)
    )

    assert requirement.quantity == 2
    assert requirement.reachability is not None
    assert (
        requirement.reachability.status
        == ReachabilityStatus.UNREACHABLE_BY_DEADLINE
    )
    assert requirement.reachability.guaranteed_quantity == 1
    assert requirement.reachability.possible_quantity == 1


@pytest.mark.parametrize(
    ("manual_quota_spent", "expected"),
    (
        (False, ReachabilityStatus.UNKNOWN),
        (True, ReachabilityStatus.UNREACHABLE_BY_DEADLINE),
    ),
)
def test_spent_manual_attachment_window_is_unreachable_without_acceleration(
    manual_quota_spent: bool,
    expected: ReachabilityStatus,
):
    raw = _raw_main([{"type": 14}])
    raw["current"]["players"][0]["hand"] = []
    raw["current"]["players"][0]["handCount"] = 0
    raw["current"]["energyAttached"] = manual_quota_spent
    parsed, context = _context(raw)
    requirement = Requirement(
        requirement_id="spent-attachment-window",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.FIRE}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.HAND}),
        ),
        quantity=1,
        location_or_state_constraint="attach Fire Energy to the Bench target",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ATTACH_TO_POKEMON,
        target=CardReference(
            card_id=101,
            serial=2,
            player_index=PlayerIndex.PLAYER_0,
        ),
    )

    reachability = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
        deck_profile=context.strategic_state.controlled_deck_profile,
    )

    assert reachability.status == expected
    if manual_quota_spent:
        assert "manual_attachment_capacity_below_requirement" in (
            reachability.evidence
        )


def test_exact_profile_residual_is_possible_supply_not_deck_proof():
    raw = _raw_main([{"type": 14}])
    raw["current"]["players"][0]["hand"] = []
    raw["current"]["players"][0]["handCount"] = 0
    parsed, context = _context(raw)
    requirement = Requirement(
        requirement_id="energy-in-deck",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.FIRE}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="find one Fire Energy",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
        deck_profile=context.strategic_state.controlled_deck_profile,
    )

    assert result.status == ReachabilityStatus.POSSIBLY_EXISTS
    assert result.guaranteed_quantity == 0
    assert "prize_blind_residual_is_not_deck_proof" in result.evidence


def test_current_to_hand_discard_selection_is_exact_recovery():
    raw = _raw_main([])
    raw["current"]["players"][0]["hand"] = []
    raw["current"]["players"][0]["handCount"] = 0
    raw["current"]["players"][0]["discard"] = [_card(300, 9)]
    raw["select"] = {
        "type": 1,
        "context": 7,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": None,
        "option": [
            {"type": 3, "area": 3, "index": 0, "playerIndex": 0}
        ],
    }
    parsed, context = _context(raw)
    requirement = Requirement(
        requirement_id="recover-energy",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.FIRE}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DISCARD}),
        ),
        quantity=1,
        location_or_state_constraint="move one Energy to hand",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
    )

    assert result.status == ReachabilityStatus.GUARANTEED_BY_DEADLINE
    assert result.routes == (ReachabilityRoute.RECOVERY_SELECTION,)
    assert result.route_dependencies[0].provider_id == "card:300:serial:9"
    assert result.route_dependencies[0].source_zone == Zone.DISCARD


def test_current_deck_to_hand_selection_is_exact_tutor():
    raw = _raw_main([])
    raw["current"]["players"][0]["hand"] = []
    raw["current"]["players"][0]["handCount"] = 0
    raw["select"] = {
        "type": 1,
        "context": 7,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": [_card(300, 19)],
        "option": [
            {"type": 3, "area": 1, "index": 0, "playerIndex": 0}
        ],
    }
    parsed, context = _context(raw)
    requirement = Requirement(
        requirement_id="tutor-energy",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.FIRE}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="move one Energy to hand",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
    )

    assert result.status == ReachabilityStatus.GUARANTEED_BY_DEADLINE
    assert result.routes == (ReachabilityRoute.TUTOR_SELECTION,)
    assert result.route_dependencies[0].provider_id == "card:300:serial:19"
    assert result.route_dependencies[0].source_zone == Zone.DECK


def test_controlled_deck_raw_draw_is_exact_probabilistic_reachability():
    parsed, context = _context(_raw_main([{"type": 14}]))
    requirement = Requirement(
        requirement_id="natural-draw-target",
        resource_query=CardSetQuery(
            card_ids=frozenset({901}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK, Zone.PRIZE}),
        ),
        quantity=1,
        location_or_state_constraint="draw target by next turn",
        deadline=SemanticDeadline.BY_START_OF_OUR_NEXT_TURN,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
        controlled_deck_belief=_belief({901: 4, 902: 6}),
    )

    assert result.status == ReachabilityStatus.PROBABILISTIC_BY_DEADLINE
    assert result.routes == (ReachabilityRoute.RAW_DRAW,)
    assert result.probability == pytest.approx((0.4, 0.4))
    assert result.guaranteed_quantity == 0
    assert result.possible_quantity == 1


def test_plan_deadline_probability_jointly_enumerates_route_selected_draws():
    parsed, context = _context(_raw_main([{"type": 14}]))
    belief = _belief({901: 2, 902: 2, 903: 6})
    requirements = tuple(
        Requirement(
            requirement_id=f"piece-{card_id}",
            resource_query=CardSetQuery(
                card_ids=frozenset({card_id}),
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.DECK, Zone.PRIZE}),
            ),
            quantity=1,
            location_or_state_constraint="complete both selected-route pieces",
            deadline=SemanticDeadline.BY_START_OF_OUR_NEXT_TURN,
            use=RequirementUse.ACQUIRE_TO_HAND,
        )
        for card_id in (901, 902)
    )
    assessed = tuple(
        replace(
            requirement,
            reachability=assess_requirement_reachability(
                requirement,
                context.ledger,
                parsed=parsed,
                definitions=context.definitions,
                controlled_deck_belief=belief,
            ),
        )
        for requirement in requirements
    )

    estimate = estimate_plan_deadline_probability(
        assessed,
        controlled_deck_belief=belief,
        definitions=context.definitions,
        route_selected_guaranteed_draws=1,
    )

    assert estimate is not None
    assert estimate.exact
    assert estimate.guaranteed_draws == 2
    assert estimate.lower_probability == pytest.approx(4 / 45)
    assert estimate.upper_probability == pytest.approx(4 / 45)


def test_exact_tutor_route_precedes_raw_draw_probability():
    raw = _raw_main([])
    raw["current"]["players"][0]["hand"] = []
    raw["current"]["players"][0]["handCount"] = 0
    raw["select"] = {
        "type": 1,
        "context": 7,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": [_card(300, 19)],
        "option": [
            {"type": 3, "area": 1, "index": 0, "playerIndex": 0}
        ],
    }
    parsed, context = _context(raw)
    requirement = Requirement(
        requirement_id="tutor-before-draw",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.FIRE}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="move one Energy to hand",
        deadline=SemanticDeadline.BY_START_OF_OUR_NEXT_TURN,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
        controlled_deck_belief=_belief({300: 4, 902: 6}),
    )

    assert result.status == ReachabilityStatus.GUARANTEED_BY_DEADLINE
    assert result.routes == (ReachabilityRoute.TUTOR_SELECTION,)


def test_production_attack_plan_treats_tutor_as_partial_progress_only():
    raw = _raw_main([])
    own = raw["current"]["players"][0]
    own["active"][0]["energies"] = []
    own["active"][0]["energyCards"] = []
    own["hand"] = []
    own["handCount"] = 0
    raw["select"] = {
        "type": 1,
        "context": 7,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": [_card(300, 19)],
        "option": [
            {"type": 3, "area": 1, "index": 0, "playerIndex": 0}
        ],
    }
    _, context = _context(raw)
    plan = next(
        item
        for item in context.plans(PlanKind.ATTACK_THIS_TURN)
        if "card:100:serial:1" in item.target_entities
    )
    requirement = next(
        item
        for item in plan.requirements
        if isinstance(item.resource_query, EnergyResourceQuery)
    )

    assert requirement.reachability is not None
    assert requirement.reachability.status == ReachabilityStatus.EXISTS_WITHOUT_ROUTE
    assert ReachabilityRoute.TUTOR_SELECTION in requirement.reachability.routes
    assert requirement.reachability.guaranteed_quantity == 0
    assert requirement.reachability.route_dependencies[0].guaranteed_quantity == 0
    assert plan.status == PlanStatus.UNKNOWN


def test_production_attack_plan_composes_exact_recovery_as_partial_progress():
    raw = _raw_main([])
    own = raw["current"]["players"][0]
    own["active"][0]["energies"] = []
    own["active"][0]["energyCards"] = []
    own["hand"] = []
    own["handCount"] = 0
    own["discard"] = [_card(300, 29)]
    raw["select"] = {
        "type": 1,
        "context": 7,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": None,
        "option": [
            {"type": 3, "area": 3, "index": 0, "playerIndex": 0}
        ],
    }
    _, context = _context(raw)
    plan = next(
        item
        for item in context.plans(PlanKind.ATTACK_THIS_TURN)
        if "card:100:serial:1" in item.target_entities
    )
    requirement = next(
        item
        for item in plan.requirements
        if isinstance(item.resource_query, EnergyResourceQuery)
    )

    assert requirement.reachability is not None
    assert requirement.reachability.status == ReachabilityStatus.EXISTS_WITHOUT_ROUTE
    assert ReachabilityRoute.RECOVERY_SELECTION in requirement.reachability.routes
    assert requirement.reachability.guaranteed_quantity == 0
    dependency = requirement.reachability.route_dependencies[0]
    assert dependency.provider_id == "card:300:serial:29"
    assert dependency.source_zone == Zone.DISCARD
    obligation = next(
        item
        for item in context.obligations_for_plans((plan.plan_id,))
        if item.requirement_id == requirement.requirement_id
    )
    impact = acquisition_impact(context, (300,))
    assert obligation.obligation_id in impact.advanced
    assert obligation.obligation_id not in impact.completed


def test_look_prompt_alone_is_not_tutor_route_proof():
    raw = _raw_main([])
    raw["current"]["players"][0]["active"][0]["energies"] = []
    raw["current"]["players"][0]["active"][0]["energyCards"] = []
    raw["current"]["players"][0]["hand"] = []
    raw["current"]["players"][0]["handCount"] = 0
    raw["select"] = {
        "type": 1,
        "context": 24,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": [_card(300, 19)],
        "option": [
            {"type": 3, "area": 1, "index": 0, "playerIndex": 0}
        ],
    }
    parsed, context = _context(raw)
    requirement = Requirement(
        requirement_id="look-is-not-tutor",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.FIRE}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="move one Energy to hand",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
    )

    assert result.status not in {
        ReachabilityStatus.AVAILABLE_NOW,
        ReachabilityStatus.GUARANTEED_BY_DEADLINE,
    }
    assert ReachabilityRoute.TUTOR_SELECTION not in result.routes
    plan = _active_attack_plan(context)
    attachment = next(
        item
        for item in plan.requirements
        if item.use == RequirementUse.ATTACH_TO_POKEMON
    )
    attachment_obligation = next(
        item
        for item in context.obligations_for_plans((plan.plan_id,))
        if item.requirement_id == attachment.requirement_id
    )
    impact = acquisition_impact(context, (300,))
    assert attachment_obligation.obligation_id not in impact.advanced
    assert attachment_obligation.obligation_id not in impact.completed


def test_tutored_energy_only_advances_production_attachment_requirement():
    raw = _raw_main([])
    raw["current"]["players"][0]["active"][0]["energies"] = []
    raw["current"]["players"][0]["active"][0]["energyCards"] = []
    raw["current"]["players"][0]["hand"] = []
    raw["current"]["players"][0]["handCount"] = 0
    raw["select"] = {
        "type": 1,
        "context": 7,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": [_card(300, 19)],
        "option": [
            {"type": 3, "area": 1, "index": 0, "playerIndex": 0}
        ],
    }
    _, context = _context(raw)
    plan = _active_attack_plan(context)
    requirement = next(
        item
        for item in plan.requirements
        if item.use == RequirementUse.ATTACH_TO_POKEMON
    )
    obligation = next(
        item
        for item in context.obligations_for_plans((plan.plan_id,))
        if item.requirement_id == requirement.requirement_id
    )

    impact = acquisition_impact(context, (300,))

    assert obligation.obligation_id in impact.advanced
    assert obligation.obligation_id not in impact.completed
    assert plan.plan_id not in impact.plans_enabled


def _evolution_requirement(*, target_serial: int = 1) -> Requirement:
    return Requirement(
        requirement_id=f"evolve-active-{target_serial}",
        resource_query=EvolutionPathQuery(
            target_card_ids=frozenset({102}),
            compatible_stage=None,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.HAND}),
        ),
        quantity=1,
        location_or_state_constraint="evolve the exact target",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.EVOLVE_POKEMON,
        target=CardReference(
            card_id=100 if target_serial == 1 else 101,
            serial=target_serial,
            player_index=PlayerIndex.PLAYER_0,
        ),
    )


def test_evolve_option_requires_the_exact_target_and_current_legality():
    raw = phase6._observation(
        select_type=0,
        context=0,
        hand=[phase6._card(102, 10)],
        options=[
            {
                "type": 9,
                "area": 2,
                "index": 0,
                "inPlayArea": 4,
                "inPlayIndex": 0,
            }
        ],
    )
    raw["current"]["turn"] = 1
    parsed, context = phase6._context(raw)

    exact = assess_requirement_reachability(
        _evolution_requirement(),
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
    )
    wrong_target = assess_requirement_reachability(
        _evolution_requirement(target_serial=2),
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
    )

    assert exact.status == ReachabilityStatus.GUARANTEED_BY_DEADLINE
    assert exact.routes == (ReachabilityRoute.EVOLUTION_OPTION,)
    assert exact.route_dependencies[0].provider_id == "card:102:serial:10"
    assert exact.route_dependencies[0].source_zone == Zone.HAND
    assert wrong_target.status == ReachabilityStatus.EXISTS_WITHOUT_ROUTE


def test_evolution_card_in_hand_and_unused_quota_are_not_legal_route_proof():
    raw = phase6._observation(
        select_type=0,
        context=0,
        hand=[phase6._card(102, 10)],
        options=[{"type": 14}],
    )
    raw["current"]["turn"] = 1
    parsed, context = phase6._context(raw)

    result = assess_requirement_reachability(
        _evolution_requirement(),
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
    )

    assert result.status == ReachabilityStatus.EXISTS_WITHOUT_ROUTE
    assert ReachabilityRoute.EVOLUTION_OPTION not in result.routes


def _movement_requirement(
    *,
    owner: PlayerIndex = PlayerIndex.PLAYER_0,
    card_id: int = 101,
    serial: int = 2,
) -> Requirement:
    return Requirement(
        requirement_id=f"move-{int(owner)}-{serial}",
        resource_query=ActionWindowQuery(
            window=ActionWindow.RETREAT,
            owner=owner,
        ),
        quantity=1,
        location_or_state_constraint="move exact target Active",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.MOVE_TO_ACTIVE,
        target=CardReference(
            card_id=card_id,
            serial=serial,
            player_index=owner,
        ),
    )


def test_retreat_and_switch_require_actor_owned_exact_target_options():
    retreat_raw = _raw_main([{"type": 12}])
    retreat_parsed, retreat_context = _context(retreat_raw)
    retreat = assess_requirement_reachability(
        _movement_requirement(),
        retreat_context.ledger,
        parsed=retreat_parsed,
        definitions=retreat_context.definitions,
    )

    switch_raw = _raw_main([])
    switch_raw["select"] = {
        "type": 1,
        "context": 4,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": None,
        "option": [
            {"type": 3, "area": 5, "index": 0, "playerIndex": 0}
        ],
    }
    switch_parsed, switch_context = _context(switch_raw)
    switch = assess_requirement_reachability(
        _movement_requirement(),
        switch_context.ledger,
        parsed=switch_parsed,
        definitions=switch_context.definitions,
    )

    assert retreat.status == ReachabilityStatus.GUARANTEED_BY_DEADLINE
    assert retreat.routes == (ReachabilityRoute.RETREAT_OPTION,)
    assert switch.status == ReachabilityStatus.GUARANTEED_BY_DEADLINE
    assert switch.routes == (ReachabilityRoute.SWITCH_SELECTION,)


def test_root_controlled_gust_is_not_opponent_movement_proof():
    raw = phase6._observation(
        select_type=1,
        context=3,
        options=[
            {"type": 3, "area": 5, "index": 0, "playerIndex": 1}
        ],
    )
    raw["current"]["turn"] = 1
    parsed, context = phase6._context(raw)
    result = assess_requirement_reachability(
        _movement_requirement(
            owner=PlayerIndex.PLAYER_1,
            card_id=201,
            serial=4,
        ),
        context.strategic_state.resource_ledgers[PlayerIndex.PLAYER_1],
        parsed=parsed,
        definitions=context.definitions,
    )

    assert result.status != ReachabilityStatus.GUARANTEED_BY_DEADLINE
    assert ReachabilityRoute.SWITCH_SELECTION not in result.routes


def test_role_only_draw_and_acceleration_never_become_route_guarantees():
    raw = _raw_main([{"type": 14}])
    raw["current"]["players"][0]["hand"] = [_card(300, 3)]
    raw["current"]["players"][0]["handCount"] = 1
    parsed, context = _context(
        raw,
        bench_cost=(EnergyType.FIRE, EnergyType.FIRE),
        include_water=True,
    )
    base_ledger = context.ledger
    role_counts = dict(base_ledger.role_counts)
    role_counts[
        (
            PlayerIndex.PLAYER_0,
            Zone.HAND,
            MechanicRole.DRAW,
            (),
        )
    ] = ResourceCount(visible_now=1)
    role_counts[
        (
            PlayerIndex.PLAYER_0,
            Zone.HAND,
            MechanicRole.ENERGY_ACCELERATION,
            (),
        )
    ] = ResourceCount(visible_now=1)
    ledger = replace(base_ledger, role_counts=role_counts)
    draw_requirement = Requirement(
        requirement_id="draw-energy",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.WATER}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="draw one exact Energy",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ACQUIRE_TO_HAND,
    )
    acceleration_requirement = Requirement(
        requirement_id="accelerate-two",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.FIRE}),
            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.HAND}),
        ),
        quantity=2,
        location_or_state_constraint="attach two Energy",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ATTACH_TO_POKEMON,
        target=CardReference(
            card_id=101,
            serial=2,
            player_index=PlayerIndex.PLAYER_0,
        ),
    )
    unsupported = assess_requirement_reachability(
        acceleration_requirement,
        base_ledger,
        parsed=parsed,
        definitions=context.definitions,
        deck_profile=None,
    )

    draw = assess_requirement_reachability(
        draw_requirement,
        ledger,
        parsed=parsed,
        definitions=context.definitions,
    )
    acceleration = assess_requirement_reachability(
        acceleration_requirement,
        ledger,
        parsed=parsed,
        definitions=context.definitions,
        deck_profile=context.strategic_state.controlled_deck_profile,
    )

    assert draw.status not in {
        ReachabilityStatus.AVAILABLE_NOW,
        ReachabilityStatus.GUARANTEED_BY_DEADLINE,
    }
    assert unsupported.status == ReachabilityStatus.EXISTS_WITHOUT_ROUTE
    assert unsupported.possible_quantity == 1
    assert acceleration.status == ReachabilityStatus.UNKNOWN
    assert acceleration.possible_quantity == 1
    assert "generic_acceleration_role_is_not_a_route_proof" in (
        acceleration.evidence
    )


def test_effective_energy_must_be_attached_to_the_exact_target():
    raw = _raw_main([{"type": 14}])
    parsed, context = _context(raw)
    requirement = Requirement(
        requirement_id="bench-effective-energy",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.COLORLESS}),
            quantity_basis=QuantityBasis.EFFECTIVE_UNITS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.ACTIVE, Zone.BENCH}),
        ),
        quantity=1,
        location_or_state_constraint="Energy is attached to the Bench target",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ATTACH_TO_POKEMON,
        target=CardReference(
            card_id=101,
            serial=2,
            player_index=PlayerIndex.PLAYER_0,
        ),
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
        deck_profile=context.strategic_state.controlled_deck_profile,
    )

    assert result.status != ReachabilityStatus.AVAILABLE_NOW


def test_colorless_requirement_accepts_typed_energy_on_exact_target():
    raw = _raw_main([{"type": 14}])
    bench = raw["current"]["players"][0]["bench"][0]
    bench["energies"] = [2]
    bench["energyCards"] = [_card(300, 102)]
    parsed, context = _context(raw)
    requirement = Requirement(
        requirement_id="bench-colorless-energy",
        resource_query=EnergyResourceQuery(
            energy_types=frozenset({EnergyType.COLORLESS}),
            quantity_basis=QuantityBasis.EFFECTIVE_UNITS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.ACTIVE, Zone.BENCH}),
        ),
        quantity=1,
        location_or_state_constraint="Energy is attached to the Bench target",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ATTACH_TO_POKEMON,
        target=CardReference(
            card_id=101,
            serial=2,
            player_index=PlayerIndex.PLAYER_0,
        ),
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
        deck_profile=context.strategic_state.controlled_deck_profile,
    )

    assert result.status == ReachabilityStatus.AVAILABLE_NOW


def test_unknown_is_selectable_but_incomparable_for_goal_transitions():
    assert reachability_selection_strength(ReachabilityStatus.UNKNOWN) > (
        reachability_selection_strength(
            ReachabilityStatus.EXISTS_WITHOUT_ROUTE
        )
    )
    assert reachability_selection_strength(ReachabilityStatus.UNKNOWN) < (
        reachability_selection_strength(ReachabilityStatus.POSSIBLY_EXISTS)
    )
    assert (
        goal_transition_reachability_strength(ReachabilityStatus.UNKNOWN)
        is None
    )
    assert goal_transition_reachability_strength(
        ReachabilityStatus.GUARANTEED_BY_DEADLINE
    ) > goal_transition_reachability_strength(
        ReachabilityStatus.EXISTS_WITHOUT_ROUTE
    )


def test_proven_prized_evolution_exists_without_a_legal_route():
    raw = phase6._observation(
        select_type=0,
        context=0,
        hand=[],
        options=[{"type": 14}],
    )
    raw["current"]["turn"] = 1
    raw["current"]["players"][0]["prize"] = [
        phase6._card(102, 40),
        None,
        None,
        None,
        None,
        None,
    ]
    parsed, context = phase6._context(raw)
    requirement = replace(
        _evolution_requirement(),
        resource_query=EvolutionPathQuery(
            target_card_ids=frozenset({102}),
            compatible_stage=None,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.PRIZE}),
        ),
    )

    result = assess_requirement_reachability(
        requirement,
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
    )

    assert result.status == ReachabilityStatus.EXISTS_WITHOUT_ROUTE
    assert result.possible_quantity == 1
    assert ReachabilityRoute.EVOLUTION_OPTION not in result.routes


def test_goal_certificate_reserves_only_explicit_consumed_resources():
    raw = _raw_main(
        [
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 5,
                "inPlayIndex": 0,
            },
            {"type": 12},
        ]
    )
    _, context = _context(raw)
    plan = _bench_attack_plan(context)
    obligations = context.obligations_for_plans((plan.plan_id,))
    energy_requirement = next(
        item
        for item in plan.requirements
        if isinstance(item.resource_query, EnergyResourceQuery)
    )

    unreserved = create_goal_certificate(
        plan,
        obligations,
        authority=GoalProofAuthority.CABT_COMPLETE_LINE,
        semantic_actions_remaining=2,
        evidence=("cabt_complete_line",),
    )
    reserved = create_goal_certificate(
        plan,
        obligations,
        authority=GoalProofAuthority.CABT_COMPLETE_LINE,
        semantic_actions_remaining=2,
        evidence=("cabt_complete_line",),
        consumed_requirement_ids=(energy_requirement.requirement_id,),
        reserved_resource_ids=("card:300:serial:3",),
    )

    assert unreserved.reserved_resources == ()
    assert reserved.reserved_resources == ("card:300:serial:3",)
    assert reserved.reservation_bindings == (
        (energy_requirement.requirement_id, "card:300:serial:3"),
    )
    consumed = tuple(item.requirement_id for item in plan.requirements[:2])
    explicitly_bound = create_goal_certificate(
        plan,
        obligations,
        authority=GoalProofAuthority.CABT_COMPLETE_LINE,
        semantic_actions_remaining=2,
        evidence=("cabt_complete_line",),
        consumed_requirement_ids=consumed,
        reservation_bindings=(
            (consumed[0], "card:300:serial:3"),
            (consumed[1], "window:attachment"),
        ),
    )
    assert explicitly_bound.reserved_resource_ids == (
        "card:300:serial:3",
        "window:attachment",
    )
    assert explicitly_bound.reservations_by_requirement[consumed[0]] == (
        "card:300:serial:3",
    )
    with pytest.raises(ValueError, match="exactly one consumed requirement"):
        create_goal_certificate(
            plan,
            obligations,
            authority=GoalProofAuthority.CABT_COMPLETE_LINE,
            semantic_actions_remaining=2,
            evidence=("cabt_complete_line",),
            consumed_requirement_ids=consumed,
            reserved_resource_ids=("card:300:serial:3",),
        )
    with pytest.raises(
        ValueError,
        match="one consumed resource cannot be reserved by multiple requirements",
    ):
        create_goal_certificate(
            plan,
            obligations,
            authority=GoalProofAuthority.CABT_COMPLETE_LINE,
            semantic_actions_remaining=2,
            evidence=("cabt_complete_line",),
            consumed_requirement_ids=consumed,
            reservation_bindings=(
                (consumed[0], "card:300:serial:3"),
                (consumed[1], "card:300:serial:3"),
            ),
        )


def test_symbolic_deadlines_do_not_credit_unexecuted_future_actions():
    raw = _raw_main(
        [
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 5,
                "inPlayIndex": 0,
            },
            {"type": 12},
        ]
    )
    parsed, context = _context(raw)
    base = next(
        item
        for item in _bench_attack_plan(context).requirements
        if isinstance(item.resource_query, EnergyResourceQuery)
    )
    now = assess_requirement_reachability(
        replace(
            base,
            requirement_id="attach-now",
            deadline=SemanticDeadline.NOW,
            reachability=None,
        ),
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
        deck_profile=context.strategic_state.controlled_deck_profile,
    )
    terminal = assess_requirement_reachability(
        replace(
            base,
            requirement_id="attach-before-terminal",
            deadline=SemanticDeadline.BEFORE_PLAN_TERMINAL,
            reachability=None,
        ),
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
        deck_profile=context.strategic_state.controlled_deck_profile,
    )
    present = assess_requirement_reachability(
        Requirement(
            requirement_id="present-before-terminal",
            resource_query=EnergyResourceQuery(
                energy_types=frozenset({EnergyType.FIRE}),
                quantity_basis=QuantityBasis.PHYSICAL_CARDS,
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.HAND}),
            ),
            quantity=1,
            location_or_state_constraint="already in hand",
            deadline=SemanticDeadline.BEFORE_PLAN_TERMINAL,
        ),
        context.ledger,
        parsed=parsed,
        definitions=context.definitions,
    )

    assert now.status == ReachabilityStatus.UNREACHABLE_BY_DEADLINE
    assert terminal.status == ReachabilityStatus.UNKNOWN
    assert terminal.evidence == ("static_assessor_has_no_complete_line_proof",)
    assert present.status == ReachabilityStatus.AVAILABLE_NOW
