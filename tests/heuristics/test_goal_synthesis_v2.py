from __future__ import annotations

from dataclasses import replace

from pokemon_tcg_ai.component_identity import ComponentKind, ComponentReference
from pokemon_tcg_ai.heuristics.contracts import (
    MechanicRole,
    MechanicRoleEvidence,
    RolePolarity,
    SemanticSupport,
)
from pokemon_tcg_ai.heuristics.plan_graphs import PlanStepKind
from pokemon_tcg_ai.heuristics.plans import PlanKind
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation

from tests.heuristics import test_planners as fixtures


def test_prize_routes_are_specific_to_attack_and_visible_target() -> None:
    raw = fixtures._raw_main([{"type": 13, "attackId": 1000}, {"type": 14}])
    raw["current"]["players"][1]["bench"] = [
        fixtures._in_play(200, 5, player=1)
    ]
    _parsed, context = fixtures._context(raw)
    state = context.strategic_state
    prize_route = next(
        route for route in state.prize_routes if route.actor == PlayerIndex.PLAYER_0
    )

    assert len(prize_route.attack_target_routes) == 4
    by_attack = {
        route.attack_id: route.printed_damage_interval
        for route in prize_route.attack_target_routes
    }
    assert by_attack == {1000: (40, 40), 1010: (120, 120)}
    assert {
        (route.attack_id, route.target.serial): route.attacks_required_lower_bound
        for route in prize_route.attack_target_routes
    } == {
        (1000, 4): 4,
        (1000, 5): 4,
        (1010, 4): 2,
        (1010, 5): 2,
    }
    assert all(
        route.requires_gust == (route.target.serial == 5)
        for route in prize_route.attack_target_routes
    )

    prize_plans = tuple(
        plan
        for plan in state.plans
        if plan.actor == PlayerIndex.PLAYER_0
        and plan.kind == PlanKind.TAKE_PRIZES
    )
    assert len(prize_plans) == len(prize_route.attack_target_routes)
    for route in prize_route.attack_target_routes:
        plan = next(
            item for item in prize_plans if route.route_id in item.target_entities
        )
        assert plan.expected_prizes == route.prize_value
        assert any(
            f"printed_damage_interval={route.printed_damage_interval}" == evidence
            for evidence in plan.evidence
        )


def test_gust_prize_route_has_an_ordered_move_before_attack() -> None:
    raw = fixtures._raw_main([{"type": 13, "attackId": 1000}, {"type": 14}])
    raw["current"]["players"][1]["bench"] = [
        fixtures._in_play(200, 5, player=1)
    ]
    _parsed, context = fixtures._context(raw)
    graph = context.strategic_state.plan_graph
    plan = next(
        item
        for item in context.strategic_state.plans
        if item.actor == PlayerIndex.PLAYER_0
        and item.kind == PlanKind.TAKE_PRIZES
        and any("serial:5" in target for target in item.target_entities)
        and "attack:1000:" in "|".join(item.target_entities)
    )
    goal = graph.goal_for_plan(plan.plan_id)
    assert goal is not None
    route = next(item for item in graph.routes if item.route_id in goal.route_ids)
    steps = {item.step_id: item for item in graph.steps}
    move = next(
        step_id
        for step_id in route.step_ids
        if steps[step_id].kind == PlanStepKind.MOVE
    )
    attack = next(
        step_id
        for step_id in route.step_ids
        if steps[step_id].kind == PlanStepKind.ATTACK
    )

    assert route.step_ids.index(move) < route.step_ids.index(attack)
    assert any(
        edge.before_step_id == move and edge.after_step_id == attack
        for edge in graph.edges
    )


def _role_evidence(role: MechanicRole, component_index: int) -> MechanicRoleEvidence:
    return MechanicRoleEvidence(
        role=role,
        source_component=ComponentReference(
            card_id=100,
            kind=ComponentKind.PLAY_EFFECT,
            component_index=component_index,
        ),
        effect_ids=(f"test:{role.value}",),
        semantic_status=SemanticSupport.EXACT,
        confidence=1.0,
        polarity=RolePolarity.BENEFICIAL,
        ontology_version="test-ontology",
    )


def test_all_strategic_goal_kinds_and_real_alternative_groups_are_synthesized() -> None:
    raw = fixtures._raw_main([{"type": 13, "attackId": 1000}, {"type": 14}])
    own = raw["current"]["players"][0]
    opponent = raw["current"]["players"][1]
    own["prize"] = [None]
    own["deckCount"] = 1
    own["asleep"] = True
    opponent["deckCount"] = 2
    opponent["active"][0]["hp"] = 40
    opponent["active"][0]["maxHp"] = 40

    cards, definitions, links = fixtures._definitions()
    profile = replace(
        fixtures._profile(cards),
        profile_fingerprint="goal-synthesis-profile",
        role_evidence=(
            _role_evidence(MechanicRole.RESOURCE_DENIAL, 0),
            _role_evidence(MechanicRole.MOVEMENT_LOCK, 1),
        ),
    )
    state = build_strategic_state(
        parse_observation(raw, definition_index=links),
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    actor_plans = tuple(
        plan for plan in state.plans if plan.actor == PlayerIndex.PLAYER_0
    )

    assert {plan.kind for plan in actor_plans} == set(PlanKind)
    escape = next(plan for plan in actor_plans if plan.kind == PlanKind.ESCAPE_LOCK)
    denial = next(
        plan for plan in actor_plans if plan.kind == PlanKind.DENY_OPPONENT_ATTACK
    )
    assert len(escape.alternative_groups) == 1
    assert len(escape.alternative_groups[0]) == 3
    assert len(denial.alternative_groups) == 1
    assert len(denial.alternative_groups[0]) == 2

    for plan in (escape, denial):
        goal = state.plan_graph.goal_for_plan(plan.plan_id)
        assert goal is not None
        assert len(goal.route_ids) == len(plan.alternative_groups[0])
