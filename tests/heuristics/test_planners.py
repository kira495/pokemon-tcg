from __future__ import annotations

import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.heuristics.candidates import generate_candidates
from pokemon_tcg_ai.heuristics.contracts import (
    DECK_PROFILE_SCHEMA_VERSION,
    DeckEvolutionGraph,
    DeckProfile,
    MechanicRole,
)
from pokemon_tcg_ai.heuristics.planners import (
    PHASE3_PLANNERS,
    PlannerContext,
    annotate_candidates,
)
from pokemon_tcg_ai.heuristics.knowledge import (
    ActionWindow,
    ActionWindowQuery,
    EnergyResourceQuery,
    ResourceCount,
)
from pokemon_tcg_ai.heuristics.plans import (
    ObligationStatus,
    PlanKind,
    PlanStatus,
    build_plans,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.heuristics.transitions import (
    ActionKind,
    ResourceConsumption,
    TargetBindingStatus,
)
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    AttackDefinition,
    CardDefinition,
    EnergyType,
    PlayerIndex,
    PokemonStage,
    PrintedDamage,
    PrintedDamageKind,
    Zone,
)
from pokemon_tcg_ai.observation import parse_observation


def _pokemon(
    card_id: int,
    name: str,
    *,
    damage: int,
    cost: tuple[EnergyType, ...],
    retreat: int = 1,
) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name=name,
        stage_label="Basic Pokemon",
        rule="",
        category="Pokemon",
        previous_stage="",
        hp=150,
        card_type="R",
        weakness="",
        resistance="",
        retreat=retreat,
        attacks=(
            AttackDefinition(
                name="Attack",
                cost="".join(f"{{{unit.value}}}" for unit in cost),
                damage=str(damage),
                effect="",
                attack_id=card_id * 10,
                card_id=card_id,
                cost_types=cost,
                printed_damage=PrintedDamage(
                    raw=str(damage),
                    amount=damage,
                    kind=PrintedDamageKind.FIXED,
                ),
                base_damage=damage,
            ),
        ),
        pokemon_stage_value=PokemonStage.BASIC,
        cabt_identity_fingerprint="test-catalog",
    )


def _energy(
    card_id: int = 300,
    energy_type: EnergyType = EnergyType.FIRE,
) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name=f"{energy_type.value} Energy",
        stage_label="Basic Energy",
        rule="",
        category="Energy",
        previous_stage="",
        hp=None,
        card_type=energy_type.value,
        weakness="",
        resistance="",
        retreat=None,
        energy_type_value=energy_type,
        cabt_identity_fingerprint="test-catalog",
    )


def _definitions(
    *,
    bench_cost: tuple[EnergyType, ...] = (EnergyType.FIRE,),
    include_water: bool = False,
):
    cards = {
        100: _pokemon(
            100,
            "Active",
            damage=40,
            cost=(EnergyType.COLORLESS,),
        ),
        101: _pokemon(
            101,
            "Bench",
            damage=120,
            cost=bench_cost,
            retreat=0,
        ),
        200: _pokemon(
            200,
            "Opponent",
            damage=50,
            cost=(EnergyType.COLORLESS,),
        ),
        300: _energy(),
    }
    if include_water:
        cards[301] = _energy(301, EnergyType.WATER)
    index = build_card_definition_index(cards)
    return cards, index, build_definition_link_index(index)


def _profile(cards: dict[int, CardDefinition]) -> DeckProfile:
    card_counts = {100: 1, 101: 1, 300: 4}
    if 301 in cards:
        card_counts[301] = 4
    return DeckProfile(
        schema_version=DECK_PROFILE_SCHEMA_VERSION,
        deck_fingerprint="phase3-deck",
        profile_fingerprint="phase3-profile",
        definition_fingerprint="phase3-definitions",
        ontology_version="test-ontology",
        card_counts=card_counts,
        cards=tuple(cards.values()),
        evolution_graph=DeckEvolutionGraph(
            edges=(),
            paths_by_target={100: ((100,),), 101: ((101,),)},
        ),
        attack_blueprints=(),
        role_evidence=(),
        capability_sources=(),
        energy_supply=(),
        search_access=(),
        recovery_access=(),
        prize_liabilities=(),
        unknown_capabilities=(),
    )


def _card(card_id: int, serial: int, player: int = 0) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _in_play(
    card_id: int,
    serial: int,
    *,
    player: int = 0,
    energy: bool = False,
) -> dict:
    return {
        **_card(card_id, serial, player),
        "hp": 150,
        "maxHp": 150,
        "appearThisTurn": False,
        "energies": [0] if energy else [],
        "energyCards": (
            [_card(300, serial + 100, player)] if energy else []
        ),
        "tools": [],
        "preEvolution": [],
    }


def _player(
    *,
    active: list[dict | None],
    bench: list[dict | None],
    hand: list[dict | None] | None,
) -> dict:
    return {
        "active": active,
        "bench": bench,
        "benchMax": 5,
        "hand": hand,
        "handCount": len(hand or ()),
        "deckCount": 30,
        "discard": [],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _raw_main(options: list[dict]) -> dict:
    # turn 1 with firstPlayer 0 makes PLAYER_0 both the turn player and the
    # decision player; CABT only offers attack options on the actor's turn.
    return {
        "current": {
            "turn": 1,
            "turnActionCount": 0,
            "yourIndex": 0,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": -1,
            "stadium": [],
            "looking": None,
            "players": [
                _player(
                    active=[_in_play(100, 1, energy=True)],
                    bench=[_in_play(101, 2)],
                    hand=[_card(300, 3)],
                ),
                _player(
                    active=[_in_play(200, 4, player=1)],
                    bench=[],
                    hand=None,
                ),
            ],
        },
        "select": {
            "type": 0,
            "context": 0,
            "minCount": 1,
            "maxCount": 1,
            "remainDamageCounter": 0,
            "remainEnergyCost": 0,
            "contextCard": None,
            "effect": None,
            "deck": None,
            "option": options,
        },
    }


def _context(
    raw: dict,
    *,
    bench_cost: tuple[EnergyType, ...] = (EnergyType.FIRE,),
    include_water: bool = False,
):
    cards, index, links = _definitions(
        bench_cost=bench_cost,
        include_water=include_water,
    )
    parsed = parse_observation(raw, definition_index=links)
    profile = _profile(cards)
    state = build_strategic_state(
        parsed,
        definitions=index,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    return parsed, PlannerContext(strategic_state=state, definitions=cards)


def test_transition_surface_covers_options_and_materializes_candidates():
    parsed, context = _context(
        _raw_main(
            [
                {"type": 13, "attackId": 1000},
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
                {"type": 14},
            ]
        )
    )
    surface = context.strategic_state.transition_surface
    assert surface is not None
    assert len(surface.option_bindings) == len(parsed.actionable_prompt.options)
    assert tuple(binding.choice_index for binding in surface.option_bindings) == (
        0,
        1,
        2,
    )

    candidates = generate_candidates(
        parsed,
        deck_profile=context.strategic_state.controlled_deck_profile,
    ).candidates
    transitions = tuple(surface.bind_candidate(candidate) for candidate in candidates)
    assert len({transition.transition_id for transition in transitions}) == len(
        candidates
    )
    attack = next(
        transition
        for transition in transitions
        if ActionKind.ATTACK in transition.action_kinds
    )
    attach = next(
        transition
        for transition in transitions
        if ActionKind.ATTACH in transition.action_kinds
    )
    end = next(
        transition
        for transition in transitions
        if ActionKind.END_TURN in transition.action_kinds
    )
    assert attack.target.status == TargetBindingStatus.EXACT
    assert any(
        cost.consumption == ResourceConsumption.COMMITTED
        for cost in attach.resource_costs
    )
    assert end.window_footprint.closed


def test_phase3_attack_attachment_and_end_are_deterministic_and_legal():
    parsed, context = _context(
        _raw_main(
            [
                {"type": 13, "attackId": 1000},
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
                {"type": 14},
            ]
        )
    )
    generated = generate_candidates(
        parsed,
        deck_profile=context.strategic_state.controlled_deck_profile,
    )
    annotations = annotate_candidates(
        context,
        generated.candidates,
        PHASE3_PLANNERS,
    )
    repeated = annotate_candidates(
        context,
        generated.candidates,
        PHASE3_PLANNERS,
    )
    by_selection = {
        candidate.selected_indices: annotation
        for candidate, annotation in zip(
            generated.candidates,
            annotations,
            strict=True,
        )
    }

    assert annotations == repeated
    assert "attack" in by_selection[(0,)].role_tags
    assert "productive_attack" in by_selection[(0,)].role_tags
    assert "energy_attachment" in by_selection[(1,)].role_tags
    # No RetreatOption is present, so the unused quota alone does not prove a
    # current-turn promotion.
    assert "next_attacker_energy" in by_selection[(1,)].role_tags
    assert "end_turn" in by_selection[(2,)].role_tags
    assert (
        by_selection[(2,)].component_values["current_attack_readiness"]
        < 0
    )
    prompt = parsed.actionable_prompt
    assert prompt is not None
    assert all(
        candidate.selected_indices
        == generated.candidates[index].selected_indices
        and not prompt.validate_selection(candidate.selected_indices)
        for index, candidate in enumerate(generated.candidates)
    )


def test_phase3_promotion_marks_ready_attacker_pivot():
    raw = _raw_main([])
    raw["select"] = {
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
            {
                "type": 3,
                "area": 5,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    }
    # Give the Bench attacker its printed Fire unit for a ready-promotion fact.
    raw["current"]["players"][0]["bench"][0]["energies"] = [2]
    raw["current"]["players"][0]["bench"][0]["energyCards"] = [
        _card(300, 103)
    ]
    parsed, context = _context(raw)
    candidate = generate_candidates(parsed).candidates[0]
    annotation = annotate_candidates(
        context,
        (candidate,),
        PHASE3_PLANNERS,
    )[0]

    assert "promotion" in annotation.role_tags
    assert "attack_ready_promotion" in annotation.role_tags
    assert annotation.component_values["current_attack_readiness"] > 0


def test_unknown_candidate_is_always_protected_by_composition():
    parsed, context = _context(
        _raw_main([{"type": 13, "attackId": 999999}])
    )
    candidate = generate_candidates(parsed).candidates[0]
    assert candidate.unknown_semantics

    annotation = annotate_candidates(
        context,
        (candidate,),
        PHASE3_PLANNERS,
    )[0]

    assert annotation.protected


def _attachment_annotation(
    raw: dict,
    *,
    bench_cost=(EnergyType.FIRE,),
    include_water: bool = False,
):
    parsed, context = _context(
        raw,
        bench_cost=bench_cost,
        include_water=include_water,
    )
    candidate = generate_candidates(parsed).candidates[0]
    annotation = annotate_candidates(
        context,
        (candidate,),
        PHASE3_PLANNERS,
    )[0]
    return context, candidate, annotation


def test_two_missing_current_energy_units_exceed_one_manual_window():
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
    context, _, annotation = _attachment_annotation(
        raw,
        bench_cost=(EnergyType.FIRE, EnergyType.FIRE),
    )
    plan = next(
        plan
        for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
        if "card:101:serial:2" in plan.target_entities
    )
    attachment_requirement = next(
        requirement
        for requirement in plan.requirements
        if isinstance(requirement.resource_query, ActionWindowQuery)
        and requirement.resource_query.window == ActionWindow.ATTACHMENT
    )
    attachment_obligation = next(
        obligation
        for obligation in context.obligations_for_plans((plan.plan_id,))
        if obligation.requirement_id == attachment_requirement.requirement_id
    )

    assert attachment_requirement.quantity == 2
    assert plan.status == PlanStatus.IMPOSSIBLE
    assert attachment_obligation.status == ObligationStatus.IMPOSSIBLE
    assert attachment_obligation.obligation_id not in (
        annotation.obligations_completed
    )
    # Half requirement progress, scaled by route pressure: strictly between
    # the pressure-scale floor for half progress (0.225) and raw half (0.5).
    assert (
        0.225
        <= annotation.component_values["current_attack_readiness"]
        < 0.5
    )
    assert not annotation.plans_enabled


def test_unquantified_acceleration_keeps_multi_unit_plan_unknown():
    raw = _raw_main([{"type": 12}])
    parsed, context = _context(
        raw,
        bench_cost=(EnergyType.FIRE, EnergyType.FIRE),
    )
    state = context.strategic_state
    ledger = state.resource_ledger
    role_counts = dict(ledger.role_counts)
    role_counts[
        (
            PlayerIndex.PLAYER_0,
            Zone.HAND,
            MechanicRole.ENERGY_ACCELERATION,
            (),
        )
    ] = ResourceCount(visible_now=1)
    ledger = replace(ledger, role_counts=role_counts)
    plans = build_plans(
        parsed,
        attack_states=state.attack_states,
        prize_routes=state.prize_routes,
        ledger=ledger,
        actor=PlayerIndex.PLAYER_0,
    )
    plan = next(
        plan
        for plan in plans
        if plan.kind == PlanKind.ATTACK_THIS_TURN
        and "card:101:serial:2" in plan.target_entities
    )
    attachment_requirement = next(
        requirement
        for requirement in plan.requirements
        if isinstance(requirement.resource_query, ActionWindowQuery)
        and requirement.resource_query.window == ActionWindow.ATTACHMENT
    )

    assert attachment_requirement.quantity == 2
    assert attachment_requirement.confidence == 0.5
    assert plan.status == PlanStatus.UNKNOWN


def test_wrong_typed_attachment_does_not_advance_energy_obligation():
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
    raw["current"]["players"][0]["hand"] = [_card(301, 3)]
    context, _, annotation = _attachment_annotation(
        raw,
        include_water=True,
    )
    plan = next(
        plan
        for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
        if "card:101:serial:2" in plan.target_entities
    )
    energy_obligation = next(
        obligation
        for obligation in context.obligations_for_plans((plan.plan_id,))
        if isinstance(
            context.requirement_for(obligation).resource_query,
            EnergyResourceQuery,
        )
    )

    assert energy_obligation.obligation_id not in annotation.obligations_completed
    assert "current_attack_readiness" not in annotation.component_values
    assert "attachment_energy_compatibility_unproven" in (
        annotation.reason_codes
    )
    assert not annotation.plans_enabled


def test_colorless_obligation_accepts_any_typed_energy():
    raw = _raw_main(
        [
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 4,
                "inPlayIndex": 0,
            }
        ]
    )
    own = raw["current"]["players"][0]
    own["active"][0]["energies"] = []
    own["active"][0]["energyCards"] = []
    own["hand"] = [_card(301, 3)]
    context, _, annotation = _attachment_annotation(
        raw,
        include_water=True,
    )
    plan = next(
        plan
        for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
        if "card:100:serial:1" in plan.target_entities
    )
    energy_obligation = next(
        obligation
        for obligation in context.obligations_for_plans((plan.plan_id,))
        if isinstance(
            context.requirement_for(obligation).resource_query,
            EnergyResourceQuery,
        )
    )

    assert energy_obligation.obligation_id in annotation.obligations_completed
    # Full requirement progress, scaled by the route's prize pressure (the
    # pressure-scale floor is 0.45, so a completing attachment stays > 0.45).
    assert 0.45 <= annotation.component_values["current_attack_readiness"] <= 1.0
    assert "current_attacker_energy" in annotation.role_tags


def test_absent_retreat_option_cannot_prove_current_turn_movement():
    raw = _raw_main(
        [
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 5,
                "inPlayIndex": 0,
            }
        ]
    )
    _, context = _context(raw)
    target_key = "card:101:serial:2"

    assert not any(
        target_key in plan.target_entities
        for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
    )
    assert any(
        target_key in plan.target_entities
        for plan in context.plans(PlanKind.PREPARE_NEXT_ATTACKER)
    )
    retreat = context.ledger.query(
        ActionWindowQuery(
            window=ActionWindow.RETREAT,
            owner=PlayerIndex.PLAYER_0,
        )
    )
    assert retreat.proven_available == 0
    assert retreat.possibly_available == 0
    assert retreat.confidence == 1.0


def test_mixed_typed_energy_requirements_preserve_each_missing_type():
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
    context, _, annotation = _attachment_annotation(
        raw,
        bench_cost=(EnergyType.FIRE, EnergyType.WATER),
        include_water=True,
    )
    plan = next(
        plan
        for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
        if "card:101:serial:2" in plan.target_entities
    )
    energy_requirements = tuple(
        requirement
        for requirement in plan.requirements
        if isinstance(requirement.resource_query, EnergyResourceQuery)
    )
    requirement_by_type = {
        next(iter(requirement.resource_query.energy_types)): requirement
        for requirement in energy_requirements
    }
    obligation_by_requirement = {
        obligation.requirement_id: obligation
        for obligation in context.obligations_for_plans((plan.plan_id,))
    }

    assert set(requirement_by_type) == {EnergyType.FIRE, EnergyType.WATER}
    assert all(requirement.quantity == 1 for requirement in energy_requirements)
    fire_obligation = obligation_by_requirement[
        requirement_by_type[EnergyType.FIRE].requirement_id
    ]
    water_obligation = obligation_by_requirement[
        requirement_by_type[EnergyType.WATER].requirement_id
    ]
    assert fire_obligation.obligation_id in annotation.obligations_completed
    assert water_obligation.obligation_id not in annotation.obligations_completed
    assert plan.plan_id not in annotation.plans_enabled


def test_missing_acceleration_without_complete_profile_stays_unknown():
    raw = _raw_main([{"type": 12}])
    parsed, context = _context(
        raw,
        bench_cost=(EnergyType.FIRE, EnergyType.FIRE),
    )
    state = context.strategic_state
    plans = build_plans(
        parsed,
        attack_states=state.attack_states,
        prize_routes=state.prize_routes,
        ledger=state.resource_ledger,
        actor=PlayerIndex.PLAYER_0,
        deck_profile=None,
    )
    plan = next(
        plan
        for plan in plans
        if plan.kind == PlanKind.ATTACK_THIS_TURN
        and "card:101:serial:2" in plan.target_entities
    )
    attachment_requirement = next(
        requirement
        for requirement in plan.requirements
        if isinstance(requirement.resource_query, ActionWindowQuery)
        and requirement.resource_query.window == ActionWindow.ATTACHMENT
    )

    assert attachment_requirement.confidence == 0.5
    assert plan.status == PlanStatus.UNKNOWN


def test_plan_and_requirement_ids_are_stable_across_hash_seeds():
    project_root = Path(__file__).resolve().parents[2]
    script = """
import json
from pokemon_tcg_ai.heuristics.plans import PlanKind
from pokemon_tcg_ai.models import EnergyType
from tests.heuristics import test_planners as fixtures

raw = fixtures._raw_main([{"type": 12}])
_, context = fixtures._context(
    raw,
    bench_cost=(EnergyType.FIRE, EnergyType.WATER),
    include_water=True,
)
plan = next(
    plan
    for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
    if "card:101:serial:2" in plan.target_entities
)
print(json.dumps([plan.plan_id, sorted(r.requirement_id for r in plan.requirements)]))
"""
    identities = []
    for seed in ("1", "2", "3"):
        environment = os.environ.copy()
        environment["PYTHONHASHSEED"] = seed
        environment["PYTHONPATH"] = str(project_root / "src")
        identities.append(
            subprocess.check_output(
                [sys.executable, "-c", script],
                cwd=project_root,
                env=environment,
                text=True,
            ).strip()
        )

    assert len(set(identities)) == 1
