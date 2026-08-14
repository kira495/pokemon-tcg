from __future__ import annotations

from dataclasses import fields

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.effects.ir import (
    ActivationSpec,
    EffectSource,
    NoOpNode,
    SemanticEffect,
    TriggerKind,
)
from pokemon_tcg_ai.heuristics.candidates import generate_candidates
from pokemon_tcg_ai.heuristics.intent import (
    ContingentRecommendation,
    IntentResolutionStatus,
    ResolutionIntent,
    create_resolution_intent,
    intent_stores_no_future_choice_indices,
    resolve_resolution_intent,
)
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    AttackDefinition,
    CardDefinition,
    EnergyType,
    PokemonStage,
)
from pokemon_tcg_ai.observation import parse_observation


def _semantic_effect(
    attack_id: int,
    *,
    component_index: int,
) -> SemanticEffect:
    return SemanticEffect(
        source=EffectSource(
            card_id=100,
            card_name="Source",
            component_kind="attack",
            component_name=f"Attack {attack_id}",
            component_index=component_index,
            attack_id=attack_id,
        ),
        activation=ActivationSpec(
            trigger=TriggerKind.ATTACK_RESOLUTION,
        ),
        body=NoOpNode(reason="test"),
        raw_text="",
        compiler_version="test",
    )


def _pokemon(
    card_id: int,
    name: str,
    *,
    attacks: tuple[AttackDefinition, ...] = (),
) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name=name,
        stage_label="Basic Pokemon",
        rule="",
        category="Pokemon",
        previous_stage="",
        hp=100,
        card_type="R",
        weakness="",
        resistance="",
        retreat=1,
        attacks=attacks,
        pokemon_stage_value=PokemonStage.BASIC,
        cabt_identity_fingerprint="test-catalog",
    )


def _definitions():
    effects = (
        _semantic_effect(11, component_index=0),
        _semantic_effect(12, component_index=1),
    )
    attacks = tuple(
        AttackDefinition(
            name=f"Attack {effect.source.attack_id}",
            cost="{C}",
            damage="30",
            effect="",
            attack_id=effect.source.attack_id,
            card_id=100,
            component_index=effect.source.component_index,
            cost_types=(EnergyType.COLORLESS,),
            base_damage=30,
            semantic_effects=(effect,),
        )
        for effect in effects
    )
    cards = {
        100: _pokemon(100, "Source", attacks=attacks),
        200: _pokemon(200, "Target"),
    }
    return build_definition_link_index(build_card_definition_index(cards))


def _card(card_id: int, serial: int, player: int) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _in_play(card_id: int, serial: int, player: int) -> dict:
    return {
        **_card(card_id, serial, player),
        "hp": 100,
        "maxHp": 100,
        "appearThisTurn": False,
        "energies": [],
        "energyCards": [],
        "tools": [],
        "preEvolution": [],
    }


def _player(active: list[dict | None], *, hidden_hand: bool = False) -> dict:
    return {
        "active": active,
        "bench": [],
        "benchMax": 5,
        "hand": None if hidden_hand else [],
        "handCount": 0,
        "deckCount": 30,
        "discard": [],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _current(*, result: int = -1) -> dict:
    return {
        "turn": 2,
        "turnActionCount": 3,
        "yourIndex": 0,
        "firstPlayer": 0,
        "supporterPlayed": False,
        "stadiumPlayed": False,
        "energyAttached": False,
        "retreated": False,
        "result": result,
        "stadium": [],
        "looking": None,
        "players": [
            _player([_in_play(100, 1, 0)]),
            _player([_in_play(200, 2, 1)], hidden_hand=True),
        ],
    }


def _select(
    *,
    select_type: int,
    context: int,
    options: list[dict],
    effect: dict | None = None,
) -> dict:
    return {
        "type": select_type,
        "context": context,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": effect,
        "deck": None,
        "option": options,
    }


def _parse(raw: dict):
    return parse_observation(raw, definition_index=_definitions())


def _root_observation(*, result: int = -1):
    return _parse(
        {
            "current": _current(result=result),
            "select": _select(
                select_type=0,
                context=0,
                options=[{"type": 13, "attackId": 11}],
            ),
        }
    )


def _dependent_observation(*, attack_id: int = 11):
    return _parse(
        {
            "current": _current(),
            "logs": [
                {
                    "type": 15,
                    "playerIndex": 0,
                    "cardId": 100,
                    "serial": 1,
                    "attackId": attack_id,
                }
            ],
            "select": _select(
                select_type=1,
                context=15,
                effect=_card(100, 1, 0),
                options=[
                    {
                        "type": 3,
                        "area": 4,
                        "index": 0,
                        "playerIndex": 1,
                    }
                ],
            ),
        }
    )


def _intent(*, with_recommendation: bool = False):
    root = _root_observation()
    root_candidate = generate_candidates(root).candidates[0]
    source = root_candidate.source_components[0]
    recommendations = (
        (
            ContingentRecommendation(
                source_component=source,
                role_tags=("context:damage",),
                branch_consensus=True,
                confidence=1.0,
                evidence=("all_visible_branches_agree",),
            ),
        )
        if with_recommendation
        else ()
    )
    intent = create_resolution_intent(
        root,
        root_candidate,
        chosen_plan_ids=("plan:attack-now",),
        obligations_to_complete=("obligation:take-prize",),
        obligations_to_preserve=("obligation:keep-energy",),
        role_targets=("context:damage",),
        chosen_goal_ids=("goal:attack-now",),
        chosen_route_ids=("route:attack-now",),
        allocation_id="allocation:attack-now",
        reservation_bindings=(
            ("claim:attack-energy", "card:energy:instance:0"),
        ),
        contingent_recommendations=recommendations,
    )
    assert intent is not None
    return root, root_candidate, intent


def test_intent_contract_has_no_future_choice_index_fields():
    assert intent_stores_no_future_choice_indices()
    names = {field.name for field in fields(ResolutionIntent)}
    assert "selected_indices" not in names
    assert "choice_index" not in names


def test_unique_visible_consensus_recommendation_is_followed():
    _, _, intent = _intent(with_recommendation=True)
    dependent = _dependent_observation()
    generated = generate_candidates(dependent)

    resolution = resolve_resolution_intent(
        intent,
        dependent,
        generated.candidates,
    )

    assert resolution.status == IntentResolutionStatus.FOLLOWED
    assert (
        resolution.recommended_candidate_id
        == generated.candidates[0].candidate_id
    )
    assert resolution.active_intent == intent
    assert resolution.seed_plan_ids == ("plan:attack-now",)
    assert resolution.seed_goal_ids == ("goal:attack-now",)
    assert resolution.seed_route_ids == ("route:attack-now",)
    assert resolution.allocation_id == "allocation:attack-now"
    assert resolution.reservation_bindings == (
        ("claim:attack-energy", "card:energy:instance:0"),
    )
    assert set(resolution.seed_obligation_ids) == {
        "obligation:keep-energy",
        "obligation:take-prize",
    }


def test_missing_consensus_replans_with_stable_plan_and_obligation_seeds():
    _, _, intent = _intent()
    dependent = _dependent_observation()
    generated = generate_candidates(dependent)

    resolution = resolve_resolution_intent(
        intent,
        dependent,
        generated.candidates,
    )

    assert resolution.status == IntentResolutionStatus.REPLAN
    assert resolution.recommended_candidate_id is None
    assert "no_contingent_recommendation" in resolution.reason_codes
    assert resolution.seed_candidate_ids == (
        generated.candidates[0].candidate_id,
    )
    assert resolution.active_intent == intent


def test_intent_expires_on_terminal_main_return_and_source_conflict():
    root, _, intent = _intent()
    terminal = _root_observation(result=0)
    conflicting = _dependent_observation(attack_id=12)

    terminal_result = resolve_resolution_intent(intent, terminal, ())
    main_result = resolve_resolution_intent(
        intent,
        root,
        generate_candidates(root).candidates,
    )
    conflicting_result = resolve_resolution_intent(
        intent,
        conflicting,
        generate_candidates(conflicting).candidates,
    )

    assert terminal_result.status == IntentResolutionStatus.EXPIRED
    assert terminal_result.reason_codes == ("terminal_result",)
    assert main_result.status == IntentResolutionStatus.EXPIRED
    assert main_result.reason_codes == ("returned_to_main",)
    assert conflicting_result.status == IntentResolutionStatus.EXPIRED
    assert conflicting_result.reason_codes == ("source_conflict",)
    assert terminal_result.active_intent is None
    assert main_result.active_intent is None
    assert conflicting_result.active_intent is None


def test_prompt_mismatched_candidates_abandon_intent_as_integrity_fault():
    root, root_candidate, intent = _intent()
    dependent = _dependent_observation()

    resolution = resolve_resolution_intent(
        intent,
        dependent,
        (root_candidate,),
    )

    assert resolution.status == IntentResolutionStatus.ABANDONED
    assert resolution.reason_codes == ("candidate_integrity_fault",)
    assert resolution.active_intent is None
