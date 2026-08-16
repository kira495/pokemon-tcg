"""Primitive selection contexts must produce non-tie, explainable signals.

Discovery-v1 evidence: 19/19 sampled DRAW_COUNT and 51/51 IS_FIRST decisions
selected index 0 at zero confidence by stable tie-break.  These tests pin the
regression: every primitive context yields a value-separating signal with a
reason, and the deck-tempo rule (not option order) decides IS_FIRST.
"""

from __future__ import annotations

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.component_identity import ComponentKind, ComponentReference
from pokemon_tcg_ai.heuristics.candidates import generate_candidates
from pokemon_tcg_ai.heuristics.contracts import (
    DECK_PROFILE_SCHEMA_VERSION,
    AttackBlueprint,
    DeckEvolutionGraph,
    DeckProfile,
)
from pokemon_tcg_ai.heuristics.planners import (
    PlannerContext,
    PrimitivePlanner,
    annotate_candidates,
)
from pokemon_tcg_ai.heuristics.planners.primitive import (
    deck_prefers_going_first,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    AttackDefinition,
    CardDefinition,
    EnergyType,
    PlayerIndex,
    PokemonStage,
    PrintedDamage,
    PrintedDamageKind,
)
from pokemon_tcg_ai.observation import parse_observation


def _pokemon(
    card_id: int,
    name: str,
    *,
    damage: int,
    cost: tuple[EnergyType, ...],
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
        retreat=1,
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


def _energy(card_id: int = 300) -> CardDefinition:
    return CardDefinition(
        card_id=card_id,
        name="Fire Energy",
        stage_label="Basic Energy",
        rule="",
        category="Energy",
        previous_stage="",
        hp=None,
        card_type="R",
        weakness="",
        resistance="",
        retreat=None,
        energy_type_value=EnergyType.FIRE,
        cabt_identity_fingerprint="test-catalog",
    )


def _profile(
    cards: dict[int, CardDefinition],
    *,
    paths_by_target: dict[int, tuple[tuple[int, ...], ...]] | None = None,
    attack_blueprints: tuple[AttackBlueprint, ...] = (),
) -> DeckProfile:
    return DeckProfile(
        schema_version=DECK_PROFILE_SCHEMA_VERSION,
        deck_fingerprint="primitive-deck",
        profile_fingerprint="primitive-profile",
        definition_fingerprint="primitive-definitions",
        ontology_version="test-ontology",
        card_counts={card_id: 1 for card_id in cards},
        cards=tuple(cards.values()),
        evolution_graph=DeckEvolutionGraph(
            edges=(),
            paths_by_target=paths_by_target
            or {card_id: ((card_id,),) for card_id in cards},
        ),
        attack_blueprints=attack_blueprints,
        role_evidence=(),
        capability_sources=(),
        energy_supply=(),
        search_access=(),
        recovery_access=(),
        prize_liabilities=(),
        unknown_capabilities=(),
    )


def _blueprint(
    card_id: int,
    *,
    damage: int,
    cost: tuple[EnergyType, ...],
    path: tuple[int, ...],
) -> AttackBlueprint:
    return AttackBlueprint(
        source_component=ComponentReference(
            card_id=card_id,
            kind=ComponentKind.ATTACK,
            component_index=0,
            attack_id=card_id * 10,
        ),
        source_card_id=card_id,
        printed_copies=1,
        attack_id=card_id * 10,
        attack_name="Attack",
        evolution_path_options=(path,),
        printed_energy_cost=tuple(
            _wire_energy(unit) for unit in cost
        ),
        printed_damage=PrintedDamage(
            raw=str(damage),
            amount=damage,
            kind=PrintedDamageKind.FIXED,
        ),
        base_damage=damage,
        role_evidence=(),
        setup_requirements=(),
        self_costs=(),
        prize_worth_when_exposed=1,
        semantic_confidence=1.0,
        has_unknown_semantics=False,
    )


def _wire_energy(unit: EnergyType):
    return unit


def _card(card_id: int, serial: int, player: int = 0) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _in_play(card_id: int, serial: int, *, player: int = 0) -> dict:
    return {
        **_card(card_id, serial, player),
        "hp": 150,
        "maxHp": 150,
        "appearThisTurn": False,
        "energies": [],
        "energyCards": [],
        "tools": [],
        "preEvolution": [],
    }


def _player(*, deck_count: int = 30) -> dict:
    return {
        "active": [_in_play(100, 1)],
        "bench": [],
        "benchMax": 5,
        "hand": [_card(300, 3)],
        "handCount": 1,
        "deckCount": deck_count,
        "discard": [],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _opponent() -> dict:
    return {
        "active": [_in_play(200, 4, player=1)],
        "bench": [],
        "benchMax": 5,
        "hand": None,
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


def _raw(context: int, options: list[dict], *, deck_count: int = 30) -> dict:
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
            "players": [_player(deck_count=deck_count), _opponent()],
        },
        "select": {
            "type": 0,
            "context": context,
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


def _annotations(raw: dict, profile: DeckProfile | None = None):
    cards = {
        100: _pokemon(100, "Active", damage=40, cost=(EnergyType.FIRE,)),
        200: _pokemon(200, "Opponent", damage=50, cost=(EnergyType.FIRE,)),
        300: _energy(),
    }
    index = build_card_definition_index(cards)
    links = build_definition_link_index(index)
    parsed = parse_observation(raw, definition_index=links)
    resolved_profile = profile or _profile(cards)
    state = build_strategic_state(
        parsed,
        definitions=index,
        controlled_deck_profile=resolved_profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    context = PlannerContext(strategic_state=state, definitions=cards)
    candidates = generate_candidates(
        parsed,
        deck_profile=resolved_profile,
    ).candidates
    annotations = annotate_candidates(
        context,
        candidates,
        (PrimitivePlanner(),),
    )
    by_selection = {
        candidate.selected_indices: annotation
        for candidate, annotation in zip(candidates, annotations)
    }
    return parsed, by_selection


def test_deck_tempo_rule_branches() -> None:
    cards = {
        100: _pokemon(100, "Basic", damage=40, cost=(EnergyType.FIRE,)),
        300: _energy(),
    }

    stage2 = _profile(
        cards,
        paths_by_target={100: ((100, 101, 102),)},
    )
    prefer, reason = deck_prefers_going_first(stage2)
    assert prefer is True
    assert reason == "deck_tempo_stage2_setup_prefers_first"

    # Removing this branch on replay evidence (strong winning seats go first
    # 93.0% of the time) cost 0.425 [0.359, 0.494] head-to-head over 200
    # same-deck arena games. The branch stays until a rung-4 result says
    # otherwise.
    turn_one = _profile(
        cards,
        attack_blueprints=(
            _blueprint(
                100,
                damage=30,
                cost=(EnergyType.FIRE,),
                path=(100,),
            ),
        ),
    )
    prefer, reason = deck_prefers_going_first(turn_one)
    assert prefer is False
    assert reason == "deck_tempo_turn_one_attack_prefers_second"

    default = _profile(cards)
    prefer, reason = deck_prefers_going_first(default)
    assert prefer is True
    assert reason == "deck_tempo_default_first_player_advantage"


def test_is_first_decided_by_deck_tempo_not_option_order() -> None:
    raw = _raw(41, [{"type": 1}, {"type": 2}])
    _, by_selection = _annotations(raw)
    yes = by_selection[(0,)]
    no = by_selection[(1,)]
    assert yes.component_values["primitive_preference"] > 0
    assert no.component_values["primitive_preference"] < 0
    assert "is_first_resolved_by_deck_tempo_rule" in yes.reason_codes
    assert (
        yes.component_values["primitive_preference"]
        != no.component_values["primitive_preference"]
    )


def test_mulligan_accepts_extra_draw() -> None:
    raw = _raw(42, [{"type": 1}, {"type": 2}])
    _, by_selection = _annotations(raw)
    yes = by_selection[(0,)]
    no = by_selection[(1,)]
    assert yes.component_values["primitive_preference"] > 0
    assert no.component_values["primitive_preference"] < 0
    assert "mulligan_extra_draw_accepted" in yes.reason_codes


def test_draw_count_prefers_larger_value() -> None:
    raw = _raw(
        38,
        [
            {"type": 0, "number": 1},
            {"type": 0, "number": 2},
            {"type": 0, "number": 3},
        ],
    )
    _, by_selection = _annotations(raw)
    values = [
        by_selection[(index,)].component_values["primitive_preference"]
        for index in range(3)
    ]
    assert values[0] < values[1] < values[2]
    assert (
        "draw_count_valued_by_card_advantage"
        in by_selection[(2,)].reason_codes
    )


def test_draw_count_flags_deck_out() -> None:
    raw = _raw(
        38,
        [
            {"type": 0, "number": 1},
            {"type": 0, "number": 4},
        ],
        deck_count=3,
    )
    _, by_selection = _annotations(raw)
    safe = by_selection[(0,)]
    overdraw = by_selection[(1,)]
    assert "deck_out_risk" not in safe.component_values
    assert overdraw.component_values["deck_out_risk"] == 1.0


def test_coin_call_is_non_silent() -> None:
    raw = _raw(46, [{"type": 1}, {"type": 2}])
    _, by_selection = _annotations(raw)
    for annotation_item in by_selection.values():
        assert "coin_call_no_strategic_asymmetry" in annotation_item.reason_codes
        assert "primitive_preference" in annotation_item.component_values


def test_bare_confirmation_defaults_to_accept() -> None:
    raw = _raw(43, [{"type": 1}, {"type": 2}])
    _, by_selection = _annotations(raw)
    yes = by_selection[(0,)]
    no = by_selection[(1,)]
    assert yes.component_values["primitive_preference"] > 0
    assert no.component_values["primitive_preference"] < 0
    assert "optional_confirmation_accepted" in yes.reason_codes
