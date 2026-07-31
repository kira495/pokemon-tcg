from __future__ import annotations

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.heuristics.candidates import generate_candidates
from pokemon_tcg_ai.heuristics.contracts import (
    DECK_PROFILE_SCHEMA_VERSION,
    DeckEvolutionGraph,
    DeckProfile,
)
from pokemon_tcg_ai.heuristics.planners import (
    PHASE3_PLANNERS,
    PlannerContext,
    annotate_candidates,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    AttackDefinition,
    CardDefinition,
    EnergyType,
    PlayerIndex,
    PokemonStage,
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
                base_damage=damage,
            ),
        ),
        pokemon_stage_value=PokemonStage.BASIC,
        cabt_identity_fingerprint="test-catalog",
    )


def _energy() -> CardDefinition:
    return CardDefinition(
        card_id=300,
        name="Energy",
        stage_label="Basic Energy",
        rule="",
        category="Energy",
        previous_stage="",
        hp=None,
        card_type="R",
        weakness="",
        resistance="",
        retreat=None,
        cabt_identity_fingerprint="test-catalog",
    )


def _definitions():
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
            cost=(EnergyType.FIRE,),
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
    index = build_card_definition_index(cards)
    return cards, index, build_definition_link_index(index)


def _profile(cards: dict[int, CardDefinition]) -> DeckProfile:
    return DeckProfile(
        schema_version=DECK_PROFILE_SCHEMA_VERSION,
        deck_fingerprint="phase3-deck",
        profile_fingerprint="phase3-profile",
        definition_fingerprint="phase3-definitions",
        ontology_version="test-ontology",
        card_counts={100: 1, 101: 1, 300: 4},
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


def _context(raw: dict):
    cards, index, links = _definitions()
    parsed = parse_observation(raw, definition_index=links)
    profile = _profile(cards)
    state = build_strategic_state(
        parsed,
        definitions=index,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    return parsed, PlannerContext(strategic_state=state, definitions=cards)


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
    # The bench attacker can promote and attack this turn while the retreat
    # window is open, so its attachment supports a current attacker.
    assert "current_attacker_energy" in by_selection[(1,)].role_tags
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
