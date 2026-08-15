"""Effective-damage interval estimation from printed values and exact IR.

Discovery-v1 evidence: multiplier and effect-derived attacks (Bellowing
Thunder, Hammer-lanche, Riptide) were valued at printed base 0, and weakness
was applied nowhere in the heuristics package.  These tests pin the interval
semantics on the real card pool plus synthetic weakness pairs.
"""

from __future__ import annotations

from pokemon_tcg_ai.heuristics.damage import (
    DamageEstimate,
    apply_defender_modifiers,
    estimate_attack_damage,
    printed_estimate,
)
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

from tests.scenarios.support import real_catalog


def _in_play(card_id, serial, player=0, energy_ids=(), hp=220, max_hp=220):
    return {
        "id": card_id,
        "serial": serial,
        "playerIndex": player,
        "hp": hp,
        "maxHp": max_hp,
        "appearThisTurn": False,
        "energies": [0] * len(energy_ids),
        "energyCards": [
            {"id": energy_id, "serial": 100 + serial * 10 + index, "playerIndex": player}
            for index, energy_id in enumerate(energy_ids)
        ],
        "tools": [],
        "preEvolution": [],
    }


def _player(active, bench=(), discard=(), deck_count=30):
    return {
        "active": [active],
        "bench": list(bench),
        "benchMax": 5,
        "hand": [],
        "handCount": 0,
        "deckCount": deck_count,
        "discard": [
            {"id": card_id, "serial": 900 + index, "playerIndex": 0}
            for index, card_id in enumerate(discard)
        ],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _raw(own, opponent):
    return {
        "current": {
            "turn": 5,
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
            "players": [own, opponent],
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
            "option": [{"type": 14}],
        },
    }


def _snapshot(own, opponent):
    cards, _, links = real_catalog()
    parsed = parse_observation(_raw(own, opponent), definition_index=links)
    return cards, parsed.snapshot


def test_bellowing_thunder_scales_with_attached_basic_energy() -> None:
    cards, snapshot = _snapshot(
        _player(_in_play(63, 1, energy_ids=(2, 2, 3))),
        _player(_in_play(121, 2, player=1)),
    )
    attacker = snapshot.player(PlayerIndex.PLAYER_0).active
    estimate = estimate_attack_damage(
        cards[63].attacks[1],
        snapshot=snapshot,
        actor=PlayerIndex.PLAYER_0,
        attacker=attacker,
        definitions=cards,
    )
    assert estimate.floor == 0
    assert estimate.likely == 210
    assert estimate.ceiling == 210
    assert estimate.productive
    assert not estimate.scaling_unresolved


def test_riptide_counts_visible_discard_exactly() -> None:
    cards, snapshot = _snapshot(
        _player(_in_play(721, 1), discard=(3, 3, 3, 3, 1)),
        _player(_in_play(121, 2, player=1)),
    )
    attacker = snapshot.player(PlayerIndex.PLAYER_0).active
    estimate = estimate_attack_damage(
        cards[721].attacks[0],
        snapshot=snapshot,
        actor=PlayerIndex.PLAYER_0,
        attacker=attacker,
        definitions=cards,
    )
    assert (estimate.floor, estimate.likely, estimate.ceiling) == (80, 80, 80)
    assert estimate.confidence == 1.0


def test_hammer_lanche_uses_deck_expectation_and_is_chance_tagged() -> None:
    cards, snapshot = _snapshot(
        _player(_in_play(723, 1), discard=(3, 3, 3, 3)),
        _player(_in_play(121, 2, player=1)),
    )
    attacker = snapshot.player(PlayerIndex.PLAYER_0).active
    estimate = estimate_attack_damage(
        cards[723].attacks[0],
        snapshot=snapshot,
        actor=PlayerIndex.PLAYER_0,
        attacker=attacker,
        definitions=cards,
        deck_card_counts={3: 10, 723: 2, 419: 4},
    )
    # 10 matching in list, 4 visible in discard -> 6 unseen of 30 deck,
    # milling 6 gives expectation 100 * 6 * 6/30 = 120.
    assert estimate.floor == 0
    assert estimate.likely == 120
    assert estimate.ceiling == 600
    assert estimate.chance_driven
    assert estimate.productive


def test_power_splash_counts_attached_energy_units() -> None:
    # Fourth independent scaling mechanic: attached_energy_count.  Lapras ex
    # "Power Splash" multiplies 40 by the Energy attached to the attacking
    # Pokemon itself (two units here).
    cards, snapshot = _snapshot(
        _player(
            _in_play(154, 1, energy_ids=(3, 3)),
            bench=[_in_play(721, 3, energy_ids=(3,))],
        ),
        _player(_in_play(121, 2, player=1)),
    )
    attacker = snapshot.player(PlayerIndex.PLAYER_0).active
    estimate = estimate_attack_damage(
        cards[154].attacks[0],
        snapshot=snapshot,
        actor=PlayerIndex.PLAYER_0,
        attacker=attacker,
        definitions=cards,
    )
    assert estimate.likely == 80
    assert estimate.productive
    assert not estimate.chance_driven


def test_fixed_attack_stays_exact_printed() -> None:
    cards, snapshot = _snapshot(
        _player(_in_play(121, 1)),
        _player(_in_play(63, 2, player=1)),
    )
    attacker = snapshot.player(PlayerIndex.PLAYER_0).active
    estimate = estimate_attack_damage(
        cards[121].attacks[0],
        snapshot=snapshot,
        actor=PlayerIndex.PLAYER_0,
        attacker=attacker,
        definitions=cards,
    )
    assert (estimate.floor, estimate.likely, estimate.ceiling) == (70, 70, 70)
    assert estimate.confidence == 1.0
    assert not estimate.chance_driven


def _synthetic(card_id, *, energy_type, weakness=None, resistance=None):
    return CardDefinition(
        card_id=card_id,
        name=f"Synthetic {card_id}",
        stage_label="Basic Pokemon",
        rule="",
        category="Pokemon",
        previous_stage="",
        hp=150,
        card_type=energy_type.value,
        weakness=weakness.value if weakness else "",
        resistance=resistance.value if resistance else "",
        retreat=1,
        attacks=(
            AttackDefinition(
                name="Hit",
                cost="{C}",
                damage="60",
                effect="",
                attack_id=card_id * 10,
                card_id=card_id,
                cost_types=(EnergyType.COLORLESS,),
                printed_damage=PrintedDamage(
                    raw="60",
                    amount=60,
                    kind=PrintedDamageKind.FIXED,
                ),
                base_damage=60,
            ),
        ),
        pokemon_stage_value=PokemonStage.BASIC,
        weakness_type=weakness,
        resistance_type=resistance,
        cabt_identity_fingerprint="test-catalog",
    )


def test_weakness_doubles_and_resistance_subtracts() -> None:
    attacker = _synthetic(9001, energy_type=EnergyType.FIRE)
    weak_defender = _synthetic(
        9002,
        energy_type=EnergyType.WATER,
        weakness=EnergyType.FIRE,
    )
    resistant_defender = _synthetic(
        9003,
        energy_type=EnergyType.WATER,
        resistance=EnergyType.FIRE,
    )
    base = printed_estimate(60)

    doubled = apply_defender_modifiers(
        base,
        attacker_definition=attacker,
        defender_definition=weak_defender,
    )
    assert (doubled.floor, doubled.likely, doubled.ceiling) == (120, 120, 120)
    assert "weakness_applied" in doubled.provenance

    reduced = apply_defender_modifiers(
        base,
        attacker_definition=attacker,
        defender_definition=resistant_defender,
    )
    assert (reduced.floor, reduced.likely, reduced.ceiling) == (30, 30, 30)
    assert "resistance_applied" in reduced.provenance

    unchanged = apply_defender_modifiers(
        base,
        attacker_definition=attacker,
        defender_definition=_synthetic(9004, energy_type=EnergyType.WATER),
    )
    assert unchanged == base


def test_unresolved_multiplier_keeps_printed_floor_with_tag() -> None:
    attack = AttackDefinition(
        name="Mystery Scaling",
        cost="{C}",
        damage="50×",
        effect="Does 50 damage for each unknowable thing.",
        attack_id=90010,
        card_id=9001,
        cost_types=(EnergyType.COLORLESS,),
        printed_damage=PrintedDamage(
            raw="50×",
            amount=50,
            kind=PrintedDamageKind.MULTIPLIER,
        ),
        base_damage=0,
    )
    estimate = estimate_attack_damage(
        attack,
        snapshot=None,
        actor=PlayerIndex.PLAYER_0,
        attacker=None,
        definitions={},
    )
    assert estimate.scaling_unresolved
    assert estimate.likely == 0
    assert estimate.confidence == 0.3
    assert "scaling_unresolved" in estimate.provenance


def test_estimate_orders_are_normalized() -> None:
    estimate = DamageEstimate(
        floor=50,
        likely=30,
        ceiling=10,
        confidence=0.5,
        provenance=("printed",),
    )
    assert estimate.floor == 50
    assert estimate.likely == 50
    assert estimate.ceiling == 50
