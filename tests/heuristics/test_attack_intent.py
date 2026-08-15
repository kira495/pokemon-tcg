"""Attack-resolution intent payloads and their continuation consumption.

Discovery-v1 evidence: 11 of 13 Bellowing Thunder DISCARD_ENERGY_CARD
follow-ups selected the empty set at score 0, so root attacks whiffed.  The
root decision now records required damage/units on the outgoing intent, and
the discard planner scores minimum-sufficient sets above both the empty set
and excess discards.
"""

from __future__ import annotations

from pokemon_tcg_ai.heuristics.baseline import run_heuristic_baseline
from pokemon_tcg_ai.heuristics.damage import primary_per_unit_damage
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation

from tests.scenarios.support import (
    real_catalog,
    real_profile,
    selection_prompt,
)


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
            {
                "id": energy_id,
                "serial": 100 + serial * 10 + index,
                "playerIndex": player,
            }
            for index, energy_id in enumerate(energy_ids)
        ],
        "tools": [],
        "preEvolution": [],
    }


def _player(active, bench=(), deck_count=30):
    return {
        "active": [active],
        "bench": list(bench),
        "benchMax": 5,
        "hand": [],
        "handCount": 0,
        "deckCount": deck_count,
        "discard": [],
        "prize": [None] * 6,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _raw(select, *, defender_hp=140):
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
            "players": [
                _player(_in_play(63, 1, energy_ids=(2, 2, 3))),
                _player(
                    _in_play(
                        121,
                        2,
                        player=1,
                        hp=defender_hp,
                        max_hp=320,
                    )
                ),
            ],
        },
        "select": select,
    }


def _decide(raw, *, incoming_intent=None):
    cards, definitions, links = real_catalog()
    parsed = parse_observation(raw, definition_index=links)
    return run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=real_profile((63,)),
        root_player=PlayerIndex.PLAYER_0,
        incoming_intent=incoming_intent,
    )


def test_primary_per_unit_damage_reads_multiplier_literal() -> None:
    cards, _, _ = real_catalog()
    assert primary_per_unit_damage(cards[63].attacks[1]) == 70
    assert primary_per_unit_damage(cards[121].attacks[0]) is None


def test_root_attack_records_knockout_payload() -> None:
    result = _decide(
        _raw(selection_prompt([{"type": 13, "attackId": 72}, {"type": 14}]))
    )
    assert result.selected_indices == (0,)
    intent = result.outgoing_intent
    assert intent is not None
    targets = set(intent.role_targets)
    assert "attack_intent:principle=minimize_discard" in targets
    assert "attack_intent:required_units=2" in targets
    assert "attack_intent:per_unit=70" in targets
    assert "attack_intent:required_damage=140" in targets


def test_root_attack_without_knockout_presses_max_pressure() -> None:
    # 320 HP is beyond the 210 ceiling, so the continuation should press.
    result = _decide(
        _raw(
            selection_prompt([{"type": 13, "attackId": 72}, {"type": 14}]),
            defender_hp=320,
        )
    )
    intent = result.outgoing_intent
    assert intent is not None
    assert "attack_intent:principle=max_pressure" in intent.role_targets


def test_discard_continuation_selects_minimum_sufficient_set() -> None:
    root = _decide(
        _raw(selection_prompt([{"type": 13, "attackId": 72}, {"type": 14}]))
    )
    intent = root.outgoing_intent
    assert intent is not None

    energy_options = [
        {
            "type": 5,
            "area": 4,
            "index": 0,
            "playerIndex": 0,
            "energyIndex": index,
        }
        for index in range(3)
    ]
    continuation = _raw(
        selection_prompt(
            energy_options,
            context=26,
            minimum=0,
            maximum=3,
        )
    )
    result = _decide(continuation, incoming_intent=intent)
    assert len(result.selected_indices) == 2
    assert (
        "discard_meets_root_attack_knockout_requirement"
        in result.selected_assessment.reason_codes
    )


def test_discard_continuation_without_intent_keeps_prior_behavior() -> None:
    energy_options = [
        {
            "type": 5,
            "area": 4,
            "index": 0,
            "playerIndex": 0,
            "energyIndex": index,
        }
        for index in range(3)
    ]
    continuation = _raw(
        selection_prompt(
            energy_options,
            context=26,
            minimum=0,
            maximum=3,
        )
    )
    result = _decide(continuation)
    assert "attack_resolution_discard" not in (
        result.selected_assessment.role_tags
    )
