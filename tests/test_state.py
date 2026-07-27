from __future__ import annotations

import json
import unittest
from pathlib import Path

from pokemon_tcg_ai.cabt_protocol import GameResult
from pokemon_tcg_ai.models import (
    BadStatus,
    EnergyType,
    GameResultState,
    StatusCondition,
    TurnPlayerSource,
    Zone,
)
from pokemon_tcg_ai.state import parse_snapshot


ROOT = Path(__file__).resolve().parents[1]
LINUX_HIDDEN_ACTIVE = (
    ROOT
    / "tests"
    / "fixtures"
    / "cabt_observation"
    / "linux_v1_hidden_active.json"
)


def _card(card_id: int, serial: int, player: int) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _pokemon(
    card_id: int,
    serial: int,
    player: int,
    *,
    energies: list[int] | None = None,
    energy_cards: list[dict | None] | None = None,
    tools: list[dict | None] | None = None,
    pre_evolution: list[dict | None] | None = None,
) -> dict:
    return {
        "id": card_id,
        "serial": serial,
        "playerIndex": player,
        "hp": 100,
        "maxHp": 120,
        "appearThisTurn": False,
        "energies": energies or [],
        "energyCards": energy_cards or [],
        "tools": tools or [],
        "preEvolution": pre_evolution or [],
    }


def _player(
    index: int,
    *,
    active: list[dict | None] | None = None,
    bench: list[dict | None] | None = None,
    hand: list[dict | None] | None = None,
    prize: list[dict | None] | None = None,
    deck: list[dict | None] | None = None,
    statuses: set[str] | None = None,
) -> dict:
    statuses = statuses or set()
    raw = {
        "active": active or [],
        "bench": bench or [],
        "benchMax": 5,
        "deckCount": len(deck) if deck is not None else 40,
        "discard": [],
        "prize": prize or [],
        "handCount": len(hand) if hand is not None else 4,
        "hand": hand,
        "poisoned": "poisoned" in statuses,
        "burned": "burned" in statuses,
        "asleep": "asleep" in statuses,
        "paralyzed": "paralyzed" in statuses,
        "confused": "confused" in statuses,
    }
    if deck is not None:
        raw["deck"] = deck
    return raw


def _observation(
    *,
    players: list[dict] | None = None,
    turn: int = 4,
    first_player: int = 0,
    your_index: int = 1,
    result: int = -1,
    looking: list[dict | None] | None = None,
) -> dict:
    return {
        "current": {
            "turn": turn,
            "turnActionCount": 3,
            "yourIndex": your_index,
            "firstPlayer": first_player,
            "supporterPlayed": True,
            "stadiumPlayed": False,
            "energyAttached": True,
            "retreated": False,
            "result": result,
            "stadium": [],
            "looking": looking,
            "players": players
            or [_player(0, hand=None), _player(1, hand=[])],
        }
    }


class SnapshotRepresentationTest(unittest.TestCase):
    def test_historical_linux_hidden_active_slot_is_not_dropped(self) -> None:
        fixture = json.loads(LINUX_HIDDEN_ACTIVE.read_text(encoding="utf-8"))
        snapshot = parse_snapshot(fixture["observation"])
        self.assertIsNotNone(snapshot)
        assert snapshot is not None

        player_zero = snapshot.player(0)
        self.assertTrue(player_zero.has_active_slot)
        self.assertEqual(player_zero.active_slots, (None,))
        self.assertIsNone(player_zero.active)
        self.assertEqual(snapshot.decision_player_index, 1)
        self.assertEqual(snapshot.view_player_index, 1)
        self.assertIsNone(snapshot.turn_player_index)
        self.assertEqual(snapshot.turn_player_source, TurnPlayerSource.SETUP)
        self.assertEqual(snapshot.issues, ())

    def test_invalid_required_state_remains_unknown_instead_of_zero(self) -> None:
        active = _pokemon(100, 500, 0)
        active.pop("hp")
        active.pop("maxHp")
        player_zero = _player(0, active=[active], hand=None)
        player_zero.pop("benchMax")
        player_zero.pop("handCount")
        player_zero.pop("deckCount")
        observation = _observation(
            players=[player_zero, _player(1, hand=None)]
        )
        observation["current"].pop("yourIndex")
        observation["current"].pop("turn")

        snapshot = parse_snapshot(observation)
        assert snapshot is not None
        assert snapshot.player(0).active is not None
        self.assertIsNone(snapshot.decision_player_index)
        self.assertIsNone(snapshot.view_player_index)
        self.assertIsNone(snapshot.turn)
        self.assertIsNone(snapshot.player(0).active.hp)
        self.assertIsNone(snapshot.player(0).active.max_hp)
        self.assertIsNone(snapshot.player(0).active.damage)
        self.assertIsNone(snapshot.player(0).bench_max)
        self.assertIsNone(snapshot.player(0).hand_count)
        self.assertIsNone(snapshot.player(0).deck_count)
        self.assertIsNone(snapshot.us)
        self.assertIsNone(snapshot.opponent)
        self.assertIsNone(snapshot.decision_player)

    def test_retained_snapshot_payload_is_deeply_immutable(self) -> None:
        observation = _observation()
        snapshot = parse_snapshot(observation)
        assert snapshot is not None

        observation["current"]["players"][0]["bench"].append(
            _pokemon(99, 99, 0)
        )
        self.assertEqual(snapshot.raw["players"][0]["bench"], [])
        with self.assertRaises(TypeError):
            snapshot.raw["turn"] = 99

    def test_all_position_bearing_arrays_retain_hidden_slots(self) -> None:
        known_bench = _pokemon(20, 200, 0)
        obs = _observation(
            players=[
                _player(
                    0,
                    active=[None],
                    bench=[None, known_bench],
                    hand=[_card(1, 10, 0), None, _card(2, 11, 0)],
                    prize=[None, _card(3, 12, 0), None],
                    deck=[None, _card(4, 13, 0)],
                ),
                _player(1, hand=None),
            ],
            looking=[None, _card(5, 14, 0)],
        )
        snapshot = parse_snapshot(obs)
        assert snapshot is not None
        player = snapshot.player(0)

        self.assertEqual(len(player.active_slots), 1)
        self.assertEqual(len(player.bench), 2)
        self.assertIsNone(player.bench[0])
        self.assertEqual(player.bench[1].card_id, 20)
        self.assertEqual(len(player.hand or ()), 3)
        self.assertIsNone(player.hand[1])
        self.assertEqual(len(player.prize), 3)
        self.assertIsNone(player.prize[2])
        self.assertEqual(len(player.deck or ()), 2)
        self.assertEqual(len(snapshot.looking or ()), 2)
        self.assertIsNone(snapshot.looking[0])

        snapshot_from_zero = parse_snapshot(
            {**obs, "current": {**obs["current"], "yourIndex": 0}}
        )
        assert snapshot_from_zero is not None
        self.assertEqual(
            snapshot_from_zero.player(0).hand[2].card_id,
            2,
        )
        self.assertEqual(
            snapshot_from_zero.player(0).bench[1].card_id,
            20,
        )
        self.assertIsNone(snapshot_from_zero.player(0).bench[0])

    def test_attachments_have_physical_locations_and_host_identity(self) -> None:
        active = _pokemon(
            100,
            500,
            0,
            energies=[2, 2, 10],
            energy_cards=[_card(2, 30, 0), _card(999, 31, 0)],
            tools=[_card(1159, 32, 0)],
            pre_evolution=[_card(90, 33, 0)],
        )
        snapshot = parse_snapshot(
            _observation(
                players=[
                    _player(0, active=[active], hand=[]),
                    _player(1, hand=None),
                ],
                your_index=0,
            )
        )
        assert snapshot is not None
        pokemon = snapshot.player(0).active
        assert pokemon is not None

        self.assertEqual(
            pokemon.energy_units,
            (
                EnergyType.FIRE,
                EnergyType.FIRE,
                EnergyType.ANY,
            ),
        )
        self.assertEqual(pokemon.energy_dense_indices, (2, 2, 10))
        self.assertEqual(pokemon.energy_count, 3)
        self.assertEqual(pokemon.energy_card_count, 2)
        self.assertEqual(pokemon.energy_cards[0].zone, Zone.ENERGY)
        self.assertEqual(pokemon.tools[0].zone, Zone.TOOL)
        self.assertEqual(
            pokemon.evolution_stack[0].zone,
            Zone.PRE_EVOLUTION,
        )
        for attachment in (
            *pokemon.energy_cards,
            *pokemon.tools,
            *pokemon.evolution_stack,
        ):
            self.assertEqual(attachment.attached_to.card_id, 100)
            self.assertEqual(attachment.attached_to.serial, 500)
            self.assertEqual(attachment.host_zone, Zone.ACTIVE)
            self.assertEqual(attachment.host_index, 0)

    def test_effective_energy_does_not_fall_back_to_card_count(self) -> None:
        active = _pokemon(
            100,
            500,
            0,
            energies=[],
            energy_cards=[_card(2, 30, 0)],
        )
        snapshot = parse_snapshot(
            _observation(
                players=[
                    _player(0, active=[active], hand=[]),
                    _player(1, hand=None),
                ],
                your_index=0,
            )
        )
        assert snapshot is not None
        pokemon = snapshot.player(0).active
        assert pokemon is not None
        self.assertEqual(pokemon.energy_count, 0)
        self.assertEqual(pokemon.energy_card_count, 1)

    def test_attachment_indexes_are_stable_even_for_unknown_slots(self) -> None:
        active = _pokemon(
            100,
            500,
            0,
            energy_cards=[None, _card(2, 30, 0)],
        )
        snapshot = parse_snapshot(
            _observation(
                players=[
                    _player(0, active=[active], hand=[]),
                    _player(1, hand=None),
                ],
                your_index=0,
            )
        )
        assert snapshot is not None
        pokemon = snapshot.player(0).active
        assert pokemon is not None
        self.assertEqual(len(pokemon.energy_cards), 2)
        self.assertIsNone(pokemon.energy_cards[0])
        self.assertEqual(pokemon.energy_cards[1].zone_index, 1)

    def test_players_remain_fixed_while_view_and_turn_are_explicit(self) -> None:
        snapshot = parse_snapshot(_observation(turn=4, first_player=0))
        assert snapshot is not None

        self.assertEqual([player.index for player in snapshot.players], [0, 1])
        self.assertEqual(snapshot.us.index, 1)
        self.assertEqual(snapshot.opponent.index, 0)
        self.assertEqual(snapshot.decision_player.index, 1)
        self.assertEqual(snapshot.turn_player_index, 1)
        self.assertEqual(
            snapshot.turn_player_source,
            TurnPlayerSource.TURN_FORMULA,
        )

        snapshot = parse_snapshot(_observation(turn=3, first_player=1))
        assert snapshot is not None
        self.assertEqual(snapshot.turn_player_index, 1)

    def test_statuses_live_on_active_and_invalid_combinations_are_reported(self) -> None:
        active = _pokemon(100, 500, 0)
        snapshot = parse_snapshot(
            _observation(
                players=[
                    _player(
                        0,
                        active=[active],
                        hand=[],
                        statuses={"poisoned", "burned", "asleep"},
                    ),
                    _player(1, hand=None),
                ],
                your_index=0,
            )
        )
        assert snapshot is not None
        pokemon = snapshot.player(0).active
        assert pokemon is not None
        self.assertEqual(
            pokemon.statuses,
            {
                StatusCondition.POISONED,
                StatusCondition.BURNED,
                StatusCondition.ASLEEP,
            },
        )
        self.assertEqual(snapshot.player(0).statuses, pokemon.statuses)
        self.assertEqual(
            pokemon.special_conditions.bad_status,
            BadStatus.ASLEEP,
        )
        self.assertTrue(pokemon.special_conditions.poisoned)
        self.assertTrue(pokemon.special_conditions.burned)

    def test_future_energy_indices_are_preserved(self) -> None:
        active = _pokemon(100, 500, 0, energies=[2, 99])
        snapshot = parse_snapshot(
            _observation(
                players=[
                    _player(0, active=[active], hand=[]),
                    _player(1, hand=None),
                ],
                your_index=0,
            )
        )
        assert snapshot is not None
        pokemon = snapshot.player(0).active
        assert pokemon is not None
        self.assertEqual(pokemon.energy_units, (EnergyType.FIRE, 99))
        self.assertEqual(pokemon.energy_dense_indices, (2, 99))

    def test_conflicting_bad_statuses_are_diagnosed(self) -> None:
        active = _pokemon(100, 500, 0)
        conflicting = _player(
            0,
            active=[active],
            hand=[],
            statuses={"asleep", "confused"},
        )
        snapshot = parse_snapshot(
            _observation(
                players=[conflicting, _player(1, hand=None)],
                your_index=0,
            )
        )
        assert snapshot is not None
        self.assertIn(
            "conflicting_special_conditions",
            {issue.code for issue in snapshot.issues},
        )

    def test_result_is_typed_without_losing_future_values(self) -> None:
        snapshot = parse_snapshot(_observation(result=0))
        assert snapshot is not None
        self.assertEqual(snapshot.result, GameResult.PLAYER_0_WIN)
        self.assertEqual(snapshot.result_state, GameResultState.FINISHED)
        self.assertTrue(snapshot.is_finished)
        self.assertEqual(snapshot.winner_index, 0)

        snapshot = parse_snapshot(_observation(result=99))
        assert snapshot is not None
        self.assertEqual(snapshot.result, 99)
        self.assertEqual(snapshot.result_state, GameResultState.UNKNOWN)
        self.assertFalse(snapshot.is_finished)
        self.assertIsNone(snapshot.winner_index)
        self.assertIn(
            "unknown_game_result",
            {issue.code for issue in snapshot.issues},
        )


if __name__ == "__main__":
    unittest.main()
