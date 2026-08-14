from __future__ import annotations

import unittest

from pokemon_tcg_ai.cabt_protocol import (
    AreaType,
    FinishReason,
    GameResult,
    LogType,
)
from pokemon_tcg_ai.events import (
    AsleepEvent,
    AttachEvent,
    AttackEvent,
    BurnedEvent,
    ChangeEvent,
    CoinEvent,
    ConfusedEvent,
    DevolveEvent,
    DrawEvent,
    DrawRedactedEvent,
    EventVisibility,
    EvolveEvent,
    HasBasicPokemonEvent,
    HpChangeEvent,
    MoveAttachedEvent,
    MoveCardEvent,
    MoveCardRedactedEvent,
    ParalyzedEvent,
    PlayEvent,
    PoisonedEvent,
    ResultEvent,
    ShuffleEvent,
    SwitchEvent,
    TurnEndEvent,
    TurnStartEvent,
    UnknownEvent,
    parse_event,
    parse_events,
)
from pokemon_tcg_ai.actions import PromptState
from pokemon_tcg_ai.models import GameResultState, TurnPlayerSource
from pokemon_tcg_ai.observation import (
    ObservationIssueSeverity,
    parse_observation,
)


ALL_EVENT_CASES = [
    ({"type": 0, "playerIndex": 0}, ShuffleEvent),
    (
        {"type": 1, "playerIndex": 1, "hasBasicPokemon": True},
        HasBasicPokemonEvent,
    ),
    ({"type": 2, "playerIndex": 0}, TurnStartEvent),
    ({"type": 3, "playerIndex": 0}, TurnEndEvent),
    (
        {"type": 4, "playerIndex": 0, "cardId": 10, "serial": 100},
        DrawEvent,
    ),
    ({"type": 5, "playerIndex": 1}, DrawRedactedEvent),
    (
        {
            "type": 6,
            "playerIndex": 0,
            "cardId": 10,
            "serial": 100,
            "fromArea": 1,
            "toArea": 2,
        },
        MoveCardEvent,
    ),
    (
        {
            "type": 7,
            "playerIndex": 1,
            "fromArea": 1,
            "toArea": 2,
        },
        MoveCardRedactedEvent,
    ),
    (
        {
            "type": 8,
            "playerIndex": 0,
            "cardIdActive": 10,
            "serialActive": 100,
            "cardIdBench": 20,
            "serialBench": 200,
        },
        SwitchEvent,
    ),
    (
        {
            "type": 9,
            "playerIndex": 0,
            "cardIdBefore": 10,
            "serialBefore": 100,
            "cardIdAfter": 20,
            "serialAfter": 200,
        },
        ChangeEvent,
    ),
    (
        {"type": 10, "playerIndex": 0, "cardId": 10, "serial": 100},
        PlayEvent,
    ),
    (
        {
            "type": 11,
            "playerIndex": 0,
            "cardId": 10,
            "serial": 100,
            "cardIdTarget": 20,
            "serialTarget": 200,
        },
        AttachEvent,
    ),
    (
        {
            "type": 12,
            "playerIndex": 0,
            "cardId": 10,
            "serial": 100,
            "cardIdTarget": 20,
            "serialTarget": 200,
        },
        EvolveEvent,
    ),
    (
        {
            "type": 13,
            "playerIndex": 0,
            "cardId": 10,
            "serial": 100,
            "cardIdTarget": 20,
            "serialTarget": 200,
        },
        DevolveEvent,
    ),
    (
        {
            "type": 14,
            "playerIndex": 0,
            "cardId": 10,
            "serial": 100,
            "cardIdBefore": 20,
            "serialBefore": 200,
            "cardIdAfter": 30,
            "serialAfter": 300,
        },
        MoveAttachedEvent,
    ),
    (
        {
            "type": 15,
            "playerIndex": 0,
            "cardId": 10,
            "serial": 100,
            "attackId": 123,
        },
        AttackEvent,
    ),
    (
        {
            "type": 16,
            "playerIndex": 0,
            "cardId": 10,
            "serial": 100,
            "value": -30,
            "putDamageCounter": False,
        },
        HpChangeEvent,
    ),
    (
        {
            "type": 17,
            "playerIndex": 0,
            "isRecover": False,
            "cardId": 10,
            "serial": 100,
        },
        PoisonedEvent,
    ),
    (
        {
            "type": 18,
            "playerIndex": 0,
            "isRecover": True,
            "cardId": 10,
            "serial": 100,
        },
        BurnedEvent,
    ),
    (
        {
            "type": 19,
            "playerIndex": 0,
            "isRecover": False,
            "cardId": 10,
            "serial": 100,
        },
        AsleepEvent,
    ),
    (
        {
            "type": 20,
            "playerIndex": 0,
            "isRecover": False,
            "cardId": 10,
            "serial": 100,
        },
        ParalyzedEvent,
    ),
    (
        {
            "type": 21,
            "playerIndex": 0,
            "isRecover": False,
            "cardId": 10,
            "serial": 100,
        },
        ConfusedEvent,
    ),
    ({"type": 22, "playerIndex": 0, "head": True}, CoinEvent),
    ({"type": 23, "result": 1, "reason": 9}, ResultEvent),
]


def _player(hand: list[dict] | None) -> dict:
    return {
        "active": [],
        "bench": [],
        "benchMax": 5,
        "deckCount": 40,
        "discard": [],
        "prize": [None] * 6,
        "handCount": len(hand) if hand is not None else 4,
        "hand": hand,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _observation(
    *,
    logs: list[dict],
    turn: int = 2,
    result: int = -1,
    select: dict | None = None,
) -> dict:
    return {
        "select": select,
        "logs": logs,
        "search_begin_input": "opaque:do-not-interpret",
        "current": {
            "turn": turn,
            "turnActionCount": 0,
            "yourIndex": 1,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": result,
            "stadium": [],
            "looking": None,
            "players": [_player(None), _player([])],
        },
    }


def _wire_zero_select() -> dict:
    return {
        "type": 0,
        "context": 0,
        "minCount": 0,
        "maxCount": 0,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": None,
        "option": [],
    }


class EventRepresentationTest(unittest.TestCase):
    def test_all_24_log_types_have_exact_typed_representations(self) -> None:
        self.assertEqual(len(ALL_EVENT_CASES), 24)
        self.assertEqual(
            [raw["type"] for raw, _ in ALL_EVENT_CASES],
            list(range(24)),
        )

        for sequence_index, (raw, expected_class) in enumerate(
            ALL_EVENT_CASES
        ):
            with self.subTest(log_type=raw["type"]):
                event = parse_event(raw, sequence_index)
                self.assertIs(type(event), expected_class)
                self.assertEqual(event.sequence_index, sequence_index)
                self.assertEqual(event.log_type, LogType(raw["type"]))
                self.assertEqual(event.raw_type, raw["type"])
                self.assertEqual(event.raw, raw)
                self.assertEqual(event.issues, ())

    def test_event_payloads_preserve_exact_semantics(self) -> None:
        move = parse_event(ALL_EVENT_CASES[6][0], 0)
        self.assertIsInstance(move, MoveCardEvent)
        assert isinstance(move, MoveCardEvent)
        self.assertEqual(move.card.card_id, 10)
        self.assertEqual(move.card.serial, 100)
        self.assertIsNone(move.card.player_index)
        self.assertEqual(move.from_area, AreaType.DECK)
        self.assertEqual(move.to_area, AreaType.HAND)

        hp = parse_event(ALL_EVENT_CASES[16][0], 1)
        self.assertIsInstance(hp, HpChangeEvent)
        assert isinstance(hp, HpChangeEvent)
        self.assertEqual(hp.value, -30)
        self.assertFalse(hp.put_damage_counter)

        result = parse_event(ALL_EVENT_CASES[23][0], 2)
        self.assertIsInstance(result, ResultEvent)
        assert isinstance(result, ResultEvent)
        self.assertEqual(result.result, GameResult.PLAYER_1_WIN)
        self.assertEqual(result.reason, FinishReason.OTHER)
        self.assertEqual(result.winner_index, 1)

    def test_engine_internal_areas_are_typed_with_advisory_issues(self) -> None:
        from_internal = parse_event(
            {
                "type": int(LogType.MOVE_CARD),
                "playerIndex": 0,
                "cardId": 10,
                "serial": 100,
                "fromArea": int(AreaType.ME),
                "toArea": int(AreaType.HAND),
            },
            0,
        )
        to_internal = parse_event(
            {
                "type": int(LogType.MOVE_CARD),
                "playerIndex": 0,
                "cardId": 10,
                "serial": 100,
                "fromArea": int(AreaType.HAND),
                "toArea": int(AreaType.ME),
            },
            1,
        )
        self.assertIsInstance(from_internal, MoveCardEvent)
        self.assertIsInstance(to_internal, MoveCardEvent)
        self.assertEqual(from_internal.from_area, AreaType.ME)
        self.assertEqual(to_internal.to_area, AreaType.ME)
        for event in (from_internal, to_internal):
            with self.subTest(event=event):
                self.assertEqual(
                    {issue.code for issue in event.issues},
                    {"internal_or_unobserved_area_on_wire"},
                )

    def test_internal_area_is_info_and_survives_smoke_strictness(self) -> None:
        parsed = parse_observation(
            {
                "select": {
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
                        {
                            "type": 3,
                            "area": int(AreaType.ME),
                            "index": 0,
                            "playerIndex": 0,
                        }
                    ],
                }
            }
        )
        self.assertEqual(len(parsed.issues), 1)
        issue = parsed.issues[0]
        self.assertEqual(
            issue.code,
            "internal_or_unobserved_area_on_wire",
        )
        self.assertEqual(issue.severity, ObservationIssueSeverity.INFO)
        self.assertEqual(
            tuple(
                item
                for item in parsed.issues
                if item.severity != ObservationIssueSeverity.INFO
            ),
            (),
        )

    def test_redacted_events_expose_fact_without_inventing_identity(self) -> None:
        draw = parse_event({"type": 5, "playerIndex": 1}, 0)
        move = parse_event(
            {
                "type": 7,
                "playerIndex": 1,
                "fromArea": 1,
                "toArea": 2,
            },
            1,
        )
        self.assertIsInstance(draw, DrawRedactedEvent)
        self.assertIsInstance(move, MoveCardRedactedEvent)
        self.assertEqual(draw.visibility, EventVisibility.REDACTED)
        self.assertEqual(move.visibility, EventVisibility.REDACTED)
        self.assertFalse(hasattr(draw, "card"))
        self.assertFalse(hasattr(move, "card"))

    def test_future_and_malformed_events_are_retained_in_position(self) -> None:
        raw_events = [
            {"type": 2, "playerIndex": 0},
            {"type": 99, "future": "payload"},
            "malformed",
        ]
        events = parse_events(raw_events)
        self.assertEqual([event.sequence_index for event in events], [0, 1, 2])
        self.assertIsInstance(events[1], UnknownEvent)
        self.assertEqual(events[1].log_type, 99)
        self.assertEqual(events[1].raw, raw_events[1])
        self.assertIsInstance(events[2], UnknownEvent)
        self.assertEqual(events[2].raw, "malformed")

    def test_parser_does_not_claim_unobserved_ko_or_prize_events(self) -> None:
        event_class_names = {expected.__name__ for _, expected in ALL_EVENT_CASES}
        self.assertNotIn("KnockOutEvent", event_class_names)
        self.assertNotIn("PrizeTakenEvent", event_class_names)


class ParsedObservationTest(unittest.TestCase):
    def test_composes_state_prompt_events_and_opaque_search_token(self) -> None:
        observation = _observation(
            logs=[
                {"type": 3, "playerIndex": 0},
                {"type": 2, "playerIndex": 1},
                {"type": 5, "playerIndex": 0},
            ]
        )
        parsed = parse_observation(observation)

        self.assertIsNotNone(parsed.snapshot)
        assert parsed.snapshot is not None
        self.assertIsNone(parsed.prompt)
        self.assertEqual(len(parsed.events), 3)
        self.assertEqual(len(parsed.redacted_events), 1)
        self.assertEqual(
            parsed.search_begin_input,
            "opaque:do-not-interpret",
        )
        self.assertEqual(parsed.snapshot.turn_player_index, 1)
        self.assertEqual(
            parsed.snapshot.turn_player_source,
            TurnPlayerSource.TURN_START_LOG,
        )
        self.assertEqual(parsed.derived_facts, ())
        self.assertEqual(parsed.issues, ())

    def test_formula_inference_is_explicitly_derived_not_an_event(self) -> None:
        parsed = parse_observation(_observation(logs=[]))
        assert parsed.snapshot is not None
        self.assertEqual(parsed.snapshot.turn_player_index, 1)
        self.assertEqual(
            parsed.snapshot.turn_player_source,
            TurnPlayerSource.TURN_FORMULA,
        )
        self.assertEqual(len(parsed.derived_facts), 1)
        self.assertEqual(parsed.derived_facts[0].kind, "turn_player_index")
        self.assertEqual(parsed.derived_facts[0].value, 1)
        self.assertEqual(parsed.events, ())

    def test_turn_start_is_primary_but_conflicts_are_reported(self) -> None:
        parsed = parse_observation(
            _observation(logs=[{"type": 2, "playerIndex": 0}])
        )
        assert parsed.snapshot is not None
        self.assertEqual(parsed.snapshot.turn_player_index, 0)
        self.assertIn(
            "turn_player_conflict",
            {issue.code for issue in parsed.issues},
        )
        conflict = next(
            issue
            for issue in parsed.issues
            if issue.code == "turn_player_conflict"
        )
        self.assertEqual(conflict.path, ("logs", 0))

    def test_setup_state_ignores_stale_turn_start(self) -> None:
        parsed = parse_observation(
            _observation(
                logs=[{"type": 2, "playerIndex": 1}],
                turn=0,
            )
        )
        assert parsed.snapshot is not None
        self.assertIsNone(parsed.snapshot.turn_player_index)
        self.assertEqual(
            parsed.snapshot.turn_player_source,
            TurnPlayerSource.SETUP,
        )
        self.assertIn(
            "turn_start_ignored_during_setup",
            {issue.code for issue in parsed.issues},
        )

    def test_finished_wire_zero_prompt_is_preserved_but_not_actionable(self) -> None:
        parsed = parse_observation(
            _observation(
                logs=[],
                result=0,
                select=_wire_zero_select(),
            )
        )
        assert parsed.snapshot is not None
        assert parsed.prompt is not None
        self.assertEqual(
            parsed.snapshot.result_state,
            GameResultState.FINISHED,
        )
        self.assertEqual(parsed.prompt.state, PromptState.GAME_FINISHED)
        self.assertFalse(parsed.prompt.is_actionable)
        self.assertIsNone(parsed.actionable_prompt)
        terminal_issue = next(
            issue
            for issue in parsed.issues
            if issue.code == "finished_game_wire_zero_prompt"
        )
        self.assertEqual(
            terminal_issue.severity,
            ObservationIssueSeverity.INFO,
        )
        validation_issues = parsed.prompt.validate_selection([0])
        self.assertEqual(
            {issue.code for issue in validation_issues},
            {"selection_on_finished_prompt"},
        )

    def test_unknown_result_does_not_suppress_an_active_prompt(self) -> None:
        unknown = parse_observation(
            _observation(
                logs=[],
                result=99,
                select=_wire_zero_select(),
            )
        )
        assert unknown.snapshot is not None
        assert unknown.prompt is not None
        self.assertEqual(
            unknown.snapshot.result_state,
            GameResultState.UNKNOWN,
        )
        self.assertEqual(unknown.prompt.state, PromptState.ACTIVE)
        self.assertIs(unknown.actionable_prompt, unknown.prompt)

    def test_initial_deck_selection_observation_is_valid(self) -> None:
        parsed = parse_observation(
            {
                "select": None,
                "logs": [],
                "current": None,
                "search_begin_input": None,
            }
        )
        self.assertIsNone(parsed.snapshot)
        self.assertIsNone(parsed.prompt)
        self.assertEqual(parsed.events, ())
        self.assertEqual(parsed.issues, ())

    def test_non_null_unparseable_current_is_not_silently_dropped(self) -> None:
        parsed = parse_observation(
            {
                "select": None,
                "logs": [],
                "current": {"players": []},
            }
        )
        self.assertIsNone(parsed.snapshot)
        self.assertIn(
            "unparseable_current",
            {issue.code for issue in parsed.issues},
        )
        issue = next(
            item for item in parsed.issues if item.code == "unparseable_current"
        )
        self.assertEqual(issue.severity, ObservationIssueSeverity.ERROR)

    def test_invalid_search_token_is_a_search_fatal_issue(self) -> None:
        parsed = parse_observation(
            {
                "select": None,
                "logs": [],
                "current": None,
                "search_begin_input": 123,
            }
        )
        issue = next(
            item
            for item in parsed.issues
            if item.code == "invalid_search_begin_input"
        )
        self.assertEqual(issue.severity, ObservationIssueSeverity.ERROR)


if __name__ == "__main__":
    unittest.main()
