from __future__ import annotations

import copy
import ctypes
import json
import unittest
from collections import deque
from collections.abc import Mapping
from dataclasses import replace
from typing import Any
from unittest.mock import patch

from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.search.native import (
    CtypesNativeSearchBackend,
    DeterminizedWorld,
    NativeSearchArena,
    NativeSearchError,
    NativeSearchErrorCategory,
)
from pokemon_tcg_ai.search.worlds import (
    DeterminizedWorld as CanonicalDeterminizedWorld,
)


VALID_CARD_IDS = frozenset(range(10, 30))
VALID_ACTIVE_IDS = frozenset({10, 11, 12})
VALID_SEARCH_TOKEN = "*WVB=="


def _card(card_id: int, serial: int, player: int) -> dict[str, Any]:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _pokemon(card_id: int, serial: int, player: int) -> dict[str, Any]:
    return {
        "id": card_id,
        "serial": serial,
        "playerIndex": player,
        "hp": 100,
        "maxHp": 100,
        "appearThisTurn": False,
        "energies": [],
        "energyCards": [],
        "tools": [],
        "preEvolution": [],
    }


def _player(
    player: int,
    *,
    deck_count: int,
    hand_count: int,
    hand_visible: bool,
    prize_count: int,
    hidden_active: bool = False,
) -> dict[str, Any]:
    return {
        "active": (
            [None]
            if hidden_active
            else [_pokemon(10 + player, 100 + player, player)]
        ),
        "bench": [],
        "benchMax": 5,
        "deckCount": deck_count,
        "discard": [],
        "prize": [None] * prize_count,
        "handCount": hand_count,
        "hand": (
            [
                _card(12 + offset, 200 + offset, player)
                for offset in range(hand_count)
            ]
            if hand_visible
            else None
        ),
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _select(*, exposed_deck: bool = False) -> dict[str, Any]:
    return {
        "type": 0,
        "context": 0,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "option": [{"type": 14}],
        "deck": (
            [_card(10, 300, 0), _card(11, 301, 0)]
            if exposed_deck
            else None
        ),
        "contextCard": None,
        "effect": None,
    }


def _raw_root(
    *,
    seat: int = 0,
    hidden_opponent_active: bool = False,
    exposed_deck: bool = False,
    token: str | None = VALID_SEARCH_TOKEN,
) -> dict[str, Any]:
    opponent = 1 - seat
    players: list[dict[str, Any]] = [{}, {}]
    players[seat] = _player(
        seat,
        deck_count=2,
        hand_count=1,
        hand_visible=True,
        prize_count=1,
    )
    players[opponent] = _player(
        opponent,
        deck_count=3,
        hand_count=2,
        hand_visible=False,
        prize_count=2,
        hidden_active=hidden_opponent_active,
    )
    return {
        "select": _select(exposed_deck=exposed_deck),
        "logs": [],
        "current": {
            "turn": 1,
            "turnActionCount": 0,
            "yourIndex": seat,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": -1,
            "stadium": [],
            "looking": None,
            "players": players,
        },
        "search_begin_input": token,
    }


def _native_observation(
    *,
    seat: int = 0,
    terminal: bool = False,
) -> dict[str, Any]:
    observation = _raw_root(seat=seat)
    observation.pop("search_begin_input")
    if terminal:
        observation["current"]["result"] = seat
    return observation


def _parsed_root(**kwargs: Any):
    parsed = parse_observation(_raw_root(**kwargs))
    assert parsed.snapshot is not None
    assert parsed.actionable_prompt is not None
    return parsed


def _world(
    *,
    seat: int = 0,
    hidden_active: bool = False,
    own_deck: tuple[int, ...] | None = (10, 11),
) -> DeterminizedWorld:
    return DeterminizedWorld(
        world_id=f"world-seat-{seat}",
        sample_weight=1.0,
        represented_mass=1.0,
        validation_mass=1.0,
        atomic_hypothesis_mass=1.0,
        controlled_player=PlayerIndex(seat),
        own_deck_order=own_deck,
        own_prize_assignment=(12,),
        opponent_deck_profile=None,
        opponent_deck_fingerprint="test-deck",
        opponent_deck_order=(13, 14, 15),
        opponent_prize_assignment=(16, 17),
        opponent_hand=(18, 19),
        opponent_hidden_active=(10,) if hidden_active else (),
        evidence_fingerprint="test-evidence",
        sampler_version="test-sampler",
        evaluation_schedule_group="test-group",
        representation_is_certified=True,
    )


def _success(search_id: int, observation: Mapping[str, Any]) -> bytes:
    return json.dumps(
        {
            "state": {
                "observation": observation,
                "searchId": search_id,
            },
            "error": 0,
        }
    ).encode("utf-8")


def _failure(code: int) -> bytes:
    return json.dumps({"state": None, "error": code}).encode("utf-8")


class FakeBackend:
    def __init__(self, observation: Mapping[str, Any] | None = None) -> None:
        self.observation = observation or _native_observation()
        self.next_id = 0
        self.begin_results: deque[bytes | BaseException] = deque()
        self.step_results: deque[bytes | BaseException] = deque()
        self.calls: list[tuple[Any, ...]] = []
        self.fail_release_ids: set[int] = set()
        self.fail_end = False
        self.fail_destroy = False

    def create_agent(self) -> object:
        self.calls.append(("create",))
        return object()

    def _result(
        self,
        queue: deque[bytes | BaseException],
    ) -> bytes:
        value: bytes | BaseException = (
            queue.popleft() if queue else self._automatic_success()
        )
        if isinstance(value, BaseException):
            raise value
        return value

    def _automatic_success(self) -> bytes:
        result = _success(self.next_id, self.observation)
        self.next_id += 1
        return result

    def begin(
        self,
        agent: object,
        *,
        token: bytes,
        my_deck: tuple[int, ...],
        my_prize: tuple[int, ...],
        enemy_deck: tuple[int, ...],
        enemy_prize: tuple[int, ...],
        enemy_hand: tuple[int, ...],
        enemy_active: tuple[int, ...],
        manual_coin: bool,
    ) -> bytes:
        self.calls.append(
            (
                "begin",
                token,
                my_deck,
                my_prize,
                enemy_deck,
                enemy_prize,
                enemy_hand,
                enemy_active,
                manual_coin,
            )
        )
        return self._result(self.begin_results)

    def step(
        self,
        agent: object,
        *,
        search_id: int,
        selected_indices: tuple[int, ...],
    ) -> bytes:
        self.calls.append(("step", search_id, selected_indices))
        return self._result(self.step_results)

    def release(self, agent: object, *, search_id: int) -> None:
        self.calls.append(("release", search_id))
        if search_id in self.fail_release_ids:
            raise RuntimeError(f"release {search_id} failed")

    def end(self, agent: object) -> None:
        self.calls.append(("end",))
        if self.fail_end:
            raise RuntimeError("end failed")

    def destroy_agent(self, agent: object) -> None:
        self.calls.append(("destroy",))
        if self.fail_destroy:
            raise RuntimeError("destroy failed")


def _arena(backend: FakeBackend, **kwargs: Any) -> NativeSearchArena:
    return NativeSearchArena(
        backend=backend,
        valid_card_ids=VALID_CARD_IDS,
        valid_hidden_active_ids=VALID_ACTIVE_IDS,
        **kwargs,
    )


class NativeWorldBoundaryTest(unittest.TestCase):
    def test_wrapper_uses_the_sampler_world_contract(self) -> None:
        self.assertIs(DeterminizedWorld, CanonicalDeterminizedWorld)

    def test_seat_one_root_is_oriented_to_native_my_and_enemy(self) -> None:
        backend = FakeBackend(_native_observation(seat=1))
        arena = _arena(backend)
        root = arena.begin(_parsed_root(seat=1), _world(seat=1))

        self.assertEqual(root.world_id, "world-seat-1")
        begin = next(call for call in backend.calls if call[0] == "begin")
        self.assertEqual(begin[1], VALID_SEARCH_TOKEN.encode("ascii"))
        self.assertEqual(begin[2], (10, 11))
        self.assertEqual(begin[3], (12,))
        self.assertEqual(begin[4], (13, 14, 15))
        self.assertEqual(begin[5], (16, 17))
        self.assertEqual(begin[6], (18, 19))
        self.assertEqual(begin[7], ())
        self.assertFalse(begin[8])
        arena.close()

    def test_all_inferred_lengths_are_checked_before_backend_call(self) -> None:
        cases = {
            "own deck": {"own_deck_order": (10,)},
            "own prize": {"own_prize_assignment": ()},
            "opponent deck": {"opponent_deck_order": (13,)},
            "opponent prize": {"opponent_prize_assignment": (16,)},
            "opponent hand": {"opponent_hand": (18,)},
        }
        for label, replacement in cases.items():
            with self.subTest(label=label):
                backend = FakeBackend()
                arena = _arena(backend)
                world = replace(
                    _world(),
                    world_id="bad-shape",
                    **replacement,
                )
                with self.assertRaises(NativeSearchError) as raised:
                    arena.begin(_parsed_root(), world)
                self.assertEqual(
                    raised.exception.category,
                    NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                )
                self.assertFalse(any(call[0] == "begin" for call in backend.calls))
                self.assertFalse(arena.closed)
                arena.close()

    def test_exposed_deck_requires_not_applicable_world_field(self) -> None:
        parsed = _parsed_root(exposed_deck=True)
        backend = FakeBackend()
        arena = _arena(backend)
        with self.assertRaises(NativeSearchError):
            arena.begin(parsed, _world())
        self.assertFalse(any(call[0] == "begin" for call in backend.calls))

        node = arena.begin(parsed, _world(own_deck=None))
        self.assertEqual(node.search_id, 0)
        begin = next(call for call in backend.calls if call[0] == "begin")
        self.assertEqual(begin[2], ())
        arena.close()

    def test_hidden_active_is_exact_and_type_checked(self) -> None:
        parsed = _parsed_root(hidden_opponent_active=True)
        backend = FakeBackend()
        arena = _arena(backend)

        with self.assertRaises(NativeSearchError) as missing:
            arena.begin(parsed, _world())
        self.assertEqual(
            missing.exception.category,
            NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
        )
        with self.assertRaises(NativeSearchError) as wrong_type:
            arena.begin(
                parsed,
                replace(
                    _world(hidden_active=True),
                    opponent_hidden_active=(20,),
                ),
            )
        self.assertEqual(
            wrong_type.exception.category,
            NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
        )
        node = arena.begin(parsed, _world(hidden_active=True))
        self.assertEqual(node.search_id, 0)
        arena.close()

    def test_invalid_id_perspective_token_and_coin_are_local_failures(self) -> None:
        cases: list[tuple[Any, DeterminizedWorld, Any]] = [
            (
                _parsed_root(),
                replace(
                    _world(),
                    world_id="invalid-card",
                    own_deck_order=(10, 999),
                ),
                False,
            ),
            (_parsed_root(), _world(seat=1), False),
            (_parsed_root(token=None), _world(), False),
            (_parsed_root(), _world(), 1),
        ]
        for observation, world, manual_coin in cases:
            with self.subTest(world=world.world_id, coin=manual_coin):
                backend = FakeBackend()
                arena = _arena(backend)
                with self.assertRaises(NativeSearchError):
                    arena.begin(
                        observation,
                        world,
                        manual_coin=manual_coin,
                    )
                self.assertFalse(any(call[0] == "begin" for call in backend.calls))
                self.assertFalse(arena.closed)
                arena.close()

    def test_malformed_cabt_token_framing_never_reaches_native_code(self) -> None:
        oversized_run_length_token = "*///" * 43 + "AAA"
        invalid_tokens = (
            "A",
            "-A",
            "*AA",
            "AA==",
            "*VVB==",
            "*WVBB=",
            "*WVB=Q",
            "*WVB===",
            "QQ==",
            "opaque:test-token",
            "\N{LATIN SMALL LETTER E WITH ACUTE}",
            oversized_run_length_token,
        )
        for token in invalid_tokens:
            with self.subTest(token=token):
                backend = FakeBackend()
                arena = _arena(backend)
                with self.assertRaises(NativeSearchError) as raised:
                    arena.begin(_parsed_root(token=token), _world())
                self.assertEqual(
                    raised.exception.category,
                    NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                )
                self.assertFalse(
                    any(call[0] == "begin" for call in backend.calls)
                )
                self.assertFalse(arena.closed)
                arena.close()

    def test_arena_rejects_a_different_root_or_coin_mode(self) -> None:
        backend = FakeBackend()
        arena = _arena(backend)
        parsed = _parsed_root()
        arena.begin(parsed, _world(), manual_coin=False)

        changed = _parsed_root(token="*aVB==")
        with self.assertRaises(NativeSearchError) as root_error:
            arena.begin(changed, _world())
        self.assertEqual(
            root_error.exception.category,
            NativeSearchErrorCategory.INVALID_ARENA,
        )
        with self.assertRaises(NativeSearchError) as coin_error:
            arena.begin(parsed, _world(), manual_coin=True)
        self.assertEqual(
            coin_error.exception.category,
            NativeSearchErrorCategory.INVALID_ARENA,
        )
        self.assertEqual(
            len([call for call in backend.calls if call[0] == "begin"]),
            1,
        )
        arena.close()


class NativeArenaLifecycleTest(unittest.TestCase):
    def test_parent_reuse_child_chaining_release_and_close_order(self) -> None:
        backend = FakeBackend()
        arena = _arena(backend)
        root = arena.begin(_parsed_root(), _world())
        child_one = arena.step(root, [0], parent_trace_id="trace-root")
        child_two = arena.step(root, [0])
        grandchild = arena.step(child_one, [0])

        self.assertEqual(
            (root.search_id, child_one.search_id, child_two.search_id),
            (0, 1, 2),
        )
        self.assertEqual(grandchild.parent_search_id, child_one.search_id)
        self.assertEqual(child_one.parent_search_id, root.search_id)
        self.assertEqual(child_one.parent_trace_id, "trace-root")
        self.assertEqual(child_one.incoming_selection, (0,))
        self.assertEqual(arena.live_node_count, 4)
        self.assertFalse(root.released)

        arena.release(child_two)
        arena.release(child_two)
        self.assertTrue(child_two.released)
        self.assertEqual(
            backend.calls.count(("release", child_two.search_id)),
            1,
        )
        with self.assertRaises(NativeSearchError) as released:
            arena.step(child_two, [0])
        self.assertEqual(
            released.exception.category,
            NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT,
        )

        arena.close()
        self.assertTrue(root.released)
        self.assertTrue(child_one.released)
        self.assertTrue(grandchild.released)
        self.assertEqual(arena.live_node_count, 0)
        cleanup = [
            call
            for call in backend.calls
            if call[0] in {"release", "end", "destroy"}
        ]
        self.assertEqual(
            cleanup,
            [
                ("release", 2),
                ("release", 3),
                ("release", 1),
                ("release", 0),
                ("end",),
                ("destroy",),
            ],
        )
        arena.close()
        self.assertEqual(backend.calls.count(("end",)), 1)
        self.assertEqual(backend.calls.count(("destroy",)), 1)

    def test_foreign_generation_is_rejected_without_native_call(self) -> None:
        first_backend = FakeBackend()
        second_backend = FakeBackend()
        first = _arena(first_backend)
        second = _arena(second_backend)
        node = first.begin(_parsed_root(), _world())
        before = tuple(second_backend.calls)

        with self.assertRaises(NativeSearchError) as raised:
            second.step(node, [0])
        self.assertEqual(
            raised.exception.category,
            NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT,
        )
        self.assertEqual(tuple(second_backend.calls), before)
        first.close()
        second.close()

    def test_selection_is_fully_validated_before_native_step(self) -> None:
        backend = FakeBackend()
        arena = _arena(backend)
        root = arena.begin(_parsed_root(), _world())
        before = len([call for call in backend.calls if call[0] == "step"])

        for selection in ([], [1], [0, 0], [True], "0"):
            with self.subTest(selection=selection):
                with self.assertRaises(NativeSearchError) as raised:
                    arena.step(root, selection)
                self.assertEqual(
                    raised.exception.category,
                    NativeSearchErrorCategory.INVALID_SELECTION,
                )
        self.assertEqual(
            len([call for call in backend.calls if call[0] == "step"]),
            before,
        )
        self.assertFalse(arena.closed)
        arena.close()

    def test_terminal_parent_is_rejected_locally(self) -> None:
        backend = FakeBackend()
        backend.step_results.append(
            _success(1, _native_observation(terminal=True))
        )
        arena = _arena(backend)
        root = arena.begin(_parsed_root(), _world())
        terminal = arena.step(root, [0])
        self.assertTrue(terminal.is_terminal)
        before = len([call for call in backend.calls if call[0] == "step"])

        with self.assertRaises(NativeSearchError) as raised:
            arena.step(terminal, [0])
        self.assertEqual(
            raised.exception.category,
            NativeSearchErrorCategory.TERMINAL_PARENT,
        )
        self.assertEqual(
            len([call for call in backend.calls if call[0] == "step"]),
            before,
        )
        arena.close()

    def test_context_manager_cleans_up_on_policy_failure(self) -> None:
        backend = FakeBackend()
        with self.assertRaisesRegex(RuntimeError, "policy failed"):
            with _arena(backend) as arena:
                arena.begin(_parsed_root(), _world())
                raise RuntimeError("policy failed")
        self.assertEqual(
            [call[0] for call in backend.calls[-3:]],
            ["release", "end", "destroy"],
        )


class NativeFaultHandlingTest(unittest.TestCase):
    def test_malformed_success_registers_id_then_closes_everything(self) -> None:
        backend = FakeBackend()
        arena = _arena(backend)
        root = arena.begin(_parsed_root(), _world())
        malformed = _native_observation()
        malformed["current"] = None
        backend.step_results.append(_success(7, malformed))

        with self.assertRaises(NativeSearchError) as raised:
            arena.step(root, [0])
        self.assertEqual(
            raised.exception.category,
            NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
        )
        self.assertTrue(arena.closed)
        self.assertEqual(
            [
                call
                for call in backend.calls
                if call[0] in {"release", "end", "destroy"}
            ],
            [
                ("release", 7),
                ("release", 0),
                ("end",),
                ("destroy",),
            ],
        )

    def test_missing_observation_is_registered_before_abort_cleanup(self) -> None:
        backend = FakeBackend()
        backend.begin_results.append(
            json.dumps(
                {
                    "state": {"observation": None, "searchId": 7},
                    "error": 0,
                }
            ).encode("utf-8")
        )
        arena = _arena(backend)

        with self.assertRaises(NativeSearchError) as raised:
            arena.begin(_parsed_root(), _world())
        self.assertEqual(
            raised.exception.category,
            NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
        )
        self.assertEqual(
            [
                call
                for call in backend.calls
                if call[0] in {"release", "end", "destroy"}
            ],
            [("release", 7), ("end",), ("destroy",)],
        )

    def test_malformed_json_and_backend_exception_abort_arena(self) -> None:
        cases: list[bytes | BaseException] = [
            b"{not json",
            RuntimeError("native exploded"),
        ]
        for result in cases:
            with self.subTest(result=result):
                backend = FakeBackend()
                backend.begin_results.append(result)
                arena = _arena(backend)
                with self.assertRaises(NativeSearchError) as raised:
                    arena.begin(_parsed_root(), _world())
                self.assertIn(
                    raised.exception.category,
                    {
                        NativeSearchErrorCategory.NATIVE_ERROR,
                        NativeSearchErrorCategory.NATIVE_EXCEPTION,
                    },
                )
                self.assertTrue(arena.closed)
                self.assertEqual(backend.calls[-2:], [("end",), ("destroy",)])

    def test_native_error_codes_are_typed_and_abort(self) -> None:
        cases = {
            1: NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT,
            2: NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT,
            3: NativeSearchErrorCategory.TERMINAL_PARENT,
            4: NativeSearchErrorCategory.INVALID_SELECTION,
            5: NativeSearchErrorCategory.INVALID_SELECTION,
            6: NativeSearchErrorCategory.INVALID_SELECTION,
            30: NativeSearchErrorCategory.INVALID_ARENA,
            99: NativeSearchErrorCategory.NATIVE_EXCEPTION,
            77: NativeSearchErrorCategory.NATIVE_ERROR,
        }
        for code, category in cases.items():
            with self.subTest(code=code):
                backend = FakeBackend()
                arena = _arena(backend)
                root = arena.begin(_parsed_root(), _world())
                backend.step_results.append(_failure(code))
                with self.assertRaises(NativeSearchError) as raised:
                    arena.step(root, [0])
                self.assertEqual(raised.exception.category, category)
                self.assertEqual(raised.exception.native_code, code)
                self.assertTrue(arena.closed)

    def test_begin_error_codes_use_begin_specific_categories(self) -> None:
        cases = {
            1: NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
            2: NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
            98: NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
            30: NativeSearchErrorCategory.INVALID_ARENA,
            99: NativeSearchErrorCategory.NATIVE_EXCEPTION,
        }
        for code, category in cases.items():
            with self.subTest(code=code):
                backend = FakeBackend()
                backend.begin_results.append(_failure(code))
                arena = _arena(backend)
                with self.assertRaises(NativeSearchError) as raised:
                    arena.begin(_parsed_root(), _world())
                self.assertEqual(raised.exception.category, category)
                self.assertEqual(raised.exception.native_code, code)
                self.assertTrue(arena.closed)

    def test_duplicate_native_id_aborts_instead_of_aliasing_node(self) -> None:
        backend = FakeBackend()
        arena = _arena(backend)
        root = arena.begin(_parsed_root(), _world())
        backend.step_results.append(_success(0, _native_observation()))

        with self.assertRaises(NativeSearchError) as raised:
            arena.step(root, [0])
        self.assertEqual(
            raised.exception.category,
            NativeSearchErrorCategory.NATIVE_ERROR,
        )
        self.assertTrue(arena.closed)
        self.assertEqual(backend.calls.count(("release", 0)), 1)

    def test_cleanup_attempts_release_end_and_destroy_after_failures(self) -> None:
        backend = FakeBackend()
        arena = _arena(backend)
        root = arena.begin(_parsed_root(), _world())
        backend.fail_release_ids.add(root.search_id)
        backend.fail_end = True
        backend.fail_destroy = True

        with self.assertRaises(NativeSearchError) as raised:
            arena.close()
        self.assertEqual(
            raised.exception.category,
            NativeSearchErrorCategory.NATIVE_EXCEPTION,
        )
        self.assertTrue(arena.closed)
        self.assertEqual(arena.live_node_count, 0)
        self.assertEqual(len(arena.cleanup_errors), 3)
        self.assertEqual(
            backend.calls[-3:],
            [("release", 0), ("end",), ("destroy",)],
        )
        arena.close()

    def test_cleanup_attempts_every_stage_before_reraising_cancellation(
        self,
    ) -> None:
        class SearchCancelled(BaseException):
            pass

        cancellation = SearchCancelled("cancelled")

        class CancellingBackend(FakeBackend):
            def release(self, agent: object, *, search_id: int) -> None:
                self.calls.append(("release", search_id))
                if search_id == 1:
                    raise cancellation

        backend = CancellingBackend()
        arena = _arena(backend)
        root = arena.begin(_parsed_root(), _world())
        arena.step(root, [0])

        with self.assertRaises(SearchCancelled) as raised:
            arena.close()
        self.assertIs(raised.exception, cancellation)
        self.assertTrue(arena.closed)
        self.assertEqual(arena.live_node_count, 0)
        self.assertEqual(
            [
                call
                for call in backend.calls
                if call[0] in {"release", "end", "destroy"}
            ],
            [
                ("release", 1),
                ("release", 0),
                ("end",),
                ("destroy",),
            ],
        )

    def test_definition_index_is_built_once_and_reused_for_every_node(
        self,
    ) -> None:
        backend = FakeBackend()
        cards: dict[int, Any] = {}
        definition_index = unittest.mock.Mock()
        definition_index.cards = cards
        parsed_native = parse_observation(_native_observation())
        with (
            patch(
                "pokemon_tcg_ai.search.native.build_definition_link_index",
                return_value=definition_index,
            ) as build_index,
            patch(
                "pokemon_tcg_ai.search.native.parse_observation",
                return_value=parsed_native,
            ) as parser,
        ):
            arena = _arena(backend, cards=cards)
            root = arena.begin(_parsed_root(), _world())
            arena.step(root, [0])
            arena.step(root, [0])
        build_index.assert_called_once_with(cards)
        self.assertEqual(parser.call_count, 3)
        for call in parser.call_args_list:
            self.assertEqual(len(call.args), 1)
            self.assertIs(
                call.kwargs["definition_index"],
                definition_index,
            )
        arena.close()


class _FakeCFunction:
    def __init__(self, result: Any = None) -> None:
        self.result = result
        self.calls: list[tuple[Any, ...]] = []
        self.argtypes: Any = None
        self.restype: Any = "unset"

    def __call__(self, *args: Any) -> Any:
        self.calls.append(args)
        return self.result


class _FakeCLibrary:
    _next_handle = 10_000

    def __init__(self) -> None:
        type(self)._next_handle += 1
        self._handle = type(self)._next_handle
        self.GameInitialize = _FakeCFunction()
        self.AgentStart = _FakeCFunction(1234)
        self.SearchBegin = _FakeCFunction(
            _success(0, _native_observation())
        )
        self.SearchStep = _FakeCFunction(
            _success(1, _native_observation())
        )
        self.SearchRelease = _FakeCFunction()
        self.SearchEnd = _FakeCFunction()
        self.BattleFinish = _FakeCFunction()


class CtypesBackendContractTest(unittest.TestCase):
    def test_binding_is_lazy_exact_and_initializes_handle_once(self) -> None:
        library = _FakeCLibrary()
        first = CtypesNativeSearchBackend(
            library=library,
            library_is_initialized=False,
        )
        second = CtypesNativeSearchBackend(
            library=library,
            library_is_initialized=False,
        )
        self.assertEqual(library.GameInitialize.calls, [])

        agent_one = first.create_agent()
        agent_two = second.create_agent()
        self.assertEqual((agent_one, agent_two), (1234, 1234))
        self.assertEqual(len(library.GameInitialize.calls), 1)
        self.assertEqual(library.AgentStart.restype, ctypes.c_void_p)
        self.assertEqual(library.SearchBegin.restype, ctypes.c_char_p)
        self.assertEqual(library.SearchStep.restype, ctypes.c_char_p)
        self.assertIsNone(library.SearchRelease.restype)
        self.assertEqual(
            library.SearchStep.argtypes,
            [
                ctypes.c_void_p,
                ctypes.c_longlong,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_int,
            ],
        )

        raw = first.begin(
            agent_one,
            token=VALID_SEARCH_TOKEN.encode("ascii"),
            my_deck=(10, 11),
            my_prize=(12,),
            enemy_deck=(13, 14, 15),
            enemy_prize=(16, 17),
            enemy_hand=(18, 19),
            enemy_active=(),
            manual_coin=False,
        )
        self.assertIsInstance(raw, bytes)
        call = library.SearchBegin.calls[-1]
        self.assertEqual(call[0], 1234)
        self.assertEqual(call[1], VALID_SEARCH_TOKEN.encode("ascii"))
        self.assertEqual(call[2], len(VALID_SEARCH_TOKEN))
        self.assertEqual(call[-1], 0)

        first.release(agent_one, search_id=0)
        first.end(agent_one)
        first.destroy_agent(agent_one)
        self.assertEqual(library.SearchRelease.calls[-1], (1234, 0))
        self.assertEqual(library.SearchEnd.calls[-1], (1234,))
        self.assertEqual(library.BattleFinish.calls[-1], (1234,))


if __name__ == "__main__":
    unittest.main()
