"""Typed, lifecycle-safe adapter for CABT's native forward-search API.

CABT remains the authority for legality and state transitions.  This module
only protects the native boundary, materializes one already-sampled hidden
world, and parses the observations returned by CABT.

The six arrays accepted by ``SearchBegin`` do not carry lengths in the C ABI.
CABT derives their lengths from the opaque root token and reads that many
integers.  Exact shape validation here is therefore memory-safety logic, not
merely a friendly input check.
"""

from __future__ import annotations

import ctypes
import json
import os
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum
from itertools import count
from pathlib import Path
from threading import Lock, RLock
from typing import Any, Protocol, runtime_checkable

from ..actions import SelectionPrompt
from ..links import DefinitionLinkIndex, build_definition_link_index
from ..models import CardDefinition
from ..observation import ParsedObservation, parse_observation
from .worlds import DeterminizedWorld


NATIVE_SEARCH_SCHEMA_VERSION = 1
_C_INT_MIN = -(2**31)
_C_INT_MAX = 2**31 - 1
_CABT_BASE64_ALPHABET = (
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/"
)
_CABT_BASE64_VALUES = {
    character: value
    for value, character in enumerate(_CABT_BASE64_ALPHABET)
}
# Every supported CABT State contains a fixed 128-card array in addition to
# its scalar fields. This deliberately loose floor rejects tiny but otherwise
# well-formed inputs before CABT's unchecked State::deserialize reads them.
_MIN_SERIALIZED_STATE_BYTES = 4096
# The current fixed-size CABT State is only a few KiB.  Keep a deliberately
# generous ceiling so hostile run-length framing cannot request an unbounded
# native allocation before State::deserialize.
_MAX_SERIALIZED_STATE_BYTES = 8 * 1024 * 1024


class NativeSearchErrorCategory(str, Enum):
    """Stable failure categories consumed by search fallback policy."""

    INVALID_ARENA = "invalid_arena"
    UNKNOWN_OR_RELEASED_PARENT = "unknown_or_released_parent"
    TERMINAL_PARENT = "terminal_parent"
    INVALID_SELECTION = "invalid_selection"
    WORLD_SHAPE_MISMATCH = "world_shape_mismatch"
    NATIVE_ERROR = "native_error"
    NATIVE_EXCEPTION = "native_exception"
    MALFORMED_SEARCH_OBSERVATION = "malformed_search_observation"
    DEFINITION_OR_PROTOCOL_DRIFT = "definition_or_protocol_drift"
    TIMEOUT = "timeout"


class NativeSearchError(RuntimeError):
    """One typed native-search failure with its operation and native code."""

    def __init__(
        self,
        category: NativeSearchErrorCategory,
        message: str,
        *,
        operation: str,
        native_code: int | None = None,
    ) -> None:
        super().__init__(message)
        self.category = category
        self.operation = operation
        self.native_code = native_code


@dataclass(slots=True, eq=False)
class NativeSearchNode:
    """One live or released node owned by exactly one arena generation."""

    search_id: int
    parsed_observation: ParsedObservation
    world_id: str
    arena_generation: int
    parent_search_id: int | None = None
    parent_trace_id: str | None = None
    incoming_selection: tuple[int, ...] = ()
    _released: bool = field(default=False, init=False, repr=False)

    @property
    def released(self) -> bool:
        return self._released

    @property
    def is_terminal(self) -> bool:
        snapshot = self.parsed_observation.snapshot
        return snapshot is not None and snapshot.is_finished


@runtime_checkable
class NativeSearchBackend(Protocol):
    """Small injectable boundary around CABT or an isolated test double."""

    def create_agent(self) -> object:
        """Allocate and return one native agent/search arena pointer."""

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
        """Invoke ``SearchBegin`` and return its JSON bytes."""

    def step(
        self,
        agent: object,
        *,
        search_id: int,
        selected_indices: tuple[int, ...],
    ) -> bytes:
        """Invoke ``SearchStep`` and return its JSON bytes."""

    def release(self, agent: object, *, search_id: int) -> None:
        """Release one native search state."""

    def end(self, agent: object) -> None:
        """Clear the native search arena while retaining its allocation."""

    def destroy_agent(self, agent: object) -> None:
        """Destroy the ``AgentStart`` allocation."""


class CtypesNativeSearchBackend:
    """Lazy exact ctypes binding for the CABT C ABI.

    With no explicit library or path, the backend imports CABT's installed
    ``cg.sim.lib`` object.  That object has already called ``GameInitialize``.
    An explicitly supplied library is also assumed initialized unless
    ``library_is_initialized=False`` is passed.  Libraries loaded from an
    explicit path are initialized by this class once per native handle.
    """

    _initialization_lock = Lock()
    _initialized_handles: set[int] = set()

    def __init__(
        self,
        *,
        library_path: str | Path | None = None,
        library: Any | None = None,
        library_is_initialized: bool | None = None,
    ) -> None:
        if library_path is not None and library is not None:
            raise ValueError("provide library_path or library, not both")
        self._library_path = (
            Path(library_path).expanduser().resolve()
            if library_path is not None
            else None
        )
        self._library = library
        self._library_is_initialized = library_is_initialized
        self._ready = False
        self._load_lock = Lock()

    @property
    def library(self) -> Any:
        return self._ensure_library()

    def _ensure_library(self) -> Any:
        if self._ready:
            return self._library
        with self._load_lock:
            if self._ready:
                return self._library

            library = self._library
            initialized = self._library_is_initialized
            if library is None and self._library_path is not None:
                library = ctypes.CDLL(os.fspath(self._library_path))
                if initialized is None:
                    initialized = False
            elif library is None:
                try:
                    from kaggle_environments.envs.cabt.cg.sim import (
                        lib as installed_library,
                    )
                except (ImportError, OSError) as exc:
                    raise RuntimeError(
                        "CABT native library is unavailable; provide "
                        "library_path or an initialized library object"
                    ) from exc
                library = installed_library
                if initialized is None:
                    initialized = True
            elif initialized is None:
                # Injected libraries commonly come from cg.sim, which already
                # initialized CABT.  Re-initializing is process-fatal.
                initialized = True

            self._configure_abi(library)
            handle = int(getattr(library, "_handle", id(library)))
            with self._initialization_lock:
                if initialized:
                    self._initialized_handles.add(handle)
                elif handle not in self._initialized_handles:
                    library.GameInitialize()
                    self._initialized_handles.add(handle)

            self._library = library
            self._ready = True
            return library

    @staticmethod
    def _configure_abi(library: Any) -> None:
        int_pointer = ctypes.POINTER(ctypes.c_int)

        library.GameInitialize.argtypes = []
        library.GameInitialize.restype = None

        library.AgentStart.argtypes = []
        library.AgentStart.restype = ctypes.c_void_p

        library.SearchBegin.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_int,
            int_pointer,
            int_pointer,
            int_pointer,
            int_pointer,
            int_pointer,
            int_pointer,
            ctypes.c_int,
        ]
        library.SearchBegin.restype = ctypes.c_char_p

        library.SearchStep.argtypes = [
            ctypes.c_void_p,
            ctypes.c_longlong,
            int_pointer,
            ctypes.c_int,
        ]
        library.SearchStep.restype = ctypes.c_char_p

        library.SearchRelease.argtypes = [
            ctypes.c_void_p,
            ctypes.c_longlong,
        ]
        library.SearchRelease.restype = None

        library.SearchEnd.argtypes = [ctypes.c_void_p]
        library.SearchEnd.restype = None

        # CABT exports no AgentFinish. BattleFinish deletes either ApiData
        # allocation and is the matching destructor for AgentStart.
        library.BattleFinish.argtypes = [ctypes.c_void_p]
        library.BattleFinish.restype = None

    @staticmethod
    def _array(values: tuple[int, ...]) -> Any:
        return (ctypes.c_int * len(values))(*values)

    @staticmethod
    def _copy_result(raw: Any, operation: str) -> bytes:
        if raw is None:
            raise RuntimeError(f"CABT {operation} returned a null pointer")
        if not isinstance(raw, bytes):
            raw = bytes(raw)
        return raw

    def create_agent(self) -> object:
        pointer = self._ensure_library().AgentStart()
        if pointer is None or pointer == 0:
            raise RuntimeError("CABT AgentStart returned a null pointer")
        return pointer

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
        arrays = tuple(
            self._array(values)
            for values in (
                my_deck,
                my_prize,
                enemy_deck,
                enemy_prize,
                enemy_hand,
                enemy_active,
            )
        )
        raw = self._ensure_library().SearchBegin(
            agent,
            token,
            len(token),
            *arrays,
            int(manual_coin),
        )
        return self._copy_result(raw, "SearchBegin")

    def step(
        self,
        agent: object,
        *,
        search_id: int,
        selected_indices: tuple[int, ...],
    ) -> bytes:
        selected = self._array(selected_indices)
        raw = self._ensure_library().SearchStep(
            agent,
            search_id,
            selected,
            len(selected_indices),
        )
        return self._copy_result(raw, "SearchStep")

    def release(self, agent: object, *, search_id: int) -> None:
        self._ensure_library().SearchRelease(agent, search_id)

    def end(self, agent: object) -> None:
        self._ensure_library().SearchEnd(agent)

    def destroy_agent(self, agent: object) -> None:
        self._ensure_library().BattleFinish(agent)


_generation_lock = Lock()
_generation_counter = count(1)


def _next_generation() -> int:
    with _generation_lock:
        return next(_generation_counter)


@dataclass(frozen=True, kw_only=True)
class _NativeEnvelope:
    search_id: int
    observation: Any


class NativeSearchArena:
    """One serial CABT search arena scoped to one real decision."""

    def __init__(
        self,
        *,
        backend: NativeSearchBackend,
        cards: Mapping[int, CardDefinition] | None = None,
        definition_index: DefinitionLinkIndex | None = None,
        valid_card_ids: Collection[int] | None = None,
        valid_hidden_active_ids: Collection[int] | None = None,
    ) -> None:
        self._backend = backend
        try:
            if definition_index is None and cards is not None:
                definition_index = build_definition_link_index(cards)
            elif definition_index is not None and cards is not None:
                indexed_cards = definition_index.cards
                if (
                    set(cards) != set(indexed_cards)
                    or any(
                        cards[card_id] != indexed_cards[card_id]
                        for card_id in cards
                    )
                ):
                    raise ValueError(
                        "cards and definition_index contain different "
                        "definitions"
                    )
        except Exception as exc:
            raise NativeSearchError(
                NativeSearchErrorCategory.DEFINITION_OR_PROTOCOL_DRIFT,
                f"native search definitions are invalid: {exc}",
                operation="initialize_definitions",
            ) from exc
        self._definition_index = definition_index
        definitions = (
            definition_index.cards
            if definition_index is not None
            else cards
        )
        if valid_card_ids is None and definitions is not None:
            valid_card_ids = definitions.keys()
        if valid_card_ids is None:
            raise ValueError(
                "valid_card_ids or canonical card definitions are required"
            )
        self._valid_card_ids = self._validated_id_set(
            valid_card_ids,
            "valid_card_ids",
        )
        if valid_hidden_active_ids is None and definitions is not None:
            valid_hidden_active_ids = (
                card_id
                for card_id, definition in definitions.items()
                if definition.can_be_pokemon_in_play
            )
        self._valid_hidden_active_ids = (
            self._validated_id_set(
                valid_hidden_active_ids,
                "valid_hidden_active_ids",
            )
            if valid_hidden_active_ids is not None
            else None
        )

        self.generation = _next_generation()
        self._lock = RLock()
        self._nodes: dict[int, NativeSearchNode] = {}
        self._known_ids: set[int] = set()
        self._live_ids: set[int] = set()
        self._registration_order: list[int] = []
        self._root_token: bytes | None = None
        self._root_raw: Mapping[str, Any] | None = None
        self._manual_coin: bool | None = None
        self._closed = False
        self._cleanup_errors: tuple[str, ...] = ()

        try:
            self._agent = backend.create_agent()
        except Exception as exc:
            self._closed = True
            raise NativeSearchError(
                NativeSearchErrorCategory.NATIVE_EXCEPTION,
                f"CABT AgentStart failed: {exc}",
                operation="create_agent",
            ) from exc
        if self._agent is None:
            self._closed = True
            raise NativeSearchError(
                NativeSearchErrorCategory.INVALID_ARENA,
                "native backend returned a null agent handle",
                operation="create_agent",
            )

    @staticmethod
    def _validated_id_set(
        values: Collection[int],
        name: str,
    ) -> frozenset[int]:
        result: set[int] = set()
        for value in values:
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < _C_INT_MIN
                or value > _C_INT_MAX
            ):
                raise ValueError(
                    f"{name} must contain signed-32-bit integer card IDs"
                )
            result.add(value)
        if not result:
            raise ValueError(f"{name} cannot be empty")
        return frozenset(result)

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def live_node_count(self) -> int:
        return len(self._live_ids)

    @property
    def cleanup_errors(self) -> tuple[str, ...]:
        return self._cleanup_errors

    def __enter__(self) -> NativeSearchArena:
        self._ensure_open("enter")
        return self

    def __exit__(self, exc_type: object, exc: object, traceback: object) -> None:
        try:
            self.close()
        except BaseException as cleanup_error:
            if exc is None:
                raise
            if isinstance(exc, BaseException):
                exc.add_note(f"native cleanup also failed: {cleanup_error!r}")

    def _error(
        self,
        category: NativeSearchErrorCategory,
        message: str,
        *,
        operation: str,
        native_code: int | None = None,
    ) -> NativeSearchError:
        return NativeSearchError(
            category,
            message,
            operation=operation,
            native_code=native_code,
        )

    def _ensure_open(self, operation: str) -> None:
        if self._closed:
            raise self._error(
                NativeSearchErrorCategory.INVALID_ARENA,
                "native search arena is closed",
                operation=operation,
            )

    def _abort(self, error: NativeSearchError) -> NativeSearchError:
        try:
            self.close()
        except NativeSearchError as cleanup_error:
            error.add_note(f"native cleanup also failed: {cleanup_error}")
        return error

    @staticmethod
    def _required_count(value: int | None, label: str) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
        ):
            raise ValueError(f"{label} is not a known non-negative count")
        return value

    def _search_token_bytes(self, value: object) -> bytes:
        """Validate only CABT's transport framing, without decoding State."""

        if not isinstance(value, str) or not value:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "root observation has no non-empty search_begin_input token",
                operation="begin",
            )
        try:
            token = value.encode("ascii")
        except UnicodeEncodeError as exc:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "search_begin_input is not ASCII",
                operation="begin",
            ) from exc
        if len(token) > _C_INT_MAX:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "search_begin_input exceeds the native c_int byte count",
                operation="begin",
            )

        expanded_count = 0
        padding_count = 0
        padding_started = False
        last_data_value: int | None = None
        index = 0
        while index < len(value):
            character = value[index]
            marker_width = {"A": 1, "-": 2, "*": 3}.get(character)
            if marker_width is not None:
                if padding_started:
                    raise self._malformed_token(
                        "CABT run marker follows Base64 padding"
                    )
                end = index + marker_width + 1
                if end > len(value):
                    raise self._malformed_token(
                        f"truncated CABT {character!r} run marker"
                    )
                digits = value[index + 1 : end]
                if any(
                    digit not in _CABT_BASE64_VALUES for digit in digits
                ):
                    raise self._malformed_token(
                        f"CABT {character!r} run marker has an invalid digit"
                    )
                run_length = sum(
                    _CABT_BASE64_VALUES[digit] * (64**position)
                    for position, digit in enumerate(digits)
                )
                minimum = (1, 64, 64 * 64)[marker_width - 1]
                maximum = (63, 64 * 64 - 1, 64**3 - 1)[
                    marker_width - 1
                ]
                if run_length < minimum or run_length > maximum:
                    raise self._malformed_token(
                        f"CABT {character!r} run marker is non-canonical"
                    )
                expanded_count += run_length
                last_data_value = 0
                index = end
                continue
            if character == "=":
                padding_started = True
                padding_count += 1
                if padding_count > 2:
                    raise self._malformed_token(
                        "CABT Base64 token has more than two padding bytes"
                    )
                expanded_count += 1
                index += 1
                continue
            data_value = _CABT_BASE64_VALUES.get(character)
            if data_value is None:
                raise self._malformed_token(
                    f"CABT token contains invalid character {character!r}"
                )
            if padding_started:
                raise self._malformed_token(
                    "CABT Base64 padding is not trailing"
                )
            expanded_count += 1
            last_data_value = data_value
            index += 1

        if expanded_count < 4 or expanded_count % 4:
            raise self._malformed_token(
                "expanded CABT Base64 length must be a non-zero multiple of 4"
            )
        if expanded_count > _C_INT_MAX:
            raise self._malformed_token(
                "expanded CABT Base64 token exceeds the native int range"
            )
        if padding_count == 1 and (
            last_data_value is None or last_data_value & 0b11
        ):
            raise self._malformed_token(
                "CABT Base64 token has non-zero one-byte padding bits"
            )
        if padding_count == 2 and (
            last_data_value is None or last_data_value & 0b1111
        ):
            raise self._malformed_token(
                "CABT Base64 token has non-zero two-byte padding bits"
            )
        decoded_count = expanded_count // 4 * 3 - padding_count
        if decoded_count < _MIN_SERIALIZED_STATE_BYTES:
            raise self._malformed_token(
                "CABT token is too short to contain a serialized State"
            )
        if decoded_count > _MAX_SERIALIZED_STATE_BYTES:
            raise self._malformed_token(
                "CABT token expands beyond the serialized State safety cap"
            )
        return token

    def _malformed_token(self, message: str) -> NativeSearchError:
        return self._error(
            NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
            message,
            operation="begin",
        )

    def _validate_card_array(
        self,
        values: tuple[int, ...],
        *,
        expected: int,
        label: str,
        active_only: bool = False,
    ) -> None:
        if len(values) != expected:
            raise self._error(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                f"{label} has {len(values)} cards; CABT requires exactly "
                f"{expected}",
                operation="begin",
            )
        allowed = (
            self._valid_hidden_active_ids
            if active_only
            else self._valid_card_ids
        )
        if active_only and allowed is None and values:
            raise self._error(
                NativeSearchErrorCategory.DEFINITION_OR_PROTOCOL_DRIFT,
                "hidden Active validation requires canonical card definitions "
                "or valid_hidden_active_ids",
                operation="begin",
            )
        for index, value in enumerate(values):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < _C_INT_MIN
                or value > _C_INT_MAX
            ):
                raise self._error(
                    NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                    f"{label}[{index}] is not a signed-32-bit integer card ID",
                    operation="begin",
                )
            if value not in self._valid_card_ids:
                raise self._error(
                    NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                    f"{label}[{index}] contains unknown card ID {value}",
                    operation="begin",
                )
            if active_only and allowed is not None and value not in allowed:
                raise self._error(
                    NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                    f"{label}[{index}] card ID {value} cannot occupy the "
                    "hidden Active slot",
                    operation="begin",
                )

    def _world_array(
        self,
        value: object,
        label: str,
    ) -> tuple[int, ...]:
        if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
            raise self._error(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                f"{label} must be a sequence of card IDs",
                operation="begin",
            )
        return tuple(value)

    def _materialize_world(
        self,
        observation: ParsedObservation,
        world: DeterminizedWorld,
    ) -> tuple[
        bytes,
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
        tuple[int, ...],
    ]:
        if not isinstance(world, DeterminizedWorld):
            raise self._error(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                "world must use the canonical DeterminizedWorld contract",
                operation="begin",
            )
        if not isinstance(world.world_id, str) or not world.world_id:
            raise self._error(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                "world_id must be a non-empty string",
                operation="begin",
            )
        snapshot = observation.snapshot
        prompt = observation.actionable_prompt
        if snapshot is None or prompt is None:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "SearchBegin requires an actionable parsed root observation",
                operation="begin",
            )
        player_index = snapshot.decision_player_index
        if player_index not in (0, 1):
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "root observation has no valid decision player",
                operation="begin",
            )
        controlled_player = world.controlled_player
        if (
            isinstance(controlled_player, bool)
            or not isinstance(controlled_player, int)
            or controlled_player not in (0, 1)
        ):
            raise self._error(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                "world controlled_player must be player 0 or player 1",
                operation="begin",
            )
        if int(controlled_player) != int(player_index):
            raise self._error(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                f"world controlled player {int(controlled_player)} does not match "
                f"CABT decision player {int(player_index)}",
                operation="begin",
            )

        token = self._search_token_bytes(observation.search_begin_input)

        own = snapshot.player(player_index)
        opponent = snapshot.player(1 - int(player_index))
        try:
            own_deck_count = self._required_count(
                own.deck_count,
                "selecting player's deckCount",
            )
            opponent_deck_count = self._required_count(
                opponent.deck_count,
                "opponent deckCount",
            )
            opponent_hand_count = self._required_count(
                opponent.hand_count,
                "opponent handCount",
            )
        except ValueError as exc:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                str(exc),
                operation="begin",
            ) from exc

        if prompt.deck is None:
            if world.own_deck_order is None:
                raise self._error(
                    NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                    "own_deck_order is required when CABT does not expose "
                    "select.deck",
                    operation="begin",
                )
            my_deck = self._world_array(
                world.own_deck_order,
                "own_deck_order",
            )
            self._validate_card_array(
                my_deck,
                expected=own_deck_count,
                label="own_deck_order",
            )
        else:
            if world.own_deck_order is not None:
                raise self._error(
                    NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                    "own_deck_order must be not-applicable (None) while CABT "
                    "already exposes select.deck",
                    operation="begin",
                )
            my_deck = ()

        my_prize = self._world_array(
            world.own_prize_assignment,
            "own_prize_assignment",
        )
        enemy_deck = self._world_array(
            world.opponent_deck_order,
            "opponent_deck_order",
        )
        enemy_prize = self._world_array(
            world.opponent_prize_assignment,
            "opponent_prize_assignment",
        )
        enemy_hand = self._world_array(
            world.opponent_hand,
            "opponent_hand",
        )
        enemy_active = self._world_array(
            world.opponent_hidden_active,
            "opponent_hidden_active",
        )

        self._validate_card_array(
            my_prize,
            expected=len(own.prize),
            label="own_prize_assignment",
        )
        self._validate_card_array(
            enemy_deck,
            expected=opponent_deck_count,
            label="opponent_deck_order",
        )
        self._validate_card_array(
            enemy_prize,
            expected=len(opponent.prize),
            label="opponent_prize_assignment",
        )
        self._validate_card_array(
            enemy_hand,
            expected=opponent_hand_count,
            label="opponent_hand",
        )

        active_slots = opponent.active_slots
        if len(active_slots) > 1:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "CABT opponent Active array contains more than one slot",
                operation="begin",
            )
        hidden_active_count = int(active_slots == (None,))
        self._validate_card_array(
            enemy_active,
            expected=hidden_active_count,
            label="opponent_hidden_active",
            active_only=True,
        )
        return (
            token,
            my_deck,
            my_prize,
            enemy_deck,
            enemy_prize,
            enemy_hand,
            enemy_active,
        )

    def _lock_root_contract(
        self,
        observation: ParsedObservation,
        token: bytes,
        manual_coin: bool,
    ) -> None:
        if not isinstance(manual_coin, bool):
            raise self._error(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                "manual_coin must be a bool",
                operation="begin",
            )
        if self._root_token is None:
            self._root_token = token
            self._root_raw = observation.raw
            self._manual_coin = manual_coin
            return
        if token != self._root_token or observation.raw != self._root_raw:
            raise self._error(
                NativeSearchErrorCategory.INVALID_ARENA,
                "one native arena cannot mix different real root observations",
                operation="begin",
            )
        if manual_coin != self._manual_coin:
            raise self._error(
                NativeSearchErrorCategory.INVALID_ARENA,
                "one native arena cannot mix manual-coin modes",
                operation="begin",
            )

    @staticmethod
    def _decode_json(raw: bytes, operation: str) -> Mapping[str, Any]:
        if not isinstance(raw, (bytes, bytearray)):
            raise NativeSearchError(
                NativeSearchErrorCategory.NATIVE_ERROR,
                f"CABT {operation} did not return bytes",
                operation=operation,
            )
        try:
            value = json.loads(bytes(raw).decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            raise NativeSearchError(
                NativeSearchErrorCategory.NATIVE_ERROR,
                f"CABT {operation} returned malformed JSON: {exc}",
                operation=operation,
            ) from exc
        if not isinstance(value, Mapping):
            raise NativeSearchError(
                NativeSearchErrorCategory.NATIVE_ERROR,
                f"CABT {operation} response must be a JSON object",
                operation=operation,
            )
        return value

    @staticmethod
    def _native_category(operation: str, code: int) -> NativeSearchErrorCategory:
        if code == 30:
            return NativeSearchErrorCategory.INVALID_ARENA
        if code == 99:
            return NativeSearchErrorCategory.NATIVE_EXCEPTION
        if operation == "begin":
            if code in (1, 2, 98):
                return NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH
        elif operation == "step":
            if code in (1, 2):
                return NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT
            if code == 3:
                return NativeSearchErrorCategory.TERMINAL_PARENT
            if code in (4, 5, 6):
                return NativeSearchErrorCategory.INVALID_SELECTION
        return NativeSearchErrorCategory.NATIVE_ERROR

    def _decode_envelope(self, raw: bytes, operation: str) -> _NativeEnvelope:
        value = self._decode_json(raw, operation)
        error_code = value.get("error")
        if isinstance(error_code, bool) or not isinstance(error_code, int):
            raise self._error(
                NativeSearchErrorCategory.NATIVE_ERROR,
                f"CABT {operation} response has a non-integer error field",
                operation=operation,
            )
        state = value.get("state")
        if error_code != 0:
            if state is not None:
                raise self._error(
                    NativeSearchErrorCategory.NATIVE_ERROR,
                    f"CABT {operation} error response contains non-null state",
                    operation=operation,
                    native_code=error_code,
                )
            raise self._error(
                self._native_category(operation, error_code),
                f"CABT {operation} failed with native error {error_code}",
                operation=operation,
                native_code=error_code,
            )
        if not isinstance(state, Mapping):
            raise self._error(
                NativeSearchErrorCategory.NATIVE_ERROR,
                f"CABT {operation} success response has no state object",
                operation=operation,
            )
        search_id = state.get("searchId")
        if (
            isinstance(search_id, bool)
            or not isinstance(search_id, int)
            or search_id < 0
            or search_id > _C_INT_MAX
        ):
            raise self._error(
                NativeSearchErrorCategory.NATIVE_ERROR,
                f"CABT {operation} returned an invalid searchId",
                operation=operation,
            )
        return _NativeEnvelope(
            search_id=search_id,
            observation=state.get("observation"),
        )

    def _reserve_id(self, search_id: int, operation: str) -> None:
        if search_id in self._known_ids:
            raise self._error(
                NativeSearchErrorCategory.NATIVE_ERROR,
                f"CABT {operation} reused searchId {search_id} within one arena",
                operation=operation,
            )
        self._known_ids.add(search_id)
        self._live_ids.add(search_id)
        self._registration_order.append(search_id)

    def _parse_native_observation(
        self,
        raw: Mapping[str, Any],
        operation: str,
    ) -> ParsedObservation:
        try:
            parsed = parse_observation(
                raw,
                definition_index=self._definition_index,
            )
        except Exception as exc:
            raise self._error(
                NativeSearchErrorCategory.DEFINITION_OR_PROTOCOL_DRIFT,
                f"CABT {operation} observation could not be linked: {exc}",
                operation=operation,
            ) from exc
        if parsed.search_begin_input is not None:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "native descendant unexpectedly contains search_begin_input",
                operation=operation,
            )
        snapshot = parsed.snapshot
        if snapshot is None:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "native search observation has no parseable current state",
                operation=operation,
            )
        if snapshot.decision_player_index not in (0, 1):
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "native search observation has no valid decision player",
                operation=operation,
            )
        if not snapshot.is_finished and parsed.actionable_prompt is None:
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                "nonterminal native search observation has no actionable prompt",
                operation=operation,
            )
        return parsed

    def _build_node(
        self,
        *,
        raw: bytes,
        operation: str,
        world_id: str,
        parent_search_id: int | None,
        parent_trace_id: str | None,
        incoming_selection: tuple[int, ...],
    ) -> NativeSearchNode:
        envelope = self._decode_envelope(raw, operation)
        self._reserve_id(envelope.search_id, operation)
        if not isinstance(envelope.observation, Mapping):
            raise self._error(
                NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION,
                f"CABT {operation} returned no observation object",
                operation=operation,
            )
        parsed = self._parse_native_observation(
            envelope.observation,
            operation,
        )
        node = NativeSearchNode(
            search_id=envelope.search_id,
            parsed_observation=parsed,
            world_id=world_id,
            arena_generation=self.generation,
            parent_search_id=parent_search_id,
            parent_trace_id=parent_trace_id,
            incoming_selection=incoming_selection,
        )
        self._nodes[node.search_id] = node
        return node

    def begin(
        self,
        observation: ParsedObservation,
        world: DeterminizedWorld,
        *,
        manual_coin: bool = False,
        parent_trace_id: str | None = None,
    ) -> NativeSearchNode:
        """Create one native root for ``world`` under this decision arena."""

        with self._lock:
            self._ensure_open("begin")
            (
                token,
                my_deck,
                my_prize,
                enemy_deck,
                enemy_prize,
                enemy_hand,
                enemy_active,
            ) = self._materialize_world(observation, world)
            self._lock_root_contract(observation, token, manual_coin)
            try:
                raw = self._backend.begin(
                    self._agent,
                    token=token,
                    my_deck=my_deck,
                    my_prize=my_prize,
                    enemy_deck=enemy_deck,
                    enemy_prize=enemy_prize,
                    enemy_hand=enemy_hand,
                    enemy_active=enemy_active,
                    manual_coin=manual_coin,
                )
                return self._build_node(
                    raw=raw,
                    operation="begin",
                    world_id=world.world_id,
                    parent_search_id=None,
                    parent_trace_id=parent_trace_id,
                    incoming_selection=(),
                )
            except NativeSearchError as exc:
                raise self._abort(exc)
            except Exception as exc:
                error = self._error(
                    NativeSearchErrorCategory.NATIVE_EXCEPTION,
                    f"CABT SearchBegin raised: {exc}",
                    operation="begin",
                )
                raise self._abort(error) from exc
            except BaseException as interruption:
                self._cleanup_after_interruption(interruption)
                raise

    def _known_node(
        self,
        node: NativeSearchNode,
        *,
        operation: str,
        allow_released: bool = False,
    ) -> NativeSearchNode:
        if not isinstance(node, NativeSearchNode):
            raise self._error(
                NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT,
                "native node has the wrong type",
                operation=operation,
            )
        if node.arena_generation != self.generation:
            raise self._error(
                NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT,
                "native node belongs to a different arena generation",
                operation=operation,
            )
        known = self._nodes.get(node.search_id)
        if known is not node:
            raise self._error(
                NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT,
                "native node is not registered in this arena",
                operation=operation,
            )
        if node.released and not allow_released:
            raise self._error(
                NativeSearchErrorCategory.UNKNOWN_OR_RELEASED_PARENT,
                "native node has already been released",
                operation=operation,
            )
        return known

    @staticmethod
    def _selection_tuple(
        prompt: SelectionPrompt,
        selected_indices: Sequence[int],
    ) -> tuple[int, ...]:
        if isinstance(selected_indices, (str, bytes)) or not isinstance(
            selected_indices,
            Sequence,
        ):
            raise NativeSearchError(
                NativeSearchErrorCategory.INVALID_SELECTION,
                "selection must be a sequence of integer option indices",
                operation="step",
            )
        selected = tuple(selected_indices)
        issues = prompt.validate_selection(selected)
        if issues:
            summary = "; ".join(issue.message for issue in issues)
            raise NativeSearchError(
                NativeSearchErrorCategory.INVALID_SELECTION,
                f"selection failed local CABT prompt validation: {summary}",
                operation="step",
            )
        return selected

    def step(
        self,
        parent: NativeSearchNode,
        selected_indices: Sequence[int],
        *,
        parent_trace_id: str | None = None,
    ) -> NativeSearchNode:
        """Branch ``parent`` while retaining it for subsequent branches."""

        with self._lock:
            self._ensure_open("step")
            self._known_node(parent, operation="step")
            if parent.is_terminal:
                raise self._error(
                    NativeSearchErrorCategory.TERMINAL_PARENT,
                    "cannot step a terminal native node",
                    operation="step",
                )
            prompt = parent.parsed_observation.actionable_prompt
            if prompt is None:
                raise self._error(
                    NativeSearchErrorCategory.TERMINAL_PARENT,
                    "native parent has no actionable prompt",
                    operation="step",
                )
            selected = self._selection_tuple(prompt, selected_indices)
            try:
                raw = self._backend.step(
                    self._agent,
                    search_id=parent.search_id,
                    selected_indices=selected,
                )
                return self._build_node(
                    raw=raw,
                    operation="step",
                    world_id=parent.world_id,
                    parent_search_id=parent.search_id,
                    parent_trace_id=parent_trace_id,
                    incoming_selection=selected,
                )
            except NativeSearchError as exc:
                raise self._abort(exc)
            except Exception as exc:
                error = self._error(
                    NativeSearchErrorCategory.NATIVE_EXCEPTION,
                    f"CABT SearchStep raised: {exc}",
                    operation="step",
                )
                raise self._abort(error) from exc
            except BaseException as interruption:
                self._cleanup_after_interruption(interruption)
                raise

    def _mark_released(self, search_id: int) -> None:
        self._live_ids.discard(search_id)
        node = self._nodes.get(search_id)
        if node is not None:
            node._released = True

    def release(self, node: NativeSearchNode) -> None:
        """Release one node; repeating release for that node is a no-op."""

        with self._lock:
            known = self._known_node(
                node,
                operation="release",
                allow_released=True,
            )
            if known.released:
                return
            self._ensure_open("release")
            try:
                self._backend.release(
                    self._agent,
                    search_id=known.search_id,
                )
            except Exception as exc:
                error = self._error(
                    NativeSearchErrorCategory.NATIVE_EXCEPTION,
                    f"CABT SearchRelease raised: {exc}",
                    operation="release",
                )
                raise self._abort(error) from exc
            except BaseException as interruption:
                self._cleanup_after_interruption(interruption)
                raise
            self._mark_released(known.search_id)

    def _cleanup_after_interruption(
        self,
        interruption: BaseException,
    ) -> None:
        try:
            self.close()
        except BaseException as cleanup_error:
            if cleanup_error is not interruption:
                interruption.add_note(
                    f"native cleanup also failed: {cleanup_error!r}"
                )

    def close(self) -> None:
        """Release all live nodes, clear the arena, and destroy its allocation."""

        with self._lock:
            if self._closed:
                return
            cleanup_errors: list[str] = []
            interruptions: list[BaseException] = []

            def record_cleanup_failure(
                operation: str,
                failure: BaseException,
            ) -> None:
                cleanup_errors.append(f"{operation} failed: {failure!r}")
                if not isinstance(failure, Exception):
                    interruptions.append(failure)

            agent = self._agent
            for search_id in reversed(self._registration_order):
                if search_id not in self._live_ids:
                    continue
                try:
                    self._backend.release(agent, search_id=search_id)
                except BaseException as failure:
                    record_cleanup_failure(
                        f"SearchRelease({search_id})",
                        failure,
                    )
                finally:
                    self._mark_released(search_id)
            try:
                self._backend.end(agent)
            except BaseException as failure:
                record_cleanup_failure("SearchEnd", failure)
            try:
                self._backend.destroy_agent(agent)
            except BaseException as failure:
                record_cleanup_failure("BattleFinish", failure)
            self._closed = True
            self._cleanup_errors = tuple(cleanup_errors)
            if interruptions:
                primary = interruptions[0]
                for secondary in interruptions[1:]:
                    primary.add_note(
                        f"additional native cleanup interruption: "
                        f"{secondary!r}"
                    )
                if len(cleanup_errors) > len(interruptions):
                    primary.add_note(
                        "other native cleanup failures: "
                        + "; ".join(
                            error
                            for error in cleanup_errors
                            if not any(
                                repr(interruption) in error
                                for interruption in interruptions
                            )
                        )
                    )
                raise primary
            if cleanup_errors:
                raise self._error(
                    NativeSearchErrorCategory.NATIVE_EXCEPTION,
                    "native arena cleanup failed: "
                    + "; ".join(cleanup_errors),
                    operation="close",
                )


__all__ = [
    "CtypesNativeSearchBackend",
    "DeterminizedWorld",
    "NATIVE_SEARCH_SCHEMA_VERSION",
    "NativeSearchArena",
    "NativeSearchBackend",
    "NativeSearchError",
    "NativeSearchErrorCategory",
    "NativeSearchNode",
]
