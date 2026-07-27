"""Exact public CABT observation wire vocabulary.

This module describes the numeric values emitted by CABT's JSON API.  It does
not assign strategic meaning to prompts or options.  Unknown integer values are
deliberately preserved so a newer append-only CABT protocol remains inspectable
before this module is updated.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from enum import IntEnum
from types import MappingProxyType
from typing import TypeVar


CABT_PROTOCOL_NAME = "cabt-observation-api"
CABT_PROTOCOL_SCHEMA_VERSION = 3
CABT_ADVISORY_SCHEMA_VERSION = 1


class SelectType(IntEnum):
    MAIN = 0
    CARD = 1
    ATTACHED_CARD = 2
    CARD_OR_ATTACHED_CARD = 3
    ENERGY = 4
    SKILL = 5
    ATTACK = 6
    EVOLVE = 7
    COUNT = 8
    YES_NO = 9
    SPECIAL_CONDITION = 10


class SelectContext(IntEnum):
    MAIN = 0
    SETUP_ACTIVE_POKEMON = 1
    SETUP_BENCH_POKEMON = 2
    SWITCH = 3
    TO_ACTIVE = 4
    TO_BENCH = 5
    TO_FIELD = 6
    TO_HAND = 7
    DISCARD = 8
    TO_DECK = 9
    TO_DECK_BOTTOM = 10
    TO_PRIZE = 11
    NOT_MOVE = 12
    DAMAGE_COUNTER = 13
    DAMAGE_COUNTER_ANY = 14
    DAMAGE = 15
    REMOVE_DAMAGE_COUNTER = 16
    HEAL = 17
    EVOLVES_FROM = 18
    EVOLVES_TO = 19
    DEVOLVE = 20
    ATTACH_FROM = 21
    ATTACH_TO = 22
    DETACH_FROM = 23
    LOOK = 24
    EFFECT_TARGET = 25
    DISCARD_ENERGY_CARD = 26
    DISCARD_TOOL_CARD = 27
    SWITCH_ENERGY_CARD = 28
    DISCARD_CARD_OR_ATTACHED_CARD = 29
    DISCARD_ENERGY = 30
    TO_HAND_ENERGY = 31
    TO_DECK_ENERGY = 32
    SWITCH_ENERGY = 33
    SKILL_ORDER = 34
    ATTACK = 35
    DISABLE_ATTACK = 36
    EVOLVE = 37
    DRAW_COUNT = 38
    DAMAGE_COUNTER_COUNT = 39
    REMOVE_DAMAGE_COUNTER_COUNT = 40
    IS_FIRST = 41
    MULLIGAN = 42
    ACTIVATE = 43
    FIRST_EFFECT = 44
    MORE_DEVOLVE = 45
    COIN_HEAD = 46
    AFFECT_SPECIAL_CONDITION = 47
    RECOVER_SPECIAL_CONDITION = 48


class OptionType(IntEnum):
    NUMBER = 0
    YES = 1
    NO = 2
    CARD = 3
    TOOL_CARD = 4
    ENERGY_CARD = 5
    ENERGY = 6
    PLAY = 7
    ATTACH = 8
    EVOLVE = 9
    ABILITY = 10
    DISCARD = 11
    RETREAT = 12
    ATTACK = 13
    END = 14
    SKILL = 15
    SPECIAL_CONDITION = 16


class AreaType(IntEnum):
    ALL = 0
    DECK = 1
    HAND = 2
    DISCARD = 3
    ACTIVE = 4
    BENCH = 5
    PRIZE = 6
    STADIUM = 7
    ENERGY = 8
    TOOL = 9
    PRE_EVOLUTION = 10
    PLAYER = 11
    LOOKING = 12
    PLAYING = 13
    DECK_BOTTOM = 14
    ME = 15
    EFFECTED = 16
    EFFECTED_PRE_TARGET = 17
    SELECTED_LIST = 18
    TRIGGER_SUBJECT = 19
    TRIGGER_OBJECT = 20
    ATTACH = 21
    TURN_PLAY = 22
    ATTACK_PRE_MY_TURN = 23
    TEMPORARY = 24


# CABT's one AreaType enum serves both concrete card locations and internal
# effect-addressing modes.  The latter are still modeled exactly so a future
# serializer change remains lossless.  This classification is advisory:
# appearance on the wire is noteworthy, not invalid.
AREA_INTERNAL_OR_UNOBSERVED: frozenset[AreaType] = frozenset(
    {
        AreaType.ALL,
        AreaType.ME,
        AreaType.EFFECTED,
        AreaType.EFFECTED_PRE_TARGET,
        AreaType.SELECTED_LIST,
        AreaType.TRIGGER_SUBJECT,
        AreaType.TRIGGER_OBJECT,
        AreaType.ATTACH,
        AreaType.TURN_PLAY,
        AreaType.ATTACK_PRE_MY_TURN,
        AreaType.TEMPORARY,
    }
)
AREA_PUBLIC_OR_UNCERTAIN: frozenset[AreaType] = frozenset(AreaType).difference(
    AREA_INTERNAL_OR_UNOBSERVED
)


class SpecialConditionType(IntEnum):
    POISON = 0
    BURN = 1
    SLEEP = 2
    PARALYZE = 3
    CONFUSE = 4


class LogType(IntEnum):
    """The 24 event kinds emitted in ``observation.logs``."""

    SHUFFLE = 0
    HAS_BASIC_POKEMON = 1
    TURN_START = 2
    TURN_END = 3
    DRAW = 4
    DRAW_REVERSE = 5
    MOVE_CARD = 6
    MOVE_CARD_REVERSE = 7
    SWITCH = 8
    CHANGE = 9
    PLAY = 10
    ATTACH = 11
    EVOLVE = 12
    DEVOLVE = 13
    MOVE_ATTACHED = 14
    ATTACK = 15
    HP_CHANGE = 16
    POISONED = 17
    BURNED = 18
    ASLEEP = 19
    PARALYZED = 20
    CONFUSED = 21
    COIN = 22
    RESULT = 23


class GameResult(IntEnum):
    """Values returned by ``current.result`` and result log payloads."""

    IN_PROGRESS = -1
    PLAYER_0_WIN = 0
    PLAYER_1_WIN = 1
    DRAW = 2


class FinishReason(IntEnum):
    """CABT's stable, non-contiguous match finish reason values."""

    NONE = 0
    PRIZES_TAKEN = 1
    EMPTY_DECK = 2
    NO_ACTIVE_POKEMON = 3
    CARD_EFFECT = 4
    OTHER = 9


SELECT_OPTION_TYPES: Mapping[SelectType, frozenset[OptionType]] = MappingProxyType(
    {
        SelectType.MAIN: frozenset(
            {
                OptionType.PLAY,
                OptionType.ATTACH,
                OptionType.EVOLVE,
                OptionType.ABILITY,
                OptionType.DISCARD,
                OptionType.RETREAT,
                OptionType.ATTACK,
                OptionType.END,
            }
        ),
        SelectType.CARD: frozenset({OptionType.CARD}),
        SelectType.ATTACHED_CARD: frozenset(
            {OptionType.TOOL_CARD, OptionType.ENERGY_CARD}
        ),
        SelectType.CARD_OR_ATTACHED_CARD: frozenset(
            {OptionType.CARD, OptionType.TOOL_CARD, OptionType.ENERGY_CARD}
        ),
        SelectType.ENERGY: frozenset({OptionType.ENERGY}),
        SelectType.SKILL: frozenset({OptionType.SKILL}),
        SelectType.ATTACK: frozenset({OptionType.ATTACK}),
        SelectType.EVOLVE: frozenset({OptionType.EVOLVE}),
        SelectType.COUNT: frozenset({OptionType.NUMBER}),
        SelectType.YES_NO: frozenset({OptionType.YES, OptionType.NO}),
        SelectType.SPECIAL_CONDITION: frozenset(
            {OptionType.SPECIAL_CONDITION}
        ),
    }
)


_context_select_types: dict[SelectContext, SelectType] = {
    SelectContext.MAIN: SelectType.MAIN,
}
_context_select_types.update(
    {
        SelectContext(value): SelectType.CARD
        for value in range(
            int(SelectContext.SETUP_ACTIVE_POKEMON),
            int(SelectContext.EFFECT_TARGET) + 1,
        )
    }
)
_context_select_types.update(
    {
        SelectContext(value): SelectType.ATTACHED_CARD
        for value in range(
            int(SelectContext.DISCARD_ENERGY_CARD),
            int(SelectContext.SWITCH_ENERGY_CARD) + 1,
        )
    }
)
_context_select_types[SelectContext.DISCARD_CARD_OR_ATTACHED_CARD] = (
    SelectType.CARD_OR_ATTACHED_CARD
)
_context_select_types.update(
    {
        SelectContext(value): SelectType.ENERGY
        for value in range(
            int(SelectContext.DISCARD_ENERGY),
            int(SelectContext.SWITCH_ENERGY) + 1,
        )
    }
)
_context_select_types[SelectContext.SKILL_ORDER] = SelectType.SKILL
_context_select_types.update(
    {
        SelectContext.ATTACK: SelectType.ATTACK,
        SelectContext.DISABLE_ATTACK: SelectType.ATTACK,
        SelectContext.EVOLVE: SelectType.EVOLVE,
    }
)
_context_select_types.update(
    {
        SelectContext(value): SelectType.COUNT
        for value in range(
            int(SelectContext.DRAW_COUNT),
            int(SelectContext.REMOVE_DAMAGE_COUNTER_COUNT) + 1,
        )
    }
)
_context_select_types.update(
    {
        SelectContext(value): SelectType.YES_NO
        for value in range(
            int(SelectContext.IS_FIRST),
            int(SelectContext.COIN_HEAD) + 1,
        )
    }
)
_context_select_types.update(
    {
        SelectContext.AFFECT_SPECIAL_CONDITION: SelectType.SPECIAL_CONDITION,
        SelectContext.RECOVER_SPECIAL_CONDITION: SelectType.SPECIAL_CONDITION,
    }
)
CONTEXT_SELECT_TYPES: Mapping[SelectContext, SelectType] = MappingProxyType(
    _context_select_types
)


OPTION_REQUIRED_FIELDS: Mapping[OptionType, tuple[str, ...]] = MappingProxyType(
    {
        OptionType.NUMBER: ("number",),
        OptionType.YES: (),
        OptionType.NO: (),
        OptionType.CARD: ("area", "index", "playerIndex"),
        OptionType.TOOL_CARD: (
            "area",
            "index",
            "playerIndex",
            "toolIndex",
        ),
        OptionType.ENERGY_CARD: (
            "area",
            "index",
            "playerIndex",
            "energyIndex",
        ),
        OptionType.ENERGY: (
            "area",
            "index",
            "playerIndex",
            "energyIndex",
            "count",
        ),
        OptionType.PLAY: ("index",),
        OptionType.ATTACH: ("area", "index", "inPlayArea", "inPlayIndex"),
        OptionType.EVOLVE: ("area", "index", "inPlayArea", "inPlayIndex"),
        OptionType.ABILITY: ("area", "index"),
        OptionType.DISCARD: ("area", "index"),
        OptionType.RETREAT: (),
        OptionType.ATTACK: ("attackId",),
        OptionType.END: (),
        OptionType.SKILL: ("cardId", "serial"),
        OptionType.SPECIAL_CONDITION: ("specialConditionType",),
    }
)
OPTION_EXPLICIT_PLAYER_INDEX_TYPES: frozenset[OptionType] = frozenset(
    option_type
    for option_type, fields in OPTION_REQUIRED_FIELDS.items()
    if "playerIndex" in fields
)


WIRE_ENUM_OFFSETS: Mapping[str, int] = MappingProxyType(
    {
        "SelectType": -1,
        "SelectContext": -1,
        "OptionType": 0,
        "AreaType": 0,
        "SpecialConditionType": 0,
        "LogType": 0,
        "GameResult": -1,
        "FinishReason": 0,
    }
)


_WireEnum = TypeVar("_WireEnum", bound=IntEnum)


def decode_wire_enum(
    enum_type: type[_WireEnum],
    value: int | None,
) -> _WireEnum | int | None:
    """Return a known enum member while preserving unknown integer values."""

    if value is None:
        return None
    try:
        return enum_type(value)
    except ValueError:
        return value


def wire_value(value: IntEnum | int | None) -> int | None:
    """Return the original JSON integer for a decoded wire enum value."""

    return None if value is None else int(value)


def cabt_wire_manifest() -> dict[str, object]:
    """Return only CABT-emitted contract data used for wire fingerprinting."""

    enum_types = (
        SelectType,
        SelectContext,
        OptionType,
        AreaType,
        SpecialConditionType,
        LogType,
        GameResult,
        FinishReason,
    )
    return {
        "name": CABT_PROTOCOL_NAME,
        "schema_version": CABT_PROTOCOL_SCHEMA_VERSION,
        "wire_enum_offsets": dict(WIRE_ENUM_OFFSETS),
        "enums": {
            enum_type.__name__: {
                member.name: int(member)
                for member in enum_type
            }
            for enum_type in enum_types
        },
        "option_required_fields": {
            option_type.name: list(fields)
            for option_type, fields in OPTION_REQUIRED_FIELDS.items()
        },
    }


def cabt_advisory_manifest() -> dict[str, object]:
    """Return repository expectations that diagnose, but do not define, CABT."""

    return {
        "name": f"{CABT_PROTOCOL_NAME}-advisory",
        "schema_version": CABT_ADVISORY_SCHEMA_VERSION,
        "select_option_types": {
            select_type.name: [
                option_type.name
                for option_type in sorted(option_types, key=int)
            ]
            for select_type, option_types in SELECT_OPTION_TYPES.items()
        },
        "context_select_types": {
            context.name: select_type.name
            for context, select_type in CONTEXT_SELECT_TYPES.items()
        },
        "area_reachability": {
            "public_or_uncertain": [
                area.name
                for area in sorted(AREA_PUBLIC_OR_UNCERTAIN, key=int)
            ],
            "internal_or_unobserved": [
                area.name
                for area in sorted(AREA_INTERNAL_OR_UNOBSERVED, key=int)
            ],
        },
    }


def _fingerprint(manifest: Mapping[str, object]) -> str:
    canonical = json.dumps(manifest, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def cabt_wire_fingerprint() -> str:
    """Hash the exact public wire contract, independent of platform."""

    return _fingerprint(cabt_wire_manifest())


def cabt_advisory_fingerprint() -> str:
    """Hash local mismatch expectations independently of the CABT contract."""

    return _fingerprint(cabt_advisory_manifest())


def cabt_protocol_manifest() -> dict[str, object]:
    """Compatibility name for the wire-only protocol manifest."""

    return cabt_wire_manifest()


def cabt_protocol_fingerprint() -> str:
    """Compatibility name for the wire-only protocol fingerprint."""

    return cabt_wire_fingerprint()


CABT_WIRE_FINGERPRINT = cabt_wire_fingerprint()
CABT_ADVISORY_FINGERPRINT = cabt_advisory_fingerprint()
CABT_PROTOCOL_FINGERPRINT = CABT_WIRE_FINGERPRINT


__all__ = [
    "AreaType",
    "AREA_INTERNAL_OR_UNOBSERVED",
    "AREA_PUBLIC_OR_UNCERTAIN",
    "CABT_ADVISORY_FINGERPRINT",
    "CABT_ADVISORY_SCHEMA_VERSION",
    "CABT_PROTOCOL_FINGERPRINT",
    "CABT_PROTOCOL_NAME",
    "CABT_PROTOCOL_SCHEMA_VERSION",
    "CABT_WIRE_FINGERPRINT",
    "CONTEXT_SELECT_TYPES",
    "FinishReason",
    "GameResult",
    "LogType",
    "OPTION_REQUIRED_FIELDS",
    "OPTION_EXPLICIT_PLAYER_INDEX_TYPES",
    "OptionType",
    "SELECT_OPTION_TYPES",
    "SelectContext",
    "SelectType",
    "SpecialConditionType",
    "WIRE_ENUM_OFFSETS",
    "cabt_advisory_fingerprint",
    "cabt_advisory_manifest",
    "cabt_protocol_fingerprint",
    "cabt_protocol_manifest",
    "cabt_wire_fingerprint",
    "cabt_wire_manifest",
    "decode_wire_enum",
    "wire_value",
]
