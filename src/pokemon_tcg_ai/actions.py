"""Minimal CABT legal action wrappers.

CABT is the source of truth for legality. This module only preserves raw legal
options and attaches stable names to the action codes we know.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any


SELECT_MAIN = 0
SELECT_CARD = 1
SELECT_ENERGY = 2
SELECT_DISCARD_ENERGY = 4
SELECT_YES_NO = 9

CONTEXT_MAIN = 0
CONTEXT_SETUP_ACTIVE = 1
CONTEXT_SETUP_BENCH = 2
CONTEXT_CHOOSE_NEW_ACTIVE = 3
CONTEXT_SWITCH = 4
CONTEXT_CHOOSE_PRIZE = 7
CONTEXT_DISCARD_ENERGY = 30
CONTEXT_CHOOSE_FIRST_PLAYER = 41

OPTION_CARD = 3
OPTION_ENERGY = 5
OPTION_DISCARD_ENERGY = 6
OPTION_PLAY = 7
OPTION_ATTACH = 8
OPTION_CARD_TO_POKEMON = 9
OPTION_ABILITY = 10
OPTION_RETREAT = 12
OPTION_ATTACK = 13
OPTION_END = 14


class ActionKind(str, Enum):
    UNKNOWN = "unknown"
    SETUP_ACTIVE = "setup_active"
    SETUP_BENCH = "setup_bench"
    CHOOSE_NEW_ACTIVE = "choose_new_active"
    CHOOSE_PRIZE = "choose_prize"
    CHOOSE_TURN_ORDER = "choose_turn_order"
    PLAY_CARD = "play_card"
    ATTACH_ENERGY = "attach_energy"
    CARD_TO_POKEMON = "card_to_pokemon"
    USE_ABILITY = "use_ability"
    RETREAT = "retreat"
    ATTACK = "attack"
    END_TURN = "end_turn"
    SELECT_ENERGY = "select_energy"
    DISCARD_ENERGY = "discard_energy"


ActionCodeKey = tuple[int | None, int | None, int | None]


KNOWN_ACTION_CODES: Mapping[ActionCodeKey, ActionKind] = {
    (SELECT_MAIN, CONTEXT_MAIN, OPTION_PLAY): ActionKind.PLAY_CARD,
    (SELECT_MAIN, CONTEXT_MAIN, OPTION_ATTACH): ActionKind.ATTACH_ENERGY,
    (SELECT_MAIN, CONTEXT_MAIN, OPTION_CARD_TO_POKEMON): ActionKind.CARD_TO_POKEMON,
    (SELECT_MAIN, CONTEXT_MAIN, OPTION_ABILITY): ActionKind.USE_ABILITY,
    (SELECT_MAIN, CONTEXT_MAIN, OPTION_RETREAT): ActionKind.RETREAT,
    (SELECT_MAIN, CONTEXT_MAIN, OPTION_ATTACK): ActionKind.ATTACK,
    (SELECT_MAIN, CONTEXT_MAIN, OPTION_END): ActionKind.END_TURN,
    (SELECT_CARD, CONTEXT_SETUP_ACTIVE, OPTION_CARD): ActionKind.SETUP_ACTIVE,
    (SELECT_CARD, CONTEXT_SETUP_BENCH, OPTION_CARD): ActionKind.SETUP_BENCH,
    (SELECT_CARD, CONTEXT_CHOOSE_NEW_ACTIVE, OPTION_CARD): ActionKind.CHOOSE_NEW_ACTIVE,
    (SELECT_CARD, CONTEXT_SWITCH, OPTION_CARD): ActionKind.CHOOSE_NEW_ACTIVE,
    (SELECT_CARD, CONTEXT_CHOOSE_PRIZE, OPTION_CARD): ActionKind.CHOOSE_PRIZE,
    (SELECT_ENERGY, None, OPTION_ENERGY): ActionKind.SELECT_ENERGY,
    (SELECT_DISCARD_ENERGY, CONTEXT_DISCARD_ENERGY, OPTION_DISCARD_ENERGY): ActionKind.DISCARD_ENERGY,
}


@dataclass(frozen=True)
class ActionOption:
    index: int
    kind: ActionKind
    raw: Mapping[str, Any]
    select_type: int | None = None
    context: int | None = None
    raw_type: int | None = None


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def _kind_for(select_type: int | None, context: int | None, raw_type: int | None) -> ActionKind:
    if select_type == SELECT_YES_NO and context == CONTEXT_CHOOSE_FIRST_PLAYER:
        return ActionKind.CHOOSE_TURN_ORDER
    return KNOWN_ACTION_CODES.get(
        (select_type, context, raw_type),
        KNOWN_ACTION_CODES.get((select_type, None, raw_type), ActionKind.UNKNOWN),
    )


def parse_action_option(
    select: Mapping[str, Any],
    index: int,
    option: Mapping[str, Any],
) -> ActionOption:
    select_type = _optional_int(select.get("type"))
    context = _optional_int(select.get("context"))
    raw_type = _optional_int(option.get("type"))
    return ActionOption(
        index=index,
        kind=_kind_for(select_type, context, raw_type),
        raw=dict(option),
        select_type=select_type,
        context=context,
        raw_type=raw_type,
    )


def parse_action_options(obs: Mapping[str, Any]) -> tuple[ActionOption, ...]:
    select = obs.get("select")
    if not isinstance(select, Mapping):
        return ()
    options = select.get("option") or ()
    return tuple(
        parse_action_option(select, index, option)
        for index, option in enumerate(options)
        if isinstance(option, Mapping)
    )


def action_code_key(action: ActionOption) -> ActionCodeKey:
    return (action.select_type, action.context, action.raw_type)


def summarize_action_codes(actions: Iterable[ActionOption]) -> Counter[ActionCodeKey]:
    return Counter(action_code_key(action) for action in actions)


def unknown_actions(actions: Iterable[ActionOption]) -> tuple[ActionOption, ...]:
    return tuple(action for action in actions if action.kind == ActionKind.UNKNOWN)
