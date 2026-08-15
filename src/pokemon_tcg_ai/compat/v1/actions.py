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
SELECT_ATTACK = 6
SELECT_EFFECT_ACTION = 7
SELECT_NUMBER = 8
SELECT_YES_NO = 9

CONTEXT_MAIN = 0
CONTEXT_SETUP_ACTIVE = 1
CONTEXT_SETUP_BENCH = 2
CONTEXT_CHOOSE_NEW_ACTIVE = 3
CONTEXT_SWITCH = 4
CONTEXT_TO_BENCH = 5
CONTEXT_TO_HAND = 6
CONTEXT_CHOOSE_PRIZE = 7
CONTEXT_CARD_DISCARD_COST = 8
CONTEXT_RECOVER_FROM_DISCARD = 9
CONTEXT_BOTTOM_DECK_COST = 10
CONTEXT_RESET_PRIZES = 11
CONTEXT_MOVE_DAMAGE_SOURCE = 13
CONTEXT_ATTACK_TARGET = 15
CONTEXT_MOVE_DAMAGE_TARGET = 16
CONTEXT_EVOLUTION_EFFECT_SOURCE = 18
CONTEXT_EVOLUTION_EFFECT_CARD = 19
CONTEXT_ATTACH_EFFECT_TARGET = 21
CONTEXT_ATTACH_EFFECT_SOURCE = 22
CONTEXT_INSPECT_PRIZE = 24
CONTEXT_DISCARD_ENERGY = 30
CONTEXT_DISCARD = 30
CONTEXT_ATTACH_FROM = 31
CONTEXT_RETURN_ENERGY_TO_HAND = 31
CONTEXT_DAMAGE_COUNTER = 32
CONTEXT_DAMAGE_COUNTER_ANY = 33
CONTEXT_MOVE_ENERGY_TARGET = 33
CONTEXT_DISABLE_ATTACK = 36
CONTEXT_RARE_CANDY_EVOLVE = 37
CONTEXT_MULLIGAN_DRAW_COUNT = 38
CONTEXT_CHOOSE_FIRST_PLAYER = 41
CONTEXT_MULLIGAN_CHOICE = 42
CONTEXT_OPTIONAL_ABILITY = 43
CONTEXT_TOP_DECK_ORDER_CHOICE = 44

OPTION_RAW_NUMBER = 0
OPTION_YES = 1
OPTION_NO = 2
OPTION_CARD = 3
OPTION_NUMBER = 4
OPTION_ENERGY = 5
OPTION_DISCARD_ENERGY = 6
OPTION_PLAY = 7
OPTION_ATTACH = 8
OPTION_CARD_TO_POKEMON = 9
OPTION_EVOLVE = 9
OPTION_ABILITY = 10
OPTION_PLAY_FOSSIL = 11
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
    CARD_DISCARD_COST = "card_discard_cost"
    PICK_TO_BENCH = "pick_to_bench"
    RECOVER_FROM_DISCARD = "recover_from_discard"
    BOTTOM_DECK_COST = "bottom_deck_cost"
    RESET_PRIZES = "reset_prizes"
    MOVE_DAMAGE_SOURCE = "move_damage_source"
    MOVE_DAMAGE_TARGET = "move_damage_target"
    EVOLUTION_EFFECT_SOURCE = "evolution_effect_source"
    EVOLUTION_EFFECT_CARD = "evolution_effect_card"
    ATTACH_EFFECT_SOURCE = "attach_effect_source"
    ATTACH_EFFECT_TARGET = "attach_effect_target"
    ATTACK_EFFECT_TARGET = "attack_effect_target"
    INSPECT_PRIZE = "inspect_prize"
    PLAY_FOSSIL_AS_POKEMON = "play_fossil_as_pokemon"
    MOVE_ENERGY_EFFECT = "move_energy_effect"
    RETURN_ENERGY_TO_HAND = "return_energy_to_hand"
    CHOOSE_ATTACK_TO_DISABLE = "choose_attack_to_disable"
    EFFECT_EVOLVE = "effect_evolve"
    YES = "yes"
    NO = "no"
    NUMBER_CHOICE = "number_choice"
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
    (SELECT_CARD, CONTEXT_CARD_DISCARD_COST, OPTION_CARD): ActionKind.CARD_DISCARD_COST,
    (SELECT_CARD, CONTEXT_TO_BENCH, OPTION_CARD): ActionKind.PICK_TO_BENCH,
    (SELECT_CARD, CONTEXT_RECOVER_FROM_DISCARD, OPTION_CARD): ActionKind.RECOVER_FROM_DISCARD,
    (SELECT_CARD, CONTEXT_BOTTOM_DECK_COST, OPTION_CARD): ActionKind.BOTTOM_DECK_COST,
    (SELECT_CARD, CONTEXT_RESET_PRIZES, OPTION_CARD): ActionKind.RESET_PRIZES,
    (SELECT_CARD, CONTEXT_MOVE_DAMAGE_SOURCE, OPTION_CARD): ActionKind.MOVE_DAMAGE_SOURCE,
    (SELECT_CARD, CONTEXT_ATTACK_TARGET, OPTION_CARD): ActionKind.ATTACK_EFFECT_TARGET,
    (SELECT_CARD, CONTEXT_MOVE_DAMAGE_TARGET, OPTION_CARD): ActionKind.MOVE_DAMAGE_TARGET,
    (SELECT_CARD, CONTEXT_EVOLUTION_EFFECT_SOURCE, OPTION_CARD): ActionKind.EVOLUTION_EFFECT_SOURCE,
    (SELECT_CARD, CONTEXT_EVOLUTION_EFFECT_CARD, OPTION_CARD): ActionKind.EVOLUTION_EFFECT_CARD,
    (SELECT_CARD, CONTEXT_ATTACH_EFFECT_TARGET, OPTION_CARD): ActionKind.ATTACH_EFFECT_TARGET,
    (SELECT_CARD, CONTEXT_ATTACH_EFFECT_SOURCE, OPTION_CARD): ActionKind.ATTACH_EFFECT_SOURCE,
    (SELECT_CARD, CONTEXT_INSPECT_PRIZE, OPTION_CARD): ActionKind.INSPECT_PRIZE,
    (SELECT_ENERGY, None, OPTION_ENERGY): ActionKind.SELECT_ENERGY,
    (SELECT_DISCARD_ENERGY, CONTEXT_DISCARD_ENERGY, OPTION_DISCARD_ENERGY): ActionKind.DISCARD_ENERGY,
    (SELECT_DISCARD_ENERGY, CONTEXT_RETURN_ENERGY_TO_HAND, OPTION_DISCARD_ENERGY): ActionKind.RETURN_ENERGY_TO_HAND,
    (SELECT_DISCARD_ENERGY, CONTEXT_MOVE_ENERGY_TARGET, OPTION_DISCARD_ENERGY): ActionKind.MOVE_ENERGY_EFFECT,
    (SELECT_ATTACK, CONTEXT_DISABLE_ATTACK, OPTION_ATTACK): ActionKind.CHOOSE_ATTACK_TO_DISABLE,
    (SELECT_EFFECT_ACTION, CONTEXT_RARE_CANDY_EVOLVE, OPTION_EVOLVE): ActionKind.EFFECT_EVOLVE,
    (SELECT_NUMBER, CONTEXT_MULLIGAN_DRAW_COUNT, OPTION_RAW_NUMBER): ActionKind.NUMBER_CHOICE,
    (SELECT_MAIN, CONTEXT_MAIN, OPTION_PLAY_FOSSIL): ActionKind.PLAY_FOSSIL_AS_POKEMON,
    (SELECT_YES_NO, CONTEXT_MULLIGAN_CHOICE, OPTION_YES): ActionKind.YES,
    (SELECT_YES_NO, CONTEXT_MULLIGAN_CHOICE, OPTION_NO): ActionKind.NO,
    (SELECT_YES_NO, CONTEXT_OPTIONAL_ABILITY, OPTION_YES): ActionKind.YES,
    (SELECT_YES_NO, CONTEXT_OPTIONAL_ABILITY, OPTION_NO): ActionKind.NO,
    (SELECT_YES_NO, CONTEXT_TOP_DECK_ORDER_CHOICE, OPTION_YES): ActionKind.YES,
    (SELECT_YES_NO, CONTEXT_TOP_DECK_ORDER_CHOICE, OPTION_NO): ActionKind.NO,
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
