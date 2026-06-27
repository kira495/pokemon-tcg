"""Label CABT legal options with reusable strategic meanings.

CABT gives us legal option indices, but the raw option objects are terse. This
module is the translation layer between engine shapes and policy concepts.
"""

from __future__ import annotations

from typing import Any

from .models import ActionInfo, GameSnapshot
from .state import card_from_hand, target_from_option


SELECT_CARD = 1
SELECT_MAIN = 0
SELECT_YES_NO = 9
CONTEXT_SETUP_ACTIVE = 1
CONTEXT_SETUP_BENCH = 2
CONTEXT_CHOOSE_FIRST_PLAYER = 41
OPTION_PLAY = 7
OPTION_ATTACH = 8
OPTION_RETREAT = 12
OPTION_ATTACK = 13
OPTION_END = 14
OPTION_CARD = 3
OPTION_DISCARD_ENERGY = 6
CONTEXT_CHOOSE_PRIZE = 7


def _option_type(option: dict[str, Any]) -> int | str | None:
    return option.get("type")


def label_actions(obs: dict[str, Any], snapshot: GameSnapshot | None) -> list[ActionInfo]:
    select = obs.get("select") or {}
    options = select.get("option") or []
    select_type = select.get("type")
    context = select.get("context")
    labelled: list[ActionInfo] = []

    for index, option in enumerate(options):
        label = "unknown"
        card = None
        target = None
        option_type = _option_type(option)

        if select_type == SELECT_CARD and context == CONTEXT_SETUP_ACTIVE:
            label = "promote_active"
            if snapshot:
                card = card_from_hand(snapshot, int(option.get("index") or 0))
        elif select_type == SELECT_CARD and context == CONTEXT_SETUP_BENCH:
            label = "bench_basic"
            if snapshot:
                card = card_from_hand(snapshot, int(option.get("index") or 0))
        elif select_type == SELECT_CARD and context == CONTEXT_CHOOSE_PRIZE:
            label = "choose_prize"
        elif select_type == SELECT_YES_NO and context == CONTEXT_CHOOSE_FIRST_PLAYER:
            label = "choose_turn_order"
        elif select_type == SELECT_CARD and option_type == OPTION_CARD:
            player_index = option.get("playerIndex")
            area = option.get("area")
            index = int(option.get("index") or 0)
            if snapshot and player_index == snapshot.us.index and area == 5:
                label = "choose_new_active"
                if 0 <= index < len(snapshot.us.bench):
                    target = snapshot.us.bench[index]
            elif snapshot and player_index == snapshot.opponent.index and area == 5:
                label = "select_opponent_bench"
                if 0 <= index < len(snapshot.opponent.bench):
                    target = snapshot.opponent.bench[index]
            else:
                label = "select_card"
            if snapshot and area == 2 and player_index == snapshot.us.index:
                card = card_from_hand(snapshot, index)
        elif select_type == SELECT_MAIN and option_type == OPTION_ATTACH:
            label = "attach_energy"
            if snapshot:
                card = card_from_hand(snapshot, int(option.get("index") or 0))
                target = target_from_option(snapshot, option)
        elif select_type == SELECT_MAIN and option_type == OPTION_PLAY:
            label = "play_card"
            if snapshot:
                card = card_from_hand(snapshot, int(option.get("index") or 0))
        elif select_type == SELECT_MAIN and option_type == OPTION_RETREAT:
            label = "retreat"
        elif select_type == SELECT_MAIN and option_type == OPTION_ATTACK:
            label = "attack"
        elif select_type == SELECT_MAIN and option_type == OPTION_END:
            label = "end_turn"
        elif option_type == OPTION_DISCARD_ENERGY:
            label = "discard_energy"

        labelled.append(ActionInfo(index=index, label=label, raw=option, card=card, target=target))

    return labelled
