"""Turn raw action labels into policy-friendly action intents."""

from __future__ import annotations

from dataclasses import dataclass

from .card_db import CardInfo
from .card_tags import CardTags, build_card_tags, card_info_from_raw
from .models import ActionInfo


FORCED_LABELS = {
    "choose_prize",
    "discard_energy",
    "choose_new_active",
    "select_card",
    "select_opponent_bench",
    "choose_turn_order",
}


@dataclass(frozen=True)
class ActionIntent:
    action: ActionInfo
    kind: str
    card: CardInfo | None
    tags: CardTags
    terminal: bool = False
    forced: bool = False
    fills_bench: bool = False
    consumes_supporter: bool = False
    shuffles_hand: bool = False
    develops_board: bool = False
    disrupts_opponent: bool = False


def classify_action(action: ActionInfo, cards: dict[int, CardInfo]) -> ActionIntent:
    card = card_info_from_raw(cards, action.card)
    if card is None and action.target is not None:
        card = cards.get(action.target.card_id)
    tags = build_card_tags(card)
    kind = action.label

    if action.label == "play_card" and tags.is_basic_pokemon:
        kind = "play_basic"
    elif action.label == "play_card" and tags.is_trainer:
        kind = "play_trainer"

    forced = action.label in FORCED_LABELS
    terminal = action.label in {"attack", "end_turn"}
    fills_bench = action.label == "bench_basic" or kind == "play_basic"
    consumes_supporter = tags.is_supporter
    shuffles_hand = tags.is_supporter and tags.shuffles_hand
    develops_board = action.label in {"promote_active", "attach_energy", "bench_basic"} or kind in {
        "play_basic",
        "play_trainer",
    }
    disrupts_opponent = action.label == "select_opponent_bench" or tags.disrupts_opponent

    return ActionIntent(
        action=action,
        kind=kind,
        card=card,
        tags=tags,
        terminal=terminal,
        forced=forced,
        fills_bench=fills_bench,
        consumes_supporter=consumes_supporter,
        shuffles_hand=shuffles_hand,
        develops_board=develops_board,
        disrupts_opponent=disrupts_opponent,
    )


def classify_actions(actions: list[ActionInfo], cards: dict[int, CardInfo]) -> list[ActionIntent]:
    return [classify_action(action, cards) for action in actions]
