"""Stable card tags derived from Kaggle card data."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .card_db import CardInfo, best_damage, effect_contains, has_ability


def card_id_from_raw(raw_card: dict[str, Any] | None) -> int | None:
    if not raw_card:
        return None
    value = raw_card.get("id")
    return int(value) if value is not None else None


def card_info_from_raw(
    cards: dict[int, CardInfo],
    raw_card: dict[str, Any] | None,
) -> CardInfo | None:
    card_id = card_id_from_raw(raw_card)
    return cards.get(card_id) if card_id is not None else None


@dataclass(frozen=True)
class CardTags:
    has_ability: bool = False
    best_damage: int = 0
    is_basic_pokemon: bool = False
    is_supporter: bool = False
    is_trainer: bool = False
    shuffles_hand: bool = False
    evolves: bool = False
    disrupts_opponent: bool = False
    switches_self: bool = False
    searches_deck: bool = False
    searches_pokemon: bool = False
    searches_basic_pokemon: bool = False
    benches_basic_pokemon: bool = False
    draws_cards: bool = False
    refreshes_hand: bool = False
    accelerates_energy: bool = False
    heals: bool = False


def build_card_tags(card: CardInfo | None) -> CardTags:
    if not card:
        return CardTags()

    text = card.all_effect_text
    return CardTags(
        has_ability=has_ability(card),
        best_damage=best_damage(card),
        is_basic_pokemon=card.is_basic_pokemon,
        is_supporter=card.stage == "Supporter",
        is_trainer=card.is_trainer,
        shuffles_hand="shuffle your hand into your deck" in text,
        evolves=effect_contains(card, "evolve", "stage 2", "rare candy"),
        disrupts_opponent=effect_contains(card, "switch in 1 of your opponent", "opponent’s benched"),
        switches_self=effect_contains(card, "switch your active", "switch your active pokémon"),
        searches_deck=effect_contains(card, "search your deck"),
        searches_pokemon="search your deck" in text and "pokémon" in text,
        searches_basic_pokemon="search your deck" in text and "basic pokémon" in text,
        benches_basic_pokemon="basic pokémon" in text and "put them onto your bench" in text,
        draws_cards=effect_contains(card, "draw"),
        refreshes_hand=("shuffle your hand" in text and "draw" in text) or "draw cards until you have" in text,
        accelerates_energy=effect_contains(card, "attach"),
        heals=effect_contains(card, "heal"),
    )
