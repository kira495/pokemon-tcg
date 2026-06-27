"""Agent factories used by local evaluation and submission builders."""

from __future__ import annotations

import random
from typing import Any, Callable

from .card_db import load_card_db
from .decks import load_deck
from .policy import choose_action


def make_random_agent(deck: list[int]) -> Callable[[dict[str, Any]], list[int]]:
    def agent(obs: dict[str, Any]) -> list[int]:
        if not obs.get("select"):
            return deck
        options = obs.get("select", {}).get("option") or []
        max_count = int(obs.get("select", {}).get("maxCount") or 0)
        if not options or max_count <= 0:
            return []
        return random.sample(range(len(options)), min(max_count, len(options)))

    return agent


def make_v1_agent(deck_path: str, card_csv_path: str) -> Callable[[dict[str, Any]], list[int]]:
    """Create the generic v1 policy for a particular deck config."""
    deck = load_deck(deck_path)
    cards = load_card_db(card_csv_path)

    def agent(obs: dict[str, Any]) -> list[int]:
        return choose_action(obs, deck, cards)

    return agent

