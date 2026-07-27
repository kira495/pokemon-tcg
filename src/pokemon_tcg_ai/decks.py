"""Deck loading and validation helpers."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path

from .models import CardDefinition


def load_deck(path: str | Path) -> list[int]:
    return [int(line) for line in Path(path).read_text().splitlines() if line.strip()]


def write_deck(path: str | Path, deck: list[int]) -> None:
    Path(path).write_text("\n".join(str(card_id) for card_id in deck) + "\n", encoding="utf-8")


def validate_deck(
    deck: Sequence[int],
    cards: Mapping[int, CardDefinition],
) -> list[str]:
    errors: list[str] = []
    if len(deck) != 60:
        errors.append(f"deck has {len(deck)} cards, expected 60")

    missing = sorted({card_id for card_id in deck if card_id not in cards})
    if missing:
        errors.append(f"card ids missing from card database: {missing}")

    counts = Counter(deck)
    for card_id, count in sorted(counts.items()):
        card = cards.get(card_id)
        if card is not None and card.is_basic_energy:
            continue
        if count > 4:
            name = card.name if card is not None else f"card #{card_id}"
            errors.append(f"{name} ({card_id}) has {count} copies; max is 4")

    return errors


def summarize_deck(
    deck: Sequence[int],
    cards: Mapping[int, CardDefinition],
) -> str:
    counts = Counter(deck)
    lines = []
    for card_id, count in sorted(counts.items()):
        card = cards.get(card_id)
        name = card.name if card else f"card #{card_id}"
        stage = card.stage if card else "unknown"
        lines.append(f"{count}x {name} ({card_id}) [{stage}]")
    return "\n".join(lines)
