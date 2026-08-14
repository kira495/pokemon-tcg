"""Marker-based deck archetype labeling.

Rules adapted from ``notebook_splits/myso1987-ptcg-ai-battle-leaderboard-
deck-meta-by-score-band`` (cell 9), rekeyed onto the local card database so
classification never depends on notebook code.  Order matters: the first
matching rule wins, so compound archetypes precede their components.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from pokemon_tcg_ai.models import CardDefinition

# (archetype, all_of, any_of) — names are matched against CardDefinition
# names with curly apostrophes normalized.
ARCHETYPE_RULES: tuple[tuple[str, tuple[str, ...], tuple[str, ...]], ...] = (
    ("Great Tusk / Crustle", ("Great Tusk", "Crustle"), ()),
    ("Marnie Grimmsnarl", (), ("Marnie's Grimmsnarl ex",)),
    ("Cynthia Garchomp", (), ("Cynthia's Garchomp ex",)),
    ("N's Zoroark", (), ("N's Zoroark ex",)),
    ("Mega Abomasnow", (), ("Mega Abomasnow ex",)),
    ("Mega Froslass", (), ("Mega Froslass ex",)),
    ("Mega Lucario", (), ("Mega Lucario ex",)),
    ("Archaludon", (), ("Archaludon ex",)),
    ("Dragapult", (), ("Dragapult ex",)),
    ("Mega Starmie", (), ("Mega Starmie ex",)),
    ("Mega Gardevoir", (), ("Mega Gardevoir ex",)),
    ("Alakazam", (), ("Alakazam ex", "Alakazam")),
    ("Iono Bellibolt", (), ("Iono's Bellibolt ex",)),
    ("Festival Lead", (), ("Dipplin",)),
    ("Hop Trevenant", (), ("Hop's Trevenant",)),
    ("Hop Snorlax", (), ("Hop's Snorlax",)),
    ("Mega Kangaskhan", (), ("Mega Kangaskhan ex",)),
    ("Chandelure", (), ("Chandelure ex", "Chandelure")),
    ("Mega Greninja", (), ("Mega Greninja ex",)),
    ("Mega Clefable", (), ("Mega Clefable ex",)),
    ("Team Rocket Mewtwo", (), ("Team Rocket's Mewtwo ex",)),
    ("Comfey", (), ("Comfey",)),
    ("Crustle Wall", (), ("Crustle",)),
    ("Starmie", (), ("Starmie ex", "Starmie")),
)

UNKNOWN_ARCHETYPE = "Other / Unknown"


def _normalize_name(name: str) -> str:
    return name.replace("’", "'").strip()


def classify_archetype(
    deck: Sequence[int] | None,
    cards: Mapping[int, CardDefinition],
) -> str:
    """Label one 60-card list; unknown ids degrade to name-less cards."""

    if not deck:
        return UNKNOWN_ARCHETYPE
    names = {
        _normalize_name(cards[card_id].name)
        for card_id in deck
        if card_id in cards
    }
    for archetype, all_of, any_of in ARCHETYPE_RULES:
        if all_of and not all(
            _normalize_name(marker) in names for marker in all_of
        ):
            continue
        if any_of and not any(
            _normalize_name(marker) in names for marker in any_of
        ):
            continue
        if all_of or any_of:
            return archetype
    return UNKNOWN_ARCHETYPE


__all__ = ["ARCHETYPE_RULES", "UNKNOWN_ARCHETYPE", "classify_archetype"]
