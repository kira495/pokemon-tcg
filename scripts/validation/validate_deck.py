from __future__ import annotations

import argparse
from pathlib import Path

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck, summarize_deck, validate_deck


def main() -> None:
    parser = argparse.ArgumentParser(description="Validate a 60-card CABT deck file.")
    parser.add_argument("deck", type=Path)
    parser.add_argument("--cards", type=Path, default=Path("data/EN_Card_Data.csv"))
    args = parser.parse_args()

    cards = load_card_db(args.cards)
    deck = load_deck(args.deck)
    errors = validate_deck(deck, cards)
    print(summarize_deck(deck, cards))
    if errors:
        print("\nErrors:")
        for error in errors:
            print(f"- {error}")
        raise SystemExit(1)
    print("\nDeck is valid.")


if __name__ == "__main__":
    main()
