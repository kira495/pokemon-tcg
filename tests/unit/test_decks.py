from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.decks import (
    load_deck,
    summarize_deck,
    validate_deck,
    write_deck,
)
from pokemon_tcg_ai.models import CardDefinition


class DeckValidationTest(unittest.TestCase):
    @staticmethod
    def _card(
        card_id: int,
        name: str,
        stage_label: str = "Basic Pokémon",
    ) -> CardDefinition:
        return CardDefinition(
            card_id=card_id,
            name=name,
            stage_label=stage_label,
            rule="",
            category="",
            previous_stage="",
            hp=None if "Energy" in stage_label else 60,
            card_type="G",
            weakness="",
            resistance="",
            retreat=None if "Energy" in stage_label else 1,
        )

    def test_basic_energy_exemption_comes_from_card_definition(self) -> None:
        basic_energy = self._card(
            999999,
            "Future Basic Energy",
            "Basic Energy",
        )

        errors = validate_deck(
            [basic_energy.card_id] * 5,
            {basic_energy.card_id: basic_energy},
        )

        self.assertEqual(errors, ["deck has 5 cards, expected 60"])

    def test_load_and_write_round_trip_preserves_order_and_duplicates(
        self,
    ) -> None:
        deck = [4, 2, 4, 1]
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deck.csv"
            write_deck(path, deck)
            self.assertEqual(load_deck(path), deck)
            self.assertEqual(path.read_text(encoding="utf-8"), "4\n2\n4\n1\n")

    def test_load_ignores_blank_lines_and_rejects_non_integer_rows(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "deck.csv"
            path.write_text("1\n\n 2 \n", encoding="utf-8")
            self.assertEqual(load_deck(path), [1, 2])
            path.write_text("1\nnot-a-card\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                load_deck(path)

    def test_valid_sixty_card_deck_accepts_unlimited_basic_energy(
        self,
    ) -> None:
        energy = self._card(1, "Basic Grass Energy", "Basic Energy")
        pokemon = self._card(24, "Team Rocket's Mewtwo ex")
        cards = {energy.card_id: energy, pokemon.card_id: pokemon}

        self.assertEqual(
            validate_deck([energy.card_id] * 56 + [pokemon.card_id] * 4, cards),
            [],
        )

    def test_copy_limit_and_unknown_ids_are_both_reported(self) -> None:
        energy = self._card(1, "Basic Grass Energy", "Basic Energy")
        pokemon = self._card(24, "Team Rocket's Mewtwo ex")
        cards = {energy.card_id: energy, pokemon.card_id: pokemon}
        deck = [energy.card_id] * 49 + [pokemon.card_id] * 5 + [999999] * 6

        self.assertEqual(
            validate_deck(deck, cards),
            [
                "card ids missing from card database: [999999]",
                "Team Rocket's Mewtwo ex (24) has 5 copies; max is 4",
                "card #999999 (999999) has 6 copies; max is 4",
            ],
        )

    def test_summary_is_sorted_and_retains_unknown_cards(self) -> None:
        pokemon = self._card(24, "Team Rocket's Mewtwo ex")
        summary = summarize_deck(
            [999999, 24, 24],
            {pokemon.card_id: pokemon},
        )

        self.assertEqual(
            summary.splitlines(),
            [
                "2x Team Rocket's Mewtwo ex (24) [Basic Pokémon]",
                "1x card #999999 (999999) [unknown]",
            ],
        )


if __name__ == "__main__":
    unittest.main()
