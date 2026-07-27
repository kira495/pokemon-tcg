from __future__ import annotations

import unittest
from pathlib import Path

from pokemon_tcg_ai.card_db import (
    build_semantic_effect_catalog,
    load_card_db,
)
from pokemon_tcg_ai.effect_grammar.conditions import _parse_condition
from pokemon_tcg_ai.effect_ir import Literal
from pokemon_tcg_ai.models import (
    CardKind,
    EnergyKind,
    OwnerGroup,
    PokemonStage,
)
from pokemon_tcg_ai.query_vocabulary import (
    QUERY_VOCABULARY,
    QueryTokenScope,
    collect_query_tokens,
)


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"


class QueryVocabularyTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(CARD_DATA)
        cls.effects = build_semantic_effect_catalog(cls.cards)
        cls.tokens = collect_query_tokens(cls.effects)

    def _matching_ids(self, token: str) -> set[int]:
        resolver = QUERY_VOCABULARY[token]
        return {
            card.card_id
            for card in self.cards.values()
            if resolver.matches(card)
        }

    def test_every_compiled_query_token_is_registered(self) -> None:
        self.assertEqual(len(self.tokens), 59)
        self.assertEqual(self.tokens - QUERY_VOCABULARY.keys(), set())
        self.assertNotIn("energy_type:r", self.tokens)
        self.assertNotIn("pokemon_type:N", self.tokens)
        self.assertIn("energy_type:fire", self.tokens)
        self.assertIn("pokemon_type:dragon", self.tokens)

    def test_weakness_and_resistance_namespaces_are_grammar_emittable(
        self,
    ) -> None:
        for namespace in ("weakness", "resistance"):
            with self.subTest(namespace=namespace):
                predicate = _parse_condition(
                    f"this Pokemon has {{F}} {namespace}"
                )
                self.assertIsNotNone(predicate)
                token = predicate.args[1]
                self.assertIsInstance(token, Literal)
                self.assertEqual(token.value, f"{namespace}:fighting")
                self.assertIn(token.value, QUERY_VOCABULARY)

    def test_static_resolvers_execute_and_warranted_domains_are_nonempty(
        self,
    ) -> None:
        for token in sorted(self.tokens):
            entry = QUERY_VOCABULARY[token]
            with self.subTest(token=token):
                if entry.scope == QueryTokenScope.RUNTIME:
                    self.assertIsNone(entry.resolver)
                    with self.assertRaises(TypeError):
                        entry.matches(self.cards[1])
                    continue
                matches = self._matching_ids(token)
                if not entry.historical:
                    self.assertTrue(matches)

    def test_union_wildcard_and_historical_contracts_are_exact(self) -> None:
        all_ids = set(self.cards)
        trainer_ids = {
            card.card_id
            for card in self.cards.values()
            if card.kind == CardKind.TRAINER
        }
        evolution_ids = {
            card.card_id
            for card in self.cards.values()
            if card.pokemon_stage
            in {PokemonStage.STAGE_1, PokemonStage.STAGE_2}
        }
        self.assertEqual(
            self._matching_ids("category:any_card"),
            all_ids,
        )
        self.assertEqual(
            self._matching_ids("category:trainer"),
            trainer_ids,
        )
        self.assertEqual(
            self._matching_ids("stage:evolution"),
            evolution_ids,
        )
        self.assertEqual(
            self._matching_ids("rule_box:any"),
            self._matching_ids("rule_box:ex")
            | self._matching_ids("rule_box:v"),
        )
        self.assertEqual(self._matching_ids("rule_box:v"), set())

    def test_energy_and_owner_resolvers_match_typed_domains(self) -> None:
        self.assertEqual(
            self._matching_ids("energy_class:basic"),
            {
                card.card_id
                for card in self.cards.values()
                if card.energy_kind == EnergyKind.BASIC
            },
        )
        self.assertEqual(
            self._matching_ids("energy_class:special"),
            {
                card.card_id
                for card in self.cards.values()
                if card.energy_kind == EnergyKind.SPECIAL
            },
        )
        team_rocket_ids = self._matching_ids(
            "owner_group:team_rocket"
        )
        self.assertEqual(len(team_rocket_ids), 52)
        self.assertTrue(
            all(self.cards[card_id].is_pokemon for card_id in team_rocket_ids)
        )
        printed_non_pokemon = (
            {
                card.card_id
                for card in self.cards.values()
                if card.owner_group == OwnerGroup.TEAM_ROCKET
            }
            - team_rocket_ids
        )
        self.assertEqual(len(printed_non_pokemon), 13)
        self.assertEqual(
            printed_non_pokemon,
            {
                card.card_id
                for card in self.cards.values()
                if (
                    not card.is_pokemon
                    and card.owner_group == OwnerGroup.TEAM_ROCKET
                )
            },
        )

    def test_derived_trait_resolvers_have_pinned_domains(self) -> None:
        self.assertEqual(len(self._matching_ids("trait:tera")), 32)
        self.assertEqual(
            len(self._matching_ids("trait:mega_evolution")),
            30,
        )
        self.assertEqual(len(self._matching_ids("trait:ancient")), 14)
        self.assertEqual(len(self._matching_ids("trait:future")), 10)
        self.assertEqual(len(self._matching_ids("has_attack:round")), 4)


if __name__ == "__main__":
    unittest.main()
