from __future__ import annotations

import hashlib
import json
import unittest
from collections import Counter
from pathlib import Path

import pokemon_tcg_ai.card_db as card_db_module
import pokemon_tcg_ai.models as models
from pokemon_tcg_ai.cabt_identity import load_cabt_identity
from pokemon_tcg_ai.card_db import (
    build_evolution_graph,
    load_card_db_with_audit,
)
from pokemon_tcg_ai.models import (
    CardKind,
    CardTrait,
    ComponentKind,
    EnergyType,
    PrintedDamageKind,
)
from pokemon_tcg_ai.effect_ir import opaque_fragment_count


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"


class CardDatabaseMergeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards, cls.audit = load_card_db_with_audit(CARD_DATA)
        cls.identity = load_cabt_identity()

    def test_entire_corpus_merges_strictly_without_silent_gaps(self) -> None:
        self.assertEqual(self.audit.csv_cards, 1267)
        self.assertEqual(self.audit.identity_cards, 1267)
        self.assertEqual(self.audit.merged_cards, 1267)
        self.assertEqual(self.audit.attacks, 1556)
        self.assertEqual(self.audit.skills, 426)
        self.assertEqual(self.audit.semantic_effects, 1481)
        self.assertEqual(self.audit.errors, ())
        self.assertEqual(
            self.audit.source_catalog_fingerprint,
            (
                "ba5fd92f1f79bca1b132bf55f3ad43df"
                "cdaea13887d4a362ca8ef47ed21a869a"
            ),
        )

    def test_compilation_evidence_is_retained_without_copying_effects(
        self,
    ) -> None:
        effects = []
        for card in self.cards.values():
            effects.extend(card.semantic_effects)
            for skill in card.skills:
                effects.extend(skill.semantic_effects)
            for attack in card.attacks:
                effects.extend(attack.semantic_effects)

        self.assertEqual(len(self.audit.compilation_results), 1481)
        self.assertEqual(len(effects), 1481)
        for effect in effects:
            with self.subTest(effect_id=effect.effect_id):
                result = self.audit.compilation_results[effect.effect_id]
                self.assertIs(result.effect, effect)
                self.assertIsNotNone(effect.quality)
                self.assertEqual(effect.quality.status, result.status)
                self.assertEqual(
                    effect.quality.has_opaque_fragments,
                    (
                        opaque_fragment_count(effect.activation)
                        + opaque_fragment_count(effect.body)
                    )
                    > 0,
                )

    def test_duplicate_compiled_effect_identity_is_rejected(self) -> None:
        compilation_results = {}
        kwargs = {
            "card_id": 1,
            "card_name": "Basic Grass Energy",
            "source_kind": ComponentKind.CARD_RULE,
            "component_name": "Rule",
            "component_index": 0,
            "row": {
                "__row_number": "2",
                "Stage (Pokémon)/Type (Energy and Trainer)": "Basic Energy",
            },
            "canonical_text": "Draw 1 card.",
            "compilation_results": compilation_results,
        }
        card_db_module._semantic_effect(**kwargs)
        with self.assertRaisesRegex(
            ValueError,
            "duplicate compiled effect identity",
        ):
            card_db_module._semantic_effect(**kwargs)

    def test_attack_ownership_and_order_follow_cabt_identity(self) -> None:
        for card_id, card in self.cards.items():
            with self.subTest(card_id=card_id):
                self.assertEqual(
                    tuple(attack.attack_id for attack in card.attacks),
                    self.identity.attack_ids_by_card[card_id],
                )

    def test_printed_multiplier_and_numeric_base_remain_separate(
        self,
    ) -> None:
        attack = self.cards[24].attacks[0]
        self.assertEqual(attack.damage, "30×")
        self.assertEqual(
            attack.printed_damage.kind,
            PrintedDamageKind.MULTIPLIER,
        )
        self.assertEqual(attack.printed_damage.amount, 30)
        self.assertEqual(attack.base_damage, 0)

    def test_koraidon_uses_printed_csv_components(
        self,
    ) -> None:
        attacks = self.cards[979].attacks
        self.assertEqual(
            [attack.name for attack in attacks],
            ["Orichalcum Fang", "Impact Blow"],
        )
        self.assertEqual(
            [attack.attack_id for attack in attacks],
            [1408, 1409],
        )
        self.assertIn("Impact Blow", attacks[1].effect)

    def test_reviewed_overrides_supply_english_effect_text(
        self,
    ) -> None:
        servine = self.cards[480].attacks[0]
        self.assertIn("Flip a coin", servine.effect)
        serperior_skill = self.cards[481].skills[0]
        self.assertIn("20 more damage", serperior_skill.text)

    def test_skills_are_separate_and_use_canonical_component_order(
        self,
    ) -> None:
        venusaur = self.cards[652]
        self.assertEqual(len(venusaur.attacks), 1)
        self.assertEqual(len(venusaur.skills), 1)
        self.assertEqual(
            venusaur.skills[0].kind,
            ComponentKind.ABILITY,
        )
        self.assertTrue(venusaur.has_ability)

        fossil = self.cards[1099]
        self.assertEqual(
            [skill.kind for skill in fossil.skills],
            [ComponentKind.ABILITY, ComponentKind.PLAY_EFFECT],
        )
        self.assertEqual(
            [skill.component_index for skill in fossil.skills],
            [0, 1],
        )
        self.assertEqual(
            [skill.name for skill in fossil.skills],
            ["Primal Root", "Antique Root Fossil"],
        )

    def test_traits_and_card_kinds_follow_canonical_csv(self) -> None:
        mega = self.cards[678]
        self.assertIn(CardTrait.MEGA_EX, mega.traits)
        self.assertTrue(mega.is_ex)
        self.assertEqual(mega.prize_worth, 3)

        fossil = self.cards[1099]
        self.assertEqual(fossil.kind, CardKind.TRAINER)
        self.assertIn(CardTrait.POKEMON_ITEM, fossil.traits)
        self.assertTrue(fossil.can_be_pokemon_in_play)
        self.assertEqual(fossil.energy_type, EnergyType.UNKNOWN)

    def test_trait_classifier_rejects_ex_substrings(self) -> None:
        for rule in ("except", "extra", "explosive"):
            with self.subTest(rule=rule):
                traits = card_db_module._traits(rule, "n/a")
                self.assertNotIn(CardTrait.EX, traits)
                self.assertNotIn(CardTrait.MEGA_EX, traits)

    def test_trait_assignments_are_corpus_pinned(self) -> None:
        counts = Counter(
            trait
            for card in self.cards.values()
            for trait in card.traits
        )
        self.assertEqual(
            counts,
            {
                CardTrait.EX: 121,
                CardTrait.MEGA_EX: 30,
                CardTrait.TERA: 32,
                CardTrait.ACE_SPEC: 29,
                CardTrait.POKEMON_ITEM: 5,
            },
        )
        manifest = {
            str(card_id): sorted(trait.value for trait in card.traits)
            for card_id, card in sorted(self.cards.items())
        }
        fingerprint = hashlib.sha256(
            json.dumps(
                manifest,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
        ).hexdigest()
        self.assertEqual(
            fingerprint,
            (
                "fdc1ae1908c9767ddba7e4111f2a5b94"
                "67b31e0079f0e1f4c2cd10d923fb33b4"
            ),
        )

    def test_named_special_energy_has_canonical_effective_type(
        self,
    ) -> None:
        card = self.cards[15]
        self.assertEqual(card.energy_type, EnergyType.PSYCHIC_DARKNESS)

    def test_blank_pokemon_retreat_means_free_retreat(self) -> None:
        pokemon = [
            card
            for card in self.cards.values()
            if card.kind == CardKind.POKEMON
        ]
        missing = [card.card_id for card in pokemon if card.retreat is None]
        free_retreat = [
            card.card_id for card in pokemon if card.retreat == 0
        ]

        self.assertEqual(missing, [])
        self.assertEqual(len(free_retreat), 35)
        self.assertIn(45, free_retreat)  # Shaymin

        fossil = self.cards[1099]
        self.assertEqual(fossil.kind, CardKind.TRAINER)
        self.assertIsNone(fossil.retreat)

    def test_evolution_graph_uses_canonical_parent_names(self) -> None:
        graph = build_evolution_graph(self.cards)
        child = self.cards[678]
        links = graph.children_for_name(child.evolves_from)
        self.assertIn(child.card_id, {link.child_card_id for link in links})

    def test_unused_legacy_definition_layer_is_gone(self) -> None:
        for name in (
            "EffectDefinition",
            "EffectKind",
            "EffectTiming",
            "PokemonCardDefinition",
            "EnergyCardDefinition",
            "TrainerCardDefinition",
        ):
            self.assertFalse(hasattr(models, name), name)
        for name in (
            "attack_cost_count",
            "best_damage",
            "cheapest_attack_cost",
            "effect_contains",
            "evolution_children",
            "has_ability",
            "load_card_definitions",
            "parse_damage",
        ):
            self.assertFalse(hasattr(card_db_module, name), name)


if __name__ == "__main__":
    unittest.main()
