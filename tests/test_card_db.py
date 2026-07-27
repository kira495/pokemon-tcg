from __future__ import annotations

import unittest
from collections import Counter
from pathlib import Path

import pokemon_tcg_ai.models as models
from pokemon_tcg_ai.card_db import (
    build_evolution_graph,
    load_card_db_with_audit,
)
from pokemon_tcg_ai.engine_catalog import load_engine_catalog
from pokemon_tcg_ai.models import (
    CardKind,
    CardTrait,
    ComponentKind,
    DefinitionSource,
    EnergyType,
    PrintedDamageKind,
)


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"


class CardDatabaseMergeTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards, cls.audit = load_card_db_with_audit(CARD_DATA)
        cls.engine = load_engine_catalog()

    def test_entire_corpus_merges_strictly_without_silent_gaps(self) -> None:
        self.assertEqual(self.audit.csv_cards, 1267)
        self.assertEqual(self.audit.engine_cards, 1267)
        self.assertEqual(self.audit.merged_cards, 1267)
        self.assertEqual(self.audit.attacks, 1556)
        self.assertEqual(self.audit.skills, 426)
        self.assertEqual(self.audit.semantic_effects, 1481)
        self.assertEqual(self.audit.errors, ())
        self.assertEqual(
            Counter(issue.code for issue in self.audit.warnings),
            {
                "dynamic_printed_damage_engine_zero": 110,
                "attack_text_mismatch": 4,
                "attack_name_mismatch": 2,
                "engine_dual_energy_type_flattened": 1,
                "skill_text_mismatch": 1,
            },
        )
        self.assertTrue(
            all(issue.acknowledged for issue in self.audit.warnings)
        )

    def test_attack_ownership_order_and_engine_mechanics_are_exact(self) -> None:
        for card_id, card in self.cards.items():
            with self.subTest(card_id=card_id):
                engine_card = self.engine.cards[card_id]
                self.assertEqual(
                    tuple(attack.attack_id for attack in card.attacks),
                    engine_card.attack_ids,
                )
                for attack in card.attacks:
                    engine_attack = self.engine.attacks[attack.attack_id]
                    self.assertEqual(
                        attack.cost_types,
                        engine_attack.energies,
                    )
                    self.assertEqual(
                        attack.base_damage,
                        engine_attack.damage,
                    )
                    self.assertEqual(
                        attack.mechanics_source,
                        DefinitionSource.ENGINE_CATALOG,
                    )

    def test_printed_multiplier_is_not_destroyed_by_engine_base_damage(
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

    def test_koraidon_catalog_shift_is_explicit_and_non_destructive(
        self,
    ) -> None:
        attacks = self.cards[979].attacks
        self.assertEqual(
            [attack.name for attack in attacks],
            ["Orichalcum Fang", "Impact Blow"],
        )
        self.assertEqual(
            [attack.engine_name for attack in attacks],
            ["Tera", "Orichalcum Fang"],
        )
        self.assertTrue(
            all(
                attack.effect_source
                == DefinitionSource.PRINTED_CSV_OVERRIDE
                for attack in attacks
            )
        )
        self.assertTrue(
            all(attack.effect != attack.engine_effect for attack in attacks)
        )
        self.assertIn("Impact Blow", attacks[1].effect)

    def test_engine_english_text_and_printed_non_english_text_coexist(
        self,
    ) -> None:
        servine = self.cards[480].attacks[0]
        self.assertNotEqual(servine.effect, servine.printed_effect)
        self.assertEqual(
            servine.effect_source,
            DefinitionSource.ENGINE_CATALOG,
        )
        serperior_skill = self.cards[481].skills[0]
        self.assertNotEqual(
            serperior_skill.text,
            serperior_skill.printed_text,
        )

    def test_skills_are_separate_and_use_exact_engine_component_order(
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
            [skill.printed_component_index for skill in fossil.skills],
            [1, 0],
        )
        self.assertEqual(
            [skill.name for skill in fossil.skills],
            [skill.name for skill in self.engine.cards[1099].skills],
        )

    def test_traits_and_card_kinds_follow_engine_semantics(self) -> None:
        mega = self.cards[678]
        self.assertIn(CardTrait.MEGA_EX, mega.traits)
        self.assertTrue(mega.is_ex)
        self.assertEqual(mega.prize_worth, 3)

        fossil = self.cards[1099]
        self.assertEqual(fossil.kind, CardKind.TRAINER)
        self.assertIn(CardTrait.POKEMON_ITEM, fossil.traits)
        self.assertTrue(fossil.can_be_pokemon_in_play)
        self.assertEqual(fossil.energy_type, EnergyType.UNKNOWN)

    def test_lossy_dual_energy_api_value_is_recorded_and_restored(
        self,
    ) -> None:
        card = self.cards[15]
        self.assertEqual(card.energy_type, EnergyType.PSYCHIC_DARKNESS)
        self.assertEqual(
            card.engine_energy_type_value,
            EnergyType.COLORLESS,
        )
        self.assertEqual(
            card.energy_type_source,
            DefinitionSource.ENGINE_SOURCE_OVERRIDE,
        )
        self.assertIn(
            "engine_dual_energy_type_flattened",
            {issue.code for issue in card.catalog_issues},
        )

    def test_evolution_graph_uses_canonical_engine_parent_names(self) -> None:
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


if __name__ == "__main__":
    unittest.main()
