from __future__ import annotations

import csv
import hashlib
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path

import pokemon_tcg_ai.card_db as card_db_module
import pokemon_tcg_ai.models as models
from pokemon_tcg_ai.cabt_identity import (
    DEFAULT_CABT_IDENTITY_PATH,
    cabt_identity_fingerprint,
    load_cabt_identity,
)
from pokemon_tcg_ai.card_db import (
    CardDatabaseMergeError,
    build_card_definition_index,
    build_evolution_graph,
    load_card_db_with_audit,
)
from pokemon_tcg_ai.models import (
    CardDefinition,
    CardKind,
    CardTrait,
    ComponentKind,
    EnergyKind,
    EnergyType,
    OwnerGroup,
    PokemonStage,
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

    def _identity_variant(self, mutate) -> Path:
        document = json.loads(
            DEFAULT_CABT_IDENTITY_PATH.read_text(encoding="utf-8")
        )
        mutate(document)
        document["identity_fingerprint"] = cabt_identity_fingerprint(
            document["card_attacks"],
            document["trait_card_ids"],
            document["energy_kind_card_ids"],
            document["owner_group_card_ids"],
        )
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        path = Path(directory.name) / "identity.json"
        path.write_text(json.dumps(document), encoding="utf-8")
        return path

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
                "1cc53cb53f5c88947cae881ea7992ff5"
                "111b395e7c25ffa7e9a50861845f2e99"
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

    def test_unknown_printed_attack_energy_token_is_rejected(self) -> None:
        with self.assertRaisesRegex(
            ValueError,
            "unknown printed attack energy token",
        ):
            card_db_module._cost_types("{NOT_AN_ENERGY}")

    def test_missing_printed_attack_row_is_a_strict_merge_error(
        self,
    ) -> None:
        with CARD_DATA.open(newline="", encoding="utf-8-sig") as handle:
            reader = csv.DictReader(handle)
            fieldnames = reader.fieldnames
            assert fieldnames is not None
            rows = list(reader)
        changed = False
        for row in rows:
            if (
                row["Card ID"] == "24"
                and row["Move Name"] == "Wicked Impact"
            ):
                row["Move Name"] = "n/a"
                row["Effect Explanation"] = "n/a"
                row["Cost"] = "n/a"
                row["Damage"] = "n/a"
                changed = True
                break
        self.assertTrue(changed, "expected card 24 attack fixture was absent")

        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "missing-attack.csv"
            with path.open(
                "w",
                newline="",
                encoding="utf-8-sig",
            ) as handle:
                writer = csv.DictWriter(handle, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
            _, audit = load_card_db_with_audit(path, strict=False)
            self.assertIn(
                "attack_count_mismatch",
                {issue.code for issue in audit.issues},
            )
            with self.assertRaises(CardDatabaseMergeError):
                load_card_db_with_audit(path)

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

        definition = CardDefinition(
            card_id=999999,
            name="Substring regression",
            stage_label="Basic Pokémon",
            rule="This text says except, extra, and explosive.",
            category="n/a",
            previous_stage="",
            hp=10,
            card_type="C",
            weakness="",
            resistance="",
            retreat=0,
        )
        self.assertFalse(definition.is_ex)
        self.assertEqual(definition.prize_worth, 1)
        self.assertEqual(
            card_db_module._traits("", "Ancient"),
            frozenset({CardTrait.ANCIENT}),
        )
        self.assertEqual(
            card_db_module._traits("", "Future"),
            frozenset({CardTrait.FUTURE}),
        )

    def test_card_definition_rejects_contradictory_classification(self) -> None:
        with self.assertRaisesRegex(ValueError, "card_kind conflicts"):
            CardDefinition(
                card_id=999999,
                name="Impossible Trainer",
                stage_label="Basic Pokémon",
                rule="",
                category="",
                previous_stage="",
                hp=10,
                card_type="G",
                weakness="",
                resistance="",
                retreat=0,
                card_kind=CardKind.TRAINER,
            )
        with self.assertRaisesRegex(
            ValueError,
            "pokemon_stage_value conflicts",
        ):
            CardDefinition(
                card_id=999997,
                name="Impossible Stage",
                stage_label="Basic Pokémon",
                rule="",
                category="",
                previous_stage="",
                hp=10,
                card_type="G",
                weakness="",
                resistance="",
                retreat=0,
                pokemon_stage_value=PokemonStage.STAGE_2,
            )

        definition = CardDefinition(
            card_id=999998,
            name="Canonicalized Pokémon",
            stage_label="Basic Pokémon",
            rule="",
            category="",
            previous_stage="",
            hp=10,
            card_type="G",
            weakness="",
            resistance="",
            retreat=0,
        )
        self.assertEqual(definition.kind, CardKind.POKEMON)
        self.assertTrue(definition.is_basic_pokemon)

    def test_trait_identity_mismatch_is_per_card_and_strict(self) -> None:
        def csv_only(document) -> None:
            document["trait_card_ids"]["ex"].remove(24)

        def engine_only(document) -> None:
            document["trait_card_ids"]["ex"].append(1)
            document["trait_card_ids"]["ex"].sort()

        for label, mutate, card_id, expected_ex in (
            ("csv_only", csv_only, 24, False),
            ("engine_only", engine_only, 1, True),
        ):
            with self.subTest(label=label):
                path = self._identity_variant(mutate)
                cards, audit = load_card_db_with_audit(
                    CARD_DATA,
                    cabt_identity_path=path,
                    strict=False,
                )
                issue = next(
                    issue
                    for issue in audit.issues
                    if issue.code == "trait_identity_mismatch"
                )
                self.assertEqual(issue.path, ("cards", card_id, "traits"))
                self.assertEqual(
                    CardTrait.EX in cards[card_id].traits,
                    expected_ex,
                )
                with self.assertRaises(CardDatabaseMergeError):
                    load_card_db_with_audit(
                        CARD_DATA,
                        cabt_identity_path=path,
                    )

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
                CardTrait.ANCIENT: 14,
                CardTrait.FUTURE: 10,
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
                "e46994350b603ee375563153cbf8b07f"
                "05e077bec4197aef6ce9e1debbbf720a"
            ),
        )

    def test_owner_groups_are_whitelisted_and_engine_reconciled(self) -> None:
        all_counts = Counter(
            card.owner_group for card in self.cards.values()
        )
        pokemon_counts = Counter(
            card.owner_group
            for card in self.cards.values()
            if card.is_pokemon and card.owner_group is not None
        )
        self.assertEqual(all_counts[OwnerGroup.TEAM_ROCKET], 65)
        self.assertEqual(pokemon_counts[OwnerGroup.TEAM_ROCKET], 52)
        self.assertEqual(
            {
                owner_group: pokemon_counts[owner_group]
                for owner_group in OwnerGroup
            },
            {
                OwnerGroup.ARVEN: 6,
                OwnerGroup.CYNTHIA: 8,
                OwnerGroup.ERIKA: 7,
                OwnerGroup.ETHAN: 9,
                OwnerGroup.HOP: 12,
                OwnerGroup.IONO: 6,
                OwnerGroup.LARRY: 8,
                OwnerGroup.LILLIE: 4,
                OwnerGroup.MARNIE: 8,
                OwnerGroup.MISTY: 6,
                OwnerGroup.N: 15,
                OwnerGroup.STEVEN: 7,
                OwnerGroup.TEAM_ROCKET: 52,
            },
        )
        self.assertEqual(
            card_db_module._owner_group("Team Rocket’s Hypnotizer"),
            OwnerGroup.TEAM_ROCKET,
        )
        self.assertEqual(
            card_db_module._owner_group("Nʼs Zoroark ex"),
            OwnerGroup.N,
        )
        self.assertIsNone(card_db_module._owner_group("Boss’s Orders"))
        self.assertIsNone(card_db_module._owner_group("Hero's Cape"))

    def test_owner_group_mismatch_is_reported_and_strict(self) -> None:
        def remove_team_rocket_pokemon(document) -> None:
            document["owner_group_card_ids"]["team_rocket"].remove(24)

        def add_nonprefixed_pokemon(document) -> None:
            document["owner_group_card_ids"]["team_rocket"].append(35)
            document["owner_group_card_ids"]["team_rocket"].sort()

        for label, mutate, card_id in (
            ("csv_only", remove_team_rocket_pokemon, 24),
            ("engine_only", add_nonprefixed_pokemon, 35),
        ):
            with self.subTest(label=label):
                path = self._identity_variant(mutate)
                _, audit = load_card_db_with_audit(
                    CARD_DATA,
                    cabt_identity_path=path,
                    strict=False,
                )
                issue = next(
                    issue
                    for issue in audit.issues
                    if issue.code == "owner_group_identity_mismatch"
                )
                self.assertEqual(
                    issue.path,
                    ("cards", card_id, "owner_group"),
                )
                with self.assertRaises(CardDatabaseMergeError):
                    load_card_db_with_audit(
                        CARD_DATA,
                        cabt_identity_path=path,
                    )

    def test_energy_kinds_are_typed_and_corpus_pinned(self) -> None:
        counts = Counter(card.energy_kind for card in self.cards.values())
        self.assertEqual(
            counts,
            {
                EnergyKind.BASIC: 8,
                EnergyKind.SPECIAL: 12,
                EnergyKind.NOT_ENERGY: 1247,
            },
        )
        for card in self.cards.values():
            with self.subTest(card_id=card.card_id):
                self.assertEqual(
                    card.is_basic_energy,
                    card.energy_kind == EnergyKind.BASIC,
                )
                self.assertEqual(
                    card.is_special_energy,
                    card.energy_kind == EnergyKind.SPECIAL,
                )

    def test_energy_kind_mismatch_is_reported_and_strict(self) -> None:
        def remove_basic_energy(document) -> None:
            document["energy_kind_card_ids"]["basic"].remove(1)

        def add_nonenergy_card(document) -> None:
            document["energy_kind_card_ids"]["special"].append(24)
            document["energy_kind_card_ids"]["special"].sort()

        for label, mutate, card_id, expected_kind in (
            ("csv_only", remove_basic_energy, 1, EnergyKind.BASIC),
            ("engine_only", add_nonenergy_card, 24, EnergyKind.NOT_ENERGY),
        ):
            with self.subTest(label=label):
                path = self._identity_variant(mutate)
                cards, audit = load_card_db_with_audit(
                    CARD_DATA,
                    cabt_identity_path=path,
                    strict=False,
                )
                issue = next(
                    issue
                    for issue in audit.issues
                    if issue.code == "energy_kind_identity_mismatch"
                )
                self.assertEqual(
                    issue.path,
                    ("cards", card_id, "energy_kind"),
                )
                self.assertEqual(cards[card_id].energy_kind, expected_kind)
                with self.assertRaises(CardDatabaseMergeError):
                    load_card_db_with_audit(
                        CARD_DATA,
                        cabt_identity_path=path,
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

    def test_card_definition_index_is_immutable_and_complete(self) -> None:
        index = build_card_definition_index(self.cards)
        self.assertEqual(index.cards, self.cards)
        self.assertEqual(
            len(index.with_trait(CardTrait.EX)),
            121,
        )
        self.assertEqual(
            len(index.owned_by(OwnerGroup.TEAM_ROCKET)),
            65,
        )
        for card in self.cards.values():
            with self.subTest(card_id=card.card_id):
                self.assertIn(card, index.named(card.name))
        with self.assertRaises(TypeError):
            index.cards[999999] = self.cards[1]
        with self.assertRaises(TypeError):
            index.evolution_graph.children_by_parent_name["Bulbasaur"] = ()

    def test_card_definition_index_rejects_key_drift(self) -> None:
        with self.assertRaisesRegex(ValueError, "does not match"):
            build_card_definition_index({999999: self.cards[1]})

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
        self.assertFalse(hasattr(CardDefinition, "all_effect_text"))


if __name__ == "__main__":
    unittest.main()
