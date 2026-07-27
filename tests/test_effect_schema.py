from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path
from unittest.mock import patch

import pokemon_tcg_ai.card_db as card_db_module
import pokemon_tcg_ai.effect_schema as effect_schema_module
from pokemon_tcg_ai.effect_audit import audit_effect_corpus
from pokemon_tcg_ai.effect_ir import (
    EffectQuality,
    InstallRuleNode,
    OperationKind,
    OptionalNode,
    PerformNode,
    SampleRandomNode,
    SequenceNode,
    TemporalWindow,
    canonical_semantics_json,
    opaque_node_count,
    to_data,
    walk_nodes,
)
from pokemon_tcg_ai.effect_schema import (
    CompilationStatus,
    RawEffectRecord,
    compile_effect,
)
from pokemon_tcg_ai.effect_source import source_semantic_families
from pokemon_tcg_ai.card_db import load_card_db


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"
DECKS = ROOT / "configs" / "decks"


class EffectCompilerTest(unittest.TestCase):
    def record(self, text: str) -> RawEffectRecord:
        return RawEffectRecord(
            row_number=1,
            card_id=1,
            card_name="Example",
            source_kind="attack",
            component_name="Example Attack",
            component_index=0,
            raw_text=text,
        )

    def test_coin_damage_template_builds_random_binding_and_damage(self) -> None:
        result = compile_effect(
            self.record("Flip 4 coins. This attack does 30 damage for each heads.")
        )

        self.assertEqual(result.status, CompilationStatus.EXACT)
        self.assertIsInstance(result.effect.body, SequenceNode)
        self.assertTrue(
            any(isinstance(node, SampleRandomNode) for node in walk_nodes(result.effect.body))
        )
        operations = [
            node.operation.kind
            for node in walk_nodes(result.effect.body)
            if isinstance(node, PerformNode)
        ]
        self.assertIn(OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE, operations)
        self.assertEqual(opaque_node_count(result.effect.body), 0)
        self.assertEqual(
            result.effect.quality.status,
            CompilationStatus.EXACT,
        )
        self.assertFalse(result.effect.quality.has_opaque_fragments)

    def test_unsupported_effect_is_preserved_as_opaque(self) -> None:
        text = "Resolve this card according to Appendix Z."
        result = compile_effect(self.record(text))

        self.assertEqual(result.status, CompilationStatus.OPAQUE)
        self.assertEqual(opaque_node_count(result.effect.body), 1)
        self.assertEqual(result.effect.raw_text, text)
        self.assertTrue(result.extraction.unmatched_spans)
        self.assertEqual(
            result.effect.quality.status,
            CompilationStatus.OPAQUE,
        )
        self.assertTrue(result.effect.quality.has_opaque_fragments)

    def test_unparsed_text_is_never_promoted_to_a_semantic_skeleton(self) -> None:
        result = compile_effect(
            self.record("Resolve this card according to Appendix Z.")
        )

        self.assertEqual(result.status, CompilationStatus.OPAQUE)
        self.assertNotIn("skeleton", {status.value for status in CompilationStatus})
        self.assertFalse(
            any(rule.startswith("source_structural:") for rule in result.matched_rules)
        )

    def test_quality_metadata_is_semantically_neutral(self) -> None:
        result = compile_effect(self.record("Draw 2 cards."))
        alternate = replace(
            result.effect,
            quality=EffectQuality(
                status=CompilationStatus.OPAQUE,
                has_opaque_fragments=True,
            ),
        )

        self.assertEqual(result.effect, alternate)
        self.assertEqual(
            canonical_semantics_json(result.effect),
            canonical_semantics_json(alternate),
        )
        for semantic_part in (
            to_data(result.effect.activation),
            to_data(result.effect.body),
        ):
            self.assertNotIn("quality", semantic_part)

    def test_optional_draw_does_not_collapse_to_mandatory_draw(self) -> None:
        result = compile_effect(self.record("You may draw 3 cards."))

        self.assertEqual(result.status, CompilationStatus.EXACT)
        self.assertIsInstance(result.effect.body, OptionalNode)

    def test_next_turn_attack_lock_uses_your_next_turn_window(self) -> None:
        result = compile_effect(
            self.record("During your next turn, this Pokémon can't use attacks.")
        )

        self.assertEqual(result.status, CompilationStatus.EXACT)
        self.assertIsInstance(result.effect.body, InstallRuleNode)
        self.assertEqual(
            result.effect.body.lifetime.temporal_window,
            TemporalWindow.YOUR_NEXT_TURN,
        )

    def test_source_footprint_keeps_secondary_semantic_families(self) -> None:
        families = source_semantic_families(
            "Attach a Basic Energy card from your hand to 1 of your Benched "
            "Pokémon. If you do, heal all damage from that Pokémon."
        )

        self.assertIn("energy_attachment", families)
        self.assertIn("heal", families)
        self.assertIn("conditional", families)

    def test_bench_damage_is_parsed_as_damage_not_gust(self) -> None:
        result = compile_effect(
            self.record(
                "This attack also does 30 damage to 1 of your opponent's "
                "Benched Pokémon."
            )
        )

        self.assertEqual(result.status, CompilationStatus.EXACT)
        operations = [
            node.operation.kind
            for node in walk_nodes(result.effect.body)
            if isinstance(node, PerformNode)
        ]
        # Supplementary "also does" damage resolves as effect damage.
        self.assertIn(OperationKind.DEAL_EFFECT_DAMAGE, operations)
        self.assertNotIn(OperationKind.SWITCH, operations)

    def test_tera_rule_is_not_loaded_as_an_attack(self) -> None:
        cards = load_card_db(CARD_DATA)
        card = cards[30]

        self.assertFalse(any(attack.name == "[Tera]" for attack in card.attacks))
        self.assertTrue(
            any(
                effect.source.component_kind == "tera_rule"
                for effect in card.semantic_effects
            )
        )

    def test_full_corpus_audit_accounts_for_every_effect_row(self) -> None:
        with (
            patch.object(
                card_db_module,
                "compile_effect",
                wraps=card_db_module.compile_effect,
            ) as database_compiler,
            patch.object(
                effect_schema_module,
                "compile_effect",
                wraps=effect_schema_module.compile_effect,
            ) as audit_compiler,
        ):
            report = audit_effect_corpus(CARD_DATA, deck_paths=(DECKS,))
        self.assertEqual(database_compiler.call_count, 1481)
        self.assertEqual(audit_compiler.call_count, 0)
        inventory = report["inventory"]
        statuses = report["coverage"]["status_counts"]

        self.assertEqual(
            sum(statuses.values()),
            inventory["effect_text_rows_total"],
        )
        self.assertEqual(report["duplicates"]["conflicting_duplicate_text_groups"], 0)
        self.assertEqual(report["duplicates"]["duplicate_effect_id_groups"], 0)
        self.assertEqual(report["coverage"]["suspicious_exact_effects"], 0)
        self.assertEqual(statuses.get("schema_error", 0), 0)
        self.assertEqual(
            sum(report["coverage"]["gap_reason_counts"].values()),
            report["coverage"]["effects_not_exact"],
        )
        self.assertNotIn("historical_legacy_comparison", report)
        self.assertEqual(
            report["coverage"]["exact_effects"]
            + report["coverage"]["partial_effects"]
            + report["coverage"]["fully_opaque_effects"]
            + statuses.get("schema_error", 0),
            inventory["effect_text_rows_total"],
        )
        self.assertEqual(
            report["deck_inventory"]["card_ids_missing_from_card_corpus"],
            [],
        )
        self.assertEqual(report["deck_inventory"]["invalid_rows"], [])


if __name__ == "__main__":
    unittest.main()
