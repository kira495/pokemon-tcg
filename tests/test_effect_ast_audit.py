from __future__ import annotations

import unittest
from pathlib import Path

from pokemon_tcg_ai.effect_ir import (
    ActivationSpec,
    ChooseNode,
    EffectSource,
    Literal,
    Operation,
    OperationKind,
    PerformNode,
    SemanticEffect,
    TriggerKind,
    ValueExpr,
    ValueType,
    VarRef,
    canonical_body_json,
    walk_nodes,
)
from pokemon_tcg_ai.effect_schema import (
    CompilationStatus,
    RawEffectRecord,
    compile_effect,
)
from pokemon_tcg_ai.effect_audit import load_raw_effect_records

from tests.effect_ast_audit import (
    ERROR,
    audit_metamorphic_probes,
    audit_results,
    audit_source_fingerprint,
    audit_template_consistency,
    high_risk_row,
    lint_effect,
    render_high_risk_tsv,
)


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"


class EffectAstAuditFrameworkTest(unittest.TestCase):
    def effect(
        self,
        text: str,
        operation: Operation,
    ) -> SemanticEffect:
        return SemanticEffect(
            source=EffectSource(1, "Audit Example", "attack", "Audit"),
            activation=ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            body=PerformNode(operation),
            raw_text=text,
        )

    def record(self, text: str, card_id: int = 1) -> RawEffectRecord:
        return RawEffectRecord(
            row_number=card_id + 1,
            card_id=card_id,
            card_name="Audit Example",
            source_kind="attack",
            component_name="Audit",
            component_index=0,
            raw_text=text,
        )

    def test_independent_fingerprint_catches_owner_and_zone_reversal(self) -> None:
        wrong = self.effect(
            "This attack does 30 damage to your opponent's Active Pokémon.",
            Operation(
                OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                target="self_active",
                amount=Literal(30, ValueType.INT),
            ),
        )

        codes = {finding.code for finding in audit_source_fingerprint(wrong)}

        self.assertIn("fingerprint_source_scope_opponent_active", codes)

    def test_linter_catches_structurally_invalid_move(self) -> None:
        broken = self.effect(
            "Put a card from your hand into your discard pile.",
            Operation(
                OperationKind.MOVE_CARDS,
                source="self_hand",
                destination=None,
                amount=Literal(1, ValueType.INT),
            ),
        )

        codes = {finding.code for finding in lint_effect(broken)}

        self.assertIn("lint_move_cards_missing_endpoint", codes)

    def test_identical_text_with_different_ast_is_rejected(self) -> None:
        first = compile_effect(self.record("Draw 2 cards.", card_id=1))
        second_effect = self.effect(
            "Draw 2 cards.",
            Operation(
                OperationKind.DRAW_CARDS,
                target="opponent_player",
                amount=Literal(2, ValueType.INT),
            ),
        )
        second = type(first)(
            record=self.record("Draw 2 cards.", card_id=2),
            effect=second_effect,
            extraction=first.extraction,
            status=CompilationStatus.EXACT,
            matched_rules=("deliberately_wrong_fixture",),
            schema_issues=(),
        )

        codes = {finding.code for finding in audit_template_consistency((first, second))}

        self.assertIn("template_identical_text_different_ast", codes)

    def test_high_risk_table_contains_review_columns(self) -> None:
        result = compile_effect(
            self.record(
                "Flip a coin. If heads, your opponent's Active Pokémon is now "
                "Paralyzed."
            )
        )
        row = high_risk_row(result)

        self.assertIsNotNone(row)
        rendered = render_high_risk_tsv((row,))
        self.assertIn("operations", rendered.splitlines()[0])
        self.assertIn("scopes", rendered.splitlines()[0])
        self.assertIn("durations", rendered.splitlines()[0])
        self.assertIn("random", rendered)


class EffectAstCorpusAuditTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        records, _ = load_raw_effect_records(CARD_DATA)
        results = []
        parser_errors = []
        for record in records:
            try:
                results.append(compile_effect(record))
            except Exception as exc:
                parser_errors.append(
                    (
                        record.card_id,
                        record.component_name,
                        type(exc).__name__,
                        str(exc),
                    )
                )
        cls.results = tuple(results)
        cls.parser_errors = tuple(parser_errors)

    def corpus_result(self, card_id: int, component_name: str):
        return next(
            result
            for result in self.results
            if result.record.card_id == card_id
            and result.record.component_name == component_name
        )

    def test_parser_does_not_raise_for_any_effect(self) -> None:
        self.assertEqual(self.parser_errors, ())

    def test_all_exact_asts_pass_independent_fingerprints_and_lints(self) -> None:
        report = audit_results(self.results)
        corpus_errors = tuple(
            finding
            for finding in report.errors
            if not finding.code.startswith("metamorphic_")
        )
        self.assertEqual(
            corpus_errors,
            (),
            report.failure_summary(),
        )

    def test_metamorphic_probe_suite_changes_only_intended_semantics(self) -> None:
        errors = tuple(
            finding
            for finding in audit_metamorphic_probes()
            if finding.severity == ERROR
        )
        self.assertEqual(
            errors,
            (),
            "\n".join(
                f"{item.code}: {item.effect_id}: {item.message}"
                for item in errors
            ),
        )

    def test_number_only_template_variants_keep_the_same_ast_shape(self) -> None:
        errors = tuple(
            finding
            for finding in audit_template_consistency(self.results)
            if finding.severity == ERROR
        )
        self.assertEqual(
            errors,
            (),
            "\n".join(
                f"{item.code}: {item.effect_id}: {item.message}"
                for item in errors
            ),
        )

    def test_every_flagged_high_risk_effect_has_a_review_row(self) -> None:
        rows = tuple(
            row
            for result in self.results
            if (row := high_risk_row(result)) is not None
        )

        self.assertGreater(len(rows), 0)
        self.assertTrue(all(row.effect_id for row in rows))
        self.assertTrue(all(row.risks for row in rows))
        self.assertTrue(all(row.body_sha256 for row in rows))

    def test_inviting_kiss_binds_the_new_benched_pokemon(self) -> None:
        result = self.corpus_result(101, "Inviting Kiss")
        moves = tuple(
            node.operation
            for node in walk_nodes(result.effect.body)
            if isinstance(node, PerformNode)
            and node.operation.kind == OperationKind.MOVE_ATTACHMENT
        )

        self.assertEqual(result.status, CompilationStatus.EXACT)
        self.assertEqual(len(moves), 1)
        self.assertIsInstance(moves[0].destination, VarRef)
        self.assertEqual(moves[0].destination.binding, "new_benched_pokemon")
        self.assertNotIn("previously_referenced", canonical_body_json(result.effect))

    def test_perrin_search_limit_uses_the_returned_card_binding(self) -> None:
        result = self.corpus_result(1183, "Supporter")
        searches = tuple(
            node.operation
            for node in walk_nodes(result.effect.body)
            if isinstance(node, PerformNode)
            and node.operation.kind == OperationKind.LOOK_AT_CARDS
            and isinstance(node.operation.amount, ValueExpr)
            and node.operation.amount.operator == "chosen_count"
        )

        self.assertEqual(result.status, CompilationStatus.EXACT)
        self.assertEqual(len(searches), 1)
        maximum = searches[0].amount.args[1]
        self.assertIsInstance(maximum, ValueExpr)
        self.assertEqual(maximum.operator, "cardinality")
        self.assertIsInstance(maximum.args[0], VarRef)
        self.assertEqual(maximum.args[0].binding, "returned_pokemon_cards")
        self.assertNotIn("previous_effect_count", canonical_body_json(result.effect))

    def test_grand_tree_keeps_one_bound_evolution_target(self) -> None:
        result = self.corpus_result(1249, "Stadium")
        choices = tuple(
            node
            for node in walk_nodes(result.effect.body)
            if isinstance(node, ChooseNode)
            and node.bind.name == "evolution_target"
        )
        evolutions = tuple(
            node.operation
            for node in walk_nodes(result.effect.body)
            if isinstance(node, PerformNode)
            and node.operation.kind == OperationKind.EVOLVE
        )

        self.assertEqual(result.status, CompilationStatus.EXACT)
        self.assertEqual(len(choices), 1)
        self.assertEqual(len(evolutions), 2)
        self.assertTrue(all(isinstance(item.target, VarRef) for item in evolutions))
        self.assertEqual(evolutions[0].target.binding, "evolution_target")
        self.assertEqual(
            evolutions[1].target.binding,
            "stage_one_evolved_pokemon",
        )
        self.assertNotIn("previously_referenced", canonical_body_json(result.effect))


if __name__ == "__main__":
    unittest.main()
