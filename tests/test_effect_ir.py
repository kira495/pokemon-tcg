from __future__ import annotations

import unittest

from pokemon_tcg_ai.effect_ir import (
    ActivationSpec,
    Binding,
    EffectSource,
    Literal,
    NoOpNode,
    OpaqueValueExpr,
    Operation,
    OperationKind,
    PerformNode,
    SampleRandomNode,
    SemanticEffect,
    SequenceNode,
    Severity,
    SourceLocation,
    TriggerKind,
    ValueExpr,
    ValueType,
    VarRef,
    canonical_body_json,
    opaque_fragment_count,
    validate_effect,
)


class EffectIRTest(unittest.TestCase):
    def test_prior_node_binding_is_visible_to_later_sequence_node(self) -> None:
        effect = SemanticEffect(
            source=EffectSource(1, "Example", "attack", "Coin Attack"),
            activation=ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            body=SequenceNode(
                (
                    SampleRandomNode(
                        "coin_flips",
                        Binding("flips", ValueType.STRUCTURED_RESULT),
                        (("count", Literal(2, ValueType.INT)),),
                    ),
                    PerformNode(
                        Operation(
                            OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                            target="opponent_active",
                            amount=ValueExpr(
                                "multiply",
                                ValueType.INT,
                                (
                                    Literal(30, ValueType.INT),
                                    VarRef(
                                        "flips",
                                        ValueType.STRUCTURED_RESULT,
                                        "heads",
                                    ),
                                ),
                            ),
                        )
                    ),
                )
            ),
            raw_text="Flip 2 coins. This attack does 30 damage for each heads.",
        )

        errors = [issue for issue in validate_effect(effect) if issue.severity == Severity.ERROR]
        self.assertEqual(errors, [])

    def test_unbound_variable_is_an_error(self) -> None:
        effect = SemanticEffect(
            source=EffectSource(1, "Example", "attack", "Broken"),
            activation=ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            body=PerformNode(
                Operation(
                    OperationKind.DRAW_CARDS,
                    target="self_player",
                    amount=VarRef("missing", ValueType.INT),
                )
            ),
            raw_text="Draw that many cards.",
        )

        issues = validate_effect(effect)
        self.assertIn("unbound_variable", {issue.code for issue in issues})

    def test_canonical_body_excludes_source_identity_and_raw_text(self) -> None:
        body = PerformNode(
            Operation(
                OperationKind.DRAW_CARDS,
                target="self_player",
                amount=Literal(3, ValueType.INT),
            )
        )
        first = SemanticEffect(
            EffectSource(1, "A", "Item", "Draw"),
            ActivationSpec(TriggerKind.IMMEDIATE),
            body,
            "Draw 3 cards.",
        )
        second = SemanticEffect(
            EffectSource(2, "B", "Item", "Draw"),
            ActivationSpec(TriggerKind.IMMEDIATE),
            body,
            "You draw three cards.",
        )

        self.assertEqual(canonical_body_json(first), canonical_body_json(second))

    def test_no_op_is_valid_and_opaque_fields_are_counted(self) -> None:
        no_op = SemanticEffect(
            EffectSource(1, "A", "attack", "Coin Failure"),
            ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            NoOpNode("coin branch does nothing"),
            "If tails, this attack does nothing.",
        )
        unresolved = SemanticEffect(
            EffectSource(2, "B", "attack", "Unresolved Damage"),
            ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            PerformNode(
                Operation(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target="opponent_active",
                    amount=OpaqueValueExpr(
                        "damage described by source",
                        SourceLocation("effect_text", 0, 26),
                        ValueType.INT,
                    ),
                )
            ),
            "This attack does some damage.",
        )

        self.assertEqual(validate_effect(no_op), ())
        self.assertEqual(opaque_fragment_count(unresolved), 1)


if __name__ == "__main__":
    unittest.main()
