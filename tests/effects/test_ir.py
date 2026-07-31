from __future__ import annotations

import unittest

from pokemon_tcg_ai.effects.ir import (
    ActivationSpec,
    Binding,
    ChooseNode,
    Chooser,
    ConditionalNode,
    EffectSource,
    EntityKind,
    EntityQuery,
    Literal,
    NoOpNode,
    OpaqueValueExpr,
    Operation,
    OperationKind,
    PerformNode,
    Predicate,
    SampleRandomNode,
    SemanticEffect,
    SequenceNode,
    Severity,
    SourceLocation,
    TargetSpec,
    TriggerKind,
    UsageLimit,
    UsageScope,
    ResetWindow,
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

    def test_validator_rejects_invalid_literal_and_cardinality(self) -> None:
        invalid_literal = SemanticEffect(
            EffectSource(1, "A", "attack", "Broken literal"),
            ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            PerformNode(
                Operation(
                    OperationKind.DRAW_CARDS,
                    amount=Literal(True, ValueType.INT),
                )
            ),
            "Broken literal.",
        )
        invalid_target = SemanticEffect(
            EffectSource(2, "B", "attack", "Broken target"),
            ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            ChooseNode(
                Binding("cards", ValueType.ENTITY_SET),
                TargetSpec(
                    Chooser.SELF,
                    3,
                    1,
                    EntityQuery(EntityKind.CARD),
                ),
            ),
            "Broken target.",
        )
        invalid_usage = SemanticEffect(
            EffectSource(3, "C", "ability", "Broken usage"),
            ActivationSpec(
                TriggerKind.ACTIVATED_DURING_OWN_TURN,
                usage_limit=UsageLimit(
                    -1,
                    ResetWindow.TURN,
                    UsageScope.PLAYER,
                ),
            ),
            NoOpNode("test"),
            "Broken usage.",
        )
        invalid_expression = SemanticEffect(
            EffectSource(4, "D", "attack", "Broken expression"),
            ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            PerformNode(
                Operation(
                    OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    amount=ValueExpr(
                        "multiply",
                        ValueType.INT,
                        (
                            Literal("thirty", ValueType.STRING),
                            Literal(2, ValueType.INT),
                        ),
                    ),
                )
            ),
            "Broken expression.",
        )

        self.assertIn(
            "literal_type_mismatch",
            {issue.code for issue in validate_effect(invalid_literal)},
        )
        self.assertIn(
            "invalid_target_cardinality",
            {issue.code for issue in validate_effect(invalid_target)},
        )
        self.assertIn(
            "invalid_usage_count",
            {issue.code for issue in validate_effect(invalid_usage)},
        )
        self.assertIn(
            "invalid_argument_type",
            {issue.code for issue in validate_effect(invalid_expression)},
        )

    def test_validator_rejects_incompatible_conditional_bindings(self) -> None:
        effect = SemanticEffect(
            EffectSource(1, "A", "attack", "Broken branches"),
            ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            SequenceNode(
                (
                    ConditionalNode(
                        predicate=Predicate(
                            "acting_player_not_first_turn",
                            (),
                        ),
                        then_effect=PerformNode(
                            Operation(OperationKind.DRAW_CARDS),
                            bind=Binding("result", ValueType.INT),
                        ),
                        else_effect=PerformNode(
                            Operation(OperationKind.DRAW_CARDS),
                            bind=Binding("result", ValueType.BOOL),
                        ),
                    ),
                    PerformNode(
                        Operation(
                            OperationKind.DRAW_CARDS,
                            amount=VarRef("result", ValueType.INT),
                        )
                    ),
                )
            ),
            "Broken branches.",
        )

        self.assertIn(
            "branch_binding_type_mismatch",
            {issue.code for issue in validate_effect(effect)},
        )

    def test_validator_rejects_open_enums_and_duplicate_parameters(self) -> None:
        effect = SemanticEffect(
            EffectSource(1, "A", "attack", "Broken vocabulary"),
            ActivationSpec("immediate"),  # type: ignore[arg-type]
            SampleRandomNode(
                "coin_flips",
                Binding("result", ValueType.STRUCTURED_RESULT),
                (
                    ("count", Literal(1, ValueType.INT)),
                    ("count", Literal(2, ValueType.INT)),
                ),
            ),
            "Broken vocabulary.",
        )
        invalid_operation = SemanticEffect(
            EffectSource(2, "B", "attack", "Broken operation"),
            ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            PerformNode(
                Operation("draw_cards"),  # type: ignore[arg-type]
            ),
            "Broken operation.",
        )

        self.assertIn(
            "invalid_enum_member",
            {issue.code for issue in validate_effect(effect)},
        )
        self.assertIn(
            "duplicate_parameter",
            {issue.code for issue in validate_effect(effect)},
        )
        self.assertIn(
            "invalid_enum_member",
            {issue.code for issue in validate_effect(invalid_operation)},
        )


if __name__ == "__main__":
    unittest.main()
