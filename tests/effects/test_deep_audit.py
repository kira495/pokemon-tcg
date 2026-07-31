from __future__ import annotations

import unittest

from pokemon_tcg_ai.effects.ir import (
    ActivationSpec,
    Binding,
    ChooseNode,
    Chooser,
    EffectSource,
    EntityKind,
    EntityQuery,
    Literal,
    Operation,
    OperationKind,
    PerformNode,
    SampleRandomNode,
    SemanticEffect,
    SequenceNode,
    TargetSpec,
    TriggerKind,
    ValueType,
)

from tests.effects.support.audit import lint_effect
from tests.effects.support.deep_audit import audit_operation_alignment


class DeepEffectAuditOracleTest(unittest.TestCase):
    def effect(self, text: str, *nodes) -> SemanticEffect:
        body = nodes[0] if len(nodes) == 1 else SequenceNode(tuple(nodes))
        return SemanticEffect(
            EffectSource(1, "Audit Fixture", "attack", "Audit"),
            ActivationSpec(TriggerKind.ATTACK_RESOLUTION),
            body,
            text,
        )

    def perform(
        self,
        kind: OperationKind,
        *,
        target=None,
        amount=None,
        source=None,
        destination=None,
        parameters=(),
    ) -> PerformNode:
        return PerformNode(
            Operation(
                kind,
                target=target,
                amount=amount,
                source=source,
                destination=destination,
                parameters=parameters,
            )
        )

    def test_zone_direction_is_checked_not_just_zone_presence(self) -> None:
        effect = self.effect(
            "Put that card into your hand.",
            self.perform(
                OperationKind.MOVE_CARDS,
                source="self_hand",
                destination="self_discard",
            ),
        )

        codes = {item.code for item in audit_operation_alignment(effect)}

        self.assertIn("deep_action_missing_or_misbound", codes)

    def test_source_action_order_is_checked(self) -> None:
        effect = self.effect(
            "Draw 2 cards. Heal 30 damage from this Pokémon.",
            self.perform(
                OperationKind.HEAL,
                target="source_pokemon",
                amount=Literal(30, ValueType.INT),
            ),
            self.perform(
                OperationKind.DRAW_CARDS,
                target="self_player",
                amount=Literal(2, ValueType.INT),
            ),
        )

        codes = {item.code for item in audit_operation_alignment(effect)}

        self.assertIn("deep_action_order_mismatch", codes)

    def test_repeated_source_actions_require_repeated_operations(self) -> None:
        effect = self.effect(
            "You draw 5 cards, and your opponent draws 2 cards.",
            self.perform(
                OperationKind.DRAW_CARDS,
                target="self_player",
                amount=Literal(5, ValueType.INT),
            ),
        )

        findings = audit_operation_alignment(effect)

        self.assertTrue(
            any(
                item.code == "deep_action_missing_or_misbound"
                and "amount=2" in item.message
                for item in findings
            )
        )

    def test_unused_random_result_is_rejected(self) -> None:
        effect = self.effect(
            "Flip a coin.",
            SampleRandomNode(
                "coin_flips",
                Binding("coin_result", ValueType.STRUCTURED_RESULT),
                (("count", Literal(1, ValueType.INT)),),
            ),
        )

        codes = {item.code for item in lint_effect(effect)}

        self.assertIn("lint_unused_random_result", codes)

    def test_unused_target_choice_is_rejected(self) -> None:
        effect = self.effect(
            "Choose 1 of your Benched Pokémon.",
            ChooseNode(
                Binding("chosen_pokemon", ValueType.POKEMON),
                TargetSpec(
                    Chooser.SELF,
                    1,
                    1,
                    EntityQuery(
                        EntityKind.POKEMON,
                        owner="self",
                        zones=("bench",),
                    ),
                ),
            ),
        )

        codes = {item.code for item in lint_effect(effect)}

        self.assertIn("lint_unused_choice_binding", codes)


if __name__ == "__main__":
    unittest.main()

