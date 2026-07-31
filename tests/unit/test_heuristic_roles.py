from __future__ import annotations

import unittest
from dataclasses import replace

from pokemon_tcg_ai.component_identity import (
    ComponentKind,
    ComponentReference,
)
from pokemon_tcg_ai.effects.ir import (
    ActivationSpec,
    EffectSource,
    Operation,
    OperationKind,
    PerformNode,
    SemanticEffect,
    TriggerKind,
)
from pokemon_tcg_ai.effects.schema import RawEffectRecord, compile_effect
from pokemon_tcg_ai.heuristics import (
    MECHANIC_ONTOLOGY_VERSION,
    MechanicRole,
    MechanicRoleEvidence,
    RolePolarity,
    SemanticSupport,
    extract_effect_roles,
)


def _compile(text: str) -> SemanticEffect:
    return compile_effect(
        RawEffectRecord(
            row_number=1,
            card_id=1,
            card_name="Example",
            source_kind="ability",
            component_name="Example Ability",
            component_index=0,
            raw_text=text,
        )
    ).effect


class MechanicRoleExtractionTest(unittest.TestCase):
    def test_role_evidence_requires_a_nonempty_ontology_version(self) -> None:
        with self.assertRaisesRegex(ValueError, "ontology_version"):
            MechanicRoleEvidence(
                role=MechanicRole.DRAW,
                source_component=ComponentReference(
                    card_id=1,
                    kind=ComponentKind.ABILITY,
                    component_index=0,
                ),
                effect_ids=("card:1:ability:0",),
                semantic_status=SemanticSupport.EXACT,
                confidence=1.0,
                polarity=RolePolarity.BENEFICIAL,
                ontology_version="",
            )

    def test_exact_ir_extracts_general_draw_tutor_and_gust_roles(self) -> None:
        draw = extract_effect_roles(_compile("Draw 3 cards."))
        tutor = extract_effect_roles(
            _compile(
                "Search your deck for up to 2 cards and put them into your "
                "hand. Then, shuffle your deck."
            )
        )
        gust = extract_effect_roles(
            _compile(
                "Switch in 1 of your opponent’s Benched Pokémon to the "
                "Active Spot."
            )
        )

        self.assertEqual({item.role for item in draw}, {MechanicRole.DRAW})
        self.assertIn(MechanicRole.TUTOR, {item.role for item in tutor})
        self.assertEqual(
            next(item for item in gust if item.role == MechanicRole.GUST).polarity,
            RolePolarity.OPPONENT_PRESSURE,
        )
        self.assertTrue(
            all(
                item.ontology_version == MECHANIC_ONTOLOGY_VERSION
                for item in (*draw, *tutor, *gust)
            )
        )

    def test_opponent_facing_pressure_roles_are_not_self_costs(self) -> None:
        hand_discard = extract_effect_roles(
            _compile("Discard a random card from your opponent’s hand.")
        )
        reveal = extract_effect_roles(
            _compile("Your opponent reveals their hand.")
        )
        scaling = extract_effect_roles(
            compile_effect(
                RawEffectRecord(
                    row_number=1,
                    card_id=1,
                    card_name="Example",
                    source_kind="attack",
                    component_name="Example Attack",
                    component_index=0,
                    raw_text=(
                        "This attack does 30 damage for each Energy attached "
                        "to your opponent’s Active Pokémon."
                    ),
                )
            ).effect
        )

        discard_evidence = next(
            item
            for item in hand_discard
            if item.role == MechanicRole.DISCARD_EFFECT
        )
        self.assertEqual(
            discard_evidence.polarity, RolePolarity.OPPONENT_PRESSURE
        )
        reveal_evidence = next(
            item
            for item in reveal
            if item.role == MechanicRole.LOOK_OR_REORDER
        )
        self.assertEqual(
            reveal_evidence.polarity, RolePolarity.OPPONENT_PRESSURE
        )
        scaling_polarities = {
            item.polarity
            for item in scaling
            if item.role == MechanicRole.ATTACK_SCALING
        }
        self.assertEqual(
            scaling_polarities, {RolePolarity.OPPONENT_PRESSURE}
        )

    def test_damage_amplification_is_not_damage_prevention(self) -> None:
        amplification = extract_effect_roles(
            _compile(
                "During your next turn, the Defending Pokémon takes 50 more "
                "damage from attacks (after applying Weakness and "
                "Resistance)."
            )
        )
        reduction = extract_effect_roles(
            _compile(
                "During your opponent’s next turn, this Pokémon takes 30 "
                "less damage from attacks (after applying Weakness and "
                "Resistance)."
            )
        )

        self.assertIn(
            MechanicRole.DAMAGE_MODIFICATION,
            {item.role for item in amplification},
        )
        self.assertNotIn(
            MechanicRole.DAMAGE_PREVENTION,
            {item.role for item in amplification},
        )
        self.assertIn(
            MechanicRole.DAMAGE_PREVENTION,
            {item.role for item in reduction},
        )

    def test_cost_direction_distinguishes_support_from_denial(self) -> None:
        denial = extract_effect_roles(
            _compile(
                "During your opponent’s next turn, attacks used by the "
                "Defending Pokémon cost {C} more, and its Retreat Cost is "
                "{C} more."
            )
        )
        retreat_support = extract_effect_roles(
            _compile(
                "The Retreat Cost of the Pokémon this card is attached to "
                "is {C} less."
            )
        )

        denial_roles = {item.role for item in denial}
        self.assertIn(MechanicRole.RESOURCE_DENIAL, denial_roles)
        self.assertIn(MechanicRole.MOVEMENT_LOCK, denial_roles)
        self.assertNotIn(MechanicRole.ENERGY_ACCELERATION, denial_roles)
        self.assertNotIn(MechanicRole.RETREAT_SUPPORT, denial_roles)
        self.assertEqual(
            {
                item.polarity
                for item in denial
                if item.role
                in {
                    MechanicRole.RESOURCE_DENIAL,
                    MechanicRole.MOVEMENT_LOCK,
                }
            },
            {RolePolarity.OPPONENT_PRESSURE},
        )
        self.assertIn(
            MechanicRole.RETREAT_SUPPORT,
            {item.role for item in retreat_support},
        )

    def test_activation_payment_is_a_self_cost_not_a_capability(self) -> None:
        effect = SemanticEffect(
            source=EffectSource(
                card_id=1,
                card_name="Example",
                component_kind="ability",
                component_name="Payment",
            ),
            activation=ActivationSpec(
                trigger=TriggerKind.ACTIVATED_DURING_OWN_TURN,
                activation_costs=(
                    PerformNode(
                        Operation(
                            kind=OperationKind.MOVE_CARDS,
                            source="self_hand",
                            destination="self_discard",
                        )
                    ),
                ),
            ),
            body=PerformNode(
                Operation(
                    kind=OperationKind.DRAW_CARDS,
                    target="self_player",
                )
            ),
            raw_text="Discard a card from your hand. Draw cards.",
        )

        evidence = extract_effect_roles(effect)
        discard = next(
            item
            for item in evidence
            if item.role == MechanicRole.DISCARD_COST
        )
        self.assertEqual(discard.polarity, RolePolarity.SELF_COST)
        self.assertFalse(discard.is_positive_capability)
        self.assertIn(MechanicRole.DRAW, {item.role for item in evidence})

    def test_partial_ir_keeps_known_role_and_explicit_unknown(self) -> None:
        effect = _compile(
            "You can use this Ability only if you discard a card from your "
            "hand. Draw 3 cards."
        )

        evidence = extract_effect_roles(effect)

        self.assertIn(MechanicRole.DRAW, {item.role for item in evidence})
        unknown = next(item for item in evidence if item.is_unknown)
        self.assertEqual(unknown.semantic_status, SemanticSupport.PARTIAL)
        self.assertTrue(unknown.unresolved_parameters)

    def test_opaque_ir_is_preserved_as_unknown(self) -> None:
        evidence = extract_effect_roles(
            _compile("Resolve this card according to Appendix Z.")
        )

        self.assertEqual(len(evidence), 1)
        self.assertEqual(evidence[0].role, MechanicRole.UNKNOWN_EFFECT)
        self.assertEqual(evidence[0].semantic_status, SemanticSupport.OPAQUE)
        self.assertEqual(evidence[0].polarity, RolePolarity.UNKNOWN)

    def test_role_extraction_does_not_dispatch_on_card_or_component_name(
        self,
    ) -> None:
        original = _compile("Draw 3 cards.")
        renamed = replace(
            original,
            source=replace(
                original.source,
                card_name="Unrelated Renamed Card",
                component_name="Unrelated Renamed Ability",
            ),
        )

        self.assertEqual(
            extract_effect_roles(original),
            extract_effect_roles(renamed),
        )


if __name__ == "__main__":
    unittest.main()
