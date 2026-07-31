from __future__ import annotations

import unittest

from pokemon_tcg_ai.learning import (
    CandidateFeatures,
    PolicyExample,
    PriorTrainingConfig,
    SparseFeatures,
    policy_example_from_teacher_values,
    train_policy_prior,
)


def _candidate(candidate_id: str, role: str) -> CandidateFeatures:
    return CandidateFeatures(
        candidate_id=candidate_id,
        features=SparseFeatures.from_mapping(
            {f"candidate.role.{role}": 1.0}
        ),
    )


def _training_example(
    number: int,
    *,
    deck_fingerprint: str,
) -> PolicyExample:
    productive = _candidate(f"productive-{number}", "productive_attack")
    passive = _candidate(f"passive-{number}", "passive")
    return policy_example_from_teacher_values(
        example_id=f"example-{number}",
        group_id=f"match-{number}",
        deck_fingerprint=deck_fingerprint,
        context=SparseFeatures.from_mapping(
            {
                "deck.attacks.count": float(number + 1),
                "state.turn": float(number),
            }
        ),
        candidates=(passive, productive),
        teacher_values={
            productive.candidate_id: 2.0,
            passive.candidate_id: -1.0,
        },
        temperature=0.25,
    )


class SparsePolicyPriorTest(unittest.TestCase):
    def test_training_is_deterministic_and_candidate_order_invariant(
        self,
    ) -> None:
        examples = (
            _training_example(1, deck_fingerprint="deck-a"),
            _training_example(2, deck_fingerprint="deck-b"),
        )
        config = PriorTrainingConfig(
            epochs=70,
            learning_rate=0.08,
            seed=17,
        )
        first = train_policy_prior(examples, config=config)
        second = train_policy_prior(
            tuple(reversed(examples)),
            config=config,
        )
        self.assertEqual(first, second)

        context = SparseFeatures.from_mapping(
            {"deck.attacks.count": 99.0}
        )
        productive = _candidate("unseen-ready", "productive_attack")
        passive = _candidate("unseen-passive", "passive")
        forward = first.predict(context, (productive, passive))
        reversed_input = first.predict(context, (passive, productive))

        self.assertEqual(forward, reversed_input)
        self.assertEqual(
            forward.ranked_candidate_ids[0],
            productive.candidate_id,
        )

    def test_structural_role_transfers_to_a_held_out_deck_and_ids(
        self,
    ) -> None:
        model = train_policy_prior(
            (
                _training_example(1, deck_fingerprint="training-fire"),
                _training_example(2, deck_fingerprint="training-water"),
                _training_example(3, deck_fingerprint="training-control"),
            ),
            config=PriorTrainingConfig(
                epochs=90,
                learning_rate=0.08,
                seed=5,
            ),
        )
        held_out_context = SparseFeatures.from_mapping(
            {
                "deck.cards.unique": 23.0,
                "deck.evolution.edges": 4.0,
            }
        )
        held_out_good = _candidate("new-deck-choice-z", "productive_attack")
        held_out_bad = _candidate("new-deck-choice-a", "passive")
        prediction = model.predict(
            held_out_context,
            (held_out_bad, held_out_good),
        )

        self.assertEqual(
            prediction.ranked_candidate_ids[0],
            held_out_good.candidate_id,
        )
        self.assertGreater(
            prediction.probability_for(held_out_good.candidate_id),
            0.85,
        )
        self.assertFalse(
            any("deck_fingerprint" in name for name, _ in model.weights)
        )

    def test_policy_example_canonicalizes_candidate_order(self) -> None:
        context = SparseFeatures()
        first = _candidate("b", "passive")
        second = _candidate("a", "productive_attack")
        example = PolicyExample(
            example_id="canonical",
            group_id="group",
            deck_fingerprint="metadata-only",
            context=context,
            candidates=(first, second),
            target_probabilities=(("b", 1), ("a", 3)),
        )

        self.assertEqual(
            tuple(item.candidate_id for item in example.candidates),
            ("a", "b"),
        )
        self.assertEqual(
            dict(example.target_probabilities),
            {"a": 0.75, "b": 0.25},
        )

    def test_candidate_context_interactions_can_flip_the_ranking(self) -> None:
        examples: list[PolicyExample] = []
        for index in range(8):
            attack = _candidate(f"attack-{index}", "attack")
            recover = _candidate(f"recover-{index}", "recover")
            attack_now = index % 2 == 0
            examples.append(
                policy_example_from_teacher_values(
                    example_id=f"conditional-{index}",
                    group_id=f"conditional-group-{index}",
                    deck_fingerprint=f"training-deck-{index}",
                    context=SparseFeatures.from_mapping(
                        {
                            "state.attack_deadline": (
                                1.0 if attack_now else -1.0
                            )
                        }
                    ),
                    candidates=(attack, recover),
                    teacher_values={
                        attack.candidate_id: 2.0 if attack_now else -2.0,
                        recover.candidate_id: -2.0 if attack_now else 2.0,
                    },
                    temperature=0.25,
                )
            )

        model = train_policy_prior(
            examples,
            config=PriorTrainingConfig(
                epochs=120,
                learning_rate=0.08,
                seed=23,
            ),
        )
        attack = _candidate("held-out-attack", "attack")
        recover = _candidate("held-out-recover", "recover")

        urgent = model.predict(
            SparseFeatures.from_mapping({"state.attack_deadline": 1.0}),
            (attack, recover),
        )
        patient = model.predict(
            SparseFeatures.from_mapping({"state.attack_deadline": -1.0}),
            (attack, recover),
        )

        self.assertEqual(urgent.ranked_candidate_ids[0], attack.candidate_id)
        self.assertEqual(patient.ranked_candidate_ids[0], recover.candidate_id)
        self.assertTrue(
            any(
                name.startswith("interaction.candidate_context.")
                for name, _ in model.weights
            )
        )


if __name__ == "__main__":
    unittest.main()
