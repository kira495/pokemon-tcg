from __future__ import annotations

import unittest
from types import SimpleNamespace

from pokemon_tcg_ai.heuristics.evaluator import (
    EVALUATOR_SYMMETRY_TOLERANCE,
    evaluate_leaf,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.models import PlayerIndex

import tests.heuristics.test_strategic_phase2 as phase2


class TransparentEvaluatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        phase2.StrategicPhaseTwoTest.setUpClass()
        cls.card_index = phase2.StrategicPhaseTwoTest.card_index
        cls.link_index = phase2.StrategicPhaseTwoTest.link_index
        cls.profile = phase2.StrategicPhaseTwoTest.profile

    def _parse(self, raw: dict):
        from pokemon_tcg_ai.observation import parse_observation

        return parse_observation(raw, definition_index=self.link_index)

    def test_opposite_root_seats_negate_within_documented_tolerance(
        self,
    ) -> None:
        """Doc contract: seat-swapped evaluation negates the utility.

        The state is fully known with identical deck knowledge supplied for
        both seats, so every difference feature must be antisymmetric and
        the two heuristic utilities must negate within the documented
        tolerance, with identical per-feature masks.
        """
        parsed = self._parse(phase2._raw_observation())
        leaves = {}
        for root in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1):
            state = build_strategic_state(
                parsed,
                definitions=self.card_index,
                controlled_deck_profile=self.profile,
                root_player=root,
                opponent_deck_profile=self.profile,
            )
            leaves[root] = evaluate_leaf(state, boundary="complete_own_turn")

        first = leaves[PlayerIndex.PLAYER_0]
        second = leaves[PlayerIndex.PLAYER_1]
        self.assertAlmostEqual(
            first.heuristic_utility + second.heuristic_utility,
            0.0,
            delta=EVALUATOR_SYMMETRY_TOLERANCE,
        )
        self.assertEqual(set(first.feature_values), set(second.feature_values))
        self.assertEqual(first.feature_mask, second.feature_mask)
        for name, value in first.feature_values.items():
            other = second.feature_values[name]
            if value is None or other is None:
                self.assertEqual(value, other)
                continue
            self.assertAlmostEqual(
                value + other,
                0.0,
                delta=EVALUATOR_SYMMETRY_TOLERANCE,
                msg=f"feature {name} is not antisymmetric",
            )

    def test_nonterminal_features_have_masks_confidence_and_bounded_utility(
        self,
    ) -> None:
        parsed = self._parse(phase2._raw_observation())
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        leaf = evaluate_leaf(state, boundary="complete_own_turn")

        self.assertEqual(
            set(leaf.feature_values),
            set(leaf.feature_mask),
        )
        self.assertEqual(
            set(leaf.feature_values),
            set(leaf.feature_confidence),
        )
        self.assertGreater(len(leaf.feature_values), 5)
        self.assertLess(abs(leaf.heuristic_utility), 1.0)
        self.assertEqual(leaf.selected_utility_source, "heuristic")
        self.assertEqual(
            leaf.feature_confidence["prize_route_distance"],
            0.5,
        )
        self.assertEqual(
            leaf.feature_confidence["prize_liability"],
            0.5,
        )
        self.assertEqual(
            leaf.feature_confidence["current_attack_readiness"],
            0.5,
        )
        self.assertEqual(
            leaf.feature_confidence["next_attacker_readiness"],
            0.5,
        )
        self.assertLess(leaf.overall_confidence, 1.0)

    def test_terminal_result_overrides_all_nonterminal_features(self) -> None:
        parsed = self._parse(phase2._raw_observation(result=0))
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        leaf = evaluate_leaf(state, boundary="terminal")

        self.assertEqual(leaf.utility, 1.0)
        self.assertEqual(leaf.selected_utility_source, "terminal")
        self.assertEqual(leaf.feature_values, {})
        self.assertEqual(leaf.overall_confidence, 1.0)

    def test_opponent_to_act_leaf_keeps_both_obligation_perspectives(
        self,
    ) -> None:
        raw = phase2._raw_observation()
        raw["current"]["turn"] = 2
        raw["current"]["yourIndex"] = 1
        parsed = self._parse(raw)
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
            actor_deck_profile=self.profile,
        )

        leaf = evaluate_leaf(state, boundary="complete_own_turn")

        self.assertTrue(
            leaf.feature_mask["resource_obligation_coverage"]
        )
        self.assertTrue(
            all(
                attack.timing == "next"
                for attack in state.attack_states
                if attack.actor == PlayerIndex.PLAYER_0
            )
        )

    def test_leaf_evaluator_prefers_optional_state_aware_advisor(self) -> None:
        parsed = self._parse(phase2._raw_observation())
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        class StateAwareAdvisor:
            received_state = None
            used_legacy_method = False

            def evaluate(self, feature_values, feature_mask):
                self.used_legacy_method = True
                raise AssertionError("legacy method must not be selected")

            def evaluate_state(
                self,
                leaf_state,
                feature_values,
                feature_mask,
            ):
                self.received_state = leaf_state
                return SimpleNamespace(
                    raw_utility=0.4,
                    confidence=0.8,
                    diagnostics=("state_aware",),
                )

        advisor = StateAwareAdvisor()
        leaf = evaluate_leaf(
            state,
            boundary="complete_own_turn",
            learned_model=advisor,
            prefer_learned=True,
        )

        self.assertIs(advisor.received_state, state)
        self.assertFalse(advisor.used_legacy_method)
        self.assertEqual(leaf.learned_utility, 0.4)
        self.assertEqual(leaf.selected_utility_source, "learned")
        self.assertIn("state_aware", leaf.diagnostics)

    def test_leaf_evaluator_preserves_two_argument_advisors(self) -> None:
        parsed = self._parse(phase2._raw_observation())
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        class LegacyAdvisor:
            calls = 0

            def evaluate(self, feature_values, feature_mask):
                self.calls += 1
                return SimpleNamespace(
                    raw_utility=0.25,
                    confidence=0.75,
                )

        advisor = LegacyAdvisor()
        leaf = evaluate_leaf(
            state,
            boundary="complete_own_turn",
            learned_model=advisor,
            prefer_learned=True,
        )

        self.assertEqual(advisor.calls, 1)
        self.assertEqual(leaf.learned_utility, 0.25)
        self.assertEqual(leaf.selected_utility_source, "learned")


if __name__ == "__main__":
    unittest.main()
