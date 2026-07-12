"""Joint feature tests: expression interpreter, interaction goldens on real
observations, and the no-state-only-columns property (Iteration 3 gates)."""

from __future__ import annotations

import unittest
from pathlib import Path

from pokemon_tcg_ai.actions import parse_action_options
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.features import build_action_feature_values, build_state_feature_values
from pokemon_tcg_ai.features_joint import (
    CLASS_HEURISTIC,
    INTERACTION_SPECS_V1,
    InteractionSpec,
    JointFeatureEncoder,
    const,
    evaluate,
    feature,
    ge,
    not_,
    pretty,
    product,
    referenced_features,
    validate_interaction_specs,
)
from pokemon_tcg_ai.features_registry import load_feature_names
from pokemon_tcg_ai.state import parse_snapshot

from .fixture_utils import all_fixture_decisions


ROOT = Path(__file__).resolve().parents[1]


class ExpressionTest(unittest.TestCase):
    def test_ops(self) -> None:
        values = {"a": 2.0, "b": 0.0, "action_x": 3.0}
        self.assertEqual(evaluate(feature("a"), values), 2.0)
        self.assertEqual(evaluate(const(5), values), 5.0)
        self.assertEqual(evaluate(product(feature("a"), feature("action_x")), values), 6.0)
        self.assertEqual(evaluate({"op": "and", "args": [feature("a"), feature("action_x")]}, values), 1.0)
        self.assertEqual(evaluate({"op": "and", "args": [feature("a"), feature("b")]}, values), 0.0)
        self.assertEqual(evaluate({"op": "or", "args": [feature("b"), feature("a")]}, values), 1.0)
        self.assertEqual(evaluate(not_(feature("b")), values), 1.0)
        self.assertEqual(evaluate(not_(feature("a")), values), 0.0)
        self.assertEqual(evaluate(ge(feature("a"), const(2)), values), 1.0)
        self.assertEqual(evaluate({"op": "lt", "args": [feature("a"), const(2)]}, values), 0.0)
        self.assertEqual(evaluate({"op": "min", "args": [feature("a"), feature("action_x")]}, values), 2.0)
        self.assertEqual(evaluate({"op": "max", "args": [feature("a"), feature("action_x")]}, values), 3.0)
        self.assertEqual(
            evaluate({"op": "clip", "args": [feature("action_x"), const(0), const(2)]}, values),
            2.0,
        )

    def test_unknown_feature_raises(self) -> None:
        with self.assertRaises(KeyError):
            evaluate(feature("missing"), {})

    def test_unknown_op_raises(self) -> None:
        with self.assertRaises(ValueError):
            evaluate({"op": "eval", "args": []}, {})

    def test_pretty_is_generated_from_structure(self) -> None:
        expr = product(feature("action_kind_attack"), ge(feature("us_bench_count"), const(1)))
        self.assertEqual(pretty(expr), "(action_kind_attack * (us_bench_count >= 1.0))")


class InteractionSpecsTest(unittest.TestCase):
    def test_no_state_only_interactions(self) -> None:
        """Property: every interaction references >= 1 action feature."""
        for spec in INTERACTION_SPECS_V1:
            referenced = referenced_features(spec.expr)
            self.assertTrue(
                any(name.startswith("action_") for name in referenced),
                f"{spec.name} is state-only: {sorted(referenced)}",
            )

    def test_state_only_interaction_rejected(self) -> None:
        bad = InteractionSpec(
            "joint_state_only",
            product(feature("us_hand_count"), feature("us_bench_count")),
            CLASS_HEURISTIC,
        )
        with self.assertRaises(ValueError):
            validate_interaction_specs([bad])

    def test_all_referenced_features_are_computed(self) -> None:
        """Every referenced feature must exist in real computed value dicts."""
        cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        record = next(record for _, record in all_fixture_decisions())
        snapshot = parse_snapshot(record["obs"], cards)
        options = parse_action_options(record["obs"])
        state_values = build_state_feature_values(snapshot, options, cards)
        action_values = build_action_feature_values(snapshot, options[0], cards)
        merged = {**state_values, **action_values}
        for spec in INTERACTION_SPECS_V1:
            for name in referenced_features(spec.expr):
                self.assertIn(name, merged, f"{spec.name} references uncomputed {name}")


class InteractionGoldenTest(unittest.TestCase):
    """Interaction values recomputed by hand from the same value dicts."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        action_names = load_feature_names(ROOT / "configs/features/v2_learned_action.txt")
        cls.encoder = JointFeatureEncoder(action_names)

    def test_goldens_across_fixture_decisions(self) -> None:
        checked = 0
        for _, record in all_fixture_decisions():
            if checked >= 40:
                break
            snapshot = parse_snapshot(record["obs"], self.cards)
            options = parse_action_options(record["obs"])
            if snapshot is None or not options:
                continue
            state_values = build_state_feature_values(snapshot, options, self.cards)
            for option in options[:4]:
                action_values = build_action_feature_values(snapshot, option, self.cards)
                phi = self.encoder.encode(state_values, action_values)
                merged = {**state_values, **action_values}
                self.assertEqual(
                    phi["joint_attack_when_can_attack"],
                    action_values["action_kind_attack"] * state_values["us_can_attack"],
                )
                self.assertEqual(
                    phi["joint_draw_when_hand_bad"],
                    action_values["action_card_has_draw_effect"] * state_values["us_hand_is_bad"],
                )
                expected_wins_now = (
                    action_values["action_modeled_would_ko_est"]
                    * (
                        1.0
                        if action_values["action_modeled_prize_yield"]
                        >= state_values["opp_prizes_left"]
                        else 0.0
                    )
                )
                self.assertEqual(phi["joint_wins_now_est"], expected_wins_now)
                expected_retreat_escape = (
                    action_values["action_kind_retreat"]
                    * state_values["opp_active_best_attack_is_lethal"]
                    * (1.0 if state_values["us_bench_count"] >= 1 else 0.0)
                )
                self.assertEqual(phi["joint_retreat_escape"], expected_retreat_escape)
                # Action block passthrough.
                self.assertEqual(
                    phi["action_kind_attack"], action_values["action_kind_attack"]
                )
                checked += 1
        self.assertGreater(checked, 20)

    def test_phi_layout(self) -> None:
        self.assertEqual(
            self.encoder.names,
            self.encoder.action_names + tuple(s.name for s in INTERACTION_SPECS_V1),
        )
        self.assertNotIn("action_index", self.encoder.action_names)
        self.assertNotIn("action_card_id", self.encoder.action_names)


class EncoderJointIntegrationTest(unittest.TestCase):
    def test_decision_encoder_produces_parallel_joint_vectors(self) -> None:
        from pokemon_tcg_ai.features_registry import load_vector_spec
        from pokemon_tcg_ai.policies import DecisionEncoder

        cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        spec = load_vector_spec(
            ROOT / "configs/features/v2_state.txt",
            ROOT / "configs/features/v2_action.txt",
        )
        action_names = load_feature_names(ROOT / "configs/features/v2_learned_action.txt")
        encoder = DecisionEncoder(spec, cards, joint_encoder=JointFeatureEncoder(action_names))
        record = next(record for _, record in all_fixture_decisions())
        enc = encoder.encode(record["obs"])
        self.assertIsNotNone(enc.joint)
        self.assertEqual(len(enc.joint), len(enc.options))
        self.assertIn("joint_wins_now_est", enc.joint[0].names)


if __name__ == "__main__":
    unittest.main()
