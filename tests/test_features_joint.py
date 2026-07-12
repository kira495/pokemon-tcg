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
    INTERACTION_SPECS_ROUND1,
    INTERACTION_SPECS_ROUND2,
    INTERACTION_SPECS_V1,
    INTERACTION_SPECS_V2,
    INTERACTION_SPECS_V3,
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


class Round1InteractionFixturesTest(unittest.TestCase):
    """Targeted fixture per mined interaction (frozen rule, R5 Step 6 round 1).

    Each spec must FIRE on a constructed decision exhibiting its semantic
    and stay silent when its gate is off.
    """

    BASE = {
        "action_kind_attach_energy": 0.0,
        "action_kind_card_to_pokemon": 0.0,
        "action_kind_play_card": 0.0,
        "action_kind_attack": 0.0,
        "action_kind_choose_new_active": 0.0,
        "action_target_max_hp": 0.0,
        "action_target_energy_count": 0.0,
        "action_target_energy_shortfall_best_attack": 0.0,
        "action_card_is_basic_pokemon": 0.0,
        "action_card_is_item": 0.0,
        "action_card_is_supporter": 0.0,
        "action_modeled_damage_vs_opp_est": 0.0,
    }

    def _value(self, name: str, **overrides: float) -> float:
        spec = next(s for s in INTERACTION_SPECS_ROUND1 if s.name == name)
        return evaluate(spec.expr, {**self.BASE, **overrides})

    def test_attach_scoped_magnitudes_fire_only_on_attach(self) -> None:
        on = {"action_kind_attach_energy": 1.0, "action_target_max_hp": 140.0,
              "action_target_energy_count": 2.0}
        self.assertEqual(self._value("joint_attach_target_max_hp", **on), 140.0)
        self.assertEqual(self._value("joint_attach_target_energy_count", **on), 2.0)
        off = dict(on, action_kind_attach_energy=0.0)
        self.assertEqual(self._value("joint_attach_target_max_hp", **off), 0.0)
        self.assertEqual(self._value("joint_attach_target_energy_count", **off), 0.0)

    def test_attach_shortfall_gate(self) -> None:
        self.assertEqual(
            self._value("joint_attach_target_shortfall_open",
                        action_kind_attach_energy=1.0,
                        action_target_energy_shortfall_best_attack=1.0),
            1.0,
        )
        self.assertEqual(
            self._value("joint_attach_target_shortfall_open",
                        action_kind_attach_energy=1.0,
                        action_target_energy_shortfall_best_attack=0.0),
            0.0,
        )

    def test_evolve_prefers_loaded_target(self) -> None:
        self.assertEqual(
            self._value("joint_evolve_target_energy_count",
                        action_kind_card_to_pokemon=1.0, action_target_energy_count=3.0),
            3.0,
        )

    def test_main_tier_basis(self) -> None:
        self.assertEqual(
            self._value("joint_play_basic_pokemon",
                        action_kind_play_card=1.0, action_card_is_basic_pokemon=1.0),
            1.0,
        )
        self.assertEqual(
            self._value("joint_play_item",
                        action_kind_play_card=1.0, action_card_is_item=1.0),
            1.0,
        )
        self.assertEqual(
            self._value("joint_play_supporter",
                        action_kind_play_card=1.0, action_card_is_supporter=1.0),
            1.0,
        )
        # A supporter that is not being PLAYED (e.g. discarded) never fires.
        self.assertEqual(
            self._value("joint_play_supporter", action_card_is_supporter=1.0), 0.0
        )

    def test_attack_damage_scaling(self) -> None:
        self.assertEqual(
            self._value("joint_attack_damage_scaled",
                        action_kind_attack=1.0, action_modeled_damage_vs_opp_est=270.0),
            270.0,
        )

    def test_promote_scoped_magnitudes(self) -> None:
        on = {"action_kind_choose_new_active": 1.0, "action_target_max_hp": 120.0,
              "action_target_energy_count": 2.0}
        self.assertEqual(self._value("joint_promote_target_energy_count", **on), 2.0)
        self.assertEqual(self._value("joint_promote_target_max_hp", **on), 120.0)

    def test_v2_is_v1_plus_round1_and_validates(self) -> None:
        self.assertEqual(
            INTERACTION_SPECS_V2, INTERACTION_SPECS_V1 + INTERACTION_SPECS_ROUND1
        )
        validate_interaction_specs(INTERACTION_SPECS_V2)

    def test_round1_features_are_computed_on_real_observations(self) -> None:
        cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        record = next(record for _, record in all_fixture_decisions())
        snapshot = parse_snapshot(record["obs"], cards)
        options = parse_action_options(record["obs"])
        state_values = build_state_feature_values(snapshot, options, cards)
        action_values = build_action_feature_values(snapshot, options[0], cards)
        merged = {**state_values, **action_values}
        for spec in INTERACTION_SPECS_ROUND1:
            for name in referenced_features(spec.expr):
                self.assertIn(name, merged, f"{spec.name} references uncomputed {name}")


class Round2InteractionFixturesTest(unittest.TestCase):
    """Targeted fixture per round-2 interaction (frozen rule; final round)."""

    BASE = {
        "action_kind_attack": 0.0,
        "action_kind_card_to_pokemon": 0.0,
        "action_kind_attach_energy": 0.0,
        "action_card_is_evolution": 0.0,
        "action_card_is_tool": 0.0,
        "us_energy_attached_this_turn": 0.0,
        "turn_action_count": 0.0,
        "us_bench_attack_ready_count": 0.0,
    }

    def _value(self, name: str, **overrides: float) -> float:
        spec = next(s for s in INTERACTION_SPECS_ROUND2 if s.name == name)
        return evaluate(spec.expr, {**self.BASE, **overrides})

    def test_attack_timing_gates(self) -> None:
        self.assertEqual(
            self._value("joint_attack_after_attach",
                        action_kind_attack=1.0, us_energy_attached_this_turn=1.0),
            1.0,
        )
        self.assertEqual(
            self._value("joint_attack_after_attach", action_kind_attack=1.0), 0.0
        )
        self.assertEqual(
            self._value("joint_attack_turn_actions",
                        action_kind_attack=1.0, turn_action_count=6.0),
            6.0,
        )

    def test_evolve_and_tool_tiers_are_separable(self) -> None:
        self.assertEqual(
            self._value("joint_evolve_card",
                        action_kind_card_to_pokemon=1.0, action_card_is_evolution=1.0),
            1.0,
        )
        self.assertEqual(
            self._value("joint_attach_tool_card",
                        action_kind_card_to_pokemon=1.0, action_card_is_tool=1.0),
            1.0,
        )
        # A tool never fires the evolve tier and vice versa.
        self.assertEqual(
            self._value("joint_evolve_card",
                        action_kind_card_to_pokemon=1.0, action_card_is_tool=1.0),
            0.0,
        )

    def test_attach_discount_when_attacker_ready(self) -> None:
        self.assertEqual(
            self._value("joint_attach_when_ready_attacker_exists",
                        action_kind_attach_energy=1.0, us_bench_attack_ready_count=2.0),
            1.0,
        )
        self.assertEqual(
            self._value("joint_attach_when_ready_attacker_exists",
                        action_kind_attach_energy=1.0),
            0.0,
        )

    def test_v3_is_v2_plus_round2_and_round_cap_is_respected(self) -> None:
        self.assertEqual(
            INTERACTION_SPECS_V3, INTERACTION_SPECS_V2 + INTERACTION_SPECS_ROUND2
        )
        validate_interaction_specs(INTERACTION_SPECS_V3)
        # linear_falsifier_v1 caps mining at two rounds: v3 is terminal for
        # the linear stage.
        self.assertEqual(len(INTERACTION_SPECS_V3),
                         len(INTERACTION_SPECS_V1) + len(INTERACTION_SPECS_ROUND1)
                         + len(INTERACTION_SPECS_ROUND2))

    def test_round2_features_are_computed_on_real_observations(self) -> None:
        cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        record = next(record for _, record in all_fixture_decisions())
        snapshot = parse_snapshot(record["obs"], cards)
        options = parse_action_options(record["obs"])
        state_values = build_state_feature_values(snapshot, options, cards)
        action_values = build_action_feature_values(snapshot, options[0], cards)
        merged = {**state_values, **action_values}
        for spec in INTERACTION_SPECS_ROUND2:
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
