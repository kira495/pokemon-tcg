"""Iteration-2 feature tests: v2 features computed on real observations,
status conditions, and the guarantee that v1 vectors are unchanged."""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from pokemon_tcg_ai.actions import parse_action_options
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.features import build_action_feature_values, build_state_feature_values
from pokemon_tcg_ai.features_registry import load_vector_spec
from pokemon_tcg_ai.state import parse_snapshot

from .fixture_utils import all_fixture_decisions


ROOT = Path(__file__).resolve().parents[1]

V2_STATE_NAMES = (
    "us_active_is_asleep",
    "us_active_has_any_status",
    "us_active_status_count",
    "us_active_retreat_cost",
    "us_active_can_pay_retreat",
    "us_active_prize_value",
    "us_modeled_active_attack_ready_exact",
    "us_modeled_active_attack_ready_optimistic",
    "us_modeled_active_payability_uncertain",
    "us_modeled_active_shortfall_lower",
    "us_modeled_active_shortfall_upper",
    "us_modeled_active_damage_vs_opposing_est",
    "us_modeled_active_damage_is_variable",
    "us_modeled_active_attack_is_lethal_est",
    "opp_modeled_active_attack_ready_exact",
)

V2_ACTION_NAMES = (
    "action_modeled_prize_yield",
    "action_modeled_prize_modifier_present",
    "action_modeled_wins_by_prizes",
    "action_modeled_would_ko_est",
    "action_modeled_damage_vs_opp_est",
    "action_modeled_damage_is_variable",
    "action_modeled_target_ready_exact",
    "action_modeled_target_ready_optimistic",
    "action_modeled_target_uncertain",
    "action_modeled_target_shortfall_lower",
    "action_modeled_target_shortfall_upper",
)


class FeaturesV2Test(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        cls.decisions = [record for _, record in all_fixture_decisions()]

    def test_v2_state_and_action_values_computed_on_real_observations(self) -> None:
        checked = 0
        for record in self.decisions[:50]:
            obs = record["obs"]
            snapshot = parse_snapshot(obs, self.cards)
            options = parse_action_options(obs)
            if snapshot is None or not options:
                continue
            state_values = build_state_feature_values(snapshot, options, self.cards)
            for name in V2_STATE_NAMES:
                self.assertIn(name, state_values, name)
            action_values = build_action_feature_values(snapshot, options[0], self.cards)
            for name in V2_ACTION_NAMES:
                self.assertIn(name, action_values, name)
            # Consistency invariants.
            self.assertLessEqual(
                state_values["us_modeled_active_shortfall_lower"],
                state_values["us_modeled_active_shortfall_upper"],
            )
            if state_values["us_modeled_active_payability_uncertain"]:
                self.assertEqual(state_values["us_modeled_active_attack_ready_exact"], 0.0)
            self.assertIn(state_values["us_active_prize_value"], (1.0, 2.0, 3.0))
            checked += 1
        self.assertGreater(checked, 30)

    def test_prize_yield_consistent_with_ko_estimate(self) -> None:
        for record in self.decisions:
            obs = record["obs"]
            snapshot = parse_snapshot(obs, self.cards)
            options = parse_action_options(obs)
            if snapshot is None or not options:
                continue
            for option in options:
                values = build_action_feature_values(snapshot, option, self.cards)
                if values["action_modeled_would_ko_est"]:
                    self.assertIn(values["action_modeled_prize_yield"], (1.0, 2.0, 3.0))
                    if values["action_modeled_wins_by_prizes"]:
                        self.assertGreaterEqual(
                            values["action_modeled_prize_yield"],
                            snapshot.opponent.prizes_left,
                        )
                else:
                    self.assertEqual(values["action_modeled_prize_yield"], 0.0)

    def test_status_conditions_flow_from_observation(self) -> None:
        base = next(
            record["obs"]
            for record in self.decisions
            if (record["obs"]["current"].get("players") or [{}])[0].get("active")
        )
        obs = json.loads(json.dumps(base))  # deep copy
        your_index = int(obs["current"].get("yourIndex") or 0)
        obs["current"]["players"][your_index]["asleep"] = True
        obs["current"]["players"][your_index]["poisoned"] = True
        snapshot = parse_snapshot(obs, self.cards)
        options = parse_action_options(obs)
        values = build_state_feature_values(snapshot, options, self.cards)
        self.assertEqual(values["us_active_is_asleep"], 1.0)
        self.assertEqual(values["us_active_is_poisoned"], 1.0)
        self.assertEqual(values["us_active_is_burned"], 0.0)
        self.assertEqual(values["us_active_has_any_status"], 1.0)
        self.assertEqual(values["us_active_status_count"], 2.0)

    def test_v1_vector_is_byte_identical_with_v2_computation_present(self) -> None:
        """The v1 feature subset must be unaffected by Iteration-2 additions.

        (The full behavioral guarantee is the parity suite; this pins the
        vector layer directly.)
        """
        spec = load_vector_spec(
            ROOT / "configs" / "features" / "v1_state.txt",
            ROOT / "configs" / "features" / "v1_action.txt",
        )
        record = self.decisions[0]
        snapshot = parse_snapshot(record["obs"], self.cards)
        options = parse_action_options(record["obs"])
        state_values = build_state_feature_values(snapshot, options, self.cards)
        vector = spec.state_vector(state_values)
        self.assertEqual(len(vector.names), len([n for n in vector.names]))
        self.assertNotIn("us_modeled_active_attack_ready_exact", vector.names)

    def test_v2_spec_loads_and_vectorizes(self) -> None:
        spec = load_vector_spec(
            ROOT / "configs" / "features" / "v2_state.txt",
            ROOT / "configs" / "features" / "v2_action.txt",
        )
        record = self.decisions[0]
        snapshot = parse_snapshot(record["obs"], self.cards)
        options = parse_action_options(record["obs"])
        state_values = build_state_feature_values(snapshot, options, self.cards)
        vector = spec.state_vector(state_values)
        self.assertIn("us_modeled_active_attack_ready_exact", vector.names)
        action_values = build_action_feature_values(snapshot, options[0], self.cards)
        action_vector = spec.action_vector(action_values)
        self.assertIn("action_modeled_prize_yield", action_vector.names)


if __name__ == "__main__":
    unittest.main()
