from __future__ import annotations

import unittest

from pokemon_tcg_ai.features_registry import FeatureVector, action_feature_names, state_feature_names
from pokemon_tcg_ai.policy import LexicographicPriorityPredictor


STATE_NAMES = state_feature_names()
ACTION_NAMES = action_feature_names()


def _state(**values: float) -> FeatureVector:
    return FeatureVector(STATE_NAMES, tuple(values.get(name, 0.0) for name in STATE_NAMES))


def _action(**values: float) -> FeatureVector:
    return FeatureVector(ACTION_NAMES, tuple(values.get(name, 0.0) for name in ACTION_NAMES))


class LexicographicPriorityPredictorTest(unittest.TestCase):
    def setUp(self) -> None:
        self.predictor = LexicographicPriorityPredictor()

    def test_prize_attack_beats_board_wipe_guard(self) -> None:
        state = _state(
            opp_prizes_left=6,
            opp_active_best_attack_is_lethal=1,
            us_bench_count=0,
            us_can_attack=1,
            us_active_best_attack_damage=120,
            opp_active_hp=120,
        )
        attack = _action(
            action_kind_attack=1,
            action_would_take_prize=1,
            action_would_ko_opp_active=1,
        )
        play_basic = _action(
            action_would_develop_board=1,
            action_card_is_basic_pokemon=1,
        )

        self.assertGreater(
            self.predictor.predict(state, attack),
            self.predictor.predict(state, play_basic),
        )

    def test_convert_pressure_attack_beats_extra_bench_attach_when_backup_ready(self) -> None:
        state = _state(
            opp_prizes_left=6,
            us_bench_count=1,
            us_bench_attack_ready_count=1,
            us_bench_can_attack_next_turn_count=1,
            us_hand_energy_count=1,
            us_can_attack=1,
            us_active_best_attack_damage=80,
            opp_active_hp=200,
        )
        attack = _action(action_kind_attack=1)
        extra_bench_attach = _action(
            action_would_consume_manual_energy_attach=1,
            action_targets_bench=1,
            action_target_energy_shortfall_best_attack=1,
            action_target_best_attack_damage=120,
        )

        self.assertGreater(
            self.predictor.predict(state, attack),
            self.predictor.predict(state, extra_bench_attach),
        )

    def test_backup_attach_beats_attack_when_active_threatened_without_backup(self) -> None:
        state = _state(
            opp_prizes_left=6,
            opp_active_best_attack_is_lethal=1,
            us_bench_count=1,
            us_hand_energy_count=1,
            us_can_attack=1,
            us_active_best_attack_damage=80,
            opp_active_hp=200,
        )
        attack = _action(action_kind_attack=1)
        ready_backup_attach = _action(
            action_would_consume_manual_energy_attach=1,
            action_targets_bench=1,
            action_target_energy_shortfall_best_attack=1,
            action_target_best_attack_damage=120,
        )

        self.assertGreater(
            self.predictor.predict(state, ready_backup_attach),
            self.predictor.predict(state, attack),
        )


if __name__ == "__main__":
    unittest.main()
