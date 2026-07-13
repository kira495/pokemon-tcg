"""Value model + advantage weighting tests (value_model_stage_v1)."""

from __future__ import annotations

import unittest

import numpy as np

from research.training.train_mlp import ADVANTAGE_MIN_WEIGHT, _advantage_weight
from research.training.train_value import (
    calibration_report,
    outcome_label,
    predict,
    train_logistic,
)


class OutcomeLabelTest(unittest.TestCase):
    def test_iut_v2_labels(self) -> None:
        self.assertEqual(outcome_label({"outcome": {"result": "clean_win"}}), 1)
        # Verified opponent-error survival is a real Kaggle win (ADR-0013).
        self.assertEqual(outcome_label({"outcome": {"result": "opponent_error"}}), 1)
        self.assertEqual(outcome_label({"outcome": {"result": "clean_loss"}}), 0)
        self.assertEqual(outcome_label({"outcome": {"result": "our_error"}}), 0)
        self.assertIsNone(outcome_label({"outcome": {"result": "draw"}}))
        self.assertIsNone(outcome_label({"outcome": {"result": "unknown"}}))
        self.assertIsNone(outcome_label({}))


class LogisticCalibrationTest(unittest.TestCase):
    def test_recovers_separable_signal_and_calibrates(self) -> None:
        rng = np.random.default_rng(0)
        x = rng.standard_normal((4000, 5)).astype(np.float32)
        true_w = np.array([1.5, -1.0, 0.5, 0.0, 0.0], dtype=np.float32)
        p_true = 1.0 / (1.0 + np.exp(-(x @ true_w)))
        y = (rng.random(4000) < p_true).astype(np.float32)
        w, b = train_logistic(x, y, epochs=800, seed=1)
        p = predict(w, b, x)
        report = calibration_report(p, y)
        self.assertLess(report["ece"], 0.05)
        self.assertLess(report["brier"], 0.23)

    def test_calibration_report_flags_a_miscalibrated_predictor(self) -> None:
        rng = np.random.default_rng(2)
        y = (rng.random(2000) < 0.5).astype(np.float32)
        overconfident = np.where(y == 1, 0.99, 0.9).astype(np.float64)
        # Predictor says ~0.9-0.99 while the truth is a coin flip.
        report = calibration_report(overconfident, y)
        self.assertGreater(report["ece"], 0.05)
        self.assertGreater(report["brier"], 0.23)

    def test_report_structure(self) -> None:
        p = np.array([0.1, 0.9, 0.55, 0.45])
        y = np.array([0.0, 1.0, 1.0, 0.0])
        report = calibration_report(p, y, bins=10)
        self.assertEqual(report["n"], 4)
        self.assertEqual(len(report["bins"]), 10)
        self.assertEqual(report["base_rate"], 0.5)


class AdvantageWeightTest(unittest.TestCase):
    MODEL = {
        "w": np.array([10.0], dtype=np.float32),
        "b": 0.0,
        "mean": np.array([0.0], dtype=np.float32),
        "std": np.array([1.0], dtype=np.float32),
    }

    def _row(self, result: str, state: float) -> dict:
        return {"outcome": {"result": result}, "features": {"state": [state]}}

    def test_upset_wins_weigh_most(self) -> None:
        # Low-value state (losing position) + win -> weight near 1.
        upset = _advantage_weight(self._row("clean_win", -1.0), self.MODEL)
        # High-value state (already winning) + win -> below the floor, skipped.
        expected = _advantage_weight(self._row("clean_win", 1.0), self.MODEL)
        self.assertGreater(upset, 0.9)
        self.assertIsNone(expected)

    def test_crash_wins_carry_signal(self) -> None:
        self.assertGreater(
            _advantage_weight(self._row("opponent_error", -1.0), self.MODEL), 0.9
        )

    def test_losses_and_unusable_outcomes_are_skipped(self) -> None:
        self.assertIsNone(_advantage_weight(self._row("clean_loss", -1.0), self.MODEL))
        self.assertIsNone(_advantage_weight(self._row("draw", -1.0), self.MODEL))

    def test_min_weight_floor(self) -> None:
        # V(s) just under 1 - floor: weight just above floor -> kept.
        borderline = _advantage_weight(self._row("clean_win", 0.28), self.MODEL)
        self.assertIsNotNone(borderline)
        self.assertGreaterEqual(borderline, ADVANTAGE_MIN_WEIGHT)


if __name__ == "__main__":
    unittest.main()
