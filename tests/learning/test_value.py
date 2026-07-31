from __future__ import annotations

import unittest

from pokemon_tcg_ai.learning import (
    LearningContractError,
    SparseFeatures,
    ValueExample,
    ValueTrainingConfig,
    fit_isotonic_calibration,
    train_leaf_value,
)


def _value_example(
    example_id: str,
    group_id: str,
    advantage: float,
    target: float,
    *,
    outcome: float | None = None,
) -> ValueExample:
    return ValueExample(
        example_id=example_id,
        group_id=group_id,
        deck_fingerprint="deck-" + group_id,
        features=SparseFeatures.from_mapping(
            {"leaf.board_advantage": advantage}
        ),
        target_utility=target,
        terminal_outcome=outcome,
        phase="midgame",
    )


def _training_examples() -> tuple[ValueExample, ...]:
    return (
        _value_example("train-1", "train-a", -2.0, -0.9),
        _value_example("train-2", "train-b", -1.0, -0.6),
        _value_example("train-3", "train-c", 1.0, 0.6),
        _value_example("train-4", "train-d", 2.0, 0.9),
    )


def _calibration_examples() -> tuple[ValueExample, ...]:
    return (
        _value_example("cal-1", "cal-a", -2.0, -0.8, outcome=-1.0),
        _value_example("cal-2", "cal-b", -0.5, -0.2, outcome=-1.0),
        _value_example("cal-3", "cal-c", 0.5, 0.2, outcome=1.0),
        _value_example("cal-4", "cal-d", 2.0, 0.8, outcome=1.0),
    )


class IsotonicCalibrationTest(unittest.TestCase):
    def test_pool_adjacent_violators_produces_monotone_predictions(
        self,
    ) -> None:
        calibration = fit_isotonic_calibration(
            (-1.0, -0.5, 0.0, 0.5, 1.0),
            (0.0, 0.8, 0.2, 0.7, 1.0),
        )
        predictions = [
            calibration.predict(value)
            for value in (-2.0, -0.75, -0.25, 0.25, 0.75, 2.0)
        ]

        self.assertEqual(predictions, sorted(predictions))
        self.assertGreaterEqual(min(predictions), 0.0)
        self.assertLessEqual(max(predictions), 1.0)


class SparseLeafValueTest(unittest.TestCase):
    def test_training_and_calibration_are_deterministic_and_disjoint(
        self,
    ) -> None:
        config = ValueTrainingConfig(
            epochs=100,
            learning_rate=0.04,
            seed=23,
            minimum_calibration_samples=4,
        )
        first = train_leaf_value(
            _training_examples(),
            _calibration_examples(),
            config=config,
        )
        second = train_leaf_value(
            tuple(reversed(_training_examples())),
            tuple(reversed(_calibration_examples())),
            config=config,
        )

        self.assertEqual(first, second)
        assert first.calibration is not None
        self.assertEqual(first.calibration.sample_count, 4)
        low = first.evaluate(
            SparseFeatures.from_mapping(
                {"leaf.board_advantage": -3.0}
            )
        )
        high = first.evaluate(
            SparseFeatures.from_mapping(
                {"leaf.board_advantage": 3.0}
            )
        )
        self.assertLess(low.raw_utility, high.raw_utility)
        assert low.calibrated_win_probability is not None
        assert high.calibrated_win_probability is not None
        self.assertLessEqual(
            low.calibrated_win_probability,
            high.calibrated_win_probability,
        )

    def test_terminal_result_takes_precedence_over_model_features(
        self,
    ) -> None:
        model = train_leaf_value(
            _training_examples(),
            _calibration_examples(),
            config=ValueTrainingConfig(
                epochs=20,
                minimum_calibration_samples=4,
            ),
        )
        irrelevant_features = SparseFeatures.from_mapping(
            {"anything": -999.0}
        )

        win = model.evaluate(
            irrelevant_features,
            terminal_utility=1.0,
        )
        loss = model.evaluate(
            irrelevant_features,
            terminal_utility=-1.0,
        )
        self.assertEqual(win.raw_utility, 1.0)
        self.assertEqual(win.calibrated_win_probability, 1.0)
        self.assertEqual(loss.raw_utility, -1.0)
        self.assertEqual(loss.calibrated_win_probability, 0.0)
        self.assertTrue(win.terminal)
        self.assertIn("terminal_precedence", win.diagnostics)

    def test_calibration_group_overlap_is_rejected(self) -> None:
        calibration = list(_calibration_examples())
        calibration[0] = _value_example(
            "cal-overlap",
            "train-a",
            -2.0,
            -0.8,
            outcome=-1.0,
        )

        with self.assertRaisesRegex(
            LearningContractError,
            "groups must be disjoint",
        ):
            train_leaf_value(
                _training_examples(),
                calibration,
                config=ValueTrainingConfig(
                    epochs=5,
                    minimum_calibration_samples=4,
                ),
            )


if __name__ == "__main__":
    unittest.main()
