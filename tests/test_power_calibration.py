"""Power + calibration tooling validation (R5 Step 4, ADR-0013 §4).

Exit criteria for the step: the yield extractor reproduces recorded
campaign yields exactly, and the calibration simulator behaves correctly on
synthetic cases with known rates.
"""

from __future__ import annotations

import json
import unittest
from pathlib import Path

from research.analysis.power import (
    StratumAssumptions,
    assumptions_from_history,
    estimate_stratum_history,
    required_schedule,
    simulate_power,
)
from research.analysis.stats import clopper_pearson_interval
from scripts.calibrate_promotion_gate import simulate_planned_regime


ROOT = Path(__file__).resolve().parents[1]
R3_FIXTURE = ROOT / "tests" / "fixtures" / "r3_gate_regression" / "games.json"


def _r3_games() -> list[dict]:
    return json.loads(R3_FIXTURE.read_text(encoding="utf-8"))["games"]


class YieldExtractorTest(unittest.TestCase):
    def test_reproduces_the_recorded_r3_campaign_exactly(self) -> None:
        history = estimate_stratum_history(_r3_games())
        expected = {
            "mega_abomasnow_ex/seat0": (25, 25, 1.0, 22 / 25),
            "mega_abomasnow_ex/seat1": (25, 25, 1.0, 23 / 25),
            "mega_lucario_ex/seat0": (25, 25, 1.0, 12 / 25),
            "mega_lucario_ex/seat1": (25, 25, 1.0, 11 / 25),
        }
        self.assertEqual(sorted(history), sorted(expected))
        for name, (scheduled, decidable, yield_rate, win_rate) in expected.items():
            row = history[name]
            self.assertEqual(row["scheduled"], scheduled, name)
            self.assertEqual(row["decidable"], decidable, name)
            self.assertEqual(row["decidable_yield"], yield_rate, name)
            self.assertAlmostEqual(row["win_rate_decidable"], win_rate, msg=name)

    def test_infrastructure_invalid_games_reduce_yield(self) -> None:
        games = _r3_games()[:10] + [
            {
                "opponent_id": "mega_abomasnow_ex",
                "candidate_player_index": 0,
                "candidate_result": "runner_error",
                "winner": "error",
                "winner_reason": "runner_error",
                "error": "boom",
            }
        ] * 5
        history = estimate_stratum_history(games)
        row = history["mega_abomasnow_ex/seat0"]
        self.assertEqual(row["scheduled"], 15)
        self.assertEqual(row["decidable"], 10)
        self.assertAlmostEqual(row["decidable_yield"], 10 / 15)


class PowerSimulationTest(unittest.TestCase):
    ASSUMPTIONS = [
        StratumAssumptions("a/seat0", 0.45, 0.9, 100),
        StratumAssumptions("a/seat1", 0.50, 0.9, 100),
    ]

    def test_zero_effect_power_is_the_false_promotion_rate(self) -> None:
        report = simulate_power(self.ASSUMPTIONS, 0.0, simulations=400, seed=7)
        self.assertLessEqual(report["power"], 0.05)

    def test_power_is_monotone_in_effect_and_deterministic(self) -> None:
        small = simulate_power(self.ASSUMPTIONS, 0.05, simulations=400, seed=7)
        large = simulate_power(self.ASSUMPTIONS, 0.25, simulations=400, seed=7)
        self.assertLess(small["power"], large["power"])
        self.assertGreater(large["power"], 0.9)
        again = simulate_power(self.ASSUMPTIONS, 0.25, simulations=400, seed=7)
        self.assertEqual(large, again)

    def test_required_schedule_scales_until_target(self) -> None:
        base = [
            StratumAssumptions("a/seat0", 0.45, 1.0, 10),
            StratumAssumptions("a/seat1", 0.50, 1.0, 10),
        ]
        result = required_schedule(base, 0.15, target_power=0.8, simulations=300, seed=7)
        self.assertTrue(result["affordable"])
        self.assertGreaterEqual(result["power_report"]["power"], 0.8)
        self.assertGreater(result["scale_factor"], 1.0)

    def test_unaffordable_effect_stops_instead_of_shrinking(self) -> None:
        base = [StratumAssumptions("a/seat0", 0.50, 1.0, 4)]
        result = required_schedule(
            base, 0.01, target_power=0.9, simulations=200, seed=7, max_factor=4.0
        )
        self.assertFalse(result["affordable"])
        self.assertIn("do not shrink the effect", result["verdict"])

    def test_yield_feeds_realized_games(self) -> None:
        report = simulate_power(
            [StratumAssumptions("a/seat0", 0.5, 0.2, 100)], 0.1, simulations=50, seed=7
        )
        self.assertEqual(
            report["schedule"]["a/seat0"]["expected_decidable_games"], 20.0
        )

    def test_history_to_assumptions_round_trip(self) -> None:
        history = estimate_stratum_history(_r3_games())
        assumptions = assumptions_from_history(history, scheduled_games=40)
        self.assertEqual(len(assumptions), 4)
        self.assertEqual({a.scheduled_games for a in assumptions}, {40})
        with self.assertRaises(ValueError):
            assumptions_from_history(history, scheduled_games=40, strata=["nope/seat0"])


class CalibrationTest(unittest.TestCase):
    def test_planned_regime_null_holds_the_target_on_synthetic_rates(self) -> None:
        report = simulate_planned_regime(
            win_rates={"a/seat0": 0.5, "a/seat1": 0.45},
            per_stratum_n={"a/seat0": 100, "a/seat1": 100},
            simulations=1000,
            margin=0.05,
            seed=11,
        )
        self.assertEqual(report["mode"], "planned_regime_iid_null")
        self.assertLessEqual(report["false_promotion_rate"], 0.05)
        low, high = report["false_promotion_rate_ci95_clopper_pearson"]
        self.assertLessEqual(low, report["false_promotion_rate"])
        self.assertGreaterEqual(high, report["false_promotion_rate"])
        self.assertEqual(report["binding_rule"], "point_estimate_leq_target")

    def test_planned_regime_is_deterministic_per_seed(self) -> None:
        kwargs = dict(
            win_rates={"a/seat0": 0.5},
            per_stratum_n={"a/seat0": 50},
            simulations=500,
            margin=0.05,
        )
        self.assertEqual(
            simulate_planned_regime(seed=11, **kwargs),
            simulate_planned_regime(seed=11, **kwargs),
        )
        self.assertNotEqual(
            simulate_planned_regime(seed=11, **kwargs)["decisions"],
            simulate_planned_regime(seed=12, **kwargs)["decisions"],
        )

    def test_planned_regime_requires_rates_for_every_stratum(self) -> None:
        with self.assertRaises(SystemExit):
            simulate_planned_regime(
                win_rates={"a/seat0": 0.5},
                per_stratum_n={"a/seat0": 50, "b/seat0": 50},
                simulations=10,
                margin=0.05,
                seed=1,
            )


class ClopperPearsonTest(unittest.TestCase):
    def test_edge_cases_and_known_value(self) -> None:
        self.assertEqual(clopper_pearson_interval(0, 100)[0], 0.0)
        self.assertEqual(clopper_pearson_interval(100, 100)[1], 1.0)
        low, high = clopper_pearson_interval(5, 100)
        self.assertAlmostEqual(low, 0.0164, places=3)
        self.assertAlmostEqual(high, 0.1128, places=3)


if __name__ == "__main__":
    unittest.main()
