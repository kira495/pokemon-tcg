"""Statistics module tests against known values (ADR-0009)."""

from __future__ import annotations

import unittest

from research.analysis.stats import (
    Stratum,
    newcombe_diff_ci,
    noninferiority_ok,
    stratified_bootstrap,
    stratified_delta,
    wilson_interval,
)


class WilsonTest(unittest.TestCase):
    def test_known_values(self) -> None:
        # Canonical check: 5/10 at 95% -> (0.2366, 0.7634)
        low, high = wilson_interval(5, 10)
        self.assertAlmostEqual(low, 0.2366, places=3)
        self.assertAlmostEqual(high, 0.7634, places=3)

    def test_extremes(self) -> None:
        low, high = wilson_interval(0, 20)
        self.assertEqual(low, 0.0)
        self.assertGreater(high, 0.0)
        low, high = wilson_interval(20, 20)
        self.assertLess(low, 1.0)
        self.assertEqual(high, 1.0)
        self.assertEqual(wilson_interval(0, 0), (0.0, 1.0))

    def test_invalid(self) -> None:
        with self.assertRaises(ValueError):
            wilson_interval(5, 4)


class NewcombeTest(unittest.TestCase):
    def test_sign_and_containment(self) -> None:
        delta, low, high = newcombe_diff_ci(30, 50, 20, 50)
        self.assertAlmostEqual(delta, 0.2)
        self.assertLess(low, delta)
        self.assertGreater(high, delta)
        self.assertGreater(high - low, 0.0)

    def test_zero_delta_contains_zero(self) -> None:
        _, low, high = newcombe_diff_ci(25, 50, 25, 50)
        self.assertLess(low, 0.0)
        self.assertGreater(high, 0.0)

    def test_large_n_tightens(self) -> None:
        _, low_small, high_small = newcombe_diff_ci(30, 50, 20, 50)
        _, low_big, high_big = newcombe_diff_ci(300, 500, 200, 500)
        self.assertGreater(low_big, low_small)
        self.assertLess(high_big, high_small)


class NoninferiorityTest(unittest.TestCase):
    def test_clear_pass_and_fail(self) -> None:
        # At 250/500 vs 250/500 the Newcombe diff CI half-width is ~6.2pts:
        # a 10pt margin is demonstrable, a 5pt margin is not.
        self.assertTrue(noninferiority_ok(250, 500, 250, 500, margin=0.10))
        self.assertFalse(noninferiority_ok(250, 500, 250, 500, margin=0.05))
        self.assertFalse(noninferiority_ok(10, 100, 50, 100, margin=0.05))

    def test_small_n_is_inconclusive_fail(self) -> None:
        # Equal tiny samples cannot rule out a 5pt deficit -> not non-inferior.
        # (This is the power-analysis point: insufficient n must not pass.)
        self.assertFalse(noninferiority_ok(3, 5, 3, 5, margin=0.05))
        self.assertFalse(noninferiority_ok(50, 100, 50, 100, margin=0.10))


class StratifiedTest(unittest.TestCase):
    def test_weighted_delta(self) -> None:
        strata = [
            Stratum("a", 0.5, 30, 50, 20, 50),   # +0.2
            Stratum("b", 0.5, 20, 50, 20, 50),   # 0.0
        ]
        result = stratified_delta(strata)
        self.assertAlmostEqual(result.delta, 0.1)
        self.assertLess(result.low, result.delta)
        self.assertGreater(result.high, result.delta)
        self.assertEqual(len(result.per_stratum), 2)

    def test_weights_normalized(self) -> None:
        strata = [
            Stratum("a", 2.0, 30, 50, 20, 50),
            Stratum("b", 2.0, 20, 50, 20, 50),
        ]
        self.assertAlmostEqual(stratified_delta(strata).delta, 0.1)

    def test_bootstrap_deterministic_and_sane(self) -> None:
        games = [
            {"stratum": "a", "win": 1.0 if i < 30 else 0.0} for i in range(50)
        ] + [
            {"stratum": "b", "win": 1.0 if i < 20 else 0.0} for i in range(50)
        ]
        point, low, high = stratified_bootstrap(
            games,
            stratum_key=lambda g: g["stratum"],
            weights={"a": 0.5, "b": 0.5},
            statistic=lambda g: g["win"],
            n_boot=500,
            seed=7,
        )
        self.assertAlmostEqual(point, 0.5)
        self.assertLess(low, point)
        self.assertGreater(high, point)
        again = stratified_bootstrap(
            games,
            stratum_key=lambda g: g["stratum"],
            weights={"a": 0.5, "b": 0.5},
            statistic=lambda g: g["win"],
            n_boot=500,
            seed=7,
        )
        self.assertEqual((point, low, high), again)


if __name__ == "__main__":
    unittest.main()
