"""Statistics against externally computed reference values."""

from __future__ import annotations

import math

import pytest

from pokemon_tcg_ai.arena.stats import (
    bradley_terry_strengths,
    newcombe_diff_ci,
    wilson_interval,
)


def test_wilson_interval_reference_values() -> None:
    # Published Wilson (1927) 95% intervals, four-decimal references.
    low, high = wilson_interval(8, 10)
    assert math.isclose(low, 0.4902, abs_tol=5e-4)
    assert math.isclose(high, 0.9433, abs_tol=5e-4)

    low, high = wilson_interval(0, 20)
    assert low == 0.0
    assert math.isclose(high, 0.1611, abs_tol=5e-4)

    assert wilson_interval(0, 0) == (0.0, 1.0)
    with pytest.raises(ValueError):
        wilson_interval(5, 4)


def test_wilson_interval_is_symmetric_around_half() -> None:
    low, high = wilson_interval(30, 100)
    mirrored_low, mirrored_high = wilson_interval(70, 100)
    assert math.isclose(low, 1 - mirrored_high, abs_tol=1e-12)
    assert math.isclose(high, 1 - mirrored_low, abs_tol=1e-12)


def test_newcombe_diff_ci_brackets_delta() -> None:
    delta, low, high = newcombe_diff_ci(56, 70, 48, 80)
    assert math.isclose(delta, 0.2, abs_tol=1e-12)
    assert low < delta < high
    assert -1.0 <= low and high <= 1.0
    assert newcombe_diff_ci(0, 0, 1, 2) == (0.0, -1.0, 1.0)


def test_bradley_terry_orders_transitive_results() -> None:
    strengths = bradley_terry_strengths(
        {
            ("a", "b"): (3.0, 1.0),
            ("b", "c"): (3.0, 1.0),
            ("a", "c"): (3.0, 1.0),
        }
    )
    assert strengths["a"] > strengths["b"] > strengths["c"]
    log_mean = sum(math.log(value) for value in strengths.values())
    assert math.isclose(log_mean, 0.0, abs_tol=1e-9)


def test_bradley_terry_symmetric_results_are_equal() -> None:
    strengths = bradley_terry_strengths(
        {("a", "b"): (2.0, 2.0), ("b", "c"): (2.0, 2.0), ("a", "c"): (2.0, 2.0)}
    )
    values = list(strengths.values())
    assert all(math.isclose(value, 1.0, abs_tol=1e-6) for value in values)


def test_bradley_terry_survives_undefeated_players() -> None:
    strengths = bradley_terry_strengths({("a", "b"): (4.0, 0.0)})
    assert strengths["a"] > strengths["b"] > 0.0
    assert math.isfinite(strengths["a"])


def test_bradley_terry_ignores_mirrors_and_rejects_negatives() -> None:
    assert bradley_terry_strengths({("a", "a"): (1.0, 1.0)}) == {}
    with pytest.raises(ValueError):
        bradley_terry_strengths({("a", "b"): (-1.0, 1.0)})
