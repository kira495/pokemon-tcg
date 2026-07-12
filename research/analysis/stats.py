"""Statistics for policy comparison (ADR-0009). Pure stdlib.

Provides Wilson score intervals, Newcombe hybrid intervals for a difference
of proportions, a fixed-weight stratified aggregate with CI, a game-level
stratified bootstrap cross-check, and the one-sided non-inferiority test used
by the intersection-union promotion gate.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass


Z_95 = 1.959963984540054


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""
    if total <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= total:
        raise ValueError(f"successes {successes} outside [0, {total}]")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2 * total)) / denom
    margin = (z / denom) * math.sqrt(p * (1 - p) / total + z2 / (4 * total * total))
    return (max(0.0, center - margin), min(1.0, center + margin))


def newcombe_diff_ci(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int,
    z: float = Z_95,
) -> tuple[float, float, float]:
    """Newcombe hybrid score CI for p_a - p_b. Returns (delta, low, high)."""
    if total_a <= 0 or total_b <= 0:
        return (0.0, -1.0, 1.0)
    p_a = successes_a / total_a
    p_b = successes_b / total_b
    low_a, high_a = wilson_interval(successes_a, total_a, z)
    low_b, high_b = wilson_interval(successes_b, total_b, z)
    delta = p_a - p_b
    low = delta - math.sqrt((p_a - low_a) ** 2 + (high_b - p_b) ** 2)
    high = delta + math.sqrt((high_a - p_a) ** 2 + (p_b - low_b) ** 2)
    return (delta, max(-1.0, low), min(1.0, high))


@dataclass(frozen=True)
class Stratum:
    """One primary stratum's counts for candidate and baseline."""

    name: str
    weight: float
    candidate_wins: int
    candidate_games: int
    baseline_wins: int
    baseline_games: int


@dataclass(frozen=True)
class StratifiedResult:
    delta: float
    low: float
    high: float
    per_stratum: tuple[dict, ...]


def stratified_delta(strata: Sequence[Stratum], z: float = Z_95) -> StratifiedResult:
    """Fixed-weight stratified difference of win rates with a combined CI.

    Weights are normalized to sum to 1. The combined CI uses the weighted
    normal-approximation variance; cross-check with ``stratified_bootstrap``
    at promotion points.
    """
    if not strata:
        raise ValueError("no strata")
    total_weight = sum(stratum.weight for stratum in strata)
    if total_weight <= 0:
        raise ValueError("stratum weights must sum to > 0")

    delta = 0.0
    variance = 0.0
    per_stratum: list[dict] = []
    for stratum in strata:
        weight = stratum.weight / total_weight
        stratum_delta, stratum_low, stratum_high = newcombe_diff_ci(
            stratum.candidate_wins,
            stratum.candidate_games,
            stratum.baseline_wins,
            stratum.baseline_games,
            z,
        )
        delta += weight * stratum_delta
        p_c = stratum.candidate_wins / max(1, stratum.candidate_games)
        p_b = stratum.baseline_wins / max(1, stratum.baseline_games)
        variance += (weight**2) * (
            p_c * (1 - p_c) / max(1, stratum.candidate_games)
            + p_b * (1 - p_b) / max(1, stratum.baseline_games)
        )
        per_stratum.append(
            {
                "name": stratum.name,
                "weight": weight,
                "delta": stratum_delta,
                "low": stratum_low,
                "high": stratum_high,
                "candidate": (stratum.candidate_wins, stratum.candidate_games),
                "baseline": (stratum.baseline_wins, stratum.baseline_games),
            }
        )
    margin = z * math.sqrt(variance)
    return StratifiedResult(
        delta=delta,
        low=delta - margin,
        high=delta + margin,
        per_stratum=tuple(per_stratum),
    )


def noninferiority_ok(
    candidate_wins: int,
    candidate_games: int,
    baseline_wins: int,
    baseline_games: int,
    margin: float = 0.05,
    z: float = Z_95,
) -> bool:
    """One-sided non-inferiority: reject "candidate worse by >= margin".

    True when the lower bound of the (two-sided z) Newcombe CI for
    candidate - baseline lies above -margin, i.e. the one-sided test at
    alpha = (1 - Phi(z)) rejects delta <= -margin.
    """
    _, low, _ = newcombe_diff_ci(
        candidate_wins, candidate_games, baseline_wins, baseline_games, z
    )
    return low > -margin


def stratified_bootstrap(
    games: Sequence[Mapping],
    stratum_key: Callable[[Mapping], str],
    weights: Mapping[str, float],
    statistic: Callable[[Mapping], float],
    n_boot: int = 2000,
    seed: int = 0,
    z: float = Z_95,
) -> tuple[float, float, float]:
    """Game-level stratified bootstrap of a weighted mean statistic.

    Resamples games within each stratum with replacement; returns
    (point_estimate, low, high) percentile interval matched to ``z``.
    """
    by_stratum: dict[str, list[Mapping]] = {}
    for game in games:
        by_stratum.setdefault(stratum_key(game), []).append(game)
    if not by_stratum:
        raise ValueError("no games")

    total_weight = sum(weights.get(name, 0.0) for name in by_stratum)
    if total_weight <= 0:
        raise ValueError("no positive weights for observed strata")

    def weighted_stat(sample: Mapping[str, list[Mapping]]) -> float:
        value = 0.0
        for name, members in sample.items():
            weight = weights.get(name, 0.0) / total_weight
            if members and weight > 0:
                value += weight * sum(statistic(game) for game in members) / len(members)
        return value

    point = weighted_stat(by_stratum)
    rng = random.Random(seed)
    draws: list[float] = []
    for _ in range(n_boot):
        resampled = {
            name: [members[rng.randrange(len(members))] for _ in members]
            for name, members in by_stratum.items()
        }
        draws.append(weighted_stat(resampled))
    draws.sort()
    alpha = 2.0 * (1.0 - _phi(z))
    low_index = int((alpha / 2.0) * n_boot)
    high_index = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return (point, draws[low_index], draws[high_index])


def _phi(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def clopper_pearson_interval(
    successes: int, total: int, alpha: float = 0.05
) -> tuple[float, float]:
    """Exact (Clopper–Pearson) binomial CI. Research-side only: uses scipy,
    which is allowed offline but never shipped in the Kaggle bundle."""
    if total <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= total:
        raise ValueError(f"successes {successes} outside [0, {total}]")
    from scipy.stats import beta

    low = 0.0 if successes == 0 else float(beta.ppf(alpha / 2, successes, total - successes + 1))
    high = 1.0 if successes == total else float(beta.ppf(1 - alpha / 2, successes + 1, total - successes))
    return (low, high)


__all__ = [
    "Stratum",
    "StratifiedResult",
    "Z_95",
    "clopper_pearson_interval",
    "newcombe_diff_ci",
    "noninferiority_ok",
    "stratified_bootstrap",
    "stratified_delta",
    "wilson_interval",
]
