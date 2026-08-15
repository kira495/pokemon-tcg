"""Pure-stdlib tournament statistics.

``wilson_interval`` and ``newcombe_diff_ci`` are adapted from the retired
``origin/v1:research/analysis/stats.py`` (ADR-0009) with identical math;
``bradley_terry_strengths`` is new (minorization-maximization fit).

The stratified layer below — ``Stratum``, ``stratified_delta``,
``noninferiority_ok``, ``stratified_bootstrap`` — is the rest of that same
module, ported unchanged.  It exists because a single aggregate win rate is a
bad promotion metric here: the local field has strong rock-paper-scissors
structure (alakazam finishes 11th overall yet beats crustle 0.760), so a
candidate can gain on the mean while collapsing in one matchup.  Fixed-weight
strata plus a per-stratum non-inferiority floor is what catches that.

Every interval here assumes independent arms.  CABT exposes no simulator seed,
so seat-swapped pairs are matched labels, not common random numbers, and no
paired-variance reduction is available.
"""

from __future__ import annotations

import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass

Z_95 = 1.959963984540054

#: Default non-inferiority margin: a candidate may not be worse than the
#: baseline by 5 points in any single stratum, however good the aggregate.
DEFAULT_NONINFERIORITY_MARGIN = 0.05


def wilson_interval(
    successes: int,
    total: int,
    z: float = Z_95,
) -> tuple[float, float]:
    """Wilson score interval for a binomial proportion."""

    if total <= 0:
        return (0.0, 1.0)
    if not 0 <= successes <= total:
        raise ValueError(f"successes {successes} outside [0, {total}]")
    p = successes / total
    z2 = z * z
    denom = 1.0 + z2 / total
    center = (p + z2 / (2 * total)) / denom
    margin = (z / denom) * math.sqrt(
        p * (1 - p) / total + z2 / (4 * total * total)
    )
    return (max(0.0, center - margin), min(1.0, center + margin))


def newcombe_diff_ci(
    successes_a: int,
    total_a: int,
    successes_b: int,
    total_b: int,
    z: float = Z_95,
) -> tuple[float, float, float]:
    """Newcombe hybrid score CI for p_a - p_b as (delta, low, high)."""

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


def bradley_terry_strengths(
    pair_scores: Mapping[tuple[str, str], tuple[float, float]],
    *,
    iterations: int = 500,
    tolerance: float = 1e-10,
    smoothing: float = 0.1,
) -> dict[str, float]:
    """Fit Bradley-Terry strengths from pairwise score totals.

    ``pair_scores[(a, b)] = (score_a, score_b)`` are non-negative game
    scores between the two players (a draw contributes 0.5 to each side).
    ``smoothing`` adds a virtual split game to every observed pairing so
    undefeated or winless players keep finite strengths.  Strengths are
    normalized to a geometric mean of 1; only relative ratios matter.
    """

    players: set[str] = set()
    totals: dict[tuple[str, str], tuple[float, float]] = {}
    for (a, b), (score_a, score_b) in pair_scores.items():
        if a == b:
            continue  # mirror matches carry no relative-strength signal
        if score_a < 0 or score_b < 0:
            raise ValueError("pair scores must be non-negative")
        key = (a, b) if a < b else (b, a)
        first, second = (
            (score_a, score_b) if a < b else (score_b, score_a)
        )
        old_first, old_second = totals.get(key, (0.0, 0.0))
        totals[key] = (
            old_first + first + smoothing / 2,
            old_second + second + smoothing / 2,
        )
        players.update((a, b))
    if not players:
        return {}

    strengths = {player: 1.0 for player in sorted(players)}
    wins = {player: 0.0 for player in strengths}
    for (a, b), (score_a, score_b) in totals.items():
        wins[a] += score_a
        wins[b] += score_b

    for _ in range(iterations):
        updated: dict[str, float] = {}
        for player in strengths:
            denominator = 0.0
            for (a, b), (score_a, score_b) in totals.items():
                if player not in (a, b):
                    continue
                opponent = b if player == a else a
                games = score_a + score_b
                denominator += games / (
                    strengths[player] + strengths[opponent]
                )
            if denominator <= 0.0:
                updated[player] = strengths[player]
            else:
                updated[player] = wins[player] / denominator
        log_mean = math.fsum(
            math.log(value) for value in updated.values()
        ) / len(updated)
        scale = math.exp(-log_mean)
        updated = {
            player: value * scale for player, value in updated.items()
        }
        shift = max(
            abs(updated[player] - strengths[player])
            for player in strengths
        )
        strengths = updated
        if shift < tolerance:
            break
    return strengths


@dataclass(frozen=True)
class Stratum:
    """One stratum's counts for the candidate and the baseline arm."""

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
    per_stratum: tuple[Mapping[str, object], ...]


def stratified_delta(
    strata: Sequence[Stratum],
    z: float = Z_95,
) -> StratifiedResult:
    """Fixed-weight stratified difference of win rates with a combined CI.

    Weights are normalized to sum to 1.  The combined interval uses the
    weighted normal-approximation variance; cross-check it against
    ``stratified_bootstrap`` at any promotion point.
    """

    if not strata:
        raise ValueError("no strata")
    total_weight = math.fsum(stratum.weight for stratum in strata)
    if total_weight <= 0:
        raise ValueError("stratum weights must sum to > 0")

    delta = 0.0
    variance = 0.0
    per_stratum: list[Mapping[str, object]] = []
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
    margin: float = DEFAULT_NONINFERIORITY_MARGIN,
    z: float = Z_95,
) -> bool:
    """One-sided non-inferiority: reject "candidate worse by >= margin".

    True when the lower bound of the two-sided Newcombe CI for
    candidate - baseline lies above ``-margin``, i.e. the one-sided test at
    alpha = 1 - Phi(z) rejects delta <= -margin.
    """

    _, low, _ = newcombe_diff_ci(
        candidate_wins, candidate_games, baseline_wins, baseline_games, z
    )
    return low > -margin


def stratified_bootstrap(
    games: Sequence[Mapping[str, object]],
    stratum_key: Callable[[Mapping[str, object]], str],
    weights: Mapping[str, float],
    statistic: Callable[[Mapping[str, object]], float],
    n_boot: int = 2000,
    seed: int = 0,
    z: float = Z_95,
) -> tuple[float, float, float]:
    """Game-clustered stratified bootstrap of a weighted mean statistic.

    Resamples whole games within each stratum with replacement, so any
    within-game correlation is carried rather than averaged away.  Returns
    ``(point_estimate, low, high)`` as a percentile interval matched to ``z``.
    """

    by_stratum: dict[str, list[Mapping[str, object]]] = {}
    for game in games:
        by_stratum.setdefault(stratum_key(game), []).append(game)
    if not by_stratum:
        raise ValueError("no games")

    total_weight = math.fsum(weights.get(name, 0.0) for name in by_stratum)
    if total_weight <= 0:
        raise ValueError("no positive weights for observed strata")

    def weighted_stat(sample: Mapping[str, list[Mapping[str, object]]]) -> float:
        value = 0.0
        for name, members in sample.items():
            weight = weights.get(name, 0.0) / total_weight
            if members and weight > 0:
                value += (
                    weight
                    * math.fsum(statistic(game) for game in members)
                    / len(members)
                )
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
    alpha = 2.0 * (1.0 - normal_cdf(z))
    low_index = int((alpha / 2.0) * n_boot)
    high_index = min(n_boot - 1, int((1.0 - alpha / 2.0) * n_boot))
    return (point, draws[low_index], draws[high_index])


def normal_cdf(z: float) -> float:
    """Standard normal CDF."""

    return 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


__all__ = [
    "DEFAULT_NONINFERIORITY_MARGIN",
    "Stratum",
    "StratifiedResult",
    "Z_95",
    "bradley_terry_strengths",
    "newcombe_diff_ci",
    "noninferiority_ok",
    "normal_cdf",
    "stratified_bootstrap",
    "stratified_delta",
    "wilson_interval",
]
