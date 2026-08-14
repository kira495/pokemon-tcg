"""Pure-stdlib tournament statistics.

``wilson_interval`` and ``newcombe_diff_ci`` are adapted from the retired
``origin/v1:research/analysis/stats.py`` (ADR-0009) with identical math;
``bradley_terry_strengths`` is new (minorization-maximization fit).
"""

from __future__ import annotations

import math
from collections.abc import Mapping

Z_95 = 1.959963984540054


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


__all__ = [
    "Z_95",
    "bradley_terry_strengths",
    "newcombe_diff_ci",
    "wilson_interval",
]
