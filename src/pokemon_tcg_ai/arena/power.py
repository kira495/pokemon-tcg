"""Monte-Carlo power sizing for the promotion gate.

Ported from ``v1:research/analysis/power.py`` with its defaults intact.

Two properties matter more than the arithmetic:

**Independent arms.**  CABT exposes no simulator seed, so the two arms cannot
share common random numbers and no paired-variance reduction is available.
Seat-swapped jobs in a manifest are matched *labels* only.  Everything here
draws the arms independently, which is the honest — and more expensive —
model.

**Size before you look.**  The schedule is frozen at the *preregistered*
minimum worthwhile effect, before any confirmation result is examined.
Sizing from an observed interim estimate turns the gate into a search for a
threshold that the data already passes.  If :func:`required_schedule` reports
``affordable: False``, the answer is to improve the candidate or seek a bigger
budget — not to shrink the effect until it fits.
"""

from __future__ import annotations

import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from .promotion import (
    CATEGORY_CANDIDATE_AGENT_ERROR,
    CATEGORY_CLEAN,
    CATEGORY_OPPONENT_ERROR_WIN,
    classify_game,
    iut_promotion_gate,
    stratum_key,
)
from .stats import Stratum

DEFAULT_SIMULATIONS = 2000
DEFAULT_MARGIN = 0.05
DEFAULT_TARGET_POWER = 0.8
DEFAULT_SEED = 20260815


@dataclass(frozen=True)
class StratumAssumptions:
    """One stratum's simulation inputs."""

    name: str
    baseline_win_rate: float
    decidable_yield: float
    scheduled_games: int

    def scaled(self, factor: float) -> "StratumAssumptions":
        return StratumAssumptions(
            self.name,
            self.baseline_win_rate,
            self.decidable_yield,
            max(1, round(self.scheduled_games * factor)),
        )


def estimate_stratum_history(
    rows: Sequence[Mapping[str, Any]],
    *,
    candidate_role: str = "a",
) -> dict[str, dict[str, Any]]:
    """Per-stratum decidable yield and win rate from recorded arena rows.

    Contract for this extractor: run over a recorded campaign it must
    reproduce that campaign's decidable yields and win rates exactly.
    """

    table: dict[str, dict[str, int]] = {}
    for row in rows:
        key = stratum_key(row, candidate_role=candidate_role)
        entry = table.setdefault(key, {"scheduled": 0, "decidable": 0, "wins": 0})
        entry["scheduled"] += 1
        classified = classify_game(row, candidate_role=candidate_role)
        if classified["category"] in {
            CATEGORY_CLEAN,
            CATEGORY_OPPONENT_ERROR_WIN,
            CATEGORY_CANDIDATE_AGENT_ERROR,
        }:
            entry["decidable"] += 1
            if classified["won"]:
                entry["wins"] += 1
    return {
        key: {
            "scheduled": entry["scheduled"],
            "decidable": entry["decidable"],
            "wins": entry["wins"],
            "decidable_yield": (
                entry["decidable"] / entry["scheduled"] if entry["scheduled"] else 0.0
            ),
            "win_rate_decidable": (
                entry["wins"] / entry["decidable"] if entry["decidable"] else None
            ),
        }
        for key, entry in sorted(table.items())
    }


def _draw_arm(
    rng: random.Random,
    scheduled: int,
    yield_rate: float,
    win_rate: float,
) -> tuple[int, int]:
    games = sum(1 for _ in range(scheduled) if rng.random() < yield_rate)
    wins = sum(1 for _ in range(games) if rng.random() < win_rate)
    return wins, games


def simulate_power(
    assumptions: Sequence[StratumAssumptions],
    effect: float,
    *,
    margin: float = DEFAULT_MARGIN,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    """Power of the complete gate at the given per-stratum schedule.

    Candidate win rate per stratum is ``baseline + effect`` (clipped); both
    arms are drawn independently and realized game counts are binomial in the
    decidable yield.
    """

    if not assumptions:
        raise ValueError("no strata")
    rng = random.Random(seed)
    decisions: dict[str, int] = {}
    empty_arm = 0
    for _ in range(simulations):
        strata: list[Stratum] = []
        degenerate = False
        for item in assumptions:
            candidate_rate = min(1.0, max(0.0, item.baseline_win_rate + effect))
            candidate_wins, candidate_games = _draw_arm(
                rng, item.scheduled_games, item.decidable_yield, candidate_rate
            )
            baseline_wins, baseline_games = _draw_arm(
                rng, item.scheduled_games, item.decidable_yield, item.baseline_win_rate
            )
            if candidate_games == 0 or baseline_games == 0:
                degenerate = True
                break
            strata.append(
                Stratum(
                    name=item.name,
                    weight=1.0,
                    candidate_wins=candidate_wins,
                    candidate_games=candidate_games,
                    baseline_wins=baseline_wins,
                    baseline_games=baseline_games,
                )
            )
        if degenerate:
            empty_arm += 1
            decisions["empty_stratum_arm"] = decisions.get("empty_stratum_arm", 0) + 1
            continue
        decision = iut_promotion_gate(strata, noninferiority_margin=margin)["decision"]
        decisions[decision] = decisions.get(decision, 0) + 1
    return {
        "effect": effect,
        "margin": margin,
        "simulations": simulations,
        "seed": seed,
        "power": decisions.get("promoted", 0) / simulations,
        "decisions": dict(sorted(decisions.items())),
        "empty_stratum_arm_rate": empty_arm / simulations,
        "schedule": {
            item.name: {
                "scheduled_games": item.scheduled_games,
                "baseline_win_rate": item.baseline_win_rate,
                "decidable_yield": item.decidable_yield,
                "expected_decidable_games": round(
                    item.scheduled_games * item.decidable_yield, 1
                ),
            }
            for item in assumptions
        },
    }


def required_schedule(
    assumptions: Sequence[StratumAssumptions],
    effect: float,
    *,
    target_power: float = DEFAULT_TARGET_POWER,
    margin: float = DEFAULT_MARGIN,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = DEFAULT_SEED,
    max_factor: float = 64.0,
) -> dict[str, Any]:
    """Smallest uniform scaling of the base allocation meeting the target.

    Doubles the scale factor until power reaches ``target_power``, then
    binary-searches the interval.  An unaffordable verdict is a stop sign, not
    an invitation to lower the effect.
    """

    def power_at(factor: float) -> dict[str, Any]:
        scaled = [item.scaled(factor) for item in assumptions]
        return simulate_power(
            scaled, effect, margin=margin, simulations=simulations, seed=seed
        )

    low, high = 0.0, 1.0
    report = power_at(high)
    while report["power"] < target_power:
        low, high = high, high * 2
        if high > max_factor:
            return {
                "affordable": False,
                "target_power": target_power,
                "max_factor_tried": high / 2,
                "power_at_max": report["power"],
                "verdict": (
                    "unaffordable at the preregistered effect — do not shrink "
                    "the effect to fit; improve the candidate or seek budget"
                ),
            }
        report = power_at(high)

    for _ in range(6):  # ~1.5% factor resolution
        mid = (low + high) / 2
        mid_report = power_at(mid)
        if mid_report["power"] >= target_power:
            high, report = mid, mid_report
        else:
            low = mid
    return {
        "affordable": True,
        "target_power": target_power,
        "scale_factor": round(high, 4),
        "power_report": report,
        "total_scheduled_games_both_arms": 2
        * sum(item["scheduled_games"] for item in report["schedule"].values()),
    }


__all__ = [
    "DEFAULT_MARGIN",
    "DEFAULT_SEED",
    "DEFAULT_SIMULATIONS",
    "DEFAULT_TARGET_POWER",
    "StratumAssumptions",
    "estimate_stratum_history",
    "required_schedule",
    "simulate_power",
]
