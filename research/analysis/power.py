"""Power analysis for the intersection-union promotion gate (R5 Step 4).

Simulates the COMPLETE gate — stratified aggregate CI-low > 0 AND per-stratum
one-sided non-inferiority — under per-stratum assumptions, with candidate and
baseline as INDEPENDENT arms (CABT randomness is not seed-controlled, so no
paired-seed variance reduction exists).

Inputs (ADR-0013 §4): per-stratum baseline win rates, decidable-game yield,
scheduled games, the non-inferiority margin, and the assumed game-level
effect. The effect passed as ``--effect`` must be the PREREGISTERED minimum
worthwhile effect; observed interim estimates belong only in the
``--sensitivity`` list and can never replace the target effect to make a
schedule affordable. Route exposure is deliberately NOT an input — exposure
is an independent admission gate, not a power lever.

"Decidable" follows gate_logic_version iut.v2: reward-decided games plus
verified opponent-error wins plus candidate-error losses; only
infrastructure-invalid games are lost to yield.
"""

from __future__ import annotations

import json
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

if __name__ == "__main__":  # direct-script bootstrap must precede package imports
    import sys as _sys

    _root = Path(__file__).resolve().parents[2]
    for _p in (str(_root), str(_root / "src")):
        if _p not in _sys.path:
            _sys.path.insert(0, _p)

from research.analysis.failure_taxonomy import (
    CATEGORY_CANDIDATE_AGENT_ERROR,
    CATEGORY_CLEAN,
    CATEGORY_OPPONENT_ERROR_WIN,
    classify_game,
    stratum_key,
)
from research.analysis.promotion import iut_promotion_gate
from research.analysis.stats import Stratum


DEFAULT_SIMULATIONS = 2000
DEFAULT_MARGIN = 0.05
DEFAULT_TARGET_POWER = 0.8


@dataclass(frozen=True)
class StratumAssumptions:
    """One primary stratum's simulation inputs."""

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


def estimate_stratum_history(games: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, Any]]:
    """Per-stratum decidable yield and decidable-game win rate from records.

    The validation contract for this extractor: run over a recorded campaign,
    it must reproduce that campaign's decidable yields and win rates exactly.
    """
    table: dict[str, dict[str, int]] = {}
    for game in games:
        key = stratum_key(game)
        if key is None:
            continue
        row = table.setdefault(key, {"scheduled": 0, "decidable": 0, "wins": 0})
        row["scheduled"] += 1
        category = classify_game(game)["category"]
        if category == CATEGORY_OPPONENT_ERROR_WIN:
            row["decidable"] += 1
            row["wins"] += 1
        elif category == CATEGORY_CANDIDATE_AGENT_ERROR:
            row["decidable"] += 1
        elif category == CATEGORY_CLEAN:
            row["decidable"] += 1
            if game.get("candidate_result") == "clean_win":
                row["wins"] += 1
    return {
        key: {
            "scheduled": row["scheduled"],
            "decidable": row["decidable"],
            "decidable_yield": row["decidable"] / row["scheduled"] if row["scheduled"] else None,
            "win_rate_decidable": row["wins"] / row["decidable"] if row["decidable"] else None,
        }
        for key, row in sorted(table.items())
    }


def _draw_arm(rng: random.Random, scheduled: int, yield_rate: float, win_rate: float) -> tuple[int, int]:
    games = sum(1 for _ in range(scheduled) if rng.random() < yield_rate)
    wins = sum(1 for _ in range(games) if rng.random() < win_rate)
    return wins, games


def simulate_power(
    assumptions: Sequence[StratumAssumptions],
    effect: float,
    *,
    margin: float = DEFAULT_MARGIN,
    simulations: int = DEFAULT_SIMULATIONS,
    seed: int = 20260712,
) -> dict[str, Any]:
    """Power of the complete IUT gate at the given per-stratum schedule.

    Candidate win rate per stratum is ``baseline + effect`` (clipped);
    both arms drawn independently, realized game counts binomial in the
    decidable yield.
    """
    if not assumptions:
        raise ValueError("no strata")
    rng = random.Random(seed)
    decisions: dict[str, int] = {}
    empty_arm = 0
    for _ in range(simulations):
        strata = []
        degenerate = False
        for item in assumptions:
            candidate_rate = min(1.0, max(0.0, item.baseline_win_rate + effect))
            cw, cg = _draw_arm(rng, item.scheduled_games, item.decidable_yield, candidate_rate)
            bw, bg = _draw_arm(rng, item.scheduled_games, item.decidable_yield, item.baseline_win_rate)
            if cg == 0 or bg == 0:
                degenerate = True
                break
            strata.append(Stratum(item.name, 1.0, cw, cg, bw, bg))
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
                "expected_decidable_games": round(item.scheduled_games * item.decidable_yield, 1),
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
    seed: int = 20260712,
    max_factor: float = 64.0,
) -> dict[str, Any]:
    """Smallest uniform scaling of the base allocation that meets the target.

    Doubles the scale factor until the gate's power reaches ``target_power``,
    then binary-searches the interval. Returns the scaled schedule and its
    simulated power report (or the unaffordability verdict if even
    ``max_factor`` falls short — in which case STOP and return to model
    improvement rather than shrinking the effect; ADR-0013 §4).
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
                    "the effect to fit; improve the model or seek authorization"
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


def assumptions_from_history(
    history: Mapping[str, Mapping[str, Any]],
    *,
    scheduled_games: int,
    strata: Sequence[str] | None = None,
) -> list[StratumAssumptions]:
    names = list(strata) if strata is not None else sorted(history)
    missing = [name for name in names if name not in history]
    if missing:
        raise ValueError(f"no historical estimates for strata: {missing}")
    return [
        StratumAssumptions(
            name=name,
            baseline_win_rate=float(history[name]["win_rate_decidable"]),
            decidable_yield=float(history[name]["decidable_yield"]),
            scheduled_games=scheduled_games,
        )
        for name in names
    ]


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Power analysis for the IUT promotion gate.")
    parser.add_argument(
        "--history-run",
        type=Path,
        action="append",
        required=True,
        help="Run dir(s) with games.jsonl / battle_*/meta.json for baseline rate + yield estimation.",
    )
    parser.add_argument("--candidate-agent", default=None)
    parser.add_argument(
        "--effect",
        type=float,
        required=True,
        help="PREREGISTERED minimum worthwhile game-level effect (ADR-0013 §4).",
    )
    parser.add_argument(
        "--sensitivity",
        type=float,
        nargs="*",
        default=[],
        help="Additional effects for sensitivity reporting only.",
    )
    parser.add_argument("--games-per-stratum", type=int, default=25, help="Base allocation per arm.")
    parser.add_argument("--target-power", type=float, default=DEFAULT_TARGET_POWER)
    parser.add_argument("--margin", type=float, default=DEFAULT_MARGIN)
    parser.add_argument("--simulations", type=int, default=DEFAULT_SIMULATIONS)
    parser.add_argument("--seed", type=int, default=20260712)
    parser.add_argument(
        "--strata",
        nargs="*",
        default=None,
        help="Restrict to these opponent/seat strata (default: all observed).",
    )
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    from research.analysis.failure_taxonomy import load_games_from_run

    games: list[dict[str, Any]] = []
    for run in args.history_run:
        games.extend(load_games_from_run(run, candidate_agent=args.candidate_agent))
    history = estimate_stratum_history(games)
    assumptions = assumptions_from_history(
        history, scheduled_games=args.games_per_stratum, strata=args.strata
    )

    report = {
        "history": history,
        "preregistered_effect": args.effect,
        "requirement": required_schedule(
            assumptions,
            args.effect,
            target_power=args.target_power,
            margin=args.margin,
            simulations=args.simulations,
            seed=args.seed,
        ),
        "sensitivity": {
            str(effect): required_schedule(
                assumptions,
                effect,
                target_power=args.target_power,
                margin=args.margin,
                simulations=args.simulations,
                seed=args.seed,
            )
            for effect in args.sensitivity
        },
    }
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
        print(f"wrote {args.out}")
    print(text)


if __name__ == "__main__":
    main()


__all__ = [
    "StratumAssumptions",
    "assumptions_from_history",
    "estimate_stratum_history",
    "required_schedule",
    "simulate_power",
]
