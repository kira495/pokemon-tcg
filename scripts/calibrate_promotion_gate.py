"""Promotion-gate calibration on simulated equal-strength pairs (addendum §6,
ADR-0013 §4/§8).

Two modes, both simulating arms of IDENTICAL true strength and counting how
often the intersection-union gate promotes anyway:

* pooled-split (default): pools decidable outcomes from real runs, then
  repeatedly splits each stratum pool at random into fake candidate/baseline
  arms at the observed sizes. Calibrates the gate at the HISTORICAL regime.
* planned-regime (``--per-stratum-n``): draws both arms i.i.d. Bernoulli at
  the pooled (or ``--win-rates``) per-stratum rate, at the PLANNED per-arm
  sample sizes. This is the calibration a confirmation run must present —
  the historical pool's sizes are not the confirmation regime.

Binding rule (ADR-0009, preserved by ADR-0013): false-promotion POINT
ESTIMATE <= target (5%). The 95% Clopper–Pearson interval is reported
alongside for transparency; it is not itself a gate. Use >= 10,000
simulations for any report supporting a real confirmation.

Usage:
    python scripts/calibrate_promotion_gate.py \
        outputs/research/it5_online outputs/research/teacher_qualification/mega_lucario_ex \
        --simulations 10000 [--per-stratum-n plan.json]
"""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from research.analysis.promotion import GATE_LOGIC_VERSION, iut_promotion_gate
from research.analysis.stats import Stratum, clopper_pearson_interval
from research.stores.game_store import read_games


MIN_SIMULATIONS_FOR_CONFIRMATION = 10_000


def collect_outcomes(run_roots: list[Path]) -> dict[str, list[int]]:
    """Per-stratum lists of 0/1 clean outcomes for the policy seat.

    Strata are keyed opponent/seat, derived from each config run's seats.
    Only clean games (reward-decided win/loss/draw) enter the pool.
    """
    outcomes: dict[str, list[int]] = defaultdict(list)
    for root in run_roots:
        for games_path in sorted(root.rglob("games.jsonl")):
            for game in read_games(games_path):
                seats = game.get("seats") or {}
                winner = game.get("winner")
                for seat_key, info in seats.items():
                    seat = int(seat_key)
                    me, them = f"p{seat}", f"p{1 - seat}"
                    if winner not in (me, them, "draw"):
                        continue
                    opponent = (seats.get(str(1 - seat)) or {}).get("policy", "unknown")
                    policy = info.get("policy", "unknown")
                    if policy in ("mega_abomasnow_ex", "mega_lucario_ex", "iono", "dragapult_ex"):
                        continue  # pool our policies' seats only
                    stratum = f"{opponent}/seat{seat}"
                    outcomes[stratum].append(1 if winner == me else 0)
    return dict(outcomes)


def _report(
    decisions: dict[str, int],
    simulations: int,
    margin: float,
    mode: str,
    strata_info: dict,
) -> dict:
    promoted = decisions.get("promoted", 0)
    cp_low, cp_high = clopper_pearson_interval(promoted, simulations)
    return {
        # Observed rate over N simulations — NOT a claim of zero true error
        # (Amendment A10). Recalibrate whenever gate logic, strata, margins,
        # or the sample-size regime changes; the gate refuses to promote with
        # a stale gate_logic_version.
        "gate_logic_version": GATE_LOGIC_VERSION,
        "mode": mode,
        "simulations": simulations,
        "strata": strata_info,
        "decisions": dict(sorted(decisions.items())),
        "false_promotion_rate": promoted / simulations,
        # Reported for transparency; the binding rule is the point estimate
        # (ADR-0009). Stated explicitly per ADR-0013 §4.
        "false_promotion_rate_ci95_clopper_pearson": [cp_low, cp_high],
        "binding_rule": "point_estimate_leq_target",
        "noninferiority_margin": margin,
    }


def simulate_pooled_split(
    outcomes: dict[str, list[int]],
    simulations: int,
    margin: float,
    seed: int,
) -> dict:
    rng = random.Random(seed)
    decisions: dict[str, int] = defaultdict(int)
    usable = {name: pool for name, pool in outcomes.items() if len(pool) >= 8}
    if not usable:
        raise SystemExit("not enough decidable games per stratum to calibrate")
    for _ in range(simulations):
        strata = []
        for name, pool in usable.items():
            shuffled = pool[:]
            rng.shuffle(shuffled)
            half = len(shuffled) // 2
            candidate, baseline = shuffled[:half], shuffled[half:]
            strata.append(
                Stratum(name, 1.0, sum(candidate), len(candidate), sum(baseline), len(baseline))
            )
        decision = iut_promotion_gate(strata, noninferiority_margin=margin)["decision"]
        decisions[decision] += 1
    return _report(
        decisions,
        simulations,
        margin,
        mode="pooled_split_historical_sizes",
        strata_info={name: {"pool": len(pool)} for name, pool in usable.items()},
    )


def simulate_planned_regime(
    win_rates: dict[str, float],
    per_stratum_n: dict[str, int],
    simulations: int,
    margin: float,
    seed: int,
) -> dict:
    missing = sorted(set(per_stratum_n) - set(win_rates))
    if missing:
        raise SystemExit(f"no null win rate for planned strata: {missing}")
    rng = random.Random(seed)
    decisions: dict[str, int] = defaultdict(int)
    for _ in range(simulations):
        strata = []
        for name, n in sorted(per_stratum_n.items()):
            rate = win_rates[name]
            cw = sum(1 for _ in range(n) if rng.random() < rate)
            bw = sum(1 for _ in range(n) if rng.random() < rate)
            strata.append(Stratum(name, 1.0, cw, n, bw, n))
        decision = iut_promotion_gate(strata, noninferiority_margin=margin)["decision"]
        decisions[decision] += 1
    return _report(
        decisions,
        simulations,
        margin,
        mode="planned_regime_iid_null",
        strata_info={
            name: {"planned_n_per_arm": n, "null_win_rate": win_rates[name]}
            for name, n in sorted(per_stratum_n.items())
        },
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_roots", nargs="*", type=Path)
    parser.add_argument("--simulations", type=int, default=MIN_SIMULATIONS_FOR_CONFIRMATION)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--target", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument(
        "--per-stratum-n",
        type=Path,
        default=None,
        help="JSON {stratum: n_per_arm} — calibrate at the PLANNED regime.",
    )
    parser.add_argument(
        "--win-rates",
        type=Path,
        default=None,
        help="JSON {stratum: null_win_rate}; default derives rates from the pooled outcomes.",
    )
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    if args.per_stratum_n is not None:
        per_stratum_n = {k: int(v) for k, v in json.loads(args.per_stratum_n.read_text()).items()}
        if args.win_rates is not None:
            win_rates = {k: float(v) for k, v in json.loads(args.win_rates.read_text()).items()}
        else:
            if not args.run_roots:
                raise SystemExit("planned-regime mode needs --win-rates or run_roots to pool from")
            pooled = collect_outcomes(args.run_roots)
            win_rates = {
                name: sum(pool) / len(pool) for name, pool in pooled.items() if pool
            }
        report = simulate_planned_regime(
            win_rates, per_stratum_n, args.simulations, args.margin, args.seed
        )
    else:
        if not args.run_roots:
            raise SystemExit("pooled mode needs run_roots")
        outcomes = collect_outcomes(args.run_roots)
        report = simulate_pooled_split(outcomes, args.simulations, args.margin, args.seed)

    report["seed"] = args.seed
    report["target"] = args.target
    report["calibrated"] = report["false_promotion_rate"] <= args.target
    if args.simulations < MIN_SIMULATIONS_FOR_CONFIRMATION:
        report["warning"] = (
            f"{args.simulations} simulations is below the "
            f"{MIN_SIMULATIONS_FOR_CONFIRMATION} required to support a real "
            f"confirmation run (ADR-0013 §4)"
        )
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
