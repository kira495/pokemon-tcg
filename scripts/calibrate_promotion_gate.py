"""Promotion-gate calibration on simulated equal-strength pairs (addendum §6).

Pools clean game outcomes from real v1 runs, then repeatedly splits the pool
at random into fake "candidate" and "baseline" arms (identical true strength
by construction) with the observed per-stratum sample sizes, and runs the
intersection-union promotion gate on each. The empirical false-promotion
rate must be <= the target (default 5%) before the first real promotion.

Usage:
    python scripts/calibrate_promotion_gate.py \
        outputs/research/it5_online outputs/research/teacher_qualification/mega_lucario_ex \
        --simulations 2000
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
from research.analysis.stats import Stratum
from research.stores.game_store import read_games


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


def simulate(
    outcomes: dict[str, list[int]],
    simulations: int,
    margin: float,
    seed: int,
) -> dict:
    rng = random.Random(seed)
    promoted = 0
    decisions = defaultdict(int)
    usable = {name: pool for name, pool in outcomes.items() if len(pool) >= 8}
    if not usable:
        raise SystemExit("not enough clean games per stratum to calibrate")
    for _ in range(simulations):
        strata = []
        for name, pool in usable.items():
            shuffled = pool[:]
            rng.shuffle(shuffled)
            half = len(shuffled) // 2
            candidate, baseline = shuffled[:half], shuffled[half:]
            strata.append(
                Stratum(
                    name,
                    1.0,
                    sum(candidate),
                    len(candidate),
                    sum(baseline),
                    len(baseline),
                )
            )
        decision = iut_promotion_gate(strata, noninferiority_margin=margin)["decision"]
        decisions[decision] += 1
        if decision == "promoted":
            promoted += 1
    return {
        # Observed rate over N simulations — NOT a claim of zero true error
        # (Amendment A10). Recalibrate whenever gate logic, strata, margins,
        # or the sample-size regime changes; the gate refuses to promote with
        # a stale gate_logic_version.
        "gate_logic_version": GATE_LOGIC_VERSION,
        "simulations": simulations,
        "strata_pools": {name: len(pool) for name, pool in usable.items()},
        "decisions": dict(decisions),
        "false_promotion_rate": promoted / simulations,
        "noninferiority_margin": margin,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_roots", nargs="+", type=Path)
    parser.add_argument("--simulations", type=int, default=2000)
    parser.add_argument("--margin", type=float, default=0.05)
    parser.add_argument("--target", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=11)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    outcomes = collect_outcomes(args.run_roots)
    report = simulate(outcomes, args.simulations, args.margin, args.seed)
    report["target"] = args.target
    report["calibrated"] = report["false_promotion_rate"] <= args.target
    text = json.dumps(report, indent=2, sort_keys=True)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
