"""Submission bundle self-test: run the STAGED bundle under local CABT.

Imports the bundle's own main.py (exactly what Kaggle would execute), plays
N games against a scripted opponent through kaggle_environments, and reports:
* unhandled-exception count (must be zero — the entrypoint's own safe
  fallbacks are allowed and counted separately via its telemetry),
* game outcomes,
* per-decision latency distribution (budget check).

Run INSIDE the CABT Docker image:
    docker run --rm --platform linux/amd64 -v "$PWD:/work" -w /work \
        pokemon-cabt-dev:latest python scripts/selftest_submission.py \
        --bundle submissions/linear_lucario --games 3 --opponent mega_abomasnow_ex
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def load_bundle_agent(bundle_dir: Path):
    spec = importlib.util.spec_from_file_location("bundle_main", bundle_dir / "main.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.agent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, required=True)
    parser.add_argument("--games", type=int, default=3)
    parser.add_argument("--opponent", default="mega_abomasnow_ex")
    parser.add_argument("--latency-budget-ms", type=float, default=100.0)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    agent_fn = load_bundle_agent(args.bundle.resolve())
    from kaggle_agents.registry import load_agent
    from kaggle_environments import make

    _, opponent_fn = load_agent(args.opponent)
    opponent_deck = [
        int(line)
        for line in (ROOT / "kaggle_agents" / args.opponent / "deck.csv")
        .read_text()
        .splitlines()
        if line.strip()
    ]

    latencies: list[float] = []
    unhandled = 0

    def timed_agent(obs, config=None):
        nonlocal unhandled
        start = time.perf_counter()
        try:
            return agent_fn(obs, config)
        except Exception:
            unhandled += 1
            raise
        finally:
            latencies.append((time.perf_counter() - start) * 1000.0)

    def opponent_with_deck(obs, config=None):
        if obs.get("select") is None:
            return list(opponent_deck)
        return opponent_fn(obs)

    outcomes = []
    for _ in range(args.games):
        env = make("cabt", debug=False)
        env.run([timed_agent, opponent_with_deck])
        replay = env.toJSON()
        outcomes.append({"rewards": replay.get("rewards"), "statuses": replay.get("statuses")})

    decision_latencies = [ms for ms in latencies if ms > 0.01]  # skip cached no-ops
    report = {
        "bundle": str(args.bundle),
        "games": args.games,
        "opponent": args.opponent,
        "unhandled_exceptions": unhandled,
        "outcomes": outcomes,
        "decisions_timed": len(decision_latencies),
        "latency_ms": {
            "mean": round(statistics.mean(decision_latencies), 3) if decision_latencies else None,
            "p50": round(statistics.median(decision_latencies), 3) if decision_latencies else None,
            "max": round(max(decision_latencies), 3) if decision_latencies else None,
        },
        "latency_budget_ms": args.latency_budget_ms,
        "latency_ok": (max(decision_latencies) <= args.latency_budget_ms) if decision_latencies else False,
        "selftest_pass": unhandled == 0
        and bool(decision_latencies)
        and max(decision_latencies) <= args.latency_budget_ms,
    }
    print(json.dumps(report, indent=2))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if not report["selftest_pass"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
