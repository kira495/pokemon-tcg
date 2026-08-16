"""Play the packaged submission against a registered policy via the real engine.

Imports ``main.py`` exactly as Kaggle would -- from the bundle directory, with
the source tree reachable only by this test and never by the agent -- so a file
that was left out of the bundle fails here rather than on the ladder.

The opponent is a registered policy driven through the project's own
``TrackedPolicyAgent``. A hand-rolled first-legal callback gets itself
disqualified in four steps and proves nothing about the agent under test.

    python submissions/crustle-v1/selftest.py [games] [opponent_key]
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

BUNDLE = Path(__file__).resolve().parent
ROOT = BUNDLE.parents[1]

sys.path.insert(0, str(BUNDLE))
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "src"))

import main as submission  # noqa: E402
from pokemon_tcg_ai.arena.harness import (  # noqa: E402
    PolicyTelemetry,
    TrackedPolicyAgent,
    make_cabt_env,
)
from pokemon_tcg_ai.card_db import load_card_db  # noqa: E402
from pokemon_tcg_ai.links import build_definition_link_index  # noqa: E402
from pokemon_tcg_ai.policies import RUNNABLE_POLICIES  # noqa: E402


class CountingAgent:
    """Wrap the submission so the test can prove it made real decisions."""

    def __init__(self, inner) -> None:
        self.inner = inner
        self.decisions = 0

    def __call__(self, obs, config=None):
        if dict(obs).get("select") is not None:
            self.decisions += 1
        return self.inner(obs, config)


def main() -> int:
    games = int(sys.argv[1]) if len(sys.argv) > 1 else 8
    opponent_key = sys.argv[2] if len(sys.argv) > 2 else "crustle"

    print(f"bundle      : {BUNDLE}")
    print(f"deck cards  : {len(submission.DECK)}")
    if len(submission.DECK) != 60:
        print("FAIL: deck must be exactly 60 cards")
        return 1

    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    links = build_definition_link_index(cards)
    opponent_type = RUNNABLE_POLICIES[opponent_key]

    wins = losses = other = total_decisions = 0
    for index in range(games):
        seat = index % 2  # alternate seats
        agent = CountingAgent(submission.agent)
        opponent = TrackedPolicyAgent(
            policy=opponent_type(
                deck=list(submission.DECK),
                cards=cards,
                seed=1000 + index,
                seat=1 - seat,
            ),
            deck=list(submission.DECK),
            definition_index=links,
            telemetry=PolicyTelemetry(policy_key=opponent_key, role="opp"),
        )
        agents: list = [None, None]
        agents[seat] = agent
        agents[1 - seat] = opponent

        env = make_cabt_env(
            "cabt", configuration={"episodeSteps": 10_000}, debug=False
        )
        started = time.perf_counter()
        steps = env.run(agents)
        elapsed = time.perf_counter() - started
        rewards = [s.get("reward") for s in tuple(steps)[-1]]
        mine, theirs = rewards[seat], rewards[1 - seat]
        total_decisions += agent.decisions

        if mine is None or theirs is None:
            other += 1
            verdict = "NO RESULT"
        elif mine > theirs:
            wins += 1
            verdict = "win"
        elif mine < theirs:
            losses += 1
            verdict = "loss"
        else:
            other += 1
            verdict = "draw"
        print(
            f"  game {index + 1}: seat={seat} {verdict:9s} rewards={rewards} "
            f"steps={len(steps)} decisions={agent.decisions} {elapsed:.1f}s"
        )

    error = submission._STATE.get("error")
    print()
    print(f"vs {opponent_key}: {wins}W-{losses}L ({other} no-result)")
    print(f"decisions   : {total_decisions}")
    print(f"policy      : {type(submission._STATE.get('policy')).__name__}")
    print(f"fallbacks   : {'NONE' if error is None else 'TRIGGERED'}")
    if error:
        print(error)
        return 1
    if total_decisions == 0:
        print("FAIL: the agent never made a decision")
        return 1
    if other:
        print("FAIL: at least one game produced no clean result")
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
