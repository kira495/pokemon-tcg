"""Run the packaged v1 submission against a random opponent in CABT."""

from __future__ import annotations

import json
import random
from pathlib import Path


def load_raw_agent():
    code = Path("main.py").read_text(encoding="utf-8")
    env: dict[str, object] = {}
    exec(compile(code, "/kaggle_simulations/agent/main.py", "exec"), env)
    return env["agent"]


def load_deck(path: Path) -> list[int]:
    return [int(line) for line in path.read_text().splitlines() if line.strip()]


def random_agent(deck: list[int]):
    def agent(obs: dict) -> list[int]:
        if not obs.get("select"):
            return deck
        options = obs.get("select", {}).get("option") or []
        max_count = int(obs.get("select", {}).get("maxCount") or 0)
        if not options or max_count <= 0:
            return []
        return random.sample(range(len(options)), min(max_count, len(options)))

    return agent


def main() -> None:
    from kaggle_environments import make

    v1 = load_raw_agent()
    p0_deck = v1({"select": None})
    p1_deck = load_deck(Path("../../configs/decks/fire_test.csv"))
    env = make("cabt", configuration={"decks": [p0_deck, p1_deck]})
    env.run([v1, random_agent(p1_deck)])

    Path("result_steps.json").write_text(json.dumps(env.steps, indent=2, default=str), encoding="utf-8")
    final = env.steps[-1]
    print(f"steps={len(env.steps)}")
    print(f"statuses={[state.status for state in final]}")
    print(f"rewards={[state.reward for state in final]}")


if __name__ == "__main__":
    main()
