from __future__ import annotations

import json

from kaggle_environments import make


def main() -> None:
    env = make("cabt", debug=True)
    steps = env.run(["random", "random"])
    final = steps[-1]
    statuses = [agent.status for agent in final]
    rewards = [agent.reward for agent in final]

    if statuses != ["DONE", "DONE"]:
        raise RuntimeError(f"CABT smoke match did not finish: {statuses}")

    print(
        json.dumps(
            {
                "steps": len(steps),
                "statuses": statuses,
                "rewards": rewards,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
