"""Check that v1 main.py works when Kaggle executes it as raw Python."""

from __future__ import annotations

from pathlib import Path


def main() -> None:
    code = Path("main.py").read_text(encoding="utf-8")
    env: dict[str, object] = {}
    exec(compile(code, "/kaggle_simulations/agent/main.py", "exec"), env)

    agent = env.get("agent")
    if not callable(agent):
        raise AssertionError("main.py did not define a callable agent")

    deck = agent({"select": None})
    if len(deck) != 60:
        raise AssertionError(f"initial deck action has {len(deck)} cards, expected 60")

    action = agent({
        "select": {"type": 0, "context": 0, "minCount": 1, "maxCount": 1, "option": [{"type": 14}]},
        "current": None,
    })
    if action != [0]:
        raise AssertionError(f"fallback action should choose only legal end option, got {action}")

    print("v1 Kaggle-style raw exec check passed.")


if __name__ == "__main__":
    main()
