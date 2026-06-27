"""Check that main.py works when Kaggle executes it as raw Python."""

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

    action = agent({"select": {"option": [{"type": 1}, {"type": 2}], "maxCount": 1}})
    if not isinstance(action, list):
        raise AssertionError("regular action is not a list")
    if len(action) != 1 or action[0] not in (0, 1):
        raise AssertionError(f"regular action is not a legal option index: {action}")

    print("Kaggle-style raw exec check passed.")


if __name__ == "__main__":
    main()
