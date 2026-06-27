from __future__ import annotations

import argparse
import json
from pathlib import Path

from pokemon_tcg_ai.agent import make_random_agent
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.policy import choose_action_with_trace


def make_debug_v1_agent(deck_path: Path, card_csv: Path, log_path: Path, player_label: str):
    deck = load_deck(deck_path)
    cards = load_card_db(card_csv)
    turn_counter = {"count": 0}

    def agent(obs: dict) -> list[int]:
        action, trace = choose_action_with_trace(obs, deck, cards)
        turn_counter["count"] += 1
        with log_path.open("a", encoding="utf-8") as f:
            f.write("=" * 88 + "\n")
            f.write(f"{player_label} decision #{turn_counter['count']}\n")
            for line in trace.lines:
                f.write(line + "\n")
            f.write("\n")
        return action

    return agent


def build_agent(kind: str, deck_path: Path, card_csv: Path, debug_log: Path | None, player_label: str):
    if kind == "v1":
        if debug_log:
            return make_debug_v1_agent(deck_path, card_csv, debug_log, player_label)
        from pokemon_tcg_ai.agent import make_v1_agent

        return make_v1_agent(str(deck_path), str(card_csv))
    if kind == "random":
        return make_random_agent(load_deck(deck_path))
    raise ValueError(f"unknown agent kind: {kind}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a local CABT match.")
    parser.add_argument("--p0-kind", choices=["v1", "random"], default="v1")
    parser.add_argument("--p1-kind", choices=["v1", "random"], default="random")
    parser.add_argument("--p0-deck", type=Path, default=Path("configs/decks/grass_test.csv"))
    parser.add_argument("--p1-deck", type=Path, default=Path("configs/decks/charizard_fire.csv"))
    parser.add_argument("--cards", type=Path, default=Path("data/EN_Card_Data.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/match/latest"))
    parser.add_argument("--debug-policy", action="store_true")
    args = parser.parse_args()

    from kaggle_environments import make

    p0_deck = load_deck(args.p0_deck)
    p1_deck = load_deck(args.p1_deck)
    env = make("cabt", configuration={"decks": [p0_deck, p1_deck]})
    args.out.mkdir(parents=True, exist_ok=True)
    debug_log = args.out / "policy_debug.txt" if args.debug_policy else None
    if debug_log and debug_log.exists():
        debug_log.unlink()
    env.run([
        build_agent(args.p0_kind, args.p0_deck, args.cards, debug_log, "Player 0"),
        build_agent(args.p1_kind, args.p1_deck, args.cards, debug_log, "Player 1"),
    ])

    (args.out / "steps.json").write_text(json.dumps(env.steps, indent=2, default=str), encoding="utf-8")
    final = env.steps[-1]
    summary = [
        f"p0={args.p0_kind} deck={args.p0_deck}",
        f"p1={args.p1_kind} deck={args.p1_deck}",
        f"steps={len(env.steps)}",
        f"statuses={[state.status for state in final]}",
        f"rewards={[state.reward for state in final]}",
    ]
    if debug_log:
        summary.append(f"policy_debug={debug_log}")
    (args.out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
