from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path
from typing import Any, Callable

from pokemon_tcg_ai.agent import make_random_agent, make_v1_agent
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.eval.match_analysis import (
    aggregate_metrics,
    aggregate_summary_lines,
    analyze_steps,
    metrics_row,
    summary_lines,
)
from pokemon_tcg_ai.policy import choose_action_with_trace


def make_debug_v1_agent(deck_path: Path, card_csv: Path, log_path: Path, player_label: str):
    deck = load_deck(deck_path)
    cards = load_card_db(card_csv)
    counter = {"count": 0}

    def agent(obs: dict[str, Any]) -> list[int]:
        action, trace = choose_action_with_trace(obs, deck, cards)
        counter["count"] += 1
        with log_path.open("a", encoding="utf-8") as handle:
            handle.write("=" * 88 + "\n")
            handle.write(f"{player_label} decision #{counter['count']}\n")
            for line in trace.lines:
                handle.write(line + "\n")
            handle.write("\n")
        return action

    return agent


def build_agent(
    kind: str,
    deck_path: Path,
    card_csv: Path,
    debug_log: Path | None = None,
    player_label: str = "Player",
) -> Callable[[dict[str, Any]], list[int]]:
    if kind == "v1":
        if debug_log:
            return make_debug_v1_agent(deck_path, card_csv, debug_log, player_label)
        return make_v1_agent(str(deck_path), str(card_csv))
    if kind == "random":
        return make_random_agent(load_deck(deck_path))
    raise ValueError(f"unknown agent kind: {kind}")


def run_one_game(
    game_index: int,
    seed: int,
    args: argparse.Namespace,
    cards,
):
    from kaggle_environments import make

    random.seed(seed)
    p0_deck = load_deck(args.agent_deck)
    p1_deck = load_deck(args.opponent_deck)
    env = make("cabt", configuration={"decks": [p0_deck, p1_deck], "seed": seed})

    game_dir = args.out / f"game_{game_index:04d}"
    game_dir.mkdir(parents=True, exist_ok=True)
    p0_debug = game_dir / "p0_policy_debug.txt" if game_index < args.debug_games and args.agent == "v1" else None
    p1_debug = game_dir / "p1_policy_debug.txt" if game_index < args.debug_games and args.opponent == "v1" else None

    env.run(
        [
            build_agent(args.agent, args.agent_deck, args.cards, p0_debug, "Player 0"),
            build_agent(args.opponent, args.opponent_deck, args.cards, p1_debug, "Player 1"),
        ]
    )

    steps = json.loads(json.dumps(env.steps, default=str))
    if args.keep_steps:
        (game_dir / "steps.json").write_text(json.dumps(steps, indent=2), encoding="utf-8")

    metrics = analyze_steps(steps, player_index=0, cards=cards)
    (game_dir / "summary.txt").write_text("\n".join(summary_lines(metrics)) + "\n", encoding="utf-8")
    return metrics


def write_results_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run repeated CABT matches and summarize results.")
    parser.add_argument("--games", type=int, default=20)
    parser.add_argument("--agent", choices=["v1", "random"], default="v1")
    parser.add_argument("--opponent", choices=["v1", "random"], default="random")
    parser.add_argument("--agent-deck", type=Path, default=Path("configs/decks/charizard_fire.csv"))
    parser.add_argument("--opponent-deck", type=Path, default=Path("configs/decks/grass_test.csv"))
    parser.add_argument("--cards", type=Path, default=Path("data/EN_Card_Data.csv"))
    parser.add_argument("--out", type=Path, default=Path("outputs/eval/latest"))
    parser.add_argument("--seed-start", type=int, default=0)
    parser.add_argument("--debug-games", type=int, default=0)
    parser.add_argument("--no-keep-steps", action="store_false", dest="keep_steps")
    parser.set_defaults(keep_steps=True)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    cards = load_card_db(args.cards)
    metrics = []
    rows = []

    for game_index in range(args.games):
        seed = args.seed_start + game_index
        game_metrics = run_one_game(game_index, seed, args, cards)
        metrics.append(game_metrics)
        rows.append(metrics_row(game_metrics, game_index=game_index, seed=seed))
        print(
            f"game={game_index} seed={seed} result={game_metrics.result} "
            f"reason={game_metrics.likely_reason} attacks={game_metrics.chosen_attacks} "
            f"final_deck={game_metrics.final_deck}"
        )

    write_results_csv(args.out / "results.csv", rows)
    summary = [
        f"agent={args.agent} deck={args.agent_deck}",
        f"opponent={args.opponent} deck={args.opponent_deck}",
        f"seed_start={args.seed_start}",
        *aggregate_summary_lines(metrics),
    ]
    (args.out / "summary.txt").write_text("\n".join(summary) + "\n", encoding="utf-8")
    (args.out / "summary.json").write_text(json.dumps(aggregate_metrics(metrics), indent=2), encoding="utf-8")
    print("\n".join(summary))


if __name__ == "__main__":
    main()
