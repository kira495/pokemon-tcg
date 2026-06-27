from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.eval.match_analysis import analyze_steps, load_steps, summary_lines


def main() -> None:
    parser = argparse.ArgumentParser(description="Analyze one saved CABT steps.json replay.")
    parser.add_argument("steps", type=Path, help="Path to a saved steps.json file.")
    parser.add_argument("--player", type=int, default=0, help="Player index to analyze.")
    parser.add_argument("--cards", type=Path, default=Path("data/EN_Card_Data.csv"))
    parser.add_argument("--json-out", type=Path, help="Optional path for machine-readable metrics JSON.")
    args = parser.parse_args()

    cards = load_card_db(args.cards) if args.cards.exists() else None
    metrics = analyze_steps(load_steps(args.steps), player_index=args.player, cards=cards)

    print("\n".join(summary_lines(metrics)))
    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(asdict(metrics), indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
