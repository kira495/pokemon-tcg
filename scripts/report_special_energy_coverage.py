"""Special Energy modeling coverage report (addendum §2).

Reports modeled/partial/unknown counts over the card DB and usage counts per
deck corpus, so unmodeled cards that actually appear in decks are visible.

Usage: python scripts/report_special_energy_coverage.py [--json OUT]
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.special_energy import coverage_report, rule_for


def deck_usage(cards) -> dict[str, dict]:
    usage: dict[str, dict] = {}
    deck_files = sorted(ROOT.glob("configs/decks/**/*.csv")) + sorted(
        ROOT.glob("kaggle_agents/*/deck.csv")
    ) + sorted(ROOT.glob("research/configs/decks/generated/**/*.json"))
    special_counts: Counter[int] = Counter()
    decks_scanned = 0
    for path in deck_files:
        try:
            if path.suffix == ".csv":
                ids = [int(line.strip()) for line in path.read_text().splitlines() if line.strip()]
            else:
                data = json.loads(path.read_text())
                ids = [int(x) for x in (data.get("cards") or data.get("deck") or [])]
        except (ValueError, json.JSONDecodeError):
            continue
        decks_scanned += 1
        for card_id in ids:
            card = cards.get(card_id)
            if card is not None and card.is_special_energy:
                special_counts[card_id] += 1
    usage["decks_scanned"] = decks_scanned
    usage["special_energy_usage"] = [
        {
            "card_id": card_id,
            "name": cards[card_id].name,
            "copies_across_decks": count,
            "coverage": (rule_for(card_id).coverage if rule_for(card_id) else "unknown"),
        }
        for card_id, count in special_counts.most_common()
    ]
    return usage


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=Path, default=None)
    args = parser.parse_args()

    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    report = coverage_report(cards)
    report["deck_usage"] = deck_usage(cards)
    text = json.dumps(report, indent=2)
    print(text)
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
