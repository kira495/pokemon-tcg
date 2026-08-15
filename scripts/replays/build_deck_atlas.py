"""Build JSON and Markdown deck atlas reports from the replay lake."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from pokemon_tcg_ai.replays.deck_atlas import build_deck_atlas, render_markdown
from pokemon_tcg_ai.replays.lake_paths import LAKE_ROOT, REPORT_ROOT
from pokemon_tcg_ai.replays.lake_read import load_table, write_report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-root", default=str(LAKE_ROOT))
    parser.add_argument("--report-root", default=str(REPORT_ROOT))
    parser.add_argument("--date", action="append")
    args = parser.parse_args(argv)
    root = Path(args.lake_root)
    report = build_deck_atlas(load_table("decks", root=root, dates=args.date), load_table("deck_cards", root=root, dates=args.date), load_table("episodes", root=root, dates=args.date))
    paths = write_report(report, render_markdown(report), root=Path(args.report_root), stem="deck_atlas")
    print(f"wrote {paths[0]} and {paths[1]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
