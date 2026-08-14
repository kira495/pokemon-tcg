"""Ingest downloaded daily zips into the Parquet extracts.

Example:
  PYTHONPATH=src:. .venv/bin/python scripts/replays/ingest_replays.py \
    --all-zips            # every zip under data/replays/zips/
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.replays.ingest import ingest_zip
from pokemon_tcg_ai.replays.store import PARQUET_ROOT, ZIP_ROOT

_DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")


def _date_for(zip_path: Path) -> str:
    match = _DATE_PATTERN.search(zip_path.name)
    if not match:
        raise ValueError(
            f"cannot infer date from {zip_path.name}; use --zip PATH DATE"
        )
    return match.group(1)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--zip",
        nargs="+",
        action="append",
        default=[],
        metavar=("PATH", "DATE"),
        help="zip to ingest, with optional explicit date",
    )
    parser.add_argument("--all-zips", action="store_true")
    parser.add_argument("--zip-root", default=str(ZIP_ROOT))
    parser.add_argument("--parquet-root", default=str(PARQUET_ROOT))
    parser.add_argument("--card-db", default="data/EN_Card_Data.csv")
    parser.add_argument(
        "--limit", type=int, default=None,
        help="episodes per zip (smoke runs)",
    )
    args = parser.parse_args(argv)

    targets: list[tuple[Path, str]] = []
    for item in args.zip:
        path = Path(item[0])
        date = item[1] if len(item) > 1 else _date_for(path)
        targets.append((path, date))
    if args.all_zips:
        for path in sorted(Path(args.zip_root).glob("*.zip")):
            targets.append((path, _date_for(path)))
    if not targets:
        parser.error("nothing to ingest; pass --zip or --all-zips")

    cards = load_card_db(args.card_db)
    for path, date in targets:
        result = ingest_zip(
            path,
            date=date,
            cards=cards,
            parquet_root=Path(args.parquet_root),
            limit=args.limit,
        )
        print(
            f"{date}: +{result['ingested_episodes']} episodes, "
            f"+{result['ingested_decisions']} decisions "
            f"(skipped {result['skipped_existing']} existing, "
            f"{result['corrupt_episodes']} corrupt)"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
