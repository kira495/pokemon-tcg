"""Repair the materialized promotions ledger from the authoritative one.

``confirmation_attempts.jsonl`` is authoritative; ``promotions.jsonl`` is a
materialized subset. A crash between the two appends leaves a promoted
attempt without its materialized line — this command re-appends it
(idempotent). A promotions entry with no authoritative counterpart is
corruption and hard-fails.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from research.records.ledger import reconcile_promotions


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--records-dir",
        type=Path,
        default=None,
        help="Override the ledger directory (default: research/records).",
    )
    args = parser.parse_args()
    result = reconcile_promotions(records_dir=args.records_dir)
    if result["appended"]:
        print(f"re-materialized {len(result['appended'])}: {', '.join(result['appended'])}")
    else:
        print("promotions.jsonl is consistent with confirmation_attempts.jsonl")
    print(f"promoted entries of record: {result['promoted_total']}")


if __name__ == "__main__":
    main()
