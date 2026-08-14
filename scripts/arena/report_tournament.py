"""Regenerate report.json / report.md for a recorded arena run.

Example:
  PYTHONPATH=src:. .venv/bin/python scripts/arena/report_tournament.py \
    --out outputs/arena/stage1
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from scripts.arena.run_tournament import generate_reports


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True)
    args = parser.parse_args(argv)
    report = generate_reports(Path(args.out))
    health = report["health"]
    print(
        f"report written to {args.out}/report.md — "
        f"{health['legal_completions']}/{health['scheduled_jobs']} legal, "
        f"{health['recorded_jobs']} recorded"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
