"""Build the ladder report from ingested replay extracts.

Example:
  PYTHONPATH=src:. .venv/bin/python scripts/replays/analyze_replays.py \
    --out outputs/replays/ladder
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.analysis import (
    build_ladder_report,
    render_markdown,
)
from pokemon_tcg_ai.replays.ingest import load_table
from pokemon_tcg_ai.replays.store import PARQUET_ROOT


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--parquet-root", default=str(PARQUET_ROOT))
    parser.add_argument(
        "--date", action="append", default=None, help="restrict to dates"
    )
    parser.add_argument("--out", required=True)
    parser.add_argument("--skip-decisions", action="store_true")
    args = parser.parse_args(argv)

    root = Path(args.parquet_root)
    episodes = load_table("episodes", parquet_root=root, dates=args.date)
    decisions = None
    if not args.skip_decisions:
        decisions = load_table(
            "decisions", parquet_root=root, dates=args.date
        )
    report = build_ladder_report(episodes, decisions)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "ladder_report.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    (out_dir / "ladder_report.md").write_text(
        render_markdown(report), encoding="utf-8"
    )
    print(
        f"{report['episode_count']} episodes "
        f"({report['date_range'][0]} → {report['date_range'][1]}) — "
        f"wrote {out_dir}/ladder_report.md"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
