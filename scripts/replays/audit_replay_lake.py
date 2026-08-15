"""Audit semantic lake tables and emit quality reports."""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.lake_paths import LAKE_ROOT, REPORT_ROOT
from pokemon_tcg_ai.replays.quality_audit import write_audit


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-root", default=str(LAKE_ROOT))
    parser.add_argument(
        "--out",
        default=str(REPORT_ROOT / "quality_audit"),
    )
    args = parser.parse_args(argv)
    report = write_audit(Path(args.lake_root), Path(args.out))
    print(
        f"episodes={report.get('episode_count')} "
        f"decisions={report.get('decision_count')} "
        f"quarantine={report.get('quarantine_count')} "
        f"-> {args.out}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
