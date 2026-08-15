"""Build versioned realized trajectory labels from a replay lake."""
from __future__ import annotations
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for entry in (str(ROOT), str(ROOT / "src")):
    if entry not in sys.path:
        sys.path.insert(0, entry)

from pokemon_tcg_ai.replays.lake_paths import LAKE_ROOT
from pokemon_tcg_ai.replays.trajectory_write import build_trajectory_labels


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-root", default=str(LAKE_ROOT))
    parser.add_argument("--date", action="append")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--skip-existing", action="store_true")
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    paths = build_trajectory_labels(
        root=Path(args.lake_root),
        dates=args.date,
        workers=args.workers,
        skip_existing=args.skip_existing,
    )
    print(f"wrote {len(paths)} trajectory-label shards")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
