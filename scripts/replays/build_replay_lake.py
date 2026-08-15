"""Build or resume the semantic replay lake from inventoried daily zips.

Examples:
  # smoke: first 50 episodes from the smallest archive, 1 worker
  PYTHONPATH=src:. .venv/bin/python scripts/replays/build_replay_lake.py \\
    --dates 2026-06-16 --episode-limit 50 --workers 1

  # calibration-style multi-archive sample
  PYTHONPATH=src:. .venv/bin/python scripts/replays/build_replay_lake.py \\
    --dates 2026-06-16 --dates 2026-08-13 --episode-limit 500 --workers 2 \\
    --batch-size 250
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

from pokemon_tcg_ai.replays.lake_paths import (
    INVENTORY_ROOT,
    LAKE_ROOT,
    inspect_volume,
    require_volume_layout,
)
from pokemon_tcg_ai.replays.parallel_ingest import run_ingest


def _load_inventory(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory",
        default=str(INVENTORY_ROOT / "corpus_inventory.json"),
    )
    parser.add_argument("--lake-root", default=str(LAKE_ROOT))
    parser.add_argument("--card-db", default="data/EN_Card_Data.csv")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--dates",
        action="append",
        default=[],
        help="restrict to YYYY-MM-DD (repeatable)",
    )
    parser.add_argument(
        "--episode-limit",
        type=int,
        default=None,
        help="max episodes per archive (calibration/smoke)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="member-range episode batch size for multi-worker single-archive runs",
    )
    parser.add_argument(
        "--max-archives",
        type=int,
        default=None,
        help="process at most N archives after filtering/sorting",
    )
    parser.add_argument(
        "--projected-peak-gb",
        type=float,
        default=0.0,
        help="projected peak artifact size in GiB for capacity gate",
    )
    parser.add_argument(
        "--skip-volume-gate",
        action="store_true",
        help="only for tests; never use for corpus runs",
    )
    args = parser.parse_args(argv)

    inventory = _load_inventory(Path(args.inventory))
    sources = list(inventory["sources"])
    if args.dates:
        wanted = set(args.dates)
        sources = [row for row in sources if row["date"] in wanted]
    if not sources:
        parser.error("no sources selected")
    # Resolve relative paths against the repo root.
    resolved = []
    for row in sources:
        item = dict(row)
        path = Path(item["path"])
        if not path.is_absolute():
            path = _REPO_ROOT / path
        item["path"] = str(path)
        item["path_resolved"] = str(path)
        resolved.append(item)
    if args.max_archives is not None:
        resolved = sorted(
            resolved, key=lambda row: -int(row["size_bytes"])
        )[: args.max_archives]

    lake_root = Path(args.lake_root)
    projected = int(args.projected_peak_gb * 1024**3)
    if (
        lake_root.resolve() == LAKE_ROOT.resolve()
        and args.episode_limit is not None
    ):
        parser.error(
            "--episode-limit requires a separate --lake-root under the "
            "verified volume; production checkpoints represent complete shards"
        )
    if not args.skip_volume_gate and lake_root.resolve() == LAKE_ROOT.resolve():
        volume = require_volume_layout(projected_peak_bytes=projected, create=True)
        print(
            f"volume ok: source={volume.get('source')} "
            f"free_giB={volume.get('free_bytes', 0)/1024**3:.1f}",
            flush=True,
        )
    else:
        print(f"volume inspect: {json.dumps(inspect_volume(), sort_keys=True)}", flush=True)

    def _progress(result: dict) -> None:
        print(
            f"{result['date']}: episodes={result.get('episode_count', 0)} "
            f"decisions={result.get('decision_count', 0)} "
            f"quarantine={result.get('quarantine_count', 0)} "
            f"{result.get('episodes_per_sec') or 0:.2f} ep/s "
            f"fp={str(result.get('batch_fingerprint', ''))[:12]} "
            f"status={result.get('status', 'completed')}",
            flush=True,
        )

    summary = run_ingest(
        resolved,
        lake_root=lake_root,
        card_db_path=Path(args.card_db),
        worker_count=args.workers,
        episode_limit_per_archive=args.episode_limit,
        episode_batch_size=args.batch_size,
        host=inventory.get("host", {}),
        progress_callback=_progress,
        projected_peak_bytes=projected,
        enforce_volume=not args.skip_volume_gate,
    )
    print(
        f"done: completed_now={summary['completed_now']} "
        f"skipped_existing={summary['skipped_existing']} "
        f"failed={summary['failed']} "
        f"manifest={summary['manifest_path']}"
    )
    return 1 if summary["failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
