"""Download Kaggle replay data.

Bulk mode (default) pulls official daily episode datasets as zips into
``data/replays/zips/`` — one ~750 MB archive per ladder day.  Episode mode
fetches individual replays through the public episode endpoint into
``data/replays/raw/``.

Examples:
  # newest three ladder days
  PYTHONPATH=src:. .venv/bin/python scripts/replays/download_replays.py \
    --latest 3

  # specific days
  PYTHONPATH=src:. .venv/bin/python scripts/replays/download_replays.py \
    --date 2026-08-13 --date 2026-08-14

  # individual episodes for one submission
  PYTHONPATH=src:. .venv/bin/python scripts/replays/download_replays.py \
    --submission 12345678 --max-episodes 200
"""

from __future__ import annotations

import argparse
import sys
from datetime import datetime, timezone
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.api import (
    INDEX_DATASET,
    KaggleReplayClient,
    RequestPacer,
    daily_dataset_ref,
    fetch_episode_json,
    parse_index_manifest,
)
from pokemon_tcg_ai.replays.store import (
    ZIP_ROOT,
    append_provenance,
    provenance_row,
    save_raw_episode,
    sha256_bytes,
)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def download_index(client: KaggleReplayClient, dest: Path) -> list[dict]:
    client.download_dataset(INDEX_DATASET, dest, unzip=True)
    manifest = dest / "manifest.csv"
    return parse_index_manifest(manifest.read_text(encoding="utf-8"))


def download_daily(
    client: KaggleReplayClient, date: str, zip_root: Path
) -> Path:
    ref = daily_dataset_ref(date)
    slug = ref.split("/", 1)[1]
    target = zip_root / f"{slug}.zip"
    if target.exists() and target.stat().st_size > 0:
        print(f"{date}: already downloaded ({target})")
        return target
    print(f"{date}: downloading {ref} …", flush=True)
    client.download_dataset(ref, zip_root, unzip=False)
    downloaded = zip_root / f"{slug}.zip"
    if not downloaded.exists():
        candidates = sorted(zip_root.glob("*.zip"))
        raise FileNotFoundError(
            f"expected {downloaded}, found {candidates}"
        )
    append_provenance(
        provenance_row(
            episode_id=f"daily:{date}",
            source="daily_dataset",
            fetched_at=_now(),
            sha256="",
            extra={
                "dataset": ref,
                "zip": str(downloaded),
                "bytes": downloaded.stat().st_size,
            },
        )
    )
    print(
        f"{date}: {downloaded.stat().st_size / 1e6:.0f} MB -> {downloaded}"
    )
    return downloaded


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--date",
        action="append",
        default=[],
        help="daily dataset date YYYY-MM-DD (repeatable)",
    )
    parser.add_argument(
        "--latest",
        type=int,
        default=None,
        help="download the newest N daily datasets from the index",
    )
    parser.add_argument(
        "--list-index",
        action="store_true",
        help="print the daily dataset index and exit",
    )
    parser.add_argument("--submission", type=int, default=None)
    parser.add_argument("--episode", type=int, action="append", default=[])
    parser.add_argument("--max-episodes", type=int, default=200)
    parser.add_argument("--zip-root", default=str(ZIP_ROOT))
    args = parser.parse_args(argv)

    client = KaggleReplayClient(
        pacer=RequestPacer(interval_seconds=1.0)
    )
    zip_root = Path(args.zip_root)
    zip_root.mkdir(parents=True, exist_ok=True)

    if args.list_index or args.latest is not None:
        index = download_index(client, zip_root / "index")
        if args.list_index:
            for row in index:
                print(
                    f"{row['date']}  episodes={row['episode_count']:>6}  "
                    f"{row['total_bytes'] / 1e9:6.1f} GB raw  "
                    f"top={row['top_avg_score']:.0f}"
                )
            return 0
        for row in index[-args.latest :]:
            download_daily(client, row["date"], zip_root)

    for date in args.date:
        download_daily(client, date, zip_root)

    episode_ids = list(args.episode)
    if args.submission is not None:
        episodes = client.list_submission_episodes(args.submission)
        episode_ids.extend(
            int(row["id"]) for row in episodes if row.get("id")
        )
        print(
            f"submission {args.submission}: {len(episodes)} episodes "
            "listed"
        )
    date = _now()[:10]
    for episode_id in episode_ids[: args.max_episodes]:
        document = fetch_episode_json(
            episode_id,
            authed_fallback=client.fetch_episode_replay,
            pacer=client.pacer,
        )
        import json as _json

        payload = _json.dumps(document).encode("utf-8")
        path = save_raw_episode(date, episode_id, payload)
        append_provenance(
            provenance_row(
                episode_id=episode_id,
                source="kaggleusercontent",
                fetched_at=_now(),
                sha256=sha256_bytes(payload),
                extra={"path": str(path)},
            )
        )
        print(f"episode {episode_id} -> {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
