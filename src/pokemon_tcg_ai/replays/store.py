"""Raw replay storage layout and provenance manifest."""

from __future__ import annotations

import hashlib
import json
import zipfile
from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

REPLAY_PROVENANCE_VERSION = "replay-provenance.v1"

RAW_ROOT = Path("data/replays/raw")
ZIP_ROOT = Path("data/replays/zips")
PARQUET_ROOT = Path("data/replays/parquet")
PROVENANCE_PATH = Path("data/replays/manifest.jsonl")


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def raw_episode_path(
    date: str, episode_id: int | str, root: Path = RAW_ROOT
) -> Path:
    return root / date / f"{episode_id}.json"


def save_raw_episode(
    date: str,
    episode_id: int | str,
    payload: bytes,
    *,
    root: Path = RAW_ROOT,
) -> Path:
    path = raw_episode_path(date, episode_id, root)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(payload)
    return path


def provenance_row(
    *,
    episode_id: int | str,
    source: str,
    fetched_at: str,
    sha256: str,
    extra: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    row = {
        "provenance_version": REPLAY_PROVENANCE_VERSION,
        "episode_id": str(episode_id),
        "source": source,
        "fetched_at": fetched_at,
        "sha256": sha256,
    }
    if extra:
        row.update(extra)
    return row


def append_provenance(
    row: Mapping[str, Any], *, path: Path = PROVENANCE_PATH
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), sort_keys=True) + "\n")


def load_provenance(
    *, path: Path = PROVENANCE_PATH
) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def iter_zip_episodes(
    zip_path: Path,
    *,
    start: int = 0,
    limit: int | None = None,
) -> Iterator[tuple[str, dict[str, Any] | None, bytes]]:
    """Yield ``(episode_id, document, raw_bytes)`` straight from a zip.

    Streams the official daily dataset archives without extracting the
    ~21 GB/day uncompressed JSON to disk.  Non-JSON members are skipped;
    a member that fails to parse (or is not an object) yields ``None`` as
    its document so callers can count corruption instead of silently
    losing episodes.

    ``start`` / ``limit`` select a contiguous range over the sorted JSON
    member list so calibration can shard one archive without extracting it.
    """

    with zipfile.ZipFile(zip_path) as archive:
        names = sorted(
            name for name in archive.namelist() if name.endswith(".json")
        )
        selected = names[start:] if limit is None else names[start : start + limit]
        for name in selected:
            episode_id = Path(name).stem
            payload = archive.read(name)
            try:
                document = json.loads(payload)
            except json.JSONDecodeError:
                document = None
            if not isinstance(document, dict):
                document = None
            yield episode_id, document, payload


__all__ = [
    "PARQUET_ROOT",
    "PROVENANCE_PATH",
    "RAW_ROOT",
    "REPLAY_PROVENANCE_VERSION",
    "ZIP_ROOT",
    "append_provenance",
    "iter_zip_episodes",
    "load_provenance",
    "provenance_row",
    "raw_episode_path",
    "save_raw_episode",
    "sha256_bytes",
]
