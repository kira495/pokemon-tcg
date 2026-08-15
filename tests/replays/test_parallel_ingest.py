"""Planning and resumable ingest tests with a tiny synthetic archive."""

from __future__ import annotations

import hashlib
import json
import zipfile
from pathlib import Path

import pokemon_tcg_ai.replays.parallel_ingest as parallel_ingest
from pokemon_tcg_ai.replays.parallel_ingest import plan_archive_work, run_ingest
from tests.replays.support import card_table, synthetic_episode


def _write_synthetic_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        for episode_id in ("9001", "9002"):
            archive.writestr(f"{episode_id}.json", json.dumps(synthetic_episode()))


def _source(path: Path, *, episode_count: int = 2) -> dict[str, object]:
    return {
        "path": str(path),
        "date": "2026-06-16",
        "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        "size_bytes": path.stat().st_size,
        "index_episode_count": episode_count,
    }


def test_plan_archive_work_batches_deterministically(tmp_path: Path) -> None:
    archive = tmp_path / "episodes.zip"
    _write_synthetic_zip(archive)
    source = _source(archive, episode_count=5)

    units = plan_archive_work([source], episode_batch_size=2)

    assert [(unit.shard_index, unit.member_start, unit.member_limit) for unit in units] == [
        (0, 0, 2),
        (1, 2, 2),
        (2, 4, 2),
    ]


def test_run_ingest_resumes_and_has_stable_single_worker_fingerprint(
    tmp_path: Path, monkeypatch
) -> None:
    archive = tmp_path / "episodes.zip"
    _write_synthetic_zip(archive)
    source = _source(archive)
    monkeypatch.setattr(parallel_ingest, "load_card_db", lambda _path: card_table())
    monkeypatch.setattr(parallel_ingest, "build_definition_link_index", lambda _cards: {})

    first = run_ingest(
        [source],
        lake_root=tmp_path / "lake_one",
        card_db_path=tmp_path / "unused.csv",
        worker_count=1,
        enforce_volume=False,
    )
    resumed = run_ingest(
        [source],
        lake_root=tmp_path / "lake_one",
        card_db_path=tmp_path / "unused.csv",
        worker_count=1,
        enforce_volume=False,
    )
    repeat = run_ingest(
        [source],
        lake_root=tmp_path / "lake_two",
        card_db_path=tmp_path / "unused.csv",
        worker_count=1,
        enforce_volume=False,
    )

    assert first["completed_now"] == 1
    assert resumed["completed_now"] == 0
    assert resumed["skipped_existing"] == 1
    assert first["results"][0]["batch_fingerprint"] == repeat["results"][0]["batch_fingerprint"]
