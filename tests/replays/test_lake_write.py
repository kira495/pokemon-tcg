"""Shard writer coverage for the semantic replay lake."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from pokemon_tcg_ai.replays.lake_paths import checkpoint_path, quarantine_path
from pokemon_tcg_ai.replays.lake_write import (
    atomic_write_parquet,
    completed_work_keys,
    write_episode_batch,
)
from pokemon_tcg_ai.replays.semantic import extract_episode
from tests.replays.support import card_table, synthetic_episode


def test_atomic_write_parquet_replaces_target_without_temp_files(tmp_path: Path) -> None:
    path = tmp_path / "table.parquet"
    atomic_write_parquet(pd.DataFrame([{"value": 1}]), path)
    atomic_write_parquet(pd.DataFrame([{"value": 2}]), path)

    assert pd.read_parquet(path).to_dict("records") == [{"value": 2}]
    assert not list(tmp_path.glob(".*.tmp.parquet"))


def test_batch_writes_sources_checkpoint_and_quarantine(tmp_path: Path) -> None:
    good = extract_episode(
        "good",
        synthetic_episode(),
        date="2026-06-16",
        source_zip="episodes.zip",
        source_zip_sha256="a" * 64,
        payload=b'{"id":"good"}',
        cards=card_table(),
    )
    bad = extract_episode(
        "bad",
        None,
        date="2026-06-16",
        source_zip="episodes.zip",
        source_zip_sha256="a" * 64,
        payload=b"bad",
    )

    checkpoint = write_episode_batch(
        root=tmp_path,
        date="2026-06-16",
        source_zip="episodes.zip",
        source_sha256="a" * 64,
        extractions=[good, bad],
        shard_index=3,
        size_bytes=123,
        index_episode_count=2,
    )

    sources = Path(checkpoint["paths"]["sources"])
    assert sources.exists()
    assert pd.read_parquet(sources).iloc[0]["size_bytes"] == 123
    assert completed_work_keys(tmp_path) == {"2026-06-16|" + "a" * 64 + "|3"}
    assert json.loads(checkpoint_path(tmp_path).read_text().splitlines()[0])["status"] == "completed"
    quarantined = [json.loads(line) for line in quarantine_path(tmp_path).read_text().splitlines()]
    assert any(row["episode_id"] == "bad" for row in quarantined)
