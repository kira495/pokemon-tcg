"""Zip-streaming ingest: extraction, dedupe, and table loading."""

from __future__ import annotations

import json
import zipfile
from pathlib import Path

import pytest

from pokemon_tcg_ai.replays.archetypes import (
    UNKNOWN_ARCHETYPE,
    classify_archetype,
)
from pokemon_tcg_ai.replays.ingest import ingest_zip, load_table
from tests.replays.support import (
    DECK_0,
    DECK_1,
    card_table,
    synthetic_episode,
)


def _write_zip(path: Path) -> None:
    with zipfile.ZipFile(path, "w") as archive:
        archive.writestr(
            "9001.json", json.dumps(synthetic_episode(rewards=(1, -1)))
        )
        archive.writestr(
            "9002.json", json.dumps(synthetic_episode(rewards=(-1, 1)))
        )
        archive.writestr("9003.json", "{ corrupt json")
        archive.writestr("notes.txt", "not an episode")


def test_classify_archetype_rule_order() -> None:
    cards = card_table()
    assert classify_archetype(DECK_0, cards) == "Dragapult"
    # Great Tusk + Crustle matches the compound rule before Crustle Wall.
    assert classify_archetype(DECK_1, cards) == "Great Tusk / Crustle"
    assert classify_archetype(None, cards) == UNKNOWN_ARCHETYPE
    assert classify_archetype([999], cards) == UNKNOWN_ARCHETYPE


def test_ingest_zip_extracts_and_dedupes(tmp_path: Path) -> None:
    zip_path = tmp_path / "episodes-2026-08-13.zip"
    _write_zip(zip_path)
    parquet_root = tmp_path / "parquet"
    cards = card_table()

    result = ingest_zip(
        zip_path, date="2026-08-13", cards=cards, parquet_root=parquet_root
    )
    assert result["ingested_episodes"] == 2
    assert result["ingested_decisions"] == 4
    assert result["corrupt_episodes"] == 1
    assert result["skipped_existing"] == 0

    episodes = load_table("episodes", parquet_root=parquet_root)
    assert len(episodes) == 2
    row = episodes[episodes["episode_id"] == "9001"].iloc[0]
    assert row["winner_seat"] == 0
    assert row["archetype_0"] == "Dragapult"
    assert row["archetype_1"] == "Great Tusk / Crustle"
    assert row["team_name_0"] == "alpha-team"
    assert row["updated_score_1"] == 873.5
    assert list(row["deck_0"]) == DECK_0

    decisions = load_table("decisions", parquet_root=parquet_root)
    assert len(decisions) == 4
    won = decisions[
        (decisions["episode_id"] == "9001") & (decisions["seat"] == 0)
    ]
    assert bool(won.iloc[0]["seat_is_winner"]) is True

    # Re-ingesting the same zip is a no-op.
    again = ingest_zip(
        zip_path, date="2026-08-13", cards=cards, parquet_root=parquet_root
    )
    assert again["ingested_episodes"] == 0
    assert again["skipped_existing"] == 2
    assert len(load_table("episodes", parquet_root=parquet_root)) == 2


def test_ingest_respects_limit_and_loads_by_date(tmp_path: Path) -> None:
    zip_path = tmp_path / "episodes-2026-08-14.zip"
    _write_zip(zip_path)
    parquet_root = tmp_path / "parquet"
    result = ingest_zip(
        zip_path,
        date="2026-08-14",
        cards=None,
        parquet_root=parquet_root,
        limit=1,
    )
    assert result["ingested_episodes"] == 1

    episodes = load_table(
        "episodes", parquet_root=parquet_root, dates=["2026-08-14"]
    )
    assert len(episodes) == 1
    # Without a card table no archetype columns are emitted.
    assert "archetype_0" not in episodes.columns

    with pytest.raises(FileNotFoundError):
        load_table(
            "episodes", parquet_root=parquet_root, dates=["1999-01-01"]
        )
    with pytest.raises(FileNotFoundError):
        load_table("episodes", parquet_root=tmp_path / "missing")
