"""Focused coverage for deck clustering and lake trajectory materialization."""
from __future__ import annotations

from pokemon_tcg_ai.replays.deck_atlas import card_count_jaccard, cluster_near_duplicates
from pokemon_tcg_ai.replays.lake_read import load_table
from pokemon_tcg_ai.replays.lake_write import write_episode_batch
from pokemon_tcg_ai.replays.semantic import extract_episode
from pokemon_tcg_ai.replays.trajectory_write import build_trajectory_labels
from tests.replays.support import card_table, synthetic_episode


def test_card_count_jaccard_and_transitive_near_duplicate_clusters() -> None:
    inventories = {
        "a": {1: 4, 2: 4, 3: 52},
        "b": {1: 4, 2: 4, 3: 51, 4: 1},
        "c": {9: 60},
    }
    assert card_count_jaccard(inventories["a"], inventories["b"]) == 59 / 61
    assert cluster_near_duplicates(inventories, threshold=0.95) == [["a", "b"], ["c"]]


def test_trajectory_writer_labels_extracted_synthetic_decisions(tmp_path) -> None:
    extraction = extract_episode(
        "fixture-trajectory",
        synthetic_episode(),
        date="2026-06-16",
        source_zip="fixture.zip",
        source_zip_sha256="e" * 64,
        payload=b'{"id":"fixture-trajectory"}',
        cards=card_table(),
    )
    write_episode_batch(
        root=tmp_path,
        date="2026-06-16",
        source_zip="fixture.zip",
        source_sha256="e" * 64,
        extractions=[extraction],
    )
    paths = build_trajectory_labels(root=tmp_path, workers=2)
    labels = load_table("trajectory_labels", root=tmp_path)
    assert len(paths) == 1
    assert set(labels["decision_id"]) == {row["decision_id"] for row in extraction.decisions}
    assert set(labels["label_version"]) == {"replay-trajectory-labels.v1"}
