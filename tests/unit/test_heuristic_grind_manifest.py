from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokemon_tcg_ai.grind_manifest import (
    HEURISTIC_GRIND_DECKS,
    HeuristicGrindManifestError,
    load_heuristic_grind_manifest,
)


ROOT = Path(__file__).resolve().parents[2]
MANIFEST = ROOT / "configs" / "evaluation" / "heuristic_grind_v1.json"


def test_frozen_heuristic_manifest_has_exact_schedule_and_no_search() -> None:
    manifest = load_heuristic_grind_manifest(MANIFEST)

    assert manifest.decks == HEURISTIC_GRIND_DECKS
    assert len(manifest.jobs) == 520
    assert {job.candidate_seat for job in manifest.jobs} == {0, 1}
    assert {job.policy_seed for job in manifest.jobs} == set(range(10))
    assert all(job.candidate_policy == "strategic" for job in manifest.jobs)
    assert all(job.reference_policy != "strategic_search" for job in manifest.jobs)
    ring = [
        job
        for job in manifest.jobs
        if job.suite == "cross_style_ring_generic"
        and job.matchup_index == 7
        and job.policy_seed == 0
        and job.candidate_seat == 0
    ]
    assert len(ring) == 1
    assert ring[0].candidate_deck == HEURISTIC_GRIND_DECKS[-1]
    assert ring[0].reference_deck == HEURISTIC_GRIND_DECKS[0]


def test_manifest_fingerprint_rejects_schedule_tampering() -> None:
    raw = json.loads(MANIFEST.read_text(encoding="utf-8"))
    raw["candidate_policy"] = "strategic_search"

    with pytest.raises(HeuristicGrindManifestError, match="fingerprint"):
        load_heuristic_grind_manifest(raw)
