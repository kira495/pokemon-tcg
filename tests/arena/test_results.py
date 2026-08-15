"""Result store validation, torn-tail tolerance, and reconciliation."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokemon_tcg_ai.arena.results import (
    append_result_row,
    load_result_rows,
    next_attempt_indices,
    read_manifest,
    select_job_results,
    write_manifest,
)
from pokemon_tcg_ai.arena.schedule import ArenaValidationError
from tests.arena.support import result_row, small_manifest


def test_manifest_round_trip(tmp_path: Path) -> None:
    manifest = small_manifest()
    write_manifest(manifest, tmp_path)
    assert read_manifest(tmp_path).fingerprint == manifest.fingerprint


def test_tampered_manifest_is_rejected(tmp_path: Path) -> None:
    manifest = small_manifest()
    path = write_manifest(manifest, tmp_path)
    stored = json.loads(path.read_text())
    stored["manifest"]["base_seed"] += 1
    path.write_text(json.dumps(stored))
    with pytest.raises(ArenaValidationError):
        read_manifest(tmp_path)


def test_load_validates_and_tolerates_torn_tail(tmp_path: Path) -> None:
    manifest = small_manifest()
    rows_path = tmp_path / "results-1.jsonl"
    append_result_row(rows_path, result_row(manifest.jobs[0], manifest))
    with rows_path.open("a") as handle:
        handle.write('{"result_version": "arena-match-res')  # torn write
    rows = load_result_rows(tmp_path, manifest)
    assert len(rows) == 1

    # A torn line anywhere else is corruption, not a crash artifact.
    bad_path = tmp_path / "results-2.jsonl"
    bad_path.write_text(
        '{"broken\n'
        + json.dumps(result_row(manifest.jobs[1], manifest))
        + "\n"
    )
    with pytest.raises(ArenaValidationError):
        load_result_rows(tmp_path, manifest)


def test_load_rejects_foreign_unknown_and_duplicate(tmp_path: Path) -> None:
    manifest = small_manifest()
    other = small_manifest(base_seed=99)
    row = result_row(manifest.jobs[0], manifest)

    (tmp_path / "results-1.jsonl").write_text(
        json.dumps(dict(row, manifest_fingerprint=other.fingerprint)) + "\n"
    )
    with pytest.raises(ArenaValidationError):
        load_result_rows(tmp_path, manifest)

    (tmp_path / "results-1.jsonl").write_text(
        json.dumps(dict(row, result_version="bogus.v9")) + "\n"
    )
    with pytest.raises(ArenaValidationError):
        load_result_rows(tmp_path, manifest)

    (tmp_path / "results-1.jsonl").write_text(
        json.dumps(row) + "\n" + json.dumps(row) + "\n"
    )
    with pytest.raises(ArenaValidationError):
        load_result_rows(tmp_path, manifest)


def test_watchdog_race_reconciles_to_worker_row(tmp_path: Path) -> None:
    manifest = small_manifest()
    job = manifest.jobs[0]
    worker = result_row(job, manifest, outcome_a="win")
    synthesized = result_row(
        job,
        manifest,
        outcome_a=None,
        terminal=False,
        legal=False,
        issues=("worker_timeout",),
        worker_id=None,
    )
    (tmp_path / "results-9.jsonl").write_text(json.dumps(worker) + "\n")
    (tmp_path / "results-parent.jsonl").write_text(
        json.dumps(synthesized) + "\n"
    )
    rows = load_result_rows(tmp_path, manifest)
    assert len(rows) == 1
    assert rows[0]["outcome_a"] == "win"


def test_select_job_results_prefers_earliest_played_terminal() -> None:
    manifest = small_manifest()
    job = manifest.jobs[0]
    played_0 = result_row(job, manifest, outcome_a="win", attempt_index=0)
    played_1 = result_row(job, manifest, outcome_a="loss", attempt_index=1)
    selected = select_job_results([played_1, played_0])
    assert selected[job.job_id]["outcome_a"] == "win"

    failure = result_row(
        job,
        manifest,
        outcome_a=None,
        terminal=True,
        legal=False,
        issues=("worker_timeout",),
        worker_id=None,
    )
    selected = select_job_results([failure, played_1])
    assert selected[job.job_id]["outcome_a"] == "loss"

    selected = select_job_results([failure])
    assert selected[job.job_id]["completion_issues"] == ["worker_timeout"]


def test_next_attempt_indices_continue_after_recorded_attempts() -> None:
    manifest = small_manifest()
    first, second = manifest.jobs[:2]
    rows = [
        result_row(first, manifest, attempt_index=0),
        result_row(first, manifest, attempt_index=1),
        result_row(second, manifest, attempt_index=4),
    ]

    assert next_attempt_indices(rows) == {
        first.job_id: 2,
        second.job_id: 5,
    }
