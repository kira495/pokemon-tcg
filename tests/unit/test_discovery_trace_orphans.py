"""A worker rebuild can leave orphaned trace envelopes under a reused attempt.

`arena/executor` rebuilds a worker that dies mid-game and re-executes its job,
but ``attempt_index`` only advances for attempts that recorded a result row.
So the abandoned execution's envelopes stay in the trace log carrying the same
(job_id, attempt_index) as the retained game -- and because CABT match RNG is
uncontrolled, they describe a different game with different fingerprints.

Observed for real: a 1004-game run at 28 workers produced 6 rebuilds, one of
which left 79 orphaned envelopes and blocked report generation outright.
"""

from __future__ import annotations

import gzip
import hashlib
import json
from pathlib import Path

import pytest

from pokemon_tcg_ai.heuristic_discovery import (
    HEURISTIC_DECISION_TRACE_VERSION,
    HEURISTIC_DISCOVERY_TRACE_FORMAT,
    HeuristicDiscoveryError,
    load_discovery_traces,
)


class _FakeJob:
    def __init__(self, job_id: str) -> None:
        self.job_id = job_id


class _FakeExecution:
    """Only the surface ``load_discovery_traces`` actually reads."""

    def __init__(self, fingerprint: str, job_ids: tuple[str, ...]) -> None:
        self.fingerprint = fingerprint
        self.jobs = tuple(_FakeJob(job_id) for job_id in job_ids)


FINGERPRINT = "execution-fingerprint"
JOB = "job-1"


def _trace(label: str) -> dict:
    """Build a self-authenticating decision trace.

    ``trace_fingerprint`` is a SHA-256 over the rest of the trace, so it cannot
    be chosen -- ``label`` varies ``trace_id`` and the fingerprint follows.
    """

    trace = {
        "schema_version": HEURISTIC_DECISION_TRACE_VERSION,
        "trace_id": f"trace-{label}",
        "baseline_version": "baseline",
        "strategic_state_fingerprint": "state",
        "prompt_fingerprint": "prompt",
        "selected_candidate_id": "candidate-0",
        "selected_indices": [0],
        "retained_candidates": [{"candidate_id": "candidate-0"}],
        "comparisons": [],
        "agenda_before": [],
        "agenda_after": [],
        "probability_estimates": [],
        "opponent_scenario_evidence": [],
        "tactical_probe_results": [],
        "fallback": None,
    }
    trace["trace_fingerprint"] = hashlib.sha256(
        json.dumps(trace, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    return trace


def _fingerprint_of(label: str) -> str:
    return _trace(label)["trace_fingerprint"]


def _envelope(*, decision_index: int, label: str, attempt: int = 0) -> dict:
    return {
        "envelope_version": HEURISTIC_DISCOVERY_TRACE_FORMAT,
        "manifest_fingerprint": FINGERPRINT,
        "job_id": JOB,
        "attempt_index": attempt,
        "role": "a",
        "decision_index": decision_index,
        "trace": _trace(label),
    }


def _write(out_dir: Path, envelopes: list[dict], *, name: str = "traces-1.jsonl.gz") -> None:
    path = out_dir / name
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        for envelope in envelopes:
            handle.write(json.dumps(envelope) + "\n")


def _selected(fingerprints: tuple[str, ...]) -> dict:
    return {
        JOB: {
            "attempt_index": 0,
            "statuses": ["DONE", "DONE"],
            "heuristic_trace_fingerprints": {"a": list(fingerprints)},
        }
    }


def test_orphaned_envelopes_from_a_rebuild_are_discarded(tmp_path: Path) -> None:
    """The retained game's traces load; the abandoned run's are dropped."""

    retained = tuple(_fingerprint_of(label) for label in ("fp-0", "fp-1", "fp-2"))
    envelopes = [
        # Abandoned execution: same job and attempt, different game.
        _envelope(decision_index=0, label="orphan-0"),
        _envelope(decision_index=1, label="orphan-1"),
        # Retained execution.
        _envelope(decision_index=0, label="fp-0"),
        _envelope(decision_index=1, label="fp-1"),
        _envelope(decision_index=2, label="fp-2"),
    ]
    _write(tmp_path, envelopes)

    diagnostics: dict = {}
    traces = load_discovery_traces(
        tmp_path,
        _FakeExecution(FINGERPRINT, (JOB,)),
        _selected(retained),
        diagnostics,
    )

    assert [trace["trace_fingerprint"] for trace in traces] == list(retained)
    assert diagnostics["orphaned_trace_envelopes"] == 2
    assert diagnostics["retained_trace_envelopes"] == 3


def test_a_declared_trace_with_no_envelope_is_an_error(tmp_path: Path) -> None:
    """Discarding orphans must not be able to hide genuine loss."""

    _write(
        tmp_path,
        [
            _envelope(decision_index=0, label="fp-0"),
            # decision 1 is declared below but never written.
            _envelope(decision_index=2, label="fp-2"),
        ],
    )

    with pytest.raises(HeuristicDiscoveryError, match="no matching envelope"):
        load_discovery_traces(
            tmp_path,
            _FakeExecution(FINGERPRINT, (JOB,)),
            _selected(tuple(_fingerprint_of(l) for l in ("fp-0", "fp-1", "fp-2"))),
        )


def test_all_envelopes_orphaned_is_still_an_error(tmp_path: Path) -> None:
    """A completely mismatched trace log must not pass as 'all orphans'."""

    _write(
        tmp_path,
        [
            _envelope(decision_index=0, label="orphan-0"),
            _envelope(decision_index=1, label="orphan-1"),
        ],
    )

    with pytest.raises(HeuristicDiscoveryError, match="no matching envelope"):
        load_discovery_traces(
            tmp_path,
            _FakeExecution(FINGERPRINT, (JOB,)),
            _selected(tuple(_fingerprint_of(l) for l in ("fp-0", "fp-1"))),
        )


def test_two_envelopes_matching_one_slot_remain_an_error(tmp_path: Path) -> None:
    """Genuine duplication is still corruption, not an orphan."""

    _write(
        tmp_path,
        [
            _envelope(decision_index=0, label="fp-0"),
            _envelope(decision_index=0, label="fp-0"),
        ],
    )

    with pytest.raises(HeuristicDiscoveryError, match="duplicate selected trace"):
        load_discovery_traces(
            tmp_path,
            _FakeExecution(FINGERPRINT, (JOB,)),
            _selected((_fingerprint_of("fp-0"),)),
        )


def test_clean_run_reports_no_orphans(tmp_path: Path) -> None:
    _write(
        tmp_path,
        [
            _envelope(decision_index=0, label="fp-0"),
            _envelope(decision_index=1, label="fp-1"),
        ],
    )

    diagnostics: dict = {}
    traces = load_discovery_traces(
        tmp_path,
        _FakeExecution(FINGERPRINT, (JOB,)),
        _selected(tuple(_fingerprint_of(l) for l in ("fp-0", "fp-1"))),
        diagnostics,
    )
    assert len(traces) == 2
    assert diagnostics["orphaned_trace_envelopes"] == 0


def test_envelopes_from_a_non_selected_attempt_are_ignored(tmp_path: Path) -> None:
    """Retried jobs keep only the attempt that produced the retained result."""

    _write(
        tmp_path,
        [
            _envelope(decision_index=0, label="old-0", attempt=1),
            _envelope(decision_index=0, label="fp-0", attempt=0),
        ],
    )

    diagnostics: dict = {}
    traces = load_discovery_traces(
        tmp_path,
        _FakeExecution(FINGERPRINT, (JOB,)),
        _selected((_fingerprint_of("fp-0"),)),
        diagnostics,
    )
    assert len(traces) == 1
    # A different attempt index is skipped before the orphan check.
    assert diagnostics["orphaned_trace_envelopes"] == 0
