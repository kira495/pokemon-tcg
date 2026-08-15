from __future__ import annotations

import json
from pathlib import Path

import pytest

from pokemon_tcg_ai.heuristic_discovery import (
    EXPECTED_SUITE_GAME_COUNTS,
    REPRESENTATIVE_SPECIALISTS,
    SPECIALIST_NATIVE_DECKS,
    HeuristicDiscoveryError,
    _trace_category,
    _trace_decision_structure,
    build_discovery_execution,
    build_discovery_report,
    build_review_queue,
    load_heuristic_discovery_plan,
    read_discovery_execution,
    write_discovery_execution,
)
from pokemon_tcg_ai.policies.registry import POLICY_REGISTRY


ROOT = Path(__file__).resolve().parents[2]
PLAN_PATH = ROOT / "configs" / "evaluation" / "heuristic_discovery_v1.json"


def _plan():
    return load_heuristic_discovery_plan(PLAN_PATH)


def _execution():
    plan = _plan()
    paths = {
        path
        for job in plan.jobs
        for path in (job.candidate_deck, job.reference_deck)
    }
    decks = {
        path: tuple([index + 1] * 60)
        for index, path in enumerate(sorted(paths))
    }
    return build_discovery_execution(
        plan,
        deck_card_ids=decks,
        card_db_path="data/EN_Card_Data.csv",
        episode_step_limit=10_000,
    )


def test_discovery_plan_freezes_exact_1004_game_schedule() -> None:
    plan = _plan()

    assert len(plan.jobs) == 1004
    assert plan.expected_suite_game_counts == EXPECTED_SUITE_GAME_COUNTS
    assert {job.candidate_seat for job in plan.jobs} == {0, 1}
    assert all(job.candidate_policy == "strategic" for job in plan.jobs)
    assert all(job.reference_policy != "strategic_search" for job in plan.jobs)
    assert set(plan.reserved_holdout_policy_seeds).isdisjoint(
        plan.all_policy_seeds
    )
    references = {job.reference_policy for job in plan.jobs}
    assert references == {
        "first",
        "random",
        "generic",
        *(policy for policy, _deck in SPECIALIST_NATIVE_DECKS),
    }


def test_discovery_assigns_native_and_cross_decks_deliberately() -> None:
    plan = _plan()
    native = dict(SPECIALIST_NATIVE_DECKS)

    native_jobs = [
        job for job in plan.jobs if job.suite == "native_specialist_mirror"
    ]
    assert len(native_jobs) == 220
    assert all(
        job.candidate_deck == native[job.reference_policy]
        and job.reference_deck == native[job.reference_policy]
        for job in native_jobs
    )

    cross_jobs = [
        job for job in plan.jobs if job.suite == "cross_archetype_discovery"
    ]
    assert len(cross_jobs) == 288
    assert {job.reference_policy for job in cross_jobs} == set(
        REPRESENTATIVE_SPECIALISTS
    )
    assert all(job.candidate_deck in plan.decks for job in cross_jobs)
    assert all(
        job.reference_deck == native[job.reference_policy]
        for job in cross_jobs
    )


def test_discovery_native_decks_match_registered_specialists() -> None:
    assert all(
        POLICY_REGISTRY[policy].default_deck == deck
        for policy, deck in SPECIALIST_NATIVE_DECKS
    )


def test_discovery_plan_fingerprint_rejects_tampering() -> None:
    raw = json.loads(PLAN_PATH.read_text(encoding="utf-8"))
    raw["cross_policy_seeds"] = [10, 11, 99]

    with pytest.raises(HeuristicDiscoveryError, match="fingerprint"):
        load_heuristic_discovery_plan(raw)


def test_execution_manifest_round_trips_and_preserves_job_contract(
    tmp_path: Path,
) -> None:
    execution = _execution()
    write_discovery_execution(execution, tmp_path)
    restored = read_discovery_execution(tmp_path)

    assert restored.fingerprint == execution.fingerprint
    assert len(restored.jobs) == 1004
    for item in restored.execution_jobs:
        assert item.arena.policy_a_key == "strategic"
        assert item.arena.policy_b_key == item.discovery.reference_policy
        assert item.arena.policy_a_seat == item.discovery.candidate_seat
        assert item.arena.policy_seed == item.discovery.policy_seed


def _telemetry(decisions: int = 3) -> dict:
    return {
        "decisions": decisions,
        "invalid_selections": 0,
        "callback_errors": [],
        "fallback_count": 0,
        "attack_selection_count": 1,
        "decision_latency": {
            "count": decisions,
            "total_seconds": 0.3,
        },
    }


def _result(job, outcome: str) -> dict:
    return {
        "job_id": job.job_id,
        "attempt_index": 0,
        "statuses": ["DONE", "DONE"],
        "legal_completion": True,
        "completion_issues": [],
        "outcome_a": outcome,
        "terminal_reason": "prizes_taken",
        "step_count": 80,
        "final_turn": 6,
        "telemetry_a": _telemetry(),
        "heuristic_trace_counts": {"a": 0},
        "heuristic_trace_fingerprints": {"a": []},
    }


def _trace_for_category(
    role_tags: list[str],
    *,
    selected_as_fallback: bool = False,
    unresolved: bool = False,
    error: str | None = None,
    legal_selection_count: int = 1,
) -> dict:
    return {
        "selected_candidate_id": "candidate:1",
        "retained_candidates": [
            {
                "candidate_id": "candidate:1",
                "semantic_identity": {"role_tags": role_tags},
                "transition_unresolved_fields": (
                    ["unknown_effect"] if unresolved else []
                ),
                "assessment": {"confidence": 0.25},
                "component_scores": [
                    {
                        "code": "resource_sufficiency",
                        "missing_inputs": [],
                    },
                    {
                        "code": "terminal",
                        "missing_inputs": ["terminal_outcome"],
                    },
                ],
            }
        ],
        "fallback": {
            "selected_as_fallback": selected_as_fallback,
            "error": error,
            "generation_report": {
                "legal_selection_count": legal_selection_count,
            },
        },
    }


def test_trace_category_does_not_treat_legal_fallback_or_uncertainty_as_error() -> None:
    forced_resource = _trace_for_category(
        ["attach_energy"],
        selected_as_fallback=True,
    )
    uncertain_attack = _trace_for_category(
        ["attack"],
        unresolved=True,
    )
    failed = _trace_for_category(["draw"], error="pipeline failure")

    assert _trace_category(forced_resource) == "resource"
    assert _trace_category(uncertain_attack) == "tactical"
    assert _trace_category(failed) == "robustness"

    structure = _trace_decision_structure(forced_resource)
    assert structure == {
        "legal_selection_count": 1,
        "fallback_candidate_selected": True,
        "selected_transition_unresolved": False,
        "selected_assessment_confidence": 0.25,
        "available_component_codes": ["resource_sufficiency"],
    }


def test_report_stratifies_partial_results_and_builds_review_queue() -> None:
    execution = _execution()
    first, second = execution.jobs[:2]
    selected = {
        first.job_id: _result(first, "loss"),
        second.job_id: _result(second, "win"),
    }

    report = build_discovery_report(execution, selected)
    assert report["health"] == {
        "scheduled_games": 1004,
        "recorded_games": 2,
        "legal_completions": 2,
        "legal_completion_rate": 1.0,
        "completion_issue_counts": {},
    }
    mirror_random = next(
        row for row in report["suites"] if row["suite"] == "mirror_random"
    )
    assert mirror_random["scheduled_games"] == 160
    assert mirror_random["legal_games"] == 2
    assert mirror_random["score_rate"] == 0.5
    assert report["candidate_telemetry"]["decisions"] == 6
    structure = report["trace_contract"]["decision_structure"]
    assert structure["multi_legal_choice_count"] == 0
    assert structure["fallback_candidate_selected_count"] == 0
    assert structure["selected_assessment_confidence_mean"] is None
    assert structure["available_components"] == {}

    queue = build_review_queue(execution, selected)
    assert [item["outcome"] for item in queue["items"]] == ["loss", "win"]
    assert all(
        item["review"]["status"] == "unreviewed"
        for item in queue["items"]
    )
