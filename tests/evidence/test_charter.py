from __future__ import annotations

import dataclasses

import pytest

from pokemon_tcg_ai.evidence.authority import EvidenceKind
from pokemon_tcg_ai.evidence.charter import (
    STAGE_ORDER,
    Charter,
    CharterError,
    CharterStage,
    StageOutcome,
    StageSpec,
    Threshold,
    arena_stage_outcome,
    default_charter,
    evaluate_charter,
)


def _passing_outcomes() -> list[StageOutcome]:
    return [
        StageOutcome(
            stage=CharterStage.TARGETED_SHADOW_SLICE,
            metrics={
                "targeted_decisions_changed": 12.0,
                "untargeted_decisions_changed_rate": 0.0,
            },
            evidence=(EvidenceKind.HEURISTIC_SHADOW,),
        ),
        StageOutcome(
            stage=CharterStage.CONFIRMED_SEMANTIC_CASES,
            metrics={"case_failures": 0.0, "harmful_overrides": 0.0},
            evidence=(EvidenceKind.SEMANTIC_CASE,),
        ),
        StageOutcome(
            stage=CharterStage.AFFECTED_DECK_ARENA,
            metrics={"gate_promoted": 1.0, "safety_failures": 0.0, "ci_low": 0.02},
            evidence=(EvidenceKind.ARENA_OUTCOME,),
        ),
        StageOutcome(
            stage=CharterStage.STABLE_REGRESSION_CORE,
            metrics={"test_failures": 0.0, "semantic_freeze_drift": 0.0},
        ),
        StageOutcome(
            stage=CharterStage.VERSIONED_META_ANNEX,
            metrics={"meta_assumptions_recorded": 2.0},
        ),
        StageOutcome(
            stage=CharterStage.UNTOUCHED_CONFIRMATION,
            metrics={"gate_promoted": 1.0, "development_overlap": 0.0},
            evidence=(EvidenceKind.ARENA_OUTCOME,),
        ),
    ]


def test_default_charter_covers_the_canonical_stage_order() -> None:
    charter = default_charter("demo")
    assert tuple(spec.stage for spec in charter.stages) == STAGE_ORDER


def test_stages_must_be_declared_in_canonical_order() -> None:
    with pytest.raises(CharterError, match="canonical order"):
        Charter(
            charter_id="c",
            stages=(
                StageSpec(stage=CharterStage.AFFECTED_DECK_ARENA),
                StageSpec(stage=CharterStage.TARGETED_SHADOW_SLICE),
            ),
        )


def test_a_stage_may_appear_only_once() -> None:
    with pytest.raises(CharterError, match="at most once"):
        Charter(
            charter_id="c",
            stages=(
                StageSpec(stage=CharterStage.TARGETED_SHADOW_SLICE),
                StageSpec(stage=CharterStage.TARGETED_SHADOW_SLICE),
            ),
        )


def test_unknown_comparator_is_rejected() -> None:
    with pytest.raises(CharterError, match="unknown comparator"):
        Threshold(metric="m", comparator="approximately", bound=1.0)


def test_full_pass_promotes() -> None:
    charter = default_charter("demo")
    verdict = evaluate_charter(
        charter, _passing_outcomes(), precommitted_fingerprint=charter.fingerprint
    )
    assert verdict.decision == "promoted"
    assert all(stage.passed for stage in verdict.stage_verdicts)


def test_thresholds_cannot_be_relaxed_after_the_fact() -> None:
    """The precommitment property: an edited charter is refused outright."""

    charter = default_charter("demo")
    committed = charter.fingerprint
    relaxed = dataclasses.replace(
        charter,
        stages=tuple(
            dataclasses.replace(
                spec,
                thresholds=tuple(
                    dataclasses.replace(threshold, bound=-1.0)
                    if threshold.metric == "ci_low"
                    else threshold
                    for threshold in spec.thresholds
                ),
            )
            for spec in charter.stages
        ),
    )
    assert relaxed.fingerprint != committed
    with pytest.raises(CharterError, match="after they were committed"):
        evaluate_charter(
            relaxed, _passing_outcomes(), precommitted_fingerprint=committed
        )


def test_missing_stage_is_incomplete_not_rejected() -> None:
    charter = default_charter("demo")
    outcomes = [o for o in _passing_outcomes() if o.stage is not CharterStage.UNTOUCHED_CONFIRMATION]
    verdict = evaluate_charter(
        charter, outcomes, precommitted_fingerprint=charter.fingerprint
    )
    assert verdict.decision == "incomplete"
    assert "untouched_confirmation" in verdict.reason


def test_evaluation_stops_at_the_first_blocking_failure() -> None:
    charter = default_charter("demo")
    outcomes = _passing_outcomes()
    outcomes[1] = StageOutcome(
        stage=CharterStage.CONFIRMED_SEMANTIC_CASES,
        metrics={"case_failures": 1.0, "harmful_overrides": 0.0},
        evidence=(EvidenceKind.SEMANTIC_CASE,),
    )
    verdict = evaluate_charter(
        charter, outcomes, precommitted_fingerprint=charter.fingerprint
    )
    assert verdict.decision == "rejected"
    assert "confirmed_semantic_cases" in verdict.reason
    # Later stages are not evaluated once a blocking stage fails.
    assert len(verdict.stage_verdicts) == 2


def test_missing_required_evidence_fails_a_stage() -> None:
    charter = default_charter("demo")
    outcomes = _passing_outcomes()
    outcomes[0] = dataclasses.replace(outcomes[0], evidence=())
    verdict = evaluate_charter(
        charter, outcomes, precommitted_fingerprint=charter.fingerprint
    )
    assert verdict.decision == "rejected"
    assert "missing required evidence" in verdict.stage_verdicts[0].failures[0]


def test_unreported_metric_fails_a_blocking_threshold() -> None:
    charter = default_charter("demo")
    outcomes = _passing_outcomes()
    outcomes[0] = dataclasses.replace(outcomes[0], metrics={})
    verdict = evaluate_charter(
        charter, outcomes, precommitted_fingerprint=charter.fingerprint
    )
    assert verdict.decision == "rejected"
    assert "was not reported" in verdict.stage_verdicts[0].failures[0]


def test_non_blocking_threshold_warns_without_rejecting() -> None:
    charter = Charter(
        charter_id="warn",
        stages=(
            StageSpec(
                stage=CharterStage.AFFECTED_DECK_ARENA,
                required_evidence=(EvidenceKind.ARENA_OUTCOME,),
                thresholds=(
                    Threshold(
                        metric="latency", comparator="le", bound=1.0, blocking=False
                    ),
                ),
            ),
        ),
    )
    outcome = StageOutcome(
        stage=CharterStage.AFFECTED_DECK_ARENA,
        metrics={"latency": 5.0},
        evidence=(EvidenceKind.ARENA_OUTCOME,),
    )
    verdict = evaluate_charter(
        charter, [outcome], precommitted_fingerprint=charter.fingerprint
    )
    assert verdict.decision == "promoted"
    assert verdict.stage_verdicts[0].warnings


def test_charter_cleared_on_observational_evidence_still_refuses_promotion() -> None:
    """Passing every bar with only correlational evidence is not enough."""

    charter = Charter(
        charter_id="observational",
        stages=(
            StageSpec(
                stage=CharterStage.TARGETED_SHADOW_SLICE,
                required_evidence=(EvidenceKind.HEURISTIC_SHADOW,),
                thresholds=(
                    Threshold(
                        metric="targeted_decisions_changed", comparator="gt", bound=0.0
                    ),
                ),
            ),
        ),
    )
    outcome = StageOutcome(
        stage=CharterStage.TARGETED_SHADOW_SLICE,
        metrics={"targeted_decisions_changed": 9.0},
        evidence=(EvidenceKind.HEURISTIC_SHADOW,),
    )
    verdict = evaluate_charter(
        charter, [outcome], precommitted_fingerprint=charter.fingerprint
    )
    assert verdict.decision == "rejected"
    assert "does not authorize promotion" in verdict.reason


def test_duplicate_stage_outcomes_are_refused() -> None:
    charter = default_charter("demo")
    outcomes = _passing_outcomes()
    outcomes.append(outcomes[0])
    with pytest.raises(CharterError, match="at most one outcome"):
        evaluate_charter(
            charter, outcomes, precommitted_fingerprint=charter.fingerprint
        )


def test_arena_adapter_lifts_gate_fields() -> None:
    report = {
        "decision": "promoted",
        "reason": "aggregate_ci_positive_and_all_strata_noninferior",
        "aggregate": {"delta": 0.06, "ci95": [0.01, 0.11]},
        "strata": [{"noninferior": True}, {"noninferior": False}],
        "safety_failures": 0,
        "invalid_rate_breaches": [],
    }
    outcome = arena_stage_outcome(report)
    assert outcome.stage is CharterStage.AFFECTED_DECK_ARENA
    assert outcome.evidence == (EvidenceKind.ARENA_OUTCOME,)
    assert outcome.metrics["gate_promoted"] == 1.0
    assert outcome.metrics["ci_low"] == 0.01
    assert outcome.metrics["noninferior_strata_fraction"] == 0.5


def test_arena_adapter_marks_a_rejected_gate() -> None:
    report = {
        "decision": "rejected",
        "aggregate": {"delta": -0.03, "ci95": [-0.08, -0.01]},
        "strata": [],
        "safety_failures": 2,
        "invalid_rate_breaches": ["deck-a"],
    }
    outcome = arena_stage_outcome(report)
    assert outcome.metrics["gate_promoted"] == 0.0
    assert outcome.metrics["safety_failures"] == 2.0
    assert outcome.metrics["invalid_rate_breaches"] == 1.0
