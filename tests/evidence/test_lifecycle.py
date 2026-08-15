from __future__ import annotations

import pytest

from pokemon_tcg_ai.evidence.authority import EvidenceKind
from pokemon_tcg_ai.evidence.lifecycle import (
    GATE_STATES,
    Adjudication,
    AutomatedTriage,
    Case,
    CaseLifecycleError,
    CaseState,
    GateResult,
    case_from_case_bank_row,
    legal_transitions,
    summarize,
)

CASE_BANK_ROW = {
    "case_id": "case:decision-1",
    "decision_id": "decision-1",
    "episode_id": "episode-1",
    "seat": 0,
    "semantic_context": "('MAIN', 'MAIN')",
    "selection_reason": "heuristic_semantic_disagreement",
    "earliest_likely_layer": "heuristic_scoring",
    "review_status": "unreviewed",
    "case_bank_version": "replay-critical-case-bank.v1",
}


def _triaged() -> Case:
    case = case_from_case_bank_row(CASE_BANK_ROW)
    case = case.advance(CaseState.SHADOW_REPRODUCED, actor="shadow")
    return case.advance(CaseState.TRIAGED, actor="triage")


def _adjudicated(*, is_defect: bool = True) -> Case:
    return _triaged().advance(
        CaseState.ADJUDICATED,
        actor="reviewer",
        adjudication=Adjudication(
            adjudicator="reviewer",
            is_defect=is_defect,
            rationale="prize route ignored",
            evidence=(EvidenceKind.SEMANTIC_CASE,),
        ),
    )


def test_case_bank_row_starts_observed_with_only_an_automated_hint() -> None:
    case = case_from_case_bank_row(CASE_BANK_ROW)
    assert case.state is CaseState.OBSERVED
    assert case.triage is not None
    assert case.adjudication is None
    assert case.confirmed_defect is False


def test_producer_review_status_does_not_seed_our_state() -> None:
    """An upstream default must not decide where a case starts here."""

    row = dict(CASE_BANK_ROW, review_status="adjudicated")
    assert case_from_case_bank_row(row).state is CaseState.OBSERVED


def test_case_bank_row_requires_identity() -> None:
    with pytest.raises(CaseLifecycleError):
        case_from_case_bank_row({"decision_id": "d"})


def test_automated_triage_is_not_adjudication() -> None:
    """The central separation: a machine hint cannot confirm a defect."""

    case = _triaged()
    assert case.triage.earliest_likely_layer == "heuristic_scoring"
    assert case.confirmed_defect is False
    with pytest.raises(CaseLifecycleError, match="cannot stand in"):
        case.advance(CaseState.ADJUDICATED, actor="bot")


def test_adjudication_requires_an_identity_and_a_rationale() -> None:
    with pytest.raises(CaseLifecycleError, match="adjudicator identity"):
        Adjudication(adjudicator="   ", is_defect=True, rationale="x")
    with pytest.raises(CaseLifecycleError, match="rationale"):
        Adjudication(adjudicator="reviewer", is_defect=True, rationale=" ")


def test_only_a_confirmed_defect_becomes_a_patch_candidate() -> None:
    not_a_defect = _adjudicated(is_defect=False)
    with pytest.raises(CaseLifecycleError, match="adjudicated as a defect"):
        not_a_defect.advance(CaseState.PATCH_CANDIDATE, actor="dev")

    defect = _adjudicated(is_defect=True)
    assert defect.advance(
        CaseState.PATCH_CANDIDATE, actor="dev"
    ).state is CaseState.PATCH_CANDIDATE


def test_stages_cannot_be_skipped() -> None:
    case = _adjudicated()
    with pytest.raises(CaseLifecycleError, match="cannot move"):
        case.advance(CaseState.PROMOTED, actor="dev")


def test_transitions_require_an_actor() -> None:
    with pytest.raises(CaseLifecycleError, match="actor"):
        case_from_case_bank_row(CASE_BANK_ROW).advance(
            CaseState.SHADOW_REPRODUCED, actor=" "
        )


def test_leaving_a_gate_requires_a_result_for_that_gate() -> None:
    case = _adjudicated().advance(CaseState.PATCH_CANDIDATE, actor="dev")
    case = case.advance(CaseState.DEVELOPMENT, actor="dev")
    with pytest.raises(CaseLifecycleError, match="requires a GateResult"):
        case.advance(CaseState.REGRESSION, actor="dev")


def test_cannot_advance_past_a_failed_gate() -> None:
    case = _adjudicated().advance(CaseState.PATCH_CANDIDATE, actor="dev")
    case = case.advance(CaseState.DEVELOPMENT, actor="dev")
    failed = GateResult(
        stage=CaseState.DEVELOPMENT, passed=False, summary="case still fails"
    )
    with pytest.raises(CaseLifecycleError, match="failed development gate"):
        case.advance(CaseState.REGRESSION, actor="dev", gate_result=failed)

    rejected = case.advance(CaseState.REJECTED, actor="dev", gate_result=failed)
    assert rejected.state is CaseState.REJECTED


def test_gate_result_must_match_the_current_stage() -> None:
    case = _adjudicated().advance(CaseState.PATCH_CANDIDATE, actor="dev")
    case = case.advance(CaseState.DEVELOPMENT, actor="dev")
    mismatched = GateResult(
        stage=CaseState.REGRESSION, passed=True, summary="wrong stage"
    )
    with pytest.raises(CaseLifecycleError, match="is for regression"):
        case.advance(CaseState.REGRESSION, actor="dev", gate_result=mismatched)


def test_gate_result_rejects_a_non_gate_stage() -> None:
    with pytest.raises(CaseLifecycleError, match="not an evaluation stage"):
        GateResult(stage=CaseState.TRIAGED, passed=True, summary="nope")


def _run_to_confirmation(evidence: tuple[EvidenceKind, ...]) -> Case:
    case = _adjudicated().advance(CaseState.PATCH_CANDIDATE, actor="dev")
    case = case.advance(CaseState.DEVELOPMENT, actor="dev")
    case = case.advance(
        CaseState.REGRESSION,
        actor="dev",
        gate_result=GateResult(
            stage=CaseState.DEVELOPMENT, passed=True, summary="targeted case fixed"
        ),
    )
    case = case.advance(
        CaseState.CONFIRMATION,
        actor="dev",
        gate_result=GateResult(
            stage=CaseState.REGRESSION, passed=True, summary="suite green"
        ),
    )
    return case.advance(
        CaseState.PROMOTED,
        actor="dev",
        gate_result=GateResult(
            stage=CaseState.CONFIRMATION,
            passed=True,
            summary="holdout confirmed",
            evidence=evidence,
        ),
    )


def test_promotion_requires_controlled_evidence() -> None:
    """A case cannot ship on observational evidence alone."""

    case = _adjudicated(is_defect=True)
    case = case.advance(CaseState.PATCH_CANDIDATE, actor="dev")
    case = case.advance(CaseState.DEVELOPMENT, actor="dev")
    case = case.advance(
        CaseState.REGRESSION,
        actor="dev",
        gate_result=GateResult(
            stage=CaseState.DEVELOPMENT, passed=True, summary="ok"
        ),
    )
    case = case.advance(
        CaseState.CONFIRMATION,
        actor="dev",
        gate_result=GateResult(stage=CaseState.REGRESSION, passed=True, summary="ok"),
    )
    # Strip the adjudication's evidence by rebuilding without it.
    stripped = Case(
        case_id=case.case_id,
        decision_id=case.decision_id,
        semantic_context=case.semantic_context,
        state=CaseState.CONFIRMATION,
        triage=case.triage,
        adjudication=Adjudication(
            adjudicator="reviewer", is_defect=True, rationale="x", evidence=()
        ),
        gate_results=(),
        history=case.history,
    )
    with pytest.raises(CaseLifecycleError, match="cannot promote"):
        stripped.advance(
            CaseState.PROMOTED,
            actor="dev",
            gate_result=GateResult(
                stage=CaseState.CONFIRMATION,
                passed=True,
                summary="held out",
                evidence=(EvidenceKind.REPLAY_BC,),
            ),
        )


def test_full_promotion_path_records_history() -> None:
    case = _run_to_confirmation((EvidenceKind.ARENA_OUTCOME,))
    assert case.state is CaseState.PROMOTED
    assert case.is_terminal
    states = [event.to_state for event in case.history]
    assert states[0] is CaseState.SHADOW_REPRODUCED
    assert states[-1] is CaseState.PROMOTED
    assert len(case.fingerprint) == 64


def test_terminal_states_have_no_successors() -> None:
    assert legal_transitions(CaseState.PROMOTED) == frozenset()
    assert legal_transitions(CaseState.REJECTED) == frozenset()


def test_deferred_reopens_at_triage() -> None:
    case = _triaged().advance(CaseState.DEFERRED, actor="dev", note="parked")
    assert CaseState.TRIAGED in legal_transitions(case.state)
    assert case.advance(CaseState.TRIAGED, actor="dev").state is CaseState.TRIAGED


def test_gate_states_are_the_evaluation_stages() -> None:
    assert GATE_STATES == {
        CaseState.DEVELOPMENT,
        CaseState.REGRESSION,
        CaseState.CONFIRMATION,
    }


def test_summarize_counts_confirmed_defects_only_after_adjudication() -> None:
    report = summarize([_triaged(), _adjudicated(is_defect=True)])
    assert report["total"] == 2
    assert report["confirmed_defects"] == 1
    assert report["by_state"] == {"adjudicated": 1, "triaged": 1}
