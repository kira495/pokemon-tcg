"""Deterministic deck-conditioned heuristic baseline.

This module composes the Phase 2 strategic state, neutral complete candidates,
mechanic planners, transparent scoring, role-diverse retention, and
short-lived resolution intent.  It returns a complete legal root selection;
the policy adapter is responsible only for converting that result to the
project-wide :class:`Decision` contract.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from typing import Protocol

from ..models import CardDefinition, CardDefinitionIndex, PlayerIndex
from ..observation import ParsedObservation
from .candidates import (
    CandidateGenerationConfig,
    CandidateGenerationReport,
    CandidateRetentionReport,
    CandidateSelection,
    generate_candidates,
    retain_role_diverse,
)
from .contracts import DeckProfile
from .evaluator import (
    HardClassification,
    HeuristicAssessment,
    ScoreComponent,
    assess_candidate,
)
from .intent import (
    IntentResolution,
    IntentResolutionStatus,
    ResolutionIntent,
    create_resolution_intent,
    resolve_resolution_intent,
)
from .knowledge import PublicKnowledgeState
from .planners import (
    DEFAULT_PLANNERS,
    Planner,
    PlannerAnnotation,
    PlannerContext,
    annotate_candidates,
)
from .strategic_state import StrategicState, build_strategic_state


HEURISTIC_BASELINE_VERSION = "heuristic-baseline.v2"


@dataclass(frozen=True, kw_only=True)
class HeuristicBaselineConfig:
    candidate_generation: CandidateGenerationConfig = (
        CandidateGenerationConfig()
    )
    retention_limit: int = 24
    planners: tuple[Planner, ...] = DEFAULT_PLANNERS
    intent_seed_bonus: float = 0.10
    candidate_prior_weight: float = 0.08
    version: str = HEURISTIC_BASELINE_VERSION

    def __post_init__(self) -> None:
        if (
            isinstance(self.retention_limit, bool)
            or not isinstance(self.retention_limit, int)
            or self.retention_limit < 1
        ):
            raise ValueError("retention_limit must be a positive integer")
        if not 0.0 <= self.intent_seed_bonus <= 1.0:
            raise ValueError("intent_seed_bonus must be in [0, 1]")
        if not 0.0 <= self.candidate_prior_weight <= 1.0:
            raise ValueError("candidate_prior_weight must be in [0, 1]")
        if len({planner.code for planner in self.planners}) != len(
            self.planners
        ):
            raise ValueError("planner codes must be unique")


@dataclass(frozen=True, kw_only=True)
class HeuristicBaselineResult:
    strategic_state: StrategicState
    generated_candidates: tuple[CandidateSelection, ...]
    retained_candidates: tuple[CandidateSelection, ...]
    annotations: tuple[PlannerAnnotation, ...]
    assessments: tuple[HeuristicAssessment, ...]
    selected_candidate: CandidateSelection
    emergency_fallback: CandidateSelection
    generation_report: CandidateGenerationReport
    retention_report: CandidateRetentionReport
    incoming_intent_resolution: IntentResolution | None
    outgoing_intent: ResolutionIntent | None
    reason_codes: tuple[str, ...]
    version: str = HEURISTIC_BASELINE_VERSION

    @property
    def selected_indices(self) -> tuple[int, ...]:
        return self.selected_candidate.selected_indices

    @property
    def selected_assessment(self) -> HeuristicAssessment:
        return next(
            assessment
            for assessment in self.assessments
            if assessment.candidate.candidate_id
            == self.selected_candidate.candidate_id
        )


class CandidatePriorAdvisor(Protocol):
    """Optional shared learned ordering signal over already-legal candidates."""

    def score_candidates(
        self,
        state: StrategicState,
        candidates: Sequence[CandidateSelection],
        assessments: Sequence[HeuristicAssessment],
    ) -> Mapping[str, float]: ...


def _annotated_candidate(
    candidate: CandidateSelection,
    annotation: PlannerAnnotation,
) -> CandidateSelection:
    return replace(candidate, role_tags=annotation.role_tags)


def _assessment(
    candidate: CandidateSelection,
    annotation: PlannerAnnotation,
    state: StrategicState,
    *,
    intent_seeded: bool,
    intent_followed: bool,
    intent_seed_bonus: float,
) -> HeuristicAssessment:
    values = dict(annotation.component_values)
    confidences = dict(annotation.component_confidence)
    reasons = list(annotation.reason_codes)
    if intent_seeded and not intent_followed:
        values["resource_flexibility"] = min(
            1.0,
            values.get("resource_flexibility", 0.0)
            + intent_seed_bonus,
        )
        confidences["resource_flexibility"] = min(
            annotation.confidence,
            confidences.get("resource_flexibility", 1.0),
        )
        reasons.append("incoming_resolution_intent_seed")
    hard = (
        HardClassification.FORCED
        if intent_followed
        else HardClassification.NONE
    )
    return assess_candidate(
        candidate,
        state,
        component_values=values,
        component_confidence=confidences,
        reason_codes=tuple(reasons),
        role_tags=annotation.role_tags,
        obligations_completed=annotation.obligations_completed,
        obligations_preserved=annotation.obligations_preserved,
        obligations_damaged=annotation.obligations_damaged,
        plans_enabled=annotation.plans_enabled,
        plans_disabled=annotation.plans_disabled,
        hard_classification=hard,
    )


def _selection_order(
    assessment: HeuristicAssessment,
) -> tuple[float, float, tuple[int, ...], str]:
    candidate = assessment.candidate
    return (
        -assessment.total_score,
        -assessment.confidence,
        candidate.selected_indices,
        candidate.candidate_id,
    )


def _apply_candidate_prior(
    state: StrategicState,
    candidates: tuple[CandidateSelection, ...],
    assessments: tuple[HeuristicAssessment, ...],
    *,
    advisor: CandidatePriorAdvisor | None,
    weight: float,
) -> tuple[HeuristicAssessment, ...]:
    if advisor is None or weight == 0.0:
        return assessments
    raw_scores = advisor.score_candidates(state, candidates, assessments)
    candidate_ids = {candidate.candidate_id for candidate in candidates}
    unknown = set(raw_scores).difference(candidate_ids)
    if unknown:
        raise ValueError(
            "candidate prior returned unknown candidate IDs: "
            + ", ".join(sorted(unknown))
        )
    result: list[HeuristicAssessment] = []
    for assessment in assessments:
        identifier = assessment.candidate.candidate_id
        raw = float(raw_scores.get(identifier, 0.0))
        if not math.isfinite(raw):
            raise ValueError("candidate prior scores must be finite")
        normalized = math.tanh(raw)
        component = ScoreComponent(
            code="learned_candidate_prior",
            value=normalized,
            normalized_value=normalized,
            weight=weight,
            contribution=weight * normalized,
            confidence=1.0,
            evidence=("shared_structural_policy_prior",),
        )
        result.append(
            replace(
                assessment,
                total_score=assessment.total_score + component.contribution,
                components=(*assessment.components, component),
                reason_codes=(
                    *assessment.reason_codes,
                    "learned_candidate_prior_applied",
                ),
            )
        )
    return tuple(result)


def run_heuristic_baseline(
    parsed: ParsedObservation,
    *,
    definitions: CardDefinitionIndex,
    controlled_deck_profile: DeckProfile,
    root_player: PlayerIndex,
    public_knowledge: PublicKnowledgeState | None = None,
    actor_deck_profile: DeckProfile | None = None,
    opponent_deck_profile: DeckProfile | None = None,
    belief_summary: object = None,
    incoming_intent: ResolutionIntent | None = None,
    candidate_prior: CandidatePriorAdvisor | None = None,
    trace_id: str | None = None,
    config: HeuristicBaselineConfig | None = None,
) -> HeuristicBaselineResult:
    """Return one validated, deterministic, explainable root selection."""

    settings = config or HeuristicBaselineConfig()
    state = build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=controlled_deck_profile,
        root_player=root_player,
        public_knowledge=public_knowledge,
        actor_deck_profile=actor_deck_profile,
        opponent_deck_profile=opponent_deck_profile,
        belief_summary=belief_summary,
    )

    generation_config = replace(
        settings.candidate_generation,
        retention_limit=None,
    )
    generated = generate_candidates(
        parsed,
        deck_profile=state.actor_deck_profile,
        config=generation_config,
    )
    raw_candidates = generated.candidates
    context = PlannerContext(
        strategic_state=state,
        definitions=definitions.cards,
    )
    raw_annotations = annotate_candidates(
        context,
        raw_candidates,
        settings.planners,
    )
    annotation_by_id = {
        annotation.candidate_id: annotation
        for annotation in raw_annotations
    }
    annotated_candidates = tuple(
        _annotated_candidate(
            candidate,
            annotation_by_id[candidate.candidate_id],
        )
        for candidate in raw_candidates
    )

    intent_resolution = (
        resolve_resolution_intent(
            incoming_intent,
            parsed,
            annotated_candidates,
        )
        if incoming_intent is not None
        else None
    )
    followed_id = (
        intent_resolution.recommended_candidate_id
        if intent_resolution is not None
        and intent_resolution.status == IntentResolutionStatus.FOLLOWED
        else None
    )
    seeded_ids = (
        frozenset(intent_resolution.seed_candidate_ids)
        if intent_resolution is not None
        and intent_resolution.active_intent is not None
        else frozenset()
    )

    assessments = tuple(
        _assessment(
            candidate,
            annotation_by_id[candidate.candidate_id],
            state,
            intent_seeded=candidate.candidate_id in seeded_ids,
            intent_followed=candidate.candidate_id == followed_id,
            intent_seed_bonus=settings.intent_seed_bonus,
        )
        for candidate in annotated_candidates
    )
    assessments = _apply_candidate_prior(
        state,
        annotated_candidates,
        assessments,
        advisor=candidate_prior,
        weight=settings.candidate_prior_weight,
    )
    score_by_id = {
        assessment.candidate.candidate_id: assessment.total_score
        for assessment in assessments
    }
    protected_ids = {
        annotation.candidate_id
        for annotation in raw_annotations
        if annotation.protected
    }
    protected_ids.update(seeded_ids)
    if followed_id is not None:
        protected_ids.add(followed_id)

    retained, retention_report = retain_role_diverse(
        annotated_candidates,
        limit=settings.retention_limit,
        fallback_candidate_id=generated.report.fallback_candidate_id,
        score_by_candidate_id=score_by_id,
        protected_candidate_ids=protected_ids,
    )
    retained_ids = {
        candidate.candidate_id for candidate in retained
    }
    retained_assessments = tuple(
        assessment
        for assessment in assessments
        if assessment.candidate.candidate_id in retained_ids
    )
    selectable = tuple(
        assessment
        for assessment in retained_assessments
        if assessment.hard_classification
        != HardClassification.FORBIDDEN
    )
    if not selectable:
        raise ValueError("all retained heuristic candidates are forbidden")
    forced = tuple(
        assessment
        for assessment in selectable
        if assessment.hard_classification == HardClassification.FORCED
    )
    selected_assessment = min(
        forced or selectable,
        key=_selection_order,
    )
    selected = selected_assessment.candidate
    prompt = parsed.actionable_prompt
    if prompt is None or prompt.validate_selection(selected.selected_indices):
        raise ValueError("heuristic baseline selected an invalid candidate")

    candidate_by_id = {
        candidate.candidate_id: candidate
        for candidate in annotated_candidates
    }
    fallback = candidate_by_id[generated.report.fallback_candidate_id]
    chosen_annotation = annotation_by_id[selected.candidate_id]
    outgoing_intent = create_resolution_intent(
        parsed,
        selected,
        root_trace_id=trace_id,
        chosen_plan_ids=chosen_annotation.plans_enabled,
        obligations_to_complete=chosen_annotation.obligations_completed,
        obligations_to_preserve=chosen_annotation.obligations_preserved,
        role_targets=chosen_annotation.role_tags,
        confidence=min(
            selected.generation_confidence,
            selected_assessment.confidence,
        ),
    )
    reasons = (
        ("incoming_intent_consensus_followed",)
        if followed_id == selected.candidate_id
        else ("only_legal_candidate",)
        if len(retained) == 1
        else ("highest_transparent_heuristic_score",)
    )
    return HeuristicBaselineResult(
        strategic_state=state,
        generated_candidates=annotated_candidates,
        retained_candidates=retained,
        annotations=raw_annotations,
        assessments=retained_assessments,
        selected_candidate=selected,
        emergency_fallback=fallback,
        generation_report=generated.report,
        retention_report=retention_report,
        incoming_intent_resolution=intent_resolution,
        outgoing_intent=outgoing_intent,
        reason_codes=reasons,
    )


__all__ = [
    "HEURISTIC_BASELINE_VERSION",
    "CandidatePriorAdvisor",
    "HeuristicBaselineConfig",
    "HeuristicBaselineResult",
    "run_heuristic_baseline",
]
