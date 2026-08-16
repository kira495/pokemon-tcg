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
from .agenda import (
    AgendaResolution,
    AgendaResolutionStatus,
    TurnAgenda,
    advance_turn_agenda,
    agenda_guides_candidate,
    create_turn_agenda,
    resolve_turn_agenda,
)
from .candidates import (
    CandidateGenerationConfig,
    CandidateGenerationReport,
    CandidateRetentionReport,
    CandidateSelection,
    generate_candidates,
    retain_role_diverse,
)
from .contracts import DeckProfile
from .damage import apply_defender_modifiers, primary_per_unit_damage
from .evaluator import (
    AssessmentPreferenceExplanation,
    HardClassification,
    HeuristicAssessment,
    LineOutcome,
    LineOutcomeClass,
    PolicyDecisionLevel,
    RiskPosture,
    RiskPostureDecision,
    ScoreComponent,
    assess_candidate,
    build_plan_portfolio_vector,
    decide_risk_posture,
    explain_assessment_preference,
    sort_assessments,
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
from .probes import (
    TacticalProbeAdvisor,
    TacticalProbeResult,
    accepted_probe_line_outcomes,
    definition_from_profiles,
    probe_supplies_higher_authority_fact,
    run_tactical_probes,
)
from .strategic_state import StrategicState, build_strategic_state
from .trace import (
    HeuristicDecisionTrace,
    build_heuristic_decision_trace,
)
from .transitions import (
    ActionKind,
    BoundStrategicTransition,
    bind_candidate_transitions,
)


HEURISTIC_BASELINE_VERSION = "heuristic-baseline.v11"


@dataclass(frozen=True, kw_only=True)
class HeuristicBaselineConfig:
    candidate_generation: CandidateGenerationConfig = (
        CandidateGenerationConfig()
    )
    # Raised from 24. Measured candidate ranks in the replay shadow put the
    # recorded action outside the top 24 for ATTACH_TO, TO_DECK and TO_BENCH:
    # a limit of 48 recovers ATTACH_TO fully and 64 also covers TO_DECK and
    # TO_BENCH. Retention was the binding constraint for those contexts --
    # unlike DISCARD, whose defect is in generation and is untouched by this.
    retention_limit: int = 64
    planners: tuple[Planner, ...] = DEFAULT_PLANNERS
    intent_seed_bonus: float = 0.10
    agenda_progress_bonus: float = 0.08
    candidate_prior_weight: float = 0.08
    # ``None`` is the runtime default and derives a proof-gated posture from
    # the current strategic state.  Any named posture is an explicit override.
    risk_posture: RiskPosture | None = None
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
        if not 0.0 <= self.agenda_progress_bonus <= 1.0:
            raise ValueError("agenda_progress_bonus must be in [0, 1]")
        if not 0.0 <= self.candidate_prior_weight <= 1.0:
            raise ValueError("candidate_prior_weight must be in [0, 1]")
        if self.risk_posture is not None and not isinstance(
            self.risk_posture,
            RiskPosture,
        ):
            raise ValueError("risk_posture must be a RiskPosture or None")
        if len({planner.code for planner in self.planners}) != len(
            self.planners
        ):
            raise ValueError("planner codes must be unique")


@dataclass(frozen=True, kw_only=True)
class HeuristicBaselineContext:
    """Reusable pure context before intents, probes, priors, and selection."""

    strategic_state: StrategicState
    settings: HeuristicBaselineConfig
    generated_candidates: tuple[CandidateSelection, ...]
    annotations: tuple[PlannerAnnotation, ...]
    transitions: tuple[BoundStrategicTransition, ...]
    generation_report: CandidateGenerationReport
    risk_posture: RiskPosture
    risk_posture_decision: RiskPostureDecision
    version: str = HEURISTIC_BASELINE_VERSION


@dataclass(frozen=True, kw_only=True)
class HeuristicBaselineResult:
    strategic_state: StrategicState
    generated_candidates: tuple[CandidateSelection, ...]
    retained_candidates: tuple[CandidateSelection, ...]
    annotations: tuple[PlannerAnnotation, ...]
    transitions: tuple[BoundStrategicTransition, ...]
    assessments: tuple[HeuristicAssessment, ...]
    selected_candidate: CandidateSelection
    emergency_fallback: CandidateSelection
    generation_report: CandidateGenerationReport
    retention_report: CandidateRetentionReport
    incoming_intent_resolution: IntentResolution | None
    outgoing_intent: ResolutionIntent | None
    incoming_agenda_resolution: AgendaResolution
    outgoing_agenda: TurnAgenda | None
    tactical_probe_results: tuple[TacticalProbeResult, ...]
    reason_codes: tuple[str, ...]
    risk_posture: RiskPosture
    risk_posture_decision: RiskPostureDecision
    selection_deciding_level: PolicyDecisionLevel
    selection_explanation: AssessmentPreferenceExplanation | None
    decision_trace: HeuristicDecisionTrace | None = None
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
    agenda_guided: bool,
    agenda_progress_bonus: float,
    line_outcome: LineOutcome | None,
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
    if agenda_guided:
        values["resource_flexibility"] = min(
            1.0,
            values.get("resource_flexibility", 0.0)
            + agenda_progress_bonus,
        )
        confidences["resource_flexibility"] = min(
            annotation.confidence,
            confidences.get("resource_flexibility", 1.0),
        )
        reasons.append("active_turn_agenda_next_step_or_reservation_preserved")
    hard = (
        HardClassification.FORCED
        if intent_followed
        else HardClassification.NONE
    )
    plan_portfolio = build_plan_portfolio_vector(
        candidate.candidate_id,
        state,
        obligations_completed=annotation.obligations_completed,
        plans_enabled=annotation.plans_enabled,
        plan_impact=annotation.plan_impact,
        line_outcome=line_outcome,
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
        plan_impact=annotation.plan_impact,
        plan_portfolio=plan_portfolio,
        hard_classification=hard,
        line_outcome=line_outcome,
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


def build_heuristic_context(
    parsed: ParsedObservation,
    *,
    definitions: CardDefinitionIndex,
    controlled_deck_profile: DeckProfile,
    root_player: PlayerIndex,
    public_knowledge: PublicKnowledgeState | None = None,
    actor_deck_profile: DeckProfile | None = None,
    opponent_deck_profile: DeckProfile | None = None,
    belief_summary: object = None,
    opponent_belief: object = None,
    incoming_intent: ResolutionIntent | None = None,
    config: HeuristicBaselineConfig | None = None,
) -> HeuristicBaselineContext:
    """Build immutable strategic/candidate/planner context without deciding."""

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
        opponent_belief=opponent_belief,
    )
    risk_posture_decision = decide_risk_posture(
        state,
        explicit_override=settings.risk_posture,
    )
    risk_posture = risk_posture_decision.posture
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
    transition_surface = state.transition_surface
    if transition_surface is None:
        raise ValueError("heuristic baseline requires a current transition surface")
    bound_transitions = bind_candidate_transitions(
        transition_surface,
        raw_candidates,
    )
    planner_context = PlannerContext(
        strategic_state=state,
        definitions=definitions.cards,
        bound_transitions=bound_transitions,
        active_intent=incoming_intent,
    )
    raw_annotations = annotate_candidates(
        planner_context,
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

    return HeuristicBaselineContext(
        strategic_state=state,
        settings=settings,
        generated_candidates=annotated_candidates,
        annotations=raw_annotations,
        transitions=bound_transitions,
        generation_report=generated.report,
        risk_posture=risk_posture,
        risk_posture_decision=risk_posture_decision,
    )


def _attack_resolution_targets(
    state: StrategicState,
    transition,
) -> tuple[str, ...]:
    """Semantic attack-resolution payload for the outgoing intent.

    Encodes how the selected attack's later quantity/target prompts should
    resolve: the damage still required against the visible defender, the
    per-discarded-card damage for self-scaling formulas, and whether the
    continuation should minimize its discard (a knockout is reachable) or
    maximize pressure.  Counts and principles only — never option indices.
    """

    if ActionKind.ATTACK not in transition.action_kinds:
        return ()
    attack_ids = {
        int(code.partition(":")[2])
        for code in transition.semantic_codes
        if code.startswith("attack_id:")
    }
    if not attack_ids:
        return ()
    best = None
    for item in state.attack_states:
        if (
            item.actor == state.decision_player
            and item.route.attack_id in attack_ids
            and item.timing == "current"
        ):
            if best is None or (
                item.route.effective_damage > best.route.effective_damage
            ):
                best = item
    if best is None or best.route.damage is None:
        return ()
    snapshot = state.observation.snapshot
    if snapshot is None:
        return ()
    opponent = snapshot.player(PlayerIndex(1 - int(state.decision_player)))
    defender = opponent.active
    if defender is None or defender.hp is None or defender.hp <= 0:
        return ()
    attacker_definition = definition_from_profiles(
        state,
        best.route.attack_card_id,
    )
    defender_definition = definition_from_profiles(state, defender.card_id)
    applied = apply_defender_modifiers(
        best.route.damage,
        attacker_definition=attacker_definition,
        defender_definition=defender_definition,
    )
    targets = [f"attack_intent:required_damage={defender.hp}"]
    per_unit = (
        primary_per_unit_damage(
            attacker_definition.attacks[best.route.attack_index]
        )
        if attacker_definition is not None
        and best.route.attack_index < len(attacker_definition.attacks)
        else None
    )
    if per_unit is not None and per_unit > 0:
        unit_value = per_unit * (
            2 if "weakness_applied" in applied.provenance else 1
        )
        needed = defender.hp + (
            30 if "resistance_applied" in applied.provenance else 0
        )
        targets.append(f"attack_intent:per_unit={per_unit}")
        if applied.ceiling >= defender.hp:
            required_units = max(1, math.ceil(needed / unit_value))
            targets.append("attack_intent:principle=minimize_discard")
            targets.append(
                f"attack_intent:required_units={required_units}"
            )
        else:
            targets.append("attack_intent:principle=max_pressure")
    else:
        targets.append(
            "attack_intent:principle=knockout_available"
            if applied.likely >= defender.hp
            else "attack_intent:principle=max_pressure"
        )
    return tuple(targets)


def finalize_heuristic_decision(
    context: HeuristicBaselineContext,
    *,
    incoming_intent: ResolutionIntent | None = None,
    incoming_agenda: TurnAgenda | None = None,
    candidate_prior: CandidatePriorAdvisor | None = None,
    tactical_probe_advisor: TacticalProbeAdvisor | None = None,
    line_outcomes: Mapping[str, LineOutcome] | None = None,
    trace_id: str | None = None,
) -> HeuristicBaselineResult:
    """Finalize one legal choice from a previously built baseline context."""

    state = context.strategic_state
    parsed = state.observation
    settings = context.settings
    annotated_candidates = context.generated_candidates
    raw_annotations = context.annotations
    bound_transitions = context.transitions
    risk_posture = context.risk_posture
    risk_posture_decision = context.risk_posture_decision
    annotation_by_id = {
        annotation.candidate_id: annotation for annotation in raw_annotations
    }
    higher_authority_fact = any(
        outcome.outcome_class
        in {
            LineOutcomeClass.PROVEN_AVOIDABLE_IMMEDIATE_LOSS,
            LineOutcomeClass.PROVEN_FORCED_WIN,
            LineOutcomeClass.PROVEN_TERMINAL_WIN,
            LineOutcomeClass.PROVEN_TERMINAL_LOSS,
        }
        for outcome in (line_outcomes or {}).values()
    )
    agenda_resolution = resolve_turn_agenda(
        incoming_agenda,
        state,
        higher_authority_fact=higher_authority_fact,
    )
    active_agenda = agenda_resolution.active_agenda

    intent_resolution = (
        resolve_resolution_intent(
            incoming_intent,
            parsed,
            annotated_candidates,
            state.transition_surface,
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
    outcome_by_id = dict(line_outcomes or {})
    unknown_outcome_ids = set(outcome_by_id).difference(
        candidate.candidate_id for candidate in annotated_candidates
    )
    if unknown_outcome_ids:
        raise ValueError(
            "line outcomes refer to unknown candidate IDs: "
            + ", ".join(sorted(unknown_outcome_ids))
        )

    assessments = tuple(
        _assessment(
            candidate,
            annotation_by_id[candidate.candidate_id],
            state,
            intent_seeded=candidate.candidate_id in seeded_ids,
            intent_followed=candidate.candidate_id == followed_id,
            intent_seed_bonus=settings.intent_seed_bonus,
            agenda_guided=agenda_guides_candidate(
                active_agenda,
                plans_enabled=annotation_by_id[
                    candidate.candidate_id
                ].plans_enabled,
                plans_disabled=annotation_by_id[
                    candidate.candidate_id
                ].plans_disabled,
            ),
            agenda_progress_bonus=settings.agenda_progress_bonus,
            line_outcome=outcome_by_id.get(candidate.candidate_id),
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
    protected_ids.update(
        candidate_id
        for candidate_id, outcome in outcome_by_id.items()
        if outcome.outcome_class
        in {
            LineOutcomeClass.PROVEN_TERMINAL_DRAW,
            LineOutcomeClass.PROVEN_FORCED_WIN,
            LineOutcomeClass.PROVEN_TERMINAL_WIN,
        }
    )
    if followed_id is not None:
        protected_ids.add(followed_id)

    retained, retention_report = retain_role_diverse(
        annotated_candidates,
        limit=settings.retention_limit,
        fallback_candidate_id=context.generation_report.fallback_candidate_id,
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
    preliminary_order = sort_assessments(
        retained_assessments,
        posture=risk_posture,
    )
    tactical_probe_results = run_tactical_probes(
        tactical_probe_advisor,
        state,
        retained,
        bound_transitions,
        preliminary_order,
    )
    probe_outcomes = dict(
        accepted_probe_line_outcomes(tactical_probe_results)
    )
    # Explicit caller-supplied complete-line facts retain precedence if the
    # same candidate was already evaluated by a stronger outer pipeline.
    effective_outcomes = {**probe_outcomes, **outcome_by_id}
    if probe_supplies_higher_authority_fact(tactical_probe_results):
        agenda_resolution = resolve_turn_agenda(
            incoming_agenda,
            state,
            higher_authority_fact=True,
        )
        active_agenda = None
    if probe_outcomes:
        retained_assessments = tuple(
            _assessment(
                candidate,
                annotation_by_id[candidate.candidate_id],
                state,
                intent_seeded=candidate.candidate_id in seeded_ids,
                intent_followed=candidate.candidate_id == followed_id,
                intent_seed_bonus=settings.intent_seed_bonus,
                agenda_guided=agenda_guides_candidate(
                    active_agenda,
                    plans_enabled=annotation_by_id[
                        candidate.candidate_id
                    ].plans_enabled,
                    plans_disabled=annotation_by_id[
                        candidate.candidate_id
                    ].plans_disabled,
                ),
                agenda_progress_bonus=settings.agenda_progress_bonus,
                line_outcome=effective_outcomes.get(candidate.candidate_id),
            )
            for candidate in retained
        )
        retained_assessments = _apply_candidate_prior(
            state,
            retained,
            retained_assessments,
            advisor=candidate_prior,
            weight=settings.candidate_prior_weight,
        )
    selectable = tuple(
        assessment
        for assessment in retained_assessments
        if assessment.hard_classification
        != HardClassification.FORBIDDEN
    )
    if not selectable:
        raise ValueError("all retained heuristic candidates are forbidden")
    ordered_selectable = sort_assessments(
        selectable,
        posture=risk_posture,
    )
    selected_assessment = ordered_selectable[0]
    selection_explanation = (
        explain_assessment_preference(
            selected_assessment,
            ordered_selectable[1],
            posture=risk_posture,
        )
        if len(ordered_selectable) > 1
        else None
    )
    selection_deciding_level = (
        selection_explanation.deciding_level
        if selection_explanation is not None
        else PolicyDecisionLevel.ONLY_LEGAL
    )
    if (
        selection_explanation is not None
        and selection_explanation.preferred_candidate_id
        != selected_assessment.candidate.candidate_id
    ):
        raise AssertionError("shared comparator explanation disagrees with rank")
    selected = selected_assessment.candidate
    prompt = parsed.actionable_prompt
    if prompt is None or prompt.validate_selection(selected.selected_indices):
        raise ValueError("heuristic baseline selected an invalid candidate")

    candidate_by_id = {
        candidate.candidate_id: candidate
        for candidate in annotated_candidates
    }
    fallback = candidate_by_id[context.generation_report.fallback_candidate_id]
    chosen_annotation = annotation_by_id[selected.candidate_id]
    graph = state.plan_graph
    enabled_plan_ids = set(chosen_annotation.plans_enabled)
    compatible_allocations = tuple(
        allocation
        for allocation in graph.allocations
        if set(allocation.plan_ids).issubset(enabled_plan_ids)
        and allocation.status.value in {"exact", "possible"}
    )
    chosen_allocation = next(
        iter(
            sorted(
                compatible_allocations,
                key=lambda allocation: (
                    -len(allocation.plan_ids),
                    allocation.status.value != "exact",
                    allocation.allocation_id,
                ),
            )
        ),
        None,
    )
    chosen_goal_ids = tuple(
        goal.goal_id
        for goal in graph.goals
        if goal.source_plan_id
        in (
            chosen_allocation.plan_ids
            if chosen_allocation is not None
            else enabled_plan_ids
        )
    )
    selected_transition = next(
        transition
        for transition in bound_transitions
        if transition.candidate_id == selected.candidate_id
    )
    outgoing_intent = create_resolution_intent(
        parsed,
        selected,
        root_trace_id=trace_id,
        chosen_plan_ids=chosen_annotation.plans_enabled,
        obligations_to_complete=chosen_annotation.obligations_completed,
        obligations_to_preserve=chosen_annotation.obligations_preserved,
        role_targets=(
            *chosen_annotation.role_tags,
            *_attack_resolution_targets(state, selected_transition),
        ),
        chosen_goal_ids=chosen_goal_ids,
        chosen_route_ids=(
            chosen_allocation.route_ids
            if chosen_allocation is not None
            else ()
        ),
        allocation_id=(
            chosen_allocation.allocation_id
            if chosen_allocation is not None
            else ""
        ),
        reservation_bindings=(
            chosen_allocation.bindings
            if chosen_allocation is not None
            else ()
        ),
        confidence=min(
            selected.generation_confidence,
            selected_assessment.confidence,
        ),
        root_transition=selected_transition,
    )
    if agenda_guides_candidate(
        active_agenda,
        plans_enabled=chosen_annotation.plans_enabled,
        plans_disabled=chosen_annotation.plans_disabled,
    ):
        outgoing_agenda_resolution = advance_turn_agenda(
            active_agenda,
            state,
            selected_transition,
        )
        outgoing_agenda = outgoing_agenda_resolution.active_agenda
    else:
        outgoing_agenda = create_turn_agenda(
            state,
            selected_plan_ids=chosen_annotation.plans_enabled,
            selected_goal_ids=chosen_goal_ids,
            selected_route_ids=(
                chosen_allocation.route_ids
                if chosen_allocation is not None
                else ()
            ),
            allocation=chosen_allocation,
            confidence=min(
                selected.generation_confidence,
                selected_assessment.confidence,
            ),
        )
    primary_reason = (
        "incoming_intent_consensus_followed"
        if followed_id == selected.candidate_id
        else "only_legal_candidate"
        if len(selectable) == 1
        else "shared_policy_comparator_selected"
    )
    reasons = (
        primary_reason,
        f"policy_deciding_level:{selection_deciding_level.value}",
        (
            "line_outcome_availability:"
            f"{selected_assessment.line_outcome_availability.value}"
        ),
    )
    if (
        selection_deciding_level == PolicyDecisionLevel.STABLE_TIE_BREAK
        and len(selectable) > 1
        and all(
            component.contribution == 0.0
            for component in selected_assessment.components
        )
    ):
        # Multiple real alternatives fell through to index order with no
        # task-relevant evidence at all; discovery-v1 measured this at 40.6%
        # of multi-choice decisions, so it stays a first-class countable
        # diagnostic rather than a silent outcome.
        reasons = (*reasons, "zero_coverage_stable_tie_break")
    result = HeuristicBaselineResult(
        strategic_state=state,
        generated_candidates=annotated_candidates,
        retained_candidates=retained,
        annotations=raw_annotations,
        transitions=bound_transitions,
        assessments=retained_assessments,
        selected_candidate=selected,
        emergency_fallback=fallback,
        generation_report=context.generation_report,
        retention_report=retention_report,
        incoming_intent_resolution=intent_resolution,
        outgoing_intent=outgoing_intent,
        incoming_agenda_resolution=agenda_resolution,
        outgoing_agenda=outgoing_agenda,
        tactical_probe_results=tactical_probe_results,
        reason_codes=reasons,
        risk_posture=risk_posture,
        risk_posture_decision=risk_posture_decision,
        selection_deciding_level=selection_deciding_level,
        selection_explanation=selection_explanation,
    )
    return replace(
        result,
        decision_trace=build_heuristic_decision_trace(
            result,
            trace_id=trace_id,
            agenda_before=incoming_agenda,
        ),
    )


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
    opponent_belief: object = None,
    incoming_intent: ResolutionIntent | None = None,
    incoming_agenda: TurnAgenda | None = None,
    candidate_prior: CandidatePriorAdvisor | None = None,
    tactical_probe_advisor: TacticalProbeAdvisor | None = None,
    line_outcomes: Mapping[str, LineOutcome] | None = None,
    trace_id: str | None = None,
    config: HeuristicBaselineConfig | None = None,
) -> HeuristicBaselineResult:
    """Compatibility wrapper over context construction and finalization."""

    context = build_heuristic_context(
        parsed,
        definitions=definitions,
        controlled_deck_profile=controlled_deck_profile,
        root_player=root_player,
        public_knowledge=public_knowledge,
        actor_deck_profile=actor_deck_profile,
        opponent_deck_profile=opponent_deck_profile,
        belief_summary=belief_summary,
        opponent_belief=opponent_belief,
        incoming_intent=incoming_intent,
        config=config,
    )
    return finalize_heuristic_decision(
        context,
        incoming_intent=incoming_intent,
        incoming_agenda=incoming_agenda,
        candidate_prior=candidate_prior,
        tactical_probe_advisor=tactical_probe_advisor,
        line_outcomes=line_outcomes,
        trace_id=trace_id,
    )


__all__ = [
    "HEURISTIC_BASELINE_VERSION",
    "CandidatePriorAdvisor",
    "HeuristicBaselineConfig",
    "HeuristicBaselineContext",
    "HeuristicBaselineResult",
    "build_heuristic_context",
    "finalize_heuristic_decision",
    "run_heuristic_baseline",
]
