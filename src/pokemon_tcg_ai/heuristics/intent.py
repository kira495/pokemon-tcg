"""Short-lived semantic continuity across real dependent CABT prompts.

Resolution intent carries stable definition/entity references and strategic
IDs.  It never records a future prompt's option index.  A recommendation is
followed only when the current prompt resolves to the same source component,
the recommendation represents branch consensus, and exactly one currently
legal candidate matches its semantic constraints.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, fields
from enum import Enum

from ..component_identity import ComponentReference
from ..effects.ir import canonical_json
from ..links import DefinitionLink, LinkStatus
from ..observation import (
    ObservationIssueSeverity,
    ParsedObservation,
)
from .candidates import (
    CandidateSelection,
    StableEntityReference,
    prompt_fingerprint,
    references_match,
)
from .transitions import BoundStrategicTransition, TransitionSurface


RESOLUTION_INTENT_VERSION = "resolution-intent.v4"


class IntentBoundary(str, Enum):
    COMPLETE_CURRENT_EFFECT = "complete_current_effect"
    RETURN_TO_MAIN = "return_to_main"


class IntentResolutionStatus(str, Enum):
    FOLLOWED = "continuation_followed"
    REPLAN = "continuation_replanned"
    EXPIRED = "continuation_expired"
    ABANDONED = "continuation_abandoned"


@dataclass(frozen=True, kw_only=True)
class ContingentRecommendation:
    """A semantic recommendation agreed by compatible visible branches."""

    source_component: ComponentReference
    role_tags: tuple[str, ...] = ()
    subject_references: tuple[StableEntityReference, ...] = ()
    target_references: tuple[StableEntityReference, ...] = ()
    branch_consensus: bool = False
    confidence: float = 1.0
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("recommendation confidence must be in [0, 1]")
        object.__setattr__(
            self,
            "role_tags",
            tuple(sorted(set(self.role_tags))),
        )
        object.__setattr__(
            self,
            "evidence",
            tuple(sorted(set(self.evidence))),
        )
        object.__setattr__(self, "confidence", float(self.confidence))


@dataclass(frozen=True, kw_only=True)
class ResolutionIntent:
    segment_id: str
    source_component: ComponentReference
    source_entity: StableEntityReference | None
    root_trace_id: str
    chosen_plan_ids: tuple[str, ...]
    obligations_to_complete: tuple[str, ...]
    obligations_to_preserve: tuple[str, ...]
    role_targets: tuple[str, ...]
    contingent_recommendations: tuple[ContingentRecommendation, ...]
    expires_at_boundary: IntentBoundary
    confidence: float
    created_turn: int | None
    created_turn_action_count: int | None
    root_transition_id: str = ""
    parent_program_id: str = ""
    parent_program_branch_ids: tuple[str, ...] = ()
    template_ids: tuple[str, ...] = ()
    chosen_goal_ids: tuple[str, ...] = ()
    chosen_route_ids: tuple[str, ...] = ()
    allocation_id: str = ""
    reservation_bindings: tuple[tuple[str, str], ...] = ()
    version: str = RESOLUTION_INTENT_VERSION

    def __post_init__(self) -> None:
        if not self.segment_id:
            raise ValueError("intent segment_id must not be empty")
        if not self.root_trace_id:
            raise ValueError("intent root_trace_id must not be empty")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("intent confidence must be in [0, 1]")
        for name in (
            "chosen_plan_ids",
            "obligations_to_complete",
            "obligations_to_preserve",
            "role_targets",
            "parent_program_branch_ids",
            "template_ids",
            "chosen_goal_ids",
            "chosen_route_ids",
        ):
            object.__setattr__(
                self,
                name,
                tuple(sorted(set(getattr(self, name)))),
            )
        if any(
            recommendation.source_component != self.source_component
            for recommendation in self.contingent_recommendations
        ):
            raise ValueError(
                "intent recommendations must use the intent source component"
            )
        if self.parent_program_branch_ids and not self.parent_program_id:
            raise ValueError(
                "dependent-prompt branch bindings need a parent program"
            )
        object.__setattr__(self, "confidence", float(self.confidence))
        bindings = tuple(sorted(set(self.reservation_bindings)))
        if any(not claim_id or not resource_id for claim_id, resource_id in bindings):
            raise ValueError("intent reservation bindings require stable IDs")
        object.__setattr__(self, "reservation_bindings", bindings)


@dataclass(frozen=True, kw_only=True)
class IntentResolution:
    status: IntentResolutionStatus
    active_intent: ResolutionIntent | None
    recommended_candidate_id: str | None
    seed_candidate_ids: tuple[str, ...]
    seed_plan_ids: tuple[str, ...]
    seed_obligation_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    seed_goal_ids: tuple[str, ...] = ()
    seed_route_ids: tuple[str, ...] = ()
    allocation_id: str = ""
    reservation_bindings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "seed_candidate_ids",
            tuple(sorted(set(self.seed_candidate_ids))),
        )
        object.__setattr__(
            self,
            "seed_plan_ids",
            tuple(sorted(set(self.seed_plan_ids))),
        )
        for name in (
            "seed_obligation_ids",
            "seed_goal_ids",
            "seed_route_ids",
        ):
            object.__setattr__(
                self,
                name,
                tuple(sorted(set(getattr(self, name)))),
            )
        object.__setattr__(
            self,
            "reason_codes",
            tuple(sorted(set(self.reason_codes))),
        )
        object.__setattr__(
            self,
            "reservation_bindings",
            tuple(sorted(set(self.reservation_bindings))),
        )


def _source_link(parsed: ParsedObservation) -> DefinitionLink | None:
    """Return one unambiguous prompt source, preferring `effect` evidence."""

    effect = parsed.definition_links.prompt_effect
    context = parsed.definition_links.prompt_context
    if effect is not None and effect.candidates:
        return effect
    if context is not None and context.candidates:
        return context
    return effect or context


def _exact_source_component(
    parsed: ParsedObservation,
) -> ComponentReference | None:
    link = _source_link(parsed)
    if link is None or link.status != LinkStatus.EXACT:
        return None
    exact = link.exact_component
    return exact.reference if exact is not None else None


def _source_entity(
    parsed: ParsedObservation,
) -> StableEntityReference | None:
    link = _source_link(parsed)
    if link is None:
        return None
    runtime = link.runtime_card
    exact = link.exact_component
    return StableEntityReference(
        card_id=(
            runtime.card_id
            if runtime is not None and runtime.card_id is not None
            else link.definition_card_id
        ),
        serial=runtime.serial if runtime is not None else None,
        player_index=(
            int(runtime.player_index)
            if runtime is not None and runtime.player_index in (0, 1)
            else None
        ),
        component_references=(
            (exact.reference,) if exact is not None else ()
        ),
        link_status=link.status,
    )


def _segment_id(
    *,
    source_component: ComponentReference,
    source_entity: StableEntityReference | None,
    root_trace_id: str,
    turn: int | None,
    turn_action_count: int | None,
    root_transition_id: str,
    parent_program_id: str,
    parent_program_branch_ids: tuple[str, ...],
    template_ids: tuple[str, ...],
) -> str:
    payload = {
        "version": RESOLUTION_INTENT_VERSION,
        "source_component": source_component.stable_id,
        "source_entity": (
            source_entity.stable_id if source_entity is not None else None
        ),
        "root_trace_id": root_trace_id,
        "turn": turn,
        "turn_action_count": turn_action_count,
        "root_transition_id": root_transition_id,
        "parent_program_id": parent_program_id,
        "parent_program_branch_ids": parent_program_branch_ids,
        "template_ids": template_ids,
    }
    return "segment:" + hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


def create_resolution_intent(
    parsed: ParsedObservation,
    root_candidate: CandidateSelection,
    *,
    root_trace_id: str | None = None,
    chosen_plan_ids: Iterable[str] = (),
    obligations_to_complete: Iterable[str] = (),
    obligations_to_preserve: Iterable[str] = (),
    role_targets: Iterable[str] = (),
    chosen_goal_ids: Iterable[str] = (),
    chosen_route_ids: Iterable[str] = (),
    allocation_id: str = "",
    reservation_bindings: Iterable[tuple[str, str]] = (),
    contingent_recommendations: Iterable[
        ContingentRecommendation
    ] = (),
    expires_at_boundary: IntentBoundary = IntentBoundary.RETURN_TO_MAIN,
    confidence: float | None = None,
    root_transition: BoundStrategicTransition | None = None,
) -> ResolutionIntent | None:
    """Create intent only when the root source is uniquely identifiable."""

    prompt = parsed.actionable_prompt
    if prompt is None:
        return None
    if root_candidate.prompt_fingerprint != prompt_fingerprint(parsed):
        return None
    if prompt.validate_selection(root_candidate.selected_indices):
        return None

    source_components = root_candidate.source_components
    if len(source_components) != 1:
        return None
    source_component = source_components[0]
    source_entity = next(
        (
            reference
            for reference in root_candidate.subject_references
            if source_component in reference.component_references
        ),
        None,
    )
    snapshot = parsed.snapshot
    turn = snapshot.turn if snapshot is not None else None
    turn_action_count = (
        snapshot.turn_usage.turn_action_count
        if snapshot is not None
        else None
    )
    trace_id = root_trace_id or root_candidate.candidate_id
    root_transition_id = (
        root_transition.transition_id if root_transition is not None else ""
    )
    parent_program_id = (
        root_transition.program.program_id
        if root_transition is not None
        else ""
    )
    parent_program_branch_ids = (
        root_transition.program.dependent_prompt_parent_branch_ids
        if root_transition is not None
        else ()
    )
    template_ids = (
        root_transition.template_ids if root_transition is not None else ()
    )
    if (
        root_transition is not None
        and root_transition.candidate_id != root_candidate.candidate_id
    ):
        return None
    recommendations = tuple(contingent_recommendations)
    if any(
        recommendation.source_component != source_component
        for recommendation in recommendations
    ):
        return None
    intent_confidence = (
        root_candidate.generation_confidence
        if confidence is None
        else confidence
    )
    return ResolutionIntent(
        segment_id=_segment_id(
            source_component=source_component,
            source_entity=source_entity,
            root_trace_id=trace_id,
            turn=turn,
            turn_action_count=turn_action_count,
            root_transition_id=root_transition_id,
            parent_program_id=parent_program_id,
            parent_program_branch_ids=parent_program_branch_ids,
            template_ids=template_ids,
        ),
        source_component=source_component,
        source_entity=source_entity,
        root_trace_id=trace_id,
        chosen_plan_ids=tuple(chosen_plan_ids),
        obligations_to_complete=tuple(obligations_to_complete),
        obligations_to_preserve=tuple(obligations_to_preserve),
        role_targets=tuple(role_targets),
        contingent_recommendations=recommendations,
        expires_at_boundary=expires_at_boundary,
        confidence=intent_confidence,
        created_turn=turn,
        created_turn_action_count=turn_action_count,
        root_transition_id=root_transition_id,
        parent_program_id=parent_program_id,
        parent_program_branch_ids=parent_program_branch_ids,
        template_ids=template_ids,
        chosen_goal_ids=tuple(chosen_goal_ids),
        chosen_route_ids=tuple(chosen_route_ids),
        allocation_id=allocation_id,
        reservation_bindings=tuple(reservation_bindings),
    )


def _reference_constraints_match(
    required: Sequence[StableEntityReference],
    actual: Sequence[StableEntityReference],
) -> bool:
    """Require a distinct current reference for every semantic requirement."""

    remaining = list(actual)
    for required_reference in required:
        match_index = next(
            (
                index
                for index, actual_reference in enumerate(remaining)
                if references_match(required_reference, actual_reference)
            ),
            None,
        )
        if match_index is None:
            return False
        remaining.pop(match_index)
    return True


def _recommendation_matches(
    recommendation: ContingentRecommendation,
    candidate: CandidateSelection,
) -> bool:
    if recommendation.source_component not in candidate.source_components:
        return False
    if not set(recommendation.role_tags).issubset(candidate.role_tags):
        return False
    if not _reference_constraints_match(
        recommendation.subject_references,
        candidate.subject_references,
    ):
        return False
    return _reference_constraints_match(
        recommendation.target_references,
        candidate.target_references,
    )


def _expired(
    *,
    status: IntentResolutionStatus,
    reason: str,
) -> IntentResolution:
    return IntentResolution(
        status=status,
        active_intent=None,
        recommended_candidate_id=None,
        seed_candidate_ids=(),
        seed_plan_ids=(),
        seed_obligation_ids=(),
        reason_codes=(reason,),
        seed_goal_ids=(),
        seed_route_ids=(),
    )


def _has_integrity_fault(parsed: ParsedObservation) -> bool:
    if any(
        issue.severity == ObservationIssueSeverity.ERROR
        for issue in parsed.issues
    ):
        return True
    link = _source_link(parsed)
    return link is not None and bool(link.issues)


def resolve_resolution_intent(
    intent: ResolutionIntent,
    parsed: ParsedObservation,
    candidates: Sequence[CandidateSelection],
    transition_surface: TransitionSurface | None = None,
) -> IntentResolution:
    """Resolve or expire intent using only the actor-visible current prompt."""

    snapshot = parsed.snapshot
    if snapshot is not None and snapshot.is_finished:
        return _expired(
            status=IntentResolutionStatus.EXPIRED,
            reason="terminal_result",
        )
    prompt = parsed.actionable_prompt
    if prompt is None:
        return _expired(
            status=IntentResolutionStatus.ABANDONED,
            reason="missing_actionable_prompt",
        )
    if getattr(prompt.context, "name", None) == "MAIN":
        return _expired(
            status=IntentResolutionStatus.EXPIRED,
            reason="returned_to_main",
        )
    if _has_integrity_fault(parsed):
        return _expired(
            status=IntentResolutionStatus.ABANDONED,
            reason="integrity_fault",
        )

    current_source = _exact_source_component(parsed)
    if current_source is None:
        return _expired(
            status=IntentResolutionStatus.ABANDONED,
            reason="source_unresolved",
        )
    if current_source != intent.source_component:
        return _expired(
            status=IntentResolutionStatus.EXPIRED,
            reason="source_conflict",
        )
    current_entity = _source_entity(parsed)
    if (
        intent.source_entity is not None
        and (
            current_entity is None
            or not references_match(intent.source_entity, current_entity)
        )
    ):
        return _expired(
            status=IntentResolutionStatus.EXPIRED,
            reason="source_entity_conflict",
        )

    current_prompt_fingerprint = prompt_fingerprint(parsed)
    if any(
        candidate.prompt_fingerprint != current_prompt_fingerprint
        or bool(prompt.validate_selection(candidate.selected_indices))
        for candidate in candidates
    ):
        return _expired(
            status=IntentResolutionStatus.ABANDONED,
            reason="candidate_integrity_fault",
        )

    seed_candidates = tuple(
        candidate.candidate_id
        for candidate in candidates
        if set(intent.role_targets).intersection(candidate.role_tags)
        and (
            not intent.template_ids
            or transition_surface is None
            or bool(
                set(intent.template_ids).intersection(
                    transition_surface.bind_candidate(candidate).template_ids
                )
            )
        )
    )
    consensus_matches: set[str] = set()
    rejected_nonconsensus = False
    for recommendation in intent.contingent_recommendations:
        matching = tuple(
            candidate
            for candidate in candidates
            if _recommendation_matches(recommendation, candidate)
        )
        if matching and not recommendation.branch_consensus:
            rejected_nonconsensus = True
            continue
        consensus_matches.update(
            candidate.candidate_id for candidate in matching
        )

    obligations = (
        *intent.obligations_to_complete,
        *intent.obligations_to_preserve,
    )
    if len(consensus_matches) == 1:
        identifier = next(iter(consensus_matches))
        return IntentResolution(
            status=IntentResolutionStatus.FOLLOWED,
            active_intent=intent,
            recommended_candidate_id=identifier,
            seed_candidate_ids=seed_candidates,
            seed_plan_ids=intent.chosen_plan_ids,
            seed_obligation_ids=obligations,
            reason_codes=(
                "visible_branch_consensus",
                *(
                    ("dependent_prompt_parent_branch_bound",)
                    if intent.parent_program_branch_ids
                    else ()
                ),
            ),
            seed_goal_ids=intent.chosen_goal_ids,
            seed_route_ids=intent.chosen_route_ids,
            allocation_id=intent.allocation_id,
            reservation_bindings=intent.reservation_bindings,
        )

    reasons = ["heuristic_replan"]
    if len(consensus_matches) > 1:
        reasons.append("recommendation_not_unique")
    if rejected_nonconsensus:
        reasons.append("hidden_branch_disagreement")
    if not intent.contingent_recommendations:
        reasons.append("no_contingent_recommendation")
    elif not consensus_matches and not rejected_nonconsensus:
        reasons.append("recommendation_not_legal_now")
    if intent.parent_program_branch_ids:
        reasons.append("dependent_prompt_parent_branch_bound")
    return IntentResolution(
        status=IntentResolutionStatus.REPLAN,
        active_intent=intent,
        recommended_candidate_id=None,
        seed_candidate_ids=seed_candidates,
        seed_plan_ids=intent.chosen_plan_ids,
        seed_obligation_ids=obligations,
        reason_codes=tuple(reasons),
        seed_goal_ids=intent.chosen_goal_ids,
        seed_route_ids=intent.chosen_route_ids,
        allocation_id=intent.allocation_id,
        reservation_bindings=intent.reservation_bindings,
    )


def intent_stores_no_future_choice_indices() -> bool:
    """Executable contract guard used by tests and schema audits."""

    forbidden = {
        "choice_index",
        "choice_indices",
        "selected_index",
        "selected_indices",
    }
    return forbidden.isdisjoint(
        field.name for field in fields(ResolutionIntent)
    ) and forbidden.isdisjoint(
        field.name for field in fields(ContingentRecommendation)
    )


__all__ = [
    "RESOLUTION_INTENT_VERSION",
    "ContingentRecommendation",
    "IntentBoundary",
    "IntentResolution",
    "IntentResolutionStatus",
    "ResolutionIntent",
    "create_resolution_intent",
    "intent_stores_no_future_choice_indices",
    "resolve_resolution_intent",
]
