"""Composable, mechanic-general planner annotations.

Planners never change a candidate's legal selection tuple.  They attach
bounded signals and inspectable strategic consequences for the evaluator.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from ...models import (
    CardDefinition,
    CardReference,
    PlayerIndex,
    PokemonInPlay,
    Zone,
)
from ..candidates import (
    CandidateSelection,
    StableEntityReference,
    prompt_fingerprint,
)
from ..contracts import MechanicRole
from ..knowledge import (
    CardSetQuery,
    EnergyResourceQuery,
    EvolutionPathQuery,
    MechanicRoleQuery,
    QuantityBasis,
    energy_type_satisfies,
)
from ..plans import (
    GoalCertificate,
    Obligation,
    ObligationStatus,
    Plan,
    PlanKind,
    PlanStatus,
    Requirement,
    RequirementReachability,
    RequirementUse,
)
from ..intent import ResolutionIntent
from ..plan_graphs import CandidatePlanImpact
from ..strategic_state import StrategicState
from ..transitions import ActionKind, BoundStrategicTransition


PLANNER_ANNOTATION_VERSION = "planner-annotation.v7"


@dataclass(frozen=True, kw_only=True)
class PlannerSignal:
    """One normalized evaluator input contributed by a planner."""

    component: str
    value: float
    confidence: float
    code: str
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.component:
            raise ValueError("planner signal component must not be empty")
        if not self.code:
            raise ValueError("planner signal code must not be empty")
        if (
            isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
            or not math.isfinite(float(self.value))
            or not -1.0 <= float(self.value) <= 1.0
        ):
            raise ValueError("planner signal value must be finite in [-1, 1]")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("planner signal confidence must be in [0, 1]")
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(
            self,
            "evidence",
            tuple(sorted(set(self.evidence))),
        )


@dataclass(frozen=True, kw_only=True)
class PlannerAnnotation:
    """Composable semantic assessment for exactly one candidate."""

    candidate_id: str
    transition_id: str = ""
    planner_codes: tuple[str, ...] = ()
    role_tags: tuple[str, ...] = ()
    signals: tuple[PlannerSignal, ...] = ()
    reason_codes: tuple[str, ...] = ()
    protected: bool = False
    obligations_completed: tuple[str, ...] = ()
    obligations_preserved: tuple[str, ...] = ()
    obligations_damaged: tuple[str, ...] = ()
    plans_enabled: tuple[str, ...] = ()
    plans_disabled: tuple[str, ...] = ()
    plan_impact: CandidatePlanImpact | None = None
    confidence: float = 1.0
    version: str = PLANNER_ANNOTATION_VERSION

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("planner annotation candidate_id is required")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("planner annotation confidence must be in [0, 1]")
        for name in (
            "planner_codes",
            "role_tags",
            "reason_codes",
            "obligations_completed",
            "obligations_preserved",
            "obligations_damaged",
            "plans_enabled",
            "plans_disabled",
        ):
            object.__setattr__(
                self,
                name,
                tuple(sorted(set(getattr(self, name)))),
            )
        object.__setattr__(self, "confidence", float(self.confidence))

    @property
    def component_values(self) -> Mapping[str, float]:
        values: dict[str, float] = {}
        for signal in self.signals:
            values[signal.component] = (
                values.get(signal.component, 0.0) + signal.value
            )
        return {
            component: max(-1.0, min(1.0, value))
            for component, value in sorted(values.items())
        }

    @property
    def component_confidence(self) -> Mapping[str, float]:
        values: dict[str, list[float]] = {}
        for signal in self.signals:
            values.setdefault(signal.component, []).append(signal.confidence)
        return {
            component: min(confidences)
            for component, confidences in sorted(values.items())
        }


@dataclass(frozen=True, kw_only=True)
class PlannerContext:
    strategic_state: StrategicState
    definitions: Mapping[int, CardDefinition]
    goal_certificates: tuple[GoalCertificate, ...] = ()
    bound_transitions: tuple[BoundStrategicTransition, ...] = ()
    # Live dependent-prompt intent from the root action of the current effect
    # resolution, when one exists.  Planners may read its semantic payload
    # (never stored indices) to keep the root's resolution intent coherent
    # across follow-up prompts.
    active_intent: ResolutionIntent | None = None

    @property
    def observation(self):
        return self.strategic_state.observation

    @property
    def prompt(self):
        return self.observation.actionable_prompt

    @property
    def snapshot(self):
        return self.observation.snapshot

    @property
    def actor(self) -> PlayerIndex:
        return self.strategic_state.decision_player

    @property
    def ledger(self):
        return self.strategic_state.resource_ledger

    def transition_for(
        self,
        candidate: CandidateSelection,
    ) -> BoundStrategicTransition:
        matching = tuple(
            transition
            for transition in self.bound_transitions
            if transition.candidate_id == candidate.candidate_id
        )
        if len(matching) == 1:
            return matching[0]
        if matching:
            raise ValueError("planner context contains duplicate transition IDs")
        surface = self.strategic_state.transition_surface
        if surface is None:
            raise ValueError("planner context has no current transition surface")
        return surface.bind_candidate(candidate)

    def definition(
        self,
        reference: StableEntityReference | CardReference | None,
    ) -> CardDefinition | None:
        if reference is None or reference.card_id is None:
            return None
        return self.definitions.get(reference.card_id)

    def plans(
        self,
        *kinds: PlanKind,
    ) -> tuple[Plan, ...]:
        accepted = frozenset(kinds)
        return tuple(
            plan
            for plan in self.strategic_state.plans
            if plan.actor == self.actor
            and (not accepted or plan.kind in accepted)
        )

    def obligations_for_plans(
        self,
        plan_ids: Iterable[str],
    ) -> tuple[Obligation, ...]:
        accepted = frozenset(plan_ids)
        return tuple(
            obligation
            for obligation in self.strategic_state.obligations
            if obligation.plan_id in accepted
        )

    def requirement_for(
        self,
        obligation: Obligation,
    ) -> Requirement | None:
        return next(
            (
                requirement
                for plan in self.strategic_state.plans
                if plan.plan_id == obligation.plan_id
                for requirement in plan.requirements
                if requirement.requirement_id == obligation.requirement_id
            ),
            None,
        )

    def pokemon(
        self,
        reference: StableEntityReference | CardReference | None,
    ) -> PokemonInPlay | None:
        snapshot = self.snapshot
        if snapshot is None or reference is None:
            return None
        serial_matches: list[PokemonInPlay] = []
        card_matches: list[PokemonInPlay] = []
        for player in snapshot.players:
            for pokemon in (*player.active_slots, *player.bench):
                if pokemon is None:
                    continue
                if (
                    reference.player_index is not None
                    and pokemon.player_index != reference.player_index
                ):
                    continue
                if (
                    reference.serial is not None
                    and pokemon.serial == reference.serial
                ):
                    serial_matches.append(pokemon)
                if (
                    reference.card_id is not None
                    and pokemon.card_id == reference.card_id
                ):
                    card_matches.append(pokemon)
        if len(serial_matches) == 1:
            return serial_matches[0]
        return card_matches[0] if len(card_matches) == 1 else None


@dataclass(frozen=True, kw_only=True)
class DiscardResource:
    """Exact source identity for one card selected by a discard prompt."""

    card_id: int
    serial: int | None
    player_index: int | None
    zone: Zone | None

    @property
    def provider_id(self) -> str | None:
        if self.serial is None:
            return None
        return f"card:{self.card_id}:serial:{self.serial}"


class Planner(Protocol):
    code: str

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        """Return this planner's contribution or None when not applicable."""


def signal(
    component: str,
    value: float,
    confidence: float,
    code: str,
    *evidence: str,
) -> PlannerSignal:
    return PlannerSignal(
        component=component,
        value=value,
        confidence=confidence,
        code=code,
        evidence=tuple(evidence),
    )


def annotation(
    candidate: CandidateSelection,
    *,
    planner: str,
    role_tags: Iterable[str] = (),
    signals: Iterable[PlannerSignal] = (),
    reason_codes: Iterable[str] = (),
    protected: bool = False,
    obligations_completed: Iterable[str] = (),
    obligations_preserved: Iterable[str] = (),
    obligations_damaged: Iterable[str] = (),
    plans_enabled: Iterable[str] = (),
    plans_disabled: Iterable[str] = (),
    plan_impact: CandidatePlanImpact | None = None,
    confidence: float | None = None,
) -> PlannerAnnotation:
    contributions = tuple(signals)
    resolved_confidence = (
        min(
            (
                candidate.generation_confidence,
                *(item.confidence for item in contributions),
            )
        )
        if confidence is None
        else min(confidence, candidate.generation_confidence)
    )
    return PlannerAnnotation(
        candidate_id=candidate.candidate_id,
        planner_codes=(planner,),
        role_tags=tuple(role_tags),
        signals=contributions,
        reason_codes=tuple(reason_codes),
        protected=protected or candidate.unknown_semantics,
        obligations_completed=tuple(obligations_completed),
        obligations_preserved=tuple(obligations_preserved),
        obligations_damaged=tuple(obligations_damaged),
        plans_enabled=tuple(plans_enabled),
        plans_disabled=tuple(plans_disabled),
        plan_impact=plan_impact,
        confidence=resolved_confidence,
    )


def combine_annotations(
    candidate: CandidateSelection,
    annotations: Iterable[PlannerAnnotation | None],
    *,
    transition_id: str = "",
    transition_protected: bool = False,
    transition_confidence: float = 1.0,
) -> PlannerAnnotation:
    present = tuple(item for item in annotations if item is not None)
    if any(item.candidate_id != candidate.candidate_id for item in present):
        raise ValueError("cannot combine annotations for different candidates")
    impacts = tuple(
        item.plan_impact for item in present if item.plan_impact is not None
    )
    if len(impacts) > 1:
        raise ValueError("only one planner may own joint plan impact")
    return PlannerAnnotation(
        candidate_id=candidate.candidate_id,
        transition_id=transition_id,
        planner_codes=tuple(
            code for item in present for code in item.planner_codes
        ),
        role_tags=(
            *candidate.role_tags,
            *(tag for item in present for tag in item.role_tags),
        ),
        signals=tuple(
            item for annotation_item in present for item in annotation_item.signals
        ),
        reason_codes=tuple(
            reason
            for item in present
            for reason in item.reason_codes
        ),
        protected=candidate.unknown_semantics
        or transition_protected
        or any(item.protected for item in present),
        obligations_completed=tuple(
            obligation
            for item in present
            for obligation in item.obligations_completed
        ),
        obligations_preserved=tuple(
            obligation
            for item in present
            for obligation in item.obligations_preserved
        ),
        obligations_damaged=tuple(
            obligation
            for item in present
            for obligation in item.obligations_damaged
        ),
        plans_enabled=tuple(
            plan for item in present for plan in item.plans_enabled
        ),
        plans_disabled=tuple(
            plan for item in present for plan in item.plans_disabled
        ),
        plan_impact=impacts[0] if impacts else None,
        confidence=min(
            (
                candidate.generation_confidence,
                transition_confidence,
                *(item.confidence for item in present),
            )
        ),
    )


def annotate_candidate(
    context: PlannerContext,
    candidate: CandidateSelection,
    planners: Sequence[Planner],
) -> PlannerAnnotation:
    """Compose deterministic contributions without changing legality."""

    prompt = context.prompt
    if prompt is None or prompt.validate_selection(candidate.selected_indices):
        raise ValueError("planner received a candidate invalid for its prompt")
    expected = prompt_fingerprint(context.observation)
    if candidate.prompt_fingerprint != expected:
        # A stale candidate from another prompt can pass index validation
        # yet resolve every index to a semantically different option.
        raise ValueError(
            "planner received a candidate bound to a different prompt"
        )
    transition = context.transition_for(candidate)
    return combine_annotations(
        candidate,
        (
            planner.annotate(context, candidate)
            for planner in planners
        ),
        transition_id=transition.transition_id,
        transition_protected=transition.protected,
        transition_confidence=transition.confidence,
    )


def annotate_candidates(
    context: PlannerContext,
    candidates: Sequence[CandidateSelection],
    planners: Sequence[Planner],
) -> tuple[PlannerAnnotation, ...]:
    return tuple(
        annotate_candidate(context, candidate, planners)
        for candidate in candidates
    )


def transition_has_role(
    context: PlannerContext,
    candidate: CandidateSelection,
    *roles: MechanicRole,
) -> bool:
    """Use transition-carried role summaries for mechanic discovery only."""

    tags = context.transition_for(candidate).role_tags
    return any(role.value in tags for role in roles)


def transition_has_action(
    context: PlannerContext,
    candidate: CandidateSelection,
    *kinds: ActionKind,
) -> bool:
    return bool(set(kinds).intersection(context.transition_for(candidate).action_kinds))


def transition_has_code(
    context: PlannerContext,
    candidate: CandidateSelection,
    *codes: str,
) -> bool:
    return bool(set(codes).intersection(context.transition_for(candidate).semantic_codes))


def transition_card_references(
    context: PlannerContext,
    candidate: CandidateSelection,
) -> tuple[StableEntityReference, ...]:
    transition = context.transition_for(candidate)
    return tuple(
        dict.fromkeys(
            (*transition.source_entities, *transition.target.exact_entities)
        )
    )


def entity_key(
    reference: StableEntityReference | CardReference,
) -> str:
    if reference.serial is not None:
        return f"serial:{reference.player_index}:{reference.serial}"
    return f"card:{reference.player_index}:{reference.card_id}"


def reference_matches(
    left: StableEntityReference | CardReference,
    right: StableEntityReference | CardReference,
) -> bool:
    if (
        left.player_index is not None
        and right.player_index is not None
        and left.player_index != right.player_index
    ):
        return False
    if left.serial is not None and right.serial is not None:
        return left.serial == right.serial
    return (
        left.card_id is not None
        and right.card_id is not None
        and left.card_id == right.card_id
    )


def query_accepts_card(
    context: PlannerContext,
    query: object,
    card_id: int,
) -> bool:
    if getattr(query, "owner", context.actor) != context.actor:
        return False
    definition = context.definitions.get(card_id)
    if isinstance(query, CardSetQuery):
        return card_id in query.card_ids
    if isinstance(query, EvolutionPathQuery):
        return card_id in query.target_card_ids
    if isinstance(query, EnergyResourceQuery):
        return (
            query.quantity_basis == QuantityBasis.PHYSICAL_CARDS
            and definition is not None
            and definition.is_energy
            and (
                not query.energy_types
                or any(
                    energy_type_satisfies(required, definition.energy_type)
                    is True
                    for required in query.energy_types
                )
            )
        )
    if isinstance(query, MechanicRoleQuery):
        profile = (
            context.strategic_state.actor_deck_profile
            or context.strategic_state.controlled_deck_profile
        )
        required = {
            f"{key}={value}"
            for key, value in query.required_parameters
        }
        return any(
            source.card_id == card_id
            and source.role == query.role
            and required.issubset(source.target_constraints)
            for source in profile.capability_sources
        )
    return False


def _actor_obligations(
    context: PlannerContext,
) -> tuple[Obligation, ...]:
    actor_plan_ids = {
        plan.plan_id
        for plan in context.strategic_state.plans
        if plan.actor == context.actor
    }
    return tuple(
        obligation
        for obligation in context.strategic_state.obligations
        if obligation.plan_id in actor_plan_ids
    )


@dataclass(frozen=True, kw_only=True)
class ObligationImpact:
    completed: tuple[str, ...] = ()
    advanced: tuple[str, ...] = ()
    preserved: tuple[str, ...] = ()
    damaged: tuple[str, ...] = ()
    plans_enabled: tuple[str, ...] = ()
    plans_disabled: tuple[str, ...] = ()
    unique_loss_value: float = 0.0
    confidence: float = 1.0


def acquisition_impact(
    context: PlannerContext,
    card_ids: Iterable[int],
    transition: BoundStrategicTransition | None = None,
) -> ObligationImpact:
    """Find obligations for which selected cards are direct satisfiers."""

    selected = tuple(card_ids)
    completed: list[str] = []
    advanced: list[str] = []
    completed_by_plan: dict[str, set[str]] = {}
    confidence = 1.0
    semantic_codes = set(transition.semantic_codes) if transition is not None else {
        code
        for binding in (
            context.strategic_state.transition_surface.option_bindings
            if context.strategic_state.transition_surface is not None
            else ()
        )
        for code in binding.semantic_codes
    }
    destination_zone = next(
        (
            zone
            for code, zone in (
                ("context:TO_HAND", Zone.HAND),
                ("context:TO_HAND_ENERGY", Zone.HAND),
                ("context:TO_DECK", Zone.DECK),
                ("context:TO_DECK_BOTTOM", Zone.DECK),
                ("context:TO_DECK_ENERGY", Zone.DECK),
                ("context:TO_PRIZE", Zone.PRIZE),
            )
            if code in semantic_codes
        ),
        None,
    )
    for obligation in _actor_obligations(context):
        requirement = context.requirement_for(obligation)
        if requirement is None:
            continue
        matching = max(
            (
                sum(
                    query_accepts_card(context, query, card_id)
                    for card_id in selected
                )
                for query in (
                    requirement.resource_query,
                    *requirement.alternatives,
                )
            ),
            default=0,
        )
        requires_target_state_transition = requirement.use in {
            RequirementUse.ATTACH_TO_POKEMON,
            RequirementUse.EVOLVE_POKEMON,
            RequirementUse.MOVE_TO_ACTIVE,
        }
        advances_target_state = (
            requires_target_state_transition
            and bool(
                semantic_codes.intersection(
                    {
                        "context:TO_HAND",
                        "context:TO_HAND_ENERGY",
                        "context:ATTACH_FROM",
                    }
                )
            )
        )
        completes_acquisition = (
            requirement.use == RequirementUse.ACQUIRE_TO_HAND
            and destination_zone == Zone.HAND
        )
        completes_presence = (
            requirement.use == RequirementUse.PRESENT
            and destination_zone is not None
            and destination_zone
            in getattr(requirement.resource_query, "allowed_zones", ())
        )
        if matching > 0 and advances_target_state:
            # Tutor/recovery selection only acquires a component.  The
            # requirement is complete after CABT executes the attach,
            # evolution, or movement action against its exact target.
            advanced.append(obligation.obligation_id)
            confidence = min(confidence, obligation.confidence)
        elif (
            matching >= requirement.quantity
            and (completes_acquisition or completes_presence)
        ):
            completed.append(obligation.obligation_id)
            completed_by_plan.setdefault(obligation.plan_id, set()).add(
                obligation.obligation_id
            )
            confidence = min(confidence, obligation.confidence)
        elif matching > 0 and (completes_acquisition or completes_presence):
            advanced.append(obligation.obligation_id)
            confidence = min(confidence, obligation.confidence)
    enabled_plans = tuple(
        sorted(
            plan_id
            for plan_id, newly_completed in completed_by_plan.items()
            if newly_completed
            and all(
                obligation.status == ObligationStatus.SATISFIED
                or obligation.obligation_id in newly_completed
                for obligation in context.obligations_for_plans((plan_id,))
            )
        )
    )
    return ObligationImpact(
        completed=tuple(completed),
        advanced=tuple(advanced),
        plans_enabled=enabled_plans,
        confidence=confidence,
    )


def _normalize_discard_resources(
    resources: Iterable[
        int | CardReference | StableEntityReference | DiscardResource
    ],
) -> tuple[DiscardResource, ...]:
    """Preserve exact identity; legacy integers remain definition-only."""

    normalized: list[DiscardResource] = []
    exact_seen: set[tuple[int, int, int | None, Zone | None]] = set()
    for resource in resources:
        if isinstance(resource, int):
            normalized.append(
                DiscardResource(
                    card_id=resource,
                    serial=None,
                    player_index=None,
                    zone=None,
                )
            )
            continue
        if isinstance(resource, DiscardResource):
            item = resource
        else:
            if resource.card_id is None:
                continue
            item = DiscardResource(
                card_id=resource.card_id,
                serial=resource.serial,
                player_index=resource.player_index,
                zone=None,
            )
        if item.serial is not None:
            identity = (
                item.card_id,
                item.serial,
                item.player_index,
                item.zone,
            )
            if identity in exact_seen:
                continue
            exact_seen.add(identity)
        normalized.append(item)
    return tuple(normalized)


def _query_accepts_discard_resource(
    context: PlannerContext,
    query: object,
    resource: DiscardResource,
) -> bool:
    """Require exact source-zone evidence before subtracting a query count."""

    allowed_zones = getattr(query, "allowed_zones", None)
    if allowed_zones is not None:
        if resource.zone is None or resource.zone not in allowed_zones:
            return False
    if (
        resource.player_index is not None
        and resource.player_index != int(context.actor)
    ):
        return False
    return query_accepts_card(context, query, resource.card_id)


def _dependency_accepts_discard_resource(
    context: PlannerContext,
    dependency: object,
    resource: DiscardResource,
) -> bool:
    if resource.player_index != int(context.actor):
        return False
    if resource.provider_id != getattr(dependency, "provider_id", None):
        return False
    source_zone = getattr(dependency, "source_zone", None)
    return source_zone is not None and resource.zone == source_zone


def _reachability_loss_from_discard(
    context: PlannerContext,
    requirement: Requirement,
    reachability: RequirementReachability,
    selected: tuple[DiscardResource, ...],
) -> tuple[int, int, bool]:
    """Return exact represented supply removed by a discard tuple.

    Direct requirement matches and typed route dependencies can identify the
    same physical resource.  Taking the larger contribution per definition
    avoids double-counting that card while still recognizing a tutor,
    recovery card, or attachment provider that does not itself satisfy the
    target query.
    """

    queries = (requirement.resource_query, *requirement.alternatives)

    removed_guaranteed = 0
    removed_possible = 0
    affected = False
    for resource in selected:
        directly_matches = any(
            _query_accepts_discard_resource(context, query, resource)
            for query in queries
        )
        direct_quantity = 1 if directly_matches else 0
        dependencies = tuple(
            dependency
            for dependency in reachability.route_dependencies
            if _dependency_accepts_discard_resource(
                context,
                dependency,
                resource,
            )
        )
        dependency_guaranteed = max(
            (
                dependency.guaranteed_quantity
                for dependency in dependencies
            ),
            default=0,
        )
        dependency_possible = max(
            (dependency.possible_quantity for dependency in dependencies),
            default=0,
        )
        if direct_quantity or dependencies:
            affected = True
        removed_guaranteed += max(direct_quantity, dependency_guaranteed)
        removed_possible += max(direct_quantity, dependency_possible)

    return (
        min(reachability.guaranteed_quantity, removed_guaranteed),
        min(reachability.possible_quantity, removed_possible),
        affected,
    )


@dataclass(frozen=True, kw_only=True)
class _ReservationHit:
    hit_count: int
    slack: int
    confidence: float

    @property
    def excess(self) -> int:
        return max(0, self.hit_count - self.slack)


def _reservation_hits(
    context: PlannerContext,
    selected: tuple[DiscardResource, ...],
) -> dict[tuple[str, str], _ReservationHit]:
    """Find only explicit certificate reservations touched by the discard."""

    selected_provider_ids = {
        resource.provider_id
        for resource in selected
        if resource.provider_id is not None
        and resource.player_index == int(context.actor)
    }
    candidates: dict[tuple[str, str], list[_ReservationHit]] = {}
    for certificate in context.goal_certificates:
        if certificate.plan.actor != context.actor:
            continue
        slack = dict(certificate.slack_by_requirement)
        for requirement_id, reserved_resources in (
            certificate.reservations_by_requirement.items()
        ):
            hit_count = len(
                set(reserved_resources).intersection(selected_provider_ids)
            )
            candidates.setdefault(
                (certificate.source_plan_id, requirement_id),
                [],
            ).append(
                _ReservationHit(
                    hit_count=hit_count,
                    slack=slack.get(requirement_id, 0),
                    confidence=certificate.confidence,
                )
            )
    hits: dict[tuple[str, str], _ReservationHit] = {}
    for key, options in candidates.items():
        # One unaffected alternate certificate is enough to avoid charging a
        # reservation loss for this requirement.
        best = min(
            options,
            key=lambda item: (item.excess, item.hit_count, -item.slack),
        )
        if best.hit_count:
            hits[key] = best
    return hits


def discard_obligation_impact(
    context: PlannerContext,
    card_ids: Iterable[
        int | CardReference | StableEntityReference | DiscardResource
    ],
) -> ObligationImpact:
    """Evaluate the selected discard tuple jointly against all obligations."""

    selected = _normalize_discard_resources(card_ids)
    completed: list[str] = []
    preserved: list[str] = []
    damaged: list[str] = []
    enabled: list[str] = []
    disabled: list[str] = []
    loss = 0.0
    confidence = 1.0
    plan_status_factor = {
        PlanStatus.SATISFIED: 1.0,
        PlanStatus.FEASIBLE: 0.9,
        PlanStatus.AT_RISK: 0.7,
        PlanStatus.UNKNOWN: 0.5,
        PlanStatus.IMPOSSIBLE: 0.25,
    }
    plan_by_id = {
        plan.plan_id: plan
        for plan in context.strategic_state.plans
        if plan.actor == context.actor
    }
    reservation_hits = _reservation_hits(context, selected)

    for obligation in _actor_obligations(context):
        requirement = context.requirement_for(obligation)
        if requirement is None:
            continue
        reservation_hit = reservation_hits.get(
            (obligation.plan_id, obligation.requirement_id)
        )
        if reservation_hit is not None:
            confidence = min(
                confidence,
                obligation.confidence,
                reservation_hit.confidence,
            )
            plan = plan_by_id.get(obligation.plan_id)
            feasibility = (
                plan_status_factor[plan.status] if plan is not None else 0.5
            )
            if reservation_hit.excess:
                damaged.append(obligation.obligation_id)
                disabled.append(obligation.plan_id)
                loss += (
                    obligation.failure_cost
                    * obligation.urgency
                    * max(0.25, obligation.completion_value)
                    * feasibility
                )
            else:
                preserved.append(obligation.obligation_id)
                loss += (
                    0.25
                    * obligation.failure_cost
                    * obligation.urgency
                    * feasibility
                )
            continue
        queries = (
            requirement.resource_query,
            *requirement.alternatives,
        )
        matching_by_query = tuple(
            sum(
                _query_accepts_discard_resource(context, query, resource)
                for resource in selected
            )
            for query in queries
        )
        reachability = obligation.reachability or requirement.reachability
        if reachability is not None:
            removed_guaranteed, removed_possible, affected = (
                _reachability_loss_from_discard(
                    context,
                    requirement,
                    reachability,
                    selected,
                )
            )
            if not affected:
                preserved.append(obligation.obligation_id)
                continue
            remaining_guaranteed = max(
                0,
                reachability.guaranteed_quantity - removed_guaranteed,
            )
            remaining_possible = max(
                0,
                reachability.possible_quantity - removed_possible,
            )
            confidence = min(
                confidence,
                obligation.confidence,
                reachability.confidence,
            )
            plan = plan_by_id.get(obligation.plan_id)
            feasibility = (
                plan_status_factor[plan.status] if plan is not None else 0.5
            )
            if remaining_guaranteed >= requirement.quantity:
                preserved.append(obligation.obligation_id)
                continue

            lost_guarantee = (
                reachability.guaranteed_quantity >= requirement.quantity
                and remaining_guaranteed < requirement.quantity
            )
            lost_possible_supply = (
                remaining_possible < requirement.quantity
                or remaining_possible < reachability.possible_quantity
            )
            if lost_guarantee or lost_possible_supply:
                damaged.append(obligation.obligation_id)
                if remaining_possible < requirement.quantity:
                    disabled.append(obligation.plan_id)
                severity = (
                    1.0 if remaining_possible < requirement.quantity else 0.5
                )
                loss += (
                    severity
                    * obligation.failure_cost
                    * obligation.urgency
                    * max(0.25, obligation.completion_value)
                    * feasibility
                )
            else:
                # Possible hidden existence is deliberately not promoted to
                # a route proof.  The selected cards did not reduce any
                # represented quantity, so this action itself preserves the
                # obligation without certifying that the route is feasible.
                preserved.append(obligation.obligation_id)
            continue

        if not any(matching_by_query):
            preserved.append(obligation.obligation_id)
            continue

        counts = tuple(context.ledger.query(query) for query in queries)
        remaining_possible = tuple(
            max(0, count.possibly_available - matching)
            for count, matching in zip(
                counts,
                matching_by_query,
                strict=True,
            )
        )
        remaining_proven = tuple(
            max(0, count.proven_available - matching)
            for count, matching in zip(
                counts,
                matching_by_query,
                strict=True,
            )
        )
        confidence = min(
            confidence,
            obligation.confidence,
            *(count.confidence for count in counts),
        )
        plan = plan_by_id.get(obligation.plan_id)
        feasibility = (
            plan_status_factor[plan.status] if plan is not None else 0.5
        )
        if all(
            remaining < requirement.quantity
            for remaining in remaining_possible
        ):
            damaged.append(obligation.obligation_id)
            disabled.append(obligation.plan_id)
            loss += (
                obligation.failure_cost
                * obligation.urgency
                * max(0.25, obligation.completion_value)
                * feasibility
            )
        elif all(
            remaining < requirement.quantity
            for remaining in remaining_proven
        ):
            damaged.append(obligation.obligation_id)
            disabled.append(obligation.plan_id)
            loss += (
                0.5
                * obligation.failure_cost
                * obligation.urgency
                * feasibility
            )
        else:
            preserved.append(obligation.obligation_id)
            # Preserving one obligation does not newly enable its whole plan.

    return ObligationImpact(
        completed=tuple(dict.fromkeys(completed)),
        preserved=tuple(dict.fromkeys(preserved)),
        damaged=tuple(dict.fromkeys(damaged)),
        plans_enabled=tuple(dict.fromkeys(enabled)),
        plans_disabled=tuple(dict.fromkeys(disabled)),
        unique_loss_value=min(1.0, loss),
        confidence=confidence,
    )


__all__ = [
    "PLANNER_ANNOTATION_VERSION",
    "DiscardResource",
    "ObligationImpact",
    "Planner",
    "PlannerAnnotation",
    "PlannerContext",
    "PlannerSignal",
    "acquisition_impact",
    "annotate_candidate",
    "annotate_candidates",
    "annotation",
    "combine_annotations",
    "discard_obligation_impact",
    "entity_key",
    "query_accepts_card",
    "reference_matches",
    "signal",
    "transition_card_references",
    "transition_has_action",
    "transition_has_code",
    "transition_has_role",
]
