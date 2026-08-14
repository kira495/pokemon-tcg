"""Revisable whole-turn strategic agenda, separate from effect intent."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, replace
from enum import Enum

from ..models import PlayerIndex
from .plan_graphs import JointAllocation, JointPlanGraph
from .strategic_state import StrategicState
from .transitions import BoundStrategicTransition


TURN_AGENDA_VERSION = "turn-agenda.v1"


class AgendaInvalidationReason(str, Enum):
    TURN_CHANGED = "turn_or_actor_changed"
    PUBLIC_EVIDENCE_INCOMPATIBLE = "incompatible_public_evidence"
    LOST_LEGAL_TRANSITION = "lost_legal_transition"
    RESERVATION_EXHAUSTED = "reservation_exhausted"
    GRAPH_TRUNCATED = "chosen_route_affected_by_graph_truncation"
    HIGHER_AUTHORITY_FACT = "new_higher_authority_tactical_fact"


class AgendaResolutionStatus(str, Enum):
    ABSENT = "absent"
    CREATED = "created"
    REBOUND = "rebound"
    ADVANCED = "advanced"
    COMPLETED = "completed"
    INVALIDATED = "invalidated"


@dataclass(frozen=True, kw_only=True)
class TurnIdentity:
    turn: int
    turn_player: PlayerIndex | None
    decision_actor: PlayerIndex

    def __post_init__(self) -> None:
        if isinstance(self.turn, bool) or not isinstance(self.turn, int):
            raise ValueError("turn identity needs an integer turn")


@dataclass(frozen=True, kw_only=True)
class TurnAgenda:
    agenda_id: str
    turn_identity: TurnIdentity
    selected_plan_ids: tuple[str, ...]
    selected_goal_ids: tuple[str, ...]
    selected_route_ids: tuple[str, ...]
    allocation_id: str
    reservation_bindings: tuple[tuple[str, str], ...]
    remaining_semantic_steps: tuple[str, ...]
    graph_fingerprint: str
    confidence: float
    invalidation_reasons: tuple[AgendaInvalidationReason, ...] = ()
    revision: int = 0
    version: str = TURN_AGENDA_VERSION

    def __post_init__(self) -> None:
        if not self.agenda_id or not self.graph_fingerprint:
            raise ValueError("turn agenda needs stable identities")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("turn agenda confidence must be in [0, 1]")
        if self.revision < 0 or self.version != TURN_AGENDA_VERSION:
            raise ValueError("turn agenda revision/version is invalid")
        for name in (
            "selected_plan_ids",
            "selected_goal_ids",
            "selected_route_ids",
            "remaining_semantic_steps",
        ):
            object.__setattr__(
                self,
                name,
                tuple(dict.fromkeys(getattr(self, name))),
            )
        object.__setattr__(
            self,
            "reservation_bindings",
            tuple(sorted(set(self.reservation_bindings))),
        )
        object.__setattr__(
            self,
            "invalidation_reasons",
            tuple(dict.fromkeys(self.invalidation_reasons)),
        )


@dataclass(frozen=True, kw_only=True)
class AgendaResolution:
    status: AgendaResolutionStatus
    incoming_agenda_id: str | None
    active_agenda: TurnAgenda | None
    reasons: tuple[AgendaInvalidationReason, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "reasons", tuple(dict.fromkeys(self.reasons)))
        if self.status == AgendaResolutionStatus.INVALIDATED and not self.reasons:
            raise ValueError("invalidated agenda resolution needs a reason")


def _turn_identity(state: StrategicState) -> TurnIdentity:
    snapshot = state.observation.snapshot
    if snapshot is None:
        raise ValueError("turn agenda requires a strategic snapshot")
    return TurnIdentity(
        turn=snapshot.turn,
        turn_player=snapshot.turn_player_index,
        decision_actor=state.decision_player,
    )


def _ordered_steps(
    graph: JointPlanGraph,
    route_ids: tuple[str, ...],
) -> tuple[str, ...]:
    selected = set(route_ids)
    step_ids = {
        step_id
        for route in graph.routes
        if route.route_id in selected
        for step_id in route.step_ids
    }
    return tuple(
        step.step_id
        for step in graph.steps
        if step.step_id in step_ids and not step.completed
    )


def create_turn_agenda(
    state: StrategicState,
    *,
    selected_plan_ids: tuple[str, ...],
    selected_goal_ids: tuple[str, ...],
    selected_route_ids: tuple[str, ...],
    allocation: JointAllocation | None,
    confidence: float,
) -> TurnAgenda | None:
    """Create a whole-turn agenda only when a concrete route was selected."""

    graph = state.plan_graph
    if allocation is not None and allocation.status.value not in {
        "exact",
        "possible",
    }:
        raise ValueError("turn agenda requires a viable plan allocation")
    routes = tuple(
        route_id
        for route_id in selected_route_ids
        if any(route.route_id == route_id for route in graph.routes)
    )
    if not selected_plan_ids and not routes:
        return None
    identity = _turn_identity(state)
    payload = {
        "version": TURN_AGENDA_VERSION,
        "turn": identity.turn,
        "turn_player": (
            int(identity.turn_player) if identity.turn_player is not None else None
        ),
        "actor": int(identity.decision_actor),
        "plans": sorted(set(selected_plan_ids)),
        "goals": sorted(set(selected_goal_ids)),
        "routes": sorted(set(routes)),
    }
    agenda_id = "turn-agenda:" + hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()[:24]
    return TurnAgenda(
        agenda_id=agenda_id,
        turn_identity=identity,
        selected_plan_ids=tuple(sorted(set(selected_plan_ids))),
        selected_goal_ids=tuple(sorted(set(selected_goal_ids))),
        selected_route_ids=tuple(sorted(set(routes))),
        allocation_id=allocation.allocation_id if allocation is not None else "",
        reservation_bindings=(
            allocation.bindings if allocation is not None else ()
        ),
        remaining_semantic_steps=_ordered_steps(graph, routes),
        graph_fingerprint=graph.fingerprint,
        confidence=confidence,
    )


def resolve_turn_agenda(
    incoming: TurnAgenda | None,
    state: StrategicState,
    *,
    higher_authority_fact: bool = False,
) -> AgendaResolution:
    """Rebind a prior agenda to the current graph or invalidate it explicitly."""

    if incoming is None:
        return AgendaResolution(
            status=AgendaResolutionStatus.ABSENT,
            incoming_agenda_id=None,
            active_agenda=None,
        )
    reasons: list[AgendaInvalidationReason] = []
    identity = _turn_identity(state)
    if identity != incoming.turn_identity:
        reasons.append(AgendaInvalidationReason.TURN_CHANGED)
    graph = state.plan_graph
    routes = {route.route_id for route in graph.routes}
    plans = {goal.source_plan_id for goal in graph.goals}
    pools = {pool.resource_id: pool for pool in graph.pools}
    selected_routes = set(incoming.selected_route_ids)
    selected_plans = set(incoming.selected_plan_ids)
    truncation_affects_route = graph.truncated and any(
        diagnostic == "joint_allocator_bound_exhausted"
        or (
            diagnostic.startswith("route_bound_exhausted:")
            and diagnostic.partition(":")[2] in selected_plans
        )
        for diagnostic in graph.diagnostics
    )
    if truncation_affects_route:
        reasons.append(AgendaInvalidationReason.GRAPH_TRUNCATED)
    route_or_plan_lost = bool(
        selected_routes.difference(routes)
        or selected_plans.difference(plans)
    )
    matching_allocations = tuple(
        allocation
        for allocation in graph.allocations
        if selected_routes.issubset(allocation.route_ids)
        and selected_plans.issubset(allocation.plan_ids)
        and allocation.status.value in {"exact", "possible"}
    )
    rebound_allocation = next(
        iter(
            sorted(
                matching_allocations,
                key=lambda allocation: (
                    allocation.status.value != "exact",
                    len(allocation.route_ids),
                    allocation.allocation_id,
                ),
            )
        ),
        None,
    )
    allocation_lost = bool(
        incoming.allocation_id and rebound_allocation is None
    )
    if route_or_plan_lost or allocation_lost:
        reasons.append(AgendaInvalidationReason.LOST_LEGAL_TRANSITION)
        if graph.fingerprint != incoming.graph_fingerprint:
            reasons.append(
                AgendaInvalidationReason.PUBLIC_EVIDENCE_INCOMPATIBLE
            )
    rebound_bindings = (
        rebound_allocation.bindings
        if rebound_allocation is not None
        else incoming.reservation_bindings
    )
    incoming_claim_ids = {
        claim_id for claim_id, _resource_id in incoming.reservation_bindings
    }
    rebound_claim_ids = {
        claim_id for claim_id, _resource_id in rebound_bindings
    }
    reserved = {resource_id for _claim_id, resource_id in rebound_bindings}
    if any(
        resource_id not in pools or pools[resource_id].possible_capacity <= 0
        for resource_id in reserved
    ) or incoming_claim_ids.difference(rebound_claim_ids):
        reasons.append(AgendaInvalidationReason.RESERVATION_EXHAUSTED)
    if higher_authority_fact:
        reasons.append(AgendaInvalidationReason.HIGHER_AUTHORITY_FACT)
    if reasons:
        return AgendaResolution(
            status=AgendaResolutionStatus.INVALIDATED,
            incoming_agenda_id=incoming.agenda_id,
            active_agenda=None,
            reasons=tuple(reasons),
        )
    rebound = replace(
        incoming,
        remaining_semantic_steps=_ordered_steps(
            graph,
            incoming.selected_route_ids,
        ),
        allocation_id=(
            rebound_allocation.allocation_id
            if rebound_allocation is not None
            else incoming.allocation_id
        ),
        reservation_bindings=rebound_bindings,
        graph_fingerprint=graph.fingerprint,
        invalidation_reasons=(),
        revision=incoming.revision + 1,
    )
    return AgendaResolution(
        status=AgendaResolutionStatus.REBOUND,
        incoming_agenda_id=incoming.agenda_id,
        active_agenda=rebound,
    )


def advance_turn_agenda(
    agenda: TurnAgenda | None,
    state: StrategicState,
    transition: BoundStrategicTransition,
) -> AgendaResolution:
    """Remove selected route steps directly matched by the chosen transition."""

    if agenda is None:
        return AgendaResolution(
            status=AgendaResolutionStatus.ABSENT,
            incoming_agenda_id=None,
            active_agenda=None,
        )
    graph = state.plan_graph
    matched = {
        step.step_id
        for step in graph.steps
        if step.step_id in agenda.remaining_semantic_steps
        and (
            transition.transition_id in step.transition_ids
            or bool(set(transition.template_ids).intersection(step.template_ids))
        )
    }
    remaining = tuple(
        step_id
        for step_id in agenda.remaining_semantic_steps
        if step_id not in matched
    )
    updated = replace(
        agenda,
        remaining_semantic_steps=remaining,
        revision=agenda.revision + 1,
    )
    return AgendaResolution(
        status=(
            AgendaResolutionStatus.COMPLETED
            if not remaining
            else AgendaResolutionStatus.ADVANCED
        ),
        incoming_agenda_id=agenda.agenda_id,
        active_agenda=updated,
    )


def agenda_guides_candidate(
    agenda: TurnAgenda | None,
    *,
    plans_enabled: tuple[str, ...],
    plans_disabled: tuple[str, ...],
) -> bool:
    if agenda is None:
        return False
    selected = set(agenda.selected_plan_ids)
    return bool(selected.intersection(plans_enabled)) and not bool(
        selected.intersection(plans_disabled)
    )


__all__ = [
    "TURN_AGENDA_VERSION",
    "AgendaInvalidationReason",
    "AgendaResolution",
    "AgendaResolutionStatus",
    "TurnAgenda",
    "TurnIdentity",
    "advance_turn_agenda",
    "agenda_guides_candidate",
    "create_turn_agenda",
    "resolve_turn_agenda",
]
