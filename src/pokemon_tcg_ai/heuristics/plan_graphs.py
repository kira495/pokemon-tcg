"""Observer-scoped joint plan graphs and shared resource allocation.

The graph is a descriptive planning layer.  It may prove that independently
supported routes can (or cannot) share exact resources, but it never executes
card text and never upgrades a symbolic route into a CABT outcome proof.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import re
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum

from ..models import CardDefinition, CardReference, EnergyType, PlayerIndex, Zone
from ..observation import ParsedObservation
from .contracts import DeckProfile, MechanicRole
from .knowledge import (
    ActionWindow,
    ActionWindowQuery,
    BoardPresenceQuery,
    CardSetQuery,
    EnergyResourceQuery,
    EvolutionPathQuery,
    QuantityBasis,
    ResourceLedger,
    ResourceQuery,
    ZoneCapacityQuery,
    energy_type_satisfies,
)
from .plans import (
    Consumption,
    DeadlineProbabilityEstimate,
    Obligation,
    Plan,
    PlanKind,
    PlanStatus,
    ReachabilityRoute,
    ReachabilityStatus,
    RelativeTurnActor,
    RelativeTurnPhase,
    RelativeTurnPoint,
    Requirement,
    RequirementUse,
    SemanticDeadline,
    build_obligations,
    relative_turn_point_for_deadline,
)
from .transitions import (
    ActionKind,
    BoundStrategicTransition,
    ResourceConsumption,
    SemanticTimepoint,
    TargetBindingStatus,
    TransitionAuthority,
    TransitionSurface,
)


JOINT_PLAN_GRAPH_VERSION = "joint-plan-graph.v3"


@dataclass(frozen=True, kw_only=True)
class JointPlanGraphConfig:
    """Deterministic construction/allocation bounds."""

    horizon: SemanticDeadline = SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
    max_routes_per_goal: int = 16
    max_allocator_states: int = 4096
    max_allocations: int = 128

    def __post_init__(self) -> None:
        for name in (
            "max_routes_per_goal",
            "max_allocator_states",
            "max_allocations",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")


class PlanStepKind(str, Enum):
    CURRENT_FACT = "current_fact"
    ACQUIRE = "acquire"
    PAY_COST = "pay_cost"
    BENCH = "bench"
    EVOLVE = "evolve"
    ATTACH = "attach"
    MOVE = "move"
    ATTACK = "attack"
    SURVIVE = "survive"


class PlanEdgeRelation(str, Enum):
    REQUIRES = "requires"
    BEFORE = "before"
    PRODUCES = "produces"


class ResourceKind(str, Enum):
    PHYSICAL_CARD = "physical_card"
    CARD_BUCKET = "card_bucket"
    BENCH_SLOT = "bench_slot"
    ACTION_WINDOW = "action_window"
    SOURCE_USE = "source_use"


class AllocationStatus(str, Enum):
    EXACT = "exact"
    POSSIBLE = "possible"
    UNKNOWN = "unknown"
    INCOMPATIBLE = "incompatible"


@dataclass(frozen=True)
class _TutorRouteSpec:
    source_card_ids: frozenset[int]
    consumes_supporter: bool
    discard_quantity: int
    confidence: float


_DEADLINE_TIMEPOINT = {
    SemanticDeadline.NOW: SemanticTimepoint.CURRENT_PROMPT,
    SemanticDeadline.BEFORE_CURRENT_ATTACK: SemanticTimepoint.BEFORE_CURRENT_ATTACK,
    SemanticDeadline.BY_END_OF_CURRENT_TURN: SemanticTimepoint.END_CURRENT_TURN,
    SemanticDeadline.BEFORE_OPPONENT_ATTACK: SemanticTimepoint.OPPONENT_TURN,
    SemanticDeadline.BY_START_OF_OUR_NEXT_TURN: SemanticTimepoint.OUR_NEXT_TURN,
    SemanticDeadline.BEFORE_PLAN_TERMINAL: SemanticTimepoint.REST_OF_GAME,
}


_TIMEPOINT_RELATIVE = {
    SemanticTimepoint.SETUP: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.START,
    ),
    SemanticTimepoint.CURRENT_PROMPT: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.MAIN,
    ),
    SemanticTimepoint.CURRENT_EFFECT: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.MAIN,
    ),
    SemanticTimepoint.OWN_TURN_MAIN: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.MAIN,
    ),
    SemanticTimepoint.BEFORE_CURRENT_ATTACK: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.BEFORE_ATTACK,
    ),
    SemanticTimepoint.ATTACK_RESOLUTION: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.ATTACK,
    ),
    SemanticTimepoint.END_CURRENT_TURN: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.END,
    ),
    SemanticTimepoint.CHECKUP: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.CHECKUP,
    ),
    SemanticTimepoint.OPPONENT_TURN: RelativeTurnPoint(
        actor=RelativeTurnActor.OPPONENT,
        turn_offset=0,
        phase=RelativeTurnPhase.MAIN,
    ),
    SemanticTimepoint.OUR_NEXT_TURN: RelativeTurnPoint.actor_turn(
        1,
        RelativeTurnPhase.START,
    ),
    SemanticTimepoint.REST_OF_GAME: RelativeTurnPoint.actor_turn(
        2,
        RelativeTurnPhase.END,
    ),
    SemanticTimepoint.UNKNOWN: RelativeTurnPoint.actor_turn(
        2,
        RelativeTurnPhase.END,
    ),
}


def relative_turn_point_for_timepoint(
    timepoint: SemanticTimepoint,
) -> RelativeTurnPoint:
    return _TIMEPOINT_RELATIVE[SemanticTimepoint(timepoint)]


def _canonical(value: object) -> object:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _canonical(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=repr)
    return value


def _stable_id(prefix: str, payload: object) -> str:
    digest = hashlib.sha256(
        json.dumps(
            _canonical(payload),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:20]
    return f"{prefix}:{digest}"


def _normalize_serial_token(value: str) -> str:
    value = re.sub(r"serial:(?:None|-?\d+)", "serial:*", value)
    value = re.sub(r"serial=(?:None|-?\d+)", "serial=*", value)
    return re.sub(
        r"(target|source):(\d+):(?:None|-?\d+)",
        r"\1:\2:*",
        value,
    )


def _reference_identity(reference: CardReference | None) -> object:
    if reference is None:
        return None
    return {
        "card_id": reference.card_id,
        "player_index": reference.player_index,
    }


def _requirement_identity(requirement: Requirement) -> object:
    reachability = requirement.reachability
    return {
        "query": _canonical(requirement.resource_query),
        "alternatives": tuple(_canonical(item) for item in requirement.alternatives),
        "quantity": requirement.quantity,
        "constraint": _normalize_serial_token(
            requirement.location_or_state_constraint
        ),
        "deadline": requirement.deadline.value,
        "consumption": requirement.reusable_or_consumed.value,
        "use": requirement.use.value,
        "target": _reference_identity(requirement.target),
        "reachability": (
            None
            if reachability is None
            else {
                "status": reachability.status.value,
                "guaranteed": reachability.guaranteed_quantity,
                "possible": reachability.possible_quantity,
                "routes": tuple(route.value for route in reachability.routes),
                "probability": reachability.probability,
            }
        ),
    }


def _plan_identity(plan: Plan) -> object:
    return {
        "kind": plan.kind.value,
        "actor": int(plan.actor),
        "targets": tuple(
            _normalize_serial_token(item) for item in plan.target_entities
        ),
        "predicate": plan.goal_predicate,
        "deadline": plan.deadline.value,
        "requirements": tuple(
            _requirement_identity(requirement)
            for requirement in plan.requirements
        ),
        "alternative_groups": plan.alternative_groups,
    }


@dataclass(frozen=True, kw_only=True)
class ResourcePool:
    resource_id: str
    kind: ResourceKind
    actor: PlayerIndex
    scope: str
    guaranteed_capacity: int
    possible_capacity: int
    reusable: bool
    available_from: SemanticTimepoint
    expires_at: SemanticTimepoint
    card_id: int | None = None
    serial: int | None = None
    zone: Zone | None = None
    confidence: float = 1.0
    evidence: tuple[str, ...] = ()
    available_turn_point: RelativeTurnPoint = field(init=False)
    expires_turn_point: RelativeTurnPoint = field(init=False)

    def __post_init__(self) -> None:
        if not self.resource_id or not self.scope:
            raise ValueError("resource pools require stable identity and scope")
        if not 0 <= self.guaranteed_capacity <= self.possible_capacity:
            raise ValueError("resource pool capacities are inconsistent")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("resource pool confidence must be in [0, 1]")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))
        available = relative_turn_point_for_timepoint(self.available_from)
        expires = relative_turn_point_for_timepoint(self.expires_at)
        object.__setattr__(self, "available_turn_point", available)
        object.__setattr__(self, "expires_turn_point", expires)
        if available.rank > expires.rank:
            raise ValueError("resource availability follows its expiry")

    @property
    def exact(self) -> bool:
        return (
            self.confidence == 1.0
            and self.guaranteed_capacity == self.possible_capacity
        )


@dataclass(frozen=True, kw_only=True)
class ResourceClaim:
    claim_id: str
    step_id: str
    acceptable_pool_ids: tuple[str, ...]
    quantity: int
    consumption: Consumption
    deadline: SemanticDeadline
    scope: str
    confidence: float = 1.0
    evidence: tuple[str, ...] = ()
    deadline_turn_point: RelativeTurnPoint = field(init=False)

    def __post_init__(self) -> None:
        if not self.claim_id or not self.step_id or not self.scope:
            raise ValueError("resource claims require stable identity and scope")
        if self.quantity < 0:
            raise ValueError("resource claim quantity must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("resource claim confidence must be in [0, 1]")
        object.__setattr__(
            self,
            "acceptable_pool_ids",
            tuple(sorted(set(self.acceptable_pool_ids))),
        )
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))
        object.__setattr__(
            self,
            "deadline_turn_point",
            relative_turn_point_for_deadline(self.deadline),
        )


@dataclass(frozen=True, kw_only=True)
class PlanStep:
    step_id: str
    kind: PlanStepKind
    actor: PlayerIndex
    target: CardReference | None
    deadline: SemanticDeadline
    earliest: SemanticTimepoint
    latest: SemanticTimepoint
    claim_ids: tuple[str, ...]
    inputs: tuple[str, ...] = ()
    outputs: tuple[str, ...] = ()
    transition_ids: tuple[str, ...] = ()
    template_ids: tuple[str, ...] = ()
    authority: TransitionAuthority = TransitionAuthority.UNKNOWN
    completed: bool = False
    confidence: float = 1.0
    evidence: tuple[str, ...] = ()
    earliest_turn_point: RelativeTurnPoint = field(init=False)
    latest_turn_point: RelativeTurnPoint = field(init=False)

    def __post_init__(self) -> None:
        if not self.step_id:
            raise ValueError("plan steps require stable identity")
        if self.earliest.rank > self.latest.rank:
            raise ValueError("plan step earliest time follows latest time")
        if self.latest.rank > _DEADLINE_TIMEPOINT[self.deadline].rank:
            raise ValueError("plan step occurs after its deadline")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("plan step confidence must be in [0, 1]")
        for name in (
            "claim_ids",
            "inputs",
            "outputs",
            "transition_ids",
            "template_ids",
        ):
            object.__setattr__(self, name, tuple(dict.fromkeys(getattr(self, name))))
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))
        earliest = relative_turn_point_for_timepoint(self.earliest)
        latest = relative_turn_point_for_timepoint(self.latest)
        object.__setattr__(self, "earliest_turn_point", earliest)
        object.__setattr__(self, "latest_turn_point", latest)
        if earliest.rank > latest.rank:
            raise ValueError("plan step relative earliest follows latest")
        if latest.rank > relative_turn_point_for_deadline(self.deadline).rank:
            raise ValueError("plan step relative time occurs after its deadline")

    @property
    def categorical(self) -> bool:
        return self.confidence == 1.0 and self.authority in {
            TransitionAuthority.CABT_LEGAL,
            TransitionAuthority.CABT_EXECUTED,
            TransitionAuthority.INTRINSIC_RULE,
        }


@dataclass(frozen=True, kw_only=True)
class PlanEdge:
    edge_id: str
    before_step_id: str
    after_step_id: str
    relation: PlanEdgeRelation
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.edge_id or not self.before_step_id or not self.after_step_id:
            raise ValueError("plan edges require stable endpoints")
        if self.before_step_id == self.after_step_id:
            raise ValueError("plan graph self edges are invalid")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class PlanRoute:
    route_id: str
    goal_id: str
    source_plan_id: str
    step_ids: tuple[str, ...]
    terminal_step_id: str
    requirements: tuple[Requirement, ...]
    status: PlanStatus
    critical_path_length: int
    semantic_actions_remaining: int
    resource_slack: int | None
    deadline_phase_slack: int | None
    categorical: bool
    confidence: float
    evidence: tuple[str, ...] = ()
    deadline_probability: DeadlineProbabilityEstimate | None = None

    def __post_init__(self) -> None:
        if not self.route_id or not self.goal_id or not self.source_plan_id:
            raise ValueError("plan routes require stable identity")
        if self.terminal_step_id not in self.step_ids:
            raise ValueError("plan route terminal must belong to the route")
        for value in (self.critical_path_length, self.semantic_actions_remaining):
            if value < 0:
                raise ValueError("plan route action counts must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("plan route confidence must be in [0, 1]")
        object.__setattr__(self, "step_ids", tuple(dict.fromkeys(self.step_ids)))
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class PlanGoal:
    goal_id: str
    source_plan_id: str
    kind: PlanKind
    actor: PlayerIndex
    target_entities: tuple[str, ...]
    goal_predicate: str
    deadline: SemanticDeadline
    route_ids: tuple[str, ...]
    expected_prizes: int
    failure_consequence: str
    confidence: float
    evidence: tuple[str, ...]
    status: PlanStatus
    alternative_groups: tuple[tuple[str, ...], ...] = ()
    deadline_probability: DeadlineProbabilityEstimate | None = None
    deadline_turn_point: RelativeTurnPoint = field(init=False)

    def __post_init__(self) -> None:
        if not self.goal_id or not self.source_plan_id or not self.route_ids:
            raise ValueError("plan goals require identity and at least one route")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("plan goal confidence must be in [0, 1]")
        object.__setattr__(self, "route_ids", tuple(dict.fromkeys(self.route_ids)))
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))
        object.__setattr__(
            self,
            "deadline_turn_point",
            relative_turn_point_for_deadline(self.deadline),
        )


@dataclass(frozen=True, kw_only=True)
class AllocationConflict:
    conflict_id: str
    plan_ids: tuple[str, ...]
    route_ids: tuple[str, ...]
    claim_ids: tuple[str, ...]
    resource_ids: tuple[str, ...]
    code: str
    categorical: bool
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.conflict_id or not self.code:
            raise ValueError("allocation conflicts require identity and code")
        for name in ("plan_ids", "route_ids", "claim_ids", "resource_ids"):
            object.__setattr__(self, name, tuple(sorted(set(getattr(self, name)))))


@dataclass(frozen=True, kw_only=True)
class OpportunityCost:
    plan_id: str
    lost_route_ids: tuple[str, ...]
    remaining_route_ids: tuple[str, ...]
    conflicting_resource_ids: tuple[str, ...]
    obligation_ids: tuple[str, ...]
    urgency: float
    confidence: float

    def __post_init__(self) -> None:
        if not self.plan_id:
            raise ValueError("opportunity cost requires a plan")
        if not 0.0 <= self.urgency <= 1.0:
            raise ValueError("opportunity-cost urgency must be in [0, 1]")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("opportunity-cost confidence must be in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class JointAllocation:
    allocation_id: str
    plan_ids: tuple[str, ...]
    route_ids: tuple[str, ...]
    status: AllocationStatus
    bindings: tuple[tuple[str, str], ...]
    resource_slack: tuple[tuple[str, int], ...]
    minimum_resource_slack: int | None
    minimum_deadline_phase_slack: int | None
    conflicts: tuple[AllocationConflict, ...] = ()
    exhaustive: bool = True
    confidence: float = 1.0
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.allocation_id:
            raise ValueError("joint allocations require stable identity")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("joint allocation confidence must be in [0, 1]")
        object.__setattr__(self, "plan_ids", tuple(sorted(set(self.plan_ids))))
        object.__setattr__(self, "route_ids", tuple(sorted(set(self.route_ids))))
        object.__setattr__(self, "bindings", tuple(sorted(self.bindings)))
        object.__setattr__(self, "resource_slack", tuple(sorted(self.resource_slack)))
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class PlanCompatibilityCertificate:
    certificate_id: str
    actor: PlayerIndex
    plan_ids: tuple[str, ...]
    route_ids: tuple[str, ...]
    allocation_id: str
    bindings: tuple[tuple[str, str], ...]
    authorities: tuple[TransitionAuthority, ...]
    resource_slack: tuple[tuple[str, int], ...]
    minimum_deadline_phase_slack: int
    categorical: bool
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.certificate_id or not self.allocation_id:
            raise ValueError("compatibility certificates require stable identity")
        if not self.categorical:
            raise ValueError("only categorical allocations may issue certificates")
        object.__setattr__(self, "plan_ids", tuple(sorted(set(self.plan_ids))))
        object.__setattr__(self, "route_ids", tuple(sorted(set(self.route_ids))))
        object.__setattr__(
            self,
            "authorities",
            tuple(sorted(set(self.authorities), key=lambda item: item.value)),
        )


@dataclass(frozen=True, kw_only=True)
class CandidatePlanImpact:
    candidate_id: str
    transition_id: str
    plans_preserved: tuple[str, ...]
    plans_disabled: tuple[str, ...]
    routes_lost: tuple[str, ...]
    resource_slack_delta: int | None
    deadline_slack_delta: int | None
    opportunity_costs: tuple[OpportunityCost, ...]
    conflicts: tuple[AllocationConflict, ...]
    categorical: bool
    confidence: float
    diagnostics: tuple[str, ...] = ()
    minimum_resource_slack_after: int | None = None
    minimum_deadline_slack_after: int | None = None

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.transition_id:
            raise ValueError("candidate plan impact requires stable identities")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("candidate plan impact confidence must be in [0, 1]")
        for name in ("plans_preserved", "plans_disabled", "routes_lost"):
            object.__setattr__(self, name, tuple(sorted(set(getattr(self, name)))))


@dataclass(frozen=True, kw_only=True)
class JointPlanGraph:
    actor: PlayerIndex
    horizon: SemanticDeadline
    pools: tuple[ResourcePool, ...]
    claims: tuple[ResourceClaim, ...]
    steps: tuple[PlanStep, ...]
    edges: tuple[PlanEdge, ...]
    routes: tuple[PlanRoute, ...]
    goals: tuple[PlanGoal, ...]
    obligations: tuple[Obligation, ...]
    allocations: tuple[JointAllocation, ...]
    compatibility_certificates: tuple[PlanCompatibilityCertificate, ...]
    mutually_exclusive_plan_pairs: tuple[tuple[str, str], ...]
    truncated: bool
    diagnostics: tuple[str, ...]
    fingerprint: str
    config: JointPlanGraphConfig = JointPlanGraphConfig()
    version: str = JOINT_PLAN_GRAPH_VERSION

    def __post_init__(self) -> None:
        if not self.fingerprint:
            raise ValueError("joint plan graph fingerprint is required")
        identifiers = {
            "pool": [item.resource_id for item in self.pools],
            "claim": [item.claim_id for item in self.claims],
            "step": [item.step_id for item in self.steps],
            "route": [item.route_id for item in self.routes],
            "goal": [item.goal_id for item in self.goals],
        }
        if any(len(values) != len(set(values)) for values in identifiers.values()):
            raise ValueError("joint plan graph identities must be unique")
        step_ids = set(identifiers["step"])
        if any(
            edge.before_step_id not in step_ids or edge.after_step_id not in step_ids
            for edge in self.edges
        ):
            raise ValueError("joint plan graph edge refers to an unknown step")
        _assert_acyclic(step_ids, self.edges)
        _assert_schedulable(self.steps, self.edges)

    @property
    def plans(self) -> tuple[Plan, ...]:
        return project_plans(self)

    def goal_for_plan(self, plan_id: str) -> PlanGoal | None:
        return next(
            (goal for goal in self.goals if goal.source_plan_id == plan_id),
            None,
        )


def _assert_acyclic(step_ids: set[str], edges: Sequence[PlanEdge]) -> None:
    successors: dict[str, list[str]] = {identifier: [] for identifier in step_ids}
    indegree = Counter({identifier: 0 for identifier in step_ids})
    for edge in edges:
        successors[edge.before_step_id].append(edge.after_step_id)
        indegree[edge.after_step_id] += 1
    ready = sorted(identifier for identifier, degree in indegree.items() if degree == 0)
    visited = 0
    while ready:
        current = ready.pop(0)
        visited += 1
        for successor in sorted(successors[current]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
                ready.sort()
    if visited != len(step_ids):
        raise ValueError("joint plan graph must be acyclic")


def _assert_schedulable(
    steps: Sequence[PlanStep],
    edges: Sequence[PlanEdge],
) -> None:
    """Reject DAGs whose ordered steps cannot meet their phase deadlines."""

    by_id = {step.step_id: step for step in steps}
    predecessors: dict[str, list[str]] = {
        step.step_id: [] for step in steps
    }
    successors: dict[str, list[str]] = {step.step_id: [] for step in steps}
    indegree = {step.step_id: 0 for step in steps}
    for edge in edges:
        predecessors[edge.after_step_id].append(edge.before_step_id)
        successors[edge.before_step_id].append(edge.after_step_id)
        indegree[edge.after_step_id] += 1
    ready = sorted(identifier for identifier, count in indegree.items() if count == 0)
    scheduled: dict[str, int] = {}
    while ready:
        identifier = ready.pop(0)
        step = by_id[identifier]
        phase = max(
            (
                step.earliest.rank,
                *(scheduled[item] for item in predecessors[identifier]),
            )
        )
        if phase > step.latest.rank:
            raise ValueError("joint plan graph ordering misses a step deadline")
        scheduled[identifier] = phase
        for successor in sorted(successors[identifier]):
            indegree[successor] -= 1
            if indegree[successor] == 0:
                ready.append(successor)
                ready.sort()


def _card_pool_id(
    actor: PlayerIndex,
    zone: Zone,
    card_id: int,
    serial: int | None,
    *,
    instance_index: int | None = None,
) -> str:
    identity = (
        f"instance:{instance_index}"
        if serial is not None and instance_index is not None
        else f"serial:{serial}"
        if serial is not None
        else "bucket"
    )
    return f"card:{int(actor)}:{zone.value}:{card_id}:{identity}"


def _window_pool_id(
    actor: PlayerIndex,
    window: ActionWindow,
    deadline: SemanticDeadline,
    target: CardReference | None = None,
) -> str:
    epoch = (
        "next_turn"
        if deadline == SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
        else "current_turn"
    )
    target_scope = (
        f":target:{target.card_id}:{target.serial}"
        if window == ActionWindow.EVOLUTION and target is not None
        else ""
    )
    return f"window:{int(actor)}:{epoch}:{window.value}{target_scope}"


def _visible_cards(parsed: ParsedObservation, actor: PlayerIndex) -> tuple[object, ...]:
    snapshot = parsed.snapshot
    if snapshot is None:
        return ()
    player = snapshot.player(actor)
    cards: list[object] = [*player.hand_cards, *player.discard, *player.prize_cards]
    if player.deck is not None:
        cards.extend(player.deck)
    for pokemon in (*player.active_slots, *player.visible_bench):
        if pokemon is None:
            continue
        cards.extend(pokemon.known_energy_cards)
        cards.extend(pokemon.known_tools)
        cards.extend(pokemon.known_evolution_stack)
    return tuple(card for card in cards if card is not None)


def _build_pools(
    parsed: ParsedObservation,
    *,
    actor: PlayerIndex,
    ledger: ResourceLedger,
) -> tuple[ResourcePool, ...]:
    pools: dict[str, ResourcePool] = {}
    visible_counts: Counter[tuple[Zone, int]] = Counter()
    physical_ordinals: Counter[tuple[Zone, int]] = Counter()
    for card in _visible_cards(parsed, actor):
        card_id = getattr(card, "card_id", None)
        zone = getattr(card, "zone", Zone.UNKNOWN)
        serial = getattr(card, "serial", None)
        if card_id is None:
            continue
        visible_counts[(zone, card_id)] += 1
        ordinal = physical_ordinals[(zone, card_id)]
        if serial is not None:
            physical_ordinals[(zone, card_id)] += 1
        identifier = _card_pool_id(
            actor,
            zone,
            card_id,
            serial,
            instance_index=ordinal if serial is not None else None,
        )
        # Serial-less visible cards are a fungible bucket rather than aliases.
        prior = pools.get(identifier)
        capacity = 1 + (prior.guaranteed_capacity if prior is not None else 0)
        pools[identifier] = ResourcePool(
            resource_id=identifier,
            kind=(
                ResourceKind.PHYSICAL_CARD
                if serial is not None
                else ResourceKind.CARD_BUCKET
            ),
            actor=actor,
            scope=f"card:{card_id}:{zone.value}",
            guaranteed_capacity=capacity,
            possible_capacity=capacity,
            reusable=False,
            available_from=SemanticTimepoint.CURRENT_PROMPT,
            expires_at=SemanticTimepoint.REST_OF_GAME,
            card_id=card_id,
            serial=serial,
            zone=zone,
            evidence=("actor_visible_card",),
        )

    for (owner, zone, card_id), count in ledger.card_counts.items():
        if owner != actor:
            continue
        visible_remainder = max(
            0,
            count.visible_now - visible_counts[(zone, card_id)],
        )
        guaranteed = max(0, visible_remainder + count.known_hidden - count.committed)
        possible = guaranteed + count.possible_hidden
        if possible == 0:
            continue
        identifier = _card_pool_id(actor, zone, card_id, None)
        prior = pools.get(identifier)
        if prior is not None:
            guaranteed += prior.guaranteed_capacity
            possible += prior.possible_capacity
        pools[identifier] = ResourcePool(
            resource_id=identifier,
            kind=ResourceKind.CARD_BUCKET,
            actor=actor,
            scope=f"card:{card_id}:{zone.value}",
            guaranteed_capacity=guaranteed,
            possible_capacity=possible,
            reusable=False,
            available_from=SemanticTimepoint.CURRENT_PROMPT,
            expires_at=SemanticTimepoint.REST_OF_GAME,
            card_id=card_id,
            zone=zone,
            confidence=count.confidence,
            evidence=tuple(item.code for item in count.evidence),
        )

    for window in ActionWindow:
        count = ledger.query(ActionWindowQuery(window=window, owner=actor))
        current_id = _window_pool_id(
            actor,
            window,
            SemanticDeadline.BEFORE_CURRENT_ATTACK,
        )
        pools[current_id] = ResourcePool(
            resource_id=current_id,
            kind=ResourceKind.ACTION_WINDOW,
            actor=actor,
            scope=f"current_turn:{window.value}",
            guaranteed_capacity=count.proven_available,
            possible_capacity=count.possibly_available,
            reusable=False,
            available_from=SemanticTimepoint.CURRENT_PROMPT,
            expires_at=(
                SemanticTimepoint.ATTACK_RESOLUTION
                if window != ActionWindow.ATTACK
                else SemanticTimepoint.END_CURRENT_TURN
            ),
            confidence=count.confidence,
            evidence=tuple(item.code for item in count.evidence),
        )
        next_id = _window_pool_id(
            actor,
            window,
            SemanticDeadline.BY_START_OF_OUR_NEXT_TURN,
        )
        pools[next_id] = ResourcePool(
            resource_id=next_id,
            kind=ResourceKind.ACTION_WINDOW,
            actor=actor,
            scope=f"next_turn:{window.value}",
            guaranteed_capacity=1,
            possible_capacity=1,
            reusable=False,
            available_from=SemanticTimepoint.OUR_NEXT_TURN,
            expires_at=SemanticTimepoint.OUR_NEXT_TURN,
            confidence=1.0,
            evidence=("turn_window_reset_rule",),
        )

    bench = ledger.query(ZoneCapacityQuery(zone=Zone.BENCH, owner=actor))
    pools[f"capacity:{int(actor)}:bench:current"] = ResourcePool(
        resource_id=f"capacity:{int(actor)}:bench:current",
        kind=ResourceKind.BENCH_SLOT,
        actor=actor,
        scope="current_board:bench",
        guaranteed_capacity=bench.proven_available,
        possible_capacity=bench.possibly_available,
        reusable=False,
        available_from=SemanticTimepoint.CURRENT_PROMPT,
        expires_at=SemanticTimepoint.REST_OF_GAME,
        confidence=bench.confidence,
        evidence=tuple(item.code for item in bench.evidence),
    )
    return tuple(sorted(pools.values(), key=lambda item: item.resource_id))


def _pool_satisfies_query(
    pool: ResourcePool,
    query: ResourceQuery,
    definitions: Mapping[int, CardDefinition],
) -> bool:
    if pool.actor != query.owner:
        return False
    if isinstance(query, ActionWindowQuery):
        return pool.resource_id.startswith(
            f"window:{int(query.owner)}:"
        ) and f":{query.window.value}" in pool.resource_id
    if isinstance(query, ZoneCapacityQuery):
        return pool.kind == ResourceKind.BENCH_SLOT and query.zone == Zone.BENCH
    if isinstance(query, BoardPresenceQuery):
        return False
    if pool.card_id is None or pool.zone is None:
        return False
    allowed = query.allowed_zones
    if pool.zone not in allowed and Zone.UNKNOWN not in allowed:
        return False
    if isinstance(query, CardSetQuery):
        return pool.card_id in query.card_ids
    if isinstance(query, EvolutionPathQuery):
        return pool.card_id in query.target_card_ids
    if isinstance(query, EnergyResourceQuery):
        if query.quantity_basis != QuantityBasis.PHYSICAL_CARDS:
            return False
        definition = definitions.get(pool.card_id)
        if definition is None or not definition.is_energy:
            return False
        return any(
            energy_type_satisfies(required, definition.energy_type) is True
            for required in query.energy_types
        )
    return False


def _step_kind(requirement: Requirement) -> PlanStepKind:
    if (
        requirement.use == RequirementUse.PRESENT
        and isinstance(requirement.resource_query, BoardPresenceQuery)
        and (
            requirement.reachability is None
            or requirement.reachability.status
            != ReachabilityStatus.AVAILABLE_NOW
        )
    ):
        return PlanStepKind.BENCH
    return {
        RequirementUse.PRESENT: PlanStepKind.CURRENT_FACT,
        RequirementUse.ACQUIRE_TO_HAND: PlanStepKind.ACQUIRE,
        RequirementUse.ATTACH_TO_POKEMON: PlanStepKind.ATTACH,
        RequirementUse.EVOLVE_POKEMON: PlanStepKind.EVOLVE,
        RequirementUse.MOVE_TO_ACTIVE: PlanStepKind.MOVE,
    }[requirement.use]


def _step_time(requirement: Requirement) -> tuple[SemanticTimepoint, SemanticTimepoint]:
    latest = _DEADLINE_TIMEPOINT[requirement.deadline]
    if requirement.deadline == SemanticDeadline.BY_START_OF_OUR_NEXT_TURN:
        return SemanticTimepoint.CURRENT_PROMPT, SemanticTimepoint.OUR_NEXT_TURN
    return SemanticTimepoint.CURRENT_PROMPT, latest


def _requirement_step_chain(
    requirement: Requirement,
    *,
    plan: Plan,
    pools: Sequence[ResourcePool],
    definitions: Mapping[int, CardDefinition],
    tutor: _TutorRouteSpec | None,
    route_choice: ReachabilityRoute | None = None,
    variant_key: str = "default",
    plan_identity: object | None = None,
) -> tuple[list[PlanStep], list[PlanEdge], list[ResourceClaim]]:
    reachability = requirement.reachability
    routes = (
        (route_choice,)
        if route_choice is not None
        else reachability.routes
        if reachability is not None
        else ()
    )
    kinds: list[PlanStepKind] = []
    query_zones = getattr(requirement.resource_query, "allowed_zones", frozenset())
    acquisition_route = any(
        route in {ReachabilityRoute.TUTOR_SELECTION, ReachabilityRoute.RECOVERY_SELECTION}
        for route in routes
    ) or bool(
        tutor is not None
        and Zone.DECK in query_zones
        and reachability is not None
        and reachability.status
        in {
            ReachabilityStatus.POSSIBLY_EXISTS,
            ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
            ReachabilityStatus.UNKNOWN,
        }
    )
    tutor_cost_route = (
        ReachabilityRoute.TUTOR_SELECTION in routes and tutor is not None
    )
    if tutor_cost_route and tutor.discard_quantity:
        kinds.append(PlanStepKind.PAY_COST)
    if acquisition_route and requirement.use not in {
        RequirementUse.PRESENT,
        RequirementUse.ACQUIRE_TO_HAND,
    }:
        kinds.append(PlanStepKind.ACQUIRE)
    kinds.append(_step_kind(requirement))
    kinds = list(dict.fromkeys(kinds))

    provider_ids = {
        dependency.provider_id
        for dependency in (reachability.route_dependencies if reachability else ())
        if route_choice is None or dependency.route == route_choice
    }
    route_zone = {
        ReachabilityRoute.TUTOR_SELECTION: Zone.DECK,
        ReachabilityRoute.RECOVERY_SELECTION: Zone.DISCARD,
    }.get(route_choice)
    acceptable = tuple(
        pool.resource_id
        for pool in pools
        if (
            pool.resource_id in provider_ids
            or _pool_satisfies_query(pool, requirement.resource_query, definitions)
            and (route_zone is None or pool.zone == route_zone)
        )
    )
    steps: list[PlanStep] = []
    claims: list[ResourceClaim] = []
    edges: list[PlanEdge] = []
    previous: str | None = None
    plan_identity = plan_identity or _plan_identity(plan)
    requirement_identity = _requirement_identity(requirement)
    requirement_key = _stable_id(
        "requirement-semantic",
        requirement_identity,
    )
    for ordinal, kind in enumerate(kinds):
        step_id = _stable_id(
            "plan-step",
            {
                "plan": plan_identity,
                "requirement": requirement_identity,
                "kind": kind.value,
                "ordinal": ordinal,
                "route": route_choice.value if route_choice is not None else None,
                "variant": variant_key,
            },
        )
        step_claims: list[str] = []
        if kind == PlanStepKind.PAY_COST and tutor_cost_route:
            hand_pools = tuple(
                pool.resource_id
                for pool in pools
                if pool.kind
                in {ResourceKind.PHYSICAL_CARD, ResourceKind.CARD_BUCKET}
                and pool.zone == Zone.HAND
                and pool.card_id not in tutor.source_card_ids
            )
            if hand_pools:
                payment = ResourceClaim(
                    claim_id=_stable_id(
                        "claim",
                        {"step": step_id, "cost": "discard"},
                    ),
                    step_id=step_id,
                    acceptable_pool_ids=hand_pools,
                    quantity=tutor.discard_quantity,
                    consumption=Consumption.CONSUMED,
                    deadline=requirement.deadline,
                    scope="tutor_discard_payment",
                    confidence=tutor.confidence,
                    evidence=("tutor_template_discard_cost",),
                )
                claims.append(payment)
                step_claims.append(payment.claim_id)
        if kind == PlanStepKind.ACQUIRE and tutor_cost_route:
            source_pools = tuple(
                pool.resource_id
                for pool in pools
                if pool.zone == Zone.HAND
                and pool.card_id in tutor.source_card_ids
            )
            if source_pools:
                source_claim = ResourceClaim(
                    claim_id=_stable_id(
                        "claim",
                        {"step": step_id, "cost": "tutor_source"},
                    ),
                    step_id=step_id,
                    acceptable_pool_ids=source_pools,
                    quantity=1,
                    consumption=Consumption.CONSUMED,
                    deadline=requirement.deadline,
                    scope="tutor_source_use",
                    confidence=tutor.confidence,
                    evidence=("tutor_template_source",),
                )
                claims.append(source_claim)
                step_claims.append(source_claim.claim_id)
            if tutor.consumes_supporter:
                supporter_pool = _window_pool_id(
                    plan.actor,
                    ActionWindow.SUPPORTER,
                    requirement.deadline,
                )
                supporter_claim = ResourceClaim(
                    claim_id=_stable_id(
                        "claim",
                        {"step": step_id, "window": "supporter"},
                    ),
                    step_id=step_id,
                    acceptable_pool_ids=(supporter_pool,),
                    quantity=1,
                    consumption=Consumption.CONSUMED,
                    deadline=requirement.deadline,
                    scope="action_window:supporter",
                    confidence=tutor.confidence,
                    evidence=("tutor_supporter_window",),
                )
                claims.append(supporter_claim)
                step_claims.append(supporter_claim.claim_id)
        if kind != PlanStepKind.ACQUIRE or len(kinds) == 1:
            if requirement.quantity and acceptable:
                claim = ResourceClaim(
                    claim_id=_stable_id(
                        "claim",
                        {"step": step_id, "requirement": requirement_identity},
                    ),
                    step_id=step_id,
                    acceptable_pool_ids=acceptable,
                    quantity=requirement.quantity,
                    consumption=requirement.reusable_or_consumed,
                    deadline=requirement.deadline,
                    scope=requirement.location_or_state_constraint,
                    confidence=requirement.confidence,
                    evidence=("requirement_resource_claim",),
                )
                claims.append(claim)
                step_claims.append(claim.claim_id)
        window = {
            PlanStepKind.ATTACH: ActionWindow.ATTACHMENT,
            PlanStepKind.EVOLVE: ActionWindow.EVOLUTION,
            PlanStepKind.MOVE: (
                ActionWindow.RETREAT
                if route_choice != ReachabilityRoute.SWITCH_SELECTION
                else None
            ),
        }.get(kind)
        if window is not None:
            window_pool = _window_pool_id(
                plan.actor,
                window,
                requirement.deadline,
                requirement.target,
            )
            # Evolution pools are target-scoped views of the shared window.
            if window == ActionWindow.EVOLUTION and window_pool not in {
                pool.resource_id for pool in pools
            }:
                window_pool = _window_pool_id(
                    plan.actor,
                    window,
                    requirement.deadline,
                )
            window_claim = ResourceClaim(
                claim_id=_stable_id("claim", {"step": step_id, "window": window.value}),
                step_id=step_id,
                acceptable_pool_ids=(window_pool,),
                quantity=1,
                consumption=Consumption.CONSUMED,
                deadline=requirement.deadline,
                scope=f"action_window:{window.value}",
                confidence=requirement.confidence,
                evidence=("requirement_action_window_claim",),
            )
            claims.append(window_claim)
            step_claims.append(window_claim.claim_id)
        if kind == PlanStepKind.BENCH:
            bench_pool = f"capacity:{int(plan.actor)}:bench:current"
            bench_claim = ResourceClaim(
                claim_id=_stable_id("claim", {"step": step_id, "capacity": "bench"}),
                step_id=step_id,
                acceptable_pool_ids=(bench_pool,),
                quantity=1,
                consumption=Consumption.CONSUMED,
                deadline=requirement.deadline,
                scope="zone_capacity:bench",
                confidence=requirement.confidence,
                evidence=("bench_slot_claim",),
            )
            claims.append(bench_claim)
            step_claims.append(bench_claim.claim_id)
        earliest, latest = _step_time(requirement)
        status = reachability.status if reachability is not None else ReachabilityStatus.UNKNOWN
        completed = status == ReachabilityStatus.AVAILABLE_NOW
        categorical = bool(reachability is not None and reachability.is_categorical)
        authority = (
            TransitionAuthority.CABT_LEGAL
            if categorical and not completed
            else TransitionAuthority.INTRINSIC_RULE
            if categorical
            else TransitionAuthority.UNKNOWN
        )
        step = PlanStep(
            step_id=step_id,
            kind=kind,
            actor=plan.actor,
            target=requirement.target,
            deadline=requirement.deadline,
            earliest=earliest,
            latest=latest,
            claim_ids=tuple(step_claims),
            inputs=(requirement_key,),
            outputs=(
                f"step_complete:{kind.value}:{requirement_key}",
            ),
            authority=authority,
            completed=completed,
            confidence=(reachability.confidence if reachability is not None else 0.0),
            evidence=(
                *(reachability.evidence if reachability is not None else ()),
                requirement_key,
            ),
        )
        steps.append(step)
        if previous is not None:
            edges.append(
                PlanEdge(
                    edge_id=_stable_id("plan-edge", {"before": previous, "after": step_id}),
                    before_step_id=previous,
                    after_step_id=step_id,
                    relation=PlanEdgeRelation.BEFORE,
                    evidence=("requirement_transition_chain",),
                )
            )
        previous = step_id
    return steps, edges, claims


def _terminal_step(
    plan: Plan,
    transition_surface: TransitionSurface | None,
    *,
    variant_key: str = "default",
    plan_identity: object | None = None,
) -> PlanStep:
    plan_identity = plan_identity or _plan_identity(plan)
    kind = (
        PlanStepKind.ATTACK
        if plan.kind
        in {PlanKind.WIN_NOW, PlanKind.TAKE_PRIZES, PlanKind.ATTACK_THIS_TURN}
        else PlanStepKind.SURVIVE
        if plan.kind == PlanKind.SURVIVE_OPPONENT_REPLY
        else PlanStepKind.CURRENT_FACT
    )
    latest = _DEADLINE_TIMEPOINT[plan.deadline]
    completed = (
        plan.status == PlanStatus.SATISFIED
        and kind != PlanStepKind.ATTACK
    )
    matching_bindings = ()
    if kind == PlanStepKind.ATTACK and transition_surface is not None:
        attack_codes = {
            target for target in plan.target_entities if target.startswith("attack:")
        }
        matching_bindings = tuple(
            binding
            for binding in transition_surface.option_bindings
            if binding.action_kind == ActionKind.ATTACK
            and (
                not attack_codes
                or any(
                    any(
                        target == code.replace("attack_id:", "attack:")
                        or target.startswith(
                            code.replace("attack_id:", "attack:") + ":"
                        )
                        for target in attack_codes
                    )
                    for code in binding.semantic_codes
                    if code.startswith("attack_id:")
                )
            )
        )
    cabt_legal = len(matching_bindings) == 1
    return PlanStep(
        step_id=_stable_id(
            "plan-step",
            {
                "plan": plan_identity,
                "terminal": kind.value,
                "variant": variant_key,
            },
        ),
        kind=kind,
        actor=plan.actor,
        target=None,
        deadline=plan.deadline,
        earliest=SemanticTimepoint.CURRENT_PROMPT,
        latest=latest,
        claim_ids=(),
        inputs=tuple(f"requirement:{item.requirement_id}" for item in plan.requirements),
        outputs=(_stable_id("goal-ready", plan_identity),),
        transition_ids=(),
        template_ids=tuple(
            template_id
            for binding in matching_bindings
            for template_id in binding.template_ids
        ),
        authority=(
            TransitionAuthority.CABT_LEGAL
            if cabt_legal
            else TransitionAuthority.INTRINSIC_RULE
            if completed
            else TransitionAuthority.UNKNOWN
        ),
        completed=completed,
        confidence=min(
            (
                plan.confidence,
                *(binding.confidence for binding in matching_bindings),
            )
        ),
        evidence=plan.evidence,
    )


def _attach_terminal_window_claim(
    plan: Plan,
    terminal: PlanStep,
) -> tuple[PlanStep, ResourceClaim | None]:
    window = ActionWindow.ATTACK if terminal.kind == PlanStepKind.ATTACK else None
    if window is None:
        return terminal, None
    claim = ResourceClaim(
        claim_id=_stable_id("claim", {"step": terminal.step_id, "window": window.value}),
        step_id=terminal.step_id,
        acceptable_pool_ids=(
            _window_pool_id(plan.actor, window, plan.deadline),
        ),
        quantity=1,
        consumption=Consumption.CONSUMED,
        deadline=plan.deadline,
        scope="action_window:attack",
        confidence=plan.confidence,
        evidence=("terminal_attack_window",),
    )
    return (
        replace(
            terminal,
            claim_ids=(*terminal.claim_ids, claim.claim_id),
        ),
        claim,
    )


def _graph_payload(
    actor: PlayerIndex,
    pools: Sequence[ResourcePool],
    claims: Sequence[ResourceClaim],
    steps: Sequence[PlanStep],
    edges: Sequence[PlanEdge],
    routes: Sequence[PlanRoute],
    goals: Sequence[PlanGoal],
    truncated: bool,
    config: JointPlanGraphConfig,
) -> object:
    def normalize_token(value: str) -> str:
        value = re.sub(r"serial:(?:None|-?\d+)", "serial:*", value)
        value = re.sub(r"serial=(?:None|-?\d+)", "serial=*", value)
        return re.sub(
            r"(target|source):(\d+):(?:None|-?\d+)",
            r"\1:\2:*",
            value,
        )

    def reference_payload(reference: CardReference | None) -> object:
        if reference is None:
            return None
        return {
            "card_id": reference.card_id,
            "player_index": reference.player_index,
        }

    def pool_payload(pool: ResourcePool) -> object:
        return {
            "kind": pool.kind.value,
            "actor": int(pool.actor),
            "scope": normalize_token(pool.scope),
            "guaranteed": pool.guaranteed_capacity,
            "possible": pool.possible_capacity,
            "reusable": pool.reusable,
            "available_from": pool.available_from.value,
            "expires_at": pool.expires_at.value,
            "card_id": pool.card_id,
            "zone": pool.zone.value if pool.zone is not None else None,
            "confidence": pool.confidence,
            "evidence": pool.evidence,
        }

    pools_by_id = {pool.resource_id: pool for pool in pools}

    def claim_payload(claim: ResourceClaim) -> object:
        return {
            "providers": tuple(
                sorted(
                    (
                        pool_payload(pools_by_id[identifier])
                        for identifier in claim.acceptable_pool_ids
                        if identifier in pools_by_id
                    ),
                    key=repr,
                )
            ),
            "unresolved_provider_count": sum(
                identifier not in pools_by_id
                for identifier in claim.acceptable_pool_ids
            ),
            "quantity": claim.quantity,
            "consumption": claim.consumption.value,
            "deadline": claim.deadline.value,
            "scope": normalize_token(claim.scope),
            "confidence": claim.confidence,
            "evidence": claim.evidence,
        }

    claims_by_id = {claim.claim_id: claim for claim in claims}

    def step_payload(step: PlanStep) -> object:
        return {
            "kind": step.kind.value,
            "actor": int(step.actor),
            "target": reference_payload(step.target),
            "deadline": step.deadline.value,
            "earliest": step.earliest.value,
            "latest": step.latest.value,
            "claims": tuple(
                claim_payload(claims_by_id[identifier])
                for identifier in step.claim_ids
                if identifier in claims_by_id
            ),
            "template_ids": step.template_ids,
            "authority": step.authority.value,
            "completed": step.completed,
            "confidence": step.confidence,
            "evidence": tuple(
                item
                for item in step.evidence
                if not item.startswith("requirement:")
            ),
        }

    steps_by_id = {step.step_id: step for step in steps}

    def requirement_payload(requirement: Requirement) -> object:
        reachability = requirement.reachability
        return {
            "query": _canonical(requirement.resource_query),
            "quantity": requirement.quantity,
            "constraint": normalize_token(
                requirement.location_or_state_constraint
            ),
            "deadline": requirement.deadline.value,
            "consumption": requirement.reusable_or_consumed.value,
            "use": requirement.use.value,
            "target": reference_payload(requirement.target),
            "confidence": requirement.confidence,
            "reachability": (
                None
                if reachability is None
                else {
                    "status": reachability.status.value,
                    "deadline": reachability.deadline.value,
                    "required": reachability.required_quantity,
                    "guaranteed": reachability.guaranteed_quantity,
                    "possible": reachability.possible_quantity,
                    "routes": tuple(route.value for route in reachability.routes),
                    "dependencies": tuple(
                        (
                            dependency.route.value,
                            dependency.guaranteed_quantity,
                            dependency.possible_quantity,
                            dependency.source_zone.value
                            if dependency.source_zone is not None
                            else None,
                        )
                        for dependency in reachability.route_dependencies
                    ),
                    "confidence": reachability.confidence,
                    "probability": reachability.probability,
                }
            ),
        }

    edges_by_route = {
        route.route_id: tuple(
            edge
            for edge in edges
            if edge.before_step_id in route.step_ids
            and edge.after_step_id in route.step_ids
        )
        for route in routes
    }

    def route_payload(route: PlanRoute) -> object:
        positions = {
            step_id: index for index, step_id in enumerate(route.step_ids)
        }
        return {
            "steps": tuple(
                step_payload(steps_by_id[identifier])
                for identifier in route.step_ids
            ),
            "edges": tuple(
                sorted(
                    (
                        positions[edge.before_step_id],
                        positions[edge.after_step_id],
                        edge.relation.value,
                    )
                    for edge in edges_by_route[route.route_id]
                )
            ),
            "terminal_position": positions[route.terminal_step_id],
            "requirements": tuple(
                requirement_payload(requirement)
                for requirement in route.requirements
            ),
            "status": route.status.value,
            "critical_path_length": route.critical_path_length,
            "semantic_actions_remaining": route.semantic_actions_remaining,
            "resource_slack": route.resource_slack,
            "deadline_phase_slack": route.deadline_phase_slack,
            "categorical": route.categorical,
            "confidence": route.confidence,
            "evidence": tuple(
                normalize_token(item) for item in route.evidence
            ),
            "deadline_probability": _canonical(
                route.deadline_probability
            ),
        }

    routes_by_id = {route.route_id: route for route in routes}
    return {
        "version": JOINT_PLAN_GRAPH_VERSION,
        "actor": int(actor),
        "horizon": config.horizon.value,
        "pools": tuple(sorted((pool_payload(pool) for pool in pools), key=repr)),
        "goals": tuple(
            {
                "kind": goal.kind.value,
                "actor": int(goal.actor),
                "targets": tuple(
                    normalize_token(item) for item in goal.target_entities
                ),
                "predicate": goal.goal_predicate,
                "deadline": goal.deadline.value,
                "routes": tuple(
                    route_payload(routes_by_id[identifier])
                    for identifier in goal.route_ids
                ),
                "expected_prizes": goal.expected_prizes,
                "failure_consequence": goal.failure_consequence,
                "confidence": goal.confidence,
                "evidence": goal.evidence,
                "status": goal.status.value,
                "alternative_groups": goal.alternative_groups,
                "deadline_probability": _canonical(
                    goal.deadline_probability
                ),
            }
            for goal in goals
        ),
        "truncated": truncated,
    }


def _route_categorical(
    plan: Plan,
    requirements: Sequence[Requirement],
    steps: Sequence[PlanStep],
) -> bool:
    if plan.confidence != 1.0 or plan.status == PlanStatus.UNKNOWN:
        return False
    return all(
        requirement.confidence == 1.0
        and (
            requirement.reachability is None
            or requirement.reachability.is_categorical
        )
        for requirement in requirements
    ) and all(step.categorical for step in steps)


def _tutor_route_spec(
    deck_profile: DeckProfile | None,
    definitions: Mapping[int, CardDefinition],
) -> _TutorRouteSpec | None:
    if deck_profile is None:
        return None
    templates = tuple(
        template
        for template in deck_profile.action_templates
        if MechanicRole.TUTOR.value in template.role_tags
    )
    if not templates:
        return None
    source_ids = frozenset(
        template.source_card_id
        for template in templates
        if template.source_card_id is not None
    )
    supporter = any(
        definitions.get(card_id) is not None
        and definitions[card_id].is_supporter
        for card_id in source_ids
    )
    discard = 1 if any(
        MechanicRole.DISCARD_COST.value in template.role_tags
        or any(cost.code == "move_cards" for cost in template.resource_costs)
        for template in templates
    ) else 0
    return _TutorRouteSpec(
        source_card_ids=source_ids,
        consumes_supporter=supporter,
        discard_quantity=discard,
        confidence=min(template.confidence for template in templates),
    )


def build_joint_plan_graph(
    parsed: ParsedObservation,
    *,
    plans: tuple[Plan, ...],
    obligations: tuple[Obligation, ...],
    ledger: ResourceLedger,
    actor: PlayerIndex,
    definitions: Mapping[int, CardDefinition],
    deck_profile: DeckProfile | None = None,
    transition_surface: TransitionSurface | None = None,
    config: JointPlanGraphConfig | None = None,
) -> JointPlanGraph:
    """Compile actor plans into one bounded graph and allocation frontier."""

    settings = config or JointPlanGraphConfig()
    actor_plans = tuple(plan for plan in plans if plan.actor == actor)
    pools = list(_build_pools(parsed, actor=actor, ledger=ledger))
    if transition_surface is not None:
        ability_sources = {
            (reference.card_id, reference.serial)
            for binding in transition_surface.option_bindings
            if binding.action_kind == ActionKind.ABILITY
            for reference in binding.source_entities
            if reference.card_id is not None
        }
        pools.extend(
            ResourcePool(
                resource_id=(
                    f"source-use:{int(actor)}:current_turn:ability:"
                    f"{card_id}:serial:{serial}"
                ),
                kind=ResourceKind.SOURCE_USE,
                actor=actor,
                scope=f"current_turn:ability:source:{card_id}:{serial}",
                guaranteed_capacity=1,
                possible_capacity=1,
                reusable=False,
                available_from=SemanticTimepoint.CURRENT_PROMPT,
                expires_at=SemanticTimepoint.ATTACK_RESOLUTION,
                card_id=card_id,
                serial=serial,
                confidence=1.0,
                evidence=("cabt_exact_ability_source",),
            )
            for card_id, serial in sorted(
                ability_sources,
                key=lambda item: (item[0], item[1] is None, item[1] or -1),
            )
        )
    tutor = _tutor_route_spec(deck_profile, definitions)
    base_evolution_pools = {
        pool.scope: pool
        for pool in pools
        if pool.kind == ResourceKind.ACTION_WINDOW
        and pool.scope.endswith(f":{ActionWindow.EVOLUTION.value}")
    }
    for plan in actor_plans:
        for requirement in plan.requirements:
            if (
                requirement.use != RequirementUse.EVOLVE_POKEMON
                or requirement.target is None
            ):
                continue
            identifier = _window_pool_id(
                actor,
                ActionWindow.EVOLUTION,
                requirement.deadline,
                requirement.target,
            )
            if any(pool.resource_id == identifier for pool in pools):
                continue
            epoch = (
                "next_turn"
                if requirement.deadline
                == SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                else "current_turn"
            )
            base = base_evolution_pools.get(
                f"{epoch}:{ActionWindow.EVOLUTION.value}"
            )
            if base is not None:
                pools.append(
                    replace(
                        base,
                        resource_id=identifier,
                        scope=(
                            f"{base.scope}:target:"
                            f"{requirement.target.card_id}:"
                            f"{requirement.target.serial}"
                        ),
                        guaranteed_capacity=min(1, base.guaranteed_capacity),
                        possible_capacity=min(1, base.possible_capacity),
                        evidence=(
                            *base.evidence,
                            "target_scoped_evolution_window",
                        ),
                    )
                )
    claims: list[ResourceClaim] = []
    steps: list[PlanStep] = []
    edges: list[PlanEdge] = []
    routes: list[PlanRoute] = []
    goals: list[PlanGoal] = []
    diagnostics: list[str] = []
    truncated = False

    plan_identity_counts: Counter[str] = Counter()
    for plan in actor_plans:
        base_plan_identity = _plan_identity(plan)
        identity_key = json.dumps(
            _canonical(base_plan_identity),
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        occurrence = plan_identity_counts[identity_key]
        plan_identity_counts[identity_key] += 1
        plan_identity = {
            "semantic": base_plan_identity,
            "occurrence": occurrence,
        }
        goal_id = _stable_id(
            "plan-goal",
            {
                "plan": plan_identity,
                "kind": plan.kind.value,
                "target": tuple(
                    _normalize_serial_token(item)
                    for item in plan.target_entities
                ),
                "deadline": plan.deadline.value,
            },
        )
        requirements_by_id = {
            requirement.requirement_id: requirement
            for requirement in plan.requirements
        }
        alternative_ids = {
            requirement_id
            for group in plan.alternative_groups
            for requirement_id in group
        }
        mandatory = tuple(
            requirement
            for requirement in plan.requirements
            if requirement.requirement_id not in alternative_ids
        )
        selected_requirement_sets = tuple(
            (
                *mandatory,
                *chosen,
            )
            for chosen in itertools.product(
                *(
                    tuple(requirements_by_id[requirement_id] for requirement_id in group)
                    for group in plan.alternative_groups
                )
            )
        ) if plan.alternative_groups else (mandatory,)
        variants: list[
            tuple[tuple[Requirement, ...], tuple[ReachabilityRoute | None, ...]]
        ] = []
        variant_bound_exhausted = False
        for selected_requirements in selected_requirement_sets:
            route_options = tuple(
                tuple(dict.fromkeys(requirement.reachability.routes))
                if requirement.reachability is not None
                and requirement.reachability.routes
                else (None,)
                for requirement in selected_requirements
            )
            for route_choices in itertools.product(*route_options):
                if len(variants) >= settings.max_routes_per_goal:
                    variant_bound_exhausted = True
                    break
                variants.append((selected_requirements, route_choices))
            if variant_bound_exhausted:
                break
        if variant_bound_exhausted:
            truncated = True
            diagnostics.append(f"route_bound_exhausted:{plan.plan_id}")
        plan_route_ids: list[str] = []
        for variant_index, (selected_requirements, variant) in enumerate(variants):
            variant_key = _stable_id(
                "route-variant",
                {
                    "plan": plan_identity,
                    "index": variant_index,
                    "routes": tuple(
                        route.value if route is not None else "symbolic"
                        for route in variant
                    ),
                    "requirements": tuple(
                        _requirement_identity(requirement)
                        for requirement in selected_requirements
                    ),
                },
            )
            route_steps: list[PlanStep] = []
            route_edges: list[PlanEdge] = []
            route_claims: list[ResourceClaim] = []
            requirement_tails: list[str] = []
            for requirement, route_choice in zip(
                selected_requirements,
                variant,
                strict=True,
            ):
                built_steps, built_edges, built_claims = (
                    _requirement_step_chain(
                        requirement,
                        plan=plan,
                        pools=pools,
                        definitions=definitions,
                        tutor=tutor,
                        route_choice=route_choice,
                        variant_key=variant_key,
                        plan_identity=plan_identity,
                    )
                )
                route_steps.extend(built_steps)
                route_edges.extend(built_edges)
                route_claims.extend(built_claims)
                if built_steps:
                    requirement_tails.append(built_steps[-1].step_id)

            terminal, terminal_claim = _attach_terminal_window_claim(
                plan,
                _terminal_step(
                    plan,
                    transition_surface,
                    variant_key=variant_key,
                    plan_identity=plan_identity,
                ),
            )
            route_steps.append(terminal)
            if terminal_claim is not None:
                route_claims.append(terminal_claim)
            for tail in requirement_tails:
                route_edges.append(
                    PlanEdge(
                        edge_id=_stable_id(
                            "plan-edge",
                            {"before": tail, "after": terminal.step_id},
                        ),
                        before_step_id=tail,
                        after_step_id=terminal.step_id,
                        relation=PlanEdgeRelation.REQUIRES,
                        evidence=("goal_requires_requirement",),
                    )
                )
            route_id = _stable_id(
                "plan-route",
                {
                    "goal": goal_id,
                    "variant": variant_key,
                    "steps": tuple(step.step_id for step in route_steps),
                },
            )
            deadline_slack = min(
                (
                    _DEADLINE_TIMEPOINT[step.deadline].rank - step.latest.rank
                    for step in route_steps
                ),
                default=None,
            )
            actions_remaining = sum(not step.completed for step in route_steps)
            routes.append(
                PlanRoute(
                    route_id=route_id,
                    goal_id=goal_id,
                    source_plan_id=plan.plan_id,
                    step_ids=tuple(step.step_id for step in route_steps),
                    terminal_step_id=terminal.step_id,
                    requirements=selected_requirements,
                    status=plan.status,
                    critical_path_length=actions_remaining,
                    semantic_actions_remaining=actions_remaining,
                    resource_slack=None,
                    deadline_phase_slack=deadline_slack,
                    categorical=_route_categorical(
                        plan,
                        selected_requirements,
                        route_steps,
                    ),
                    confidence=min(
                        (
                            plan.confidence,
                            *(step.confidence for step in route_steps),
                        )
                    ),
                    evidence=(
                        *plan.evidence,
                        *(
                            f"route_choice:{route.value}"
                            for route in variant
                            if route is not None
                        ),
                    ),
                    deadline_probability=plan.deadline_probability,
                )
            )
            plan_route_ids.append(route_id)
            steps.extend(route_steps)
            edges.extend(route_edges)
            claims.extend(route_claims)
        goals.append(
            PlanGoal(
                goal_id=goal_id,
                source_plan_id=plan.plan_id,
                kind=plan.kind,
                actor=plan.actor,
                target_entities=plan.target_entities,
                goal_predicate=plan.goal_predicate,
                deadline=plan.deadline,
                route_ids=tuple(plan_route_ids),
                expected_prizes=plan.expected_prizes,
                failure_consequence=plan.failure_consequence,
                confidence=plan.confidence,
                evidence=plan.evidence,
                status=plan.status,
                alternative_groups=plan.alternative_groups,
                deadline_probability=plan.deadline_probability,
            )
        )

    # Current semantic templates add inspectable source-use and Supporter
    # claims to acquisition steps.  Opaque quantities stay uncertain.
    if deck_profile is not None:
        tutor_templates = tuple(
            template
            for template in deck_profile.action_templates
            if MechanicRole.TUTOR.value in template.role_tags
        )
        if tutor_templates and any(step.kind == PlanStepKind.ACQUIRE for step in steps):
            diagnostics.append("symbolic_tutor_templates_available")
    if transition_surface is not None and transition_surface.diagnostics:
        diagnostics.extend(
            f"transition_surface:{item}" for item in transition_surface.diagnostics
        )

    preliminary = JointPlanGraph(
        actor=actor,
        horizon=settings.horizon,
        pools=tuple(pools),
        claims=tuple(claims),
        steps=tuple(steps),
        edges=tuple(edges),
        routes=tuple(routes),
        goals=tuple(goals),
        obligations=tuple(
            obligation
            for obligation in obligations
            if any(goal.source_plan_id == obligation.plan_id for goal in goals)
        ),
        allocations=(),
        compatibility_certificates=(),
        mutually_exclusive_plan_pairs=(),
        truncated=truncated,
        diagnostics=tuple(diagnostics),
        fingerprint=_stable_id(
            "joint-plan-graph",
            _graph_payload(
                actor,
                pools,
                claims,
                steps,
                edges,
                routes,
                goals,
                truncated,
                settings,
            ),
        ),
        config=settings,
    )
    allocations, pairs, allocator_truncated = build_allocation_frontier(preliminary)
    if allocator_truncated:
        truncated = True
        diagnostics.append("joint_allocator_bound_exhausted")
        allocations = tuple(
            replace(
                allocation,
                status=AllocationStatus.UNKNOWN,
                exhaustive=False,
                confidence=min(allocation.confidence, 0.5),
                evidence=(*allocation.evidence, "allocator_truncated"),
            )
            for allocation in allocations
        )
        pairs = ()
    certificates = tuple(
        certificate
        for allocation in allocations
        if (certificate := create_compatibility_certificate(preliminary, allocation))
        is not None
    )
    return JointPlanGraph(
        actor=actor,
        horizon=settings.horizon,
        pools=tuple(pools),
        claims=tuple(claims),
        steps=tuple(steps),
        edges=tuple(edges),
        routes=tuple(routes),
        goals=tuple(goals),
        obligations=preliminary.obligations,
        allocations=allocations,
        compatibility_certificates=certificates,
        mutually_exclusive_plan_pairs=pairs,
        truncated=truncated,
        diagnostics=tuple(dict.fromkeys(diagnostics)),
        fingerprint=_stable_id(
            "joint-plan-graph",
            _graph_payload(
                actor,
                pools,
                claims,
                steps,
                edges,
                routes,
                goals,
                truncated,
                settings,
            ),
        ),
        config=settings,
    )


def project_plans(graph: JointPlanGraph) -> tuple[Plan, ...]:
    """Project graph goals/routes onto the compatibility ``Plan`` API."""

    routes = {route.route_id: route for route in graph.routes}
    projected: list[Plan] = []
    for goal in graph.goals:
        goal_routes = tuple(routes[route_id] for route_id in goal.route_ids)
        requirements = tuple(
            dict.fromkeys(
                requirement
                for route in goal_routes
                for requirement in route.requirements
            )
        )
        projected.append(
            Plan(
                plan_id=goal.source_plan_id,
                kind=goal.kind,
                actor=goal.actor,
                target_entities=goal.target_entities,
                goal_predicate=goal.goal_predicate,
                deadline=goal.deadline,
                requirements=requirements,
                alternative_groups=goal.alternative_groups,
                expected_prizes=goal.expected_prizes,
                failure_consequence=goal.failure_consequence,
                confidence=goal.confidence,
                evidence=goal.evidence,
                status=goal.status,
                deadline_probability=goal.deadline_probability,
            )
        )
    return tuple(projected)


def project_obligations(
    graph: JointPlanGraph,
    ledger: ResourceLedger,
) -> tuple[Obligation, ...]:
    return build_obligations(project_plans(graph), ledger)


def _claims_for_routes(
    graph: JointPlanGraph,
    route_ids: Iterable[str],
) -> tuple[ResourceClaim, ...]:
    accepted_route_ids = frozenset(route_ids)
    step_ids = {
        step_id
        for route in graph.routes
        if route.route_id in accepted_route_ids
        for step_id in route.step_ids
    }
    claim_ids = {
        claim_id
        for step in graph.steps
        if step.step_id in step_ids
        for claim_id in step.claim_ids
    }
    return tuple(claim for claim in graph.claims if claim.claim_id in claim_ids)


def _allocate_routes(
    graph: JointPlanGraph,
    routes: tuple[PlanRoute, ...],
    *,
    external_claims: tuple[ResourceClaim, ...] = (),
    satisfied_claim_ids: frozenset[str] = frozenset(),
    state_counter: list[int] | None = None,
) -> JointAllocation:
    counter = state_counter if state_counter is not None else [0]
    pools = {pool.resource_id: pool for pool in graph.pools}
    claims = (
        *external_claims,
        *(
            claim
            for claim in _claims_for_routes(
                graph,
                (route.route_id for route in routes),
            )
            if claim.claim_id not in satisfied_claim_ids
        ),
    )
    remaining_guaranteed = {
        identifier: pool.guaranteed_capacity for identifier, pool in pools.items()
    }
    remaining_possible = {
        identifier: pool.possible_capacity for identifier, pool in pools.items()
    }
    bindings: list[tuple[str, str]] = []
    used_possible = False
    unknown = False
    failed_claim: ResourceClaim | None = None

    ordered_claims = tuple(
        sorted(
            claims,
            key=lambda claim: (
                len(claim.acceptable_pool_ids),
                -claim.quantity,
                claim.claim_id,
            ),
        )
    )

    def assign(index: int) -> bool:
        nonlocal used_possible, unknown, failed_claim
        counter[0] += 1
        if counter[0] > graph.config.max_allocator_states:
            unknown = True
            return False
        if index == len(ordered_claims):
            return True
        claim = ordered_claims[index]
        if claim.quantity == 0:
            return assign(index + 1)
        acceptable = [
            pools[identifier]
            for identifier in claim.acceptable_pool_ids
            if identifier in pools
        ]
        if not acceptable:
            unknown = True
            failed_claim = claim
            return False
        needed = claim.quantity
        choices: list[tuple[ResourcePool, bool]] = []
        for pool in acceptable:
            reusable = claim.consumption == Consumption.REUSABLE or pool.reusable
            units = 1 if reusable else remaining_possible[pool.resource_id]
            guaranteed_units = (
                int(pool.guaranteed_capacity > 0)
                if reusable
                else remaining_guaranteed[pool.resource_id]
            )
            choices.extend(
                (pool, unit >= guaranteed_units)
                for unit in range(units)
            )
        choices.sort(
            key=lambda item: (
                item[1],
                not item[0].exact,
                item[0].resource_id,
            )
        )

        selected: list[tuple[ResourcePool, bool]] = []

        def choose(start: int, quantity: int) -> bool:
            nonlocal used_possible, unknown, failed_claim
            if quantity == 0:
                prior_possible = used_possible
                for pool, possible_only in selected:
                    bindings.append((claim.claim_id, pool.resource_id))
                    if claim.consumption != Consumption.REUSABLE and not pool.reusable:
                        remaining_possible[pool.resource_id] -= 1
                        if not possible_only:
                            remaining_guaranteed[pool.resource_id] -= 1
                    used_possible = used_possible or possible_only or not pool.exact
                if assign(index + 1):
                    return True
                for pool, possible_only in reversed(selected):
                    bindings.pop()
                    if claim.consumption != Consumption.REUSABLE and not pool.reusable:
                        remaining_possible[pool.resource_id] += 1
                        if not possible_only:
                            remaining_guaranteed[pool.resource_id] += 1
                used_possible = prior_possible
                return False
            for position in range(start, len(choices)):
                pool, possible_only = choices[position]
                selected.append((pool, possible_only))
                if choose(position + 1, quantity - 1):
                    return True
                selected.pop()
            return False

        if choose(0, needed):
            return True
        failed_claim = claim
        if any(not pool.exact for pool in acceptable) or claim.confidence < 1.0:
            unknown = True
        return False

    success = assign(0)
    plan_ids = tuple(sorted(route.source_plan_id for route in routes))
    route_ids = tuple(sorted(route.route_id for route in routes))
    if success:
        status = (
            AllocationStatus.UNKNOWN
            if unknown or graph.truncated
            else AllocationStatus.POSSIBLE
            if used_possible or any(not route.categorical for route in routes)
            else AllocationStatus.EXACT
        )
        slack = tuple(
            sorted(
                (
                    identifier,
                    remaining_guaranteed[identifier],
                )
                for identifier in {resource_id for _, resource_id in bindings}
            )
        )
        minimum = min((value for _, value in slack), default=None)
        deadline = min(
            (
                route.deadline_phase_slack
                for route in routes
                if route.deadline_phase_slack is not None
            ),
            default=None,
        )
        conflicts: tuple[AllocationConflict, ...] = ()
    else:
        categorical_failure = bool(
            not unknown
            and not graph.truncated
            and failed_claim is not None
            and all(
                pools[identifier].exact
                for identifier in failed_claim.acceptable_pool_ids
                if identifier in pools
            )
        )
        status = (
            AllocationStatus.INCOMPATIBLE
            if categorical_failure
            else AllocationStatus.UNKNOWN
        )
        resources = (
            failed_claim.acceptable_pool_ids if failed_claim is not None else ()
        )
        claim_ids = (failed_claim.claim_id,) if failed_claim is not None else ()
        conflict = AllocationConflict(
            conflict_id=_stable_id(
                "allocation-conflict",
                {"plans": plan_ids, "routes": route_ids, "claims": claim_ids},
            ),
            plan_ids=plan_ids,
            route_ids=route_ids,
            claim_ids=claim_ids,
            resource_ids=resources,
            code=(
                "exact_resource_capacity_exhausted"
                if categorical_failure
                else "resource_assignment_unresolved"
            ),
            categorical=categorical_failure,
            evidence=("shared_resource_allocator",),
        )
        conflicts = (conflict,)
        slack = ()
        minimum = None
        deadline = None
    payload = {
        "graph": graph.fingerprint,
        "routes": route_ids,
        "status": status.value,
        "bindings": tuple(
            sorted(
                (
                    claim_id,
                    _normalize_serial_token(resource_id),
                )
                for claim_id, resource_id in bindings
            )
        ),
    }
    return JointAllocation(
        allocation_id=_stable_id("joint-allocation", payload),
        plan_ids=plan_ids,
        route_ids=route_ids,
        status=status,
        bindings=tuple(bindings),
        resource_slack=slack,
        minimum_resource_slack=minimum,
        minimum_deadline_phase_slack=deadline,
        conflicts=conflicts,
        exhaustive=counter[0] <= graph.config.max_allocator_states and not graph.truncated,
        confidence=(
            1.0
            if status in {AllocationStatus.EXACT, AllocationStatus.INCOMPATIBLE}
            else min((route.confidence for route in routes), default=0.0)
        ),
        evidence=("shared_resource_allocator",),
    )


def allocate_joint_plans(
    graph: JointPlanGraph,
    plan_ids: Iterable[str],
    *,
    external_claims: tuple[ResourceClaim, ...] = (),
    satisfied_claim_ids: frozenset[str] = frozenset(),
) -> tuple[JointAllocation, ...]:
    requested = tuple(sorted(set(plan_ids)))
    goals = tuple(
        goal for goal in graph.goals if goal.source_plan_id in requested
    )
    if len(goals) != len(requested):
        missing = set(requested).difference(goal.source_plan_id for goal in goals)
        raise ValueError("unknown joint-plan IDs: " + ", ".join(sorted(missing)))
    routes_by_id = {route.route_id: route for route in graph.routes}
    route_groups = tuple(
        tuple(routes_by_id[route_id] for route_id in goal.route_ids)
        for goal in goals
    )
    counter = [0]
    results: list[JointAllocation] = []
    expected_selections = 1
    for group in route_groups:
        expected_selections *= len(group)
    for selection in itertools.product(*route_groups):
        results.append(
            _allocate_routes(
                graph,
                tuple(selection),
                external_claims=external_claims,
                satisfied_claim_ids=satisfied_claim_ids,
                state_counter=counter,
            )
        )
        if (
            counter[0] > graph.config.max_allocator_states
            or len(results) >= graph.config.max_allocations
        ):
            break
    if len(results) < expected_selections:
        results = [
            replace(
                item,
                status=AllocationStatus.UNKNOWN,
                exhaustive=False,
                confidence=min(item.confidence, 0.5),
                evidence=(*item.evidence, "allocation_bound_exhausted"),
            )
            for item in results
        ]
    return tuple(
        sorted(
            results,
            key=lambda item: (
                {
                    AllocationStatus.EXACT: 0,
                    AllocationStatus.POSSIBLE: 1,
                    AllocationStatus.UNKNOWN: 2,
                    AllocationStatus.INCOMPATIBLE: 3,
                }[item.status],
                -(item.minimum_resource_slack or 0),
                item.allocation_id,
            ),
        )
    )


def build_allocation_frontier(
    graph: JointPlanGraph,
) -> tuple[tuple[JointAllocation, ...], tuple[tuple[str, str], ...], bool]:
    allocations: list[JointAllocation] = []
    pairs: list[tuple[str, str]] = []
    truncated = False
    plan_ids = tuple(goal.source_plan_id for goal in graph.goals)
    # Single-plan allocations establish each route's own feasibility.
    for plan_id in plan_ids:
        allocations.extend(allocate_joint_plans(graph, (plan_id,)))
    for size in range(2, len(plan_ids) + 1):
        for requested in itertools.combinations(plan_ids, size):
            joint = allocate_joint_plans(graph, requested)
            allocations.extend(joint)
            if size == 2 and joint and all(
                item.status == AllocationStatus.INCOMPATIBLE
                for item in joint
            ):
                pairs.append(tuple(sorted(requested)))
            if any(not item.exhaustive for item in joint):
                truncated = True
            if len(allocations) >= graph.config.max_allocations:
                truncated = True
                break
        if truncated:
            break
    unique = {allocation.allocation_id: allocation for allocation in allocations}
    candidates = tuple(sorted(unique.values(), key=lambda item: item.allocation_id))

    def dominates(first: JointAllocation, second: JointAllocation) -> bool:
        if (
            first.plan_ids != second.plan_ids
            or first.status
            not in {AllocationStatus.EXACT, AllocationStatus.POSSIBLE}
            or second.status
            not in {AllocationStatus.EXACT, AllocationStatus.POSSIBLE}
        ):
            return False
        status_rank = {AllocationStatus.EXACT: 1, AllocationStatus.POSSIBLE: 0}
        first_axes = (
            status_rank[first.status],
            first.minimum_resource_slack
            if first.minimum_resource_slack is not None
            else -1,
            first.minimum_deadline_phase_slack
            if first.minimum_deadline_phase_slack is not None
            else -1,
        )
        second_axes = (
            status_rank[second.status],
            second.minimum_resource_slack
            if second.minimum_resource_slack is not None
            else -1,
            second.minimum_deadline_phase_slack
            if second.minimum_deadline_phase_slack is not None
            else -1,
        )
        return all(
            left >= right
            for left, right in zip(first_axes, second_axes, strict=True)
        ) and any(
            left > right
            for left, right in zip(first_axes, second_axes, strict=True)
        )

    frontier = tuple(
        candidate
        for candidate in candidates
        if not any(
            other is not candidate and dominates(other, candidate)
            for other in candidates
        )
    )
    selected = frontier[: graph.config.max_allocations]
    if len(frontier) > graph.config.max_allocations:
        truncated = True
    return selected, tuple(sorted(set(pairs))), truncated


def create_compatibility_certificate(
    graph: JointPlanGraph,
    allocation: JointAllocation,
) -> PlanCompatibilityCertificate | None:
    if (
        allocation.status != AllocationStatus.EXACT
        or not allocation.exhaustive
        or graph.truncated
        or allocation.minimum_deadline_phase_slack is None
    ):
        return None
    routes = tuple(
        route for route in graph.routes if route.route_id in allocation.route_ids
    )
    if len(routes) != len(allocation.route_ids) or not all(
        route.categorical for route in routes
    ):
        return None
    step_ids = {step_id for route in routes for step_id in route.step_ids}
    authorities = tuple(
        step.authority for step in graph.steps if step.step_id in step_ids
    )
    payload = {
        "graph": graph.fingerprint,
        "allocation": allocation.allocation_id,
        "plans": allocation.plan_ids,
        "routes": allocation.route_ids,
        "bindings": allocation.bindings,
    }
    return PlanCompatibilityCertificate(
        certificate_id=_stable_id("plan-compatibility", payload),
        actor=graph.actor,
        plan_ids=allocation.plan_ids,
        route_ids=allocation.route_ids,
        allocation_id=allocation.allocation_id,
        bindings=allocation.bindings,
        authorities=authorities,
        resource_slack=allocation.resource_slack,
        minimum_deadline_phase_slack=allocation.minimum_deadline_phase_slack,
        categorical=True,
        evidence=(
            "exact_shared_resource_allocation",
            "compatibility_only_not_goal_achievement",
        ),
    )


def _candidate_claims(
    graph: JointPlanGraph,
    transition: BoundStrategicTransition,
) -> tuple[ResourceClaim, ...]:
    pools = {pool.resource_id: pool for pool in graph.pools}
    claims: list[ResourceClaim] = []
    source_pool_ids = tuple(
        identifier
        for reference in transition.source_entities
        if reference.card_id is not None
        for identifier, pool in pools.items()
        if pool.card_id == reference.card_id
        and (reference.serial is None or pool.serial == reference.serial)
    )
    if source_pool_ids and set(transition.action_kinds).intersection(
        {
            ActionKind.PLAY_CARD,
            ActionKind.ATTACH,
            ActionKind.EVOLVE,
            ActionKind.PAY_COST,
            ActionKind.SELECT_RESOURCE,
        }
    ):
        claim_id = _stable_id("candidate-claim", {"transition": transition.transition_id, "source": source_pool_ids})
        claims.append(
            ResourceClaim(
                claim_id=claim_id,
                step_id=f"candidate:{transition.candidate_id}",
                acceptable_pool_ids=source_pool_ids,
                quantity=max(1, len(transition.source_entities)),
                consumption=Consumption.CONSUMED,
                deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
                scope="candidate_source_consumption",
                confidence=transition.confidence,
                evidence=("bound_transition_source",),
            )
        )
    for window in transition.window_footprint.consumed:
        source_scoped = tuple(
            pool.resource_id
            for pool in graph.pools
            if window == ActionWindow.ABILITY
            and pool.kind == ResourceKind.SOURCE_USE
            and any(
                pool.card_id == reference.card_id
                and (reference.serial is None or pool.serial == reference.serial)
                for reference in transition.source_entities
            )
        )
        identifiers = source_scoped or (
            _window_pool_id(
                graph.actor,
                window,
                SemanticDeadline.BY_END_OF_CURRENT_TURN,
            ),
        )
        claim_id = _stable_id("candidate-claim", {"transition": transition.transition_id, "window": window.value})
        claims.append(
            ResourceClaim(
                claim_id=claim_id,
                step_id=f"candidate:{transition.candidate_id}",
                acceptable_pool_ids=identifiers,
                quantity=1,
                consumption=Consumption.CONSUMED,
                deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
                scope=f"candidate_window:{window.value}",
                confidence=transition.confidence,
                evidence=transition.window_footprint.evidence,
            )
        )
    consumed_windows = set(transition.window_footprint.consumed)
    for window in transition.window_footprint.closed:
        if window in consumed_windows:
            continue
        matching_pools = tuple(
            pool
            for pool in graph.pools
            if pool.kind == ResourceKind.ACTION_WINDOW
            and pool.scope.startswith("current_turn:")
            and pool.scope.split(":", 2)[1] == window.value
            and pool.possible_capacity > 0
        )
        for pool in matching_pools:
            claims.append(
                ResourceClaim(
                    claim_id=_stable_id(
                        "candidate-claim",
                        {
                            "transition": transition.transition_id,
                            "closed_window": pool.resource_id,
                        },
                    ),
                    step_id=f"candidate:{transition.candidate_id}",
                    acceptable_pool_ids=(pool.resource_id,),
                    quantity=pool.possible_capacity,
                    consumption=Consumption.CONSUMED,
                    deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
                    scope=f"candidate_closed_window:{window.value}",
                    confidence=transition.confidence,
                    evidence=transition.window_footprint.evidence,
                )
            )
    if ActionKind.BENCH in set(transition.action_kinds):
        identifier = f"capacity:{int(graph.actor)}:bench:current"
        claims.append(
            ResourceClaim(
                claim_id=_stable_id(
                    "candidate-claim",
                    {"transition": transition.transition_id, "capacity": "bench"},
                ),
                step_id=f"candidate:{transition.candidate_id}",
                acceptable_pool_ids=(identifier,),
                quantity=1,
                consumption=Consumption.CONSUMED,
                deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
                scope="candidate_capacity:bench",
                confidence=transition.confidence,
                evidence=("bound_transition_bench_slot",),
            )
        )
    return tuple(claims)


def _candidate_satisfied_claim_ids(
    graph: JointPlanGraph,
    transition: BoundStrategicTransition,
    candidate_claims: tuple[ResourceClaim, ...],
) -> frozenset[str]:
    step_kinds: set[PlanStepKind] = set()
    action_kinds = set(transition.action_kinds)
    if ActionKind.ATTACH in action_kinds:
        step_kinds.add(PlanStepKind.ATTACH)
    if ActionKind.EVOLVE in action_kinds:
        step_kinds.add(PlanStepKind.EVOLVE)
    if ActionKind.RETREAT in action_kinds or (
        ActionKind.SELECT_TARGET in action_kinds
        and {"context:SWITCH", "context:TO_ACTIVE"}
        & set(transition.semantic_codes)
    ):
        step_kinds.add(PlanStepKind.MOVE)
    if ActionKind.ATTACK in action_kinds:
        step_kinds.add(PlanStepKind.ATTACK)
    if ActionKind.SELECT_RESOURCE in action_kinds and {
        "context:TO_HAND",
        "context:TO_HAND_ENERGY",
    }.intersection(transition.semantic_codes):
        step_kinds.add(PlanStepKind.ACQUIRE)
    if ActionKind.PAY_COST in action_kinds:
        step_kinds.add(PlanStepKind.PAY_COST)
    if ActionKind.BENCH in action_kinds:
        step_kinds.add(PlanStepKind.BENCH)
    if not step_kinds:
        return frozenset()
    graph_claims = {claim.claim_id: claim for claim in graph.claims}
    satisfied: set[str] = set()
    for step in graph.steps:
        if step.kind not in step_kinds:
            continue
        for claim_id in step.claim_ids:
            graph_claim = graph_claims.get(claim_id)
            if graph_claim is None:
                continue
            graph_pools = set(graph_claim.acceptable_pool_ids)
            if any(
                graph_pools.intersection(candidate_claim.acceptable_pool_ids)
                and candidate_claim.quantity >= graph_claim.quantity
                for candidate_claim in candidate_claims
            ):
                satisfied.add(claim_id)
    return frozenset(satisfied)


def analyze_candidate_plan_impact(
    graph: JointPlanGraph,
    transition: BoundStrategicTransition,
) -> CandidatePlanImpact:
    external = _candidate_claims(graph, transition)
    satisfied_claim_ids = _candidate_satisfied_claim_ids(
        graph,
        transition,
        external,
    )
    preserved: list[str] = []
    disabled: list[str] = []
    lost_routes: list[str] = []
    costs: list[OpportunityCost] = []
    conflicts: list[AllocationConflict] = []
    categorical = True
    base_slack: list[int] = []
    after_slack: list[int] = []
    base_deadline: list[int] = []
    after_deadline: list[int] = []
    direct_slack_reduction = 0
    pool_by_id = {pool.resource_id: pool for pool in graph.pools}
    externally_consumed = Counter(
        resource_id
        for claim in external
        if claim.consumption == Consumption.CONSUMED
        for resource_id in claim.acceptable_pool_ids
    )
    graph_claims = {claim.claim_id: claim for claim in graph.claims}
    candidate_acquires_to_hand = bool(
        ActionKind.SELECT_RESOURCE in set(transition.action_kinds)
        and {
            "context:TO_HAND",
            "context:TO_HAND_ENERGY",
        }.intersection(transition.semantic_codes)
    )
    obligations_by_plan: dict[str, list[Obligation]] = {}
    for obligation in graph.obligations:
        obligations_by_plan.setdefault(obligation.plan_id, []).append(obligation)

    for goal in graph.goals:
        goal_routes = tuple(
            route for route in graph.routes if route.route_id in goal.route_ids
        )
        goal_step_ids = {
            step_id for route in goal_routes for step_id in route.step_ids
        }
        acquisition_progress = candidate_acquires_to_hand and any(
            step.step_id in goal_step_ids and step.kind == PlanStepKind.ACQUIRE
            for step in graph.steps
        )
        direct_claim_conflicts: list[AllocationConflict] = []
        direct_resources: set[str] = set()
        for claim in graph_claims.values():
            if (
                claim.step_id not in goal_step_ids
                or claim.consumption != Consumption.CONSUMED
                or claim.claim_id in satisfied_claim_ids
                or acquisition_progress
            ):
                continue
            guaranteed_before = sum(
                pool_by_id[resource_id].guaranteed_capacity
                for resource_id in claim.acceptable_pool_ids
                if resource_id in pool_by_id
            )
            removed = sum(
                externally_consumed[resource_id]
                for resource_id in claim.acceptable_pool_ids
            )
            if (
                guaranteed_before < claim.quantity
                or guaranteed_before - removed >= claim.quantity
            ):
                continue
            overlap = tuple(
                sorted(
                    resource_id
                    for resource_id in claim.acceptable_pool_ids
                    if externally_consumed[resource_id]
                )
            )
            if not overlap:
                continue
            direct_resources.update(overlap)
            direct_slack_reduction += 1
            direct_claim_conflicts.append(
                AllocationConflict(
                    conflict_id=_stable_id(
                        "allocation-conflict",
                        {
                            "candidate": transition.transition_id,
                            "plan": goal.source_plan_id,
                            "claim": claim.claim_id,
                            "resources": overlap,
                        },
                    ),
                    plan_ids=(goal.source_plan_id,),
                    route_ids=goal.route_ids,
                    claim_ids=(claim.claim_id,),
                    resource_ids=overlap,
                    code="guaranteed_resource_slack_reduced",
                    categorical=False,
                    evidence=("candidate_precommit_shared_allocator",),
                )
            )
        baseline = allocate_joint_plans(graph, (goal.source_plan_id,))
        after = allocate_joint_plans(
            graph,
            (goal.source_plan_id,),
            external_claims=external,
            satisfied_claim_ids=satisfied_claim_ids,
        )
        baseline_viable = tuple(
            item for item in baseline if item.status != AllocationStatus.INCOMPATIBLE
        )
        after_viable = tuple(
            item for item in after if item.status != AllocationStatus.INCOMPATIBLE
        )
        if baseline_viable and not after_viable and after and all(
            item.status == AllocationStatus.INCOMPATIBLE for item in after
        ):
            disabled.append(goal.source_plan_id)
        elif after_viable:
            preserved.append(goal.source_plan_id)
        categorical = categorical and all(
            item.status in {AllocationStatus.EXACT, AllocationStatus.INCOMPATIBLE}
            for item in (*baseline, *after)
        )
        baseline_routes = {
            route_id for item in baseline_viable for route_id in item.route_ids
        }
        after_routes = {route_id for item in after_viable for route_id in item.route_ids}
        lost = tuple(sorted(baseline_routes - after_routes))
        lost_routes.extend(lost)
        conflicts.extend(
            conflict for item in after for conflict in item.conflicts
        )
        conflicts.extend(direct_claim_conflicts)
        if lost:
            obligations = obligations_by_plan.get(goal.source_plan_id, ())
            costs.append(
                OpportunityCost(
                    plan_id=goal.source_plan_id,
                    lost_route_ids=lost,
                    remaining_route_ids=tuple(sorted(after_routes)),
                    conflicting_resource_ids=tuple(
                        sorted(
                            {
                                resource
                                for item in after
                                for conflict in item.conflicts
                                for resource in conflict.resource_ids
                            }
                        )
                    ),
                    obligation_ids=tuple(item.obligation_id for item in obligations),
                    urgency=max((item.urgency for item in obligations), default=0.5),
                    confidence=min(
                        (transition.confidence, *(item.confidence for item in after)),
                        default=transition.confidence,
                    ),
                )
            )
        elif direct_resources:
            obligations = obligations_by_plan.get(goal.source_plan_id, ())
            costs.append(
                OpportunityCost(
                    plan_id=goal.source_plan_id,
                    lost_route_ids=(),
                    remaining_route_ids=goal.route_ids,
                    conflicting_resource_ids=tuple(sorted(direct_resources)),
                    obligation_ids=tuple(
                        item.obligation_id for item in obligations
                    ),
                    urgency=max(
                        (item.urgency for item in obligations),
                        default=0.5,
                    ),
                    confidence=min(transition.confidence, 0.75),
                )
            )
        base_slack.extend(
            item.minimum_resource_slack
            for item in baseline_viable
            if item.minimum_resource_slack is not None
        )
        after_slack.extend(
            item.minimum_resource_slack
            for item in after_viable
            if item.minimum_resource_slack is not None
        )
        base_deadline.extend(
            item.minimum_deadline_phase_slack
            for item in baseline_viable
            if item.minimum_deadline_phase_slack is not None
        )
        after_deadline.extend(
            item.minimum_deadline_phase_slack
            for item in after_viable
            if item.minimum_deadline_phase_slack is not None
        )
    return CandidatePlanImpact(
        candidate_id=transition.candidate_id,
        transition_id=transition.transition_id,
        plans_preserved=tuple(preserved),
        plans_disabled=tuple(disabled),
        routes_lost=tuple(lost_routes),
        resource_slack_delta=(
            min(
                min(after_slack) - min(base_slack),
                -direct_slack_reduction,
            )
            if base_slack and after_slack and direct_slack_reduction
            else min(after_slack) - min(base_slack)
            if base_slack and after_slack
            else -direct_slack_reduction
            if direct_slack_reduction
            else None
        ),
        deadline_slack_delta=(
            min(after_deadline) - min(base_deadline)
            if base_deadline and after_deadline
            else None
        ),
        opportunity_costs=tuple(costs),
        conflicts=tuple(
            {item.conflict_id: item for item in conflicts}.values()
        ),
        categorical=categorical and not graph.truncated,
        confidence=min(
            (transition.confidence, *(item.confidence for item in costs)),
            default=transition.confidence,
        ),
        diagnostics=(
            ("joint_graph_truncated",) if graph.truncated else ()
        ),
        minimum_resource_slack_after=(
            min(after_slack) if after_slack else None
        ),
        minimum_deadline_slack_after=(
            min(after_deadline) if after_deadline else None
        ),
    )


def find_compatibility_certificate(
    graph: JointPlanGraph,
    *kinds: PlanKind,
) -> PlanCompatibilityCertificate | None:
    required = Counter(kinds)
    goals_by_plan = {goal.source_plan_id: goal for goal in graph.goals}
    for certificate in graph.compatibility_certificates:
        present = Counter(
            goals_by_plan[plan_id].kind
            for plan_id in certificate.plan_ids
            if plan_id in goals_by_plan
        )
        if all(present[kind] >= count for kind, count in required.items()):
            return certificate
    return None


__all__ = [
    "JOINT_PLAN_GRAPH_VERSION",
    "AllocationConflict",
    "AllocationStatus",
    "CandidatePlanImpact",
    "JointAllocation",
    "JointPlanGraph",
    "JointPlanGraphConfig",
    "OpportunityCost",
    "PlanCompatibilityCertificate",
    "PlanEdge",
    "PlanEdgeRelation",
    "PlanGoal",
    "PlanRoute",
    "PlanStep",
    "PlanStepKind",
    "ResourceClaim",
    "ResourceKind",
    "ResourcePool",
    "allocate_joint_plans",
    "analyze_candidate_plan_impact",
    "build_allocation_frontier",
    "build_joint_plan_graph",
    "create_compatibility_certificate",
    "find_compatibility_certificate",
    "project_obligations",
    "project_plans",
    "relative_turn_point_for_timepoint",
]
