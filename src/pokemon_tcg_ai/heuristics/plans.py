"""Inspectable attack, survival, and Prize-route plans.

Plans describe strategic requirements; they do not execute card text or
predict successor observations.  CABT search remains responsible for testing
whether a concrete line really achieves a plan.
"""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import re
from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass, replace
from enum import Enum

from ..models import (
    CardDefinition,
    CardDefinitionIndex,
    CardReference,
    EnergyType,
    PlayerIndex,
    PokemonStage,
    WirePlayerIndex,
    Zone,
)
from ..observation import ParsedObservation
from .contracts import DeckProfile, MechanicRole
from .deck_probability import (
    ControlledDeckBelief,
    DeadlineProbabilityEstimate,
    DrawRequirement,
    probability_by_deadline,
)
from .facts import AttackerRoute, attacker_routes, board_survival_facts
from .knowledge import (
    ActionWindow,
    ActionWindowQuery,
    BoardPresenceQuery,
    CardSetQuery,
    EnergyResourceQuery,
    EvolutionPathQuery,
    MechanicRoleQuery,
    PrizeTarget,
    QuantityBasis,
    ResourceLedger,
    ResourceQuery,
    ZoneCapacityQuery,
    energy_type_satisfies,
)
from .transitions import (
    ActionKind,
    TargetBindingStatus,
    TransitionSurface,
    build_transition_surface,
)


PLANNER_VERSION = "strategic-plans.v7"


class PlanKind(str, Enum):
    WIN_NOW = "win_now"
    TAKE_PRIZES = "take_prizes"
    ATTACK_THIS_TURN = "attack_this_turn"
    PREPARE_NEXT_ATTACKER = "prepare_next_attacker"
    PRESERVE_ATTACKER = "preserve_attacker"
    SACRIFICE_ATTACKER = "sacrifice_attacker"
    SURVIVE_OPPONENT_REPLY = "survive_opponent_reply"
    ESCAPE_LOCK = "escape_lock"
    DENY_OPPONENT_ATTACK = "deny_opponent_attack"
    AVOID_DECK_OUT = "avoid_deck_out"
    RESOURCE_EXHAUSTION = "resource_exhaustion"


class SemanticDeadline(str, Enum):
    NOW = "now"
    BEFORE_CURRENT_ATTACK = "before_current_attack"
    BY_END_OF_CURRENT_TURN = "by_end_of_current_turn"
    BEFORE_OPPONENT_ATTACK = "before_opponent_attack"
    BY_START_OF_OUR_NEXT_TURN = "by_start_of_our_next_turn"
    BEFORE_PLAN_TERMINAL = "before_plan_terminal"


class RelativeTurnActor(str, Enum):
    """Actor-relative owner of a projected turn."""

    ACTOR = "actor"
    OPPONENT = "opponent"


class RelativeTurnPhase(str, Enum):
    START = "start"
    MAIN = "main"
    BEFORE_ATTACK = "before_attack"
    ATTACK = "attack"
    END = "end"
    CHECKUP = "checkup"


_RELATIVE_PHASE_RANK = {
    RelativeTurnPhase.START: 0,
    RelativeTurnPhase.MAIN: 1,
    RelativeTurnPhase.BEFORE_ATTACK: 2,
    RelativeTurnPhase.ATTACK: 3,
    RelativeTurnPhase.END: 4,
    RelativeTurnPhase.CHECKUP: 5,
}


@dataclass(frozen=True, kw_only=True)
class RelativeTurnPoint:
    """One actor-relative point across the five-ply control horizon.

    ``turn_offset`` counts turns for the named relative actor: the controlled
    actor's current turn and the opponent's first reply both use offset zero.
    Consequently the chronological order is actor/0, opponent/0, actor/1,
    opponent/1, actor/2.
    """

    actor: RelativeTurnActor
    turn_offset: int
    phase: RelativeTurnPhase

    def __post_init__(self) -> None:
        if (
            isinstance(self.turn_offset, bool)
            or not isinstance(self.turn_offset, int)
            or self.turn_offset < 0
        ):
            raise ValueError("relative turn offsets must be non-negative integers")

    @property
    def rank(self) -> int:
        turn_rank = self.turn_offset * 2 + (
            1 if self.actor == RelativeTurnActor.OPPONENT else 0
        )
        return turn_rank * len(RelativeTurnPhase) + _RELATIVE_PHASE_RANK[
            self.phase
        ]

    @classmethod
    def actor_turn(
        cls,
        turn_offset: int,
        phase: RelativeTurnPhase,
    ) -> RelativeTurnPoint:
        return cls(
            actor=RelativeTurnActor.ACTOR,
            turn_offset=turn_offset,
            phase=phase,
        )

    @classmethod
    def opponent_reply(
        cls,
        reply_number: int,
        phase: RelativeTurnPhase,
    ) -> RelativeTurnPoint:
        if isinstance(reply_number, bool) or reply_number < 1:
            raise ValueError("opponent reply numbers start at one")
        return cls(
            actor=RelativeTurnActor.OPPONENT,
            turn_offset=reply_number - 1,
            phase=phase,
        )


_DEADLINE_TURN_POINT = {
    SemanticDeadline.NOW: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.MAIN,
    ),
    SemanticDeadline.BEFORE_CURRENT_ATTACK: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.BEFORE_ATTACK,
    ),
    SemanticDeadline.BY_END_OF_CURRENT_TURN: RelativeTurnPoint.actor_turn(
        0,
        RelativeTurnPhase.END,
    ),
    SemanticDeadline.BEFORE_OPPONENT_ATTACK: RelativeTurnPoint.opponent_reply(
        1,
        RelativeTurnPhase.BEFORE_ATTACK,
    ),
    SemanticDeadline.BY_START_OF_OUR_NEXT_TURN: RelativeTurnPoint.actor_turn(
        1,
        RelativeTurnPhase.START,
    ),
    SemanticDeadline.BEFORE_PLAN_TERMINAL: RelativeTurnPoint.actor_turn(
        2,
        RelativeTurnPhase.END,
    ),
}


def relative_turn_point_for_deadline(
    deadline: SemanticDeadline,
) -> RelativeTurnPoint:
    return _DEADLINE_TURN_POINT[SemanticDeadline(deadline)]


class Consumption(str, Enum):
    REUSABLE = "reusable"
    CONSUMED = "consumed"


class PlanStatus(str, Enum):
    FEASIBLE = "feasible"
    SATISFIED = "satisfied"
    AT_RISK = "at_risk"
    IMPOSSIBLE = "impossible"
    UNKNOWN = "unknown"


class ObligationStatus(str, Enum):
    SATISFIED = "satisfied"
    MISSING = "missing"
    AT_RISK = "at_risk"
    IMPOSSIBLE = "impossible"
    UNKNOWN = "unknown"


class RequirementUse(str, Enum):
    """The state transition a resource must support.

    A zone count alone cannot prove most strategic requirements.  In
    particular, owning an Energy card is different from being able to attach
    it to one specific Pokémon before an attack.
    """

    PRESENT = "present"
    ACQUIRE_TO_HAND = "acquire_to_hand"
    ATTACH_TO_POKEMON = "attach_to_pokemon"
    EVOLVE_POKEMON = "evolve_pokemon"
    MOVE_TO_ACTIVE = "move_to_active"


class ReachabilityStatus(str, Enum):
    AVAILABLE_NOW = "available_now"
    GUARANTEED_BY_DEADLINE = "guaranteed_by_deadline"
    PROBABILISTIC_BY_DEADLINE = "probabilistic_by_deadline"
    POSSIBLY_EXISTS = "possibly_exists"
    EXISTS_WITHOUT_ROUTE = "exists_without_route"
    UNREACHABLE_BY_DEADLINE = "unreachable_by_deadline"
    UNKNOWN = "unknown"


# Selection must choose one alternative even when all proofs are incomplete;
# an unknown route is therefore preferable to a resource proven to exist with
# no usable route.  Goal-transition proof is stricter: UNKNOWN remains
# incomparable and can never become categorical merely through a numeric
# rank.  The two helpers below make that intentional distinction explicit.
_REACHABILITY_SELECTION_ORDER = (
    ReachabilityStatus.UNREACHABLE_BY_DEADLINE,
    ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
    ReachabilityStatus.UNKNOWN,
    ReachabilityStatus.POSSIBLY_EXISTS,
    ReachabilityStatus.PROBABILISTIC_BY_DEADLINE,
    ReachabilityStatus.GUARANTEED_BY_DEADLINE,
    ReachabilityStatus.AVAILABLE_NOW,
)


def reachability_selection_strength(status: ReachabilityStatus) -> int:
    """Rank alternatives while retaining UNKNOWN's possible-route option."""

    return _REACHABILITY_SELECTION_ORDER.index(ReachabilityStatus(status))


def goal_transition_reachability_strength(
    status: ReachabilityStatus,
) -> int | None:
    """Rank supported goal evidence; keep UNKNOWN explicitly incomparable."""

    normalized = ReachabilityStatus(status)
    if normalized == ReachabilityStatus.UNKNOWN:
        return None
    selection_rank = reachability_selection_strength(normalized)
    return selection_rank - int(
        selection_rank
        > reachability_selection_strength(ReachabilityStatus.UNKNOWN)
    )


class ReachabilityRoute(str, Enum):
    CURRENT_STATE = "current_state"
    RAW_DRAW = "raw_draw"
    MANUAL_ATTACHMENT = "manual_attachment"
    TUTOR_SELECTION = "tutor_selection"
    RECOVERY_SELECTION = "recovery_selection"
    EVOLUTION_OPTION = "evolution_option"
    RETREAT_OPTION = "retreat_option"
    SWITCH_SELECTION = "switch_selection"


@dataclass(frozen=True, kw_only=True)
class ReachabilityDependency:
    """An exact physical resource used by one supported route.

    Entries in one reachability result are independent contributions: summing
    the quantities of surviving entries is therefore conservative.  When
    multiple legal cards are alternatives behind a one-card CABT selection,
    only the deterministic witness used by this proof is recorded.
    """

    provider_id: str
    route: ReachabilityRoute
    guaranteed_quantity: int
    possible_quantity: int
    source_zone: Zone | None = None

    def __post_init__(self) -> None:
        if not self.provider_id:
            raise ValueError("reachability provider_id must not be empty")
        if not 0 <= self.guaranteed_quantity <= self.possible_quantity:
            raise ValueError("dependency quantities are inconsistent")


@dataclass(frozen=True, kw_only=True)
class RequirementReachability:
    """Conservative, inspectable proof for one symbolic deadline."""

    status: ReachabilityStatus
    deadline: SemanticDeadline
    required_quantity: int
    guaranteed_quantity: int
    possible_quantity: int
    routes: tuple[ReachabilityRoute, ...] = ()
    route_dependencies: tuple[ReachabilityDependency, ...] = ()
    dependencies: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    probability: tuple[float, float] | None = None
    confidence: float = 1.0
    deadline_turn_point: RelativeTurnPoint = field(init=False)

    def __post_init__(self) -> None:
        if self.required_quantity < 0:
            raise ValueError("required reachability quantity must be non-negative")
        if not 0 <= self.guaranteed_quantity <= self.possible_quantity:
            raise ValueError(
                "reachability quantities require 0 <= guaranteed <= possible"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("reachability confidence must be in [0, 1]")
        if self.probability is not None:
            lower, upper = self.probability
            if not 0.0 <= lower <= upper <= 1.0:
                raise ValueError("reachability probability must be in [0, 1]")
        if (
            self.status
            in {
                ReachabilityStatus.AVAILABLE_NOW,
                ReachabilityStatus.GUARANTEED_BY_DEADLINE,
            }
            and self.guaranteed_quantity < self.required_quantity
        ):
            raise ValueError("guaranteed status must satisfy the requirement")
        if (
            self.status == ReachabilityStatus.PROBABILISTIC_BY_DEADLINE
            and self.probability is None
        ):
            raise ValueError("probabilistic reachability needs a probability bound")
        if (
            self.status == ReachabilityStatus.POSSIBLY_EXISTS
            and self.guaranteed_quantity
        ):
            raise ValueError("possibly-exists cannot claim guaranteed quantity")
        if (
            self.status == ReachabilityStatus.UNREACHABLE_BY_DEADLINE
            and self.possible_quantity >= self.required_quantity
            and self.required_quantity > 0
        ):
            raise ValueError("unreachable status cannot claim enough reachable supply")
        object.__setattr__(self, "routes", tuple(dict.fromkeys(self.routes)))
        object.__setattr__(
            self,
            "route_dependencies",
            tuple(
                sorted(
                    set(self.route_dependencies),
                    key=lambda dependency: (
                        dependency.route.value,
                        dependency.provider_id,
                        dependency.guaranteed_quantity,
                        dependency.possible_quantity,
                        (
                            dependency.source_zone.value
                            if dependency.source_zone is not None
                            else ""
                        ),
                    ),
                )
            ),
        )
        object.__setattr__(
            self,
            "dependencies",
            tuple(dict.fromkeys(self.dependencies)),
        )
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))
        object.__setattr__(
            self,
            "deadline_turn_point",
            relative_turn_point_for_deadline(self.deadline),
        )

    @property
    def is_categorical(self) -> bool:
        return (
            self.confidence == 1.0
            and bool(self.evidence)
            and self.status
            not in {
                ReachabilityStatus.UNKNOWN,
                ReachabilityStatus.POSSIBLY_EXISTS,
                ReachabilityStatus.PROBABILISTIC_BY_DEADLINE,
            }
        )


class GoalProofAuthority(str, Enum):
    """Exact authority behind a tactical goal certificate.

    Merely deriving a :class:`Plan` from printed card data is intentionally
    absent from this enum.  A caller may create a certificate only after
    CABT has executed the relevant transition/line, or after CABT has
    exposed a terminal result.  This keeps heuristic feasibility evidence
    from accidentally becoming a hard policy priority.
    """

    CABT_TERMINAL = "cabt_terminal"
    CABT_SUCCESSOR = "cabt_successor"
    CABT_COMPLETE_LINE = "cabt_complete_line"


@dataclass(frozen=True, kw_only=True)
class Requirement:
    requirement_id: str
    resource_query: ResourceQuery
    quantity: int
    location_or_state_constraint: str
    deadline: SemanticDeadline
    alternatives: tuple[ResourceQuery, ...] = ()
    reusable_or_consumed: Consumption = Consumption.CONSUMED
    confidence: float = 1.0
    use: RequirementUse = RequirementUse.PRESENT
    target: CardReference | None = None
    reachability: RequirementReachability | None = None
    deadline_turn_point: RelativeTurnPoint = field(init=False)

    def __post_init__(self) -> None:
        if self.quantity < 0:
            raise ValueError("requirement quantity must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("requirement confidence must be in [0, 1]")
        if self.use in {
            RequirementUse.ATTACH_TO_POKEMON,
            RequirementUse.EVOLVE_POKEMON,
            RequirementUse.MOVE_TO_ACTIVE,
        } and self.target is None:
            raise ValueError(f"{self.use.value} requirement needs an exact target")
        if self.use == RequirementUse.MOVE_TO_ACTIVE and self.quantity > 1:
            raise ValueError("move-to-active is a boolean target-state requirement")
        if (
            self.reachability is not None
            and self.reachability.deadline != self.deadline
        ):
            raise ValueError("reachability and requirement deadlines differ")
        if (
            self.reachability is not None
            and self.reachability.required_quantity != self.quantity
        ):
            raise ValueError("reachability and requirement quantities differ")
        object.__setattr__(
            self,
            "deadline_turn_point",
            relative_turn_point_for_deadline(self.deadline),
        )


@dataclass(frozen=True, kw_only=True)
class Plan:
    plan_id: str
    kind: PlanKind
    actor: PlayerIndex
    target_entities: tuple[str, ...]
    goal_predicate: str
    deadline: SemanticDeadline
    requirements: tuple[Requirement, ...]
    alternative_groups: tuple[tuple[str, ...], ...]
    expected_prizes: int
    failure_consequence: str
    confidence: float
    evidence: tuple[str, ...]
    status: PlanStatus
    deadline_probability: DeadlineProbabilityEstimate | None = None
    deadline_turn_point: RelativeTurnPoint = field(init=False)

    def __post_init__(self) -> None:
        requirement_ids = tuple(
            requirement.requirement_id for requirement in self.requirements
        )
        if len(requirement_ids) != len(set(requirement_ids)):
            raise ValueError("plan requirement identities must be unique")
        grouped = tuple(
            requirement_id
            for group in self.alternative_groups
            for requirement_id in group
        )
        if any(len(group) < 2 for group in self.alternative_groups):
            raise ValueError("plan alternative groups need at least two routes")
        if len(grouped) != len(set(grouped)):
            raise ValueError("plan alternative requirements cannot overlap groups")
        if set(grouped).difference(requirement_ids):
            raise ValueError("plan alternative group refers to an unknown requirement")
        object.__setattr__(
            self,
            "deadline_turn_point",
            relative_turn_point_for_deadline(self.deadline),
        )


@dataclass(frozen=True, kw_only=True)
class Obligation:
    obligation_id: str
    plan_id: str
    requirement_id: str
    status: ObligationStatus
    urgency: float
    completion_value: float
    failure_cost: float
    satisfying_resources: tuple[str, ...]
    competing_plans: tuple[str, ...]
    evidence: tuple[str, ...]
    confidence: float
    reachability: RequirementReachability | None = None


def _normalize_reservations(
    consumed_requirement_ids: tuple[str, ...],
    reserved_resource_ids: tuple[str, ...],
    reservation_bindings: tuple[tuple[str, str], ...],
) -> tuple[tuple[str, ...], tuple[tuple[str, str], ...]]:
    consumed = tuple(sorted(set(consumed_requirement_ids)))
    reserved = tuple(sorted(set(reserved_resource_ids)))
    bindings = tuple(sorted(set(reservation_bindings)))
    if any(
        not requirement_id or not resource_id
        for requirement_id, resource_id in bindings
    ):
        raise ValueError("reservation bindings require nonempty identities")
    requirements_by_resource: dict[str, set[str]] = {}
    for requirement_id, resource_id in bindings:
        requirements_by_resource.setdefault(resource_id, set()).add(
            requirement_id
        )
    if any(
        len(requirement_ids) > 1
        for requirement_ids in requirements_by_resource.values()
    ):
        raise ValueError(
            "one consumed resource cannot be reserved by multiple requirements"
        )
    bound_resources = tuple(sorted({resource_id for _, resource_id in bindings}))
    if bindings:
        if reserved and reserved != bound_resources:
            raise ValueError(
                "flat reserved resources must equal the binding resource union"
            )
        reserved = bound_resources
    elif reserved:
        if len(consumed) != 1:
            raise ValueError(
                "flat reservations require exactly one consumed requirement"
            )
        bindings = tuple((consumed[0], resource_id) for resource_id in reserved)
    return reserved, bindings


@dataclass(frozen=True, kw_only=True)
class GoalCertificate:
    """A scoped CABT proof layered over an existing plan and obligations."""

    certificate_id: str
    goal_id: str
    plan: Plan
    obligations: tuple[Obligation, ...]
    authority: GoalProofAuthority
    semantic_actions_remaining: int
    achieved: bool
    slack_by_requirement: tuple[tuple[str, int], ...]
    invalidation_conditions: tuple[str, ...]
    evidence: tuple[str, ...]
    confidence: float
    world_ids: tuple[str, ...] = ()
    represented_world_mass: float | None = None
    consumed_requirement_ids: tuple[str, ...] = ()
    reserved_resource_ids: tuple[str, ...] = ()
    reservation_bindings: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.certificate_id:
            raise ValueError("certificate_id must not be empty")
        if not self.goal_id:
            raise ValueError("goal_id must not be empty")
        if self.semantic_actions_remaining < 0:
            raise ValueError("semantic_actions_remaining must be non-negative")
        if not isinstance(self.authority, GoalProofAuthority):
            raise ValueError("certificate authority must be CABT-backed")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("goal-certificate confidence must be in [0, 1]")
        if (
            self.represented_world_mass is not None
            and not 0.0 <= self.represented_world_mass <= 1.0
        ):
            raise ValueError("represented_world_mass must be in [0, 1]")
        if not self.evidence:
            raise ValueError("a goal certificate requires proof evidence")
        requirement_ids = {
            requirement.requirement_id for requirement in self.plan.requirements
        }
        if any(
            obligation.plan_id != self.plan.plan_id
            or obligation.requirement_id not in requirement_ids
            for obligation in self.obligations
        ):
            raise ValueError("certificate obligations do not belong to its plan")
        slack = dict(self.slack_by_requirement)
        if set(slack).difference(requirement_ids) or any(
            value < 0 for value in slack.values()
        ):
            raise ValueError("certificate slack must name plan requirements")
        consumed = tuple(sorted(set(self.consumed_requirement_ids)))
        requirements_by_id = {
            requirement.requirement_id: requirement
            for requirement in self.plan.requirements
        }
        if set(consumed).difference(requirement_ids):
            raise ValueError("consumed requirements do not belong to the plan")
        if any(
            requirements_by_id[requirement_id].reusable_or_consumed
            != Consumption.CONSUMED
            for requirement_id in consumed
        ):
            raise ValueError("a reusable requirement cannot be marked consumed")
        reserved, bindings = _normalize_reservations(
            consumed,
            self.reserved_resource_ids,
            self.reservation_bindings,
        )
        if any(requirement_id not in consumed for requirement_id, _ in bindings):
            raise ValueError(
                "reservation bindings must name consumed requirements"
            )
        object.__setattr__(
            self,
            "obligations",
            tuple(sorted(self.obligations, key=lambda item: item.obligation_id)),
        )
        object.__setattr__(self, "slack_by_requirement", tuple(sorted(slack.items())))
        object.__setattr__(
            self,
            "invalidation_conditions",
            tuple(dict.fromkeys(self.invalidation_conditions)),
        )
        object.__setattr__(
            self,
            "evidence",
            tuple(dict.fromkeys(self.evidence)),
        )
        object.__setattr__(
            self,
            "world_ids",
            tuple(sorted(set(self.world_ids))),
        )
        object.__setattr__(self, "consumed_requirement_ids", consumed)
        object.__setattr__(self, "reserved_resource_ids", reserved)
        object.__setattr__(self, "reservation_bindings", bindings)

    @property
    def source_plan_id(self) -> str:
        return self.plan.plan_id

    @property
    def kind(self) -> PlanKind:
        return self.plan.kind

    @property
    def resource_slack(self) -> Mapping[str, int]:
        """Known slack keyed by a stable semantic resource identity."""

        slack = dict(self.slack_by_requirement)
        return {
            _stable_id(
                "goal-resource",
                {
                    "requirement": requirement.requirement_id,
                },
            ): slack[requirement.requirement_id]
            for requirement in self.plan.requirements
            if requirement.requirement_id in slack
        }

    @property
    def reserved_resources(self) -> tuple[str, ...]:
        """Resources explicitly consumed by the CABT-proven line."""

        return self.reserved_resource_ids

    @property
    def reservations_by_requirement(self) -> Mapping[str, tuple[str, ...]]:
        return {
            requirement_id: tuple(
                resource_id
                for candidate, resource_id in self.reservation_bindings
                if candidate == requirement_id
            )
            for requirement_id in self.consumed_requirement_ids
        }

    @property
    def is_categorical(self) -> bool:
        """Whether this proof may participate in strict outer ordering."""

        if self.confidence != 1.0:
            return False
        if self.world_ids:
            # A named hidden-world sample is not the concrete live state and
            # must declare the posterior mass it represents.
            return self.represented_world_mass == 1.0
        return self.represented_world_mass in {None, 1.0}


def create_goal_certificate(
    plan: Plan,
    obligations: tuple[Obligation, ...],
    *,
    authority: GoalProofAuthority,
    semantic_actions_remaining: int,
    evidence: tuple[str, ...],
    achieved: bool = False,
    invalidation_conditions: tuple[str, ...] = (),
    confidence: float = 1.0,
    world_ids: tuple[str, ...] = (),
    represented_world_mass: float | None = None,
    slack_by_requirement: Mapping[str, int] | None = None,
    consumed_requirement_ids: tuple[str, ...] = (),
    reserved_resource_ids: tuple[str, ...] = (),
    reservation_bindings: tuple[tuple[str, str], ...] = (),
) -> GoalCertificate:
    """Bind a structural plan to explicit simulator proof evidence.

    This function does *not* infer proof from ``plan.status`` or obligation
    status.  The caller supplies a CABT authority and the evidence obtained
    from the executed successor or complete line.  Existing obligations are
    reused only to describe which resources the proof reserves.
    """

    if semantic_actions_remaining < 0:
        raise ValueError("semantic_actions_remaining must be non-negative")
    if not evidence:
        raise ValueError("certificate proof evidence must not be empty")
    relevant = tuple(
        obligation
        for obligation in obligations
        if obligation.plan_id == plan.plan_id
    )
    supplied_slack = dict(slack_by_requirement or {})
    unknown_slack_ids = set(supplied_slack).difference(
        requirement.requirement_id for requirement in plan.requirements
    )
    if unknown_slack_ids:
        raise ValueError(
            "slack supplied for unknown plan requirements: "
            + ", ".join(sorted(unknown_slack_ids))
        )
    normalized_reserved, normalized_bindings = _normalize_reservations(
        tuple(sorted(set(consumed_requirement_ids))),
        reserved_resource_ids,
        reservation_bindings,
    )
    goal_payload = {
        "kind": plan.kind.value,
        "actor": int(plan.actor),
        "targets": tuple(sorted(plan.target_entities)),
        "goal": plan.goal_predicate,
        "deadline": plan.deadline.value,
    }
    goal_id = _stable_id("goal", goal_payload)
    certificate_payload = {
        "goal_id": goal_id,
        "plan_id": plan.plan_id,
        "authority": authority.value,
        "actions_remaining": semantic_actions_remaining,
        "achieved": achieved,
        "world_ids": tuple(sorted(set(world_ids))),
        "represented_world_mass": represented_world_mass,
        "slack": tuple(sorted(supplied_slack.items())),
        "consumed_requirements": tuple(sorted(set(consumed_requirement_ids))),
        "reserved_resources": normalized_reserved,
        "reservation_bindings": normalized_bindings,
        "evidence": tuple(evidence),
    }
    return GoalCertificate(
        certificate_id=_stable_id("goal-certificate", certificate_payload),
        goal_id=goal_id,
        plan=plan,
        obligations=relevant,
        authority=authority,
        semantic_actions_remaining=semantic_actions_remaining,
        achieved=achieved,
        slack_by_requirement=tuple(sorted(supplied_slack.items())),
        invalidation_conditions=invalidation_conditions,
        evidence=evidence,
        confidence=confidence,
        world_ids=world_ids,
        represented_world_mass=represented_world_mass,
        consumed_requirement_ids=consumed_requirement_ids,
        reserved_resource_ids=normalized_reserved,
        reservation_bindings=normalized_bindings,
    )


@dataclass(frozen=True, kw_only=True)
class AttackState:
    actor: PlayerIndex
    route: AttackerRoute
    timing: str
    printed_ready: bool | None
    productive: bool
    required_evolution_cards: tuple[int, ...]
    missing_energy_units: int | None
    confidence: float


@dataclass(frozen=True, kw_only=True)
class PrizeRouteStep:
    target: CardReference
    target_zone: Zone
    prizes: int
    attacks_required_lower_bound: int
    target_hp: int | None


@dataclass(frozen=True, kw_only=True)
class AttackTargetPrizeRoute:
    """One printed attack aimed at one specific visible Prize target."""

    route_id: str
    actor: PlayerIndex
    attacker: CardReference
    attack_id: int | None
    attack_index: int
    attack_name: str
    target: CardReference
    target_zone: Zone
    printed_damage_interval: tuple[int, int]
    target_hp: int | None
    prize_value: int
    attacks_required_lower_bound: int | None
    self_costs: tuple[str, ...]
    follow_up_ready: bool | None
    requires_attacker_movement: bool
    requires_gust: bool
    confidence: float
    evidence: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.route_id or not self.attack_name:
            raise ValueError("attack-target Prize routes require stable identity")
        lower, upper = self.printed_damage_interval
        if lower < 0 or lower > upper:
            raise ValueError("printed damage interval is invalid")
        if self.prize_value < 0 or not 0.0 <= self.confidence <= 1.0:
            raise ValueError("attack-target Prize route values are invalid")
        object.__setattr__(self, "self_costs", tuple(dict.fromkeys(self.self_costs)))
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class PrizeRoute:
    actor: PlayerIndex
    prizes_required: int
    steps: tuple[PrizeRouteStep, ...]
    attack_count_lower_bound: int | None
    complete_over_visible_targets: bool
    confidence: float
    evidence: tuple[str, ...]
    attack_target_routes: tuple[AttackTargetPrizeRoute, ...] = ()


def _stable_id(prefix: str, payload: object) -> str:
    digest = hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        ).encode("utf-8")
    ).hexdigest()[:20]
    return f"{prefix}:{digest}"


def _normalize_serial_token_for_sort(value: str) -> str:
    return re.sub(r"serial:(?:None|-?\d+)", "serial:*", value)


def _canonical_identity(value: object) -> object:
    """Return process-stable JSON for frozen semantic identities."""

    if isinstance(value, Enum):
        return {
            "enum": f"{type(value).__module__}.{type(value).__qualname__}",
            "value": value.value,
        }
    if is_dataclass(value) and not isinstance(value, type):
        return {
            "type": f"{type(value).__module__}.{type(value).__qualname__}",
            "fields": {
                item.name: _canonical_identity(getattr(value, item.name))
                for item in fields(value)
            },
        }
    if isinstance(value, Mapping):
        return {
            str(key): _canonical_identity(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (set, frozenset)):
        items = [_canonical_identity(item) for item in value]
        return sorted(
            items,
            key=lambda item: json.dumps(
                item,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    if isinstance(value, (tuple, list)):
        return [_canonical_identity(item) for item in value]
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    raise TypeError(f"unsupported stable-identity value: {type(value).__name__}")


def _player_index(
    parsed: ParsedObservation,
    value: WirePlayerIndex | None,
) -> PlayerIndex | None:
    if parsed.snapshot is None:
        return None
    candidate = (
        parsed.snapshot.view_player_index
        if value is None
        else value
    )
    return PlayerIndex(candidate) if candidate in (0, 1) else None


def build_attack_states(
    parsed: ParsedObservation,
    definitions: CardDefinitionIndex,
    *,
    deck_profile: DeckProfile | None,
    player_index: WirePlayerIndex | None = None,
    transition_surface: TransitionSurface | None = None,
) -> tuple[AttackState, ...]:
    actor = _player_index(parsed, player_index)
    if actor is None:
        return ()
    routes = attacker_routes(
        parsed,
        definitions,
        player_index=actor,
        allowed_evolution_card_ids=(
            deck_profile.card_counts if deck_profile is not None else None
        ),
        deck_card_counts=(
            deck_profile.card_counts if deck_profile is not None else None
        ),
    )
    snapshot = parsed.snapshot
    actor_selects_now = (
        snapshot is not None
        and snapshot.decision_player_index == actor
        # A this-turn attack additionally requires the actor to be the turn
        # player: an off-turn decision (e.g. a KO promotion prompt) cannot
        # attack before its own next turn.  An unknown turn player stays
        # conservative ("next").
        and snapshot.turn_player_index == actor
    )
    movement_window_open = bool(
        transition_surface is not None
        and transition_surface.actor == actor
        and any(
            binding.action_kind
            in {ActionKind.RETREAT, ActionKind.SELECT_TARGET}
            and (
                binding.action_kind == ActionKind.RETREAT
                or bool(
                    {"context:SETUP_ACTIVE_POKEMON", "context:SWITCH", "context:TO_ACTIVE"}
                    & set(binding.semantic_codes)
                )
            )
            for binding in transition_surface.option_bindings
        )
    )
    states: list[AttackState] = []
    for route in routes:
        timing = (
            "current"
            if actor_selects_now
            and route.evolution_steps == 0
            # A fully powered benched attacker can still attack this turn
            # when the movement window is open; the plan's movement
            # requirement tracks whether promotion actually remains possible.
            and (not route.requires_promotion or movement_window_open)
            else "next"
        )
        confidence = 1.0 if route.energy.is_exact else 0.5
        states.append(
            AttackState(
                actor=actor,
                route=route,
                timing=timing,
                printed_ready=route.energy.is_ready,
                productive=route.effective_damage > 0,
                required_evolution_cards=route.evolution_path.card_ids[1:],
                missing_energy_units=(
                    route.energy.minimum_additional_units
                    if route.energy.is_exact
                    else None
                ),
                confidence=confidence,
            )
        )
    return tuple(
        sorted(
            states,
            key=lambda state: (
                state.timing != "current",
                state.missing_energy_units
                if state.missing_energy_units is not None
                else 10**6,
                state.route.evolution_steps,
                -state.route.effective_damage,
                state.route.attack_card_id,
                state.route.attack_index,
            ),
        )
    )


def _visible_route(
    *,
    actor: PlayerIndex,
    prizes_required: int,
    targets: tuple[PrizeTarget, ...],
    damage: int,
) -> PrizeRoute:
    if prizes_required <= 0:
        return PrizeRoute(
            actor=actor,
            prizes_required=0,
            steps=(),
            attack_count_lower_bound=0,
            complete_over_visible_targets=True,
            confidence=1.0,
            evidence=("no_prizes_remaining",),
        )
    if damage <= 0 or not targets:
        return PrizeRoute(
            actor=actor,
            prizes_required=prizes_required,
            steps=(),
            attack_count_lower_bound=None,
            complete_over_visible_targets=False,
            confidence=0.0 if damage <= 0 else 0.5,
            evidence=(
                "no_productive_printed_attack"
                if damage <= 0
                else "no_visible_targets",
            ),
        )

    best: tuple[int, tuple[PrizeRouteStep, ...]] | None = None
    for length in range(1, len(targets) + 1):
        for ordered in itertools.permutations(targets, length):
            prizes = 0
            attacks = 0
            steps: list[PrizeRouteStep] = []
            for target in ordered:
                required = (
                    max(1, math.ceil(target.hp / damage))
                    if target.hp is not None
                    else 1
                )
                attacks += required
                prizes += target.prizes
                steps.append(
                    PrizeRouteStep(
                        target=target.reference,
                        target_zone=target.zone,
                        prizes=target.prizes,
                        attacks_required_lower_bound=required,
                        target_hp=target.hp,
                    )
                )
                if prizes >= prizes_required:
                    candidate = (attacks, tuple(steps))
                    if best is None or (
                        candidate[0],
                        len(candidate[1]),
                        tuple(
                            (
                                step.target.card_id or -1,
                                step.target.serial or -1,
                            )
                            for step in candidate[1]
                        ),
                    ) < (
                        best[0],
                        len(best[1]),
                        tuple(
                            (
                                step.target.card_id or -1,
                                step.target.serial or -1,
                            )
                            for step in best[1]
                        ),
                    ):
                        best = candidate
                    break

    if best is None:
        # Visible targets can still describe progress, but cannot prove a
        # complete route because replacements and hidden setup are unknown.
        ordered = sorted(
            targets,
            key=lambda target: (
                -target.prizes,
                target.hp if target.hp is not None else 10**6,
                target.reference.card_id or -1,
            ),
        )
        steps = tuple(
            PrizeRouteStep(
                target=target.reference,
                target_zone=target.zone,
                prizes=target.prizes,
                attacks_required_lower_bound=(
                    max(1, math.ceil(target.hp / damage))
                    if target.hp is not None
                    else 1
                ),
                target_hp=target.hp,
            )
            for target in ordered
        )
        return PrizeRoute(
            actor=actor,
            prizes_required=prizes_required,
            steps=steps,
            attack_count_lower_bound=sum(
                step.attacks_required_lower_bound for step in steps
            ),
            complete_over_visible_targets=False,
            confidence=0.5,
            evidence=("visible_targets_do_not_cover_remaining_prizes",),
        )

    return PrizeRoute(
        actor=actor,
        prizes_required=prizes_required,
        steps=best[1],
        attack_count_lower_bound=best[0],
        complete_over_visible_targets=True,
        confidence=0.5,
        evidence=(
            "printed_damage_and_prize_worth_route_only",
            "live_damage_and_prize_modifiers_not_proven",
        ),
    )


def build_prize_routes(
    parsed: ParsedObservation,
    *,
    attack_states: tuple[AttackState, ...],
    ledger: ResourceLedger,
) -> tuple[PrizeRoute, ...]:
    snapshot = parsed.snapshot
    if snapshot is None:
        return ()
    routes: list[PrizeRoute] = []
    for actor in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1):
        player = snapshot.player(actor)
        prizes_required = player.prizes_left
        if prizes_required is None:
            prizes_required = 6
        best_damage = max(
            (
                state.route.effective_damage
                for state in attack_states
                if state.actor == actor and state.productive
            ),
            default=0,
        )
        opposing_targets = tuple(
            target
            for target in ledger.prize_targets
            if target.owner != actor
        )
        summary = _visible_route(
                actor=actor,
                prizes_required=prizes_required,
                targets=opposing_targets,
                damage=best_damage,
            )
        attack_target_routes = tuple(
            AttackTargetPrizeRoute(
                route_id=_stable_id(
                    "attack-target-prize-route",
                    {
                        "actor": int(actor),
                        "attacker_card": state.route.board_pokemon.reference.card_id,
                        "attacker_zone": state.route.board_pokemon.position.zone.value,
                        "attacker_index": state.route.board_pokemon.position.index,
                        "attack_id": state.route.attack_id,
                        "attack_index": state.route.attack_index,
                        "target_card": target.reference.card_id,
                        "target_zone": target.zone.value,
                        "target_ordinal": target_ordinal,
                    },
                ),
                actor=actor,
                attacker=state.route.board_pokemon.reference,
                attack_id=state.route.attack_id,
                attack_index=state.route.attack_index,
                attack_name=state.route.attack_name,
                target=target.reference,
                target_zone=target.zone,
                printed_damage_interval=(
                    state.route.damage.floor
                    if state.route.damage is not None
                    else state.route.base_damage,
                    state.route.damage_ceiling,
                ),
                target_hp=target.hp,
                prize_value=target.prizes,
                attacks_required_lower_bound=(
                    max(1, math.ceil(target.hp / state.route.effective_damage))
                    if target.hp is not None
                    and state.route.effective_damage > 0
                    else None
                ),
                # Attack effects are not execution proof. Preserve an explicit
                # unknown self-cost marker when the printed transition cannot
                # certify the absence of one.
                self_costs=("printed_attack_effect_not_executed",),
                follow_up_ready=(
                    True
                    if state.printed_ready is True
                    and state.missing_energy_units == 0
                    else False
                    if state.printed_ready is False
                    else None
                ),
                requires_attacker_movement=state.route.requires_promotion,
                requires_gust=target.zone == Zone.BENCH,
                confidence=min(state.confidence, 0.5),
                evidence=(
                    "specific_printed_attack_and_visible_target",
                    "live_damage_modifiers_and_attack_self_cost_unproven",
                ),
            )
            for state in attack_states
            if state.actor == actor and state.productive
            for target_ordinal, target in enumerate(opposing_targets)
        )
        routes.append(replace(summary, attack_target_routes=attack_target_routes))
    return tuple(routes)


def _reachability(
    requirement: Requirement,
    status: ReachabilityStatus,
    *,
    guaranteed: int = 0,
    possible: int = 0,
    routes: tuple[ReachabilityRoute, ...] = (),
    route_dependencies: tuple[ReachabilityDependency, ...] = (),
    dependencies: tuple[str, ...] = (),
    evidence: tuple[str, ...] = (),
    probability: tuple[float, float] | None = None,
    confidence: float = 1.0,
) -> RequirementReachability:
    return RequirementReachability(
        status=status,
        deadline=requirement.deadline,
        required_quantity=requirement.quantity,
        guaranteed_quantity=guaranteed,
        possible_quantity=max(guaranteed, possible),
        routes=routes,
        route_dependencies=route_dependencies,
        dependencies=dependencies,
        evidence=evidence,
        probability=probability,
        confidence=confidence,
    )


def _definition_mapping(
    definitions: CardDefinitionIndex | Mapping[int, CardDefinition] | None,
) -> Mapping[int, CardDefinition]:
    if definitions is None:
        return {}
    return (
        definitions.cards
        if isinstance(definitions, CardDefinitionIndex)
        else definitions
    )


def _exact_owner(reference: CardReference | None, owner: PlayerIndex) -> bool:
    return reference is not None and reference.player_index == owner


def _same_target(
    reference: CardReference | None,
    target: CardReference | None,
    owner: PlayerIndex,
) -> bool:
    if reference is None or target is None or target.serial is None:
        return False
    return (
        reference.serial == target.serial
        and reference.card_id == target.card_id
        and _exact_owner(reference, owner)
    )


def _provider_id(reference: CardReference) -> str:
    return f"card:{reference.card_id}:serial:{reference.serial}"


def _bound_provider_id(reference: object) -> str | None:
    card_id = getattr(reference, "card_id", None)
    serial = getattr(reference, "serial", None)
    if card_id is None or serial is None:
        return None
    return f"card:{card_id}:serial:{serial}"


def _bound_matches_target(
    reference: object,
    target: CardReference | None,
    owner: PlayerIndex,
) -> bool:
    if target is None or target.serial is None:
        return False
    return (
        getattr(reference, "serial", None) == target.serial
        and getattr(reference, "card_id", None) == target.card_id
        and getattr(reference, "player_index", None) == int(owner)
    )


def _query_owner(query: ResourceQuery) -> PlayerIndex:
    return query.owner


def _card_satisfies_query(
    card_id: int | None,
    query: ResourceQuery,
    definitions: Mapping[int, CardDefinition],
) -> bool:
    if card_id is None:
        return False
    if isinstance(query, CardSetQuery):
        return card_id in query.card_ids
    if isinstance(query, EvolutionPathQuery):
        return card_id in query.target_card_ids
    if isinstance(query, EnergyResourceQuery):
        if query.quantity_basis != QuantityBasis.PHYSICAL_CARDS:
            return False
        definition = definitions.get(card_id)
        if definition is None or not definition.is_energy:
            return False
        return any(
            energy_type_satisfies(required, definition.energy_type) is True
            for required in query.energy_types
        )
    return False


def _draw_requirement_for_query(
    requirement: Requirement,
    *,
    definitions: Mapping[int, CardDefinition],
    controlled_deck_belief: ControlledDeckBelief,
) -> DrawRequirement | None:
    """Compile an exact physical-card query for the natural-draw oracle."""

    query = requirement.resource_query
    if _query_owner(query) != controlled_deck_belief.player:
        return None
    if isinstance(query, CardSetQuery):
        accepted = query.card_ids
    elif isinstance(query, EvolutionPathQuery):
        accepted = query.target_card_ids
    elif isinstance(query, EnergyResourceQuery):
        if query.quantity_basis != QuantityBasis.PHYSICAL_CARDS:
            return None
        accepted = frozenset(
            card_id
            for card_id in controlled_deck_belief.submitted_counts
            if _card_satisfies_query(card_id, query, definitions)
        )
    else:
        return None
    if not accepted:
        return None
    return DrawRequirement(
        requirement_id=requirement.requirement_id,
        accepted_card_ids=frozenset(accepted),
        quantity=requirement.quantity,
    )


def _guaranteed_natural_draws(deadline: SemanticDeadline) -> int:
    """Return only draws forced by the presently modeled relative horizon."""

    if deadline == SemanticDeadline.BY_START_OF_OUR_NEXT_TURN:
        return 1
    return 0


def estimate_plan_deadline_probability(
    requirements: tuple[Requirement, ...],
    *,
    controlled_deck_belief: ControlledDeckBelief,
    definitions: CardDefinitionIndex | Mapping[int, CardDefinition] | None,
    route_selected_guaranteed_draws: int = 0,
    maximum_outcomes: int = 100_000,
) -> DeadlineProbabilityEstimate | None:
    """Jointly enumerate raw-draw requirements for one selected route.

    Only requirements already supported by a raw-draw reachability route are
    included. ``route_selected_guaranteed_draws`` is deliberately explicit:
    callers may add only deterministic draw effects chosen by that route.
    """

    if route_selected_guaranteed_draws < 0:
        raise ValueError("route-selected guaranteed draws must be non-negative")
    cards = _definition_mapping(definitions)
    compiled: list[DrawRequirement] = []
    draw_counts: set[int] = set()
    for requirement in requirements:
        reachability = requirement.reachability
        if (
            requirement.use != RequirementUse.ACQUIRE_TO_HAND
            or reachability is None
            or ReachabilityRoute.RAW_DRAW not in reachability.routes
        ):
            continue
        draw_requirement = _draw_requirement_for_query(
            requirement,
            definitions=cards,
            controlled_deck_belief=controlled_deck_belief,
        )
        if draw_requirement is None:
            continue
        compiled.append(draw_requirement)
        draw_counts.add(
            _guaranteed_natural_draws(requirement.deadline)
            + route_selected_guaranteed_draws
        )
    if not compiled:
        return None
    if len(draw_counts) != 1:
        # Different prefix deadlines require a temporal allocation model, not
        # an independence assumption. Preserve the individual reachability
        # intervals and decline a synthetic joint point estimate.
        lowers = [
            requirement.reachability.probability[0]
            for requirement in requirements
            if requirement.reachability is not None
            and requirement.reachability.probability is not None
            and ReachabilityRoute.RAW_DRAW
            in requirement.reachability.routes
        ]
        uppers = [
            requirement.reachability.probability[1]
            for requirement in requirements
            if requirement.reachability is not None
            and requirement.reachability.probability is not None
            and ReachabilityRoute.RAW_DRAW
            in requirement.reachability.routes
        ]
        lower = max(0.0, sum(lowers) - max(0, len(lowers) - 1))
        upper = min(uppers, default=1.0)
        return DeadlineProbabilityEstimate(
            requirement_ids=tuple(item.requirement_id for item in compiled),
            guaranteed_draws=max(draw_counts),
            lower_probability=lower,
            upper_probability=upper,
            exact=False,
            enumerated_outcomes=0,
            maximum_outcomes=maximum_outcomes,
            known_draw_cards=(),
            diagnostics=("mixed_prefix_deadlines_bounded_without_independence",),
        )
    return probability_by_deadline(
        controlled_deck_belief,
        tuple(compiled),
        guaranteed_draws=next(iter(draw_counts)),
        maximum_outcomes=maximum_outcomes,
    )


def _direct_acquisition(
    requirement: Requirement,
    surface: TransitionSurface,
    definitions: Mapping[int, CardDefinition],
) -> RequirementReachability | None:
    if not any(
        {"context:TO_HAND", "context:TO_HAND_ENERGY"}
        & set(binding.semantic_codes)
        for binding in surface.option_bindings
    ):
        return None
    query = requirement.resource_query
    if not isinstance(query, (CardSetQuery, EvolutionPathQuery, EnergyResourceQuery)):
        return None
    if surface.actor != query.owner:
        return None
    matching: list[tuple[Zone, str, object]] = []
    for binding in surface.option_bindings:
        if binding.action_kind != ActionKind.SELECT_RESOURCE:
            continue
        zones = set(binding.source_zones) & {Zone.DECK, Zone.DISCARD}
        if not zones:
            continue
        selected_entities = (
            binding.source_entities
            if binding.source_entities
            else binding.target.exact_entities
        )
        for reference in selected_entities:
            if (
                reference.player_index != int(query.owner)
                or not _card_satisfies_query(
                    reference.card_id,
                    query,
                    definitions,
                )
            ):
                continue
            identity = (
                f"serial:{reference.serial}"
                if reference.serial is not None
                else f"choice:{binding.choice_index}"
            )
            matching.append((next(iter(zones)), identity, reference))
    distinct = tuple(
        sorted(
            {(zone, identity, reference) for zone, identity, reference in matching},
            key=lambda item: (
                item[0].value,
                getattr(item[2], "card_id", None) or -1,
                getattr(item[2], "serial", None) or -1,
                item[1],
            ),
        )
    )
    maximum = surface.maximum_selections
    guaranteed = min(len(distinct), maximum)
    if guaranteed < requirement.quantity:
        return None
    routes = tuple(
        route
        for zone, route in (
            (Zone.DECK, ReachabilityRoute.TUTOR_SELECTION),
            (Zone.DISCARD, ReachabilityRoute.RECOVERY_SELECTION),
        )
        if any(source == zone for source, _, _ in distinct)
    )
    witnesses = distinct[:guaranteed]
    return _reachability(
        requirement,
        ReachabilityStatus.GUARANTEED_BY_DEADLINE,
        guaranteed=guaranteed,
        possible=guaranteed,
        routes=routes,
        route_dependencies=tuple(
            ReachabilityDependency(
                provider_id=_bound_provider_id(reference) or identity,
                route=(
                    ReachabilityRoute.TUTOR_SELECTION
                    if zone == Zone.DECK
                    else ReachabilityRoute.RECOVERY_SELECTION
                ),
                guaranteed_quantity=1,
                possible_quantity=1,
                source_zone=zone,
            )
            for zone, identity, reference in witnesses
        ),
        evidence=("matching_current_cabt_to_hand_options",),
    )


def _partial_acquisition_route(
    requirement: Requirement,
    surface: TransitionSurface,
    definitions: Mapping[int, CardDefinition],
) -> tuple[
    int,
    tuple[ReachabilityRoute, ...],
    tuple[ReachabilityDependency, ...],
] | None:
    """Return exact current acquisition progress toward a later target state.

    Moving a card to hand is not proof that it can subsequently be attached
    or evolved.  Dependencies are therefore possible contributions only.
    """

    query = requirement.resource_query
    if not isinstance(query, (CardSetQuery, EvolutionPathQuery, EnergyResourceQuery)):
        return None
    direct = _direct_acquisition(
        replace(
            requirement,
            resource_query=replace(
                query,
                allowed_zones=(
                    query.allowed_zones | frozenset({Zone.DECK, Zone.DISCARD})
                ),
            ),
            quantity=1,
            use=RequirementUse.ACQUIRE_TO_HAND,
            target=None,
            reachability=None,
        ),
        surface,
        definitions,
    )
    if direct is None:
        return None
    quantity = min(requirement.quantity, direct.guaranteed_quantity)
    dependencies = tuple(
        replace(
            dependency,
            guaranteed_quantity=0,
        )
        for dependency in direct.route_dependencies[:quantity]
    )
    return quantity, direct.routes, dependencies


def _manual_attachment_count(
    requirement: Requirement,
    surface: TransitionSurface,
    ledger: ResourceLedger,
    definitions: Mapping[int, CardDefinition],
) -> tuple[int, tuple[ReachabilityDependency, ...]]:
    target = requirement.target
    if target is None:
        return 0, ()
    owner = _query_owner(requirement.resource_query)
    if surface.actor != owner:
        return 0, ()
    window = ledger.query(
        ActionWindowQuery(
            window=ActionWindow.ATTACHMENT,
            owner=_query_owner(requirement.resource_query),
        )
    )
    if window.confidence != 1.0 or window.proven_available < 1:
        return 0, ()
    for binding in surface.option_bindings:
        if (
            binding.action_kind != ActionKind.ATTACH
            or Zone.HAND not in binding.source_zones
            or binding.target.status != TargetBindingStatus.EXACT
            or not any(
                _bound_matches_target(reference, target, owner)
                for reference in binding.target.exact_entities
            )
        ):
            continue
        for source in binding.source_entities:
            if source.player_index != int(owner):
                continue
            query = requirement.resource_query
            if isinstance(query, ActionWindowQuery):
                definition = definitions.get(source.card_id or -1)
                accepted = definition is not None and definition.is_energy
            else:
                accepted = (
                    not isinstance(
                        query,
                        (CardSetQuery, EvolutionPathQuery, EnergyResourceQuery),
                    )
                    or Zone.HAND in query.allowed_zones
                    and _card_satisfies_query(source.card_id, query, definitions)
                )
            provider_id = _bound_provider_id(source)
            if accepted and provider_id is not None:
                return 1, (
                    ReachabilityDependency(
                        provider_id=provider_id,
                        route=ReachabilityRoute.MANUAL_ATTACHMENT,
                        guaranteed_quantity=1,
                        possible_quantity=1,
                        source_zone=Zone.HAND,
                    ),
                )
    return 0, ()


def _direct_evolution_count(
    requirement: Requirement,
    surface: TransitionSurface,
    ledger: ResourceLedger,
    definitions: Mapping[int, CardDefinition],
) -> tuple[int, tuple[ReachabilityDependency, ...]]:
    target = requirement.target
    query = requirement.resource_query
    if (
        target is None
        or not isinstance(query, EvolutionPathQuery)
    ):
        return 0, ()
    if Zone.HAND not in query.allowed_zones:
        return 0, ()
    if (
        surface.actor != query.owner
    ):
        return 0, ()
    window = ledger.query(
        ActionWindowQuery(window=ActionWindow.EVOLUTION, owner=query.owner)
    )
    if window.confidence != 1.0 or window.proven_available < 1:
        return 0, ()
    for binding in surface.option_bindings:
        if (
            binding.action_kind != ActionKind.EVOLVE
            or Zone.HAND not in binding.source_zones
            or binding.target.status != TargetBindingStatus.EXACT
            or not any(
                _bound_matches_target(reference, target, query.owner)
                for reference in binding.target.exact_entities
            )
        ):
            continue
        for reference in binding.source_entities:
            provider_id = _bound_provider_id(reference)
            if (
                reference.player_index == int(query.owner)
                and _card_satisfies_query(reference.card_id, query, definitions)
                and provider_id is not None
            ):
                return 1, (
                    ReachabilityDependency(
                        provider_id=provider_id,
                        route=ReachabilityRoute.EVOLUTION_OPTION,
                        guaranteed_quantity=1,
                        possible_quantity=1,
                        source_zone=Zone.HAND,
                    ),
                )
    return 0, ()


def _target_on_board(
    parsed: ParsedObservation,
    target: CardReference,
    owner: PlayerIndex,
    zone: Zone,
) -> bool:
    if parsed.snapshot is None:
        return False
    player = parsed.snapshot.player(owner)
    candidates = (
        (player.active,) if zone == Zone.ACTIVE else player.visible_bench
    )
    return any(
        pokemon is not None
        and _same_target(
            CardReference(
                card_id=pokemon.card_id,
                serial=pokemon.serial,
                player_index=pokemon.player_index,
            ),
            target,
            owner,
        )
        for pokemon in candidates
    )


def _target_effective_energy_count(
    parsed: ParsedObservation,
    target: CardReference,
    owner: PlayerIndex,
    required_types: frozenset[EnergyType],
) -> int:
    if parsed.snapshot is None:
        return 0
    player = parsed.snapshot.player(owner)
    pokemon = next(
        (
            candidate
            for candidate in (player.active, *player.visible_bench)
            if candidate is not None
            and _same_target(
                CardReference(
                    card_id=candidate.card_id,
                    serial=candidate.serial,
                    player_index=candidate.player_index,
                ),
                target,
                owner,
            )
        ),
        None,
    )
    if pokemon is None:
        return 0
    return sum(
        isinstance(provided, EnergyType)
        and any(
            energy_type_satisfies(required, provided) is True
            for required in required_types
        )
        for provided in pokemon.energy_units
    )


def _direct_movement(
    requirement: Requirement,
    parsed: ParsedObservation,
    ledger: ResourceLedger,
    surface: TransitionSurface | None,
) -> RequirementReachability | None:
    target = requirement.target
    query = requirement.resource_query
    if target is None:
        return None
    owner = _query_owner(query)
    if (
        parsed.snapshot is None
        or parsed.snapshot.decision_player_index != owner
    ):
        return None
    if _target_on_board(parsed, target, owner, Zone.ACTIVE):
        return _reachability(
            requirement,
            ReachabilityStatus.AVAILABLE_NOW,
            guaranteed=requirement.quantity,
            possible=requirement.quantity,
            routes=(ReachabilityRoute.CURRENT_STATE,),
            evidence=("target_is_current_active",),
        )
    if surface is None or not _target_on_board(parsed, target, owner, Zone.BENCH):
        return None
    for binding in surface.option_bindings:
        if (
            binding.action_kind == ActionKind.SELECT_TARGET
            and {"context:SWITCH", "context:TO_ACTIVE"}
            & set(binding.semantic_codes)
            and binding.target.status == TargetBindingStatus.EXACT
            and any(
                _bound_matches_target(reference, target, owner)
                for reference in binding.target.exact_entities
            )
        ):
            return _reachability(
                requirement,
                ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                guaranteed=requirement.quantity,
                possible=requirement.quantity,
                routes=(ReachabilityRoute.SWITCH_SELECTION,),
                evidence=("matching_current_transition_switch_target",),
            )
    retreat = ledger.query(
        ActionWindowQuery(window=ActionWindow.RETREAT, owner=owner)
    )
    if (
        retreat.confidence == 1.0
        and retreat.proven_available >= 1
        and any(
            binding.action_kind == ActionKind.RETREAT
            for binding in surface.option_bindings
        )
    ):
        return _reachability(
            requirement,
            ReachabilityStatus.GUARANTEED_BY_DEADLINE,
            guaranteed=requirement.quantity,
            possible=requirement.quantity,
            routes=(ReachabilityRoute.RETREAT_OPTION,),
            evidence=("current_cabt_retreat_option_and_visible_bench_target",),
        )
    return None


def _role_acceleration_is_possible(
    requirement: Requirement,
    ledger: ResourceLedger,
) -> tuple[bool, bool]:
    owner = _query_owner(requirement.resource_query)
    count = ledger.query(
        MechanicRoleQuery(
            role=MechanicRole.ENERGY_ACCELERATION,
            owner=owner,
            allowed_zones=frozenset({Zone.HAND, Zone.ACTIVE, Zone.BENCH}),
        )
    )
    return count.possibly_available > 0, count.confidence == 1.0


def _deadline_is_current(deadline: SemanticDeadline) -> bool:
    return deadline in {
        SemanticDeadline.NOW,
        SemanticDeadline.BEFORE_CURRENT_ATTACK,
        SemanticDeadline.BY_END_OF_CURRENT_TURN,
    }


def _already_available_now(
    requirement: Requirement,
    ledger: ResourceLedger,
    *,
    parsed: ParsedObservation | None,
) -> RequirementReachability | None:
    """Recognize target states requiring no further CABT transition."""

    count = ledger.query(requirement.resource_query)
    proven = count.proven_available
    possible = count.possibly_available
    if (
        requirement.use == RequirementUse.PRESENT
        and count.confidence == 1.0
        and proven >= requirement.quantity
    ):
        return _reachability(
            requirement,
            ReachabilityStatus.AVAILABLE_NOW,
            guaranteed=proven,
            possible=possible,
            routes=(ReachabilityRoute.CURRENT_STATE,),
            evidence=("resource_query_proven_available_now",),
        )
    if requirement.use == RequirementUse.ACQUIRE_TO_HAND:
        query = requirement.resource_query
        if isinstance(query, (CardSetQuery, EvolutionPathQuery, EnergyResourceQuery)):
            hand = ledger.query(
                replace(query, allowed_zones=frozenset({Zone.HAND}))
            )
            if (
                hand.confidence == 1.0
                and hand.proven_available >= requirement.quantity
            ):
                return _reachability(
                    requirement,
                    ReachabilityStatus.AVAILABLE_NOW,
                    guaranteed=hand.proven_available,
                    possible=hand.possibly_available,
                    routes=(ReachabilityRoute.CURRENT_STATE,),
                    evidence=("matching_resource_already_in_hand",),
                )
    if (
        requirement.use == RequirementUse.ATTACH_TO_POKEMON
        and isinstance(requirement.resource_query, EnergyResourceQuery)
        and requirement.resource_query.quantity_basis
        == QuantityBasis.EFFECTIVE_UNITS
        and parsed is not None
        and requirement.target is not None
    ):
        attached = _target_effective_energy_count(
            parsed,
            requirement.target,
            requirement.resource_query.owner,
            requirement.resource_query.energy_types,
        )
        if attached >= requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.AVAILABLE_NOW,
                guaranteed=attached,
                possible=attached,
                routes=(ReachabilityRoute.CURRENT_STATE,),
                evidence=("compatible_effective_energy_already_attached",),
            )
    if (
        requirement.use == RequirementUse.MOVE_TO_ACTIVE
        and parsed is not None
        and requirement.target is not None
        and _target_on_board(
            parsed,
            requirement.target,
            _query_owner(requirement.resource_query),
            Zone.ACTIVE,
        )
    ):
        return _reachability(
            requirement,
            ReachabilityStatus.AVAILABLE_NOW,
            guaranteed=requirement.quantity,
            possible=requirement.quantity,
            routes=(ReachabilityRoute.CURRENT_STATE,),
            evidence=("target_is_current_active",),
        )
    return None


def _assess_single_query(
    requirement: Requirement,
    ledger: ResourceLedger,
    *,
    parsed: ParsedObservation | None,
    definitions: Mapping[int, CardDefinition],
    deck_profile: DeckProfile | None,
    transition_surface: TransitionSurface | None,
    controlled_deck_belief: ControlledDeckBelief | None,
) -> RequirementReachability:
    if requirement.quantity == 0:
        return _reachability(
            requirement,
            ReachabilityStatus.AVAILABLE_NOW,
            routes=(ReachabilityRoute.CURRENT_STATE,),
            evidence=("zero_quantity_requirement",),
        )
    count = ledger.query(requirement.resource_query)
    proven = count.proven_available
    possible = count.possibly_available
    if requirement.confidence < 1.0:
        return _reachability(
            requirement,
            ReachabilityStatus.UNKNOWN,
            possible=possible,
            evidence=("requirement_semantics_are_not_exact",),
            confidence=min(requirement.confidence, count.confidence),
        )
    available_now = _already_available_now(
        requirement,
        ledger,
        parsed=parsed,
    )
    if available_now is not None:
        return available_now
    if requirement.deadline == SemanticDeadline.BEFORE_PLAN_TERMINAL:
        return _reachability(
            requirement,
            ReachabilityStatus.UNKNOWN,
            possible=possible,
            evidence=("static_assessor_has_no_complete_line_proof",),
            confidence=min(requirement.confidence, count.confidence, 0.5),
        )
    transitions_allowed = requirement.deadline != SemanticDeadline.NOW

    if (
        requirement.use == RequirementUse.ACQUIRE_TO_HAND
        and transition_surface is not None
        and transitions_allowed
    ):
        direct = _direct_acquisition(requirement, transition_surface, definitions)
        if direct is not None:
            return direct
    if (
        requirement.use == RequirementUse.ACQUIRE_TO_HAND
        and controlled_deck_belief is not None
        and transitions_allowed
    ):
        guaranteed_draws = _guaranteed_natural_draws(requirement.deadline)
        draw_requirement = _draw_requirement_for_query(
            requirement,
            definitions=definitions,
            controlled_deck_belief=controlled_deck_belief,
        )
        if guaranteed_draws and draw_requirement is not None:
            estimate = probability_by_deadline(
                controlled_deck_belief,
                (draw_requirement,),
                guaranteed_draws=guaranteed_draws,
            )
            probability = (
                estimate.lower_probability,
                estimate.upper_probability,
            )
            estimate_evidence = (
                "controlled_deck_exact_natural_draw_model",
                f"guaranteed_natural_draws={guaranteed_draws}",
                f"enumerated_outcomes={estimate.enumerated_outcomes}",
                *estimate.diagnostics,
            )
            if estimate.exact and estimate.lower_probability == 1.0:
                return _reachability(
                    requirement,
                    ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                    guaranteed=requirement.quantity,
                    possible=requirement.quantity,
                    routes=(ReachabilityRoute.RAW_DRAW,),
                    evidence=estimate_evidence,
                    probability=probability,
                )
            if estimate.upper_probability > 0.0:
                return _reachability(
                    requirement,
                    ReachabilityStatus.PROBABILISTIC_BY_DEADLINE,
                    possible=requirement.quantity,
                    routes=(ReachabilityRoute.RAW_DRAW,),
                    evidence=estimate_evidence,
                    probability=probability,
                    confidence=(
                        1.0
                        if estimate.exact
                        else max(
                            0.0,
                            1.0
                            - estimate.upper_probability
                            + estimate.lower_probability,
                        )
                    ),
                )
    if requirement.use == RequirementUse.ACQUIRE_TO_HAND:
        if possible >= requirement.quantity and proven < requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.POSSIBLY_EXISTS,
                possible=possible,
                evidence=("possible_source_supply_without_proven_acquisition",),
                confidence=min(requirement.confidence, count.confidence),
            )
        if proven >= requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
                possible=possible,
                evidence=(
                    "source_resource_exists_without_supported_acquisition_route",
                    "static_provider_ir_route_evaluation_unsupported",
                ),
                confidence=min(requirement.confidence, count.confidence),
            )
        if count.confidence < 1.0:
            return _reachability(
                requirement,
                ReachabilityStatus.UNKNOWN,
                possible=possible,
                evidence=("acquisition_source_population_is_unbounded",),
                confidence=min(requirement.confidence, count.confidence),
            )
        if _deadline_is_current(requirement.deadline):
            return _reachability(
                requirement,
                ReachabilityStatus.UNREACHABLE_BY_DEADLINE,
                possible=possible,
                evidence=("no_supported_acquisition_route_or_source",),
            )
        return _reachability(
            requirement,
            ReachabilityStatus.UNKNOWN,
            possible=possible,
            evidence=("future_acquisition_route_is_not_proven",),
            confidence=0.5,
        )

    if requirement.use == RequirementUse.ATTACH_TO_POKEMON:
        partial_acquisition = (
            _partial_acquisition_route(requirement, transition_surface, definitions)
            if transition_surface is not None
            and transitions_allowed
            and isinstance(
                requirement.resource_query,
                (CardSetQuery, EvolutionPathQuery, EnergyResourceQuery),
            )
            else None
        )
        acquired = partial_acquisition[0] if partial_acquisition is not None else 0
        acquisition_routes = (
            partial_acquisition[1] if partial_acquisition is not None else ()
        )
        acquisition_dependencies = (
            partial_acquisition[2] if partial_acquisition is not None else ()
        )
        manual, manual_dependencies = (
            _manual_attachment_count(
                requirement,
                transition_surface,
                ledger,
                definitions,
            )
            if transition_surface is not None and transitions_allowed
            else (0, ())
        )
        if manual >= requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                guaranteed=manual,
                possible=manual,
                routes=(ReachabilityRoute.MANUAL_ATTACHMENT,),
                route_dependencies=manual_dependencies,
                dependencies=("unused_attachment_window",),
                evidence=("matching_current_cabt_attach_option",),
            )
        acceleration_possible, acceleration_count_exact = (
            _role_acceleration_is_possible(requirement, ledger)
        )
        acceleration_absence_proven = (
            deck_profile is not None
            and deck_profile.semantics_complete
            and acceleration_count_exact
            and not acceleration_possible
        )
        attachment_window = ledger.query(
            ActionWindowQuery(
                window=ActionWindow.ATTACHMENT,
                owner=_query_owner(requirement.resource_query),
            )
        )
        compatible_hand_supply = 0
        if isinstance(requirement.resource_query, EnergyResourceQuery):
            compatible_hand_supply = ledger.query(
                replace(
                    requirement.resource_query,
                    allowed_zones=frozenset({Zone.HAND}),
                )
            ).proven_available
        manual_quota_spent = any(
            evidence.code == "action_window_quota_used"
            for evidence in attachment_window.evidence
        )
        if acceleration_possible:
            return _reachability(
                requirement,
                ReachabilityStatus.UNKNOWN,
                guaranteed=manual,
                possible=max(possible, manual, acquired),
                routes=tuple(
                    dict.fromkeys(
                        (
                            *(
                                (ReachabilityRoute.MANUAL_ATTACHMENT,)
                                if manual
                                else ()
                            ),
                            *acquisition_routes,
                        )
                    )
                ),
                route_dependencies=(
                    *manual_dependencies,
                    *acquisition_dependencies,
                ),
                evidence=(
                    "generic_acceleration_role_is_not_a_route_proof",
                    "static_provider_ir_route_evaluation_unsupported",
                ),
                confidence=min(requirement.confidence, count.confidence, 0.5),
            )
        if (
            acceleration_absence_proven
            and _deadline_is_current(requirement.deadline)
            and (
                requirement.quantity > 1
                or compatible_hand_supply >= requirement.quantity
                or manual_quota_spent
            )
        ):
            return _reachability(
                requirement,
                ReachabilityStatus.UNREACHABLE_BY_DEADLINE,
                guaranteed=manual,
                possible=manual,
                routes=(
                    (ReachabilityRoute.MANUAL_ATTACHMENT,)
                    if manual
                    else ()
                ),
                route_dependencies=manual_dependencies,
                evidence=(
                    "manual_attachment_capacity_below_requirement",
                    "complete_profile_proves_no_acceleration_provider",
                ),
            )
        if partial_acquisition is not None:
            return _reachability(
                requirement,
                ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
                guaranteed=manual,
                possible=max(possible, manual, acquired),
                routes=tuple(
                    dict.fromkeys(
                        (
                            *(
                                (ReachabilityRoute.MANUAL_ATTACHMENT,)
                                if manual
                                else ()
                            ),
                            *acquisition_routes,
                        )
                    )
                ),
                route_dependencies=(
                    *manual_dependencies,
                    *acquisition_dependencies,
                ),
                evidence=(
                    "exact_acquisition_is_only_partial_attachment_progress",
                    "successor_attach_option_not_proven",
                ),
            )
        if possible >= requirement.quantity and proven < requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.POSSIBLY_EXISTS,
                possible=possible,
                evidence=(
                    "possible_hidden_supply_has_no_proven_legal_route",
                    "prize_blind_residual_is_not_deck_proof",
                ),
                confidence=min(requirement.confidence, count.confidence),
            )
        if proven > 0:
            return _reachability(
                requirement,
                ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
                possible=max(proven, possible),
                evidence=(
                    "resource_exists_but_supported_attachment_route_is_missing",
                    "static_provider_ir_route_evaluation_unsupported",
                ),
                confidence=min(requirement.confidence, count.confidence),
            )
        return _reachability(
            requirement,
            ReachabilityStatus.UNKNOWN,
            guaranteed=manual,
            possible=max(manual, possible),
            evidence=("future_attachment_or_provider_semantics_unbounded",),
            confidence=min(requirement.confidence, count.confidence, 0.5),
        )

    if requirement.use == RequirementUse.EVOLVE_POKEMON:
        partial_acquisition = (
            _partial_acquisition_route(requirement, transition_surface, definitions)
            if transition_surface is not None and transitions_allowed
            else None
        )
        direct, direct_dependencies = (
            _direct_evolution_count(
                requirement,
                transition_surface,
                ledger,
                definitions,
            )
            if transition_surface is not None and transitions_allowed
            else (0, ())
        )
        if direct >= requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                guaranteed=direct,
                possible=direct,
                routes=(ReachabilityRoute.EVOLUTION_OPTION,),
                route_dependencies=direct_dependencies,
                evidence=("matching_current_cabt_evolve_option",),
            )
        if partial_acquisition is not None:
            acquired, acquisition_routes, acquisition_dependencies = (
                partial_acquisition
            )
            return _reachability(
                requirement,
                ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
                possible=max(possible, acquired),
                routes=acquisition_routes,
                route_dependencies=acquisition_dependencies,
                evidence=(
                    "exact_acquisition_is_only_partial_evolution_progress",
                    "successor_evolve_option_not_proven",
                ),
            )
        if possible >= requirement.quantity and proven < requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.POSSIBLY_EXISTS,
                possible=possible,
                evidence=("evolution_identity_or_location_is_not_proven",),
                confidence=min(requirement.confidence, count.confidence),
            )
        if proven >= requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
                possible=possible,
                evidence=("evolution_cards_exist_without_matching_cabt_option",),
                confidence=min(requirement.confidence, count.confidence),
            )
        return _reachability(
            requirement,
            ReachabilityStatus.UNKNOWN,
            possible=possible,
            evidence=("future_evolution_route_is_not_currently_proven",),
            confidence=min(requirement.confidence, count.confidence, 0.5),
        )

    if requirement.use == RequirementUse.MOVE_TO_ACTIVE and parsed is not None:
        direct = _direct_movement(
            requirement,
            parsed,
            ledger,
            transition_surface,
        )
        if direct is not None and (
            transitions_allowed
            or direct.status == ReachabilityStatus.AVAILABLE_NOW
        ):
            return direct
        if _deadline_is_current(requirement.deadline) and count.confidence == 1.0:
            return _reachability(
                requirement,
                ReachabilityStatus.UNREACHABLE_BY_DEADLINE,
                evidence=("no_matching_current_cabt_movement_option",),
            )
        return _reachability(
            requirement,
            ReachabilityStatus.UNKNOWN,
            possible=possible,
            evidence=("future_movement_route_is_not_currently_proven",),
            confidence=min(requirement.confidence, count.confidence, 0.5),
        )

    if isinstance(requirement.resource_query, ActionWindowQuery):
        if count.confidence == 1.0 and proven >= requirement.quantity:
            return _reachability(
                requirement,
                ReachabilityStatus.AVAILABLE_NOW,
                guaranteed=proven,
                possible=possible,
                routes=(ReachabilityRoute.CURRENT_STATE,),
                evidence=("action_window_proven_open",),
            )
        if count.confidence < 1.0:
            return _reachability(
                requirement,
                ReachabilityStatus.UNKNOWN,
                possible=possible,
                evidence=("action_window_state_unknown",),
                confidence=count.confidence,
            )
        if _deadline_is_current(requirement.deadline):
            return _reachability(
                requirement,
                ReachabilityStatus.UNREACHABLE_BY_DEADLINE,
                possible=possible,
                evidence=("action_window_proven_closed",),
            )
        return _reachability(
            requirement,
            ReachabilityStatus.UNKNOWN,
            possible=possible,
            evidence=("future_action_window_reset_not_proven",),
            confidence=0.5,
        )

    if possible >= requirement.quantity:
        return _reachability(
            requirement,
            ReachabilityStatus.POSSIBLY_EXISTS,
            possible=possible,
            evidence=(
                "resource_identity_or_hidden_location_is_not_proven",
                "prize_blind_residual_is_not_deck_proof",
            ),
            confidence=count.confidence,
        )
    if count.confidence < 1.0:
        return _reachability(
            requirement,
            ReachabilityStatus.UNKNOWN,
            possible=possible,
            evidence=("resource_population_is_not_bounded",),
            confidence=count.confidence,
        )
    if _deadline_is_current(requirement.deadline):
        return _reachability(
            requirement,
            ReachabilityStatus.UNREACHABLE_BY_DEADLINE,
            possible=possible,
            evidence=("exact_resource_count_below_requirement",),
        )
    return _reachability(
        requirement,
        ReachabilityStatus.UNKNOWN,
        possible=possible,
        evidence=("future_acquisition_routes_not_proven",),
        confidence=0.5,
    )


def assess_requirement_reachability(
    requirement: Requirement,
    ledger: ResourceLedger,
    *,
    parsed: ParsedObservation | None = None,
    definitions: CardDefinitionIndex | Mapping[int, CardDefinition] | None = None,
    deck_profile: DeckProfile | None = None,
    transition_surface: TransitionSurface | None = None,
    controlled_deck_belief: ControlledDeckBelief | None = None,
) -> RequirementReachability:
    """Project current evidence onto a symbolic deadline without simulating.

    Only concrete current CABT options create route guarantees.  Printed role
    tags and exact-profile residual counts remain uncertainty evidence until a
    control-flow-aware provider evaluator exists.
    """

    cards = _definition_mapping(definitions)
    if (
        transition_surface is None
        and parsed is not None
        and parsed.actionable_prompt is not None
    ):
        transition_surface = build_transition_surface(
            parsed,
            deck_profile=deck_profile,
        )
    candidates = [
        _assess_single_query(
            replace(requirement, alternatives=(), reachability=None),
            ledger,
            parsed=parsed,
            definitions=cards,
            deck_profile=deck_profile,
            transition_surface=transition_surface,
            controlled_deck_belief=controlled_deck_belief,
        )
    ]
    for alternative in requirement.alternatives:
        candidates.append(
            _assess_single_query(
                replace(
                    requirement,
                    resource_query=alternative,
                    alternatives=(),
                    reachability=None,
                ),
                ledger,
                parsed=parsed,
                definitions=cards,
                deck_profile=deck_profile,
                transition_surface=transition_surface,
                controlled_deck_belief=controlled_deck_belief,
            )
        )
    return max(
        candidates,
        key=lambda item: (
            reachability_selection_strength(item.status),
            item.guaranteed_quantity,
            item.possible_quantity,
            item.confidence,
        ),
    )


def _requirement(
    *,
    prefix: str,
    query: ResourceQuery,
    quantity: int,
    constraint: str,
    deadline: SemanticDeadline,
    consumed: bool = True,
    confidence: float = 1.0,
    use: RequirementUse = RequirementUse.PRESENT,
    target: CardReference | None = None,
) -> Requirement:
    payload = {
        "query": _canonical_identity(query),
        "quantity": quantity,
        "constraint": constraint,
        "deadline": deadline.value,
        "use": use.value,
        "target": _canonical_identity(target) if target is not None else None,
    }
    return Requirement(
        requirement_id=_stable_id(prefix, payload),
        resource_query=query,
        quantity=quantity,
        location_or_state_constraint=constraint,
        deadline=deadline,
        reusable_or_consumed=(
            Consumption.CONSUMED if consumed else Consumption.REUSABLE
        ),
        confidence=confidence,
        use=use,
        target=target,
    )


def _energy_query_for_state(state: AttackState) -> EnergyResourceQuery:
    typed = frozenset(
        unit
        for unit in state.route.energy.required_units
        if isinstance(unit, EnergyType)
    )
    if not typed:
        typed = frozenset(EnergyType)
    return EnergyResourceQuery(
        energy_types=typed,
        quantity_basis=QuantityBasis.EFFECTIVE_UNITS,
        owner=state.actor,
        allowed_zones=frozenset(
            {state.route.board_pokemon.position.zone}
        ),
    )


def _plan_status(
    requirements: tuple[Requirement, ...],
    ledger: ResourceLedger,
    alternative_groups: tuple[tuple[str, ...], ...] = (),
) -> PlanStatus:
    if not requirements:
        return PlanStatus.SATISFIED
    status_by_id = {
        requirement.requirement_id: _obligation_status(requirement, ledger)
        for requirement in requirements
    }
    alternative_ids = {
        requirement_id
        for group in alternative_groups
        for requirement_id in group
    }
    alternative_strength = {
        ObligationStatus.IMPOSSIBLE: 0,
        ObligationStatus.UNKNOWN: 1,
        ObligationStatus.AT_RISK: 2,
        ObligationStatus.MISSING: 3,
        ObligationStatus.SATISFIED: 4,
    }
    statuses = [
        status
        for requirement_id, status in status_by_id.items()
        if requirement_id not in alternative_ids
    ]
    statuses.extend(
        max(
            (status_by_id[requirement_id] for requirement_id in group),
            key=alternative_strength.__getitem__,
        )
        for group in alternative_groups
    )
    if any(status == ObligationStatus.IMPOSSIBLE for status in statuses):
        return PlanStatus.IMPOSSIBLE
    if all(status == ObligationStatus.SATISFIED for status in statuses):
        return PlanStatus.SATISFIED
    if any(status == ObligationStatus.UNKNOWN for status in statuses):
        return PlanStatus.UNKNOWN
    if any(status == ObligationStatus.AT_RISK for status in statuses):
        return PlanStatus.AT_RISK
    return PlanStatus.FEASIBLE


def build_plans(
    parsed: ParsedObservation,
    *,
    attack_states: tuple[AttackState, ...],
    prize_routes: tuple[PrizeRoute, ...],
    ledger: ResourceLedger,
    actor: PlayerIndex,
    deck_profile: DeckProfile | None = None,
    definitions: CardDefinitionIndex | Mapping[int, CardDefinition] | None = None,
    transition_surface: TransitionSurface | None = None,
    controlled_deck_belief: ControlledDeckBelief | None = None,
) -> tuple[Plan, ...]:
    plans: list[Plan] = []
    snapshot = parsed.snapshot
    actor_route = next(
        (route for route in prize_routes if route.actor == actor),
        None,
    )
    win_candidate: tuple[AttackState, tuple[Requirement, ...]] | None = None

    for state in attack_states:
        if state.actor != actor:
            continue
        target = state.route.board_pokemon.reference
        requirements: list[Requirement] = []
        missing = state.missing_energy_units
        if missing is None:
            requirements.append(
                _requirement(
                    prefix="energy",
                    query=_energy_query_for_state(state),
                    quantity=1,
                    constraint="attack energy compatibility is uncertain",
                    deadline=(
                        SemanticDeadline.BEFORE_CURRENT_ATTACK
                        if state.timing == "current"
                        else SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                    ),
                    confidence=0.5,
                    use=RequirementUse.ATTACH_TO_POKEMON,
                    target=target,
                )
            )
        elif missing > 0:
            unmet_units = state.route.energy.unmet_units
            typed_counts = Counter(
                unit
                for unit in (unmet_units or ())
                if isinstance(unit, EnergyType)
            )
            energy_groups = (
                tuple(
                    sorted(
                        typed_counts.items(),
                        key=lambda item: item[0].value,
                    )
                )
                if typed_counts and sum(typed_counts.values()) == missing
                else ((None, missing),)
            )
            for required_type, required_count in energy_groups:
                required_label = (
                    required_type.name
                    if required_type is not None
                    else "compatible"
                )
                requirements.append(
                    _requirement(
                        prefix="energy-card",
                        query=EnergyResourceQuery(
                            energy_types=(
                                frozenset({required_type})
                                if required_type is not None
                                else frozenset(EnergyType)
                            ),
                            quantity_basis=QuantityBasis.PHYSICAL_CARDS,
                            owner=actor,
                            # A face-up Prize card cannot pay a cost due before
                            # the current attack; it only becomes accessible
                            # after a knockout.
                            allowed_zones=(
                                frozenset({Zone.HAND, Zone.DECK, Zone.UNKNOWN})
                                if state.timing == "current"
                                else frozenset(
                                    {
                                        Zone.HAND,
                                        Zone.DECK,
                                        Zone.PRIZE,
                                        Zone.UNKNOWN,
                                    }
                                )
                            ),
                        ),
                        quantity=required_count,
                        constraint=(
                            f"attach {required_count} "
                            f"{required_label} "
                            "unit(s) to "
                            f"{state.route.board_pokemon.reference}"
                        ),
                        deadline=(
                            SemanticDeadline.BEFORE_CURRENT_ATTACK
                            if state.timing == "current"
                            else SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                        ),
                        confidence=(1.0 if required_type is not None else 0.5),
                        use=RequirementUse.ATTACH_TO_POKEMON,
                        target=target,
                    )
                )
            multiple_current_units = state.timing == "current" and missing > 1
            acceleration_possible = False
            acceleration_absence_proven = False
            if multiple_current_units:
                acceleration = ledger.query(
                    MechanicRoleQuery(
                        role=MechanicRole.ENERGY_ACCELERATION,
                        owner=actor,
                        allowed_zones=frozenset(
                            {Zone.HAND, Zone.ACTIVE, Zone.BENCH}
                        ),
                    )
                )
                acceleration_possible = acceleration.possibly_available > 0
                acceleration_absence_proven = (
                    deck_profile is not None
                    and deck_profile.semantics_complete
                    and acceleration.confidence == 1.0
                    and not acceleration_possible
                )
            requirements.append(
                _requirement(
                    prefix="attach-window",
                    query=ActionWindowQuery(
                        window=ActionWindow.ATTACHMENT,
                        owner=actor,
                    ),
                    quantity=(
                        missing if state.timing == "current" else min(1, missing)
                    ),
                    constraint=(
                        "multiple current-turn Energy units require exact "
                        "acceleration proof"
                        if multiple_current_units
                        else "manual attachment window remains available"
                    ),
                    deadline=(
                        SemanticDeadline.BEFORE_CURRENT_ATTACK
                        if state.timing == "current"
                        else SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                    ),
                    # Role evidence can show that acceleration might exist,
                    # but it does not prove the number/timing of attachments.
                    # Keep such a plan UNKNOWN; without even that evidence,
                    # one manual window cannot satisfy multiple units.
                    confidence=(
                        1.0
                        if not multiple_current_units
                        or acceleration_absence_proven
                        else 0.5
                    ),
                    use=RequirementUse.ATTACH_TO_POKEMON,
                    target=target,
                )
            )
        if state.required_evolution_cards:
            requirements.append(
                _requirement(
                    prefix="evolution",
                    query=EvolutionPathQuery(
                        target_card_ids=frozenset(
                            state.required_evolution_cards
                        ),
                        compatible_stage=None,
                        owner=actor,
                        allowed_zones=frozenset(
                            {Zone.HAND, Zone.DECK, Zone.PRIZE, Zone.UNKNOWN}
                        ),
                    ),
                    quantity=len(state.required_evolution_cards),
                    constraint="compatible evolution path remains accessible",
                    deadline=SemanticDeadline.BY_START_OF_OUR_NEXT_TURN,
                    use=RequirementUse.EVOLVE_POKEMON,
                    target=target,
                )
            )
        if state.route.requires_promotion:
            requirements.append(
                _requirement(
                    prefix="movement",
                    query=ActionWindowQuery(
                        window=ActionWindow.RETREAT,
                        owner=actor,
                    ),
                    quantity=1,
                    constraint="attacker can reach the Active position",
                    deadline=(
                        SemanticDeadline.BEFORE_CURRENT_ATTACK
                        if state.timing == "current"
                        else SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                    ),
                    use=RequirementUse.MOVE_TO_ACTIVE,
                    target=target,
                )
            )

        plan_kind = (
            PlanKind.ATTACK_THIS_TURN
            if state.timing == "current"
            else PlanKind.PREPARE_NEXT_ATTACKER
        )
        plan_requirements = tuple(
            replace(
                requirement,
                reachability=assess_requirement_reachability(
                    requirement,
                    ledger,
                    parsed=parsed,
                    definitions=definitions,
                    deck_profile=deck_profile,
                    transition_surface=transition_surface,
                    controlled_deck_belief=controlled_deck_belief,
                ),
            )
            for requirement in requirements
        )
        matching_prize_routes = tuple(
            route
            for route in (
                actor_route.attack_target_routes
                if actor_route is not None
                else ()
            )
            if route.attacker == target
            and route.attack_id == state.route.attack_id
            and route.attack_index == state.route.attack_index
        )
        payload = {
            "kind": plan_kind.value,
            "actor": int(actor),
            "target": repr(target),
            "attack": state.route.attack_id,
            "requirements": [
                requirement.requirement_id
                for requirement in plan_requirements
            ],
        }
        plans.append(
            Plan(
                plan_id=_stable_id("plan", payload),
                kind=plan_kind,
                actor=actor,
                target_entities=(
                    f"card:{target.card_id}:serial:{target.serial}",
                    f"attack:{state.route.attack_id}",
                ),
                goal_predicate=(
                    f"use attack {state.route.attack_name!r} "
                    f"from card {state.route.attack_card_id}"
                ),
                deadline=(
                    SemanticDeadline.BY_END_OF_CURRENT_TURN
                    if state.timing == "current"
                    else SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                ),
                requirements=plan_requirements,
                alternative_groups=(),
                expected_prizes=(
                    max(
                        (
                            route.prize_value
                            for route in matching_prize_routes
                            if route.attacks_required_lower_bound == 1
                        ),
                        default=0,
                    )
                ),
                failure_consequence=(
                    "miss current productive attack"
                    if state.timing == "current"
                    else "next attacker misses readiness deadline"
                ),
                confidence=state.confidence,
                evidence=(
                    f"printed_damage={state.route.base_damage}",
                    f"energy_ready={state.printed_ready}",
                    f"evolution_steps={state.route.evolution_steps}",
                ),
                status=_plan_status(plan_requirements, ledger),
            )
        )
        for prize_route in matching_prize_routes:
            route_requirements = list(plan_requirements)
            if prize_route.requires_gust:
                gust = _requirement(
                    prefix="gust-target",
                    query=MechanicRoleQuery(
                        role=MechanicRole.GUST,
                        owner=actor,
                        allowed_zones=frozenset(
                            {Zone.HAND, Zone.ACTIVE, Zone.BENCH}
                        ),
                    ),
                    quantity=1,
                    constraint=(
                        "move the specific Benched target Active before "
                        f"attack: card {prize_route.target.card_id}"
                    ),
                    deadline=(
                        SemanticDeadline.BEFORE_CURRENT_ATTACK
                        if state.timing == "current"
                        else SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                    ),
                    confidence=0.5,
                    use=RequirementUse.MOVE_TO_ACTIVE,
                    target=prize_route.target,
                )
                route_requirements.append(
                    replace(
                        gust,
                        reachability=assess_requirement_reachability(
                            gust,
                            ledger,
                            parsed=parsed,
                            definitions=definitions,
                            deck_profile=deck_profile,
                            transition_surface=transition_surface,
                            controlled_deck_belief=controlled_deck_belief,
                        ),
                    )
                )
            route_requirement_tuple = tuple(route_requirements)
            route_deadline = (
                SemanticDeadline.BY_END_OF_CURRENT_TURN
                if state.timing == "current"
                and prize_route.attacks_required_lower_bound == 1
                else SemanticDeadline.BEFORE_PLAN_TERMINAL
            )
            plans.append(
                Plan(
                    plan_id=_stable_id(
                        "plan",
                        {
                            "kind": PlanKind.TAKE_PRIZES.value,
                            "actor": int(actor),
                            "route": prize_route.route_id,
                            "requirements": tuple(
                                item.requirement_id
                                for item in route_requirement_tuple
                            ),
                        },
                    ),
                    kind=PlanKind.TAKE_PRIZES,
                    actor=actor,
                    target_entities=(
                        f"attacker:{target.card_id}:serial:{target.serial}",
                        f"attack:{state.route.attack_id}:index:{state.route.attack_index}",
                        (
                            f"prize-target:{prize_route.target.card_id}:"
                            f"serial:{prize_route.target.serial}"
                        ),
                        prize_route.route_id,
                    ),
                    goal_predicate=(
                        f"use {state.route.attack_name!r} against the specific "
                        f"visible card {prize_route.target.card_id} target"
                    ),
                    deadline=route_deadline,
                    requirements=route_requirement_tuple,
                    alternative_groups=(),
                    expected_prizes=prize_route.prize_value,
                    failure_consequence="lose this attack-target Prize route",
                    confidence=prize_route.confidence,
                    evidence=(
                        *prize_route.evidence,
                        (
                            "printed_damage_interval="
                            f"{prize_route.printed_damage_interval}"
                        ),
                        f"attacks_required={prize_route.attacks_required_lower_bound}",
                        f"requires_gust={prize_route.requires_gust}",
                        f"requires_attacker_movement={prize_route.requires_attacker_movement}",
                        f"follow_up_ready={prize_route.follow_up_ready}",
                        *prize_route.self_costs,
                    ),
                    status=_plan_status(route_requirement_tuple, ledger),
                )
            )
        if (
            win_candidate is None
            and state.timing == "current"
            and state.productive
        ):
            win_candidate = (state, plan_requirements)

    if (
        win_candidate is not None
        and actor_route is not None
        and actor_route.prizes_required > 0
    ):
        state, win_requirements = win_candidate
        opponent_targets = tuple(
            target
            for target in ledger.prize_targets
            if target.owner != actor
        )
        one_attack_route = _visible_route(
            actor=actor,
            prizes_required=actor_route.prizes_required,
            targets=opponent_targets,
            damage=state.route.effective_damage,
        )
        if (
            one_attack_route.attack_count_lower_bound == 1
            and one_attack_route.complete_over_visible_targets
        ):
            target = state.route.board_pokemon.reference
            plans.append(
                Plan(
                    plan_id=_stable_id(
                        "plan",
                        {
                            "kind": PlanKind.WIN_NOW.value,
                            "actor": int(actor),
                            "target": repr(target),
                            "attack": state.route.attack_id,
                        },
                    ),
                    kind=PlanKind.WIN_NOW,
                    actor=actor,
                    target_entities=(
                        f"card:{target.card_id}:serial:{target.serial}",
                        f"attack:{state.route.attack_id}",
                    ),
                    goal_predicate=(
                        f"take the final {actor_route.prizes_required} "
                        f"Prize(s) with attack "
                        f"{state.route.attack_name!r} this turn"
                    ),
                    deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
                    requirements=win_requirements,
                    alternative_groups=(),
                    expected_prizes=actor_route.prizes_required,
                    failure_consequence="miss an available immediate win",
                    # Printed damage and printed Prize worth are hypothesis
                    # evidence, never proof: the immediate-win oracle owns
                    # exactness via an executed CABT successor, so this plan
                    # is always explicitly uncertain.
                    confidence=min(
                        state.confidence,
                        one_attack_route.confidence,
                        0.5,
                    ),
                    evidence=(
                        "printed_only_hypothesis",
                        f"printed_damage={state.route.base_damage}",
                        f"prizes_required={actor_route.prizes_required}",
                    ),
                    status=_plan_status(win_requirements, ledger),
                )
            )

    survival = board_survival_facts(parsed, player_index=actor)
    if survival is not None:
        survival_requirement = _requirement(
            prefix="survival-board",
            query=BoardPresenceQuery(
                owner=actor,
                allowed_zones=frozenset({Zone.BENCH}),
            ),
            quantity=1,
            constraint="retain a second Pokémon if the Active is Knocked Out",
            deadline=SemanticDeadline.BEFORE_OPPONENT_ATTACK,
            consumed=False,
        )
        survival_requirements = (
            ()
            if survival.bench_occupied > 0
            else (
                replace(
                    survival_requirement,
                    reachability=assess_requirement_reachability(
                        survival_requirement,
                        ledger,
                        parsed=parsed,
                        definitions=definitions,
                        deck_profile=deck_profile,
                        transition_surface=transition_surface,
                        controlled_deck_belief=controlled_deck_belief,
                    ),
                ),
            )
        )
        plans.append(
            Plan(
                plan_id=_stable_id(
                    "plan",
                    {
                        "kind": PlanKind.SURVIVE_OPPONENT_REPLY.value,
                        "actor": int(actor),
                    },
                ),
                kind=PlanKind.SURVIVE_OPPONENT_REPLY,
                actor=actor,
                target_entities=("own_board",),
                goal_predicate="retain a legal board after the next knockout",
                deadline=SemanticDeadline.BEFORE_OPPONENT_ATTACK,
                requirements=survival_requirements,
                alternative_groups=(),
                expected_prizes=0,
                failure_consequence="lose by having no Pokémon in play",
                confidence=1.0,
                evidence=(
                    f"active_occupied={survival.active_occupied}",
                    f"bench_occupied={survival.bench_occupied}",
                ),
                status=(
                    PlanStatus.SATISFIED
                    if survival.bench_occupied > 0
                    else _plan_status(survival_requirements, ledger)
                ),
            )
        )

    actor_view = snapshot.player(actor) if snapshot is not None else None
    opposing_actor = PlayerIndex(1 - int(actor))
    opposing_view = (
        snapshot.player(opposing_actor) if snapshot is not None else None
    )
    active = actor_view.active if actor_view is not None else None
    bench_count = (
        sum(item is not None for item in actor_view.bench)
        if actor_view is not None
        else 0
    )
    if active is not None:
        active_id = f"card:{active.card_id}:serial:{active.serial}"
        plans.append(
            Plan(
                plan_id=_stable_id(
                    "plan",
                    {
                        "kind": PlanKind.PRESERVE_ATTACKER.value,
                        "actor": int(actor),
                        "active_card": active.card_id,
                    },
                ),
                kind=PlanKind.PRESERVE_ATTACKER,
                actor=actor,
                target_entities=(active_id, "branch:preserve"),
                goal_predicate="preserve the current attacker through the next reply",
                deadline=SemanticDeadline.BEFORE_OPPONENT_ATTACK,
                requirements=(),
                alternative_groups=(),
                expected_prizes=0,
                failure_consequence="lose the current attacker and its attached resources",
                confidence=0.5,
                evidence=(
                    "current_attacker_visible",
                    "opponent_attack_execution_not_proven",
                    f"current_hp={active.hp}",
                ),
                status=PlanStatus.UNKNOWN,
            )
        )
        if bench_count:
            plans.append(
                Plan(
                    plan_id=_stable_id(
                        "plan",
                        {
                            "kind": PlanKind.SACRIFICE_ATTACKER.value,
                            "actor": int(actor),
                            "active_card": active.card_id,
                        },
                    ),
                    kind=PlanKind.SACRIFICE_ATTACKER,
                    actor=actor,
                    target_entities=(active_id, "branch:deliberate-sacrifice"),
                    goal_predicate=(
                        "permit the current attacker to be lost while retaining "
                        "a legal follow-up board"
                    ),
                    deadline=SemanticDeadline.BEFORE_OPPONENT_ATTACK,
                    requirements=(),
                    alternative_groups=(),
                    expected_prizes=0,
                    failure_consequence="expose the board without a follow-up attacker",
                    confidence=0.5,
                    evidence=(
                        "deliberate_sacrifice_is_a_revisable_route",
                        f"bench_occupied={bench_count}",
                    ),
                    status=PlanStatus.UNKNOWN,
                )
            )

    status_locked = bool(actor_view is not None and actor_view.statuses)
    if status_locked and active is not None:
        escape_requirements = tuple(
            replace(
                requirement,
                reachability=assess_requirement_reachability(
                    requirement,
                    ledger,
                    parsed=parsed,
                    definitions=definitions,
                    deck_profile=deck_profile,
                    transition_surface=transition_surface,
                    controlled_deck_belief=controlled_deck_belief,
                ),
            )
            for role, constraint in (
                (
                    MechanicRole.STATUS_RECOVERY,
                    "clear the visible status from the locked Active",
                ),
                (
                    MechanicRole.SWITCH_SELF,
                    "switch the visibly locked Active to the Bench",
                ),
                (
                    MechanicRole.RETREAT_SUPPORT,
                    "retreat the visibly locked Active",
                ),
            )
            for requirement in (
                _requirement(
                    prefix=f"escape-lock-{role.value}",
                    query=MechanicRoleQuery(
                        role=role,
                        owner=actor,
                        allowed_zones=frozenset(
                            {Zone.HAND, Zone.ACTIVE, Zone.BENCH}
                        ),
                    ),
                    quantity=1,
                    constraint=constraint,
                    deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                    confidence=0.5,
                ),
            )
        )
        escape_alternatives = (
            tuple(item.requirement_id for item in escape_requirements),
        )
        plans.append(
            Plan(
                plan_id=_stable_id(
                    "plan",
                    {"kind": PlanKind.ESCAPE_LOCK.value, "actor": int(actor)},
                ),
                kind=PlanKind.ESCAPE_LOCK,
                actor=actor,
                target_entities=(
                    f"card:{active.card_id}:serial:{active.serial}",
                    *(f"status:{status.value}" for status in actor_view.statuses),
                ),
                goal_predicate="restore a legal productive attack route",
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                requirements=escape_requirements,
                alternative_groups=escape_alternatives,
                expected_prizes=0,
                failure_consequence="remain under the visible Active lock",
                confidence=0.5,
                evidence=("visible_active_status_lock",),
                status=_plan_status(
                    escape_requirements,
                    ledger,
                    escape_alternatives,
                ),
            )
        )

    actor_roles = {
        item.role
        for item in (deck_profile.role_evidence if deck_profile is not None else ())
        if item.is_positive_capability
    }
    denial_roles = (
        MechanicRole.RESOURCE_DENIAL,
        MechanicRole.ATTACK_LOCK,
        MechanicRole.MOVEMENT_LOCK,
        MechanicRole.HAND_DISRUPTION,
        MechanicRole.DECK_DISRUPTION,
    )
    available_denial_roles = tuple(
        role for role in denial_roles if role in actor_roles
    )
    if available_denial_roles:
        denial_requirements = tuple(
            replace(
                requirement,
                reachability=assess_requirement_reachability(
                    requirement,
                    ledger,
                    parsed=parsed,
                    definitions=definitions,
                    deck_profile=deck_profile,
                    transition_surface=transition_surface,
                    controlled_deck_belief=controlled_deck_belief,
                ),
            )
            for role in available_denial_roles
            for requirement in (
                _requirement(
                    prefix=f"deny-opponent-attack-{role.value}",
                    query=MechanicRoleQuery(
                        role=role,
                        owner=actor,
                        allowed_zones=frozenset(
                            {Zone.HAND, Zone.ACTIVE, Zone.BENCH}
                        ),
                    ),
                    quantity=1,
                    constraint=(
                        f"use {role.value} to remove or lock every next "
                        "productive attack route"
                    ),
                    deadline=SemanticDeadline.BEFORE_OPPONENT_ATTACK,
                    confidence=0.5,
                ),
            )
        )
        denial_alternatives = (
            (tuple(item.requirement_id for item in denial_requirements),)
            if len(denial_requirements) > 1
            else ()
        )
        plans.append(
            Plan(
                plan_id=_stable_id(
                    "plan",
                    {
                        "kind": PlanKind.DENY_OPPONENT_ATTACK.value,
                        "actor": int(actor),
                        "roles": tuple(role.value for role in available_denial_roles),
                    },
                ),
                kind=PlanKind.DENY_OPPONENT_ATTACK,
                actor=actor,
                target_entities=("opponent_productive_attack_routes",),
                goal_predicate="deny the opponent's next productive attack",
                deadline=SemanticDeadline.BEFORE_OPPONENT_ATTACK,
                requirements=denial_requirements,
                alternative_groups=denial_alternatives,
                expected_prizes=0,
                failure_consequence="opponent retains a productive attack route",
                confidence=0.5,
                evidence=tuple(
                    f"deck_capability:{role.value}"
                    for role in available_denial_roles
                ),
                status=_plan_status(
                    denial_requirements,
                    ledger,
                    denial_alternatives,
                ),
            )
        )

    own_deck_count = actor_view.deck_count if actor_view is not None else None
    if own_deck_count is not None and own_deck_count <= 2:
        plans.append(
            Plan(
                plan_id=_stable_id(
                    "plan",
                    {"kind": PlanKind.AVOID_DECK_OUT.value, "actor": int(actor)},
                ),
                kind=PlanKind.AVOID_DECK_OUT,
                actor=actor,
                target_entities=("own_deck",),
                goal_predicate="retain a legal card for every forced future draw",
                deadline=SemanticDeadline.BEFORE_PLAN_TERMINAL,
                requirements=(),
                alternative_groups=(),
                expected_prizes=0,
                failure_consequence="lose to a forced draw from an empty deck",
                confidence=1.0,
                evidence=(f"visible_deck_count={own_deck_count}",),
                status=(
                    PlanStatus.IMPOSSIBLE
                    if own_deck_count == 0
                    else PlanStatus.AT_RISK
                ),
            )
        )

    opponent_deck_count = (
        opposing_view.deck_count if opposing_view is not None else None
    )
    if (
        opponent_deck_count is not None
        and opponent_deck_count <= 3
        and available_denial_roles
    ):
        plans.append(
            Plan(
                plan_id=_stable_id(
                    "plan",
                    {
                        "kind": PlanKind.RESOURCE_EXHAUSTION.value,
                        "actor": int(actor),
                    },
                ),
                kind=PlanKind.RESOURCE_EXHAUSTION,
                actor=actor,
                target_entities=("opponent_deck", "multi_turn_control"),
                goal_predicate=(
                    "exhaust opponent draw, Energy, movement, and recovery routes "
                    "while retaining our survival source"
                ),
                deadline=SemanticDeadline.BEFORE_PLAN_TERMINAL,
                requirements=(),
                alternative_groups=(),
                expected_prizes=0,
                failure_consequence="opponent replenishes a productive route",
                confidence=0.5,
                evidence=(
                    f"visible_opponent_deck_count={opponent_deck_count}",
                    "requires_control_projection_and_survival_compatibility",
                ),
                status=PlanStatus.UNKNOWN,
            )
        )

    # Do not synthesize WIN_NOW from printed damage or printed Prize worth.
    # Runtime modifiers can change either.  A hard immediate-win fact is
    # created only from an actually executed CABT successor.

    probability_annotated = tuple(
        replace(
            plan,
            deadline_probability=estimate_plan_deadline_probability(
                plan.requirements,
                controlled_deck_belief=controlled_deck_belief,
                definitions=definitions,
            ),
        )
        if controlled_deck_belief is not None
        else plan
        for plan in plans
    )
    return tuple(
        sorted(
            probability_annotated,
            key=lambda plan: (
                {
                    PlanKind.WIN_NOW: 0,
                    PlanKind.TAKE_PRIZES: 1,
                    PlanKind.ATTACK_THIS_TURN: 2,
                    PlanKind.PREPARE_NEXT_ATTACKER: 3,
                    PlanKind.SURVIVE_OPPONENT_REPLY: 4,
                }.get(plan.kind, 10),
                plan.status.value,
                tuple(
                    _normalize_serial_token_for_sort(item)
                    for item in plan.target_entities
                ),
                plan.goal_predicate,
                plan.plan_id,
            ),
        )
    )


def _obligation_status(
    requirement: Requirement,
    ledger: ResourceLedger,
) -> ObligationStatus:
    if requirement.reachability is not None:
        return {
            ReachabilityStatus.AVAILABLE_NOW: ObligationStatus.SATISFIED,
            ReachabilityStatus.GUARANTEED_BY_DEADLINE: ObligationStatus.MISSING,
            ReachabilityStatus.PROBABILISTIC_BY_DEADLINE: ObligationStatus.AT_RISK,
            ReachabilityStatus.POSSIBLY_EXISTS: ObligationStatus.UNKNOWN,
            ReachabilityStatus.EXISTS_WITHOUT_ROUTE: ObligationStatus.UNKNOWN,
            ReachabilityStatus.UNREACHABLE_BY_DEADLINE: ObligationStatus.IMPOSSIBLE,
            ReachabilityStatus.UNKNOWN: ObligationStatus.UNKNOWN,
        }[requirement.reachability.status]
    if requirement.confidence < 1.0:
        return ObligationStatus.UNKNOWN
    primary = ledger.query(requirement.resource_query)
    alternatives = tuple(ledger.query(query) for query in requirement.alternatives)
    counts = (primary, *alternatives)
    if any(
        count.confidence == 1.0
        and count.proven_available >= requirement.quantity
        for count in counts
    ):
        return ObligationStatus.SATISFIED
    if any(
        count.confidence < 1.0
        and count.possibly_available >= requirement.quantity
        for count in counts
    ):
        return ObligationStatus.UNKNOWN
    if any(count.possibly_available >= requirement.quantity for count in counts):
        return ObligationStatus.AT_RISK
    if any(count.confidence < 1.0 for count in counts):
        return ObligationStatus.UNKNOWN
    if requirement.deadline in {
        SemanticDeadline.NOW,
        SemanticDeadline.BEFORE_CURRENT_ATTACK,
    }:
        return ObligationStatus.IMPOSSIBLE
    return ObligationStatus.MISSING


def build_obligations(
    plans: tuple[Plan, ...],
    ledger: ResourceLedger,
) -> tuple[Obligation, ...]:
    requirement_to_plans: dict[str, list[str]] = {}
    for plan in plans:
        for requirement in plan.requirements:
            requirement_to_plans.setdefault(
                requirement.requirement_id,
                [],
            ).append(plan.plan_id)

    obligations: list[Obligation] = []
    for plan in plans:
        for requirement in plan.requirements:
            count = ledger.query(requirement.resource_query)
            status = _obligation_status(requirement, ledger)
            urgency = {
                SemanticDeadline.NOW: 1.0,
                SemanticDeadline.BEFORE_CURRENT_ATTACK: 0.95,
                SemanticDeadline.BY_END_OF_CURRENT_TURN: 0.85,
                SemanticDeadline.BEFORE_OPPONENT_ATTACK: 0.75,
                SemanticDeadline.BY_START_OF_OUR_NEXT_TURN: 0.6,
                SemanticDeadline.BEFORE_PLAN_TERMINAL: 0.4,
            }[requirement.deadline]
            resources = tuple(
                sorted(
                    {
                        (
                            f"card:{evidence.card_id}"
                            if evidence.card_id is not None
                            else evidence.code
                        )
                        for evidence in count.evidence
                    } |
                    {
                        dependency.provider_id
                        for dependency in (
                            requirement.reachability.route_dependencies
                            if requirement.reachability is not None
                            else ()
                        )
                    }
                )
            )
            obligations.append(
                Obligation(
                    obligation_id=_stable_id(
                        "obligation",
                        {
                            "plan": plan.plan_id,
                            "requirement": requirement.requirement_id,
                        },
                    ),
                    plan_id=plan.plan_id,
                    requirement_id=requirement.requirement_id,
                    status=status,
                    urgency=urgency,
                    completion_value=(
                        1.0
                        if plan.kind == PlanKind.WIN_NOW
                        else 0.8
                        if plan.kind == PlanKind.ATTACK_THIS_TURN
                        else 0.6
                    ),
                    failure_cost=(
                        1.0
                        if plan.kind
                        in {
                            PlanKind.WIN_NOW,
                            PlanKind.SURVIVE_OPPONENT_REPLY,
                        }
                        else 0.7
                    ),
                    satisfying_resources=resources,
                    competing_plans=tuple(
                        candidate
                        for candidate in requirement_to_plans.get(
                            requirement.requirement_id,
                            (),
                        )
                        if candidate != plan.plan_id
                    ),
                    evidence=tuple(
                        dict.fromkeys(
                            (
                                *(evidence.code for evidence in count.evidence),
                                *(
                                    requirement.reachability.evidence
                                    if requirement.reachability is not None
                                    else ()
                                ),
                            )
                        )
                    ),
                    confidence=min(
                        requirement.confidence,
                        count.confidence,
                        (
                            requirement.reachability.confidence
                            if requirement.reachability is not None
                            else 1.0
                        ),
                    ),
                    reachability=requirement.reachability,
                )
            )
    return tuple(obligations)


__all__ = [
    "AttackTargetPrizeRoute",
    "AttackState",
    "Consumption",
    "GoalCertificate",
    "GoalProofAuthority",
    "Obligation",
    "ObligationStatus",
    "PLANNER_VERSION",
    "Plan",
    "PlanKind",
    "PlanStatus",
    "PrizeRoute",
    "PrizeRouteStep",
    "ReachabilityDependency",
    "ReachabilityRoute",
    "ReachabilityStatus",
    "Requirement",
    "RequirementReachability",
    "RequirementUse",
    "RelativeTurnActor",
    "RelativeTurnPhase",
    "RelativeTurnPoint",
    "SemanticDeadline",
    "assess_requirement_reachability",
    "build_attack_states",
    "build_obligations",
    "build_plans",
    "build_prize_routes",
    "create_goal_certificate",
    "estimate_plan_deadline_probability",
    "goal_transition_reachability_strength",
    "reachability_selection_strength",
    "relative_turn_point_for_deadline",
]
