"""Transparent candidate scoring and root-perspective leaf evaluation."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import Any, Protocol

from ..cabt_protocol import GameResult
from ..events import (
    AttackEvent,
    AttachEvent,
    EvolveEvent,
    MoveCardEvent,
    PlayEvent,
)
from ..models import PlayerIndex, Zone
from .knowledge import BoardPresenceQuery
from .oracles import OracleResult, OracleStatus, terminal_result_oracle
from .plans import (
    GoalCertificate,
    ObligationStatus,
    PlanKind,
    PlanStatus,
    ReachabilityStatus,
    Requirement,
    SemanticDeadline,
    goal_transition_reachability_strength,
)
from .plan_graphs import CandidatePlanImpact, find_compatibility_certificate
from .strategic_state import StrategicState


EVALUATOR_VERSION = "transparent-evaluator.v12"
DETERMINISTIC_MILESTONE_VERSION = "deterministic-milestones.v1"
RISK_POSTURE_POLICY_VERSION = "risk-posture-policy.v2"
PLAN_PORTFOLIO_VERSION = "plan-portfolio.v1"

# Documented seat-symmetry tolerance: evaluating one fully known symmetric
# state (identical knowledge supplied for both seats) from opposite root
# seats must negate the heuristic utility within this bound.  The contract
# test lives in tests/heuristics/test_evaluator.py.
EVALUATOR_SYMMETRY_TOLERANCE = 1e-9
SCORE_SCALE = "prompt_local_linear.v1"


class HardClassification(str, Enum):
    FORCED = "forced"
    FORBIDDEN = "forbidden"
    DOMINATED = "dominated"
    NONE = "none"
    UNKNOWN = "unknown"


class GoalRelation(str, Enum):
    """How one observed successor changes a certified tactical goal."""

    IMPROVES = "improves_goal"
    PRESERVES = "preserves_goal"
    WEAKENS = "weakens_goal"
    DESTROYS = "destroys_goal"
    UNKNOWN = "unknown"


class LineOutcomeClass(str, Enum):
    """Narrow categorical ordering over complete lines/successors.

    Board strength, Prize tempo, flexibility, and similar strategic values
    intentionally do not appear here.  They belong to within-class value.
    """

    PROVEN_TERMINAL_LOSS = "proven_terminal_loss"
    PROVEN_AVOIDABLE_IMMEDIATE_LOSS = "proven_avoidable_immediate_loss"
    CERTIFIED_GOAL_DESTROYED = "certified_goal_destroyed"
    UNRESOLVED = "unresolved"
    CERTIFIED_GOAL_PRESERVED = "certified_goal_preserved"
    PROVEN_TERMINAL_DRAW = "proven_terminal_draw"
    PROVEN_FORCED_WIN = "proven_forced_win"
    PROVEN_TERMINAL_WIN = "proven_terminal_win"


# Goal certificates prove facts about one scoped objective.  The current
# certificate does not prove that the objective is globally irreplaceable or
# that no equally strong alternative exists, so generic goal survival/loss is
# kept inside the unresolved strategic class.  A proven draw is exact but not
# automatically preferable to every live line, so it also stays in that
# class.  Terminal wins/losses and a proven avoidable immediate loss remain
# the deliberately narrow outer hierarchy.
_LINE_OUTCOME_RANK: Mapping[LineOutcomeClass, int] = MappingProxyType(
    {
        LineOutcomeClass.PROVEN_TERMINAL_LOSS: 0,
        LineOutcomeClass.PROVEN_AVOIDABLE_IMMEDIATE_LOSS: 1,
        LineOutcomeClass.CERTIFIED_GOAL_DESTROYED: 2,
        LineOutcomeClass.UNRESOLVED: 2,
        LineOutcomeClass.CERTIFIED_GOAL_PRESERVED: 2,
        LineOutcomeClass.PROVEN_TERMINAL_DRAW: 2,
        LineOutcomeClass.PROVEN_FORCED_WIN: 3,
        LineOutcomeClass.PROVEN_TERMINAL_WIN: 4,
    }
)


class LineOutcomeAvailability(str, Enum):
    """Whether a CABT-backed complete-line evaluation was supplied."""

    AVAILABLE = "available"
    NOT_EVALUATED = "not_evaluated"


class PolicyDecisionLevel(str, Enum):
    """First lexicographic level that can decide a policy comparison."""

    ONLY_LEGAL = "only_legal_candidate"
    HARD_SAFETY = "hard_safety"
    DETERMINISTIC_OUTCOME = "deterministic_outcome"
    HARD_CLASSIFICATION = "hard_classification"
    DETERMINISTIC_MILESTONES = "deterministic_milestones"
    PLAN_PORTFOLIO = "plan_portfolio"
    WITHIN_CLASS_VALUE = "within_class_value"
    CONFIDENCE = "confidence"
    CATASTROPHIC_RISK = "catastrophic_risk"
    SEMANTIC_ACTION_COUNT = "semantic_action_count"
    STABLE_TIE_BREAK = "stable_tie_break"


class RiskPosture(str, Enum):
    """Transparent uncertainty posture for otherwise comparable lines."""

    CONSERVATIVE = "conservative"
    BALANCED = "balanced"
    PRESSING = "pressing"


@dataclass(frozen=True, kw_only=True)
class RiskPostureDecision:
    """Typed, proof-gated choice of within-class uncertainty posture."""

    posture: RiskPosture
    explicit_override: bool
    own_prize_clock: int | None
    opponent_prize_clock: int | None
    clock_delta: int | None
    low_risk_route_viable: bool | None
    conservative_routes_preserve_plausible_win: bool | None
    reason_codes: tuple[str, ...]
    proof_gaps: tuple[str, ...]
    evidence: tuple[str, ...] = ()
    version: str = RISK_POSTURE_POLICY_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "posture", RiskPosture(self.posture))
        if type(self.explicit_override) is not bool:
            raise ValueError("risk-posture override marker must be boolean")
        clocks = (self.own_prize_clock, self.opponent_prize_clock)
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in clocks
            if value is not None
        ):
            raise ValueError(
                "risk-posture clocks must be non-bool non-negative integers"
            )
        expected_delta = (
            None
            if None in clocks
            else int(self.own_prize_clock) - int(self.opponent_prize_clock)
        )
        if self.clock_delta != expected_delta:
            raise ValueError("risk-posture clock delta contradicts its clocks")
        if self.clock_delta is not None and (
            isinstance(self.clock_delta, bool)
            or not isinstance(self.clock_delta, int)
        ):
            raise ValueError("risk-posture clock delta must be an integer")
        if (
            self.low_risk_route_viable is not None
            and type(self.low_risk_route_viable) is not bool
        ) or (
            self.conservative_routes_preserve_plausible_win is not None
            and type(
                self.conservative_routes_preserve_plausible_win
            )
            is not bool
        ):
            raise ValueError("risk-posture route facts must be bool or None")
        string_fields = (
            ("reason_codes", self.reason_codes, False),
            ("proof_gaps", self.proof_gaps, True),
            ("evidence", self.evidence, True),
        )
        for label, values, may_be_empty in string_fields:
            if not isinstance(values, tuple) or any(
                not isinstance(value, str) or not value.strip()
                for value in values
            ):
                raise ValueError(
                    f"risk-posture {label} must contain non-empty strings"
                )
            if not may_be_empty and not values:
                raise ValueError("risk-posture decision requires a reason")
        if (
            not isinstance(self.version, str)
            or self.version != RISK_POSTURE_POLICY_VERSION
        ):
            raise ValueError("unsupported risk-posture policy version")
        if not self.reason_codes:
            raise ValueError("risk-posture decision requires a reason")
        object.__setattr__(
            self,
            "reason_codes",
            tuple(dict.fromkeys(self.reason_codes)),
        )
        object.__setattr__(
            self,
            "proof_gaps",
            tuple(dict.fromkeys(self.proof_gaps)),
        )
        object.__setattr__(
            self,
            "evidence",
            tuple(dict.fromkeys(self.evidence)),
        )
        if self.explicit_override:
            if (
                self.own_prize_clock is not None
                or self.opponent_prize_clock is not None
                or self.clock_delta is not None
                or self.low_risk_route_viable is not None
                or self.conservative_routes_preserve_plausible_win
                is not None
                or self.proof_gaps
            ):
                raise ValueError(
                    "explicit posture override must not claim derived proof"
                )
            return
        if self.posture == RiskPosture.CONSERVATIVE and not (
            self.clock_delta is not None
            and self.clock_delta < 0
            and self.low_risk_route_viable is True
        ):
            raise ValueError(
                "derived conservative posture requires exact lead and safe route"
            )
        if self.posture == RiskPosture.PRESSING and not (
            self.clock_delta is not None
            and self.clock_delta > 0
            and self.conservative_routes_preserve_plausible_win is False
        ):
            raise ValueError(
                "derived pressing posture requires exact deficit and route failure"
            )


def _exact_prize_clock(
    state: StrategicState,
    player: PlayerIndex,
) -> tuple[int | None, tuple[str, ...], tuple[str, ...]]:
    routes = tuple(
        route for route in state.prize_routes if route.actor == player
    )
    label = "own" if player == state.root_player else "opponent"
    if len(routes) != 1:
        return (
            None,
            (),
            (f"{label}_prize_route_not_unique",),
        )
    route = routes[0]
    if route.confidence != 1.0:
        return (
            None,
            (),
            (f"{label}_prize_clock_not_exact",),
        )
    if (
        route.attack_count_lower_bound is None
        or not route.complete_over_visible_targets
    ):
        return (
            None,
            (),
            (f"{label}_prize_route_incomplete",),
        )
    return (
        route.attack_count_lower_bound,
        (
            f"{label}_exact_prize_clock={route.attack_count_lower_bound}",
            *route.evidence,
        ),
        (),
    )


def _categorical_plan_status(
    state: StrategicState,
    *,
    actor: PlayerIndex,
    kind: PlanKind,
) -> tuple[bool | None, tuple[str, ...], tuple[str, ...]]:
    plans = tuple(
        plan
        for plan in state.plans
        if plan.actor == actor and plan.kind == kind
    )
    label = (
        f"{'own' if actor == state.root_player else 'opponent'}:"
        f"{kind.value}"
    )
    if not plans:
        return None, (), (f"plan_absent:{label}",)

    def _is_categorical(plan: Any) -> bool:
        if plan.confidence != 1.0 or not plan.evidence:
            return False
        if plan.status == PlanStatus.FEASIBLE:
            # ``FEASIBLE`` is a future-route claim, so every requirement
            # needs categorical reachability rather than merely a confident
            # plan wrapper.
            return all(
                requirement.confidence == 1.0
                and requirement.reachability is not None
                and requirement.reachability.is_categorical
                for requirement in plan.requirements
            )
        if plan.status == PlanStatus.IMPOSSIBLE:
            # A single exact unreachable requirement is sufficient to prove
            # this particular route impossible; uncertain irrelevant
            # requirements do not weaken that contradiction.  An empty plan
            # supplies no contradiction and must not pass by vacuous truth.
            if not plan.requirements:
                return False
            return any(
                requirement.confidence == 1.0
                and requirement.reachability is not None
                and requirement.reachability.is_categorical
                and requirement.reachability.status
                == ReachabilityStatus.UNREACHABLE_BY_DEADLINE
                for requirement in plan.requirements
            )
        return all(
            requirement.confidence == 1.0
            and (
                requirement.reachability is None
                or requirement.reachability.is_categorical
            )
            for requirement in plan.requirements
        )

    exact = tuple(
        plan
        for plan in plans
        if _is_categorical(plan)
    )
    if any(
        plan.status in {PlanStatus.SATISFIED, PlanStatus.FEASIBLE}
        for plan in exact
    ):
        return True, (f"plan_satisfied:{label}",), ()
    if len(exact) == len(plans) and all(
        plan.status == PlanStatus.IMPOSSIBLE for plan in exact
    ):
        return False, (f"plan_impossible:{label}",), ()
    if len(exact) != len(plans):
        return None, (), (f"plan_not_categorical:{label}",)
    return None, (), (f"plan_status_unresolved:{label}",)


def _opponent_immediate_closing_route(
    state: StrategicState,
    *,
    opponent_clock: int | None,
) -> tuple[bool | None, tuple[str, ...], tuple[str, ...]]:
    opponent = PlayerIndex(1 - int(state.root_player))
    if opponent_clock != 1:
        return (
            False if opponent_clock is not None else None,
            (),
            (
                "opponent_prize_clock_not_exact"
                if opponent_clock is None
                else "opponent_not_on_one_attack_clock",
            ),
        )
    routes = tuple(
        attack
        for attack in state.attack_states
        if attack.actor == opponent
        and attack.timing in {"current", "next"}
        and attack.confidence == 1.0
        and attack.printed_ready is True
        and attack.productive
        and attack.missing_energy_units == 0
    )
    if not routes:
        return None, (), ("opponent_immediate_attack_not_proven",)
    return (
        True,
        ("opponent_exact_ready_attack_closes_prize_clock",),
        (),
    )


def decide_risk_posture(
    state: StrategicState,
    *,
    explicit_override: RiskPosture | None = None,
) -> RiskPostureDecision:
    """Choose posture from exact current facts, otherwise stay balanced.

    This decision changes only the existing within-class uncertainty value.
    It never changes line-outcome classes, hard safety, milestone dominance,
    or any other outer policy tier.
    """

    if explicit_override is not None:
        posture = RiskPosture(explicit_override)
        return RiskPostureDecision(
            posture=posture,
            explicit_override=True,
            own_prize_clock=None,
            opponent_prize_clock=None,
            clock_delta=None,
            low_risk_route_viable=None,
            conservative_routes_preserve_plausible_win=None,
            reason_codes=(
                f"risk_posture_explicit_override:{posture.value}",
            ),
            proof_gaps=(),
            evidence=("heuristic_baseline_config_override",),
        )

    opponent = PlayerIndex(1 - int(state.root_player))
    own_clock, own_evidence, own_gaps = _exact_prize_clock(
        state,
        state.root_player,
    )
    opponent_clock, opponent_evidence, opponent_gaps = _exact_prize_clock(
        state,
        opponent,
    )
    clock_delta = (
        None
        if own_clock is None or opponent_clock is None
        else own_clock - opponent_clock
    )
    attack_viable, attack_evidence, attack_gaps = _categorical_plan_status(
        state,
        actor=state.root_player,
        kind=PlanKind.ATTACK_THIS_TURN,
    )
    survival_viable, survival_evidence, survival_gaps = (
        _categorical_plan_status(
            state,
            actor=state.root_player,
            kind=PlanKind.SURVIVE_OPPONENT_REPLY,
        )
    )
    root_graph = state.plan_graphs[int(state.root_player)]
    compatibility = find_compatibility_certificate(
        root_graph,
        PlanKind.ATTACK_THIS_TURN,
        PlanKind.SURVIVE_OPPONENT_REPLY,
    )
    if compatibility is not None:
        current_plans = {plan.plan_id: plan for plan in state.plans}
        graph_plans = {plan.plan_id: plan for plan in root_graph.plans}
        if any(
            current_plans.get(plan_id) != graph_plans.get(plan_id)
            for plan_id in compatibility.plan_ids
        ):
            # A caller may replace the compatibility projection in an
            # evaluator experiment.  Never reuse a certificate from the
            # pre-replacement graph.
            compatibility = None
    joint_route_gaps: tuple[str, ...] = ()
    joint_evidence: tuple[str, ...] = ()
    if attack_viable is False or survival_viable is False:
        low_risk_route_viable = False
    elif attack_viable is True and survival_viable is True and compatibility:
        low_risk_route_viable = True
        joint_evidence = (
            f"joint_plan_compatibility:{compatibility.certificate_id}",
            *compatibility.evidence,
        )
    else:
        low_risk_route_viable = None
        if attack_viable is True and survival_viable is True:
            joint_route_gaps = (
                "joint_attack_survival_compatibility_unproven",
            )
    closing_route, closing_evidence, closing_gaps = (
        _opponent_immediate_closing_route(
            state,
            opponent_clock=opponent_clock,
        )
    )
    conservative_preservation = (
        True
        if low_risk_route_viable is True
        else False
        if survival_viable is False and closing_route is True
        else None
    )
    evidence = (
        *own_evidence,
        *opponent_evidence,
        *attack_evidence,
        *survival_evidence,
        *joint_evidence,
        *closing_evidence,
    )
    base_gaps = (*own_gaps, *opponent_gaps)

    if clock_delta is not None and clock_delta < 0:
        if low_risk_route_viable is True:
            return RiskPostureDecision(
                posture=RiskPosture.CONSERVATIVE,
                explicit_override=False,
                own_prize_clock=own_clock,
                opponent_prize_clock=opponent_clock,
                clock_delta=clock_delta,
                low_risk_route_viable=low_risk_route_viable,
                conservative_routes_preserve_plausible_win=(
                    conservative_preservation
                ),
                reason_codes=(
                    "risk_posture_derived_conservative",
                    "exact_prize_clock_lead",
                    "categorical_low_risk_route_viable",
                ),
                proof_gaps=base_gaps,
                evidence=evidence,
            )
        proof_gaps = (
            *base_gaps,
            *attack_gaps,
            *survival_gaps,
            *joint_route_gaps,
            "categorical_low_risk_route_unproven",
        )
    elif clock_delta is not None and clock_delta > 0:
        if conservative_preservation is False:
            return RiskPostureDecision(
                posture=RiskPosture.PRESSING,
                explicit_override=False,
                own_prize_clock=own_clock,
                opponent_prize_clock=opponent_clock,
                clock_delta=clock_delta,
                low_risk_route_viable=low_risk_route_viable,
                conservative_routes_preserve_plausible_win=False,
                reason_codes=(
                    "risk_posture_derived_pressing",
                    "exact_prize_clock_deficit",
                    "conservative_routes_cannot_preserve_plausible_win",
                ),
                proof_gaps=base_gaps,
                evidence=evidence,
            )
        proof_gaps = (
            *base_gaps,
            *survival_gaps,
            *closing_gaps,
            "conservative_route_failure_unproven",
        )
    elif clock_delta == 0:
        proof_gaps = (
            *base_gaps,
            *attack_gaps,
            *survival_gaps,
            *joint_route_gaps,
            "exact_prize_clocks_tied",
        )
    else:
        proof_gaps = (
            *base_gaps,
            *attack_gaps,
            *survival_gaps,
            *joint_route_gaps,
        )

    return RiskPostureDecision(
        posture=RiskPosture.BALANCED,
        explicit_override=False,
        own_prize_clock=own_clock,
        opponent_prize_clock=opponent_clock,
        clock_delta=clock_delta,
        low_risk_route_viable=low_risk_route_viable,
        conservative_routes_preserve_plausible_win=(
            conservative_preservation
        ),
        reason_codes=("risk_posture_balanced_fail_closed",),
        proof_gaps=tuple(dict.fromkeys(proof_gaps)),
        evidence=evidence,
    )


class DeterministicTerminalClass(str, Enum):
    """Exact root-relative terminal fact carried by a milestone vector."""

    LOSS = "loss"
    LIVE = "live"
    DRAW = "draw"
    WIN = "win"
    UNKNOWN = "unknown"


class MilestoneDominance(str, Enum):
    """Pairwise Pareto relation between deterministic milestone vectors."""

    FIRST_DOMINATES = "first_dominates"
    SECOND_DOMINATES = "second_dominates"
    EQUIVALENT = "equivalent"
    INCOMPARABLE = "incomparable"
    UNKNOWN = "unknown"


class PlanPortfolioAuthority(str, Enum):
    """Authority masks for portfolio axes; unlike axes are incomparable."""

    CABT_EXACT = "cabt_exact"
    ALLOCATOR_EXACT = "allocator_exact"
    CONSERVATIVE_MODEL = "conservative_model"
    HEURISTIC = "heuristic"


class PlanPortfolioDominance(str, Enum):
    FIRST_DOMINATES = "first_dominates"
    SECOND_DOMINATES = "second_dominates"
    EQUIVALENT = "equivalent"
    INCOMPARABLE = "incomparable"
    UNKNOWN = "unknown"


@dataclass(frozen=True, kw_only=True)
class PlanPortfolioAxis:
    """One known positive-direction value and its comparison authority."""

    value: float
    authority: PlanPortfolioAuthority
    confidence: float
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if (
            isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
            or not math.isfinite(float(self.value))
        ):
            raise ValueError("plan portfolio axis values must be finite")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("plan portfolio axis confidence must be in [0, 1]")
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class PlanPortfolioVector:
    """Masked, positive-direction strategic axes for one candidate."""

    candidate_id: str
    urgent_goals_preserved: PlanPortfolioAxis | None = None
    current_turn_goals_advanced: PlanPortfolioAxis | None = None
    immediate_prize_lower_bound: PlanPortfolioAxis | None = None
    prize_clock_improvement: PlanPortfolioAxis | None = None
    compatible_route_bundles: PlanPortfolioAxis | None = None
    control_lower_bound: PlanPortfolioAxis | None = None
    viable_alternative_routes: PlanPortfolioAxis | None = None
    minimum_deadline_slack: PlanPortfolioAxis | None = None
    minimum_resource_slack: PlanPortfolioAxis | None = None
    negative_opportunity_cost: PlanPortfolioAxis | None = None
    diagnostics: tuple[str, ...] = ()
    version: str = PLAN_PORTFOLIO_VERSION

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("plan portfolio candidate identity is required")
        if self.version != PLAN_PORTFOLIO_VERSION:
            raise ValueError("unsupported plan portfolio version")
        object.__setattr__(
            self,
            "diagnostics",
            tuple(dict.fromkeys(self.diagnostics)),
        )

    def axes(self) -> Mapping[str, PlanPortfolioAxis]:
        names = (
            "urgent_goals_preserved",
            "current_turn_goals_advanced",
            "immediate_prize_lower_bound",
            "prize_clock_improvement",
            "compatible_route_bundles",
            "control_lower_bound",
            "viable_alternative_routes",
            "minimum_deadline_slack",
            "minimum_resource_slack",
            "negative_opportunity_cost",
        )
        return MappingProxyType(
            {
                name: value
                for name in names
                if (value := getattr(self, name)) is not None
            }
        )


@dataclass(frozen=True, kw_only=True)
class DeterministicMilestoneVector:
    """Root-relative, probability-free facts from one executed successor.

    ``None`` is an explicit proof gap.  It never behaves like zero during
    comparison.  The vector deliberately carries more diagnostics than the
    hard Pareto stage may use: only executed attacks, the certified Prize-clock
    lower bound, and catastrophic failure are proof-like ordering facts.
    Readiness, redundancy, backup-plan, resource-use, and mobility fields are
    strategic estimates and remain inputs to the risk-adjusted soft layer.
    """

    terminal_class: DeterministicTerminalClass
    attacks_this_turn: int | None
    next_attacker_readiness: int | None
    prize_clock_lower_bound: int | None
    survival_redundancy: int | None
    viable_backup_plan_count: int | None
    destroyed_critical_plan_count: int | None
    critical_resource_consumption: int | None
    remaining_mobility: int | None
    catastrophic_failure: bool | None
    evidence: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    version: str = DETERMINISTIC_MILESTONE_VERSION

    def __post_init__(self) -> None:
        try:
            terminal_class = DeterministicTerminalClass(self.terminal_class)
        except (TypeError, ValueError) as error:
            raise ValueError(
                "deterministic milestone terminal class is unsupported"
            ) from error
        if (
            type(self.version) is not str
            or self.version != DETERMINISTIC_MILESTONE_VERSION
        ):
            raise ValueError("unsupported deterministic milestone version")
        numeric = (
            self.attacks_this_turn,
            self.next_attacker_readiness,
            self.prize_clock_lower_bound,
            self.survival_redundancy,
            self.viable_backup_plan_count,
            self.destroyed_critical_plan_count,
            self.critical_resource_consumption,
            self.remaining_mobility,
        )
        if any(
            type(value) is not int or value < 0
            for value in numeric
            if value is not None
        ):
            raise ValueError(
                "deterministic milestone counts must be exact non-negative "
                "integers or None"
            )
        if (
            self.catastrophic_failure is not None
            and type(self.catastrophic_failure) is not bool
        ):
            raise ValueError("catastrophic_failure must be bool or None")
        for label, values in (
            ("evidence", self.evidence),
            ("diagnostics", self.diagnostics),
        ):
            if not isinstance(values, tuple) or any(
                type(value) is not str or not value.strip()
                for value in values
            ):
                raise ValueError(
                    f"deterministic milestone {label} must contain "
                    "non-empty strings"
                )
        object.__setattr__(self, "terminal_class", terminal_class)
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))
        object.__setattr__(
            self,
            "diagnostics",
            tuple(dict.fromkeys(self.diagnostics)),
        )

    def pareto_values(self) -> tuple[int | None, ...]:
        """Return only certifiable axes, uniformly higher-is-better.

        The remaining fields are intentionally absent.  A larger Bench or a
        heuristic backup-plan count must not become a hard policy proof merely
        because the underlying observation was deterministic.
        """

        return (
            self.attacks_this_turn,
            (
                None
                if self.prize_clock_lower_bound is None
                else -self.prize_clock_lower_bound
            ),
            (
                None
                if self.catastrophic_failure is None
                else int(not self.catastrophic_failure)
            ),
        )


@dataclass(frozen=True, kw_only=True)
class GoalTransition:
    before: GoalCertificate
    after: GoalCertificate | None
    relation: GoalRelation
    categorical: bool
    confidence: float
    evidence: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("goal-transition confidence must be in [0, 1]")
        if self.after is not None and self.after.goal_id != self.before.goal_id:
            raise ValueError("before and after certificates identify different goals")
        if self.categorical and self.confidence != 1.0:
            raise ValueError("categorical goal transitions require confidence 1")
        if self.categorical and self.relation == GoalRelation.UNKNOWN:
            raise ValueError("an unknown goal transition cannot be categorical")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))
        object.__setattr__(
            self,
            "diagnostics",
            tuple(dict.fromkeys(self.diagnostics)),
        )


@dataclass(frozen=True, kw_only=True)
class WithinClassEvaluation:
    """Floor/likely/ceiling value used only inside an outcome class."""

    floor_value: float
    likely_value: float
    ceiling_value: float
    confidence: float
    catastrophic_risk: float = 0.0
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        values = (self.floor_value, self.likely_value, self.ceiling_value)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("within-class values must be finite")
        if not self.floor_value <= self.likely_value <= self.ceiling_value:
            raise ValueError(
                "within-class values must satisfy floor <= likely <= ceiling"
            )
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("within-class confidence must be in [0, 1]")
        if not 0.0 <= self.catastrophic_risk <= 1.0:
            raise ValueError("catastrophic_risk must be in [0, 1]")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))

    def comparison_value(self, posture: RiskPosture) -> float:
        """Return an explicit uncertainty-adjusted value.

        Confidence is epistemic, not silently treated as a calibrated win
        probability.  It controls how far comparison moves from the likely
        value toward the stated uncertainty bound.  Catastrophic risk is a
        separate probability-like input and pulls every posture toward the
        floor instead of being merged into confidence.
        """

        if posture == RiskPosture.CONSERVATIVE:
            uncertain_value = self.floor_value
        elif posture == RiskPosture.PRESSING:
            uncertain_value = self.ceiling_value
        else:
            uncertain_value = (
                self.floor_value + self.ceiling_value
            ) / 2.0
        epistemic_value = (
            self.confidence * self.likely_value
            + (1.0 - self.confidence) * uncertain_value
        )
        value = (
            (1.0 - self.catastrophic_risk) * epistemic_value
            + self.catastrophic_risk * self.floor_value
        )
        return min(1.0, max(-1.0, value))


@dataclass(frozen=True, kw_only=True)
class LineOutcome:
    """Evaluation of a successor or complete semantic line."""

    line_id: str
    outcome_class: LineOutcomeClass
    within_class: WithinClassEvaluation
    semantic_action_count: int
    deterministic_milestones: DeterministicMilestoneVector | None = None
    goal_transition: GoalTransition | None = None
    proof_facts: tuple[str, ...] = ()
    evidence: tuple[str, ...] = ()
    immediate_prizes_awarded: int | None = None

    def __post_init__(self) -> None:
        if not self.line_id:
            raise ValueError("line_id must not be empty")
        if self.semantic_action_count < 0:
            raise ValueError("semantic_action_count must be non-negative")
        if (
            self.immediate_prizes_awarded is not None
            and (
                type(self.immediate_prizes_awarded) is not int
                or self.immediate_prizes_awarded < 0
            )
        ):
            raise ValueError("immediate Prize award must be non-negative")
        terminal_class = (
            None
            if self.deterministic_milestones is None
            else self.deterministic_milestones.terminal_class
        )
        required_terminal = {
            LineOutcomeClass.PROVEN_TERMINAL_LOSS: (
                DeterministicTerminalClass.LOSS
            ),
            LineOutcomeClass.PROVEN_TERMINAL_DRAW: (
                DeterministicTerminalClass.DRAW
            ),
            LineOutcomeClass.PROVEN_TERMINAL_WIN: (
                DeterministicTerminalClass.WIN
            ),
        }.get(self.outcome_class)
        if required_terminal is not None and terminal_class not in {
            None,
            required_terminal,
        }:
            raise ValueError(
                "terminal line class conflicts with deterministic milestones"
            )
        transition = self.goal_transition
        if (
            self.outcome_class != LineOutcomeClass.UNRESOLVED
            and not self.proof_facts
        ):
            raise ValueError(
                "categorical line outcomes require authoritative proof facts"
            )
        if self.outcome_class == LineOutcomeClass.CERTIFIED_GOAL_DESTROYED:
            if (
                transition is None
                or not transition.categorical
                or transition.relation != GoalRelation.DESTROYS
            ):
                raise ValueError(
                    "goal-destroyed line class requires a categorical "
                    "destroyed transition"
                )
        if self.outcome_class == LineOutcomeClass.CERTIFIED_GOAL_PRESERVED:
            if (
                transition is None
                or not transition.categorical
                or transition.relation
                not in {
                    GoalRelation.IMPROVES,
                    GoalRelation.PRESERVES,
                    GoalRelation.WEAKENS,
                }
            ):
                raise ValueError(
                    "goal-preserved line class requires a categorical "
                    "surviving transition"
                )
        object.__setattr__(
            self,
            "proof_facts",
            tuple(dict.fromkeys(self.proof_facts)),
        )
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class ScoreComponent:
    code: str
    value: float
    normalized_value: float
    weight: float
    contribution: float
    confidence: float
    evidence: tuple[str, ...] = ()
    missing_inputs: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("score-component confidence must be in [0, 1]")


@dataclass(frozen=True, kw_only=True)
class HeuristicAssessment:
    candidate: Any
    hard_classification: HardClassification
    total_score: float
    score_scale: str
    components: tuple[ScoreComponent, ...]
    confidence: float
    reason_codes: tuple[str, ...]
    role_tags: tuple[str, ...]
    obligations_completed: tuple[str, ...] = ()
    obligations_preserved: tuple[str, ...] = ()
    obligations_damaged: tuple[str, ...] = ()
    plans_enabled: tuple[str, ...] = ()
    plans_disabled: tuple[str, ...] = ()
    plan_impact: CandidatePlanImpact | None = None
    plan_portfolio: PlanPortfolioVector | None = None
    diagnostics: tuple[str, ...] = ()
    line_outcome: LineOutcome | None = None
    line_outcome_availability: LineOutcomeAvailability = field(init=False)

    def __post_init__(self) -> None:
        if self.plan_portfolio is not None:
            candidate_id = str(
                getattr(self.candidate, "candidate_id", repr(self.candidate))
            )
            if self.plan_portfolio.candidate_id != candidate_id:
                # Preserve dataclasses.replace compatibility for search and
                # learning adapters that clone an assessment onto an
                # identity-equivalent candidate.
                object.__setattr__(
                    self,
                    "plan_portfolio",
                    replace(self.plan_portfolio, candidate_id=candidate_id),
                )
        object.__setattr__(
            self,
            "line_outcome_availability",
            (
                LineOutcomeAvailability.AVAILABLE
                if self.line_outcome is not None
                else LineOutcomeAvailability.NOT_EVALUATED
            ),
        )


def _portfolio_axis(
    value: float | int,
    authority: PlanPortfolioAuthority,
    confidence: float,
    *evidence: str,
) -> PlanPortfolioAxis:
    return PlanPortfolioAxis(
        value=float(value),
        authority=authority,
        confidence=confidence,
        evidence=tuple(evidence),
    )


def build_plan_portfolio_vector(
    candidate_id: str,
    state: StrategicState,
    *,
    obligations_completed: Sequence[str] = (),
    plans_enabled: Sequence[str] = (),
    plan_impact: CandidatePlanImpact | None = None,
    line_outcome: LineOutcome | None = None,
    control_lower_bound: PlanPortfolioAxis | None = None,
) -> PlanPortfolioVector:
    """Build the masked portfolio axes supported for one root candidate."""

    graph = state.plan_graph
    impact = plan_impact
    disabled = set(impact.plans_disabled if impact is not None else ())
    lost_routes = set(impact.routes_lost if impact is not None else ())
    impact_confidence = impact.confidence if impact is not None else 1.0
    allocator_authority = (
        PlanPortfolioAuthority.ALLOCATOR_EXACT
        if impact is not None and impact.categorical and not graph.truncated
        else PlanPortfolioAuthority.HEURISTIC
    )

    urgent = tuple(
        goal
        for goal in graph.goals
        if goal.kind
        in {
            PlanKind.SURVIVE_OPPONENT_REPLY,
            PlanKind.AVOID_DECK_OUT,
        }
        and goal.status != PlanStatus.IMPOSSIBLE
    )
    urgent_preserved = sum(
        goal.source_plan_id not in disabled for goal in urgent
    )

    current_deadlines = {
        SemanticDeadline.NOW,
        SemanticDeadline.BEFORE_CURRENT_ATTACK,
        SemanticDeadline.BY_END_OF_CURRENT_TURN,
    }
    current_plan_ids = {
        goal.source_plan_id
        for goal in graph.goals
        if goal.deadline in current_deadlines
    }
    obligation_plan = {
        obligation.obligation_id: obligation.plan_id
        for obligation in graph.obligations
    }
    completed_plan_ids = {
        obligation_plan[obligation_id]
        for obligation_id in obligations_completed
        if obligation_id in obligation_plan
    }
    advanced_plan_ids = current_plan_ids.intersection(
        set(plans_enabled) | completed_plan_ids
    )
    goal_by_plan = {goal.source_plan_id: goal for goal in graph.goals}
    advanced = sum(
        (
            goal_by_plan[plan_id].deadline_probability.lower_probability
            if goal_by_plan[plan_id].deadline_probability is not None
            else 1.0
        )
        for plan_id in advanced_plan_ids
    )

    bundle = find_compatibility_certificate(
        graph,
        PlanKind.ATTACK_THIS_TURN,
        PlanKind.PREPARE_NEXT_ATTACKER,
        PlanKind.SURVIVE_OPPONENT_REPLY,
    )
    bundle_preserved = int(
        bundle is not None
        and not disabled.intersection(bundle.plan_ids)
        and not lost_routes.intersection(bundle.route_ids)
    )

    viable_routes = tuple(
        route
        for route in graph.routes
        if route.status != PlanStatus.IMPOSSIBLE
        and route.source_plan_id not in disabled
        and route.route_id not in lost_routes
    )
    probabilistic_viable_routes = tuple(
        route
        for route in viable_routes
        if route.deadline_probability is not None
    )
    viable_route_lower_bound = sum(
        (
            route.deadline_probability.lower_probability
            if route.deadline_probability is not None
            else 1.0
        )
        for route in viable_routes
    )

    milestone = (
        line_outcome.deterministic_milestones
        if line_outcome is not None
        else None
    )
    prize_clock = (
        None
        if milestone is None or milestone.prize_clock_lower_bound is None
        else _portfolio_axis(
            -milestone.prize_clock_lower_bound,
            PlanPortfolioAuthority.CABT_EXACT,
            1.0,
            "deterministic_prize_clock_lower_bound",
        )
    )
    immediate_prizes = (
        None
        if line_outcome is None
        or line_outcome.immediate_prizes_awarded is None
        else _portfolio_axis(
            line_outcome.immediate_prizes_awarded,
            PlanPortfolioAuthority.CABT_EXACT,
            1.0,
            "cabt_executed_immediate_prize_award",
        )
    )
    resource_slack = (
        impact.minimum_resource_slack_after
        if impact is not None
        else None
    )
    deadline_slack = (
        impact.minimum_deadline_slack_after
        if impact is not None
        else None
    )
    opportunity_cost = (
        sum(cost.urgency for cost in impact.opportunity_costs)
        if impact is not None
        else None
    )
    if control_lower_bound is None and state.control_projection is not None:
        projection = state.control_projection
        control_lower_bound = _portfolio_axis(
            projection.control_lower_bound,
            PlanPortfolioAuthority.CONSERVATIVE_MODEL,
            projection.confidence,
            "opponent_scenario_control_projection",
            *projection.diagnostics,
        )
    return PlanPortfolioVector(
        candidate_id=candidate_id,
        urgent_goals_preserved=_portfolio_axis(
            urgent_preserved,
            allocator_authority,
            impact_confidence,
            "urgent_survival_and_deck_out_goals",
        ),
        current_turn_goals_advanced=_portfolio_axis(
            advanced,
            PlanPortfolioAuthority.HEURISTIC,
            impact_confidence,
            "current_turn_goal_and_obligation_progress",
        ),
        immediate_prize_lower_bound=immediate_prizes,
        prize_clock_improvement=prize_clock,
        compatible_route_bundles=_portfolio_axis(
            bundle_preserved,
            (
                PlanPortfolioAuthority.ALLOCATOR_EXACT
                if bundle is not None and bundle.categorical and not graph.truncated
                else PlanPortfolioAuthority.HEURISTIC
            ),
            impact_confidence,
            "current_next_survival_bundle",
        ),
        control_lower_bound=control_lower_bound,
        viable_alternative_routes=_portfolio_axis(
            viable_route_lower_bound,
            (
                PlanPortfolioAuthority.CONSERVATIVE_MODEL
                if probabilistic_viable_routes
                else allocator_authority
            ),
            impact_confidence,
            "joint_plan_viable_routes_after_candidate",
            *(
                ("probabilistic_route_lower_bounds_applied",)
                if probabilistic_viable_routes
                else ()
            ),
        ),
        minimum_deadline_slack=(
            None
            if deadline_slack is None
            else _portfolio_axis(
                deadline_slack,
                allocator_authority,
                impact_confidence,
                "joint_plan_minimum_deadline_slack_after_candidate",
            )
        ),
        minimum_resource_slack=(
            None
            if resource_slack is None
            else _portfolio_axis(
                resource_slack,
                allocator_authority,
                impact_confidence,
                "joint_plan_minimum_resource_slack_after_candidate",
            )
        ),
        negative_opportunity_cost=(
            None
            if opportunity_cost is None
            else _portfolio_axis(
                -opportunity_cost,
                allocator_authority,
                impact_confidence,
                "joint_plan_irreversible_opportunity_cost",
            )
        ),
        diagnostics=(
            ("joint_graph_truncated",) if graph.truncated else ()
        ),
    )


def compare_plan_portfolios(
    first: PlanPortfolioVector,
    second: PlanPortfolioVector,
) -> PlanPortfolioDominance:
    """Compare only common axes with identical authority masks."""

    first_axes = first.axes()
    second_axes = second.axes()
    common = tuple(
        name
        for name in first_axes.keys() & second_axes.keys()
        if first_axes[name].authority == second_axes[name].authority
    )
    if not common:
        return PlanPortfolioDominance.UNKNOWN
    first_better = any(
        first_axes[name].value > second_axes[name].value for name in common
    )
    second_better = any(
        second_axes[name].value > first_axes[name].value for name in common
    )
    if first_better and not second_better:
        return PlanPortfolioDominance.FIRST_DOMINATES
    if second_better and not first_better:
        return PlanPortfolioDominance.SECOND_DOMINATES
    if first_better and second_better:
        return PlanPortfolioDominance.INCOMPARABLE
    return PlanPortfolioDominance.EQUIVALENT


@dataclass(frozen=True, kw_only=True)
class AssessmentPreferenceExplanation:
    """Stable explanation of the first level deciding a comparison."""

    preferred_candidate_id: str
    alternative_candidate_id: str
    deciding_level: PolicyDecisionLevel

    @property
    def reason_code(self) -> str:
        return f"policy_deciding_level:{self.deciding_level.value}"


@dataclass(frozen=True, kw_only=True)
class LeafEvaluation:
    root_player: PlayerIndex
    boundary: str
    terminal_result: str | None
    feature_values: Mapping[str, float]
    feature_mask: Mapping[str, bool]
    feature_confidence: Mapping[str, float]
    heuristic_utility: float
    learned_utility: float | None
    selected_utility_source: str
    overall_confidence: float
    deterministic_milestones: DeterministicMilestoneVector | None = None
    evaluator_version: str = EVALUATOR_VERSION
    diagnostics: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "feature_values",
            MappingProxyType(dict(sorted(self.feature_values.items()))),
        )
        object.__setattr__(
            self,
            "feature_mask",
            MappingProxyType(dict(sorted(self.feature_mask.items()))),
        )
        object.__setattr__(
            self,
            "feature_confidence",
            MappingProxyType(
                dict(sorted(self.feature_confidence.items()))
            ),
        )

    @property
    def utility(self) -> float:
        if self.selected_utility_source == "learned":
            assert self.learned_utility is not None
            return self.learned_utility
        return self.heuristic_utility


class LeafValueAdvisor(Protocol):
    def evaluate(
        self,
        feature_values: Mapping[str, float],
        feature_mask: Mapping[str, bool],
    ) -> Any: ...


DEFAULT_LEAF_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "prize_route_distance": 0.22,
        "current_attack_readiness": 0.17,
        "next_attacker_readiness": 0.08,
        "board_survival_redundancy": 0.12,
        "resource_obligation_coverage": 0.08,
        "mobility": 0.05,
        "opponent_threat_denial": 0.07,
        "prize_liability": 0.05,
        "stranded_investment": 0.04,
        "resource_exhaustion": 0.03,
        "deck_out_risk": 0.02,
        "compatible_attacker_bundles": 0.025,
        "joint_plan_conflict_avoidance": 0.02,
        "joint_resource_slack": 0.015,
        "joint_deadline_slack": 0.01,
    }
)


DEFAULT_CANDIDATE_WEIGHTS: Mapping[str, float] = MappingProxyType(
    {
        "terminal": 1.0,
        "immediate_prizes": 0.30,
        "prize_route_progress": 0.20,
        "current_attack_readiness": 0.20,
        "next_attack_readiness": 0.14,
        "survival": 0.18,
        "board_redundancy": 0.10,
        "resource_sufficiency": 0.12,
        "resource_flexibility": 0.08,
        "mobility": 0.10,
        "information_gain": 0.08,
        "opponent_threat_denial": 0.12,
        "prize_liability": -0.08,
        "stranded_investment": -0.12,
        "resource_exhaustion": 0.06,
        "deck_out_risk": -0.20,
        "action_window_cost": -0.06,
        "primitive_preference": 0.06,
    }
)


def _clamp(value: float, lower: float = -1.0, upper: float = 1.0) -> float:
    return min(upper, max(lower, value))


@dataclass(frozen=True, kw_only=True)
class _FeatureObservation:
    value: float
    confidence: float

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("feature confidence must be in [0, 1]")


def _player_board_count(state: StrategicState, player: PlayerIndex) -> int | None:
    snapshot = state.observation.snapshot
    if snapshot is None:
        return None
    board = snapshot.player(player)
    return int(board.has_active_slot) + board.bench_count


def _attack_readiness(
    state: StrategicState,
    player: PlayerIndex,
) -> _FeatureObservation | None:
    routes = [
        attack
        for attack in state.attack_states
        if attack.actor == player
        and attack.timing == "current"
        and attack.productive
    ]
    if not routes:
        return _FeatureObservation(value=0.0, confidence=0.5)
    exact = [attack for attack in routes if attack.printed_ready is not None]
    if not exact:
        return None
    best = max(
        exact,
        key=lambda attack: (
            attack.printed_ready is True,
            attack.confidence,
        ),
    )
    return _FeatureObservation(
        value=1.0 if best.printed_ready else 0.0,
        confidence=min(0.5, best.confidence),
    )


def _next_readiness(
    state: StrategicState,
    player: PlayerIndex,
) -> _FeatureObservation | None:
    routes = [
        attack
        for attack in state.attack_states
        if attack.actor == player and attack.timing == "next"
    ]
    if not routes:
        return _FeatureObservation(value=0.0, confidence=0.5)
    values: list[_FeatureObservation] = []
    for attack in routes:
        missing = attack.missing_energy_units
        if missing is None:
            continue
        burden = (
            missing
            + len(attack.required_evolution_cards)
            + int(attack.route.requires_promotion)
        )
        values.append(
            _FeatureObservation(
                value=1.0 / (1.0 + burden),
                confidence=min(0.5, attack.confidence),
            )
        )
    return (
        max(values, key=lambda observation: observation.value)
        if values
        else None
    )


def _prize_distance(
    state: StrategicState,
    player: PlayerIndex,
) -> _FeatureObservation | None:
    route = next(
        (candidate for candidate in state.prize_routes if candidate.actor == player),
        None,
    )
    if route is None or route.attack_count_lower_bound is None:
        return None
    return _FeatureObservation(
        value=1.0 / (1.0 + max(0, route.attack_count_lower_bound)),
        confidence=route.confidence,
    )


def _obligation_coverage(
    state: StrategicState,
    player: PlayerIndex,
) -> _FeatureObservation | None:
    relevant_plan_ids = {
        plan.plan_id for plan in state.plans if plan.actor == player
    }
    obligations = [
        obligation
        for obligation in state.obligations
        if obligation.plan_id in relevant_plan_ids
    ]
    if not obligations:
        if not relevant_plan_ids:
            return None
        plan_confidence = min(
            plan.confidence
            for plan in state.plans
            if plan.plan_id in relevant_plan_ids
        )
        return _FeatureObservation(
            value=1.0,
            confidence=plan_confidence,
        )
    values = {
        ObligationStatus.SATISFIED: 1.0,
        ObligationStatus.AT_RISK: 0.5,
        ObligationStatus.MISSING: 0.25,
        ObligationStatus.UNKNOWN: 0.5,
        ObligationStatus.IMPOSSIBLE: 0.0,
    }
    weighted = [
        (
            values[obligation.status],
            max(0.01, obligation.urgency),
        )
        for obligation in obligations
    ]
    total_weight = sum(weight for _, weight in weighted)
    return _FeatureObservation(
        value=(
            sum(value * weight for value, weight in weighted)
            / total_weight
        ),
        confidence=(
            sum(
                obligation.confidence * max(0.01, obligation.urgency)
                for obligation in obligations
            )
            / total_weight
        ),
    )


def _mobility(state: StrategicState, player: PlayerIndex) -> float | None:
    snapshot = state.observation.snapshot
    if snapshot is None:
        return None
    board = snapshot.player(player)
    if board.active is None:
        return 0.0
    if board.bench_count == 0:
        return 0.0
    retreat = (
        1.0
        if snapshot.turn_player_index == player
        and snapshot.turn_usage.retreated is not True
        else 0.5
    )
    return retreat


def _threat_denial(state: StrategicState, player: PlayerIndex) -> float | None:
    snapshot = state.observation.snapshot
    if snapshot is None:
        return None
    opponent = snapshot.player(PlayerIndex(1 - player))
    active = opponent.active
    if active is None or active.max_hp is None or active.hp is None:
        return None
    return _clamp((active.max_hp - active.hp) / max(1, active.max_hp), 0.0, 1.0)


def _prize_liability(
    state: StrategicState,
    player: PlayerIndex,
) -> _FeatureObservation | None:
    targets = [
        target
        for target in state.resource_ledger.prize_targets
        if target.owner == player
    ]
    if not targets:
        board_count = state.resource_ledger.query(
            # Import-free access is unnecessary here: board presence is a
            # typed ledger fact, not a Prize-value inference.
            BoardPresenceQuery(
                owner=player,
                allowed_zones=frozenset({Zone.ACTIVE, Zone.BENCH}),
            )
        )
        if board_count.confidence < 1.0 or board_count.visible_now > 0:
            return None
        return _FeatureObservation(value=0.0, confidence=1.0)
    # More exposed multi-Prize liabilities are worse.
    return _FeatureObservation(
        value=(
            -sum(target.prizes for target in targets)
            / max(1.0, 3 * len(targets))
        ),
        confidence=0.5,
    )


def _stranded_investment(
    state: StrategicState,
    player: PlayerIndex,
) -> float | None:
    snapshot = state.observation.snapshot
    if snapshot is None:
        return None
    board = snapshot.player(player)
    pokemon = (
        *(card for card in board.active_slots if card is not None),
        *board.visible_bench,
    )
    if not pokemon:
        return 0.0
    at_risk = 0.0
    total = 0.0
    for card in pokemon:
        # Effective units are the investment measure; physical card counts
        # never share a count field with them.
        investment = float(card.energy_count)
        total += investment
        if (
            card.hp is not None
            and card.max_hp is not None
            and card.hp <= card.max_hp / 3
        ):
            at_risk += investment
    return -(at_risk / max(1.0, total))


def _resource_exhaustion(
    state: StrategicState,
    player: PlayerIndex,
) -> float | None:
    snapshot = state.observation.snapshot
    if snapshot is None:
        return None
    view = snapshot.player(player)
    if view.deck_count is None or view.hand_count is None:
        return None
    return _clamp((view.deck_count + view.hand_count) / 60.0, 0.0, 1.0)


def _deck_out_safety(
    state: StrategicState,
    player: PlayerIndex,
) -> float | None:
    snapshot = state.observation.snapshot
    if snapshot is None:
        return None
    count = snapshot.player(player).deck_count
    if count is None:
        return None
    return _clamp(count / 8.0, 0.0, 1.0)


def _joint_graph_observation(
    state: StrategicState,
    player: PlayerIndex,
    metric: str,
) -> _FeatureObservation:
    """Expose bounded graph summaries only as within-class leaf evidence."""

    graph = state.plan_graphs[int(player)]
    viable = tuple(
        allocation
        for allocation in graph.allocations
        if allocation.status.value in {"exact", "possible"}
    )
    confidence = 0.25 if graph.truncated else 1.0
    if metric == "bundles":
        kinds = {
            goal.source_plan_id: goal.kind for goal in graph.goals
        }
        value = sum(
            PlanKind.ATTACK_THIS_TURN
            in {kinds.get(plan_id) for plan_id in allocation.plan_ids}
            and PlanKind.PREPARE_NEXT_ATTACKER
            in {kinds.get(plan_id) for plan_id in allocation.plan_ids}
            for allocation in viable
        )
        return _FeatureObservation(
            value=_clamp(value / max(1, graph.config.max_allocations)),
            confidence=confidence,
        )
    if metric == "conflicts":
        pair_capacity = max(1, len(graph.goals) * (len(graph.goals) - 1) // 2)
        return _FeatureObservation(
            value=1.0
            - _clamp(
                len(graph.mutually_exclusive_plan_pairs) / pair_capacity,
                0.0,
                1.0,
            ),
            confidence=confidence,
        )
    if metric == "resource_slack":
        values = tuple(
            allocation.minimum_resource_slack
            for allocation in viable
            if allocation.minimum_resource_slack is not None
        )
    else:
        values = tuple(
            allocation.minimum_deadline_phase_slack
            for allocation in viable
            if allocation.minimum_deadline_phase_slack is not None
        )
    return _FeatureObservation(
        value=(0.0 if not values else _clamp(max(values) / 4.0, 0.0, 1.0)),
        confidence=confidence,
    )


def _difference_feature(
    state: StrategicState,
    root: PlayerIndex,
    extractor: Any,
) -> tuple[float, bool, float]:
    own = extractor(state, root)
    opponent = extractor(state, PlayerIndex(1 - root))
    if own is None or opponent is None:
        return (0.0, False, 0.0)
    own_value = own.value if isinstance(own, _FeatureObservation) else float(own)
    opponent_value = (
        opponent.value
        if isinstance(opponent, _FeatureObservation)
        else float(opponent)
    )
    own_confidence = (
        own.confidence if isinstance(own, _FeatureObservation) else 1.0
    )
    opponent_confidence = (
        opponent.confidence
        if isinstance(opponent, _FeatureObservation)
        else 1.0
    )
    return (
        _clamp(own_value - opponent_value),
        True,
        min(own_confidence, opponent_confidence),
    )


_BACKUP_PLAN_KINDS = frozenset(
    {
        PlanKind.PREPARE_NEXT_ATTACKER,
        PlanKind.PRESERVE_ATTACKER,
        PlanKind.SURVIVE_OPPONENT_REPLY,
        PlanKind.ESCAPE_LOCK,
        PlanKind.DENY_OPPONENT_ATTACK,
        PlanKind.AVOID_DECK_OUT,
        PlanKind.RESOURCE_EXHAUSTION,
    }
)
_CRITICAL_PLAN_KINDS = frozenset(
    {
        PlanKind.WIN_NOW,
        PlanKind.ATTACK_THIS_TURN,
        PlanKind.SURVIVE_OPPONENT_REPLY,
        PlanKind.ESCAPE_LOCK,
        PlanKind.AVOID_DECK_OUT,
    }
)


def _milestone_terminal_class(
    state: StrategicState,
) -> DeterministicTerminalClass:
    terminal = terminal_result_oracle(
        state.observation,
        root_player=state.root_player,
    )
    if terminal.status == OracleStatus.PROVEN_FALSE:
        return DeterministicTerminalClass.LIVE
    if terminal.status != OracleStatus.PROVEN_TRUE or not isinstance(
        terminal.value,
        Mapping,
    ):
        return DeterministicTerminalClass.UNKNOWN
    return {
        "loss": DeterministicTerminalClass.LOSS,
        "draw": DeterministicTerminalClass.DRAW,
        "win": DeterministicTerminalClass.WIN,
    }.get(
        str(terminal.value.get("outcome")),
        DeterministicTerminalClass.UNKNOWN,
    )


def _root_attack_count(state: StrategicState) -> int:
    return sum(
        isinstance(event, AttackEvent)
        and event.player_index == state.root_player
        for event in state.observation.events
    )


def _next_attacker_readiness(state: StrategicState) -> int | None:
    routes = tuple(
        attack
        for attack in state.attack_states
        if attack.actor == state.root_player
        and attack.timing == "next"
        and attack.productive
    )
    if not routes or any(
        attack.confidence != 1.0 or attack.missing_energy_units is None
        for attack in routes
    ):
        return None
    burdens = (
        attack.missing_energy_units
        + len(attack.required_evolution_cards)
        + int(attack.route.requires_promotion)
        for attack in routes
    )
    # Four transparent readiness bands: 3 means no remaining setup burden;
    # 2/1 mean one/two exact steps; 0 means three or more exact steps.
    return max(max(0, 3 - burden) for burden in burdens)


def _prize_clock_lower_bound(state: StrategicState) -> int | None:
    routes = tuple(
        route
        for route in state.prize_routes
        if route.actor == state.root_player
    )
    if len(routes) != 1:
        return None
    route = routes[0]
    if (
        route.attack_count_lower_bound is None
        or route.confidence != 1.0
        or not route.complete_over_visible_targets
    ):
        return None
    return route.attack_count_lower_bound


def _survival_redundancy(state: StrategicState) -> int | None:
    survival = state.survival_states[int(state.root_player)]
    if survival is None:
        return None
    board_count = int(survival.active_occupied) + survival.bench_occupied
    return max(0, board_count - 1)


def _root_plan_semantics_complete(state: StrategicState) -> bool:
    return not any(
        uncertainty.code == "controlled_profile_unknown_semantics"
        for uncertainty in state.uncertainty
    )


def _viable_backup_plan_count(
    state: StrategicState,
    terminal_class: DeterministicTerminalClass,
) -> int | None:
    if terminal_class in {
        DeterministicTerminalClass.LOSS,
        DeterministicTerminalClass.DRAW,
        DeterministicTerminalClass.WIN,
    }:
        return 0
    if not _root_plan_semantics_complete(state):
        return None
    plans = tuple(
        plan
        for plan in state.plans
        if plan.actor == state.root_player and plan.kind in _BACKUP_PLAN_KINDS
    )
    if any(
        plan.confidence != 1.0 or plan.status == PlanStatus.UNKNOWN
        for plan in plans
    ):
        return None
    graph = state.plan_graphs[int(state.root_player)]
    if graph.truncated:
        return None
    attack_ids = {
        plan.plan_id
        for plan in state.plans
        if plan.actor == state.root_player
        and plan.kind == PlanKind.ATTACK_THIS_TURN
        and plan.status in {PlanStatus.FEASIBLE, PlanStatus.SATISFIED}
    }
    compatible_backup_ids = {
        plan_id
        for allocation in graph.allocations
        if allocation.status.value in {"exact", "possible"}
        and (
            not attack_ids
            or attack_ids.intersection(allocation.plan_ids)
        )
        for plan_id in allocation.plan_ids
    }
    return sum(
        plan.status in {PlanStatus.FEASIBLE, PlanStatus.SATISFIED}
        and plan.plan_id in compatible_backup_ids
        for plan in plans
    )


def _plan_semantic_key(plan: Any) -> tuple[object, ...]:
    return (
        plan.kind,
        plan.target_entities,
        plan.goal_predicate,
    )


def _destroyed_critical_plans(
    before: StrategicState,
    after: StrategicState,
    *,
    terminal_class: DeterministicTerminalClass,
    attacks_this_turn: int,
) -> tuple[int | None, frozenset[PlanKind]]:
    if not _root_plan_semantics_complete(before) or not (
        _root_plan_semantics_complete(after)
    ):
        return None, frozenset()
    critical = tuple(
        plan
        for plan in before.plans
        if plan.actor == before.root_player
        and plan.kind in _CRITICAL_PLAN_KINDS
        and plan.status != PlanStatus.IMPOSSIBLE
    )
    if any(
        plan.confidence != 1.0 or plan.status == PlanStatus.UNKNOWN
        for plan in critical
    ):
        return None, frozenset()
    if terminal_class == DeterministicTerminalClass.LOSS:
        return len(critical), frozenset(plan.kind for plan in critical)
    if terminal_class in {
        DeterministicTerminalClass.WIN,
        DeterministicTerminalClass.DRAW,
    }:
        return 0, frozenset()
    after_by_id = {plan.plan_id: plan for plan in after.plans}
    after_by_semantics: dict[tuple[object, ...], list[Any]] = {}
    for plan in after.plans:
        if plan.actor != after.root_player:
            continue
        after_by_semantics.setdefault(_plan_semantic_key(plan), []).append(plan)
    destroyed_count = 0
    destroyed_kinds: set[PlanKind] = set()
    for plan in critical:
        successor = after_by_id.get(plan.plan_id)
        if successor is None:
            semantic_matches = after_by_semantics.get(_plan_semantic_key(plan), ())
            if len(semantic_matches) == 1:
                successor = semantic_matches[0]
        if successor is None:
            achieved_attack = (
                attacks_this_turn > 0
                and plan.kind in {PlanKind.ATTACK_THIS_TURN, PlanKind.WIN_NOW}
            )
            if achieved_attack:
                continue
            return None, frozenset()
        if successor.confidence != 1.0 or successor.status == PlanStatus.UNKNOWN:
            return None, frozenset()
        if successor.status == PlanStatus.IMPOSSIBLE:
            destroyed_count += 1
            destroyed_kinds.add(plan.kind)
    return destroyed_count, frozenset(destroyed_kinds)


def _event_card_reference(event: object) -> object | None:
    if isinstance(event, (PlayEvent, AttachEvent, EvolveEvent)):
        return event.card
    if isinstance(event, MoveCardEvent) and Zone.from_area(
        event.to_area
    ) == Zone.DISCARD:
        return event.card
    return None


def _critical_resource_consumption(
    before: StrategicState,
    after: StrategicState,
) -> int | None:
    critical_plan_ids = {
        plan.plan_id
        for plan in before.plans
        if plan.actor == before.root_player and plan.kind in _CRITICAL_PLAN_KINDS
    }
    obligations = tuple(
        obligation
        for obligation in before.obligations
        if obligation.plan_id in critical_plan_ids
        and obligation.status == ObligationStatus.SATISFIED
    )
    if any(
        obligation.confidence != 1.0
        or not any(
            resource.startswith("card:")
            for resource in obligation.satisfying_resources
        )
        for obligation in obligations
    ):
        return None
    critical_resources = {
        resource
        for obligation in obligations
        for resource in obligation.satisfying_resources
        if resource.startswith("card:")
    }
    consumed: set[str] = set()
    for event in after.observation.events:
        if getattr(event, "player_index", None) != before.root_player:
            continue
        reference = _event_card_reference(event)
        if reference is None:
            continue
        card_id = getattr(reference, "card_id", None)
        serial = getattr(reference, "serial", None)
        if card_id is None:
            return None
        generic = f"card:{card_id}"
        exact = f"card:{card_id}:serial:{serial}"
        if serial is None and any(
            resource.startswith(f"{generic}:serial:")
            for resource in critical_resources
        ):
            return None
        if generic in critical_resources or exact in critical_resources:
            consumed.add(exact if serial is not None else generic)
    return len(consumed)


def _remaining_mobility(
    state: StrategicState,
    terminal_class: DeterministicTerminalClass,
) -> int | None:
    if terminal_class in {
        DeterministicTerminalClass.LOSS,
        DeterministicTerminalClass.DRAW,
        DeterministicTerminalClass.WIN,
    }:
        return 0
    snapshot = state.observation.snapshot
    if snapshot is None:
        return None
    board = snapshot.player(state.root_player)
    if board.active is None:
        return 0 if board.bench_count == 0 else None
    if board.bench_count == 0:
        return 0
    if snapshot.turn_player_index == state.root_player:
        if snapshot.turn_usage.retreated is None:
            return None
        if snapshot.turn_usage.retreated:
            return 0
    return board.bench_count


def build_deterministic_milestone_vector(
    before: StrategicState,
    after: StrategicState,
) -> DeterministicMilestoneVector:
    """Build deterministic line milestones from a trusted pre/post pair."""

    if before.root_player != after.root_player:
        raise ValueError("milestone states must use the same root player")
    root = before.root_player
    for label, state in (("before", before), ("after", after)):
        snapshot = state.observation.snapshot
        if snapshot is None or snapshot.view_player_index != root:
            raise ValueError(f"{label} milestone state is not a root-safe view")

    terminal_class = _milestone_terminal_class(after)
    attacks_this_turn = _root_attack_count(after)
    destroyed, destroyed_kinds = _destroyed_critical_plans(
        before,
        after,
        terminal_class=terminal_class,
        attacks_this_turn=attacks_this_turn,
    )
    catastrophic = (
        True
        if terminal_class == DeterministicTerminalClass.LOSS
        else False
        if terminal_class
        in {
            DeterministicTerminalClass.LIVE,
            DeterministicTerminalClass.DRAW,
            DeterministicTerminalClass.WIN,
        }
        else None
    )
    diagnostics: list[str] = []
    axes = {
        "next_attacker_readiness": _next_attacker_readiness(after),
        "prize_clock_lower_bound": _prize_clock_lower_bound(after),
        "survival_redundancy": _survival_redundancy(after),
        "viable_backup_plan_count": _viable_backup_plan_count(
            after,
            terminal_class,
        ),
        "destroyed_critical_plan_count": destroyed,
        "critical_resource_consumption": _critical_resource_consumption(
            before,
            after,
        ),
        "remaining_mobility": _remaining_mobility(after, terminal_class),
    }
    diagnostics.extend(
        f"milestone_unknown:{name}"
        for name, value in axes.items()
        if value is None
    )
    return DeterministicMilestoneVector(
        terminal_class=terminal_class,
        attacks_this_turn=attacks_this_turn,
        next_attacker_readiness=axes["next_attacker_readiness"],
        prize_clock_lower_bound=axes["prize_clock_lower_bound"],
        survival_redundancy=axes["survival_redundancy"],
        viable_backup_plan_count=axes["viable_backup_plan_count"],
        destroyed_critical_plan_count=axes[
            "destroyed_critical_plan_count"
        ],
        critical_resource_consumption=axes[
            "critical_resource_consumption"
        ],
        remaining_mobility=axes["remaining_mobility"],
        catastrophic_failure=catastrophic,
        evidence=(
            "root_safe_predecessor",
            "root_safe_executed_successor",
            f"terminal_class:{terminal_class.value}",
            f"root_attack_events:{attacks_this_turn}",
            *(f"destroyed_plan_kind:{kind.value}" for kind in destroyed_kinds),
        ),
        diagnostics=tuple(diagnostics),
    )


def compare_deterministic_milestones(
    first: DeterministicMilestoneVector,
    second: DeterministicMilestoneVector,
) -> MilestoneDominance:
    """Return strict Pareto dominance without imputing unknown axes.

    Exact terminal class is ordered outside this partial comparison.  Shared
    unknown axes are ignored, but differing known/unknown masks are not
    comparable: one line cannot dominate another using evidence the other line
    never established.
    """

    return _compare_deterministic_milestone_values(
        first,
        second,
        first.pareto_values(),
        second.pareto_values(),
    )


def _compare_deterministic_milestone_values(
    first: DeterministicMilestoneVector,
    second: DeterministicMilestoneVector,
    first_values: tuple[int | None, ...],
    second_values: tuple[int | None, ...],
) -> MilestoneDominance:
    """Compare milestones with caller-cached exact Pareto projections."""

    if first.terminal_class != second.terminal_class:
        return MilestoneDominance.UNKNOWN
    first_mask = tuple(value is not None for value in first_values)
    second_mask = tuple(value is not None for value in second_values)
    if first_mask != second_mask or not any(first_mask):
        return MilestoneDominance.UNKNOWN
    comparable = tuple(
        (int(first_value), int(second_value))
        for first_value, second_value in zip(
            first_values,
            second_values,
            strict=True,
        )
        if first_value is not None and second_value is not None
    )
    first_better = any(
        first_value > second_value
        for first_value, second_value in comparable
    )
    second_better = any(
        second_value > first_value
        for first_value, second_value in comparable
    )
    if not first_better and not second_better:
        return MilestoneDominance.EQUIVALENT
    if first_better and not second_better:
        return MilestoneDominance.FIRST_DOMINATES
    if second_better and not first_better:
        return MilestoneDominance.SECOND_DOMINATES
    return MilestoneDominance.INCOMPARABLE


def evaluate_leaf(
    state: StrategicState,
    *,
    boundary: str,
    baseline_state: StrategicState | None = None,
    weights: Mapping[str, float] = DEFAULT_LEAF_WEIGHTS,
    learned_model: LeafValueAdvisor | None = None,
    prefer_learned: bool = False,
) -> LeafEvaluation:
    """Evaluate a leaf from the fixed root player's perspective."""

    deterministic_milestones = (
        None
        if baseline_state is None
        else build_deterministic_milestone_vector(baseline_state, state)
    )
    terminal = terminal_result_oracle(
        state.observation,
        root_player=state.root_player,
    )
    if terminal.status == OracleStatus.PROVEN_TRUE:
        payload = terminal.value if isinstance(terminal.value, Mapping) else {}
        utility = float(payload.get("utility", 0.0))
        return LeafEvaluation(
            root_player=state.root_player,
            boundary=boundary,
            terminal_result=str(payload.get("outcome", "terminal")),
            feature_values={},
            feature_mask={},
            feature_confidence={},
            heuristic_utility=utility,
            learned_utility=None,
            selected_utility_source="terminal",
            overall_confidence=1.0,
            deterministic_milestones=deterministic_milestones,
            diagnostics=("terminal_utility_overrides_nonterminal_features",),
        )

    extractors = {
        "prize_route_distance": _prize_distance,
        "current_attack_readiness": _attack_readiness,
        "next_attacker_readiness": _next_readiness,
        "board_survival_redundancy": (
            lambda candidate, player: (
                None
                if _player_board_count(candidate, player) is None
                else _clamp(
                    _player_board_count(candidate, player) / 6.0,
                    0.0,
                    1.0,
                )
            )
        ),
        "resource_obligation_coverage": _obligation_coverage,
        "mobility": _mobility,
        "opponent_threat_denial": _threat_denial,
        "prize_liability": _prize_liability,
        "stranded_investment": _stranded_investment,
        "resource_exhaustion": _resource_exhaustion,
        "deck_out_risk": _deck_out_safety,
        "compatible_attacker_bundles": (
            lambda candidate, player: _joint_graph_observation(
                candidate,
                player,
                "bundles",
            )
        ),
        "joint_plan_conflict_avoidance": (
            lambda candidate, player: _joint_graph_observation(
                candidate,
                player,
                "conflicts",
            )
        ),
        "joint_resource_slack": (
            lambda candidate, player: _joint_graph_observation(
                candidate,
                player,
                "resource_slack",
            )
        ),
        "joint_deadline_slack": (
            lambda candidate, player: _joint_graph_observation(
                candidate,
                player,
                "deadline_slack",
            )
        ),
    }
    feature_values: dict[str, float] = {}
    masks: dict[str, bool] = {}
    confidences: dict[str, float] = {}
    for name, extractor in extractors.items():
        value, present, confidence = _difference_feature(
            state,
            state.root_player,
            extractor,
        )
        feature_values[name] = value
        masks[name] = present
        confidences[name] = confidence

    heuristic = sum(
        weights.get(name, 0.0) * feature_values[name]
        for name in feature_values
        if masks[name]
    )
    heuristic = _clamp(heuristic, -0.99, 0.99)
    learned_utility: float | None = None
    learned_confidence = 0.0
    diagnostics: list[str] = []
    if learned_model is not None:
        try:
            state_evaluator = getattr(
                learned_model,
                "evaluate_state",
                None,
            )
            prediction = (
                state_evaluator(state, feature_values, masks)
                if callable(state_evaluator)
                else learned_model.evaluate(feature_values, masks)
            )
            raw = getattr(prediction, "raw_utility", prediction)
            learned_utility = _clamp(float(raw), -0.99, 0.99)
            learned_confidence = _clamp(
                float(getattr(prediction, "confidence", 0.5)),
                0.0,
                1.0,
            )
            diagnostics.extend(
                str(item)
                for item in getattr(prediction, "diagnostics", ())
            )
        except Exception as exc:
            diagnostics.append(
                f"learned_value_fallback:{type(exc).__name__}"
            )
    selected = (
        "learned"
        if prefer_learned and learned_utility is not None
        else "heuristic"
    )
    present_confidences = [
        confidences[name] for name in masks if masks[name]
    ]
    overall = (
        sum(present_confidences) / len(feature_values)
        if feature_values
        else 0.0
    )
    if selected == "learned":
        overall = min(overall, learned_confidence)
    return LeafEvaluation(
        root_player=state.root_player,
        boundary=boundary,
        terminal_result=None,
        feature_values=feature_values,
        feature_mask=masks,
        feature_confidence=confidences,
        heuristic_utility=heuristic,
        learned_utility=learned_utility,
        selected_utility_source=selected,
        overall_confidence=overall,
        deterministic_milestones=deterministic_milestones,
        diagnostics=tuple(diagnostics),
    )


def _categorical_true(result: OracleResult | None) -> bool:
    """Return whether an oracle is exact enough for strict ordering."""

    return bool(
        result is not None
        and result.status == OracleStatus.PROVEN_TRUE
        and result.confidence == 1.0
        and not result.assumptions
        and bool(result.evidence)
    )


def _requirement_structure_key(requirement: Requirement) -> tuple[object, ...]:
    """Stable semantic identity excluding quantity and current proof state."""

    query = requirement.resource_query
    # ``location_or_state_constraint`` is explanatory prose and generated
    # constraints embed quantities (for example, ``attach 2 ...``), so it is
    # deliberately excluded from structural identity too.
    return (
        type(query),
        query,
        requirement.deadline,
        requirement.alternatives,
        requirement.reusable_or_consumed,
        requirement.use,
        requirement.target,
    )


def _match_goal_requirements(
    before: GoalCertificate,
    after: GoalCertificate,
) -> tuple[
    tuple[tuple[Requirement, Requirement], ...],
    tuple[Requirement, ...],
    tuple[Requirement, ...],
]:
    """Match exact IDs first, then unique structural requirements."""

    before_by_id = {
        requirement.requirement_id: requirement
        for requirement in before.plan.requirements
    }
    after_by_id = {
        requirement.requirement_id: requirement
        for requirement in after.plan.requirements
    }
    pairs: list[tuple[Requirement, Requirement]] = [
        (before_by_id[requirement_id], after_by_id[requirement_id])
        for requirement_id in sorted(before_by_id.keys() & after_by_id.keys())
    ]
    unmatched_before = {
        requirement_id: requirement
        for requirement_id, requirement in before_by_id.items()
        if requirement_id not in after_by_id
    }
    unmatched_after = {
        requirement_id: requirement
        for requirement_id, requirement in after_by_id.items()
        if requirement_id not in before_by_id
    }
    before_by_structure: dict[tuple[object, ...], list[Requirement]] = {}
    after_by_structure: dict[tuple[object, ...], list[Requirement]] = {}
    for requirement in unmatched_before.values():
        before_by_structure.setdefault(
            _requirement_structure_key(requirement), []
        ).append(requirement)
    for requirement in unmatched_after.values():
        after_by_structure.setdefault(
            _requirement_structure_key(requirement), []
        ).append(requirement)
    matched_before_ids: set[str] = set()
    matched_after_ids: set[str] = set()
    for structure in sorted(
        before_by_structure.keys() & after_by_structure.keys(),
        key=repr,
    ):
        before_group = sorted(
            before_by_structure[structure],
            key=lambda item: item.requirement_id,
        )
        after_group = sorted(
            after_by_structure[structure],
            key=lambda item: item.requirement_id,
        )
        for before_requirement, after_requirement in zip(
            before_group,
            after_group,
            strict=False,
        ):
            pairs.append((before_requirement, after_requirement))
            matched_before_ids.add(before_requirement.requirement_id)
            matched_after_ids.add(after_requirement.requirement_id)

    removed = tuple(
        sorted(
            (
                requirement
                for requirement_id, requirement in unmatched_before.items()
                if requirement_id not in matched_before_ids
            ),
            key=lambda item: item.requirement_id,
        )
    )
    added = tuple(
        sorted(
            (
                requirement
                for requirement_id, requirement in unmatched_after.items()
                if requirement_id not in matched_after_ids
            ),
            key=lambda item: item.requirement_id,
        )
    )
    return (
        tuple(
            sorted(
                pairs,
                key=lambda pair: (
                    pair[0].requirement_id,
                    pair[1].requirement_id,
                ),
            )
        ),
        removed,
        added,
    )


def _compare_reachability(
    before: GoalCertificate,
    after: GoalCertificate,
) -> tuple[bool, bool, bool, tuple[str, ...], tuple[str, ...]]:
    """Compare like-for-like requirement proofs without inventing routes.

    The return values are ``improved``, ``weakened``, whether every relevant
    reachability comparison is categorical, evidence, and diagnostics.  An
    absent/unknown proof can soften a transition, but never acts as an exact
    invalidation oracle.
    """

    matched, removed, added = _match_goal_requirements(before, after)
    improved = False
    weakened = False
    categorical = True
    evidence: list[str] = []
    diagnostics: list[str] = []

    before_consumed = set(before.consumed_requirement_ids)
    after_consumed = set(after.consumed_requirement_ids)
    before_slack = dict(before.slack_by_requirement)
    after_slack = dict(after.slack_by_requirement)

    for before_requirement, after_requirement in matched:
        before_id = before_requirement.requirement_id
        after_id = after_requirement.requirement_id
        comparison_id = (
            before_id if before_id == after_id else f"{before_id}->{after_id}"
        )
        if after_requirement.quantity > before_requirement.quantity:
            weakened = True
        elif after_requirement.quantity < before_requirement.quantity:
            improved = True

        before_reach = before_requirement.reachability
        after_reach = after_requirement.reachability
        if before_reach is None and after_reach is None:
            pass
        elif before_reach is None:
            improved = True
            categorical = False
            diagnostics.append(
                f"goal_reachability_added_without_prior_baseline:{comparison_id}"
            )
            assert after_reach is not None
            evidence.extend(after_reach.evidence)
        elif after_reach is None:
            weakened = True
            categorical = False
            diagnostics.append(
                f"successor_reachability_proof_missing:{comparison_id}"
            )
            evidence.extend(before_reach.evidence)
        else:
            evidence.extend((*before_reach.evidence, *after_reach.evidence))
            categorical = (
                categorical
                and before_reach.is_categorical
                and after_reach.is_categorical
            )
            before_rank = goal_transition_reachability_strength(
                before_reach.status
            )
            after_rank = goal_transition_reachability_strength(
                after_reach.status
            )
            if before_rank is None or after_rank is None:
                if before_reach.status != after_reach.status:
                    categorical = False
                    diagnostics.append(
                        "goal_reachability_status_incomparable:"
                        f"{comparison_id}"
                    )
            elif after_rank < before_rank:
                weakened = True
            elif after_rank > before_rank:
                improved = True
            elif (
                after_reach.guaranteed_quantity - after_requirement.quantity
                < before_reach.guaranteed_quantity
                - before_requirement.quantity
            ):
                weakened = True
            elif (
                after_reach.guaranteed_quantity - after_requirement.quantity
                > before_reach.guaranteed_quantity
                - before_requirement.quantity
            ):
                improved = True
            elif (
                after_reach.possible_quantity - after_requirement.quantity
                < before_reach.possible_quantity - before_requirement.quantity
            ):
                weakened = True
            elif (
                after_reach.possible_quantity - after_requirement.quantity
                > before_reach.possible_quantity - before_requirement.quantity
            ):
                improved = True

        before_was_consumed = before_id in before_consumed
        after_was_consumed = after_id in after_consumed
        if after_was_consumed and not before_was_consumed:
            improved = True
        if before_was_consumed and not after_was_consumed and not after.achieved:
            weakened = True

        before_has_slack = before_id in before_slack
        after_has_slack = after_id in after_slack
        if not before_has_slack and after_has_slack:
            improved = True
            categorical = False
            diagnostics.append(
                f"goal_slack_added_without_prior_baseline:{comparison_id}"
            )
        elif before_has_slack and not after_has_slack:
            weakened = True
            categorical = False
            diagnostics.append(
                f"successor_goal_slack_missing:{comparison_id}"
            )
        elif before_has_slack and after_has_slack:
            if after_slack[after_id] < before_slack[before_id]:
                weakened = True
            elif after_slack[after_id] > before_slack[before_id]:
                improved = True

    for requirement in added:
        weakened = True
        reachability = requirement.reachability
        if reachability is None or not reachability.is_categorical:
            categorical = False
            diagnostics.append(
                "successor_goal_requirement_added_without_categorical_proof:"
                f"{requirement.requirement_id}"
            )
        else:
            evidence.extend(reachability.evidence)

    for requirement in removed:
        improved = True
        reachability = requirement.reachability
        proven_satisfied = (
            after.achieved
            or requirement.requirement_id in before_consumed
        )
        if not proven_satisfied:
            categorical = False
            diagnostics.append(
                "prior_goal_requirement_removed_without_satisfaction_proof:"
                f"{requirement.requirement_id}"
            )
        elif reachability is not None:
            evidence.extend(reachability.evidence)

    matched_before_ids = {
        requirement.requirement_id for requirement, _ in matched
    }
    matched_after_ids = {
        requirement.requirement_id for _, requirement in matched
    }
    unmatched_consumed_before = before_consumed - matched_before_ids
    unmatched_consumed_after = after_consumed - matched_after_ids
    if unmatched_consumed_after:
        improved = True
    if unmatched_consumed_before and not after.achieved:
        # Removed consumed requirements were handled above as progress.  Only
        # a consumed requirement that disappeared without a matched/removed
        # plan requirement would be a genuine proof-shape inconsistency.
        removed_ids = {
            requirement.requirement_id for requirement in removed
        }
        unexplained = unmatched_consumed_before - removed_ids
        if unexplained:
            categorical = False
            diagnostics.append(
                "prior_consumed_requirement_unmatched:"
                + ",".join(sorted(unexplained))
            )

    # A rebuilt certificate may reserve a different concrete witness while
    # proving the same goal.  Record that fact, but do not interpret it as
    # loss: only an explicit invalidation oracle may establish destruction.
    if set(before.reserved_resource_ids) != set(after.reserved_resource_ids):
        evidence.append("goal_reserved_resource_witness_changed")

    return (
        improved,
        weakened,
        categorical,
        tuple(evidence),
        tuple(diagnostics),
    )


def classify_goal_transition(
    before: GoalCertificate,
    *,
    after: GoalCertificate | None = None,
    invalidation: OracleResult | None = None,
) -> GoalTransition:
    """Classify one CABT successor relative to an existing certificate.

    Absence of a rebuilt certificate is not proof of destruction.  A hard
    ``DESTROYS`` result requires an explicit exact invalidation oracle; this
    is the fail-open boundary that prevents incomplete semantics from
    fabricating tactical prohibitions.
    """

    if after is not None and after.goal_id != before.goal_id:
        raise ValueError("before and after certificates identify different goals")
    if invalidation is not None and invalidation.status == OracleStatus.PROVEN_TRUE:
        categorical = before.is_categorical and _categorical_true(invalidation)
        confidence = min(before.confidence, invalidation.confidence)
        return GoalTransition(
            before=before,
            after=after,
            relation=GoalRelation.DESTROYS,
            categorical=categorical,
            confidence=confidence,
            evidence=(*before.evidence, *invalidation.evidence),
            diagnostics=(
                ()
                if categorical
                else ("goal_invalidation_not_categorical",)
            ),
        )
    if after is None:
        diagnostics = ["successor_goal_proof_missing"]
        if invalidation is not None:
            diagnostics.extend(invalidation.diagnostics)
        return GoalTransition(
            before=before,
            after=None,
            relation=GoalRelation.UNKNOWN,
            categorical=False,
            confidence=(
                min(before.confidence, invalidation.confidence)
                if invalidation is not None
                else 0.0
            ),
            evidence=before.evidence,
            diagnostics=tuple(diagnostics),
        )

    achieved_now = after.achieved and not before.achieved
    improved = achieved_now
    weakened = before.achieved and not after.achieved
    if not achieved_now:
        if after.semantic_actions_remaining < before.semantic_actions_remaining:
            improved = True
        elif after.semantic_actions_remaining > before.semantic_actions_remaining:
            weakened = True

    (
        reachability_improved,
        reachability_weakened,
        reachability_categorical,
        reachability_evidence,
        reachability_diagnostics,
    ) = _compare_reachability(before, after)
    if not achieved_now:
        improved = improved or reachability_improved
        weakened = weakened or reachability_weakened

    relation = (
        GoalRelation.WEAKENS
        if weakened
        else GoalRelation.IMPROVES
        if improved
        else GoalRelation.PRESERVES
    )
    categorical = (
        before.is_categorical
        and after.is_categorical
        and reachability_categorical
    )
    confidence = min(before.confidence, after.confidence)
    diagnostics = list(reachability_diagnostics)
    if not categorical:
        diagnostics.append("goal_preservation_not_proven_across_full_scope")
    return GoalTransition(
        before=before,
        after=after,
        relation=relation,
        categorical=categorical,
        confidence=confidence,
        evidence=(
            *before.evidence,
            *after.evidence,
            *reachability_evidence,
        ),
        diagnostics=tuple(diagnostics),
    )


def classify_line_outcome(
    line_id: str,
    *,
    within_class: WithinClassEvaluation,
    semantic_action_count: int,
    deterministic_milestones: DeterministicMilestoneVector | None = None,
    terminal: OracleResult | None = None,
    forced_win: OracleResult | None = None,
    avoidable_immediate_loss: OracleResult | None = None,
    goal_transition: GoalTransition | None = None,
    evidence: tuple[str, ...] = (),
) -> LineOutcome:
    """Create the narrow outer classification for a successor/line."""

    outcome_class = LineOutcomeClass.UNRESOLVED
    proof_facts: list[str] = []
    terminal_outcome: str | None = None
    if terminal is not None:
        if terminal.fact != "terminal_result":
            raise ValueError("terminal must be a terminal_result oracle")
        if _categorical_true(terminal) and isinstance(terminal.value, Mapping):
            raw_outcome = terminal.value.get("outcome")
            terminal_outcome = (
                str(raw_outcome) if raw_outcome is not None else None
            )
            proof_facts.append(terminal.fact)
    if terminal_outcome == "win":
        outcome_class = LineOutcomeClass.PROVEN_TERMINAL_WIN
    elif terminal_outcome == "draw":
        outcome_class = LineOutcomeClass.PROVEN_TERMINAL_DRAW
    elif terminal_outcome == "loss":
        outcome_class = LineOutcomeClass.PROVEN_TERMINAL_LOSS
    elif _categorical_true(forced_win):
        outcome_class = LineOutcomeClass.PROVEN_FORCED_WIN
        assert forced_win is not None
        proof_facts.append(forced_win.fact)
    elif _categorical_true(avoidable_immediate_loss):
        outcome_class = LineOutcomeClass.PROVEN_AVOIDABLE_IMMEDIATE_LOSS
        assert avoidable_immediate_loss is not None
        proof_facts.append(avoidable_immediate_loss.fact)
    elif goal_transition is not None and goal_transition.categorical:
        if goal_transition.relation == GoalRelation.DESTROYS:
            outcome_class = LineOutcomeClass.CERTIFIED_GOAL_DESTROYED
        elif goal_transition.relation in {
            GoalRelation.IMPROVES,
            GoalRelation.PRESERVES,
            GoalRelation.WEAKENS,
        }:
            # Improvement/weakening affects value inside the class.  The
            # strict fact is simply whether the certified objective survives.
            outcome_class = LineOutcomeClass.CERTIFIED_GOAL_PRESERVED
        proof_facts.extend(goal_transition.evidence)
    return LineOutcome(
        line_id=line_id,
        outcome_class=outcome_class,
        within_class=within_class,
        semantic_action_count=semantic_action_count,
        deterministic_milestones=deterministic_milestones,
        goal_transition=goal_transition,
        proof_facts=tuple(proof_facts),
        evidence=evidence,
    )


def line_preference_key(
    outcome: LineOutcome,
    *,
    posture: RiskPosture = RiskPosture.BALANCED,
) -> tuple[float | int | str, ...]:
    """Ascending residual key; lower keys identify stronger lines.

    A single-item key cannot encode a partial Pareto order.  Pairwise complete
    line selection must call :func:`compare_line_outcomes`, which applies
    deterministic milestone dominance before this scalar fallback.
    """

    return (
        -_LINE_OUTCOME_RANK[outcome.outcome_class],
        -outcome.within_class.comparison_value(posture),
        -outcome.within_class.confidence,
        outcome.within_class.catastrophic_risk,
        outcome.semantic_action_count,
        outcome.line_id,
    )


def compare_line_outcomes(
    first: LineOutcome,
    second: LineOutcome,
    *,
    posture: RiskPosture = RiskPosture.BALANCED,
) -> int:
    """Compare complete lines; ``-1`` prefers first and ``1`` prefers second.

    Exact outer classes remain authoritative.  Pareto dominance is consulted
    only when both lines have the same categorical class.  Unknown or mixed
    milestone relations are genuinely incomparable and therefore fall back to
    the existing risk-adjusted within-class scalar and stable tie-breaks.
    """

    first_rank = _LINE_OUTCOME_RANK[first.outcome_class]
    second_rank = _LINE_OUTCOME_RANK[second.outcome_class]
    if first_rank != second_rank:
        return -1 if first_rank > second_rank else 1
    if (
        first.outcome_class == second.outcome_class
        and first.deterministic_milestones is not None
        and second.deterministic_milestones is not None
    ):
        dominance = compare_deterministic_milestones(
            first.deterministic_milestones,
            second.deterministic_milestones,
        )
        if dominance == MilestoneDominance.FIRST_DOMINATES:
            return -1
        if dominance == MilestoneDominance.SECOND_DOMINATES:
            return 1
    first_key = line_preference_key(first, posture=posture)
    second_key = line_preference_key(second, posture=posture)
    if first_key == second_key:
        return 0
    return -1 if first_key < second_key else 1


def line_outcome_rank(outcome_class: LineOutcomeClass) -> int:
    """Expose the shared categorical rank to search aggregation."""

    return _LINE_OUTCOME_RANK[outcome_class]


_HARD_CLASSIFICATION_RANK: Mapping[HardClassification, int] = (
    MappingProxyType(
        {
            HardClassification.FORCED: 4,
            HardClassification.NONE: 3,
            HardClassification.UNKNOWN: 2,
            HardClassification.DOMINATED: 1,
            HardClassification.FORBIDDEN: 0,
        }
    )
)
_CANDIDATE_SCORE_NORMALIZER = sum(
    abs(weight) for weight in DEFAULT_CANDIDATE_WEIGHTS.values()
)


def _assessment_preference_components(
    assessment: HeuristicAssessment,
    *,
    posture: RiskPosture,
) -> tuple[
    tuple[
        PolicyDecisionLevel,
        float | int | str | tuple[int, ...],
    ],
    ...,
]:
    """Return named ascending-key components for one policy comparison."""

    candidate = assessment.candidate
    selected_indices = tuple(getattr(candidate, "selected_indices", ()))
    candidate_id = str(getattr(candidate, "candidate_id", repr(candidate)))
    outcome = assessment.line_outcome
    if outcome is None:
        outcome_rank = _LINE_OUTCOME_RANK[LineOutcomeClass.UNRESOLVED]
        comparison_value = (
            assessment.total_score / _CANDIDATE_SCORE_NORMALIZER
        )
        confidence = assessment.confidence
        catastrophic_risk = 0.0
        semantic_action_count = 1
    else:
        outcome_rank = _LINE_OUTCOME_RANK[outcome.outcome_class]
        comparison_value = outcome.within_class.comparison_value(posture)
        confidence = outcome.within_class.confidence
        catastrophic_risk = outcome.within_class.catastrophic_risk
        semantic_action_count = outcome.semantic_action_count
    return (
        # A policy-forbidden action cannot be rescued by an attractive score
        # or even a contradictory terminal annotation.  Other hard labels are
        # compared after authoritative line outcomes so an intent/forced hint
        # cannot hide a simulator-proven loss.
        (
            PolicyDecisionLevel.HARD_SAFETY,
            0
            if assessment.hard_classification
            != HardClassification.FORBIDDEN
            else 1,
        ),
        (PolicyDecisionLevel.DETERMINISTIC_OUTCOME, -outcome_rank),
        (
            PolicyDecisionLevel.HARD_CLASSIFICATION,
            -_HARD_CLASSIFICATION_RANK[assessment.hard_classification],
        ),
        (PolicyDecisionLevel.WITHIN_CLASS_VALUE, -comparison_value),
        (PolicyDecisionLevel.CONFIDENCE, -confidence),
        (PolicyDecisionLevel.CATASTROPHIC_RISK, catastrophic_risk),
        (
            PolicyDecisionLevel.SEMANTIC_ACTION_COUNT,
            semantic_action_count,
        ),
        (PolicyDecisionLevel.STABLE_TIE_BREAK, selected_indices),
        (PolicyDecisionLevel.STABLE_TIE_BREAK, candidate_id),
    )


def assessment_preference_key(
    assessment: HeuristicAssessment,
    *,
    posture: RiskPosture = RiskPosture.BALANCED,
) -> tuple[float | int | str | tuple[int, ...], ...]:
    """Return the stable residual/compatibility key for one assessment.

    The key intentionally cannot encode partial Pareto dominance.  Production
    collection ordering must call :func:`sort_assessments`; this helper remains
    the deterministic order inside one nondominated front and the fallback for
    genuinely incomparable pairwise evidence.
    """

    return tuple(
        value
        for _level, value in _assessment_preference_components(
            assessment,
            posture=posture,
        )
    )


def _assessment_outer_key(
    assessment: HeuristicAssessment,
    *,
    posture: RiskPosture,
) -> tuple[float | int | str | tuple[int, ...], ...]:
    """Return the total-order prefix that remains above Pareto evidence."""

    return tuple(
        value
        for _level, value in _assessment_preference_components(
            assessment,
            posture=posture,
        )[:3]
    )


def _assessment_milestone_relation(
    first: HeuristicAssessment,
    second: HeuristicAssessment,
) -> MilestoneDominance:
    """Compare milestones only inside one exact categorical line class."""

    first_outcome = first.line_outcome
    second_outcome = second.line_outcome
    if (
        first_outcome is None
        or second_outcome is None
        or first_outcome.outcome_class != second_outcome.outcome_class
        or first_outcome.deterministic_milestones is None
        or second_outcome.deterministic_milestones is None
    ):
        return MilestoneDominance.UNKNOWN
    return compare_deterministic_milestones(
        first_outcome.deterministic_milestones,
        second_outcome.deterministic_milestones,
    )


def _assessment_portfolio_relation(
    first: HeuristicAssessment,
    second: HeuristicAssessment,
) -> PlanPortfolioDominance:
    if first.plan_portfolio is None or second.plan_portfolio is None:
        return PlanPortfolioDominance.UNKNOWN
    return compare_plan_portfolios(
        first.plan_portfolio,
        second.plan_portfolio,
    )


def compare_assessments(
    first: HeuristicAssessment,
    second: HeuristicAssessment,
    *,
    posture: RiskPosture = RiskPosture.BALANCED,
) -> int:
    """Compare two assessments; ``-1`` prefers first and ``1`` second.

    This pairwise helper is intended for explanations.  Pareto dominance plus
    a scalar fallback need not be transitive across three or more candidates,
    so collection ordering must use :func:`sort_assessments` instead of
    adapting this function through ``cmp_to_key``.
    """

    first_outer = _assessment_outer_key(first, posture=posture)
    second_outer = _assessment_outer_key(second, posture=posture)
    if first_outer != second_outer:
        return -1 if first_outer < second_outer else 1
    relation = _assessment_milestone_relation(first, second)
    if relation == MilestoneDominance.FIRST_DOMINATES:
        return -1
    if relation == MilestoneDominance.SECOND_DOMINATES:
        return 1
    portfolio_relation = _assessment_portfolio_relation(first, second)
    if portfolio_relation == PlanPortfolioDominance.FIRST_DOMINATES:
        return -1
    if portfolio_relation == PlanPortfolioDominance.SECOND_DOMINATES:
        return 1
    first_key = assessment_preference_key(first, posture=posture)
    second_key = assessment_preference_key(second, posture=posture)
    if first_key == second_key:
        return 0
    return -1 if first_key < second_key else 1


def sort_assessments(
    assessments: Sequence[HeuristicAssessment],
    *,
    posture: RiskPosture = RiskPosture.BALANCED,
) -> tuple[HeuristicAssessment, ...]:
    """Return deterministic nondominated fronts with residual ordering.

    Hard safety, exact outcome rank, and hard classification remain total
    outer tiers.  Inside each tier, strict deterministic-milestone Pareto
    dominance peels nondominated fronts.  Incomparable, equivalent, or
    unknown evidence stays in the same front and uses the existing residual
    policy key.  Sorting the input by that stable key before front extraction
    makes the result independent of caller iteration order.
    """

    materialized = tuple(assessments)
    # Assessments can contain unhashable third-party candidate payloads, so
    # this hot-path cache is deliberately call-local and identity-keyed.
    components_by_identity = {
        id(assessment): _assessment_preference_components(
            assessment,
            posture=posture,
        )
        for assessment in materialized
    }
    preference_key_by_identity = {
        identity: tuple(value for _level, value in components)
        for identity, components in components_by_identity.items()
    }
    outer_key_by_identity = {
        identity: tuple(
            value for _level, value in components[:3]
        )
        for identity, components in components_by_identity.items()
    }
    stable = tuple(
        sorted(
            materialized,
            key=lambda assessment: preference_key_by_identity[id(assessment)],
        )
    )
    by_outer: dict[
        tuple[float | int | str | tuple[int, ...], ...],
        list[HeuristicAssessment],
    ] = {}
    for assessment in stable:
        by_outer.setdefault(
            outer_key_by_identity[id(assessment)],
            [],
        ).append(assessment)

    ordered: list[HeuristicAssessment] = []
    for outer_key in sorted(by_outer):
        remaining = list(by_outer[outer_key])
        milestones_by_identity = {
            id(candidate): (
                None
                if candidate.line_outcome is None
                else candidate.line_outcome.deterministic_milestones
            )
            for candidate in remaining
        }
        pareto_by_identity = {
            identity: (
                None if milestone is None else milestone.pareto_values()
            )
            for identity, milestone in milestones_by_identity.items()
        }

        def milestone_relation(
            first: HeuristicAssessment,
            second: HeuristicAssessment,
        ) -> MilestoneDominance:
            first_outcome = first.line_outcome
            second_outcome = second.line_outcome
            first_milestone = milestones_by_identity[id(first)]
            second_milestone = milestones_by_identity[id(second)]
            if (
                first_outcome is None
                or second_outcome is None
                or first_outcome.outcome_class
                != second_outcome.outcome_class
                or first_milestone is None
                or second_milestone is None
            ):
                return MilestoneDominance.UNKNOWN
            first_values = pareto_by_identity[id(first)]
            second_values = pareto_by_identity[id(second)]
            if first_values is None or second_values is None:
                return MilestoneDominance.UNKNOWN
            return _compare_deterministic_milestone_values(
                first_milestone,
                second_milestone,
                first_values,
                second_values,
            )

        dominators: dict[int, set[int]] = {
            id(candidate): set() for candidate in remaining
        }
        for index, first in enumerate(remaining):
            for second in remaining[index + 1 :]:
                if first is second:
                    continue
                relation = milestone_relation(first, second)
                if relation == MilestoneDominance.FIRST_DOMINATES:
                    dominators[id(second)].add(id(first))
                elif relation == MilestoneDominance.SECOND_DOMINATES:
                    dominators[id(first)].add(id(second))
        while remaining:
            remaining_identity = {id(candidate) for candidate in remaining}
            front = [
                candidate
                for candidate in remaining
                if not dominators[id(candidate)].intersection(
                    remaining_identity
                )
            ]
            # Strict Pareto dominance is acyclic.  Keep a defensive, stable
            # fallback so malformed third-party assessment objects cannot
            # make policy selection loop forever.
            if not front:
                front = [remaining[0]]
            portfolio_remaining = list(front)
            portfolio_dominators: dict[int, set[int]] = {
                id(candidate): set() for candidate in portfolio_remaining
            }
            for index, first in enumerate(portfolio_remaining):
                for second in portfolio_remaining[index + 1 :]:
                    relation = _assessment_portfolio_relation(first, second)
                    if relation == PlanPortfolioDominance.FIRST_DOMINATES:
                        portfolio_dominators[id(second)].add(id(first))
                    elif relation == PlanPortfolioDominance.SECOND_DOMINATES:
                        portfolio_dominators[id(first)].add(id(second))
            while portfolio_remaining:
                portfolio_identities = {
                    id(candidate) for candidate in portfolio_remaining
                }
                portfolio_front = [
                    candidate
                    for candidate in portfolio_remaining
                    if not portfolio_dominators[id(candidate)].intersection(
                        portfolio_identities
                    )
                ]
                if not portfolio_front:
                    portfolio_front = [portfolio_remaining[0]]
                portfolio_front.sort(
                    key=lambda assessment: preference_key_by_identity[
                        id(assessment)
                    ]
                )
                ordered.extend(portfolio_front)
                portfolio_front_ids = {
                    id(candidate) for candidate in portfolio_front
                }
                portfolio_remaining = [
                    candidate
                    for candidate in portfolio_remaining
                    if id(candidate) not in portfolio_front_ids
                ]
            front_identity = {id(candidate) for candidate in front}
            remaining = [
                candidate
                for candidate in remaining
                if id(candidate) not in front_identity
            ]
    return tuple(ordered)


def explain_assessment_preference(
    first: HeuristicAssessment,
    second: HeuristicAssessment,
    *,
    posture: RiskPosture = RiskPosture.BALANCED,
) -> AssessmentPreferenceExplanation:
    """Explain the first level that deterministically orders two candidates."""

    first_components = _assessment_preference_components(
        first,
        posture=posture,
    )
    second_components = _assessment_preference_components(
        second,
        posture=posture,
    )
    for (level, first_value), (other_level, second_value) in zip(
        first_components[:3],
        second_components[:3],
        strict=True,
    ):
        if level != other_level:
            raise AssertionError("policy comparison levels are misaligned")
        if first_value == second_value:
            continue
        preferred, alternative = (
            (first, second)
            if first_value < second_value
            else (second, first)
        )
        return AssessmentPreferenceExplanation(
            preferred_candidate_id=str(
                getattr(
                    preferred.candidate,
                    "candidate_id",
                    repr(preferred.candidate),
                )
            ),
            alternative_candidate_id=str(
                getattr(
                    alternative.candidate,
                    "candidate_id",
                    repr(alternative.candidate),
                )
            ),
            deciding_level=level,
        )
    milestone_relation = _assessment_milestone_relation(first, second)
    if milestone_relation in {
        MilestoneDominance.FIRST_DOMINATES,
        MilestoneDominance.SECOND_DOMINATES,
    }:
        preferred, alternative = (
            (first, second)
            if milestone_relation == MilestoneDominance.FIRST_DOMINATES
            else (second, first)
        )
        return AssessmentPreferenceExplanation(
            preferred_candidate_id=str(
                getattr(
                    preferred.candidate,
                    "candidate_id",
                    repr(preferred.candidate),
                )
            ),
            alternative_candidate_id=str(
                getattr(
                    alternative.candidate,
                    "candidate_id",
                    repr(alternative.candidate),
                )
            ),
            deciding_level=PolicyDecisionLevel.DETERMINISTIC_MILESTONES,
        )
    portfolio_relation = _assessment_portfolio_relation(first, second)
    if portfolio_relation in {
        PlanPortfolioDominance.FIRST_DOMINATES,
        PlanPortfolioDominance.SECOND_DOMINATES,
    }:
        preferred, alternative = (
            (first, second)
            if portfolio_relation == PlanPortfolioDominance.FIRST_DOMINATES
            else (second, first)
        )
        return AssessmentPreferenceExplanation(
            preferred_candidate_id=str(
                getattr(
                    preferred.candidate,
                    "candidate_id",
                    repr(preferred.candidate),
                )
            ),
            alternative_candidate_id=str(
                getattr(
                    alternative.candidate,
                    "candidate_id",
                    repr(alternative.candidate),
                )
            ),
            deciding_level=PolicyDecisionLevel.PLAN_PORTFOLIO,
        )
    for (level, first_value), (other_level, second_value) in zip(
        first_components[3:],
        second_components[3:],
        strict=True,
    ):
        if level != other_level:
            raise AssertionError("policy comparison levels are misaligned")
        if first_value == second_value:
            continue
        preferred, alternative = (
            (first, second)
            if first_value < second_value
            else (second, first)
        )
        return AssessmentPreferenceExplanation(
            preferred_candidate_id=str(
                getattr(
                    preferred.candidate,
                    "candidate_id",
                    repr(preferred.candidate),
                )
            ),
            alternative_candidate_id=str(
                getattr(
                    alternative.candidate,
                    "candidate_id",
                    repr(alternative.candidate),
                )
            ),
            deciding_level=level,
        )
    raise ValueError("preference-equivalent assessments cannot be explained")


def assess_candidate(
    candidate: Any,
    state: StrategicState,
    *,
    component_values: Mapping[str, float] | None = None,
    component_confidence: Mapping[str, float] | None = None,
    reason_codes: tuple[str, ...] = (),
    role_tags: tuple[str, ...] | None = None,
    obligations_completed: tuple[str, ...] = (),
    obligations_preserved: tuple[str, ...] = (),
    obligations_damaged: tuple[str, ...] = (),
    plans_enabled: tuple[str, ...] = (),
    plans_disabled: tuple[str, ...] = (),
    plan_impact: CandidatePlanImpact | None = None,
    plan_portfolio: PlanPortfolioVector | None = None,
    diagnostics: tuple[str, ...] = (),
    hard_classification: HardClassification = HardClassification.NONE,
    line_outcome: LineOutcome | None = None,
    weights: Mapping[str, float] = DEFAULT_CANDIDATE_WEIGHTS,
) -> HeuristicAssessment:
    """Create an inspectable prompt-local assessment from planner features."""

    provided = dict(component_values or {})
    confidences = dict(component_confidence or {})
    unweighted = tuple(
        sorted(code for code in provided if code not in weights)
    )
    if unweighted:
        # A planner-provided signal outside the weight vocabulary would
        # otherwise contribute nothing while looking scored — a silent zero.
        raise ValueError(
            "planner components have no configured weight: "
            + ", ".join(unweighted)
        )
    components: list[ScoreComponent] = []
    for code, weight in weights.items():
        missing = code not in provided
        value = _clamp(float(provided.get(code, 0.0)))
        confidence = (
            _clamp(float(confidences.get(code, 1.0)), 0.0, 1.0)
            if not missing
            else 0.0
        )
        components.append(
            ScoreComponent(
                code=code,
                value=value,
                normalized_value=value,
                weight=weight,
                contribution=value * weight if not missing else 0.0,
                confidence=confidence,
                evidence=tuple(reason_codes) if not missing else (),
                missing_inputs=(f"planner_component:{code}",) if missing else (),
            )
        )
    total = sum(component.contribution for component in components)
    known = [component for component in components if not component.missing_inputs]
    confidence = (
        sum(component.confidence for component in known) / len(components)
        if components
        else 0.0
    )
    resolved_role_tags = tuple(
        getattr(candidate, "role_tags", ())
        if role_tags is None
        else role_tags
    )
    return HeuristicAssessment(
        candidate=candidate,
        hard_classification=hard_classification,
        total_score=total,
        score_scale=SCORE_SCALE,
        components=tuple(components),
        confidence=confidence,
        reason_codes=tuple(dict.fromkeys(reason_codes)),
        role_tags=tuple(sorted(set(resolved_role_tags))),
        obligations_completed=tuple(sorted(set(obligations_completed))),
        obligations_preserved=tuple(sorted(set(obligations_preserved))),
        obligations_damaged=tuple(sorted(set(obligations_damaged))),
        plans_enabled=tuple(sorted(set(plans_enabled))),
        plans_disabled=tuple(sorted(set(plans_disabled))),
        plan_impact=plan_impact,
        plan_portfolio=plan_portfolio,
        diagnostics=tuple(dict.fromkeys(diagnostics)),
        line_outcome=line_outcome,
    )


__all__ = [
    "AssessmentPreferenceExplanation",
    "DEFAULT_CANDIDATE_WEIGHTS",
    "DEFAULT_LEAF_WEIGHTS",
    "DETERMINISTIC_MILESTONE_VERSION",
    "DeterministicMilestoneVector",
    "DeterministicTerminalClass",
    "EVALUATOR_SYMMETRY_TOLERANCE",
    "EVALUATOR_VERSION",
    "GoalRelation",
    "GoalTransition",
    "HardClassification",
    "HeuristicAssessment",
    "LeafEvaluation",
    "LeafValueAdvisor",
    "LineOutcome",
    "LineOutcomeAvailability",
    "LineOutcomeClass",
    "MilestoneDominance",
    "PLAN_PORTFOLIO_VERSION",
    "PlanPortfolioAuthority",
    "PlanPortfolioAxis",
    "PlanPortfolioDominance",
    "PlanPortfolioVector",
    "PolicyDecisionLevel",
    "RISK_POSTURE_POLICY_VERSION",
    "RiskPosture",
    "RiskPostureDecision",
    "SCORE_SCALE",
    "ScoreComponent",
    "WithinClassEvaluation",
    "assess_candidate",
    "assessment_preference_key",
    "build_deterministic_milestone_vector",
    "build_plan_portfolio_vector",
    "classify_goal_transition",
    "classify_line_outcome",
    "compare_deterministic_milestones",
    "compare_assessments",
    "compare_line_outcomes",
    "compare_plan_portfolios",
    "decide_risk_posture",
    "evaluate_leaf",
    "explain_assessment_preference",
    "line_preference_key",
    "line_outcome_rank",
    "sort_assessments",
]
