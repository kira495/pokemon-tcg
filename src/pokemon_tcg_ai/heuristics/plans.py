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
from dataclasses import dataclass
from enum import Enum

from ..models import (
    CardDefinitionIndex,
    CardReference,
    EnergyType,
    PlayerIndex,
    PokemonStage,
    WirePlayerIndex,
    Zone,
)
from ..observation import ParsedObservation
from .contracts import DeckProfile
from .facts import AttackerRoute, attacker_routes, board_survival_facts
from .knowledge import (
    ActionWindow,
    ActionWindowQuery,
    BoardPresenceQuery,
    CardSetQuery,
    EnergyResourceQuery,
    EvolutionPathQuery,
    PrizeTarget,
    QuantityBasis,
    ResourceLedger,
    ResourceQuery,
    ZoneCapacityQuery,
)


PLANNER_VERSION = "strategic-plans.v2"


class PlanKind(str, Enum):
    WIN_NOW = "win_now"
    TAKE_PRIZES = "take_prizes"
    ATTACK_THIS_TURN = "attack_this_turn"
    PREPARE_NEXT_ATTACKER = "prepare_next_attacker"
    PRESERVE_ATTACKER = "preserve_attacker"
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

    def __post_init__(self) -> None:
        if self.quantity < 0:
            raise ValueError("requirement quantity must be non-negative")
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError("requirement confidence must be in [0, 1]")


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
class PrizeRoute:
    actor: PlayerIndex
    prizes_required: int
    steps: tuple[PrizeRouteStep, ...]
    attack_count_lower_bound: int | None
    complete_over_visible_targets: bool
    confidence: float
    evidence: tuple[str, ...]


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
    movement_window_open = (
        snapshot is not None
        and snapshot.turn_usage.retreated is not True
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
                productive=route.base_damage > 0,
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
                -state.route.base_damage,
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
                state.route.base_damage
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
        routes.append(
            _visible_route(
                actor=actor,
                prizes_required=prizes_required,
                targets=opposing_targets,
                damage=best_damage,
            )
        )
    return tuple(routes)


def _requirement(
    *,
    prefix: str,
    query: ResourceQuery,
    quantity: int,
    constraint: str,
    deadline: SemanticDeadline,
    consumed: bool = True,
    confidence: float = 1.0,
) -> Requirement:
    payload = {
        "query": repr(query),
        "quantity": quantity,
        "constraint": constraint,
        "deadline": deadline.value,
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
) -> PlanStatus:
    if not requirements:
        return PlanStatus.SATISFIED
    statuses = [
        _obligation_status(requirement, ledger)
        for requirement in requirements
    ]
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
) -> tuple[Plan, ...]:
    plans: list[Plan] = []
    actor_route = next(
        (route for route in prize_routes if route.actor == actor),
        None,
    )
    win_candidate: tuple[AttackState, tuple[Requirement, ...]] | None = None

    for state in attack_states:
        if state.actor != actor:
            continue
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
                )
            )
        elif missing > 0:
            physical_types = frozenset(
                unit
                for unit in state.route.energy.required_units
                if isinstance(unit, EnergyType)
            ) or frozenset(EnergyType)
            requirements.append(
                _requirement(
                    prefix="energy-card",
                    query=EnergyResourceQuery(
                        energy_types=physical_types,
                        quantity_basis=QuantityBasis.PHYSICAL_CARDS,
                        owner=actor,
                        # A face-up Prize card cannot pay a cost due before
                        # the current attack; it only becomes accessible
                        # after a knockout.  Hidden copies stay reachable
                        # through the UNKNOWN residual either way.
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
                    quantity=missing,
                    constraint=(
                        f"attach {missing} compatible unit(s) to "
                        f"{state.route.board_pokemon.reference}"
                    ),
                    deadline=(
                        SemanticDeadline.BEFORE_CURRENT_ATTACK
                        if state.timing == "current"
                        else SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                    ),
                )
            )
            requirements.append(
                _requirement(
                    prefix="attach-window",
                    query=ActionWindowQuery(
                        window=ActionWindow.ATTACHMENT,
                        owner=actor,
                    ),
                    quantity=min(1, missing),
                    constraint="manual attachment window remains available",
                    deadline=(
                        SemanticDeadline.BEFORE_CURRENT_ATTACK
                        if state.timing == "current"
                        else SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
                    ),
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
                )
            )

        plan_kind = (
            PlanKind.ATTACK_THIS_TURN
            if state.timing == "current"
            else PlanKind.PREPARE_NEXT_ATTACKER
        )
        plan_requirements = tuple(requirements)
        target = state.route.board_pokemon.reference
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
                    actor_route.steps[0].prizes
                    if actor_route is not None and actor_route.steps
                    else 0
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
            damage=state.route.base_damage,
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
            else (survival_requirement,)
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

    # Do not synthesize WIN_NOW from printed damage or printed Prize worth.
    # Runtime modifiers can change either.  A hard immediate-win fact is
    # created only from an actually executed CABT successor.

    return tuple(
        sorted(
            plans,
            key=lambda plan: (
                {
                    PlanKind.WIN_NOW: 0,
                    PlanKind.ATTACK_THIS_TURN: 1,
                    PlanKind.PREPARE_NEXT_ATTACKER: 2,
                    PlanKind.SURVIVE_OPPONENT_REPLY: 3,
                }.get(plan.kind, 10),
                plan.status.value,
                plan.plan_id,
            ),
        )
    )


def _obligation_status(
    requirement: Requirement,
    ledger: ResourceLedger,
) -> ObligationStatus:
    primary = ledger.query(requirement.resource_query)
    alternatives = tuple(ledger.query(query) for query in requirement.alternatives)
    counts = (primary, *alternatives)
    if any(
        count.confidence == 1.0
        and count.proven_available >= requirement.quantity
        for count in counts
    ):
        return ObligationStatus.SATISFIED
    if requirement.confidence < 1.0:
        return ObligationStatus.UNKNOWN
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
                        evidence.code for evidence in count.evidence
                    ),
                    confidence=min(requirement.confidence, count.confidence),
                )
            )
    return tuple(obligations)


__all__ = [
    "AttackState",
    "Consumption",
    "Obligation",
    "ObligationStatus",
    "PLANNER_VERSION",
    "Plan",
    "PlanKind",
    "PlanStatus",
    "PrizeRoute",
    "PrizeRouteStep",
    "Requirement",
    "SemanticDeadline",
    "build_attack_states",
    "build_obligations",
    "build_plans",
    "build_prize_routes",
]
