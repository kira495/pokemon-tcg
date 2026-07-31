"""Transparent candidate scoring and root-perspective leaf evaluation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Protocol

from ..cabt_protocol import GameResult
from ..models import PlayerIndex, Zone
from .knowledge import BoardPresenceQuery
from .oracles import OracleStatus, terminal_result_oracle
from .plans import ObligationStatus
from .strategic_state import StrategicState


EVALUATOR_VERSION = "transparent-evaluator.v3"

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
    diagnostics: tuple[str, ...] = ()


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
        "next_attacker_readiness": 0.10,
        "board_survival_redundancy": 0.12,
        "resource_obligation_coverage": 0.10,
        "mobility": 0.06,
        "opponent_threat_denial": 0.07,
        "prize_liability": 0.05,
        "stranded_investment": 0.04,
        "resource_exhaustion": 0.04,
        "deck_out_risk": 0.03,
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


def evaluate_leaf(
    state: StrategicState,
    *,
    boundary: str,
    weights: Mapping[str, float] = DEFAULT_LEAF_WEIGHTS,
    learned_model: LeafValueAdvisor | None = None,
    prefer_learned: bool = False,
) -> LeafEvaluation:
    """Evaluate a leaf from the fixed root player's perspective."""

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
        diagnostics=tuple(diagnostics),
    )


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
    diagnostics: tuple[str, ...] = (),
    hard_classification: HardClassification = HardClassification.NONE,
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
        diagnostics=tuple(dict.fromkeys(diagnostics)),
    )


__all__ = [
    "DEFAULT_CANDIDATE_WEIGHTS",
    "DEFAULT_LEAF_WEIGHTS",
    "EVALUATOR_SYMMETRY_TOLERANCE",
    "EVALUATOR_VERSION",
    "HardClassification",
    "HeuristicAssessment",
    "LeafEvaluation",
    "LeafValueAdvisor",
    "SCORE_SCALE",
    "ScoreComponent",
    "assess_candidate",
    "evaluate_leaf",
]
