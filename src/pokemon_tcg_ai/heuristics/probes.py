"""Backend-independent deterministic one-action tactical probe contracts."""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Protocol

from ..models import Zone
from ..observation import ParsedObservation
from .candidates import CandidateSelection
from .damage import apply_defender_modifiers
from .evaluator import HeuristicAssessment, LineOutcome, LineOutcomeClass
from .strategic_state import StrategicState
from .transitions import (
    ActionKind,
    BoundStrategicTransition,
    OutcomeNature,
    TargetBindingStatus,
    TransitionProgramNodeKind,
)


TACTICAL_PROBE_VERSION = "tactical-probe.v1"
MAX_PROBE_CANDIDATES = 4
MAX_PROBE_STEPS = 16
MAX_PROBE_CANDIDATE_MS = 30.0
MAX_PROBE_DECISION_MS = 100.0


class TacticalProbeDisposition(str, Enum):
    ACCEPTED = "accepted"
    INELIGIBLE = "ineligible"
    REJECTED = "rejected"
    TIMEOUT = "timeout"
    ERROR = "error"
    MALFORMED = "malformed"
    CLEANUP_FAULT = "cleanup_fault"
    BUDGET_EXHAUSTED = "aggregate_budget_exhausted"
    NOT_REQUESTED = "not_requested"


@dataclass(frozen=True, kw_only=True)
class TacticalProbeRequest:
    parsed: ParsedObservation
    candidate: CandidateSelection
    transition: BoundStrategicTransition
    max_native_steps: int = MAX_PROBE_STEPS
    timeout_ms: float = MAX_PROBE_CANDIDATE_MS
    resolve_forced_single_choice_only: bool = True

    def __post_init__(self) -> None:
        if not 1 <= self.max_native_steps <= MAX_PROBE_STEPS:
            raise ValueError("tactical probe native-step bound is invalid")
        if not 0.0 < self.timeout_ms <= MAX_PROBE_CANDIDATE_MS:
            raise ValueError("tactical probe timeout exceeds the contract")
        if not self.resolve_forced_single_choice_only:
            raise ValueError("tactical probes may resolve only forced prompts")


@dataclass(frozen=True, kw_only=True)
class TacticalProbeResult:
    candidate_id: str
    disposition: TacticalProbeDisposition
    elapsed_ms: float
    native_steps: int
    completed_attack: bool = False
    terminal_result: str | None = None
    knockouts: int | None = None
    prizes_awarded: int | None = None
    board_loss: bool | None = None
    public_post_attack_fingerprint: str | None = None
    line_outcome: LineOutcome | None = None
    rejection_reasons: tuple[str, ...] = ()
    cleanup_succeeded: bool = True
    version: str = TACTICAL_PROBE_VERSION

    def __post_init__(self) -> None:
        if not self.candidate_id or self.elapsed_ms < 0 or self.native_steps < 0:
            raise ValueError("tactical probe result identity/timing is invalid")
        if self.native_steps > MAX_PROBE_STEPS:
            raise ValueError("tactical probe exceeded the native step contract")
        if self.version != TACTICAL_PROBE_VERSION:
            raise ValueError("unsupported tactical probe version")
        object.__setattr__(
            self,
            "rejection_reasons",
            tuple(dict.fromkeys(self.rejection_reasons)),
        )
        if self.disposition == TacticalProbeDisposition.ACCEPTED:
            if not self.cleanup_succeeded:
                raise ValueError("accepted probe must have completed cleanup")
            if not self.completed_attack and self.terminal_result is None:
                raise ValueError(
                    "accepted probe needs completed attack or terminal result"
                )


class TacticalProbeAdvisor(Protocol):
    """Policy-injected adapter over a native CABT clone/step backend."""

    def probe(self, request: TacticalProbeRequest) -> TacticalProbeResult: ...


def definition_from_profiles(state: StrategicState, card_id: int | None):
    if card_id is None:
        return None
    for profile in (
        state.controlled_deck_profile,
        state.actor_deck_profile,
        state.opponent_deck_profile,
    ):
        if profile is None:
            continue
        for definition in profile.cards:
            if definition.card_id == card_id:
                return definition
    return None


def _printed_pressure(
    state: StrategicState,
    transition: BoundStrategicTransition,
) -> tuple[bool, int, int]:
    opponent = state.observation.snapshot.player(
        type(state.root_player)(1 - int(state.decision_player))
    )
    active_hp = opponent.active.hp if opponent.active is not None else None
    defender_definition = definition_from_profiles(
        state,
        opponent.active.card_id if opponent.active is not None else None,
    )
    attack_ids = {
        component.attack_id
        for component in transition.source_components
        if component.attack_id is not None
    }
    states = tuple(
        item
        for item in state.attack_states
        if item.actor == state.decision_player
        and item.route.attack_id in attack_ids
    )
    # Probe eligibility is an optimistic gate: the executed CABT probe is the
    # proof, so the damage ceiling (with weakness) decides whether a probe is
    # worth attempting at all.
    max_damage = 0
    for item in states:
        estimate = item.route.damage
        if estimate is None:
            max_damage = max(max_damage, item.route.base_damage)
            continue
        applied = apply_defender_modifiers(
            estimate,
            attacker_definition=definition_from_profiles(
                state,
                item.route.attack_card_id,
            ),
            defender_definition=defender_definition,
        )
        max_damage = max(max_damage, applied.ceiling)
    ko_pressure = active_hp is not None and max_damage >= active_hp
    own = state.observation.snapshot.player(state.decision_player)
    final_prize_pressure = own.prizes_left is not None and own.prizes_left <= 2
    multi_ko = bool(
        {"spread_damage", "damage_counter_placement", "direct_knockout"}
        & set(transition.role_tags)
    )
    immediate_loss_avoidance = bool(
        opponent.prizes_left is not None
        and opponent.prizes_left <= 1
        and any(
            item.actor != state.decision_player and item.productive
            for item in state.attack_states
        )
    )
    return (
        bool(ko_pressure or final_prize_pressure or multi_ko or immediate_loss_avoidance),
        int(ko_pressure or multi_ko),
        max_damage,
    )


def tactical_probe_eligibility(
    state: StrategicState,
    transition: BoundStrategicTransition,
) -> tuple[bool, tuple[str, ...], tuple[int, int]]:
    reasons: list[str] = []
    if ActionKind.ATTACK not in transition.action_kinds:
        reasons.append("not_a_legal_attack_selection")
    if transition.outcome.nature != OutcomeNature.DETERMINISTIC:
        reasons.append("transition_outcome_not_deterministic")
    if transition.confidence != 1.0 or transition.unresolved_fields:
        reasons.append("transition_semantics_incomplete")
    if transition.target.status in {
        TargetBindingStatus.AMBIGUOUS,
        TargetBindingStatus.UNRESOLVED,
        TargetBindingStatus.DEFERRED_TO_DEPENDENT_PROMPT,
    }:
        reasons.append("attack_target_unresolved")
    if set(transition.source_zones).intersection(
        {Zone.DECK, Zone.HAND, Zone.PRIZE, Zone.UNKNOWN, Zone.LOOKING}
    ):
        reasons.append("hidden_zone_dependency")
    rejected_nodes = {
        TransitionProgramNodeKind.CHOICE,
        TransitionProgramNodeKind.OPTIONAL,
        TransitionProgramNodeKind.CONDITIONAL,
        TransitionProgramNodeKind.RANDOM,
        TransitionProgramNodeKind.FOR_EACH,
        TransitionProgramNodeKind.OPAQUE,
    }
    present = {node.kind for node in transition.program.walk()}
    if TransitionProgramNodeKind.RANDOM in present:
        reasons.append("random_program_node")
    if present.intersection(rejected_nodes - {TransitionProgramNodeKind.RANDOM}):
        reasons.append("branching_or_opaque_program_node")
    if any(not node.exact or node.unresolved_fields for node in transition.program.walk()):
        reasons.append("program_node_not_exact")
    plausible, ko_pressure, damage = _printed_pressure(state, transition)
    if not plausible:
        reasons.append("no_ko_prize_or_loss_avoidance_pressure")
    return not reasons, tuple(dict.fromkeys(reasons)), (ko_pressure, damage)


def _result_for_failure(
    candidate_id: str,
    disposition: TacticalProbeDisposition,
    *,
    elapsed_ms: float = 0.0,
    reasons: tuple[str, ...],
) -> TacticalProbeResult:
    return TacticalProbeResult(
        candidate_id=candidate_id,
        disposition=disposition,
        elapsed_ms=elapsed_ms,
        native_steps=0,
        rejection_reasons=reasons,
    )


def run_tactical_probes(
    advisor: TacticalProbeAdvisor | None,
    state: StrategicState,
    candidates: Sequence[CandidateSelection],
    transitions: Sequence[BoundStrategicTransition],
    preliminary_assessments: Sequence[HeuristicAssessment],
) -> tuple[TacticalProbeResult, ...]:
    """Probe up to four deterministic attack candidates under one 100 ms cap."""

    transition_by_id = {item.candidate_id: item for item in transitions}
    assessment_rank = {
        item.candidate.candidate_id: index
        for index, item in enumerate(preliminary_assessments)
    }
    eligible: list[
        tuple[CandidateSelection, BoundStrategicTransition, tuple[int, int]]
    ] = []
    results: list[TacticalProbeResult] = []
    for candidate in candidates:
        transition = transition_by_id[candidate.candidate_id]
        accepted, reasons, pressure = tactical_probe_eligibility(
            state,
            transition,
        )
        if accepted:
            eligible.append((candidate, transition, pressure))
        else:
            results.append(
                _result_for_failure(
                    candidate.candidate_id,
                    TacticalProbeDisposition.INELIGIBLE,
                    reasons=reasons,
                )
            )
    eligible.sort(
        key=lambda item: (
            -item[2][0],
            -item[2][1],
            assessment_rank.get(item[0].candidate_id, 10**9),
            item[0].candidate_id,
        )
    )
    if advisor is None:
        results.extend(
            _result_for_failure(
                candidate.candidate_id,
                TacticalProbeDisposition.NOT_REQUESTED,
                reasons=("tactical_probe_advisor_not_injected",),
            )
            for candidate, _transition, _pressure in eligible
        )
        return tuple(sorted(results, key=lambda item: item.candidate_id))

    start = time.perf_counter()
    accounted_elapsed_ms = 0.0
    for ordinal, (candidate, transition, _pressure) in enumerate(eligible):
        elapsed_total = max(
            (time.perf_counter() - start) * 1000.0,
            accounted_elapsed_ms,
        )
        if ordinal >= MAX_PROBE_CANDIDATES:
            results.append(
                _result_for_failure(
                    candidate.candidate_id,
                    TacticalProbeDisposition.NOT_REQUESTED,
                    reasons=("four_candidate_probe_limit",),
                )
            )
            continue
        if elapsed_total >= MAX_PROBE_DECISION_MS:
            results.append(
                _result_for_failure(
                    candidate.candidate_id,
                    TacticalProbeDisposition.BUDGET_EXHAUSTED,
                    elapsed_ms=elapsed_total,
                    reasons=("one_hundred_ms_decision_budget",),
                )
            )
            continue
        request = TacticalProbeRequest(
            parsed=state.observation,
            candidate=candidate,
            transition=transition,
            timeout_ms=min(
                MAX_PROBE_CANDIDATE_MS,
                max(0.001, MAX_PROBE_DECISION_MS - elapsed_total),
            ),
        )
        candidate_start = time.perf_counter()
        try:
            result = advisor.probe(request)
        except TimeoutError:
            observed = (time.perf_counter() - candidate_start) * 1000.0
            result = _result_for_failure(
                candidate.candidate_id,
                TacticalProbeDisposition.TIMEOUT,
                elapsed_ms=observed,
                reasons=("advisor_timeout",),
            )
        except Exception as exc:  # probe failure must never fail the policy
            observed = (time.perf_counter() - candidate_start) * 1000.0
            result = _result_for_failure(
                candidate.candidate_id,
                TacticalProbeDisposition.ERROR,
                elapsed_ms=observed,
                reasons=(f"advisor_error:{type(exc).__name__}",),
            )
        observed = (time.perf_counter() - candidate_start) * 1000.0
        if not isinstance(result, TacticalProbeResult) or (
            isinstance(result, TacticalProbeResult)
            and result.candidate_id != candidate.candidate_id
        ):
            result = _result_for_failure(
                candidate.candidate_id,
                TacticalProbeDisposition.MALFORMED,
                elapsed_ms=observed,
                reasons=("advisor_result_candidate_or_type_mismatch",),
            )
        elif not result.cleanup_succeeded:
            result = _result_for_failure(
                candidate.candidate_id,
                TacticalProbeDisposition.CLEANUP_FAULT,
                elapsed_ms=max(observed, result.elapsed_ms),
                reasons=("native_probe_cleanup_failed",),
            )
        elif max(observed, result.elapsed_ms) > request.timeout_ms:
            result = _result_for_failure(
                candidate.candidate_id,
                TacticalProbeDisposition.TIMEOUT,
                elapsed_ms=max(observed, result.elapsed_ms),
                reasons=(
                    (
                        "thirty_ms_candidate_budget"
                        if request.timeout_ms == MAX_PROBE_CANDIDATE_MS
                        else "one_hundred_ms_decision_budget"
                    ),
                ),
            )
        accounted_elapsed_ms += max(observed, result.elapsed_ms)
        results.append(result)
    return tuple(sorted(results, key=lambda item: item.candidate_id))


def accepted_probe_line_outcomes(
    results: Sequence[TacticalProbeResult],
) -> Mapping[str, LineOutcome]:
    return {
        result.candidate_id: (
            replace(
                result.line_outcome,
                immediate_prizes_awarded=result.prizes_awarded,
            )
            if result.prizes_awarded is not None
            else result.line_outcome
        )
        for result in results
        if result.disposition == TacticalProbeDisposition.ACCEPTED
        and result.line_outcome is not None
    }


def probe_supplies_higher_authority_fact(
    results: Sequence[TacticalProbeResult],
) -> bool:
    return any(
        result.line_outcome is not None
        and result.line_outcome.outcome_class
        in {
            LineOutcomeClass.PROVEN_AVOIDABLE_IMMEDIATE_LOSS,
            LineOutcomeClass.PROVEN_FORCED_WIN,
            LineOutcomeClass.PROVEN_TERMINAL_WIN,
            LineOutcomeClass.PROVEN_TERMINAL_LOSS,
        }
        for result in results
    )


__all__ = [
    "definition_from_profiles",
    "TACTICAL_PROBE_VERSION",
    "MAX_PROBE_CANDIDATES",
    "MAX_PROBE_STEPS",
    "MAX_PROBE_CANDIDATE_MS",
    "MAX_PROBE_DECISION_MS",
    "TacticalProbeAdvisor",
    "TacticalProbeDisposition",
    "TacticalProbeRequest",
    "TacticalProbeResult",
    "accepted_probe_line_outcomes",
    "probe_supplies_higher_authority_fact",
    "run_tactical_probes",
    "tactical_probe_eligibility",
]
