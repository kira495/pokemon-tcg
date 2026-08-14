"""Contingent prompt-by-prompt continuation policies."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from random import Random

from ..cabt_protocol import SelectContext
from ..heuristics.candidates import CandidateSelection
from ..heuristics.evaluator import (
    HardClassification,
    HeuristicAssessment,
    RiskPosture,
    explain_assessment_preference,
    sort_assessments,
)
from ..observation import ParsedObservation


ROLLOUT_POLICY_VERSION = "continuation-policy.v4"


class ContinuationPolicyKind(str, Enum):
    FORCED = "forced"
    TACTICAL = "tactical"
    HEURISTIC = "heuristic"
    OPPONENT_MIXTURE = "opponent_mixture"
    BUDGET_FALLBACK = "budget_fallback"


@dataclass(frozen=True, kw_only=True)
class OpponentMixtureConfig:
    tactical_weight: float = 0.60
    best_heuristic_weight: float = 0.30
    alternative_weight: float = 0.10
    top_alternatives: int = 3
    version: str = "opponent-mixture.v2"

    def __post_init__(self) -> None:
        weights = (
            self.tactical_weight,
            self.best_heuristic_weight,
            self.alternative_weight,
        )
        if any(weight < 0 for weight in weights):
            raise ValueError("opponent mixture weights must be non-negative")
        if sum(weights) <= 0:
            raise ValueError("opponent mixture requires positive weight")
        if self.top_alternatives < 1:
            raise ValueError("top_alternatives must be positive")


@dataclass(frozen=True, kw_only=True)
class ContinuationDecision:
    candidate: CandidateSelection | None
    policy_kind: ContinuationPolicyKind
    reason_codes: tuple[str, ...]
    confidence: float
    is_chance_prompt: bool = False
    diagnostics: tuple[str, ...] = ()


def is_manual_coin_prompt(parsed: ParsedObservation) -> bool:
    prompt = parsed.actionable_prompt
    return (
        prompt is not None
        and prompt.context == SelectContext.COIN_HEAD
    )


def _assessment_map(
    assessments: Sequence[HeuristicAssessment],
) -> Mapping[str, HeuristicAssessment]:
    return {
        assessment.candidate.candidate_id: assessment
        for assessment in assessments
    }


def _assessment_for_candidate(
    candidate: CandidateSelection,
    by_id: Mapping[str, HeuristicAssessment],
) -> HeuristicAssessment:
    assessment = by_id.get(candidate.candidate_id)
    if assessment is not None:
        return assessment
    return HeuristicAssessment(
        candidate=candidate,
        hard_classification=HardClassification.UNKNOWN,
        total_score=0.0,
        score_scale="missing",
        components=(),
        confidence=0.0,
        reason_codes=("continuation_assessment_missing",),
        role_tags=candidate.role_tags,
    )


def _ranked(
    candidates: Sequence[CandidateSelection],
    assessments: Sequence[HeuristicAssessment],
    *,
    posture: RiskPosture,
) -> tuple[CandidateSelection, ...]:
    by_id = _assessment_map(assessments)
    ordered_assessments = sort_assessments(
        tuple(
            _assessment_for_candidate(candidate, by_id)
            for candidate in candidates
        ),
        posture=posture,
    )
    candidate_by_id = {
        candidate.candidate_id: candidate for candidate in candidates
    }
    return tuple(
        candidate_by_id[assessment.candidate.candidate_id]
        for assessment in ordered_assessments
        if assessment.candidate.candidate_id in candidate_by_id
    )


def _ranking_reason_codes(
    ranked: Sequence[CandidateSelection],
    by_id: Mapping[str, HeuristicAssessment],
    *,
    posture: RiskPosture,
) -> tuple[str, ...]:
    selected = _assessment_for_candidate(ranked[0], by_id)
    if len(ranked) > 1:
        explanation = explain_assessment_preference(
            selected,
            _assessment_for_candidate(ranked[1], by_id),
            posture=posture,
        )
        deciding_reason = explanation.reason_code
    else:
        deciding_reason = "policy_deciding_level:only_legal_candidate"
    return (
        deciding_reason,
        (
            "line_outcome_availability:"
            f"{selected.line_outcome_availability.value}"
        ),
    )


def choose_continuation(
    parsed: ParsedObservation,
    candidates: Sequence[CandidateSelection],
    assessments: Sequence[HeuristicAssessment],
    *,
    fallback_candidate_id: str,
    policy_kind: ContinuationPolicyKind,
    seed: int = 0,
    opponent_mixture: OpponentMixtureConfig | None = None,
    risk_posture: RiskPosture = RiskPosture.BALANCED,
) -> ContinuationDecision:
    """Choose using only actor-visible candidates and assessments."""

    if is_manual_coin_prompt(parsed):
        return ContinuationDecision(
            candidate=None,
            policy_kind=policy_kind,
            reason_codes=("manual_coin_is_chance_node",),
            confidence=1.0,
            is_chance_prompt=True,
        )
    by_id = {candidate.candidate_id: candidate for candidate in candidates}
    fallback = by_id.get(fallback_candidate_id)
    if fallback is None:
        raise ValueError("continuation fallback candidate is absent")
    if len(candidates) == 1:
        return ContinuationDecision(
            candidate=candidates[0],
            policy_kind=ContinuationPolicyKind.FORCED,
            reason_codes=("only_legal_candidate",),
            confidence=1.0,
        )
    if policy_kind == ContinuationPolicyKind.FORCED:
        return ContinuationDecision(
            candidate=fallback,
            policy_kind=ContinuationPolicyKind.BUDGET_FALLBACK,
            reason_codes=("prompt_not_forced", "forced_policy_fallback"),
            confidence=fallback.generation_confidence,
        )
    if policy_kind == ContinuationPolicyKind.BUDGET_FALLBACK:
        return ContinuationDecision(
            candidate=fallback,
            policy_kind=policy_kind,
            reason_codes=("budget_fallback",),
            confidence=fallback.generation_confidence,
        )

    assessment_by_id = _assessment_map(assessments)
    ranked = _ranked(
        candidates,
        assessments,
        posture=risk_posture,
    )
    best = ranked[0]
    best_assessment = _assessment_for_candidate(best, assessment_by_id)
    ranking_reasons = _ranking_reason_codes(
        ranked,
        assessment_by_id,
        posture=risk_posture,
    )
    if best_assessment.hard_classification == HardClassification.FORCED:
        return ContinuationDecision(
            candidate=best,
            policy_kind=ContinuationPolicyKind.TACTICAL,
            reason_codes=("hard_oracle_forced", *ranking_reasons),
            confidence=best_assessment.confidence,
        )
    if policy_kind in {
        ContinuationPolicyKind.TACTICAL,
        ContinuationPolicyKind.HEURISTIC,
    }:
        assessment = assessment_by_id.get(best.candidate_id)
        outranked_forced_ids = tuple(
            sorted(
                candidate.candidate_id
                for candidate in candidates
                if _assessment_for_candidate(
                    candidate,
                    assessment_by_id,
                ).hard_classification
                == HardClassification.FORCED
                and candidate.candidate_id != best.candidate_id
            )
        )
        if outranked_forced_ids:
            selection_reason = (
                "forced_line_outranked_by_line_outcome"
                if ranking_reasons
                and ranking_reasons[0]
                == "policy_deciding_level:deterministic_outcome"
                else "forced_line_outranked_by_higher_policy_tier"
            )
        else:
            selection_reason = (
                "heuristic_continuation"
                if policy_kind == ContinuationPolicyKind.HEURISTIC
                else "tactical_no_forced_line_used_heuristic"
            )
        return ContinuationDecision(
            candidate=best,
            policy_kind=(
                ContinuationPolicyKind.HEURISTIC
                if policy_kind == ContinuationPolicyKind.HEURISTIC
                else ContinuationPolicyKind.TACTICAL
            ),
            reason_codes=(
                selection_reason,
                *ranking_reasons,
            ),
            confidence=(
                assessment.confidence
                if assessment is not None
                else best.generation_confidence
            ),
            diagnostics=tuple(
                f"outranked_forced_candidate_id:{candidate_id}"
                for candidate_id in outranked_forced_ids
            ),
        )

    config = opponent_mixture or OpponentMixtureConfig()
    pool = ranked[: config.top_alternatives]
    if not pool:
        return ContinuationDecision(
            candidate=fallback,
            policy_kind=ContinuationPolicyKind.BUDGET_FALLBACK,
            reason_codes=("empty_opponent_mixture_pool",),
            confidence=fallback.generation_confidence,
        )
    weights: list[float] = []
    for index, _candidate in enumerate(pool):
        if index == 0:
            # Hard-forced tactical lines returned above.  In the remaining
            # mixture, the top actor-visible line is both the tactical best
            # response and the best heuristic line, so it receives both
            # configured masses.
            weight = (
                config.tactical_weight
                + config.best_heuristic_weight
            )
        else:
            weight = config.alternative_weight / max(1, len(pool) - 1)
        weights.append(weight)
    if sum(weights) <= 0:
        weights[0] = 1.0
    seed_material = hashlib.sha256(
        (
            f"{ROLLOUT_POLICY_VERSION}:{seed}:"
            + ":".join(candidate.candidate_id for candidate in pool)
        ).encode("utf-8")
    ).digest()
    rng = Random(int.from_bytes(seed_material[:8], "big"))
    position = rng.random() * sum(weights)
    cumulative = 0.0
    chosen = pool[-1]
    for candidate, weight in zip(pool, weights):
        cumulative += weight
        if position <= cumulative:
            chosen = candidate
            break
    assessment = assessment_by_id.get(chosen.candidate_id)
    return ContinuationDecision(
        candidate=chosen,
        policy_kind=ContinuationPolicyKind.OPPONENT_MIXTURE,
        reason_codes=(
            "seeded_actor_visible_opponent_mixture",
            "shared_policy_comparator_ranked_mixture_pool",
            *ranking_reasons,
        ),
        confidence=(
            assessment.confidence
            if assessment is not None
            else chosen.generation_confidence
        ),
    )


__all__ = [
    "ROLLOUT_POLICY_VERSION",
    "ContinuationDecision",
    "ContinuationPolicyKind",
    "OpponentMixtureConfig",
    "choose_continuation",
    "is_manual_coin_prompt",
]
