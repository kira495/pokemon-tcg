"""Weighted paired search estimates and conservative override decisions."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum


AGGREGATION_VERSION = "paired-aggregation.v2"
OVERRIDE_GATE_VERSION = "override-gate.v2"


@dataclass(frozen=True, kw_only=True)
class CandidateWorldResult:
    candidate_id: str
    world_id: str
    posterior_weight: float
    utility: float | None
    leaf_confidence: float
    terminal_result: str | None
    latency_seconds: float
    random_event_count: int = 0
    failure_code: str | None = None
    tactical_oracle_fact: str | None = None

    @property
    def is_valid(self) -> bool:
        return self.utility is not None and self.failure_code is None


@dataclass(frozen=True, kw_only=True)
class WorldEvaluationRound:
    world_id: str
    posterior_weight: float
    results: tuple[CandidateWorldResult, ...]
    complete: bool
    diagnostics: tuple[str, ...] = ()


@dataclass(frozen=True, kw_only=True)
class PairedDeltaEstimate:
    weighted_mean: float
    weighted_variance: float
    lower_quantile: float
    uncertainty_lower_bound: float


@dataclass(frozen=True, kw_only=True)
class CandidateEstimate:
    candidate_id: str
    completed_worlds: int
    failed_worlds: int
    posterior_weight_covered: float
    paired_worlds: int
    paired_posterior_weight_covered: float
    paired_effective_sample_size: float
    weighted_mean: float | None
    weighted_variance: float | None
    lower_quantile: float | None
    worst_case: float | None
    terminal_win_rate: float | None
    terminal_loss_rate: float | None
    leaf_confidence: float
    paired_terminal_loss_rate: float | None
    paired_baseline_terminal_loss_rate: float | None
    paired_leaf_confidence: float
    paired_delta: PairedDeltaEstimate | None
    random_event_counts: tuple[int, ...]
    latency_seconds: float
    failure_codes: tuple[str, ...]


@dataclass(frozen=True, kw_only=True)
class OverrideGateConfig:
    minimum_paired_posterior_coverage: float = 0.60
    minimum_paired_effective_sample_size: float = 3.0
    minimum_leaf_confidence: float = 0.50
    practical_margin: float = 0.02
    uncertainty_z: float = 1.645
    override_threshold: float = 0.0
    maximum_additional_terminal_loss_rate: float = 0.05
    lower_quantile_probability: float = 0.10
    version: str = OVERRIDE_GATE_VERSION

    def __post_init__(self) -> None:
        unit_interval = (
            self.minimum_paired_posterior_coverage,
            self.minimum_leaf_confidence,
            self.maximum_additional_terminal_loss_rate,
            self.lower_quantile_probability,
        )
        if any(not 0.0 <= value <= 1.0 for value in unit_interval):
            raise ValueError("override-gate probabilities must be in [0, 1]")
        if self.minimum_paired_effective_sample_size < 1.0:
            raise ValueError("minimum paired ESS must be at least one")
        if self.uncertainty_z < 0:
            raise ValueError("uncertainty_z must be non-negative")


class OverrideStatus(str, Enum):
    RETAIN_BASELINE = "retain_baseline"
    OVERRIDE = "override"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, kw_only=True)
class OverrideDecision:
    status: OverrideStatus
    baseline_candidate_id: str
    chosen_candidate_id: str
    eligible_candidate_ids: tuple[str, ...]
    reason_codes: tuple[str, ...]
    estimates: tuple[CandidateEstimate, ...]
    aggregation_version: str = AGGREGATION_VERSION
    gate_version: str = OVERRIDE_GATE_VERSION


def effective_sample_size(weights: tuple[float, ...]) -> float:
    positive = tuple(weight for weight in weights if weight > 0)
    if not positive:
        return 0.0
    numerator = sum(positive) ** 2
    denominator = sum(weight * weight for weight in positive)
    return numerator / denominator if denominator else 0.0


def _weighted_mean(
    values: tuple[float, ...],
    weights: tuple[float, ...],
) -> float:
    total = sum(weights)
    if total <= 0:
        raise ValueError("weighted mean requires positive weight")
    return sum(value * weight for value, weight in zip(values, weights)) / total


def _weighted_variance(
    values: tuple[float, ...],
    weights: tuple[float, ...],
    mean: float,
) -> float:
    total = sum(weights)
    if total <= 0:
        raise ValueError("weighted variance requires positive weight")
    return sum(
        weight * (value - mean) ** 2
        for value, weight in zip(values, weights)
    ) / total


def weighted_quantile(
    values: tuple[float, ...],
    weights: tuple[float, ...],
    probability: float,
) -> float:
    if not values or len(values) != len(weights):
        raise ValueError("weighted quantile requires aligned nonempty data")
    if not 0.0 <= probability <= 1.0:
        raise ValueError("quantile probability must be in [0, 1]")
    ordered = sorted(zip(values, weights), key=lambda item: item[0])
    total = sum(weight for _, weight in ordered)
    if total <= 0:
        raise ValueError("weighted quantile requires positive weight")
    threshold = probability * total
    cumulative = 0.0
    for value, weight in ordered:
        cumulative += weight
        if cumulative >= threshold:
            return value
    return ordered[-1][0]


def _terminal_rate(
    results: tuple[CandidateWorldResult, ...],
    outcome: str,
) -> float | None:
    valid = tuple(result for result in results if result.is_valid)
    total = sum(result.posterior_weight for result in valid)
    if total <= 0:
        return None
    return sum(
        result.posterior_weight
        for result in valid
        if result.terminal_result == outcome
    ) / total


def aggregate_candidate_estimates(
    rounds: tuple[WorldEvaluationRound, ...],
    *,
    candidate_ids: tuple[str, ...],
    baseline_candidate_id: str,
    config: OverrideGateConfig,
) -> tuple[CandidateEstimate, ...]:
    """Aggregate complete world rounds and use paired valid intersections."""

    if baseline_candidate_id not in candidate_ids:
        raise ValueError("baseline candidate is absent")
    complete_rounds = tuple(round_ for round_ in rounds if round_.complete)
    by_candidate: dict[str, list[CandidateWorldResult]] = defaultdict(list)
    by_world_candidate: dict[
        tuple[str, str],
        CandidateWorldResult,
    ] = {}
    for round_ in complete_rounds:
        seen: set[str] = set()
        for result in round_.results:
            if result.world_id != round_.world_id:
                raise ValueError("result world ID differs from its round")
            if result.candidate_id in seen:
                raise ValueError(
                    "duplicate candidate result in one world round"
                )
            seen.add(result.candidate_id)
            if result.candidate_id not in candidate_ids:
                continue
            by_candidate[result.candidate_id].append(result)
            by_world_candidate[
                (result.world_id, result.candidate_id)
            ] = result

    baseline_results = {
        result.world_id: result
        for result in by_candidate.get(baseline_candidate_id, ())
        if result.is_valid
    }
    estimates: list[CandidateEstimate] = []
    for candidate_id in candidate_ids:
        results = tuple(by_candidate.get(candidate_id, ()))
        valid = tuple(result for result in results if result.is_valid)
        values = tuple(float(result.utility) for result in valid)
        weights = tuple(result.posterior_weight for result in valid)
        mean = _weighted_mean(values, weights) if values else None
        variance = (
            _weighted_variance(values, weights, mean)
            if values and mean is not None
            else None
        )
        lower_quantile = (
            weighted_quantile(
                values,
                weights,
                config.lower_quantile_probability,
            )
            if values
            else None
        )

        paired_candidate: list[CandidateWorldResult] = []
        paired_baseline: list[CandidateWorldResult] = []
        for result in valid:
            baseline = baseline_results.get(result.world_id)
            if baseline is None:
                continue
            paired_candidate.append(result)
            paired_baseline.append(baseline)
        paired_weights = tuple(
            result.posterior_weight for result in paired_candidate
        )
        deltas = tuple(
            float(candidate.utility) - float(baseline.utility)
            for candidate, baseline in zip(
                paired_candidate,
                paired_baseline,
            )
        )
        paired_delta: PairedDeltaEstimate | None = None
        paired_leaf_confidence = 0.0
        if deltas:
            delta_mean = _weighted_mean(deltas, paired_weights)
            delta_variance = _weighted_variance(
                deltas,
                paired_weights,
                delta_mean,
            )
            ess = effective_sample_size(paired_weights)
            standard_error = math.sqrt(
                delta_variance / max(1.0, ess)
            )
            paired_delta = PairedDeltaEstimate(
                weighted_mean=delta_mean,
                weighted_variance=delta_variance,
                lower_quantile=weighted_quantile(
                    deltas,
                    paired_weights,
                    config.lower_quantile_probability,
                ),
                uncertainty_lower_bound=(
                    delta_mean - config.uncertainty_z * standard_error
                ),
            )
            paired_leaf_confidence = _weighted_mean(
                tuple(
                    min(
                        candidate.leaf_confidence,
                        baseline.leaf_confidence,
                    )
                    for candidate, baseline in zip(
                        paired_candidate,
                        paired_baseline,
                        strict=True,
                    )
                ),
                paired_weights,
            )
        estimates.append(
            CandidateEstimate(
                candidate_id=candidate_id,
                completed_worlds=len(valid),
                failed_worlds=len(results) - len(valid),
                posterior_weight_covered=sum(weights),
                paired_worlds=len(deltas),
                paired_posterior_weight_covered=sum(paired_weights),
                paired_effective_sample_size=effective_sample_size(
                    paired_weights
                ),
                weighted_mean=mean,
                weighted_variance=variance,
                lower_quantile=lower_quantile,
                worst_case=min(values) if values else None,
                terminal_win_rate=_terminal_rate(valid, "win"),
                terminal_loss_rate=_terminal_rate(valid, "loss"),
                leaf_confidence=(
                    _weighted_mean(
                        tuple(
                            result.leaf_confidence for result in valid
                        ),
                        weights,
                    )
                    if valid
                    else 0.0
                ),
                paired_terminal_loss_rate=_terminal_rate(
                    tuple(paired_candidate),
                    "loss",
                ),
                paired_baseline_terminal_loss_rate=_terminal_rate(
                    tuple(paired_baseline),
                    "loss",
                ),
                paired_leaf_confidence=paired_leaf_confidence,
                paired_delta=paired_delta,
                random_event_counts=tuple(
                    result.random_event_count for result in results
                ),
                latency_seconds=sum(
                    result.latency_seconds for result in results
                ),
                failure_codes=tuple(
                    sorted(
                        result.failure_code
                        for result in results
                        if result.failure_code is not None
                    )
                ),
            )
        )
    return tuple(estimates)


def choose_override(
    estimates: tuple[CandidateEstimate, ...],
    *,
    baseline_candidate_id: str,
    config: OverrideGateConfig,
    systemic_fault: bool = False,
) -> OverrideDecision:
    by_id = {estimate.candidate_id: estimate for estimate in estimates}
    baseline = by_id.get(baseline_candidate_id)
    if baseline is None:
        raise ValueError("baseline estimate is absent")
    if systemic_fault:
        return OverrideDecision(
            status=OverrideStatus.INCONCLUSIVE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=baseline_candidate_id,
            eligible_candidate_ids=(),
            reason_codes=("systemic_search_fault",),
            estimates=estimates,
            gate_version=config.version,
        )
    if (
        baseline.posterior_weight_covered
        < config.minimum_paired_posterior_coverage
        or baseline.paired_effective_sample_size
        < config.minimum_paired_effective_sample_size
        or baseline.completed_worlds == 0
    ):
        return OverrideDecision(
            status=OverrideStatus.INCONCLUSIVE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=baseline_candidate_id,
            eligible_candidate_ids=(),
            reason_codes=(
                "baseline_evaluation_coverage_or_ess_insufficient",
            ),
            estimates=estimates,
            gate_version=config.version,
        )

    eligible: list[CandidateEstimate] = []
    rejected_reasons: set[str] = set()
    for estimate in estimates:
        if estimate.candidate_id == baseline_candidate_id:
            continue
        paired = estimate.paired_delta
        if (
            paired is None
            or estimate.paired_posterior_weight_covered
            < config.minimum_paired_posterior_coverage
        ):
            rejected_reasons.add("paired_coverage_insufficient")
            continue
        if (
            estimate.paired_effective_sample_size
            < config.minimum_paired_effective_sample_size
        ):
            rejected_reasons.add("paired_ess_insufficient")
            continue
        if (
            estimate.paired_leaf_confidence
            < config.minimum_leaf_confidence
        ):
            rejected_reasons.add("paired_leaf_confidence_insufficient")
            continue
        if paired.weighted_mean <= config.practical_margin:
            rejected_reasons.add("practical_margin_not_met")
            continue
        if paired.uncertainty_lower_bound <= config.override_threshold:
            rejected_reasons.add("uncertainty_bound_not_met")
            continue
        candidate_loss = estimate.paired_terminal_loss_rate or 0.0
        baseline_loss = (
            estimate.paired_baseline_terminal_loss_rate or 0.0
        )
        if (
            candidate_loss - baseline_loss
            > config.maximum_additional_terminal_loss_rate
        ):
            rejected_reasons.add("terminal_loss_rate_increase")
            continue
        eligible.append(estimate)

    if not eligible:
        return OverrideDecision(
            status=OverrideStatus.RETAIN_BASELINE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=baseline_candidate_id,
            eligible_candidate_ids=(),
            reason_codes=tuple(sorted(rejected_reasons))
            or ("no_candidate_passed_override_gate",),
            estimates=estimates,
            gate_version=config.version,
        )
    chosen = max(
        eligible,
        key=lambda estimate: (
            estimate.paired_delta.uncertainty_lower_bound
            if estimate.paired_delta is not None
            else -math.inf,
            estimate.paired_delta.weighted_mean
            if estimate.paired_delta is not None
            else -math.inf,
            -(estimate.paired_terminal_loss_rate or 0.0),
            estimate.candidate_id,
        ),
    )
    return OverrideDecision(
        status=OverrideStatus.OVERRIDE,
        baseline_candidate_id=baseline_candidate_id,
        chosen_candidate_id=chosen.candidate_id,
        eligible_candidate_ids=tuple(
            sorted(estimate.candidate_id for estimate in eligible)
        ),
        reason_codes=("paired_evidence_passed_override_gate",),
        estimates=estimates,
        gate_version=config.version,
    )


__all__ = [
    "AGGREGATION_VERSION",
    "OVERRIDE_GATE_VERSION",
    "CandidateEstimate",
    "CandidateWorldResult",
    "OverrideDecision",
    "OverrideGateConfig",
    "OverrideStatus",
    "PairedDeltaEstimate",
    "WorldEvaluationRound",
    "aggregate_candidate_estimates",
    "choose_override",
    "effective_sample_size",
    "weighted_quantile",
]
