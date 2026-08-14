"""Exact, bounded stochastic milestone calculations outside native CABT.

The production native ABI does not expose branch RNG state or deterministic
replay.  This module therefore implements only evidence that can be audited in
pure Python: hypergeometric draws from a known population and finite weighted
enumeration.  It deliberately contains no Monte Carlo fallback.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from math import comb

from ..probability import ProbabilityBound
from .belief import HiddenZoneBelief, hypergeometric_distribution


STOCHASTIC_MILESTONE_VERSION = "stochastic-milestones.v2"
_MAX_EXACT_PHYSICAL_STATES = 100_000
_MAX_ENUMERATED_BRANCHES = 32
_PROBABILITY_REL_TOLERANCE = 1e-12
_PROBABILITY_ABS_TOLERANCE = 1e-12


def _require_integer(
    value: object,
    label: str,
    *,
    minimum: int = 0,
) -> int:
    if (
        isinstance(value, bool)
        or not isinstance(value, int)
        or value < minimum
    ):
        qualifier = "positive" if minimum == 1 else "non-negative"
        raise ValueError(f"{label} must be a {qualifier} integer")
    return value


def _normalize_card_ids(
    card_ids: Iterable[int],
    *,
    label: str,
) -> frozenset[int]:
    if isinstance(card_ids, (str, bytes)):
        raise ValueError(f"{label} must be an iterable of positive integers")
    try:
        values = tuple(card_ids)
    except TypeError as error:
        raise ValueError(
            f"{label} must be an iterable of positive integers"
        ) from error
    if any(
        isinstance(card_id, bool)
        or not isinstance(card_id, int)
        or card_id < 1
        for card_id in values
    ):
        raise ValueError(f"{label} must contain only positive integer IDs")
    return frozenset(values)


def _normalize_text_tuple(
    values: object,
    *,
    label: str,
) -> tuple[str, ...]:
    if isinstance(values, (str, bytes)):
        raise ValueError(f"{label} must be a sequence of nonempty strings")
    try:
        normalized = tuple(values)  # type: ignore[arg-type]
    except TypeError as error:
        raise ValueError(
            f"{label} must be a sequence of nonempty strings"
        ) from error
    if any(type(value) is not str or not value for value in normalized):
        raise ValueError(f"{label} must contain only nonempty strings")
    return tuple(dict.fromkeys(normalized))


def _normalize_stable_id(value: object, *, label: str) -> str:
    if type(value) is not str or not value.strip():
        raise ValueError(f"{label} must be a nonempty string")
    return value.strip()


def _normalize_requirements(
    requirements: Sequence[CardRequirement],
) -> tuple[CardRequirement, ...]:
    if isinstance(requirements, (str, bytes)):
        raise ValueError("draw requirements must be a sequence")
    try:
        normalized = tuple(requirements)
    except TypeError as error:
        raise ValueError("draw requirements must be a sequence") from error
    if not normalized:
        raise ValueError("draw analysis needs at least one requirement")
    if any(not isinstance(item, CardRequirement) for item in normalized):
        raise ValueError("draw analysis requires CardRequirement values")
    if len({item.requirement_id for item in normalized}) != len(normalized):
        raise ValueError("draw requirement IDs must be unique")
    return normalized


class ExactChanceMethod(str, Enum):
    """Chance methods that genuinely cover their declared outcome space."""

    ANALYTIC_EXACT = "analytic_exact"
    ENUMERATED = "enumerated"


class StochasticDominance(str, Enum):
    FIRST_DOMINATES = "first_dominates"
    SECOND_DOMINATES = "second_dominates"
    EQUIVALENT = "equivalent"
    INCOMPARABLE = "incomparable"
    UNKNOWN = "unknown"


@dataclass(frozen=True, order=True)
class ComparisonScopeId:
    """Typed identity for one genuinely comparable chance experiment."""

    value: str

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "value",
            _normalize_stable_id(
                self.value,
                label="comparison scope ID",
            ),
        )


def hidden_draw_comparison_scope_id(
    *,
    strategic_state_fingerprint: str,
    belief_fingerprint: str,
    plan_id: str,
    requirement_ids: Sequence[str],
    deadline: str,
) -> ComparisonScopeId:
    """Build the scope for one urgent-out question across draw treatments."""

    strategic = _normalize_stable_id(
        strategic_state_fingerprint,
        label="strategic-state fingerprint",
    )
    belief = _normalize_stable_id(
        belief_fingerprint,
        label="belief fingerprint",
    )
    plan = _normalize_stable_id(plan_id, label="plan ID")
    if isinstance(requirement_ids, (str, bytes)):
        raise ValueError("comparison scope requirement IDs must be a sequence")
    try:
        requirements = tuple(
            _normalize_stable_id(value, label="requirement ID")
            for value in requirement_ids
        )
    except TypeError as error:
        raise ValueError(
            "comparison scope requirement IDs must be a sequence"
        ) from error
    if not requirements or len(set(requirements)) != len(requirements):
        raise ValueError(
            "comparison scope requirement IDs must be nonempty and unique"
        )
    normalized_deadline = _normalize_stable_id(
        deadline,
        label="semantic deadline",
    )
    payload = json.dumps(
        {
            "belief_fingerprint": belief,
            "deadline": normalized_deadline,
            "experiment": "exchangeable_hidden_deck_draw",
            "plan_id": plan,
            "requirement_ids": requirements,
            "strategic_state_fingerprint": strategic,
            "version": STOCHASTIC_MILESTONE_VERSION,
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return ComparisonScopeId(
        "hidden-draw:" + hashlib.sha256(payload.encode("utf-8")).hexdigest()
    )


@dataclass(frozen=True, kw_only=True)
class StochasticMilestoneVector:
    """Probability axes kept separate from opponent-list uncertainty."""

    comparison_scope_id: ComparisonScopeId
    terminal_win_probability: ProbabilityBound | None = None
    terminal_loss_probability: ProbabilityBound | None = None
    attack_continuity_probability: ProbabilityBound | None = None
    catastrophic_failure_probability: ProbabilityBound | None = None
    method: ExactChanceMethod = ExactChanceMethod.ANALYTIC_EXACT
    branch_coverage: float = 1.0
    branch_count: int = 0
    evidence: tuple[str, ...] = ()
    diagnostics: tuple[str, ...] = ()
    version: str = STOCHASTIC_MILESTONE_VERSION

    def __post_init__(self) -> None:
        if not isinstance(self.comparison_scope_id, ComparisonScopeId):
            raise ValueError(
                "stochastic vectors require a typed comparison scope ID"
            )
        if (
            isinstance(self.branch_coverage, bool)
            or not isinstance(self.branch_coverage, (int, float))
            or not math.isfinite(float(self.branch_coverage))
            or not 0.0 <= float(self.branch_coverage) <= 1.0
        ):
            raise ValueError("branch coverage must lie in [0, 1]")
        coverage = float(self.branch_coverage)
        if (
            isinstance(self.branch_count, bool)
            or not isinstance(self.branch_count, int)
            or self.branch_count < 0
        ):
            raise ValueError("branch count must be a non-negative integer")
        method = ExactChanceMethod(self.method)
        if not math.isclose(
            coverage,
            1.0,
            rel_tol=_PROBABILITY_REL_TOLERANCE,
            abs_tol=_PROBABILITY_ABS_TOLERANCE,
        ):
            raise ValueError("an exact stochastic vector requires full branch coverage")
        if method == ExactChanceMethod.ENUMERATED:
            if self.branch_count < 1:
                raise ValueError(
                    "enumerated chance evidence requires a positive branch count"
                )
        elif self.branch_count != 0:
            raise ValueError(
                "analytic exact vectors cannot claim enumerated branches"
            )
        axes = (
            self.terminal_win_probability,
            self.terminal_loss_probability,
            self.attack_continuity_probability,
            self.catastrophic_failure_probability,
        )
        if not any(axis is not None for axis in axes):
            raise ValueError("a stochastic milestone vector needs at least one axis")
        if any(
            axis is not None and not isinstance(axis, ProbabilityBound)
            for axis in axes
        ):
            raise ValueError("stochastic probability axes must be bounds")
        if any(axis is not None and not axis.is_exact for axis in axes):
            raise ValueError("exact chance methods cannot carry uncertain intervals")
        win = self.terminal_win_probability
        loss = self.terminal_loss_probability
        if (
            win is not None
            and loss is not None
            and win.lower + loss.lower
            > 1.0 + _PROBABILITY_ABS_TOLERANCE
        ):
            raise ValueError(
                "terminal win and loss probabilities cannot exceed one"
            )
        evidence = _normalize_text_tuple(self.evidence, label="evidence")
        diagnostics = _normalize_text_tuple(
            self.diagnostics,
            label="diagnostics",
        )
        if self.version != STOCHASTIC_MILESTONE_VERSION:
            raise ValueError("unsupported stochastic milestone version")
        object.__setattr__(self, "method", method)
        object.__setattr__(self, "branch_coverage", coverage)
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "diagnostics", diagnostics)

    def pareto_values(self) -> tuple[float | None, ...]:
        """Return uniformly higher-is-better exact probability values."""

        def exact_value(bound: ProbabilityBound | None) -> float | None:
            return None if bound is None else bound.lower

        win = exact_value(self.terminal_win_probability)
        loss = exact_value(self.terminal_loss_probability)
        continuity = exact_value(self.attack_continuity_probability)
        catastrophe = exact_value(self.catastrophic_failure_probability)
        return (
            win,
            None if loss is None else -loss,
            continuity,
            None if catastrophe is None else -catastrophe,
        )


@dataclass(frozen=True, kw_only=True)
class CardRequirement:
    """A small draw-plan requirement satisfied by matching card identities."""

    requirement_id: str
    target_card_ids: frozenset[int]
    minimum: int = 1
    consumes_card: bool = True

    def __post_init__(self) -> None:
        if type(self.requirement_id) is not str or not self.requirement_id.strip():
            raise ValueError("requirement ID must not be empty")
        targets = _normalize_card_ids(
            self.target_card_ids,
            label="requirement target card IDs",
        )
        if not targets:
            raise ValueError("a card requirement needs at least one target")
        minimum = _require_integer(
            self.minimum,
            "requirement minimum",
            minimum=1,
        )
        if type(self.consumes_card) is not bool:
            raise ValueError("requirement consumes_card must be boolean")
        object.__setattr__(self, "requirement_id", self.requirement_id.strip())
        object.__setattr__(self, "target_card_ids", targets)
        object.__setattr__(self, "minimum", minimum)


@dataclass(frozen=True, kw_only=True)
class ExactRequirementAnalysis:
    """Exact probabilities for a bounded set of draw requirements."""

    draws: int
    population: int
    all_requirements: ProbabilityBound
    any_requirement: ProbabilityBound
    miss_every_requirement: ProbabilityBound
    individual_requirements: tuple[tuple[str, ProbabilityBound], ...]
    achievement_state_count: int
    total_combination_weight: int
    method: ExactChanceMethod = ExactChanceMethod.ANALYTIC_EXACT
    version: str = STOCHASTIC_MILESTONE_VERSION

    def __post_init__(self) -> None:
        draws = _require_integer(self.draws, "analysis draw count")
        population = _require_integer(self.population, "analysis population")
        if draws > population:
            raise ValueError("draw count must lie within the population")
        achievement_state_count = _require_integer(
            self.achievement_state_count,
            "achievement state count",
            minimum=1,
        )
        total_combination_weight = _require_integer(
            self.total_combination_weight,
            "total combination weight",
            minimum=1,
        )
        if total_combination_weight != comb(population, draws):
            raise ValueError(
                "total combination weight must conserve the draw outcome space"
            )
        if achievement_state_count > total_combination_weight:
            raise ValueError(
                "achievement states cannot exceed physical draw combinations"
            )
        method = ExactChanceMethod(self.method)
        if method != ExactChanceMethod.ANALYTIC_EXACT:
            raise ValueError(
                "draw requirement analysis must use analytic exact evidence"
            )
        if self.version != STOCHASTIC_MILESTONE_VERSION:
            raise ValueError("unsupported stochastic milestone version")
        if not isinstance(self.individual_requirements, tuple):
            raise ValueError("individual requirement evidence must be a tuple")
        normalized_individual: list[tuple[str, ProbabilityBound]] = []
        for item in self.individual_requirements:
            if not isinstance(item, tuple) or len(item) != 2:
                raise ValueError(
                    "individual requirement evidence must contain label/bound pairs"
                )
            label, bound = item
            normalized_individual.append(
                (
                    _normalize_stable_id(label, label="requirement label"),
                    bound,
                )
            )
        labels = tuple(label for label, _bound in normalized_individual)
        if not labels:
            raise ValueError("requirement analysis needs individual evidence")
        if len(labels) != len(set(labels)):
            raise ValueError("requirement analysis labels must be unique")
        bounds = (
            self.all_requirements,
            self.any_requirement,
            self.miss_every_requirement,
            *(bound for _label, bound in normalized_individual),
        )
        if any(
            not isinstance(bound, ProbabilityBound) or not bound.is_exact
            for bound in bounds
        ):
            raise ValueError(
                "exact requirement analysis needs exact probability bounds"
            )
        if not math.isclose(
            self.any_requirement.lower + self.miss_every_requirement.lower,
            1.0,
            rel_tol=_PROBABILITY_REL_TOLERANCE,
            abs_tol=_PROBABILITY_ABS_TOLERANCE,
        ):
            raise ValueError(
                "any-hit and miss-every probabilities must partition outcomes"
            )
        if (
            self.all_requirements.lower
            > self.any_requirement.lower + _PROBABILITY_ABS_TOLERANCE
        ):
            raise ValueError("all-requirements probability cannot exceed any-hit")
        for _label, bound in normalized_individual:
            if (
                self.all_requirements.lower
                > bound.lower + _PROBABILITY_ABS_TOLERANCE
            ):
                raise ValueError(
                    "all-requirements probability cannot exceed an individual hit"
                )
            if (
                bound.lower
                > self.any_requirement.lower + _PROBABILITY_ABS_TOLERANCE
            ):
                raise ValueError(
                    "individual hit probability cannot exceed any-requirement"
                )
        object.__setattr__(self, "draws", draws)
        object.__setattr__(self, "population", population)
        object.__setattr__(
            self,
            "achievement_state_count",
            achievement_state_count,
        )
        object.__setattr__(
            self,
            "total_combination_weight",
            total_combination_weight,
        )
        object.__setattr__(self, "method", method)
        object.__setattr__(
            self,
            "individual_requirements",
            tuple(normalized_individual),
        )


@dataclass(frozen=True, kw_only=True)
class CandidateChanceCertificate:
    """Candidate-local analytic draw evidence, separate from native leaves."""

    candidate_id: str
    comparison_scope_id: ComparisonScopeId
    strategic_state_fingerprint: str
    belief_fingerprint: str
    plan_id: str
    requirement_ids: tuple[str, ...]
    deadline: str
    draws: int
    analysis: ExactRequirementAnalysis
    vector: StochasticMilestoneVector
    evidence: tuple[str, ...]
    diagnostics: tuple[str, ...] = ()
    version: str = STOCHASTIC_MILESTONE_VERSION

    def __post_init__(self) -> None:
        candidate_id = _normalize_stable_id(
            self.candidate_id,
            label="candidate ID",
        )
        strategic = _normalize_stable_id(
            self.strategic_state_fingerprint,
            label="strategic-state fingerprint",
        )
        belief = _normalize_stable_id(
            self.belief_fingerprint,
            label="belief fingerprint",
        )
        plan_id = _normalize_stable_id(self.plan_id, label="plan ID")
        deadline = _normalize_stable_id(
            self.deadline,
            label="semantic deadline",
        )
        if not isinstance(self.comparison_scope_id, ComparisonScopeId):
            raise ValueError(
                "chance certificate requires a typed comparison scope ID"
            )
        if not isinstance(self.requirement_ids, tuple):
            raise ValueError("chance certificate requirement IDs must be a tuple")
        requirement_ids = tuple(
            _normalize_stable_id(value, label="requirement ID")
            for value in self.requirement_ids
        )
        if not requirement_ids or len(set(requirement_ids)) != len(
            requirement_ids
        ):
            raise ValueError(
                "chance certificate requirement IDs must be nonempty and unique"
            )
        draws = _require_integer(self.draws, "draw count")
        if not isinstance(self.analysis, ExactRequirementAnalysis):
            raise ValueError(
                "chance certificate requires an exact requirement analysis"
            )
        if not isinstance(self.vector, StochasticMilestoneVector):
            raise ValueError("chance certificate requires a milestone vector")
        if self.analysis.method != ExactChanceMethod.ANALYTIC_EXACT:
            raise ValueError("chance certificate analysis must be analytic exact")
        if self.vector.method != ExactChanceMethod.ANALYTIC_EXACT:
            raise ValueError("chance certificate vector must be analytic exact")
        if self.vector.branch_count != 0:
            raise ValueError(
                "analytic chance certificate cannot claim enumerated branches"
            )
        if self.analysis.draws != draws:
            raise ValueError("chance certificate draw count disagrees with analysis")
        analysis_ids = tuple(
            label for label, _bound in self.analysis.individual_requirements
        )
        if requirement_ids != analysis_ids:
            raise ValueError(
                "chance certificate requirement IDs disagree with analysis"
            )
        expected_scope = hidden_draw_comparison_scope_id(
            strategic_state_fingerprint=strategic,
            belief_fingerprint=belief,
            plan_id=plan_id,
            requirement_ids=requirement_ids,
            deadline=deadline,
        )
        if self.comparison_scope_id != expected_scope:
            raise ValueError(
                "chance certificate scope does not commit its exact question"
            )
        if self.vector.comparison_scope_id != self.comparison_scope_id:
            raise ValueError("chance certificate vector scope does not match")
        if (
            self.vector.attack_continuity_probability
            != self.analysis.all_requirements
        ):
            raise ValueError(
                "chance certificate continuity must equal all requirements"
            )
        if any(
            axis is not None
            for axis in (
                self.vector.terminal_win_probability,
                self.vector.terminal_loss_probability,
                self.vector.catastrophic_failure_probability,
            )
        ):
            raise ValueError(
                "draw requirement certificate cannot claim unrelated axes"
            )
        evidence = _normalize_text_tuple(self.evidence, label="evidence")
        if not evidence:
            raise ValueError("chance certificate requires named evidence")
        diagnostics = _normalize_text_tuple(
            self.diagnostics,
            label="diagnostics",
        )
        if self.version != STOCHASTIC_MILESTONE_VERSION:
            raise ValueError("unsupported stochastic milestone version")
        object.__setattr__(self, "candidate_id", candidate_id)
        object.__setattr__(
            self,
            "strategic_state_fingerprint",
            strategic,
        )
        object.__setattr__(self, "belief_fingerprint", belief)
        object.__setattr__(self, "plan_id", plan_id)
        object.__setattr__(self, "requirement_ids", requirement_ids)
        object.__setattr__(self, "deadline", deadline)
        object.__setattr__(self, "draws", draws)
        object.__setattr__(self, "evidence", evidence)
        object.__setattr__(self, "diagnostics", diagnostics)


def compare_stochastic_milestones(
    first: StochasticMilestoneVector,
    second: StochasticMilestoneVector,
) -> StochasticDominance:
    """Compare equal-evidence exact probability vectors by Pareto dominance."""

    if not isinstance(first, StochasticMilestoneVector) or not isinstance(
        second, StochasticMilestoneVector
    ):
        raise TypeError("stochastic comparison requires two milestone vectors")
    if first.comparison_scope_id != second.comparison_scope_id:
        return StochasticDominance.UNKNOWN
    first_values = first.pareto_values()
    second_values = second.pareto_values()
    first_mask = tuple(value is not None for value in first_values)
    second_mask = tuple(value is not None for value in second_values)
    if first_mask != second_mask or not any(first_mask):
        return StochasticDominance.UNKNOWN
    comparable = tuple(
        (float(first_value), float(second_value))
        for first_value, second_value in zip(
            first_values,
            second_values,
            strict=True,
        )
        if first_value is not None and second_value is not None
    )
    def strictly_greater(left: float, right: float) -> bool:
        return left > right and not math.isclose(
            left,
            right,
            rel_tol=_PROBABILITY_REL_TOLERANCE,
            abs_tol=_PROBABILITY_ABS_TOLERANCE,
        )

    first_better = any(strictly_greater(a, b) for a, b in comparable)
    second_better = any(strictly_greater(b, a) for a, b in comparable)
    if not first_better and not second_better:
        return StochasticDominance.EQUIVALENT
    if first_better and not second_better:
        return StochasticDominance.FIRST_DOMINATES
    if second_better and not first_better:
        return StochasticDominance.SECOND_DOMINATES
    return StochasticDominance.INCOMPARABLE


def exact_hypergeometric_at_least(
    *,
    population: int,
    successes: int,
    draws: int,
    minimum: int = 1,
) -> ProbabilityBound | None:
    """Return an exact at-least probability for a known population."""

    population = _require_integer(population, "population")
    successes = _require_integer(successes, "success count")
    draws = _require_integer(draws, "draw count")
    minimum = _require_integer(minimum, "minimum")
    distribution = hypergeometric_distribution(
        population=population,
        successes=successes,
        draws=draws,
    )
    if distribution is None:
        return None
    return ProbabilityBound.exact(sum(distribution[minimum:]))


def exact_hidden_zone_hit_probability(
    belief: HiddenZoneBelief,
    *,
    target_card_ids: Iterable[int],
    minimum: int = 1,
    zone: str = "deck",
    draws: int | None = None,
) -> ProbabilityBound | None:
    """Analyze a known-size search/reveal or the next ordered draws.

    ``draws=None`` means the whole named zone is searched/revealed.  Ordered
    next-draw analysis currently supports the common at-least-one question;
    larger minima fail closed rather than approximating a joint distribution.
    """

    if not isinstance(belief, HiddenZoneBelief):
        raise TypeError("hidden-zone chance analysis requires a belief")
    if type(zone) is not str or not zone:
        raise ValueError("hidden-zone chance analysis needs a named zone")
    targets = _normalize_card_ids(
        target_card_ids,
        label="hidden-zone target card IDs",
    )
    if not targets:
        raise ValueError("hidden-zone chance analysis needs a target identity")
    minimum = _require_integer(minimum, "minimum", minimum=1)
    if draws is None:
        probability = belief.probability_at_least(zone, targets, minimum)
    else:
        draws = _require_integer(draws, "draw count")
        if minimum != 1:
            return None
        if belief.known_positions_by_zone.get(zone):
            # HiddenZoneBelief's next-draw marginal currently assumes every
            # position is exchangeable.  Ignoring a fixed position would be
            # an exact-looking but false certificate.
            return None
        probability = belief.probability_in_next_draws(
            targets,
            draws,
            deck_zone=zone,
        )
    return None if probability is None else ProbabilityBound.exact(probability)


def exact_hidden_draw_requirement_analysis(
    belief: HiddenZoneBelief,
    *,
    draws: int,
    requirements: Sequence[CardRequirement],
    zone: str = "deck",
    maximum_requirements: int = 4,
    maximum_draws: int = 12,
) -> ExactRequirementAnalysis | None:
    """Analyze co-occurring requirements in exchangeable next hidden draws.

    The wrapper intentionally fails closed when the named zone contains fixed
    identities or positions.  The underlying belief API can answer simpler
    marginals with fixed cards, but this multivariate wrapper does not yet
    enumerate their placement jointly with distinct-card consumption.
    """

    if not isinstance(belief, HiddenZoneBelief):
        raise TypeError("hidden draw analysis requires a HiddenZoneBelief")
    if type(zone) is not str or not zone:
        raise ValueError("hidden draw analysis needs a named zone")
    draws = _require_integer(draws, "draw count")
    maximum_requirements = _require_integer(
        maximum_requirements,
        "maximum requirements",
        minimum=1,
    )
    maximum_draws = _require_integer(maximum_draws, "maximum draws")
    requirement_tuple = _normalize_requirements(requirements)
    if len(requirement_tuple) > maximum_requirements or draws > maximum_draws:
        return None
    if not belief.is_consistent:
        return None
    residual_sizes = tuple(belief.unassigned_zone_sizes.values())
    if (
        any(
            isinstance(size, bool)
            or not isinstance(size, int)
            or size < 0
            for size in residual_sizes
        )
        or sum(residual_sizes) != belief.unassigned_count
    ):
        # HiddenZoneBelief diagnostics normally enforce this, but callers can
        # construct the public value object directly. Never certify a forged
        # population whose residual cards and hidden slots do not conserve.
        return None
    residual_zone_size = belief.unassigned_zone_sizes.get(zone)
    if residual_zone_size is None or draws > residual_zone_size:
        return None
    if belief.known_cards_by_zone.get(zone):
        return None
    if belief.known_positions_by_zone.get(zone):
        return None
    return exact_draw_requirement_analysis(
        belief.unassigned_counts,
        draws=draws,
        requirements=requirement_tuple,
        maximum_requirements=maximum_requirements,
        maximum_draws=maximum_draws,
    )


def exact_draw_requirement_analysis(
    card_counts: Mapping[int, int],
    *,
    draws: int,
    requirements: Sequence[CardRequirement],
    maximum_requirements: int = 4,
    maximum_draws: int = 12,
) -> ExactRequirementAnalysis | None:
    """Enumerate a compact multivariate hypergeometric requirement state.

    Counts are grouped by the requirements each identity satisfies, then a
    dynamic program weights every physical without-replacement draw multiset
    by its binomial multiplicity.  A physical card may satisfy at most one
    consuming requirement; overlap is shared only by requirements explicitly
    marked non-consuming.  Oversized problems return ``None`` rather than
    silently sampling.
    """

    if not isinstance(card_counts, Mapping):
        raise TypeError("card population must be a mapping")
    draws = _require_integer(draws, "draw count")
    maximum_requirements = _require_integer(
        maximum_requirements,
        "maximum requirements",
        minimum=1,
    )
    maximum_draws = _require_integer(maximum_draws, "maximum draws")
    normalized_counts: dict[int, int] = {}
    for card_id, count in card_counts.items():
        if (
            isinstance(card_id, bool)
            or not isinstance(card_id, int)
            or card_id < 1
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            raise ValueError(
                "card populations require integer IDs and non-negative counts"
            )
        if count:
            normalized_counts[card_id] = count
    requirement_tuple = _normalize_requirements(requirements)
    if len(requirement_tuple) > maximum_requirements or draws > maximum_draws:
        return None
    population = sum(normalized_counts.values())
    if draws > population:
        return None

    grouped_counts: dict[int, int] = defaultdict(int)
    for card_id, count in normalized_counts.items():
        mask = 0
        for index, requirement in enumerate(requirement_tuple):
            if card_id in requirement.target_card_ids:
                mask |= 1 << index
        grouped_counts[mask] += count

    grouped = tuple(sorted(grouped_counts.items()))
    states: dict[tuple[int, tuple[int, ...]], int] = {(0, ()): 1}
    for mask, group_count in grouped:
        updated: dict[tuple[int, tuple[int, ...]], int] = defaultdict(int)
        for (already_drawn, group_takes), weight in states.items():
            maximum_from_group = min(group_count, draws - already_drawn)
            for take in range(maximum_from_group + 1):
                updated[(already_drawn + take, (*group_takes, take))] += (
                    weight * comb(group_count, take)
                )
                if len(updated) > _MAX_EXACT_PHYSICAL_STATES:
                    return None
        states = updated

    terminal_draws = {
        group_takes: weight
        for (drawn, group_takes), weight in states.items()
        if drawn == draws and weight > 0
    }
    denominator = comb(population, draws)
    if denominator < 1 or not terminal_draws:
        return None
    if sum(terminal_draws.values()) != denominator:
        raise AssertionError(
            "enumerated draw weights do not conserve probability mass"
        )

    minima = tuple(item.minimum for item in requirement_tuple)
    consuming_indices = tuple(
        index
        for index, requirement in enumerate(requirement_tuple)
        if requirement.consumes_card
    )

    def observed_counts(group_takes: tuple[int, ...]) -> tuple[int, ...]:
        return tuple(
            sum(
                take
                for (mask, _group_count), take in zip(
                    grouped,
                    group_takes,
                    strict=True,
                )
                if mask & (1 << requirement_index)
            )
            for requirement_index in range(len(requirement_tuple))
        )

    def consumed_requirements_are_feasible(
        group_takes: tuple[int, ...],
    ) -> bool:
        if not consuming_indices:
            return True
        local_minima = tuple(
            minima[requirement_index]
            for requirement_index in consuming_indices
        )
        reachable = {(0,) * len(consuming_indices)}
        for (mask, _group_count), take in zip(
            grouped,
            group_takes,
            strict=True,
        ):
            matching = tuple(
                local_index
                for local_index, requirement_index in enumerate(
                    consuming_indices
                )
                if mask & (1 << requirement_index)
            )
            for _copy in range(take):
                expanded = set(reachable)
                for achieved in reachable:
                    for local_index in matching:
                        next_achieved = list(achieved)
                        next_achieved[local_index] = min(
                            local_minima[local_index],
                            next_achieved[local_index] + 1,
                        )
                        expanded.add(tuple(next_achieved))
                reachable = expanded
        return local_minima in reachable

    achievement_weights: dict[
        tuple[tuple[int, ...], bool], int
    ] = defaultdict(int)
    all_weight = 0
    any_weight = 0
    individual_weights = [0] * len(requirement_tuple)
    for group_takes, weight in terminal_draws.items():
        observed = observed_counts(group_takes)
        achieved = tuple(
            value >= minimum
            for value, minimum in zip(observed, minima, strict=True)
        )
        consumed_feasible = consumed_requirements_are_feasible(group_takes)
        non_consuming_satisfied = all(
            achieved[index]
            for index, requirement in enumerate(requirement_tuple)
            if not requirement.consumes_card
        )
        all_satisfied = consumed_feasible and non_consuming_satisfied
        capped = tuple(
            min(value, minimum)
            for value, minimum in zip(observed, minima, strict=True)
        )
        achievement_weights[(capped, all_satisfied)] += weight
        if all_satisfied:
            all_weight += weight
        if any(achieved):
            any_weight += weight
        for index, is_achieved in enumerate(achieved):
            if is_achieved:
                individual_weights[index] += weight
    if sum(achievement_weights.values()) != denominator:
        raise AssertionError(
            "achievement states do not conserve combination weight"
        )
    if not (
        0 <= all_weight <= any_weight <= denominator
        and all(0 <= weight <= denominator for weight in individual_weights)
    ):
        raise AssertionError("requirement weights violate probability order")

    individual = tuple(
        (
            requirement.requirement_id,
            ProbabilityBound.exact(individual_weights[index] / denominator),
        )
        for index, requirement in enumerate(requirement_tuple)
    )
    return ExactRequirementAnalysis(
        draws=draws,
        population=population,
        all_requirements=ProbabilityBound.exact(all_weight / denominator),
        any_requirement=ProbabilityBound.exact(any_weight / denominator),
        miss_every_requirement=ProbabilityBound.exact(
            (denominator - any_weight) / denominator
        ),
        individual_requirements=individual,
        achievement_state_count=len(achievement_weights),
        total_combination_weight=denominator,
    )


def enumerate_stochastic_milestones(
    branches: Sequence[tuple[float, Mapping[str, bool]]],
    *,
    comparison_scope_id: ComparisonScopeId,
) -> StochasticMilestoneVector | None:
    """Exactly aggregate a finite weighted outcome set into milestone axes.

    Supported branch keys are ``terminal_win``, ``terminal_loss``,
    ``attack_continuity``, and ``catastrophic_failure``.  Every branch must
    define the same nonempty key set.  Malformed distributions raise a typed
    contract error; a valid but oversized exact outcome space fails closed to
    ``None`` instead of sampling.
    """

    if not isinstance(comparison_scope_id, ComparisonScopeId):
        raise ValueError(
            "finite enumeration requires a typed comparison scope ID"
        )
    if isinstance(branches, (str, bytes)):
        raise ValueError("chance branches must be a finite sequence")
    try:
        raw_branches = tuple(branches)
    except TypeError as error:
        raise ValueError("chance branches must be a finite sequence") from error
    if len(raw_branches) > _MAX_ENUMERATED_BRANCHES:
        return None
    branch_tuple: list[tuple[float, Mapping[str, bool]]] = []
    for branch in raw_branches:
        if not isinstance(branch, (tuple, list)) or len(branch) != 2:
            raise ValueError("each chance branch must contain weight and outcome")
        weight, outcome = branch
        if not isinstance(outcome, Mapping):
            raise ValueError("chance branch outcomes must be mappings")
        branch_tuple.append((weight, outcome))  # type: ignore[arg-type]
    if not branch_tuple:
        return None
    supported = {
        "terminal_win",
        "terminal_loss",
        "attack_continuity",
        "catastrophic_failure",
    }
    key_set = frozenset(branch_tuple[0][1])
    if not key_set or not key_set <= supported:
        return None
    if any(frozenset(outcome) != key_set for _weight, outcome in branch_tuple):
        return None
    if any(
        type(value) is not bool
        for _weight, outcome in branch_tuple
        for value in outcome.values()
    ):
        raise ValueError("chance branch milestone outcomes must be strict booleans")
    if "terminal_win" in key_set and "terminal_loss" in key_set and any(
        outcome["terminal_win"] and outcome["terminal_loss"]
        for _weight, outcome in branch_tuple
    ):
        raise ValueError("one chance branch cannot be both a terminal win and loss")
    weights = tuple(weight for weight, _outcome in branch_tuple)
    if any(
        isinstance(weight, bool)
        or not isinstance(weight, (int, float))
        or not math.isfinite(float(weight))
        or float(weight) <= 0.0
        for weight in weights
    ):
        raise ValueError("branch weights must be finite and positive")
    total = math.fsum(float(weight) for weight in weights)
    if not math.isclose(
        total,
        1.0,
        rel_tol=_PROBABILITY_REL_TOLERANCE,
        abs_tol=_PROBABILITY_ABS_TOLERANCE,
    ):
        raise ValueError("branch weights must sum to one")

    probabilities = {
        key: math.fsum(
            float(weight)
            for weight, outcome in branch_tuple
            if outcome[key]
        )
        for key in key_set
    }
    return StochasticMilestoneVector(
        comparison_scope_id=comparison_scope_id,
        terminal_win_probability=(
            ProbabilityBound.exact(probabilities["terminal_win"])
            if "terminal_win" in key_set
            else None
        ),
        terminal_loss_probability=(
            ProbabilityBound.exact(probabilities["terminal_loss"])
            if "terminal_loss" in key_set
            else None
        ),
        attack_continuity_probability=(
            ProbabilityBound.exact(probabilities["attack_continuity"])
            if "attack_continuity" in key_set
            else None
        ),
        catastrophic_failure_probability=(
            ProbabilityBound.exact(probabilities["catastrophic_failure"])
            if "catastrophic_failure" in key_set
            else None
        ),
        method=ExactChanceMethod.ENUMERATED,
        branch_count=len(branch_tuple),
        evidence=("finite_weighted_outcome_space_exhausted",),
    )


__all__ = [
    "STOCHASTIC_MILESTONE_VERSION",
    "CandidateChanceCertificate",
    "CardRequirement",
    "ComparisonScopeId",
    "ExactChanceMethod",
    "ExactRequirementAnalysis",
    "ProbabilityBound",
    "StochasticDominance",
    "StochasticMilestoneVector",
    "compare_stochastic_milestones",
    "enumerate_stochastic_milestones",
    "exact_draw_requirement_analysis",
    "exact_hidden_draw_requirement_analysis",
    "exact_hidden_zone_hit_probability",
    "exact_hypergeometric_at_least",
    "hidden_draw_comparison_scope_id",
]
