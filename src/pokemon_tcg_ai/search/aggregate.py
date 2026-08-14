"""Weighted paired search estimates and conservative override decisions."""

from __future__ import annotations

import math
from collections import defaultdict
from dataclasses import dataclass
from enum import Enum

from ..heuristics.evaluator import (
    DeterministicMilestoneVector,
    DeterministicTerminalClass,
    LineOutcomeClass,
    MilestoneDominance,
    compare_deterministic_milestones,
    line_outcome_rank,
)


AGGREGATION_VERSION = "paired-aggregation.v9"
OVERRIDE_GATE_VERSION = "override-gate.v9"


class ChanceStatus(str, Enum):
    """How completely native chance was controlled for one evaluation.

    ``DETERMINISTIC`` means the caller certifies that the evaluated line did
    not cross a chance boundary. ``EXHAUSTIVELY_COVERED`` is reserved for a
    future explicit chance-node implementation that covered every outcome.
    Merely observing one native random outcome is ``UNCONTROLLED``; absence of
    a certificate is ``UNKNOWN``. ``NO_PAIRED_EVIDENCE`` is aggregation-only:
    it says no valid candidate/baseline pair existed, which is materially
    different from evaluating a pair whose chance certificate could not be
    computed.  Native leaves may not claim that aggregation-only status.
    """

    DETERMINISTIC = "deterministic"
    UNKNOWN = "unknown"
    NO_PAIRED_EVIDENCE = "no_paired_evidence"
    UNCONTROLLED = "uncontrolled"
    EXHAUSTIVELY_COVERED = "exhaustively_covered"


class ChanceEvidenceMethod(str, Enum):
    """How intrinsic chance evidence was produced, independently of belief.

    ``ANALYTIC_EXACT`` and ``ENUMERATED`` may certify exhaustive chance
    coverage. ``BOUNDED_SAMPLED`` records a repeatable estimate with explicit
    uncertainty, but does not become exact merely because it used many seeds.
    A missing value means no chance-analysis method was applied; native random
    events remain separately visible through ``random_event_count``.
    """

    ANALYTIC_EXACT = "analytic_exact"
    ENUMERATED = "enumerated"
    BOUNDED_SAMPLED = "bounded_sampled"


class OpponentDependencyClass(str, Enum):
    """Strongest opponent-information dependency certified for a leaf."""

    PUBLIC = "public"
    PROFILE = "profile"
    EXACT_LIST = "exact_list"
    UNRESOLVED = "unresolved"


class SearchEvidenceClass(str, Enum):
    """Human-facing evidence class for an evaluated candidate comparison."""

    EXACT_TERMINAL = "exact_terminal"
    PUBLIC_DETERMINISTIC = "public_deterministic"
    PROFILE_DEPENDENT = "profile_dependent"
    EXACT_LIST_DEPENDENT = "exact_list_dependent"
    INTRINSICALLY_STOCHASTIC = "intrinsically_stochastic"
    UNRESOLVED = "unresolved"


class OverrideBasis(str, Enum):
    """Typed form of the three deliberately separate override paths."""

    NONE = "none"
    VISIBLE_TACTICAL_PROOF = "visible_tactical_proof"
    PAIRED_CATEGORICAL = "paired_categorical"
    PAIRED_MILESTONE = "paired_milestone"
    PAIRED_UTILITY = "paired_utility"


def _validate_mass(value: float, label: str) -> None:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not -1e-12 <= float(value) <= 1.0 + 1e-12
    ):
        raise ValueError(f"{label} must be finite and lie in [0, 1]")


def _inferred_root_outcome(
    terminal_result: str | None,
    tactical_oracle_fact: str | None,
) -> LineOutcomeClass | None:
    """Infer only the closed categorical facts understood by aggregation."""

    if terminal_result == "win":
        return LineOutcomeClass.PROVEN_TERMINAL_WIN
    if terminal_result == "draw":
        return LineOutcomeClass.PROVEN_TERMINAL_DRAW
    if terminal_result == "loss":
        return LineOutcomeClass.PROVEN_TERMINAL_LOSS
    return {
        "immediate_legal_winning_line": (
            LineOutcomeClass.PROVEN_TERMINAL_WIN
        ),
        "complete_line_terminal_win": (
            LineOutcomeClass.PROVEN_TERMINAL_WIN
        ),
        "immediate_terminal_draw": LineOutcomeClass.PROVEN_TERMINAL_DRAW,
        "immediate_terminal_loss": LineOutcomeClass.PROVEN_TERMINAL_LOSS,
        "complete_line_terminal_loss": (
            LineOutcomeClass.PROVEN_TERMINAL_LOSS
        ),
        "root_successor_nonterminal": LineOutcomeClass.UNRESOLVED,
    }.get(tactical_oracle_fact)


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
    root_outcome_class: LineOutcomeClass | None = None
    # ``posterior_weight`` is the legacy input name for estimator weight only.
    # Missing representation/certification fields fail closed to zero: a
    # caller must never earn posterior coverage merely by supplying a sample
    # weight.
    sample_weight: float | None = None
    represented_mass: float | None = None
    validation_mass: float | None = None
    # No observed random events is not itself a determinism certificate.
    chance_status: ChanceStatus = ChanceStatus.UNKNOWN
    chance_coverage: float | None = None
    chance_method: ChanceEvidenceMethod | None = None
    chance_sample_count: int = 0
    chance_uncertainty: float | None = None
    opponent_dependency: OpponentDependencyClass = (
        OpponentDependencyClass.UNRESOLVED
    )
    # Narrow engine-issued certificate: the categorical fact was observed in
    # the root view and the action is statically independent of hidden zones.
    # It never certifies soft utility and is ignored unless paired chance is
    # deterministic/exhaustive.
    visible_tactical_proof: bool = False
    # Broader but still categorical-only certificate used for the comparison
    # side of a visible tactical proof.  It says the reported root outcome was
    # observed deterministically in a root-safe view; it does not certify the
    # leaf utility or its opponent-profile independence.
    public_outcome_certificate: bool = False
    # Separate engine-issued root-safe successor evidence.  This certificate
    # never inherits authority from ``public_outcome_certificate``: the
    # categorical and deterministic-milestone paths have distinct contracts.
    deterministic_milestones: DeterministicMilestoneVector | None = None
    milestone_event_fingerprint: str | None = None
    milestone_opponent_dependency: OpponentDependencyClass = (
        OpponentDependencyClass.UNRESOLVED
    )
    milestone_certificate: bool = False

    def __post_init__(self) -> None:
        if not self.candidate_id or not self.world_id:
            raise ValueError("candidate and world IDs must be non-empty")
        sample_weight = (
            self.posterior_weight
            if self.sample_weight is None
            else self.sample_weight
        )
        represented_mass = (
            0.0 if self.represented_mass is None else self.represented_mass
        )
        validation_mass = (
            0.0 if self.validation_mass is None else self.validation_mass
        )
        _validate_mass(sample_weight, "result sample weight")
        _validate_mass(represented_mass, "result represented mass")
        _validate_mass(validation_mass, "result validation mass")
        if not math.isclose(
            sample_weight,
            self.posterior_weight,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "legacy posterior_weight must equal explicit sample_weight"
            )
        if validation_mass > represented_mass + 1e-12:
            raise ValueError(
                "result validation mass exceeds represented mass"
            )
        if (
            isinstance(self.random_event_count, bool)
            or not isinstance(self.random_event_count, int)
            or self.random_event_count < 0
        ):
            raise ValueError("random_event_count must be a non-negative integer")
        if not isinstance(self.visible_tactical_proof, bool):
            raise ValueError("visible_tactical_proof must be boolean")
        if not isinstance(self.public_outcome_certificate, bool):
            raise ValueError("public_outcome_certificate must be boolean")
        if not isinstance(self.milestone_certificate, bool):
            raise ValueError("milestone_certificate must be boolean")
        status = ChanceStatus(self.chance_status)
        if status == ChanceStatus.NO_PAIRED_EVIDENCE:
            raise ValueError(
                "a leaf cannot claim aggregation-only no-paired evidence"
            )
        method = (
            None
            if self.chance_method is None
            else ChanceEvidenceMethod(self.chance_method)
        )
        coverage = self.chance_coverage
        if coverage is None:
            coverage = 1.0 if status == ChanceStatus.DETERMINISTIC else 0.0
        if not math.isfinite(coverage) or not 0.0 <= coverage <= 1.0:
            raise ValueError("chance_coverage must be finite and lie in [0, 1]")
        if (
            self.random_event_count > 0
            and method is None
            and status != ChanceStatus.EXHAUSTIVELY_COVERED
        ):
            status = ChanceStatus.UNCONTROLLED
            coverage = 0.0
        if status in {
            ChanceStatus.DETERMINISTIC,
            ChanceStatus.EXHAUSTIVELY_COVERED,
        } and not math.isclose(coverage, 1.0, rel_tol=0.0, abs_tol=1e-12):
            raise ValueError(
                "deterministic or exhaustive chance status requires coverage 1"
            )
        if status in {
            ChanceStatus.UNKNOWN,
            ChanceStatus.UNCONTROLLED,
        } and math.isclose(
            coverage, 1.0, rel_tol=0.0, abs_tol=1e-12
        ):
            raise ValueError(
                "unknown or uncontrolled chance cannot claim full coverage"
            )
        if (
            isinstance(self.chance_sample_count, bool)
            or not isinstance(self.chance_sample_count, int)
            or self.chance_sample_count < 0
        ):
            raise ValueError("chance sample count must be a non-negative integer")
        uncertainty = self.chance_uncertainty
        if uncertainty is not None and (
            isinstance(uncertainty, bool)
            or not isinstance(uncertainty, (int, float))
            or not math.isfinite(float(uncertainty))
            or float(uncertainty) < 0.0
        ):
            raise ValueError("chance uncertainty must be finite and non-negative")
        if method is None:
            if self.chance_sample_count != 0 or uncertainty is not None:
                raise ValueError(
                    "chance sample metadata requires a named evidence method"
                )
            if status == ChanceStatus.EXHAUSTIVELY_COVERED:
                raise ValueError(
                    "exhaustive chance status requires an exact evidence method"
                )
        elif method == ChanceEvidenceMethod.ANALYTIC_EXACT:
            if status != ChanceStatus.EXHAUSTIVELY_COVERED:
                raise ValueError(
                    "analytic exact evidence requires exhaustive chance status"
                )
            if self.chance_sample_count != 0:
                raise ValueError("analytic exact evidence does not use samples")
            if uncertainty not in {None, 0.0}:
                raise ValueError("analytic exact evidence has zero uncertainty")
        elif method == ChanceEvidenceMethod.ENUMERATED:
            if status != ChanceStatus.EXHAUSTIVELY_COVERED:
                raise ValueError(
                    "enumerated evidence requires exhaustive chance status"
                )
            if self.chance_sample_count < 1:
                raise ValueError(
                    "enumerated evidence requires at least one covered branch"
                )
            if (
                self.random_event_count > 0
                and self.chance_sample_count < 2
            ):
                raise ValueError(
                    "enumerated native chance requires multiple covered branches"
                )
            if uncertainty not in {None, 0.0}:
                raise ValueError("enumerated evidence has zero uncertainty")
        else:
            if status != ChanceStatus.UNKNOWN:
                raise ValueError(
                    "bounded sampled evidence remains non-exhaustive/unknown"
                )
            if self.chance_sample_count < 2 or uncertainty is None:
                raise ValueError(
                    "bounded sampled evidence needs samples and uncertainty"
                )
        dependency = OpponentDependencyClass(self.opponent_dependency)
        milestone_dependency = OpponentDependencyClass(
            self.milestone_opponent_dependency
        )
        root_outcome = (
            None
            if self.root_outcome_class is None
            else LineOutcomeClass(self.root_outcome_class)
        )
        inferred_outcome = _inferred_root_outcome(
            self.terminal_result,
            self.tactical_oracle_fact,
        )
        if (
            root_outcome is not None
            and inferred_outcome is not None
            and root_outcome != inferred_outcome
        ):
            raise ValueError(
                "typed root outcome contradicts terminal/oracle evidence"
            )
        certified_outcome = root_outcome or inferred_outcome
        if self.public_outcome_certificate and (
            status != ChanceStatus.DETERMINISTIC
            or not self.is_valid
            or certified_outcome is None
        ):
            raise ValueError(
                "public outcome certificate requires a valid deterministic "
                "categorical fact"
            )
        if (
            dependency == OpponentDependencyClass.PUBLIC
            and not self.visible_tactical_proof
        ):
            raise ValueError(
                "public opponent independence requires visible tactical proof"
            )
        if (
            self.visible_tactical_proof
            and (
                status != ChanceStatus.DETERMINISTIC
                or dependency != OpponentDependencyClass.PUBLIC
                or not self.public_outcome_certificate
            )
        ):
            raise ValueError(
                "visible tactical proof requires public deterministic outcome evidence"
            )
        milestone = self.deterministic_milestones
        if milestone is not None and not isinstance(
            milestone,
            DeterministicMilestoneVector,
        ):
            raise ValueError(
                "deterministic_milestones must use the typed vector contract"
            )
        event_fingerprint = self.milestone_event_fingerprint
        if event_fingerprint is not None and (
            not isinstance(event_fingerprint, str)
            or len(event_fingerprint) != 64
            or any(
                character not in "0123456789abcdef"
                for character in event_fingerprint
            )
        ):
            raise ValueError(
                "milestone event fingerprint must be a lowercase SHA-256 digest"
            )
        if (milestone is None) != (event_fingerprint is None):
            raise ValueError(
                "deterministic milestones and their event fingerprint must "
                "be recorded together"
            )
        if milestone is not None:
            terminal_milestones = {
                LineOutcomeClass.PROVEN_TERMINAL_WIN: (
                    DeterministicTerminalClass.WIN
                ),
                LineOutcomeClass.PROVEN_TERMINAL_DRAW: (
                    DeterministicTerminalClass.DRAW
                ),
                LineOutcomeClass.PROVEN_TERMINAL_LOSS: (
                    DeterministicTerminalClass.LOSS
                ),
            }
            expected_terminal = terminal_milestones.get(certified_outcome)
            reports_terminal = milestone.terminal_class in set(
                terminal_milestones.values()
            )
            if (
                expected_terminal is not None
                and milestone.terminal_class != expected_terminal
            ) or (expected_terminal is None and reports_terminal):
                raise ValueError(
                    "deterministic milestone terminal class contradicts "
                    "terminal outcome evidence"
                )
        if self.milestone_certificate:
            required_evidence = {
                "root_safe_predecessor",
                "root_safe_executed_successor",
            }
            if (
                not self.is_valid
                or milestone is None
                or milestone_dependency
                == OpponentDependencyClass.UNRESOLVED
                or not required_evidence.issubset(milestone.evidence)
            ):
                raise ValueError(
                    "milestone certificate requires a valid root-safe typed vector "
                    "and resolved dependency"
                )
        elif milestone_dependency != OpponentDependencyClass.UNRESOLVED:
            raise ValueError(
                "uncertified milestone evidence cannot claim opponent independence"
            )
        if (
            milestone_dependency == OpponentDependencyClass.PUBLIC
            and not self.milestone_certificate
        ):
            raise ValueError(
                "public milestone independence requires its own certificate"
            )
        object.__setattr__(self, "sample_weight", sample_weight)
        object.__setattr__(self, "represented_mass", represented_mass)
        object.__setattr__(self, "validation_mass", validation_mass)
        object.__setattr__(self, "chance_status", status)
        object.__setattr__(self, "chance_coverage", coverage)
        object.__setattr__(self, "chance_method", method)
        object.__setattr__(self, "chance_uncertainty", uncertainty)
        object.__setattr__(self, "opponent_dependency", dependency)
        object.__setattr__(
            self,
            "milestone_opponent_dependency",
            milestone_dependency,
        )
        object.__setattr__(self, "root_outcome_class", root_outcome)

    @property
    def is_valid(self) -> bool:
        return self.utility is not None and self.failure_code is None

    @property
    def evidence_class(self) -> SearchEvidenceClass:
        """Return the leaf's typed evidence class without mixing mass axes."""

        if not self.is_valid:
            return SearchEvidenceClass.UNRESOLVED
        if (
            self.chance_status == ChanceStatus.UNKNOWN
            and self.chance_method is None
        ):
            return SearchEvidenceClass.UNRESOLVED
        if self.chance_status != ChanceStatus.DETERMINISTIC:
            return SearchEvidenceClass.INTRINSICALLY_STOCHASTIC
        if self.terminal_result is not None:
            return SearchEvidenceClass.EXACT_TERMINAL
        return {
            OpponentDependencyClass.PUBLIC: (
                SearchEvidenceClass.PUBLIC_DETERMINISTIC
            ),
            OpponentDependencyClass.PROFILE: (
                SearchEvidenceClass.PROFILE_DEPENDENT
            ),
            OpponentDependencyClass.EXACT_LIST: (
                SearchEvidenceClass.EXACT_LIST_DEPENDENT
            ),
            OpponentDependencyClass.UNRESOLVED: (
                SearchEvidenceClass.UNRESOLVED
            ),
        }[self.opponent_dependency]


@dataclass(frozen=True, kw_only=True)
class WorldEvaluationRound:
    world_id: str
    posterior_weight: float
    results: tuple[CandidateWorldResult, ...]
    complete: bool
    diagnostics: tuple[str, ...] = ()
    # See CandidateWorldResult: the legacy weight remains the compatibility
    # input for sampling only.  When omitted, round masses are conservatively
    # derived from the explicit result certificates rather than from sample
    # weight.
    sample_weight: float | None = None
    represented_mass: float | None = None
    validation_mass: float | None = None
    stratum_id: str | None = None
    required_for_profile_agreement: bool = False
    evaluation_schedule_group: str | None = None

    def __post_init__(self) -> None:
        if not self.world_id:
            raise ValueError("world round ID must be non-empty")
        if not isinstance(self.complete, bool):
            raise ValueError("world round completeness must be boolean")
        if not isinstance(self.required_for_profile_agreement, bool):
            raise ValueError("profile-agreement requirement must be boolean")
        sample_weight = (
            self.posterior_weight
            if self.sample_weight is None
            else self.sample_weight
        )
        represented_mass = (
            min(
                (float(result.represented_mass) for result in self.results),
                default=0.0,
            )
            if self.represented_mass is None
            else self.represented_mass
        )
        validation_mass = (
            min(
                (float(result.validation_mass) for result in self.results),
                default=0.0,
            )
            if self.validation_mass is None
            else self.validation_mass
        )
        _validate_mass(sample_weight, "round sample weight")
        _validate_mass(represented_mass, "round represented mass")
        _validate_mass(validation_mass, "round validation mass")
        if not math.isclose(
            sample_weight,
            self.posterior_weight,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError(
                "legacy posterior_weight must equal explicit sample_weight"
            )
        if validation_mass > represented_mass + 1e-12:
            raise ValueError("round validation mass exceeds represented mass")
        if self.required_for_profile_agreement and (
            not self.stratum_id or not self.evaluation_schedule_group
        ):
            raise ValueError(
                "required profile rounds need stratum and schedule IDs"
            )
        if self.stratum_id is not None and not self.stratum_id.strip():
            raise ValueError("stratum ID must be non-empty when available")
        if (
            self.evaluation_schedule_group is not None
            and not self.evaluation_schedule_group.strip()
        ):
            raise ValueError(
                "evaluation schedule group must be non-empty when available"
            )
        if self.complete and not self.results:
            raise ValueError("a complete world round must contain results")
        candidate_ids: set[str] = set()
        for result in self.results:
            if result.world_id != self.world_id:
                raise ValueError("result world ID differs from its round")
            if result.candidate_id in candidate_ids:
                raise ValueError(
                    "duplicate candidate result in one world round"
                )
            candidate_ids.add(result.candidate_id)
            if not math.isclose(
                float(result.sample_weight),
                float(sample_weight),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("result sample weight differs from its round")
            if float(result.represented_mass) > float(
                represented_mass
            ) + 1e-12:
                raise ValueError(
                    "result represented mass exceeds its round"
                )
            if float(result.validation_mass) > float(
                validation_mass
            ) + 1e-12:
                raise ValueError(
                    "result validation mass exceeds its round"
                )
        object.__setattr__(self, "sample_weight", sample_weight)
        object.__setattr__(self, "represented_mass", represented_mass)
        object.__setattr__(self, "validation_mass", validation_mass)


@dataclass(frozen=True, kw_only=True)
class PairedDeltaEstimate:
    weighted_mean: float
    weighted_variance: float
    lower_quantile: float
    uncertainty_lower_bound: float


@dataclass(frozen=True, kw_only=True)
class CandidateEstimate:
    candidate_id: str
    intended_worlds: int
    completed_worlds: int
    failed_worlds: int
    # Mass vocabulary is deliberately explicit:
    # - sample_mass: scheduled estimator weight, not posterior coverage;
    # - represented_mass: posterior regions the scheduled particles claim;
    # - completed_mass: represented mass with a complete all-candidate round;
    # - validated_mass: explicitly validatable mass with a usable evaluation;
    # - paired_validated_mass: usable candidate/baseline intersection;
    # - agreement_mass: paired validated mass locally preferring this candidate.
    sample_mass: float
    represented_mass: float
    completed_mass: float
    validated_mass: float
    paired_validated_mass: float
    agreement_mass: float
    paired_worlds: int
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
    paired_root_outcome: LineOutcomeClass | None
    paired_baseline_root_outcome: LineOutcomeClass | None
    paired_root_rank_deltas: tuple[int, ...]
    paired_chance_status: ChanceStatus
    paired_chance_coverage: float
    paired_chance_methods: tuple[ChanceEvidenceMethod, ...]
    paired_chance_sample_count: int
    paired_chance_uncertainty: float | None
    paired_dependency_class: OpponentDependencyClass
    paired_evidence_class: SearchEvidenceClass
    required_strata: tuple[str, ...]
    completed_required_strata: tuple[str, ...]
    paired_required_strata: tuple[str, ...]
    missing_required_strata: tuple[str, ...]
    losing_required_strata: tuple[str, ...]
    profile_schedule_consistent: bool
    profile_schedule_group: str | None
    pairing_schedule_ids: tuple[str, ...]
    paired_visible_tactical_proof: bool
    random_event_counts: tuple[int, ...]
    latency_seconds: float
    failure_codes: tuple[str, ...]
    paired_candidate_milestones: tuple[
        DeterministicMilestoneVector | None, ...
    ] = ()
    paired_baseline_milestones: tuple[
        DeterministicMilestoneVector | None, ...
    ] = ()
    paired_milestone_relations: tuple[MilestoneDominance, ...] = ()
    paired_milestone_dependency_class: OpponentDependencyClass = (
        OpponentDependencyClass.UNRESOLVED
    )
    paired_milestone_certificate: bool = False
    milestone_losing_required_strata: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("estimate candidate ID must be non-empty")
        for value, label in (
            (self.intended_worlds, "intended worlds"),
            (self.completed_worlds, "completed worlds"),
            (self.failed_worlds, "failed worlds"),
            (self.paired_worlds, "paired worlds"),
        ):
            if (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(f"{label} must be a non-negative integer")
        if self.completed_worlds + self.failed_worlds > self.intended_worlds:
            raise ValueError("completed and failed worlds exceed intended worlds")
        if self.paired_worlds > self.completed_worlds:
            raise ValueError("paired worlds exceed completed worlds")
        if len(self.random_event_counts) != (
            self.completed_worlds + self.failed_worlds
        ):
            raise ValueError(
                "random-event counts must identify every evaluated result"
            )
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in self.random_event_counts
        ):
            raise ValueError("random-event counts must be non-negative integers")
        if len(self.paired_root_rank_deltas) > self.paired_worlds:
            raise ValueError("root-rank deltas exceed paired worlds")
        milestone_vectors = (
            self.paired_candidate_milestones,
            self.paired_baseline_milestones,
        )
        if any(
            len(vectors) not in {0, self.paired_worlds}
            for vectors in milestone_vectors
        ) or bool(self.paired_candidate_milestones) != bool(
            self.paired_baseline_milestones
        ):
            raise ValueError(
                "paired milestone vectors must align with every paired world"
            )
        if len(self.paired_milestone_relations) not in {
            0,
            self.paired_worlds,
        }:
            raise ValueError(
                "paired milestone relations must align with paired worlds"
            )
        object.__setattr__(
            self,
            "paired_milestone_relations",
            tuple(
                MilestoneDominance(relation)
                for relation in self.paired_milestone_relations
            ),
        )
        if any(
            vector is not None
            and not isinstance(vector, DeterministicMilestoneVector)
            for vectors in milestone_vectors
            for vector in vectors
        ):
            raise ValueError("paired milestones must use typed vectors")
        for value, label in (
            (self.sample_mass, "estimate sample mass"),
            (self.represented_mass, "estimate represented mass"),
            (self.completed_mass, "estimate completed mass"),
            (self.validated_mass, "estimate validated mass"),
            (self.paired_validated_mass, "estimate paired validated mass"),
            (self.agreement_mass, "estimate agreement mass"),
            (self.paired_chance_coverage, "estimate chance coverage"),
        ):
            _validate_mass(value, label)
        if self.completed_mass > self.represented_mass + 1e-12:
            raise ValueError("completed mass exceeds represented mass")
        if self.validated_mass > self.completed_mass + 1e-12:
            raise ValueError("validated mass exceeds completed mass")
        if self.paired_validated_mass > self.validated_mass + 1e-12:
            raise ValueError("paired validated mass exceeds validated mass")
        if self.agreement_mass > self.paired_validated_mass + 1e-12:
            raise ValueError("agreement mass exceeds paired validated mass")
        object.__setattr__(
            self,
            "paired_chance_status",
            ChanceStatus(self.paired_chance_status),
        )
        object.__setattr__(
            self,
            "paired_chance_methods",
            tuple(
                ChanceEvidenceMethod(method)
                for method in self.paired_chance_methods
            ),
        )
        if len(set(self.paired_chance_methods)) != len(
            self.paired_chance_methods
        ):
            raise ValueError("paired chance methods must be unique")
        if (
            isinstance(self.paired_chance_sample_count, bool)
            or not isinstance(self.paired_chance_sample_count, int)
            or self.paired_chance_sample_count < 0
        ):
            raise ValueError("paired chance sample count must be non-negative")
        if self.paired_chance_uncertainty is not None and (
            not math.isfinite(float(self.paired_chance_uncertainty))
            or self.paired_chance_uncertainty < 0.0
        ):
            raise ValueError(
                "paired chance uncertainty must be finite and non-negative"
            )
        object.__setattr__(
            self,
            "paired_dependency_class",
            OpponentDependencyClass(self.paired_dependency_class),
        )
        object.__setattr__(
            self,
            "paired_milestone_dependency_class",
            OpponentDependencyClass(
                self.paired_milestone_dependency_class
            ),
        )
        if not isinstance(self.paired_milestone_certificate, bool):
            raise ValueError("paired milestone certificate must be boolean")
        object.__setattr__(
            self,
            "paired_evidence_class",
            SearchEvidenceClass(self.paired_evidence_class),
        )
        stratum_fields = (
            self.required_strata,
            self.completed_required_strata,
            self.paired_required_strata,
            self.missing_required_strata,
            self.losing_required_strata,
            self.milestone_losing_required_strata,
        )
        if any(
            len(values) != len(set(values))
            or any(not value or not value.strip() for value in values)
            for values in stratum_fields
        ):
            raise ValueError(
                "profile-stratum evidence must use unique non-empty IDs"
            )
        required = set(self.required_strata)
        completed = set(self.completed_required_strata)
        paired = set(self.paired_required_strata)
        missing = set(self.missing_required_strata)
        losing = set(self.losing_required_strata)
        milestone_losing = set(self.milestone_losing_required_strata)
        if not paired.issubset(completed) or not completed.issubset(required):
            raise ValueError(
                "profile strata must satisfy paired subset completed subset required"
            )
        if missing != required - paired:
            raise ValueError("missing profile strata must equal required minus paired")
        if not losing.issubset(paired):
            raise ValueError("losing profile strata must be paired")
        if not milestone_losing.issubset(paired):
            raise ValueError("losing milestone strata must be paired")
        if not isinstance(self.profile_schedule_consistent, bool):
            raise ValueError("profile schedule consistency must be boolean")
        if self.profile_schedule_consistent != bool(
            self.profile_schedule_group is not None
        ):
            raise ValueError(
                "profile schedule consistency must match its common group"
            )
        if self.profile_schedule_group is not None and not (
            self.profile_schedule_group.strip() and required
        ):
            raise ValueError(
                "a common profile schedule requires named required strata"
            )
        if self.paired_worlds == 0:
            if self.paired_chance_status != ChanceStatus.NO_PAIRED_EVIDENCE:
                raise ValueError("zero paired worlds require no-paired chance status")
            if (
                self.paired_chance_coverage != 0.0
                or self.paired_chance_methods
                or self.paired_chance_sample_count != 0
                or self.paired_chance_uncertainty is not None
            ):
                raise ValueError("no-paired chance evidence must be empty")
            if (
                self.paired_dependency_class
                != OpponentDependencyClass.UNRESOLVED
                or self.paired_evidence_class
                != SearchEvidenceClass.UNRESOLVED
                or self.paired_visible_tactical_proof
                or self.paired_milestone_certificate
                or self.paired_milestone_dependency_class
                != OpponentDependencyClass.UNRESOLVED
                or self.paired_candidate_milestones
                or self.paired_baseline_milestones
                or self.paired_milestone_relations
            ):
                raise ValueError(
                    "no-paired estimates cannot claim opponent evidence"
                )
        elif self.paired_chance_status == ChanceStatus.NO_PAIRED_EVIDENCE:
            raise ValueError("paired worlds cannot use no-paired chance status")
        if self.paired_chance_status in {
            ChanceStatus.DETERMINISTIC,
            ChanceStatus.EXHAUSTIVELY_COVERED,
        } and not math.isclose(
            self.paired_chance_coverage,
            1.0,
            rel_tol=0.0,
            abs_tol=1e-12,
        ):
            raise ValueError("controlled paired chance requires full coverage")
        if self.paired_chance_status == ChanceStatus.DETERMINISTIC and (
            self.paired_chance_methods
            or self.paired_chance_sample_count != 0
            or self.paired_chance_uncertainty is not None
        ):
            raise ValueError("deterministic chance cannot claim chance-method work")
        methods = set(self.paired_chance_methods)
        if (
            self.paired_chance_status == ChanceStatus.EXHAUSTIVELY_COVERED
            and (
                not methods
                or not methods.issubset(
                    {
                        ChanceEvidenceMethod.ANALYTIC_EXACT,
                        ChanceEvidenceMethod.ENUMERATED,
                    }
                )
                or self.paired_chance_uncertainty not in {None, 0.0}
                or (
                    ChanceEvidenceMethod.ENUMERATED
                    in self.paired_chance_methods
                    and self.paired_chance_sample_count < 1
                )
            )
        ):
            raise ValueError("exhaustive paired chance requires an exact method")
        if not methods and (
            self.paired_chance_sample_count != 0
            or self.paired_chance_uncertainty is not None
        ):
            raise ValueError("chance diagnostics require a named paired method")
        if (
            self.paired_chance_sample_count > 0
            and not methods.intersection(
                {
                    ChanceEvidenceMethod.ENUMERATED,
                    ChanceEvidenceMethod.BOUNDED_SAMPLED,
                }
            )
        ):
            raise ValueError("analytic-only chance evidence cannot claim samples")
        if ChanceEvidenceMethod.BOUNDED_SAMPLED in methods and (
            self.paired_chance_status
            not in {ChanceStatus.UNKNOWN, ChanceStatus.UNCONTROLLED}
            or self.paired_chance_sample_count < 2
            or self.paired_chance_uncertainty is None
        ):
            raise ValueError(
                "bounded paired chance requires unsafe status, samples, and uncertainty"
            )
        if (
            ChanceEvidenceMethod.BOUNDED_SAMPLED not in methods
            and self.paired_chance_uncertainty not in {None, 0.0}
        ):
            raise ValueError(
                "nonzero paired chance uncertainty requires bounded sampling"
            )
        if self.paired_chance_status in {
            ChanceStatus.UNCONTROLLED,
            ChanceStatus.EXHAUSTIVELY_COVERED,
        } and self.paired_evidence_class != (
            SearchEvidenceClass.INTRINSICALLY_STOCHASTIC
        ):
            raise ValueError(
                "stochastic paired chance requires stochastic evidence class"
            )
        if (
            self.paired_chance_status == ChanceStatus.UNKNOWN
            and self.paired_evidence_class
            not in {
                SearchEvidenceClass.UNRESOLVED,
                SearchEvidenceClass.INTRINSICALLY_STOCHASTIC,
            }
        ):
            raise ValueError("unknown chance cannot claim resolved evidence")
        if self.paired_chance_status == ChanceStatus.DETERMINISTIC:
            allowed_evidence = {
                OpponentDependencyClass.PUBLIC: {
                    SearchEvidenceClass.PUBLIC_DETERMINISTIC,
                    SearchEvidenceClass.EXACT_TERMINAL,
                },
                OpponentDependencyClass.PROFILE: {
                    SearchEvidenceClass.PROFILE_DEPENDENT,
                    SearchEvidenceClass.EXACT_TERMINAL,
                },
                OpponentDependencyClass.EXACT_LIST: {
                    SearchEvidenceClass.EXACT_LIST_DEPENDENT,
                    SearchEvidenceClass.EXACT_TERMINAL,
                },
                OpponentDependencyClass.UNRESOLVED: {
                    SearchEvidenceClass.UNRESOLVED,
                    SearchEvidenceClass.EXACT_TERMINAL,
                },
            }[self.paired_dependency_class]
            if self.paired_evidence_class not in allowed_evidence:
                raise ValueError(
                    "deterministic opponent dependency contradicts evidence class"
                )
        if self.paired_visible_tactical_proof and (
            self.paired_worlds == 0
            or self.paired_chance_status != ChanceStatus.DETERMINISTIC
        ):
            raise ValueError(
                "paired visible proof requires deterministic paired evidence"
            )
        if self.paired_milestone_certificate:
            if (
                self.paired_worlds == 0
                or self.paired_milestone_dependency_class
                == OpponentDependencyClass.UNRESOLVED
                or len(self.paired_candidate_milestones)
                != self.paired_worlds
                or len(self.paired_baseline_milestones)
                != self.paired_worlds
                or len(self.paired_milestone_relations)
                != self.paired_worlds
                or any(
                    vector is None
                    for vectors in milestone_vectors
                    for vector in vectors
                )
            ):
                raise ValueError(
                    "paired milestone certificate requires complete typed pairs"
                )
            for candidate, baseline, relation in zip(
                self.paired_candidate_milestones,
                self.paired_baseline_milestones,
                self.paired_milestone_relations,
                strict=True,
            ):
                assert candidate is not None and baseline is not None
                if (
                    relation != MilestoneDominance.UNKNOWN
                    and compare_deterministic_milestones(
                        candidate,
                        baseline,
                    )
                    != relation
                ):
                    raise ValueError(
                        "paired milestone relation contradicts its vectors"
                    )
        elif (
            self.paired_milestone_dependency_class
            != OpponentDependencyClass.UNRESOLVED
        ):
            raise ValueError(
                "uncertified paired milestones cannot claim dependency evidence"
            )
        if len(set(self.pairing_schedule_ids)) != len(
            self.pairing_schedule_ids
        ) or len(self.pairing_schedule_ids) != self.paired_worlds or any(
            not schedule_id or not schedule_id.strip()
            for schedule_id in self.pairing_schedule_ids
        ):
            raise ValueError(
                "pairing schedule IDs must identify every paired world exactly once"
            )

    @property
    def posterior_weight_covered(self) -> float:
        """Compatibility alias for candidate ``validated_mass``."""

        return self.validated_mass

    @property
    def paired_posterior_weight_covered(self) -> float:
        """Compatibility alias for ``paired_validated_mass``."""

        return self.paired_validated_mass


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

    @property
    def minimum_paired_validated_mass(self) -> float:
        """Semantic name for the legacy coverage configuration field."""

        return self.minimum_paired_posterior_coverage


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
    basis: OverrideBasis = OverrideBasis.NONE
    evidence_class: SearchEvidenceClass = SearchEvidenceClass.UNRESOLVED
    aggregation_version: str = AGGREGATION_VERSION
    gate_version: str = OVERRIDE_GATE_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(self, "status", OverrideStatus(self.status))
        object.__setattr__(self, "basis", OverrideBasis(self.basis))
        object.__setattr__(
            self,
            "evidence_class",
            SearchEvidenceClass(self.evidence_class),
        )
        if self.status == OverrideStatus.OVERRIDE:
            if self.basis == OverrideBasis.NONE:
                raise ValueError("an override must identify its evidence basis")
            if self.evidence_class == SearchEvidenceClass.UNRESOLVED:
                raise ValueError("an override cannot use unresolved evidence")
            allowed_evidence = {
                OverrideBasis.VISIBLE_TACTICAL_PROOF: {
                    SearchEvidenceClass.PUBLIC_DETERMINISTIC,
                },
                OverrideBasis.PAIRED_UTILITY: {
                    SearchEvidenceClass.EXACT_LIST_DEPENDENT,
                },
                OverrideBasis.PAIRED_CATEGORICAL: {
                    SearchEvidenceClass.EXACT_TERMINAL,
                    SearchEvidenceClass.PUBLIC_DETERMINISTIC,
                    SearchEvidenceClass.PROFILE_DEPENDENT,
                    SearchEvidenceClass.EXACT_LIST_DEPENDENT,
                    SearchEvidenceClass.INTRINSICALLY_STOCHASTIC,
                },
                OverrideBasis.PAIRED_MILESTONE: {
                    SearchEvidenceClass.PUBLIC_DETERMINISTIC,
                    SearchEvidenceClass.PROFILE_DEPENDENT,
                    SearchEvidenceClass.EXACT_LIST_DEPENDENT,
                },
            }.get(self.basis, set())
            if self.evidence_class not in allowed_evidence:
                raise ValueError(
                    "override basis contradicts its typed evidence class"
                )
        elif (
            self.basis != OverrideBasis.NONE
            or self.evidence_class != SearchEvidenceClass.UNRESOLVED
        ):
            raise ValueError(
                "a non-override decision cannot claim an override evidence basis"
            )
        estimate_ids = tuple(estimate.candidate_id for estimate in self.estimates)
        if len(estimate_ids) != len(set(estimate_ids)):
            raise ValueError("override estimates must have unique candidate IDs")
        if self.baseline_candidate_id not in estimate_ids:
            raise ValueError("override baseline estimate is absent")
        if self.chosen_candidate_id not in estimate_ids:
            raise ValueError("chosen override estimate is absent")
        if len(self.eligible_candidate_ids) != len(
            set(self.eligible_candidate_ids)
        ):
            raise ValueError("eligible override candidate IDs must be unique")
        if (
            self.status == OverrideStatus.OVERRIDE
            and self.chosen_candidate_id not in self.eligible_candidate_ids
        ):
            raise ValueError("chosen override must be eligible")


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
    total = sum(float(result.sample_weight) for result in valid)
    if total <= 0:
        return None
    return sum(
        float(result.sample_weight)
        for result in valid
        if result.terminal_result == outcome
    ) / total


def _root_outcome(
    result: CandidateWorldResult,
) -> LineOutcomeClass | None:
    if result.root_outcome_class is not None:
        return LineOutcomeClass(result.root_outcome_class)
    return _inferred_root_outcome(
        result.terminal_result,
        result.tactical_oracle_fact,
    )


def _consensus_root_outcome(
    results: tuple[CandidateWorldResult, ...],
) -> LineOutcomeClass | None:
    outcomes = {_root_outcome(result) for result in results}
    if not outcomes or None in outcomes:
        return None
    if len(outcomes) != 1:
        return None
    return next(iter(outcomes))


def _paired_chance(
    candidate: CandidateWorldResult,
    baseline: CandidateWorldResult,
) -> tuple[ChanceStatus, float]:
    statuses = {candidate.chance_status, baseline.chance_status}
    coverage = min(
        float(candidate.chance_coverage),
        float(baseline.chance_coverage),
    )
    if ChanceStatus.UNCONTROLLED in statuses:
        return ChanceStatus.UNCONTROLLED, coverage
    if ChanceStatus.UNKNOWN in statuses:
        return ChanceStatus.UNKNOWN, coverage
    if statuses == {ChanceStatus.DETERMINISTIC}:
        return ChanceStatus.DETERMINISTIC, coverage
    return ChanceStatus.EXHAUSTIVELY_COVERED, coverage


def _summarize_paired_chance(
    pairs: tuple[tuple[CandidateWorldResult, CandidateWorldResult], ...],
) -> tuple[
    ChanceStatus,
    float,
    tuple[ChanceEvidenceMethod, ...],
    int,
    float | None,
]:
    if not pairs:
        return ChanceStatus.NO_PAIRED_EVIDENCE, 0.0, (), 0, None
    summaries = tuple(
        _paired_chance(candidate, baseline)
        for candidate, baseline in pairs
    )
    statuses = {status for status, _ in summaries}
    coverage = min(value for _, value in summaries)
    methods = tuple(
        sorted(
            {
                method
                for candidate, baseline in pairs
                for method in (
                    candidate.chance_method,
                    baseline.chance_method,
                )
                if method is not None
            },
            key=lambda item: item.value,
        )
    )
    # Diagnostic method work only.  Without an explicit chance-schedule ID we
    # do not pretend the two sides used common sampled branches; max preserves
    # a one-sided exact enumeration without double-counting matching counts.
    paired_sample_count = sum(
        max(candidate.chance_sample_count, baseline.chance_sample_count)
        for candidate, baseline in pairs
    )
    uncertainties = tuple(
        float(uncertainty)
        for candidate, baseline in pairs
        for uncertainty in (
            candidate.chance_uncertainty,
            baseline.chance_uncertainty,
        )
        if uncertainty is not None
    )
    uncertainty = max(uncertainties) if uncertainties else None
    if ChanceStatus.UNCONTROLLED in statuses:
        status = ChanceStatus.UNCONTROLLED
    elif ChanceStatus.UNKNOWN in statuses:
        status = ChanceStatus.UNKNOWN
    elif statuses == {ChanceStatus.DETERMINISTIC}:
        status = ChanceStatus.DETERMINISTIC
    else:
        status = ChanceStatus.EXHAUSTIVELY_COVERED
    return status, coverage, methods, paired_sample_count, uncertainty


_DEPENDENCY_PRIORITY = {
    OpponentDependencyClass.PUBLIC: 0,
    OpponentDependencyClass.PROFILE: 1,
    OpponentDependencyClass.EXACT_LIST: 2,
    OpponentDependencyClass.UNRESOLVED: 3,
}


def _summarize_paired_dependency(
    pairs: tuple[tuple[CandidateWorldResult, CandidateWorldResult], ...],
) -> OpponentDependencyClass:
    if not pairs:
        return OpponentDependencyClass.UNRESOLVED
    return max(
        (
            result.opponent_dependency
            for pair in pairs
            for result in pair
        ),
        key=_DEPENDENCY_PRIORITY.__getitem__,
    )


def _summarize_paired_milestone_dependency(
    pairs: tuple[tuple[CandidateWorldResult, CandidateWorldResult], ...],
) -> OpponentDependencyClass:
    if not pairs or not all(
        candidate.milestone_certificate
        and baseline.milestone_certificate
        for candidate, baseline in pairs
    ):
        return OpponentDependencyClass.UNRESOLVED
    return max(
        (
            result.milestone_opponent_dependency
            for pair in pairs
            for result in pair
        ),
        key=_DEPENDENCY_PRIORITY.__getitem__,
    )


def _paired_milestone_relation(
    candidate: CandidateWorldResult,
    baseline: CandidateWorldResult,
) -> MilestoneDominance:
    if (
        not candidate.milestone_certificate
        or not baseline.milestone_certificate
        or candidate.deterministic_milestones is None
        or baseline.deterministic_milestones is None
    ):
        return MilestoneDominance.UNKNOWN
    candidate_outcome = _root_outcome(candidate)
    baseline_outcome = _root_outcome(baseline)
    if (
        candidate_outcome is None
        or baseline_outcome is None
        or candidate_outcome != baseline_outcome
    ):
        return MilestoneDominance.UNKNOWN
    return compare_deterministic_milestones(
        candidate.deterministic_milestones,
        baseline.deterministic_milestones,
    )


def _summarize_evidence_class(
    pairs: tuple[tuple[CandidateWorldResult, CandidateWorldResult], ...],
    dependency: OpponentDependencyClass,
) -> SearchEvidenceClass:
    if not pairs:
        return SearchEvidenceClass.UNRESOLVED
    # Unsafe native chance dominates an unresolved companion leaf.  Returning
    # UNRESOLVED first would contradict the already conservative paired
    # UNCONTROLLED status and turn ordinary abstention into a constructor
    # failure instead of retaining the heuristic baseline.
    if any(
        result.evidence_class
        == SearchEvidenceClass.INTRINSICALLY_STOCHASTIC
        for pair in pairs
        for result in pair
    ):
        return SearchEvidenceClass.INTRINSICALLY_STOCHASTIC
    if any(
        result.evidence_class == SearchEvidenceClass.UNRESOLVED
        for pair in pairs
        for result in pair
    ):
        return SearchEvidenceClass.UNRESOLVED
    if all(
        result.evidence_class == SearchEvidenceClass.EXACT_TERMINAL
        for pair in pairs
        for result in pair
    ):
        return SearchEvidenceClass.EXACT_TERMINAL
    return {
        OpponentDependencyClass.PUBLIC: (
            SearchEvidenceClass.PUBLIC_DETERMINISTIC
        ),
        OpponentDependencyClass.PROFILE: (
            SearchEvidenceClass.PROFILE_DEPENDENT
        ),
        OpponentDependencyClass.EXACT_LIST: (
            SearchEvidenceClass.EXACT_LIST_DEPENDENT
        ),
        OpponentDependencyClass.UNRESOLVED: SearchEvidenceClass.UNRESOLVED,
    }[dependency]


def _chance_rejection_reason(
    estimate: CandidateEstimate,
) -> str | None:
    if estimate.paired_chance_status == ChanceStatus.UNCONTROLLED:
        return "uncontrolled_native_randomness"
    if estimate.paired_chance_status == ChanceStatus.NO_PAIRED_EVIDENCE:
        return "chance_pairing_absent"
    if estimate.paired_chance_status == ChanceStatus.UNKNOWN:
        return "chance_coverage_unknown"
    if estimate.paired_chance_coverage < 1.0 - 1e-12:
        return "chance_coverage_incomplete"
    return None


def _authorize_opponent_dependency(
    estimate: CandidateEstimate,
    *,
    dependency: OpponentDependencyClass,
    losing_required_strata: tuple[str, ...],
    losing_strata_reason: str,
    unresolved_reason: str,
    config: OverrideGateConfig,
) -> tuple[SearchEvidenceClass | None, str | None]:
    """Select the weakest sound opponent-evidence path for one proof layer."""

    if dependency == OpponentDependencyClass.UNRESOLVED:
        return None, unresolved_reason
    if dependency == OpponentDependencyClass.PUBLIC:
        return SearchEvidenceClass.PUBLIC_DETERMINISTIC, None
    if dependency == OpponentDependencyClass.PROFILE:
        profile_rejection = (
            "required_profile_strata_absent"
            if not estimate.required_strata
            else "profile_schedule_mismatch"
            if not estimate.profile_schedule_consistent
            else "required_profile_strata_incomplete"
            if estimate.missing_required_strata
            else losing_strata_reason
            if losing_required_strata
            else None
        )
        if profile_rejection is None:
            return SearchEvidenceClass.PROFILE_DEPENDENT, None
        # Exact-list validation is stronger evidence than a representative
        # profile certificate only when the representative profile schedule
        # is incomplete.  A mismatched schedule or a completed losing stratum
        # is binding evidence against the candidate regardless of mass.
        coverage_only_rejection = profile_rejection in {
            "required_profile_strata_absent",
            "required_profile_strata_incomplete",
        }
        if (
            coverage_only_rejection
            and estimate.paired_validated_mass
            >= config.minimum_paired_validated_mass
        ):
            return SearchEvidenceClass.EXACT_LIST_DEPENDENT, None
        return None, profile_rejection
    if (
        estimate.paired_validated_mass
        < config.minimum_paired_validated_mass
    ):
        return None, "paired_coverage_insufficient"
    return SearchEvidenceClass.EXACT_LIST_DEPENDENT, None


def _dependency_authorization(
    estimate: CandidateEstimate,
    *,
    config: OverrideGateConfig,
) -> tuple[SearchEvidenceClass | None, str | None]:
    """Authorize the ordinary paired-outcome and utility proof layers."""

    return _authorize_opponent_dependency(
        estimate,
        dependency=estimate.paired_dependency_class,
        losing_required_strata=estimate.losing_required_strata,
        losing_strata_reason="cross_stratum_disagreement",
        unresolved_reason="opponent_dependency_unresolved",
        config=config,
    )


def _dependency_rejection_reason(
    estimate: CandidateEstimate,
    *,
    config: OverrideGateConfig,
) -> str | None:
    return _dependency_authorization(estimate, config=config)[1]


def _milestone_dependency_authorization(
    estimate: CandidateEstimate,
    *,
    config: OverrideGateConfig,
) -> tuple[SearchEvidenceClass | None, str | None]:
    """Authorize deterministic milestones independently of chance safety."""

    if not estimate.paired_milestone_certificate:
        return None, "paired_milestone_certificate_absent"
    return _authorize_opponent_dependency(
        estimate,
        dependency=estimate.paired_milestone_dependency_class,
        losing_required_strata=estimate.milestone_losing_required_strata,
        losing_strata_reason="cross_stratum_milestone_disagreement",
        unresolved_reason="milestone_opponent_dependency_unresolved",
        config=config,
    )


def _candidate_supported_in_pair(
    candidate: CandidateWorldResult,
    baseline: CandidateWorldResult,
) -> bool:
    candidate_outcome = _root_outcome(candidate)
    baseline_outcome = _root_outcome(baseline)
    if (
        candidate_outcome is not None
        and baseline_outcome is not None
        and candidate_outcome != baseline_outcome
    ):
        return (
            line_outcome_rank(candidate_outcome)
            > line_outcome_rank(baseline_outcome)
        )
    return float(candidate.utility) > float(baseline.utility)


def _required_stratum_evidence(
    rounds: tuple[WorldEvaluationRound, ...],
    *,
    paired_results: tuple[
        tuple[CandidateWorldResult, CandidateWorldResult], ...
    ],
) -> tuple[
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    tuple[str, ...],
    bool,
    str | None,
    tuple[str, ...],
]:
    """Summarize profile evidence without treating representation as exact.

    A stratum is paired only when every scheduled round in that stratum
    completed and supplied a valid candidate/baseline result from that exact
    world.  Thus a comparison cannot silently combine different hidden worlds
    or schedules.  Each pair is compared lexicographically (categorical class
    first, utility only within the same class), and one worse pair makes that
    required stratum non-robust.
    """

    required_rounds: dict[str, list[WorldEvaluationRound]] = defaultdict(list)
    for round_ in rounds:
        if not round_.required_for_profile_agreement:
            continue
        assert round_.stratum_id is not None
        required_rounds[round_.stratum_id].append(round_)
    required = tuple(sorted(required_rounds))
    completed = tuple(
        stratum_id
        for stratum_id in required
        if all(round_.complete for round_ in required_rounds[stratum_id])
    )
    pair_by_world = {
        candidate.world_id: (candidate, baseline)
        for candidate, baseline in paired_results
    }
    paired = tuple(
        stratum_id
        for stratum_id in completed
        if all(
            round_.world_id in pair_by_world
            for round_ in required_rounds[stratum_id]
        )
    )
    missing = tuple(
        stratum_id for stratum_id in required if stratum_id not in paired
    )
    losing: list[str] = []
    milestone_losing: list[str] = []
    for stratum_id in paired:
        stratum_pairs = tuple(
            pair_by_world[round_.world_id]
            for round_ in required_rounds[stratum_id]
        )
        pair_relations: list[int] = []
        for candidate, baseline in stratum_pairs:
            candidate_outcome = _root_outcome(candidate)
            baseline_outcome = _root_outcome(baseline)
            if (
                candidate_outcome is not None
                and baseline_outcome is not None
                and candidate_outcome != baseline_outcome
            ):
                rank_delta = (
                    line_outcome_rank(candidate_outcome)
                    - line_outcome_rank(baseline_outcome)
                )
                pair_relations.append(
                    1 if rank_delta > 0 else -1
                )
            else:
                utility_delta = (
                    float(candidate.utility) - float(baseline.utility)
                )
                pair_relations.append(
                    1
                    if utility_delta > 1e-12
                    else -1
                    if utility_delta < -1e-12
                    else 0
                )
        if any(relation < 0 for relation in pair_relations):
            losing.append(stratum_id)
        milestone_relations = tuple(
            _paired_milestone_relation(candidate, baseline)
            for candidate, baseline in stratum_pairs
        )
        if any(
            relation
            not in {
                MilestoneDominance.FIRST_DOMINATES,
                MilestoneDominance.EQUIVALENT,
            }
            for relation in milestone_relations
        ):
            milestone_losing.append(stratum_id)
    required_schedule_groups = {
        round_.evaluation_schedule_group
        for rounds_in_stratum in required_rounds.values()
        for round_ in rounds_in_stratum
    }
    schedule_consistent = bool(
        required and len(required_schedule_groups) == 1
        and None not in required_schedule_groups
    )
    schedule_group = (
        next(iter(required_schedule_groups))
        if schedule_consistent
        else None
    )
    pairing_schedule_ids = tuple(
        sorted(
            (
                f"{round_.evaluation_schedule_group or 'unspecified'}:"
                f"{round_.world_id}"
            )
            for round_ in rounds
            if round_.world_id in pair_by_world
        )
    )
    return (
        required,
        completed,
        paired,
        missing,
        tuple(losing),
        tuple(milestone_losing),
        schedule_consistent,
        schedule_group,
        pairing_schedule_ids,
    )


def aggregate_candidate_estimates(
    rounds: tuple[WorldEvaluationRound, ...],
    *,
    candidate_ids: tuple[str, ...],
    baseline_candidate_id: str,
    config: OverrideGateConfig,
) -> tuple[CandidateEstimate, ...]:
    """Aggregate complete world rounds and use paired valid intersections."""

    if (
        not candidate_ids
        or len(candidate_ids) != len(set(candidate_ids))
        or any(not candidate_id for candidate_id in candidate_ids)
    ):
        raise ValueError("candidate IDs must be unique and non-empty")
    if baseline_candidate_id not in candidate_ids:
        raise ValueError("baseline candidate is absent")
    round_by_world: dict[str, WorldEvaluationRound] = {}
    for round_ in rounds:
        if round_.world_id in round_by_world:
            raise ValueError("duplicate world round")
        round_by_world[round_.world_id] = round_
    required_flags = tuple(
        round_.required_for_profile_agreement for round_ in rounds
    )
    if any(required_flags) and not all(required_flags):
        raise ValueError(
            "profile-agreement metadata must cover every scheduled round"
        )
    has_profile_result = any(
        result.opponent_dependency == OpponentDependencyClass.PROFILE
        or result.milestone_opponent_dependency
        == OpponentDependencyClass.PROFILE
        for round_ in rounds
        for result in round_.results
    )
    if has_profile_result and (
        not rounds or not all(required_flags)
    ):
        raise ValueError(
            "profile-dependent results require complete stratum metadata"
        )
    sample_mass = sum(float(round_.sample_weight) for round_ in rounds)
    represented_mass = sum(float(round_.represented_mass) for round_ in rounds)
    completed_mass = sum(
        float(round_.represented_mass) for round_ in rounds if round_.complete
    )
    for value, label in (
        (sample_mass, "aggregate sample mass"),
        (represented_mass, "aggregate represented mass"),
        (completed_mass, "aggregate completed mass"),
    ):
        _validate_mass(value, label)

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
            if not math.isclose(
                float(result.sample_weight),
                float(round_.sample_weight),
                rel_tol=0.0,
                abs_tol=1e-12,
            ):
                raise ValueError("result sample weight differs from its round")
            if (
                float(result.represented_mass)
                > float(round_.represented_mass) + 1e-12
            ):
                raise ValueError(
                    "result represented mass exceeds its round"
                )
            if (
                float(result.validation_mass)
                > float(round_.validation_mass) + 1e-12
            ):
                raise ValueError(
                    "result validation mass exceeds its round"
                )
            if result.candidate_id not in candidate_ids:
                continue
            by_candidate[result.candidate_id].append(result)
            by_world_candidate[
                (result.world_id, result.candidate_id)
            ] = result
        if seen != set(candidate_ids):
            raise ValueError(
                "a complete world round must cover every candidate exactly once"
            )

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
        weights = tuple(float(result.sample_weight) for result in valid)
        validated_mass = sum(
            float(result.validation_mass) for result in valid
        )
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
            min(
                float(candidate.sample_weight),
                float(baseline.sample_weight),
            )
            for candidate, baseline in zip(
                paired_candidate,
                paired_baseline,
                strict=True,
            )
        )
        paired_masses = tuple(
            min(
                float(candidate.validation_mass),
                float(baseline.validation_mass),
                float(round_by_world[candidate.world_id].validation_mass),
            )
            for candidate, baseline in zip(
                paired_candidate,
                paired_baseline,
                strict=True,
            )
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
        paired_results = tuple(
            zip(paired_candidate, paired_baseline, strict=True)
        )
        (
            paired_chance_status,
            paired_chance_coverage,
            paired_chance_methods,
            paired_chance_sample_count,
            paired_chance_uncertainty,
        ) = _summarize_paired_chance(paired_results)
        paired_dependency_class = _summarize_paired_dependency(
            paired_results
        )
        paired_milestone_dependency_class = (
            _summarize_paired_milestone_dependency(paired_results)
        )
        paired_milestone_certificate = bool(paired_results) and all(
            candidate.milestone_certificate
            and baseline.milestone_certificate
            for candidate, baseline in paired_results
        )
        paired_candidate_milestones = tuple(
            candidate.deterministic_milestones
            for candidate, _baseline in paired_results
        )
        paired_baseline_milestones = tuple(
            baseline.deterministic_milestones
            for _candidate, baseline in paired_results
        )
        paired_milestone_relations = tuple(
            _paired_milestone_relation(candidate, baseline)
            for candidate, baseline in paired_results
        )
        paired_evidence_class = _summarize_evidence_class(
            paired_results,
            paired_dependency_class,
        )
        (
            required_strata,
            completed_required_strata,
            paired_required_strata,
            missing_required_strata,
            losing_required_strata,
            milestone_losing_required_strata,
            profile_schedule_consistent,
            profile_schedule_group,
            pairing_schedule_ids,
        ) = _required_stratum_evidence(
            rounds,
            paired_results=paired_results,
        )
        agreement_mass = (
            sum(paired_masses)
            if candidate_id == baseline_candidate_id
            else sum(
                mass
                for (candidate, baseline), mass in zip(
                    paired_results,
                    paired_masses,
                    strict=True,
                )
                if _candidate_supported_in_pair(candidate, baseline)
            )
        )
        paired_root_rank_deltas = tuple(
            line_outcome_rank(candidate_outcome)
            - line_outcome_rank(baseline_outcome)
            for candidate, baseline in zip(
                paired_candidate,
                paired_baseline,
                strict=True,
            )
            if (candidate_outcome := _root_outcome(candidate)) is not None
            and (baseline_outcome := _root_outcome(baseline)) is not None
        )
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
                intended_worlds=len(rounds),
                completed_worlds=len(valid),
                failed_worlds=len(results) - len(valid),
                sample_mass=sample_mass,
                represented_mass=represented_mass,
                completed_mass=completed_mass,
                validated_mass=validated_mass,
                paired_validated_mass=sum(paired_masses),
                agreement_mass=agreement_mass,
                paired_worlds=len(deltas),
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
                paired_root_outcome=_consensus_root_outcome(
                    tuple(paired_candidate)
                ),
                paired_baseline_root_outcome=_consensus_root_outcome(
                    tuple(paired_baseline)
                ),
                paired_root_rank_deltas=paired_root_rank_deltas,
                paired_chance_status=paired_chance_status,
                paired_chance_coverage=paired_chance_coverage,
                paired_chance_methods=paired_chance_methods,
                paired_chance_sample_count=paired_chance_sample_count,
                paired_chance_uncertainty=paired_chance_uncertainty,
                paired_dependency_class=paired_dependency_class,
                paired_evidence_class=paired_evidence_class,
                required_strata=required_strata,
                completed_required_strata=completed_required_strata,
                paired_required_strata=paired_required_strata,
                missing_required_strata=missing_required_strata,
                losing_required_strata=losing_required_strata,
                profile_schedule_consistent=profile_schedule_consistent,
                profile_schedule_group=profile_schedule_group,
                pairing_schedule_ids=pairing_schedule_ids,
                paired_visible_tactical_proof=(
                    bool(paired_results)
                    and all(
                        candidate.visible_tactical_proof
                        and baseline.public_outcome_certificate
                        for candidate, baseline in paired_results
                    )
                ),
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
                paired_candidate_milestones=(
                    paired_candidate_milestones
                ),
                paired_baseline_milestones=(
                    paired_baseline_milestones
                ),
                paired_milestone_relations=(
                    paired_milestone_relations
                ),
                paired_milestone_dependency_class=(
                    paired_milestone_dependency_class
                ),
                paired_milestone_certificate=(
                    paired_milestone_certificate
                ),
                milestone_losing_required_strata=(
                    milestone_losing_required_strata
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
    estimate_ids = tuple(estimate.candidate_id for estimate in estimates)
    if len(estimate_ids) != len(set(estimate_ids)):
        raise ValueError("candidate estimates must have unique IDs")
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

    # Deterministic, root-visible categorical proof is independent of how
    # much opponent-list posterior can be exact-list validated.  One native
    # world may serve as simulator plumbing only when the engine has certified
    # hidden-zone independence for the winning action.  The exception is
    # intentionally limited to a terminal win, the maximal categorical class;
    # soft utility and baseline-world estimates never enter this path.
    isolated_tactical: list[CandidateEstimate] = []
    isolated_chance_rejections: set[str] = set()
    for estimate in estimates:
        if estimate.candidate_id == baseline_candidate_id:
            continue
        chance_rejection = _chance_rejection_reason(estimate)
        if chance_rejection is not None:
            isolated_chance_rejections.add(chance_rejection)
            continue
        if (
            estimate.paired_visible_tactical_proof
            and estimate.paired_worlds > 0
            and len(estimate.paired_root_rank_deltas)
            == estimate.paired_worlds
            and min(estimate.paired_root_rank_deltas) > 0
            and estimate.paired_root_outcome
            == LineOutcomeClass.PROVEN_TERMINAL_WIN
        ):
            isolated_tactical.append(estimate)
    if isolated_tactical:
        chosen = max(
            isolated_tactical,
            key=lambda estimate: (
                min(estimate.paired_root_rank_deltas),
                sum(estimate.paired_root_rank_deltas),
                estimate.candidate_id,
            ),
        )
        return OverrideDecision(
            status=OverrideStatus.OVERRIDE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=chosen.candidate_id,
            eligible_candidate_ids=tuple(
                sorted(
                    estimate.candidate_id
                    for estimate in isolated_tactical
                )
            ),
            reason_codes=(
                "visible_deterministic_tactical_proof_bypassed_coverage",
            ),
            estimates=estimates,
            basis=OverrideBasis.VISIBLE_TACTICAL_PROOF,
            evidence_class=SearchEvidenceClass.PUBLIC_DETERMINISTIC,
            gate_version=config.version,
        )
    if baseline.completed_worlds == 0:
        return OverrideDecision(
            status=OverrideStatus.INCONCLUSIVE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=baseline_candidate_id,
            eligible_candidate_ids=(),
            reason_codes=(
                "baseline_evaluation_absent",
            ),
            estimates=estimates,
            gate_version=config.version,
        )

    # Chance safety is checked before either categorical or utility ordering.
    # A hard outcome observed after one uncontrolled native draw is not a
    # proof.  Exhaustive chance coverage is representable in the contract but
    # is not emitted by the current runtime.
    tactical: list[CandidateEstimate] = []
    tactical_evidence: dict[str, SearchEvidenceClass] = {}
    chance_rejections: set[str] = set(isolated_chance_rejections)
    dependency_rejections: set[str] = set()
    for estimate in estimates:
        if estimate.candidate_id == baseline_candidate_id:
            continue
        chance_rejection = _chance_rejection_reason(estimate)
        if chance_rejection is not None:
            chance_rejections.add(chance_rejection)
            continue
        authorized_evidence, dependency_rejection = _dependency_authorization(
            estimate,
            config=config,
        )
        if dependency_rejection is not None:
            dependency_rejections.add(dependency_rejection)
            continue
        if (
            estimate.intended_worlds > 0
            and estimate.paired_worlds == estimate.intended_worlds
            and len(estimate.paired_root_rank_deltas)
            == estimate.intended_worlds
            and min(estimate.paired_root_rank_deltas) > 0
        ):
            tactical.append(estimate)
            assert authorized_evidence is not None
            tactical_evidence[estimate.candidate_id] = (
                SearchEvidenceClass.INTRINSICALLY_STOCHASTIC
                if estimate.paired_evidence_class
                == SearchEvidenceClass.INTRINSICALLY_STOCHASTIC
                else SearchEvidenceClass.EXACT_TERMINAL
                if estimate.paired_evidence_class
                == SearchEvidenceClass.EXACT_TERMINAL
                and authorized_evidence
                == SearchEvidenceClass.PUBLIC_DETERMINISTIC
                else authorized_evidence
            )
    if tactical:
        chosen = max(
            tactical,
            key=lambda estimate: (
                min(estimate.paired_root_rank_deltas),
                sum(estimate.paired_root_rank_deltas),
                estimate.agreement_mass,
                estimate.worst_case
                if estimate.worst_case is not None
                else -math.inf,
                estimate.weighted_mean
                if estimate.weighted_mean is not None
                else -math.inf,
                estimate.candidate_id,
            ),
        )
        return OverrideDecision(
            status=OverrideStatus.OVERRIDE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=chosen.candidate_id,
            eligible_candidate_ids=tuple(
                sorted(estimate.candidate_id for estimate in tactical)
            ),
            reason_codes=("exact_root_outcome_outranks_baseline",),
            estimates=estimates,
            basis=OverrideBasis.PAIRED_CATEGORICAL,
            evidence_class=tactical_evidence[chosen.candidate_id],
            gate_version=config.version,
        )

    # Deterministic milestone facts are a separate proof layer between exact
    # categorical outcomes and calibrated scalar utility.  A candidate wins
    # this layer only when every intended paired world is equal-or-better on
    # the certifiable Pareto axes and at least one world is strictly better.
    # Phase 6 deliberately requires a no-chance line: an exhaustively covered
    # chance distribution is not represented by one post-chance vector.
    milestone_candidates: list[CandidateEstimate] = []
    milestone_evidence: dict[str, SearchEvidenceClass] = {}
    milestone_rejections: set[str] = set()
    for estimate in estimates:
        if estimate.candidate_id == baseline_candidate_id:
            continue
        if estimate.paired_chance_status != ChanceStatus.DETERMINISTIC:
            if (
                estimate.paired_milestone_certificate
                or estimate.paired_candidate_milestones
                or estimate.paired_baseline_milestones
            ):
                milestone_rejections.add(
                    "milestone_requires_deterministic_no_chance_line"
                )
            continue
        authorized_evidence, dependency_rejection = (
            _milestone_dependency_authorization(
                estimate,
                config=config,
            )
        )
        if dependency_rejection is not None:
            if (
                estimate.paired_milestone_certificate
                or estimate.paired_candidate_milestones
                or estimate.paired_baseline_milestones
            ):
                milestone_rejections.add(dependency_rejection)
            continue
        relations = estimate.paired_milestone_relations
        if (
            estimate.paired_worlds <= 0
            or len(relations) != estimate.paired_worlds
        ):
            milestone_rejections.add("paired_milestone_worlds_incomplete")
            continue
        if any(
            relation
            not in {
                MilestoneDominance.FIRST_DOMINATES,
                MilestoneDominance.EQUIVALENT,
            }
            for relation in relations
        ):
            milestone_rejections.add("paired_milestone_not_nondominated")
            continue
        if MilestoneDominance.FIRST_DOMINATES not in relations:
            milestone_rejections.add("paired_milestone_no_strict_gain")
            continue
        milestone_candidates.append(estimate)
        assert authorized_evidence is not None
        milestone_evidence[estimate.candidate_id] = authorized_evidence
    if milestone_candidates:
        chosen = max(
            milestone_candidates,
            key=lambda estimate: (
                estimate.paired_milestone_relations.count(
                    MilestoneDominance.FIRST_DOMINATES
                ),
                estimate.candidate_id,
            ),
        )
        return OverrideDecision(
            status=OverrideStatus.OVERRIDE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=chosen.candidate_id,
            eligible_candidate_ids=tuple(
                sorted(
                    estimate.candidate_id
                    for estimate in milestone_candidates
                )
            ),
            reason_codes=(
                "paired_deterministic_milestones_dominate_baseline",
            ),
            estimates=estimates,
            basis=OverrideBasis.PAIRED_MILESTONE,
            evidence_class=milestone_evidence[chosen.candidate_id],
            gate_version=config.version,
        )

    # The current scalar utility path remains exact-list calibrated.  Profile
    # strata can support a categorical comparison above, but represented mass
    # is not silently promoted into exact validation for soft utility.
    if baseline.validated_mass < config.minimum_paired_validated_mass:
        return OverrideDecision(
            status=OverrideStatus.INCONCLUSIVE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=baseline_candidate_id,
            eligible_candidate_ids=(),
            reason_codes=("baseline_validated_mass_insufficient",),
            estimates=estimates,
            gate_version=config.version,
        )

    # Effective sample size is a utility-estimation requirement, not a
    # categorical-proof requirement.  A single deterministic world may cover
    # all directly validated mass, while a soft mean from one dominant sample
    # remains inconclusive.
    if (
        baseline.paired_effective_sample_size
        < config.minimum_paired_effective_sample_size
    ):
        return OverrideDecision(
            status=OverrideStatus.INCONCLUSIVE,
            baseline_candidate_id=baseline_candidate_id,
            chosen_candidate_id=baseline_candidate_id,
            eligible_candidate_ids=(),
            reason_codes=("baseline_paired_ess_insufficient_for_utility",),
            estimates=estimates,
            gate_version=config.version,
        )

    eligible: list[CandidateEstimate] = []
    rejected_reasons: set[str] = set(
        chance_rejections | dependency_rejections | milestone_rejections
    )
    for estimate in estimates:
        if estimate.candidate_id == baseline_candidate_id:
            continue
        chance_rejection = _chance_rejection_reason(estimate)
        if chance_rejection is not None:
            rejected_reasons.add(chance_rejection)
            continue
        dependency_rejection = _dependency_rejection_reason(
            estimate,
            config=config,
        )
        if dependency_rejection is not None:
            rejected_reasons.add(dependency_rejection)
            continue
        paired = estimate.paired_delta
        if (
            paired is None
            or estimate.paired_validated_mass
            < config.minimum_paired_validated_mass
        ):
            rejected_reasons.add("paired_coverage_insufficient")
            continue
        if (
            estimate.paired_root_rank_deltas
            and min(estimate.paired_root_rank_deltas) < 0
        ):
            rejected_reasons.add("exact_root_outcome_below_baseline")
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
            estimate.agreement_mass,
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
        basis=OverrideBasis.PAIRED_UTILITY,
        evidence_class=SearchEvidenceClass.EXACT_LIST_DEPENDENT,
        gate_version=config.version,
    )


__all__ = [
    "AGGREGATION_VERSION",
    "OVERRIDE_GATE_VERSION",
    "CandidateEstimate",
    "CandidateWorldResult",
    "ChanceEvidenceMethod",
    "ChanceStatus",
    "OpponentDependencyClass",
    "OverrideDecision",
    "OverrideBasis",
    "OverrideGateConfig",
    "OverrideStatus",
    "PairedDeltaEstimate",
    "SearchEvidenceClass",
    "WorldEvaluationRound",
    "aggregate_candidate_estimates",
    "choose_override",
    "effective_sample_size",
    "weighted_quantile",
]
