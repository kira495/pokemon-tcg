"""Stable serializable evidence for one searched decision."""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import asdict, dataclass, field, fields, replace
from enum import Enum
from typing import Any

from ..effects.ir import canonical_json
from ..heuristics.evaluator import (
    DeterministicMilestoneVector,
    DeterministicTerminalClass,
    LineOutcomeClass,
    MilestoneDominance,
    compare_deterministic_milestones,
)
from ..heuristics.transitions import (
    BoundStrategicTransition,
    TargetBindingStatus,
)
from .aggregate import (
    ChanceEvidenceMethod,
    ChanceStatus,
    OpponentDependencyClass,
    OverrideBasis,
    SearchEvidenceClass,
)
from .chance import (
    STOCHASTIC_MILESTONE_VERSION,
    hidden_draw_comparison_scope_id,
)


SEARCH_TRACE_VERSION = "search-trace.v13"
_LEGACY_SEARCH_TRACE_VERSIONS = frozenset(
    {
        "search-trace.v6",
        "search-trace.v7",
        "search-trace.v8",
        "search-trace.v9",
        "search-trace.v10",
        "search-trace.v11",
        "search-trace.v12",
    }
)
_CANDIDATE_EVIDENCE_TRACE_VERSIONS = frozenset(
    {
        "search-trace.v7",
        "search-trace.v8",
        "search-trace.v9",
        "search-trace.v10",
        "search-trace.v11",
        "search-trace.v12",
        SEARCH_TRACE_VERSION,
    }
)
_TYPED_OVERRIDE_TRACE_VERSIONS = frozenset(
    {
        "search-trace.v8",
        "search-trace.v9",
        "search-trace.v10",
        "search-trace.v11",
        "search-trace.v12",
        SEARCH_TRACE_VERSION,
    }
)
_MILESTONE_TRACE_VERSIONS = frozenset(
    {"search-trace.v9", "search-trace.v10", "search-trace.v11", "search-trace.v12", SEARCH_TRACE_VERSION}
)
_MILESTONE_EVENT_FINGERPRINT_TRACE_VERSIONS = frozenset(
    {"search-trace.v10", "search-trace.v11", "search-trace.v12", SEARCH_TRACE_VERSION}
)
_CANDIDATE_CHANCE_TRACE_VERSIONS = frozenset(
    {"search-trace.v10", "search-trace.v11", "search-trace.v12", SEARCH_TRACE_VERSION}
)
_TRANSITION_TRACE_VERSIONS = frozenset({"search-trace.v11", "search-trace.v12", SEARCH_TRACE_VERSION})
_JOINT_PLAN_TRACE_VERSIONS = frozenset({"search-trace.v12", SEARCH_TRACE_VERSION})


def _validate_optional_mass(value: float | None, label: str) -> None:
    if value is None:
        return
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
        or not -1e-12 <= float(value) <= 1.0 + 1e-12
    ):
        raise ValueError(f"{label} must lie in [0, 1] when available")


class SearchOutcome(str, Enum):
    HEURISTIC_RETAINED = "heuristic_retained_after_search"
    SEARCH_OVERRIDE = "search_override"
    ORACLE_FORCED = "oracle_forced"
    SEARCH_SKIPPED = "search_skipped_by_gate"
    SEARCH_TIMEOUT = "search_timeout"
    SEARCH_ABORTED = "search_aborted_by_fault"
    FALLBACK = "fallback_after_policy_or_search_failure"


class SearchDisposition(str, Enum):
    """Closed vocabulary for structured stage outcomes."""

    ADMIT = "admit"
    REJECT = "reject"
    EXCLUDE = "exclude"
    NOT_EVALUATED = "not_evaluated"
    PROTECTED_NOT_EVALUATED = "protected_not_evaluated"
    RETAIN_MANDATORY = "retain_mandatory"
    RETAIN_ROLE_REPRESENTATIVE = "retain_role_representative"
    RETAIN_RANKED_FILL = "retain_ranked_fill"
    DOWNGRADE = "downgrade"
    RECORD = "record"
    NOT_RUN = "not_run"
    RETAIN_BASELINE = "retain_baseline"
    OVERRIDE = "override"
    INCONCLUSIVE = "inconclusive"


@dataclass(frozen=True, kw_only=True)
class FallbackTraceRecord:
    """Minimal serializable evidence for a fallback decision.

    Produced when the policy/search pipeline fails before a full
    :class:`SearchTrace` can exist, so the doc-mandated seventh outcome
    kind (``fallback_after_policy_or_search_failure``) still leaves a
    machine-readable record instead of only free-form diagnostics.
    """

    root_observation_fingerprint: str
    fallback_reason: tuple[str, ...]
    error_type: str
    error: str
    outcome: SearchOutcome = SearchOutcome.FALLBACK
    trace_version: str = SEARCH_TRACE_VERSION

    def __post_init__(self) -> None:
        if self.outcome != SearchOutcome.FALLBACK:
            raise ValueError(
                "a fallback trace record must carry the FALLBACK outcome"
            )

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["outcome"] = self.outcome.value
        return payload


@dataclass(frozen=True, kw_only=True)
class BudgetConfig:
    wall_time_seconds: float
    native_step_limit: int
    world_limit: int
    candidate_limit: int
    prompt_depth_limit: int


@dataclass(frozen=True, kw_only=True)
class BudgetUsage:
    wall_time_seconds: float
    native_steps: int
    worlds_started: int
    worlds_completed: int
    candidates_started: int
    candidates_completed: int
    peak_live_nodes: int
    prompt_depth: int
    resolution_segments: int
    strategic_boundaries: int


@dataclass(frozen=True, kw_only=True)
class TransitionTraceSummary:
    """Authenticated, compact, non-executable transition evidence."""

    transition_id: str
    template_ids: tuple[str, ...]
    binding_authorities: tuple[str, ...]
    target_status: str
    exact_targets: tuple[str, ...]
    deferred_target_specs: tuple[str, ...]
    consumed_windows: tuple[str, ...]
    closed_windows: tuple[str, ...]
    earliest_time: str
    latest_time: str
    outcome_nature: str
    unresolved_fields: tuple[str, ...]

    @classmethod
    def unresolved(cls) -> TransitionTraceSummary:
        return cls(
            transition_id="",
            template_ids=(),
            binding_authorities=(),
            target_status="unresolved",
            exact_targets=(),
            deferred_target_specs=(),
            consumed_windows=(),
            closed_windows=(),
            earliest_time="unknown",
            latest_time="unknown",
            outcome_nature="unknown",
            unresolved_fields=("transition_evidence",),
        )

    @classmethod
    def from_transition(
        cls,
        transition: BoundStrategicTransition,
    ) -> TransitionTraceSummary:
        target = transition.target
        unresolved = set(transition.unresolved_fields)
        if target.status not in {
            TargetBindingStatus.EXACT,
            TargetBindingStatus.DEFERRED_TO_DEPENDENT_PROMPT,
            TargetBindingStatus.NOT_APPLICABLE,
        }:
            unresolved.add("exact_target")
        return cls(
            transition_id=transition.transition_id,
            template_ids=transition.template_ids,
            binding_authorities=tuple(
                authority.value for authority in transition.authorities
            ),
            target_status=target.status.value,
            exact_targets=tuple(
                reference.stable_id for reference in target.exact_entities
            ),
            deferred_target_specs=tuple(
                canonical_json(specification)
                for specification in target.specifications
            ),
            consumed_windows=tuple(
                window.value
                for window in transition.window_footprint.consumed
            ),
            closed_windows=tuple(
                window.value for window in transition.window_footprint.closed
            ),
            earliest_time=transition.timing.earliest.value,
            latest_time=transition.timing.latest.value,
            outcome_nature=transition.outcome.nature.value,
            unresolved_fields=tuple(sorted(unresolved)),
        )


@dataclass(frozen=True, kw_only=True)
class CandidateTrace:
    candidate_id: str
    selected_indices: tuple[int, ...]
    role_tags: tuple[str, ...]
    heuristic_score: float
    heuristic_confidence: float
    unknown_semantics: bool
    reason_codes: tuple[str, ...]
    transition: TransitionTraceSummary = field(
        default_factory=TransitionTraceSummary.unresolved
    )
    joint_plan_graph_fingerprint: str = ""
    joint_plan_routes_lost: tuple[str, ...] = ()
    joint_plan_plans_disabled: tuple[str, ...] = ()
    joint_plan_opportunity_cost_count: int = 0
    joint_plan_conflict_count: int = 0
    joint_plan_resource_slack_delta: int | None = None
    joint_plan_deadline_slack_delta: int | None = None
    joint_plan_categorical: bool = False

    def __post_init__(self) -> None:
        if not isinstance(self.joint_plan_graph_fingerprint, str):
            raise ValueError("joint plan graph fingerprint must be a string")
        for name in (
            "joint_plan_routes_lost",
            "joint_plan_plans_disabled",
        ):
            value = getattr(self, name)
            if isinstance(value, (str, bytes)) or any(
                not isinstance(item, str) or not item.strip()
                for item in value
            ):
                raise ValueError(f"{name} must contain named IDs")
        for name in (
            "joint_plan_opportunity_cost_count",
            "joint_plan_conflict_count",
        ):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ValueError(f"{name} must be a non-negative integer")
        for name in (
            "joint_plan_resource_slack_delta",
            "joint_plan_deadline_slack_delta",
        ):
            value = getattr(self, name)
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int)
            ):
                raise ValueError(f"{name} must be an integer when available")
        if type(self.joint_plan_categorical) is not bool:
            raise ValueError("joint plan categorical flag must be boolean")
        object.__setattr__(
            self,
            "joint_plan_routes_lost",
            tuple(sorted(set(self.joint_plan_routes_lost))),
        )
        object.__setattr__(
            self,
            "joint_plan_plans_disabled",
            tuple(sorted(set(self.joint_plan_plans_disabled))),
        )


@dataclass(frozen=True, kw_only=True)
class CandidateDropTrace:
    """One complete baseline-retention exclusion record."""

    candidate_id: str
    selected_indices: tuple[int, ...]
    reason: str
    role_tags: tuple[str, ...]
    unknown_semantics: bool


@dataclass(frozen=True, kw_only=True)
class CandidateRetentionTrace:
    """Lossless serializable form of ``CandidateRetentionReport``."""

    input_count: int
    retained_candidate_ids: tuple[str, ...]
    protected_candidate_ids: tuple[str, ...]
    covered_roles: tuple[str, ...]
    dropped: tuple[CandidateDropTrace, ...]
    requested_limit: int
    effective_count: int

    def __post_init__(self) -> None:
        if self.input_count < 0 or self.effective_count < 0:
            raise ValueError("candidate retention counts must be non-negative")
        if self.requested_limit < 1:
            raise ValueError("candidate retention limit must be positive")
        if self.effective_count != len(self.retained_candidate_ids):
            raise ValueError(
                "candidate retention effective count disagrees with IDs"
            )
        if self.input_count != self.effective_count + len(self.dropped):
            raise ValueError(
                "candidate retention input count is not fully accounted for"
            )
        retained = set(self.retained_candidate_ids)
        protected = set(self.protected_candidate_ids)
        dropped = {item.candidate_id for item in self.dropped}
        if len(retained) != len(self.retained_candidate_ids):
            raise ValueError("candidate retention IDs must be unique")
        if len(protected) != len(self.protected_candidate_ids):
            raise ValueError("protected candidate IDs must be unique")
        if len(dropped) != len(self.dropped):
            raise ValueError("dropped candidate IDs must be unique")
        if retained & dropped:
            raise ValueError("retained and dropped candidate IDs overlap")


@dataclass(frozen=True, kw_only=True)
class CandidateSelectionStageTrace:
    """Typed evidence for the search engine's bounded candidate subset.

    Candidate IDs are emitted in deterministic policy-rank order, except the
    input identity set which is sorted.  ``protected_candidate_ids`` contains
    the heuristic baseline, emergency fallback, and every candidate protected
    by baseline retention.  ``mandatory_candidate_ids`` is the retained first
    tier, and is empty when protected overflow fails closed and evaluates none.
    """

    candidate_limit: int
    input_candidate_ids: tuple[str, ...]
    protected_candidate_ids: tuple[str, ...]
    mandatory_candidate_ids: tuple[str, ...]
    role_representative_candidate_ids: tuple[str, ...]
    ranked_fill_candidate_ids: tuple[str, ...]
    selected_candidate_ids: tuple[str, ...]
    dropped_candidate_ids: tuple[str, ...]
    overflow: bool
    retention_report: CandidateRetentionTrace
    reason_codes: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.candidate_limit < 1:
            raise ValueError("search candidate limit must be positive")
        names = (
            "input_candidate_ids",
            "protected_candidate_ids",
            "mandatory_candidate_ids",
            "role_representative_candidate_ids",
            "ranked_fill_candidate_ids",
            "selected_candidate_ids",
            "dropped_candidate_ids",
        )
        for name in names:
            values = getattr(self, name)
            if len(set(values)) != len(values):
                raise ValueError(f"{name} must contain unique IDs")
        inputs = set(self.input_candidate_ids)
        protected = set(self.protected_candidate_ids)
        mandatory = set(self.mandatory_candidate_ids)
        role_representatives = set(self.role_representative_candidate_ids)
        ranked_fill = set(self.ranked_fill_candidate_ids)
        selected = set(self.selected_candidate_ids)
        dropped = set(self.dropped_candidate_ids)
        if not protected.issubset(inputs):
            raise ValueError("protected candidates must be search inputs")
        if not mandatory.issubset(protected):
            raise ValueError("mandatory retained candidates must be protected")
        if not (role_representatives | ranked_fill | selected | dropped).issubset(
            inputs
        ):
            raise ValueError("candidate-selection trace references unknown IDs")
        if selected & dropped or selected | dropped != inputs:
            raise ValueError(
                "selected and dropped candidates must partition the inputs"
            )
        if self.overflow:
            if selected:
                raise ValueError("candidate overflow must evaluate no candidates")
            if len(protected) <= self.candidate_limit:
                raise ValueError(
                    "candidate overflow requires mandatory count above budget"
                )
            if self.reason_codes != (
                "protected_candidate_set_exceeds_budget",
            ):
                raise ValueError("candidate overflow requires its stable reason")
        else:
            if mandatory != protected:
                raise ValueError(
                    "successful selection must retain every protected candidate"
                )
            if len(selected) > self.candidate_limit:
                raise ValueError("bounded candidate selection exceeds its limit")
            if self.reason_codes:
                raise ValueError(
                    "successful candidate selection must not report failure"
                )
        tiers = (mandatory, role_representatives, ranked_fill)
        if any(
            first & second
            for index, first in enumerate(tiers)
            for second in tiers[index + 1 :]
        ):
            raise ValueError("candidate selection tiers must be disjoint")
        if set().union(*tiers) != selected:
            raise ValueError(
                "candidate selection tiers must exactly partition selections"
            )
        report = self.retention_report
        if report.input_count != len(inputs):
            raise ValueError("engine retention report input count disagrees")
        if set(report.retained_candidate_ids) != selected:
            raise ValueError("engine retention report retained IDs disagree")
        if set(report.protected_candidate_ids) != protected:
            raise ValueError("engine retention report protected IDs disagree")
        if {drop.candidate_id for drop in report.dropped} != dropped:
            raise ValueError("engine retention report dropped IDs disagree")
        if report.requested_limit != self.candidate_limit:
            raise ValueError("engine retention limit disagrees with stage")


@dataclass(frozen=True, kw_only=True)
class SampledWorldSummary:
    world_id: str
    posterior_weight: float
    opponent_deck_fingerprint: str
    zone_lengths: tuple[tuple[str, int | None], ...]
    evidence_fingerprint: str
    sampler_version: str
    evaluation_schedule_group: str
    diagnostics: tuple[str, ...] = ()
    # ``posterior_weight`` is retained as the serialized compatibility alias
    # for sample weight.  A world may represent less posterior mass than its
    # normalized estimator weight.
    sample_weight: float | None = None
    represented_mass: float | None = None
    validation_mass: float | None = None

    def __post_init__(self) -> None:
        if not self.world_id or not self.evaluation_schedule_group:
            raise ValueError("sampled worlds require world and schedule IDs")
        sample_weight = (
            self.posterior_weight
            if self.sample_weight is None
            else self.sample_weight
        )
        # Trace schemas fail closed: an old producer that supplied only a
        # quadrature weight did not thereby certify posterior representation
        # or validation.
        represented_mass = (
            0.0 if self.represented_mass is None else self.represented_mass
        )
        validation_mass = (
            0.0 if self.validation_mass is None else self.validation_mass
        )
        _validate_optional_mass(sample_weight, "world sample weight")
        _validate_optional_mass(represented_mass, "world represented mass")
        _validate_optional_mass(validation_mass, "world validation mass")
        if abs(sample_weight - self.posterior_weight) > 1e-12:
            raise ValueError(
                "legacy posterior_weight must equal explicit sample_weight"
            )
        if validation_mass > represented_mass + 1e-12:
            raise ValueError("world validation mass exceeds represented mass")
        object.__setattr__(self, "sample_weight", sample_weight)
        object.__setattr__(self, "represented_mass", represented_mass)
        object.__setattr__(self, "validation_mass", validation_mass)


@dataclass(frozen=True, kw_only=True)
class NativeFailureTrace:
    category: str
    world_id: str | None
    candidate_id: str | None
    native_code: int | None
    diagnostic: str


@dataclass(frozen=True, kw_only=True)
class SearchReasonTrace:
    """Typed reason attached to one search stage and disposition."""

    stage: str
    code: str
    disposition: SearchDisposition
    candidate_id: str | None = None
    world_id: str | None = None
    evidence: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if not self.stage or not self.code:
            raise ValueError("structured search reasons require named fields")
        object.__setattr__(
            self,
            "disposition",
            SearchDisposition(self.disposition),
        )
        object.__setattr__(self, "evidence", tuple(sorted(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class CandidateChanceTrace:
    """Candidate-local analytic evidence; never native-leaf evidence.

    ``RECORD`` means the pipeline built a validated exact certificate.
    ``NOT_EVALUATED`` records a fail-closed proof gap without excluding the
    legal candidate from ordinary bounded search.
    """

    candidate_id: str
    disposition: SearchDisposition
    reason_codes: tuple[str, ...]
    comparison_scope_id: str | None = None
    plan_id: str | None = None
    requirement_ids: tuple[str, ...] = ()
    deadline: str | None = None
    draws: int | None = None
    attack_continuity_probability: float | None = None
    method: str | None = None
    stochastic_version: str | None = None
    strategic_state_fingerprint: str | None = None
    belief_fingerprint: str | None = None
    population: int | None = None
    total_combination_weight: int | None = None
    achievement_state_count: int | None = None
    original_rank: int | None = None
    chance_rank: int | None = None

    def __post_init__(self) -> None:
        if type(self.candidate_id) is not str or not self.candidate_id.strip():
            raise ValueError("candidate chance trace requires a candidate ID")
        disposition = SearchDisposition(self.disposition)
        if disposition not in {
            SearchDisposition.RECORD,
            SearchDisposition.NOT_EVALUATED,
        }:
            raise ValueError(
                "candidate chance disposition must record or not evaluate"
            )
        if isinstance(self.reason_codes, (str, bytes)):
            raise ValueError("candidate chance trace reasons must be a sequence")
        reasons = tuple(dict.fromkeys(self.reason_codes))
        if not reasons or any(
            type(reason) is not str or not reason.strip() for reason in reasons
        ):
            raise ValueError("candidate chance trace requires named reasons")
        if isinstance(self.requirement_ids, (str, bytes)):
            raise ValueError(
                "candidate chance requirements must be a sequence"
            )
        requirement_ids = tuple(self.requirement_ids)
        if len(requirement_ids) != len(set(requirement_ids)) or any(
            type(value) is not str or not value.strip()
            for value in requirement_ids
        ):
            raise ValueError(
                "candidate chance requirements must be unique and named"
            )
        certificate_fields = (
            self.comparison_scope_id,
            self.plan_id,
            self.deadline,
            self.draws,
            self.attack_continuity_probability,
            self.method,
            self.stochastic_version,
            self.strategic_state_fingerprint,
            self.belief_fingerprint,
            self.population,
            self.total_combination_weight,
            self.achievement_state_count,
        )
        if disposition == SearchDisposition.RECORD:
            if any(value is None for value in certificate_fields) or not (
                requirement_ids
            ):
                raise ValueError(
                    "recorded candidate chance evidence is incomplete"
                )
            if any(
                type(value) is not str or not value.strip()
                for value in (
                    self.comparison_scope_id,
                    self.plan_id,
                    self.deadline,
                    self.method,
                    self.stochastic_version,
                    self.strategic_state_fingerprint,
                    self.belief_fingerprint,
                )
            ):
                raise ValueError(
                    "recorded candidate chance IDs must be nonempty strings"
                )
            if self.method != "analytic_exact":
                raise ValueError(
                    "candidate chance trace method must be analytic exact"
                )
            if self.stochastic_version != STOCHASTIC_MILESTONE_VERSION:
                raise ValueError(
                    "candidate chance trace stochastic version is unsupported"
                )
            assert self.draws is not None
            if (
                isinstance(self.draws, bool)
                or not isinstance(self.draws, int)
                or self.draws < 1
            ):
                raise ValueError(
                    "recorded candidate chance draws must be positive"
                )
            assert self.attack_continuity_probability is not None
            _validate_optional_mass(
                self.attack_continuity_probability,
                "candidate attack-continuity probability",
            )
            assert self.population is not None
            assert self.total_combination_weight is not None
            assert self.achievement_state_count is not None
            if any(
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 1
                for value in (
                    self.population,
                    self.total_combination_weight,
                    self.achievement_state_count,
                )
            ):
                raise ValueError(
                    "candidate chance analytic counts must be positive integers"
                )
            if self.draws > self.population or math.comb(
                self.population,
                self.draws,
            ) != self.total_combination_weight:
                raise ValueError(
                    "candidate chance combination weight does not conserve"
                )
            if self.achievement_state_count > self.total_combination_weight:
                raise ValueError(
                    "candidate chance achievement states exceed outcomes"
                )
            weighted_success = (
                float(self.attack_continuity_probability)
                * self.total_combination_weight
            )
            nearest_success = round(weighted_success)
            # The producer starts with an exact integer numerator but the
            # trace stores its probability as JSON float.  Permit only the
            # minimum scale-aware binary-float roundoff around that integer.
            tolerance = max(
                1e-12,
                2.0 * math.ulp(float(self.total_combination_weight)),
            )
            if (
                not 0 <= nearest_success <= self.total_combination_weight
                or not math.isclose(
                    weighted_success,
                    nearest_success,
                    rel_tol=0.0,
                    abs_tol=tolerance,
                )
            ):
                raise ValueError(
                    "candidate chance probability lacks an exact outcome "
                    "weight"
                )
        elif any(value is not None for value in certificate_fields) or (
            requirement_ids
        ):
            raise ValueError(
                "unevaluated candidate chance evidence cannot claim a certificate"
            )
        if (self.original_rank is None) != (self.chance_rank is None):
            raise ValueError("candidate chance ranks must be supplied together")
        for value in (self.original_rank, self.chance_rank):
            if value is not None and (
                isinstance(value, bool)
                or not isinstance(value, int)
                or value < 0
            ):
                raise ValueError(
                    "candidate chance ranks must be non-negative integers"
                )
        object.__setattr__(self, "disposition", disposition)
        object.__setattr__(self, "reason_codes", reasons)
        object.__setattr__(self, "requirement_ids", requirement_ids)


@dataclass(frozen=True, kw_only=True)
class CandidateChanceAnalysisTrace:
    """Diagnostic-only summary separate from rollout/override evidence."""

    candidates: tuple[CandidateChanceTrace, ...] = ()
    attempted_count: int = 0
    certificate_count: int = 0
    rejected_count: int = 0
    comparable_pair_count: int = 0
    dominance_pair_count: int = 0
    reordered_candidate_count: int = 0
    missing_certificate_barrier_count: int = 0
    scope_mismatch_barrier_count: int = 0
    native_leaf_evidence_authority: bool = False
    override_authority: bool = False
    reason_codes: tuple[str, ...] = (
        "candidate_chance_analysis_not_supplied",
        "candidate_chance_has_no_native_leaf_authority",
        "candidate_chance_has_no_override_authority",
    )

    def __post_init__(self) -> None:
        if isinstance(self.candidates, (str, bytes)):
            raise ValueError("candidate chance records must be a sequence")
        candidates = tuple(self.candidates)
        if any(not isinstance(item, CandidateChanceTrace) for item in candidates):
            raise ValueError(
                "candidate chance records must use CandidateChanceTrace"
            )
        candidate_ids = tuple(item.candidate_id for item in candidates)
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate chance trace IDs must be unique")
        count_fields = (
            self.attempted_count,
            self.certificate_count,
            self.rejected_count,
            self.comparable_pair_count,
            self.dominance_pair_count,
            self.reordered_candidate_count,
            self.missing_certificate_barrier_count,
            self.scope_mismatch_barrier_count,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in count_fields
        ):
            raise ValueError(
                "candidate chance analysis counts must be non-negative integers"
            )
        recorded = sum(
            item.disposition == SearchDisposition.RECORD
            for item in candidates
        )
        if self.certificate_count != recorded:
            raise ValueError("candidate chance certificate count disagrees")
        if self.attempted_count != len(candidates):
            raise ValueError("candidate chance attempted count disagrees")
        if self.rejected_count != self.attempted_count - recorded:
            raise ValueError("candidate chance rejected count disagrees")
        if self.dominance_pair_count > self.comparable_pair_count:
            raise ValueError(
                "candidate chance dominance count exceeds comparable pairs"
            )
        ranked = tuple(
            item for item in candidates if item.original_rank is not None
        )
        if ranked and len(ranked) != len(candidates):
            raise ValueError("candidate chance ranks must cover every candidate")
        if ranked:
            originals = tuple(item.original_rank for item in ranked)
            chance = tuple(item.chance_rank for item in ranked)
            if (
                set(originals) != set(range(len(ranked)))
                or set(chance) != set(range(len(ranked)))
            ):
                raise ValueError(
                    "candidate chance ranks must be complete permutations"
                )
            moved = sum(
                item.original_rank != item.chance_rank for item in ranked
            )
            if moved != self.reordered_candidate_count:
                raise ValueError(
                    "candidate chance reordered count disagrees with ranks"
                )
        elif self.reordered_candidate_count:
            raise ValueError("candidate chance reorder count requires ranks")
        if (
            type(self.native_leaf_evidence_authority) is not bool
            or type(self.override_authority) is not bool
            or self.native_leaf_evidence_authority
            or self.override_authority
        ):
            raise ValueError(
                "candidate chance analysis is diagnostics-only evidence"
            )
        if self.reordered_candidate_count != 0 or any(
            item.original_rank != item.chance_rank for item in ranked
        ):
            raise ValueError(
                "candidate chance analysis is diagnostics-only"
            )
        if isinstance(self.reason_codes, (str, bytes)):
            raise ValueError(
                "candidate chance analysis reasons must be a sequence"
            )
        reasons = tuple(dict.fromkeys(self.reason_codes))
        if not reasons or any(
            type(reason) is not str or not reason.strip() for reason in reasons
        ):
            raise ValueError("candidate chance analysis requires named reasons")
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(self, "reason_codes", reasons)


@dataclass(frozen=True, kw_only=True)
class LeafTrace:
    world_id: str
    candidate_id: str
    utility: float | None
    confidence: float
    terminal_result: str | None
    evaluator_version: str
    failure_code: str | None = None
    tactical_oracle_fact: str | None = None
    sample_weight: float = 0.0
    represented_mass: float = 0.0
    validation_mass: float = 0.0
    chance_status: ChanceStatus = ChanceStatus.UNKNOWN
    chance_coverage: float = 0.0
    chance_method: ChanceEvidenceMethod | None = None
    chance_sample_count: int = 0
    chance_uncertainty: float | None = None
    opponent_dependency: OpponentDependencyClass = (
        OpponentDependencyClass.UNRESOLVED
    )
    evidence_class: SearchEvidenceClass = SearchEvidenceClass.UNRESOLVED
    visible_tactical_proof: bool = False
    public_outcome_certificate: bool = False
    root_outcome_class: str | None = None
    deterministic_milestones: DeterministicMilestoneVector | None = None
    milestone_event_fingerprint: str | None = None
    milestone_opponent_dependency: OpponentDependencyClass = (
        OpponentDependencyClass.UNRESOLVED
    )
    milestone_certificate: bool = False

    def __post_init__(self) -> None:
        if not self.world_id or not self.candidate_id:
            raise ValueError("leaf trace IDs must be non-empty")
        if not isinstance(self.visible_tactical_proof, bool):
            raise ValueError("visible leaf proof must be boolean")
        if not isinstance(self.public_outcome_certificate, bool):
            raise ValueError("public leaf certificate must be boolean")
        if not isinstance(self.milestone_certificate, bool):
            raise ValueError("milestone leaf certificate must be boolean")
        for value, label in (
            (self.sample_weight, "leaf sample weight"),
            (self.represented_mass, "leaf represented mass"),
            (self.validation_mass, "leaf validation mass"),
            (self.chance_coverage, "leaf chance coverage"),
        ):
            _validate_optional_mass(value, label)
        if self.validation_mass > self.represented_mass + 1e-12:
            raise ValueError("leaf validation mass exceeds represented mass")
        status = ChanceStatus(self.chance_status)
        if status == ChanceStatus.NO_PAIRED_EVIDENCE:
            raise ValueError("leaf traces cannot carry no-paired chance status")
        object.__setattr__(self, "chance_status", status)
        method = (
            None
            if self.chance_method is None
            else ChanceEvidenceMethod(self.chance_method)
        )
        object.__setattr__(
            self,
            "chance_method",
            method,
        )
        dependency = OpponentDependencyClass(self.opponent_dependency)
        object.__setattr__(
            self,
            "opponent_dependency",
            dependency,
        )
        milestone_dependency = OpponentDependencyClass(
            self.milestone_opponent_dependency
        )
        object.__setattr__(
            self,
            "milestone_opponent_dependency",
            milestone_dependency,
        )
        evidence = SearchEvidenceClass(self.evidence_class)
        object.__setattr__(
            self,
            "evidence_class",
            evidence,
        )
        if (
            isinstance(self.chance_sample_count, bool)
            or not isinstance(self.chance_sample_count, int)
            or self.chance_sample_count < 0
        ):
            raise ValueError("leaf chance sample count must be non-negative")
        if self.chance_uncertainty is not None and (
            not math.isfinite(float(self.chance_uncertainty))
            or self.chance_uncertainty < 0.0
        ):
            raise ValueError("leaf chance uncertainty must be non-negative")
        if method is None:
            if self.chance_sample_count != 0 or self.chance_uncertainty is not None:
                raise ValueError("leaf chance diagnostics require a named method")
            if status == ChanceStatus.EXHAUSTIVELY_COVERED:
                raise ValueError("exhaustive leaf chance requires an exact method")
        elif method == ChanceEvidenceMethod.ANALYTIC_EXACT:
            if (
                status != ChanceStatus.EXHAUSTIVELY_COVERED
                or self.chance_sample_count != 0
                or self.chance_uncertainty not in {None, 0.0}
            ):
                raise ValueError("analytic leaf chance metadata is inconsistent")
        elif method == ChanceEvidenceMethod.ENUMERATED:
            if (
                status != ChanceStatus.EXHAUSTIVELY_COVERED
                or self.chance_sample_count < 1
                or self.chance_uncertainty not in {None, 0.0}
            ):
                raise ValueError("enumerated leaf chance metadata is inconsistent")
        elif (
            status != ChanceStatus.UNKNOWN
            or self.chance_sample_count < 2
            or self.chance_uncertainty is None
        ):
            raise ValueError("bounded leaf chance requires samples and uncertainty")
        if status == ChanceStatus.DETERMINISTIC and (
            method is not None
            or self.chance_sample_count != 0
            or self.chance_uncertainty is not None
        ):
            raise ValueError("deterministic leaf chance cannot claim method work")
        typed_root_outcome = (
            None
            if self.root_outcome_class is None
            else LineOutcomeClass(self.root_outcome_class)
        )
        inferred_root_outcome = {
            "win": LineOutcomeClass.PROVEN_TERMINAL_WIN,
            "draw": LineOutcomeClass.PROVEN_TERMINAL_DRAW,
            "loss": LineOutcomeClass.PROVEN_TERMINAL_LOSS,
        }.get(self.terminal_result) or {
            "immediate_legal_winning_line": (
                LineOutcomeClass.PROVEN_TERMINAL_WIN
            ),
            "complete_line_terminal_win": (
                LineOutcomeClass.PROVEN_TERMINAL_WIN
            ),
            "immediate_terminal_draw": (
                LineOutcomeClass.PROVEN_TERMINAL_DRAW
            ),
            "immediate_terminal_loss": (
                LineOutcomeClass.PROVEN_TERMINAL_LOSS
            ),
            "complete_line_terminal_loss": (
                LineOutcomeClass.PROVEN_TERMINAL_LOSS
            ),
            "root_successor_nonterminal": LineOutcomeClass.UNRESOLVED,
        }.get(self.tactical_oracle_fact)
        if (
            typed_root_outcome is not None
            and inferred_root_outcome is not None
            and typed_root_outcome != inferred_root_outcome
        ):
            raise ValueError("leaf root outcome contradicts categorical evidence")
        if self.public_outcome_certificate and (
            status != ChanceStatus.DETERMINISTIC
            or self.utility is None
            or self.failure_code is not None
            or (typed_root_outcome or inferred_root_outcome) is None
        ):
            raise ValueError(
                "public leaf certificate requires a valid deterministic "
                "categorical fact"
            )
        if (
            dependency == OpponentDependencyClass.PUBLIC
            and not self.visible_tactical_proof
        ):
            raise ValueError("public leaf dependency requires visible proof")
        if self.visible_tactical_proof and (
            status != ChanceStatus.DETERMINISTIC
            or dependency != OpponentDependencyClass.PUBLIC
            or not self.public_outcome_certificate
        ):
            raise ValueError("visible leaf proof lacks its public certificate")
        milestone = self.deterministic_milestones
        if milestone is not None and not isinstance(
            milestone,
            DeterministicMilestoneVector,
        ):
            raise ValueError("leaf milestone must use the typed vector")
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
                "leaf milestone event fingerprint must be a lowercase "
                "SHA-256 digest"
            )
        if milestone is None and event_fingerprint is not None:
            raise ValueError(
                "leaf milestone event fingerprint requires a typed milestone"
            )
        if milestone is not None:
            certified_outcome = typed_root_outcome or inferred_root_outcome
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
                    "leaf milestone terminal class contradicts terminal "
                    "outcome evidence"
                )
        if self.milestone_certificate:
            if (
                self.utility is None
                or self.failure_code is not None
                or milestone is None
                or milestone_dependency
                == OpponentDependencyClass.UNRESOLVED
                or not {
                    "root_safe_predecessor",
                    "root_safe_executed_successor",
                }.issubset(milestone.evidence)
            ):
                raise ValueError(
                    "leaf milestone certificate lacks root-safe typed evidence"
                )
        elif milestone_dependency != OpponentDependencyClass.UNRESOLVED:
            raise ValueError(
                "uncertified leaf milestone cannot claim dependency evidence"
            )
        if self.utility is None or self.failure_code is not None:
            if evidence != SearchEvidenceClass.UNRESOLVED:
                raise ValueError("failed leaf cannot claim resolved evidence")
        elif status in {
            ChanceStatus.UNCONTROLLED,
            ChanceStatus.EXHAUSTIVELY_COVERED,
        } and evidence != SearchEvidenceClass.INTRINSICALLY_STOCHASTIC:
            raise ValueError("stochastic leaf chance needs stochastic evidence")
        elif status == ChanceStatus.UNKNOWN and evidence not in {
            SearchEvidenceClass.UNRESOLVED,
            SearchEvidenceClass.INTRINSICALLY_STOCHASTIC,
        }:
            raise ValueError("unknown leaf chance cannot claim resolved evidence")
        elif status == ChanceStatus.DETERMINISTIC:
            dependency_evidence = {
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
            }[dependency]
            allowed = {dependency_evidence}
            if self.terminal_result in {"win", "draw", "loss"}:
                allowed = {SearchEvidenceClass.EXACT_TERMINAL}
            elif self.terminal_result is not None:
                allowed.add(SearchEvidenceClass.EXACT_TERMINAL)
            if evidence not in allowed:
                raise ValueError(
                    "leaf opponent dependency contradicts evidence class"
                )
        object.__setattr__(
            self,
            "root_outcome_class",
            None if typed_root_outcome is None else typed_root_outcome.value,
        )


@dataclass(frozen=True, kw_only=True)
class EstimateTrace:
    """Serializable aggregation evidence with non-overloaded mass names.

    ``paired_weight_covered`` is the legacy alias for
    ``paired_validated_mass`` and remains for downstream readers during the
    schema transition.  Optional ``None`` totals mean an older producer did
    not supply that distinct semantic quantity; they never mean zero.
    """

    candidate_id: str
    paired_worlds: int
    paired_weight_covered: float
    paired_effective_sample_size: float
    weighted_mean: float | None
    lower_quantile: float | None
    paired_delta_mean: float | None
    uncertainty_lower_bound: float | None
    paired_terminal_loss_rate: float | None
    paired_baseline_terminal_loss_rate: float | None
    paired_leaf_confidence: float
    sample_mass: float | None = None
    represented_mass: float | None = None
    completed_mass: float | None = None
    validated_mass: float | None = None
    paired_validated_mass: float | None = None
    agreement_mass: float | None = None
    paired_chance_status: ChanceStatus = ChanceStatus.UNKNOWN
    paired_chance_coverage: float = 0.0
    paired_chance_methods: tuple[ChanceEvidenceMethod, ...] = ()
    paired_chance_sample_count: int = 0
    paired_chance_uncertainty: float | None = None
    paired_dependency_class: OpponentDependencyClass = (
        OpponentDependencyClass.UNRESOLVED
    )
    paired_evidence_class: SearchEvidenceClass = (
        SearchEvidenceClass.UNRESOLVED
    )
    required_strata: tuple[str, ...] = ()
    completed_required_strata: tuple[str, ...] = ()
    paired_required_strata: tuple[str, ...] = ()
    missing_required_strata: tuple[str, ...] = ()
    losing_required_strata: tuple[str, ...] = ()
    profile_schedule_consistent: bool = False
    profile_schedule_group: str | None = None
    pairing_schedule_ids: tuple[str, ...] = ()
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
            raise ValueError("estimate trace candidate ID must be non-empty")
        if (
            isinstance(self.paired_worlds, bool)
            or not isinstance(self.paired_worlds, int)
            or self.paired_worlds < 0
        ):
            raise ValueError("trace paired worlds must be non-negative")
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
                "trace milestone vectors must align with paired worlds"
            )
        relations = tuple(
            MilestoneDominance(relation)
            for relation in self.paired_milestone_relations
        )
        if len(relations) not in {0, self.paired_worlds}:
            raise ValueError(
                "trace milestone relations must align with paired worlds"
            )
        object.__setattr__(self, "paired_milestone_relations", relations)
        for value, label in (
            (self.sample_mass, "trace sample mass"),
            (self.represented_mass, "trace represented mass"),
            (self.completed_mass, "trace completed mass"),
            (self.validated_mass, "trace validated mass"),
            (self.agreement_mass, "trace agreement mass"),
        ):
            _validate_optional_mass(value, label)
        _validate_optional_mass(
            self.paired_weight_covered,
            "legacy paired validated mass",
        )
        # The legacy field remains authoritative during the schema transition
        # so dataclasses.replace(..., paired_weight_covered=...) used by older
        # consumers also updates the semantic value.  New producers must emit
        # the same value under both names.
        paired_validated_mass = self.paired_weight_covered
        _validate_optional_mass(
            paired_validated_mass,
            "trace paired validated mass",
        )
        if (
            self.completed_mass is not None
            and self.represented_mass is not None
            and self.completed_mass > self.represented_mass + 1e-12
        ):
            raise ValueError("completed mass exceeds represented mass")
        if (
            self.validated_mass is not None
            and self.completed_mass is not None
            and self.validated_mass > self.completed_mass + 1e-12
        ):
            raise ValueError("validated mass exceeds completed mass")
        if (
            self.validated_mass is not None
            and paired_validated_mass > self.validated_mass + 1e-12
        ):
            raise ValueError("paired validated mass exceeds validated mass")
        if (
            self.agreement_mass is not None
            and self.agreement_mass > paired_validated_mass + 1e-12
        ):
            raise ValueError("agreement mass exceeds paired validated mass")
        status = ChanceStatus(self.paired_chance_status)
        _validate_optional_mass(
            self.paired_chance_coverage,
            "trace paired chance coverage",
        )
        if status in {
            ChanceStatus.DETERMINISTIC,
            ChanceStatus.EXHAUSTIVELY_COVERED,
        } and abs(self.paired_chance_coverage - 1.0) > 1e-12:
            raise ValueError(
                "controlled trace chance status requires coverage 1"
            )
        if status in {
            ChanceStatus.UNKNOWN,
            ChanceStatus.UNCONTROLLED,
        } and abs(self.paired_chance_coverage - 1.0) <= 1e-12:
            raise ValueError(
                "unsafe trace chance status cannot claim full coverage"
            )
        object.__setattr__(
            self,
            "paired_validated_mass",
            paired_validated_mass,
        )
        object.__setattr__(self, "paired_chance_status", status)
        methods = tuple(
            ChanceEvidenceMethod(method)
            for method in self.paired_chance_methods
        )
        object.__setattr__(
            self,
            "paired_chance_methods",
            methods,
        )
        if len(methods) != len(set(methods)):
            raise ValueError("trace paired chance methods must be unique")
        if (
            isinstance(self.paired_chance_sample_count, bool)
            or not isinstance(self.paired_chance_sample_count, int)
            or self.paired_chance_sample_count < 0
        ):
            raise ValueError("trace paired chance sample count must be non-negative")
        if self.paired_chance_uncertainty is not None and (
            not math.isfinite(float(self.paired_chance_uncertainty))
            or self.paired_chance_uncertainty < 0.0
        ):
            raise ValueError("trace paired chance uncertainty must be non-negative")
        method_set = set(methods)
        if status == ChanceStatus.DETERMINISTIC and (
            method_set
            or self.paired_chance_sample_count != 0
            or self.paired_chance_uncertainty is not None
        ):
            raise ValueError("deterministic trace chance cannot claim method work")
        if status == ChanceStatus.EXHAUSTIVELY_COVERED and (
            not method_set
            or not method_set.issubset(
                {
                    ChanceEvidenceMethod.ANALYTIC_EXACT,
                    ChanceEvidenceMethod.ENUMERATED,
                }
            )
            or self.paired_chance_uncertainty not in {None, 0.0}
            or (
                ChanceEvidenceMethod.ENUMERATED in method_set
                and self.paired_chance_sample_count < 1
            )
        ):
            raise ValueError("exhaustive trace chance requires an exact method")
        if not method_set and (
            self.paired_chance_sample_count != 0
            or self.paired_chance_uncertainty is not None
        ):
            raise ValueError("trace chance diagnostics require a named method")
        if (
            self.paired_chance_sample_count > 0
            and not method_set.intersection(
                {
                    ChanceEvidenceMethod.ENUMERATED,
                    ChanceEvidenceMethod.BOUNDED_SAMPLED,
                }
            )
        ):
            raise ValueError("analytic trace chance cannot claim samples")
        if ChanceEvidenceMethod.BOUNDED_SAMPLED in method_set and (
            status not in {ChanceStatus.UNKNOWN, ChanceStatus.UNCONTROLLED}
            or self.paired_chance_sample_count < 2
            or self.paired_chance_uncertainty is None
        ):
            raise ValueError("bounded trace chance metadata is inconsistent")
        if (
            ChanceEvidenceMethod.BOUNDED_SAMPLED not in method_set
            and self.paired_chance_uncertainty not in {None, 0.0}
        ):
            raise ValueError(
                "trace chance uncertainty requires bounded sampling"
            )
        dependency = OpponentDependencyClass(self.paired_dependency_class)
        object.__setattr__(
            self,
            "paired_dependency_class",
            dependency,
        )
        milestone_dependency = OpponentDependencyClass(
            self.paired_milestone_dependency_class
        )
        object.__setattr__(
            self,
            "paired_milestone_dependency_class",
            milestone_dependency,
        )
        if not isinstance(self.paired_milestone_certificate, bool):
            raise ValueError("trace milestone certificate must be boolean")
        evidence = SearchEvidenceClass(self.paired_evidence_class)
        object.__setattr__(
            self,
            "paired_evidence_class",
            evidence,
        )
        for name in (
            "required_strata",
            "completed_required_strata",
            "paired_required_strata",
            "missing_required_strata",
            "losing_required_strata",
            "milestone_losing_required_strata",
            "pairing_schedule_ids",
        ):
            object.__setattr__(
                self,
                name,
                tuple(str(value) for value in getattr(self, name)),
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
            or any(not value.strip() for value in values)
            for values in stratum_fields
        ):
            raise ValueError(
                "trace profile strata require unique non-empty IDs"
            )
        required = set(self.required_strata)
        completed = set(self.completed_required_strata)
        paired = set(self.paired_required_strata)
        missing = set(self.missing_required_strata)
        losing = set(self.losing_required_strata)
        milestone_losing = set(self.milestone_losing_required_strata)
        if not paired.issubset(completed) or not completed.issubset(required):
            raise ValueError("trace profile strata have invalid subset ordering")
        if missing != required - paired or not losing.issubset(paired):
            raise ValueError("trace profile strata have inconsistent outcomes")
        if not milestone_losing.issubset(paired):
            raise ValueError("trace milestone-losing strata must be paired")
        if not isinstance(self.profile_schedule_consistent, bool):
            raise ValueError("trace profile schedule consistency must be boolean")
        if self.profile_schedule_consistent != bool(
            self.profile_schedule_group is not None
        ):
            raise ValueError("trace profile schedule/group metadata disagrees")
        if self.profile_schedule_group is not None and not (
            self.profile_schedule_group.strip() and required
        ):
            raise ValueError("trace common schedule requires profile strata")
        if len(self.pairing_schedule_ids) != len(
            set(self.pairing_schedule_ids)
        ) or any(not value.strip() for value in self.pairing_schedule_ids):
            raise ValueError("trace pairing schedule IDs must be unique and named")
        if status in {
            ChanceStatus.UNCONTROLLED,
            ChanceStatus.EXHAUSTIVELY_COVERED,
        } and evidence != SearchEvidenceClass.INTRINSICALLY_STOCHASTIC:
            raise ValueError("stochastic trace chance needs stochastic evidence")
        if status == ChanceStatus.UNKNOWN and evidence not in {
            SearchEvidenceClass.UNRESOLVED,
            SearchEvidenceClass.INTRINSICALLY_STOCHASTIC,
        }:
            raise ValueError("unknown trace chance cannot claim resolved evidence")
        if status == ChanceStatus.NO_PAIRED_EVIDENCE and (
            self.paired_worlds != 0
            or method_set
            or self.paired_chance_sample_count != 0
            or self.paired_chance_uncertainty is not None
            or dependency != OpponentDependencyClass.UNRESOLVED
            or evidence != SearchEvidenceClass.UNRESOLVED
        ):
            raise ValueError("no-pair trace evidence must be empty")
        if status == ChanceStatus.DETERMINISTIC:
            allowed = {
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
            }[dependency]
            if evidence not in allowed:
                raise ValueError(
                    "trace dependency contradicts deterministic evidence"
                )
        if self.paired_milestone_certificate:
            if (
                self.paired_worlds == 0
                or milestone_dependency
                == OpponentDependencyClass.UNRESOLVED
                or len(self.paired_candidate_milestones)
                != self.paired_worlds
                or len(self.paired_baseline_milestones)
                != self.paired_worlds
                or len(relations) != self.paired_worlds
                or any(
                    vector is None
                    for vectors in milestone_vectors
                    for vector in vectors
                )
            ):
                raise ValueError(
                    "trace milestone certificate requires complete typed pairs"
                )
            for candidate, baseline, relation in zip(
                self.paired_candidate_milestones,
                self.paired_baseline_milestones,
                relations,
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
                        "trace milestone relation contradicts its vectors"
                    )
        elif milestone_dependency != OpponentDependencyClass.UNRESOLVED:
            raise ValueError(
                "uncertified trace milestones cannot claim dependency evidence"
            )


@dataclass(frozen=True, kw_only=True)
class SearchTrace:
    root_observation_fingerprint: str
    representation_fingerprints: tuple[tuple[str, str], ...]
    deck_profile_fingerprint: str
    strategic_state_fingerprint: str
    public_knowledge_fingerprint: str
    evaluator_and_ontology_versions: tuple[tuple[str, str], ...]
    budget_config: BudgetConfig
    aggregation_config: tuple[tuple[str, Any], ...]
    override_gate_config: tuple[tuple[str, Any], ...]
    confidence_policy_version: str
    evaluation_schedule: tuple[str, ...]
    heuristic_baseline: str
    emergency_legal_fallback: str
    incoming_resolution_intent: str | None
    candidates: tuple[CandidateTrace, ...]
    sampled_world_summaries: tuple[SampledWorldSummary, ...]
    native_failures: tuple[NativeFailureTrace, ...]
    random_event_summaries: tuple[tuple[str, int], ...]
    leaf_evaluations: tuple[LeafTrace, ...]
    candidate_estimates: tuple[EstimateTrace, ...]
    chosen_candidate: str
    outgoing_resolution_intent: str | None
    continuation_status: str | None
    override_reason: tuple[str, ...]
    fallback_reason: tuple[str, ...]
    outcome: SearchOutcome
    budget_usage: BudgetUsage
    elapsed_seconds: float
    baseline_candidate_retention: CandidateRetentionTrace | None = None
    candidate_selection: CandidateSelectionStageTrace | None = None
    candidate_chance_analysis: CandidateChanceAnalysisTrace | None = None
    structured_reasons: tuple[SearchReasonTrace, ...] = ()
    override_basis: OverrideBasis = OverrideBasis.NONE
    override_evidence_class: SearchEvidenceClass = (
        SearchEvidenceClass.UNRESOLVED
    )
    trace_version: str = SEARCH_TRACE_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if self.trace_version not in _TRANSITION_TRACE_VERSIONS:
            object.__setattr__(
                self,
                "candidates",
                tuple(
                    replace(
                        candidate,
                        transition=TransitionTraceSummary.unresolved(),
                    )
                    for candidate in self.candidates
                ),
            )
        if self.trace_version not in _JOINT_PLAN_TRACE_VERSIONS:
            object.__setattr__(
                self,
                "candidates",
                tuple(
                    replace(
                        candidate,
                        joint_plan_graph_fingerprint="",
                        joint_plan_routes_lost=(),
                        joint_plan_plans_disabled=(),
                        joint_plan_opportunity_cost_count=0,
                        joint_plan_conflict_count=0,
                        joint_plan_resource_slack_delta=None,
                        joint_plan_deadline_slack_delta=None,
                        joint_plan_categorical=False,
                    )
                    for candidate in self.candidates
                ),
            )
        else:
            graph_fingerprints = {
                candidate.joint_plan_graph_fingerprint
                for candidate in self.candidates
            }
            if graph_fingerprints and "" in graph_fingerprints:
                raise ValueError(
                    "v12 candidates require a joint-plan graph fingerprint"
                )
            if graph_fingerprints and len(graph_fingerprints) != 1:
                raise ValueError(
                    "v12 candidates must share one joint-plan graph"
                )
        if self.trace_version in _CANDIDATE_EVIDENCE_TRACE_VERSIONS:
            if (
                self.baseline_candidate_retention is None
                or self.candidate_selection is None
            ):
                raise ValueError(
                    "v7+ search traces require candidate-retention evidence"
                )
        elif self.trace_version == "search-trace.v6":
            if (
                self.baseline_candidate_retention is not None
                or self.candidate_selection is not None
            ):
                raise ValueError(
                    "legacy search traces cannot carry v7 candidate evidence"
                )
        else:
            raise ValueError("unsupported search trace version")
        if self.trace_version in _CANDIDATE_CHANCE_TRACE_VERSIONS:
            if self.candidate_chance_analysis is None:
                object.__setattr__(
                    self,
                    "candidate_chance_analysis",
                    CandidateChanceAnalysisTrace(),
                )
        elif self.candidate_chance_analysis is not None:
            # ``dataclasses.replace(current, trace_version=legacy)`` is a
            # supported compatibility-test pattern.  Its empty v10 default
            # carries no evidence and can be erased; real v10 evidence cannot.
            if self.candidate_chance_analysis != CandidateChanceAnalysisTrace():
                raise ValueError(
                    "v6-v9 search traces cannot carry v10 chance analysis"
                )
            object.__setattr__(self, "candidate_chance_analysis", None)
        object.__setattr__(
            self,
            "override_basis",
            OverrideBasis(self.override_basis),
        )
        object.__setattr__(
            self,
            "override_evidence_class",
            SearchEvidenceClass(self.override_evidence_class),
        )
        if self.trace_version not in _TYPED_OVERRIDE_TRACE_VERSIONS and (
            self.override_basis != OverrideBasis.NONE
            or self.override_evidence_class != SearchEvidenceClass.UNRESOLVED
        ):
            raise ValueError("legacy search traces cannot carry v8 evidence")
        if self.trace_version in _TYPED_OVERRIDE_TRACE_VERSIONS:
            world_ids = tuple(
                world.world_id for world in self.sampled_world_summaries
            )
            if len(world_ids) != len(set(world_ids)):
                raise ValueError("v8 sampled world IDs must be unique")
            known_pairing_schedules = {
                f"{world.evaluation_schedule_group}:{world.world_id}"
                for world in self.sampled_world_summaries
            }
            known_schedule_groups = {
                world.evaluation_schedule_group
                for world in self.sampled_world_summaries
            }
            for estimate in self.candidate_estimates:
                if len(estimate.pairing_schedule_ids) != estimate.paired_worlds:
                    raise ValueError(
                        "v8 estimates must identify every paired schedule"
                    )
                if (
                    estimate.paired_worlds == 0
                    and estimate.paired_chance_status
                    != ChanceStatus.NO_PAIRED_EVIDENCE
                ) or (
                    estimate.paired_worlds > 0
                    and estimate.paired_chance_status
                    == ChanceStatus.NO_PAIRED_EVIDENCE
                ):
                    raise ValueError(
                        "v8 paired-world and chance evidence disagree"
                    )
                if not set(estimate.pairing_schedule_ids).issubset(
                    known_pairing_schedules
                ):
                    raise ValueError(
                        "v8 pairing schedules must name sampled worlds"
                    )
                if (
                    estimate.profile_schedule_group is not None
                    and estimate.profile_schedule_group
                    not in known_schedule_groups
                ):
                    raise ValueError(
                        "v8 profile schedule must name a sampled schedule"
                    )
            leaf_keys = tuple(
                f"{leaf.world_id}:{leaf.candidate_id}"
                for leaf in self.leaf_evaluations
            )
            if len(leaf_keys) != len(set(leaf_keys)):
                raise ValueError("v8 leaf world/candidate pairs must be unique")
            random_event_keys = tuple(
                key for key, _ in self.random_event_summaries
            )
            if len(random_event_keys) != len(set(random_event_keys)):
                raise ValueError("v8 random-event summary keys must be unique")
            if set(random_event_keys) != set(leaf_keys):
                raise ValueError(
                    "v8 random-event summaries must cover every leaf exactly"
                )
            random_events = dict(self.random_event_summaries)
            for leaf, leaf_key in zip(
                self.leaf_evaluations,
                leaf_keys,
                strict=True,
            ):
                count = random_events[leaf_key]
                if (
                    isinstance(count, bool)
                    or not isinstance(count, int)
                    or count < 0
                ):
                    raise ValueError(
                        "v8 random-event counts must be non-negative integers"
                    )
                if count > 0 and leaf.chance_status == ChanceStatus.DETERMINISTIC:
                    raise ValueError(
                        "v8 deterministic leaf cannot contain native random events"
                    )
                if (
                    count > 0
                    and leaf.chance_status == ChanceStatus.UNKNOWN
                    and leaf.chance_method is None
                ):
                    raise ValueError(
                        "v8 observed native chance cannot remain uncertified unknown"
                    )
                if (
                    count > 0
                    and leaf.chance_method == ChanceEvidenceMethod.ENUMERATED
                    and leaf.chance_sample_count < 2
                ):
                    raise ValueError(
                        "v8 enumerated native chance needs multiple branches"
                    )
            if self.outcome == SearchOutcome.SEARCH_OVERRIDE:
                if (
                    self.override_basis == OverrideBasis.NONE
                    or self.override_evidence_class
                    == SearchEvidenceClass.UNRESOLVED
                ):
                    raise ValueError(
                        "search override traces require typed evidence"
                    )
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
                }.get(self.override_basis, set())
                if self.override_evidence_class not in allowed_evidence:
                    raise ValueError(
                        "search override basis contradicts its evidence class"
                    )
            elif (
                self.override_basis != OverrideBasis.NONE
                or self.override_evidence_class
                != SearchEvidenceClass.UNRESOLVED
            ):
                raise ValueError(
                    "non-override traces cannot claim override evidence"
                )
        if not self.strategic_state_fingerprint:
            raise ValueError(
                "search trace strategic-state fingerprint must not be empty"
            )
        if self.trace_version in _MILESTONE_EVENT_FINGERPRINT_TRACE_VERSIONS:
            if any(
                (leaf.deterministic_milestones is None)
                != (leaf.milestone_event_fingerprint is None)
                for leaf in self.leaf_evaluations
            ):
                raise ValueError(
                    "current milestone traces must bind every typed milestone "
                    "to its evaluated event stream"
                )
        elif any(
            leaf.milestone_event_fingerprint is not None
            for leaf in self.leaf_evaluations
        ):
            raise ValueError(
                "legacy search traces cannot carry milestone event fingerprints"
            )
        if self.baseline_candidate_retention is not None:
            baseline_retained = set(
                self.baseline_candidate_retention.retained_candidate_ids
            )
            if not set(
                self.baseline_candidate_retention.protected_candidate_ids
            ).issubset(baseline_retained):
                raise ValueError(
                    "baseline protected candidates must be retained"
                )
        if self.candidate_selection is not None:
            traced_candidates = tuple(
                candidate.candidate_id for candidate in self.candidates
            )
            if (
                traced_candidates
                != self.candidate_selection.selected_candidate_ids
            ):
                raise ValueError(
                    "trace candidates disagree with candidate selection stage"
                )
        chance = self.candidate_chance_analysis
        if chance is not None and chance.candidates:
            evaluated_candidate_ids = (
                set(self.candidate_selection.selected_candidate_ids)
                if self.candidate_selection is not None
                else {candidate.candidate_id for candidate in self.candidates}
            )
            if {
                candidate.candidate_id for candidate in chance.candidates
            } != evaluated_candidate_ids:
                raise ValueError(
                    "candidate chance analysis must cover every selected "
                    "search candidate"
                )
            for candidate in chance.candidates:
                if candidate.disposition != SearchDisposition.RECORD:
                    continue
                if (
                    candidate.strategic_state_fingerprint
                    != self.strategic_state_fingerprint
                ):
                    raise ValueError(
                        "candidate chance strategic state must match its trace"
                    )
                assert candidate.belief_fingerprint is not None
                assert candidate.plan_id is not None
                assert candidate.deadline is not None
                expected_scope = hidden_draw_comparison_scope_id(
                    strategic_state_fingerprint=(
                        self.strategic_state_fingerprint
                    ),
                    belief_fingerprint=candidate.belief_fingerprint,
                    plan_id=candidate.plan_id,
                    requirement_ids=candidate.requirement_ids,
                    deadline=candidate.deadline,
                )
                if candidate.comparison_scope_id != expected_scope.value:
                    raise ValueError(
                        "candidate chance scope does not commit its exact "
                        "recorded question"
                    )
        expected = trace_fingerprint(self)
        if self.fingerprint and self.fingerprint != expected:
            raise ValueError("search trace fingerprint mismatch")
        object.__setattr__(self, "fingerprint", expected)

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["outcome"] = self.outcome.value
        if self.trace_version == "search-trace.v6":
            payload.pop("baseline_candidate_retention")
            payload.pop("candidate_selection")
        if self.trace_version not in _TRANSITION_TRACE_VERSIONS:
            for candidate in payload["candidates"]:
                candidate.pop("transition")
        if self.trace_version not in _JOINT_PLAN_TRACE_VERSIONS:
            joint_fields = {
                "joint_plan_graph_fingerprint",
                "joint_plan_routes_lost",
                "joint_plan_plans_disabled",
                "joint_plan_opportunity_cost_count",
                "joint_plan_conflict_count",
                "joint_plan_resource_slack_delta",
                "joint_plan_deadline_slack_delta",
                "joint_plan_categorical",
            }
            for candidate in payload["candidates"]:
                for name in joint_fields:
                    candidate.pop(name)
        if self.trace_version not in _CANDIDATE_CHANCE_TRACE_VERSIONS:
            payload.pop("candidate_chance_analysis")
        if self.trace_version not in _TYPED_OVERRIDE_TRACE_VERSIONS:
            payload.pop("override_basis")
            payload.pop("override_evidence_class")
            new_leaf_fields = {
                "chance_method",
                "chance_sample_count",
                "chance_uncertainty",
                "opponent_dependency",
                "evidence_class",
                "visible_tactical_proof",
                "public_outcome_certificate",
            }
            for leaf in payload["leaf_evaluations"]:
                for name in new_leaf_fields:
                    leaf.pop(name)
            new_estimate_fields = {
                "paired_chance_methods",
                "paired_chance_sample_count",
                "paired_chance_uncertainty",
                "paired_dependency_class",
                "paired_evidence_class",
                "required_strata",
                "completed_required_strata",
                "paired_required_strata",
                "missing_required_strata",
                "losing_required_strata",
                "profile_schedule_consistent",
                "profile_schedule_group",
                "pairing_schedule_ids",
            }
            for estimate in payload["candidate_estimates"]:
                for name in new_estimate_fields:
                    estimate.pop(name)
        if self.trace_version not in _MILESTONE_TRACE_VERSIONS:
            new_milestone_leaf_fields = {
                "deterministic_milestones",
                "milestone_opponent_dependency",
                "milestone_certificate",
            }
            for leaf in payload["leaf_evaluations"]:
                for name in new_milestone_leaf_fields:
                    leaf.pop(name)
            new_milestone_estimate_fields = {
                "paired_candidate_milestones",
                "paired_baseline_milestones",
                "paired_milestone_relations",
                "paired_milestone_dependency_class",
                "paired_milestone_certificate",
                "milestone_losing_required_strata",
            }
            for estimate in payload["candidate_estimates"]:
                for name in new_milestone_estimate_fields:
                    estimate.pop(name)
        if (
            self.trace_version
            not in _MILESTONE_EVENT_FINGERPRINT_TRACE_VERSIONS
        ):
            for leaf in payload["leaf_evaluations"]:
                leaf.pop("milestone_event_fingerprint")
        return payload

    def to_json(self) -> str:
        return json.dumps(
            self.to_payload(),
            sort_keys=True,
            separators=(",", ":"),
        )


def _payload_without_fingerprint(trace: SearchTrace) -> dict[str, Any]:
    payload = trace.to_payload()
    payload["fingerprint"] = ""
    # Observed timing is useful diagnostic evidence but is inherently noisy.
    # Excluding it makes this a stable decision fingerprint: identical search
    # evidence produced on faster/slower machines receives the same identity.
    # The configured wall-time budget remains part of the fingerprint.
    payload["elapsed_seconds"] = 0.0
    payload["budget_usage"]["wall_time_seconds"] = 0.0
    return payload


def trace_fingerprint(trace: SearchTrace) -> str:
    return hashlib.sha256(
        json.dumps(
            _payload_without_fingerprint(trace),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def world_summary(world: Any) -> SampledWorldSummary:
    """Convert a determinized world without serializing hidden card IDs."""

    redacted = world.redacted_summary
    zone_lengths = redacted["zone_lengths"]
    raw_sample_weight = redacted.get("sample_weight")
    posterior_weight = float(
        redacted["posterior_weight"]
        if raw_sample_weight is None
        else raw_sample_weight
    )
    return SampledWorldSummary(
        world_id=str(redacted["world_id"]),
        posterior_weight=posterior_weight,
        opponent_deck_fingerprint=str(
            redacted["opponent_deck_fingerprint"]
        ),
        zone_lengths=tuple(
            sorted(
                (str(name), value)
                for name, value in zone_lengths.items()
            )
        ),
        evidence_fingerprint=str(redacted["evidence_fingerprint"]),
        sampler_version=str(redacted["sampler_version"]),
        evaluation_schedule_group=str(
            redacted["evaluation_schedule_group"]
        ),
        diagnostics=tuple(redacted.get("diagnostics", ())),
        sample_weight=float(
            redacted.get("sample_weight", posterior_weight)
        ),
        represented_mass=float(redacted.get("represented_mass", 0.0)),
        validation_mass=float(
            redacted.get("validation_mass", 0.0)
        ),
    )


def _retention_trace_from_payload(
    raw: dict[str, Any],
) -> CandidateRetentionTrace:
    return CandidateRetentionTrace(
        input_count=int(raw["input_count"]),
        retained_candidate_ids=tuple(
            str(value) for value in raw["retained_candidate_ids"]
        ),
        protected_candidate_ids=tuple(
            str(value) for value in raw["protected_candidate_ids"]
        ),
        covered_roles=tuple(str(value) for value in raw["covered_roles"]),
        dropped=tuple(
            CandidateDropTrace(
                candidate_id=str(item["candidate_id"]),
                selected_indices=tuple(
                    int(value) for value in item["selected_indices"]
                ),
                reason=str(item["reason"]),
                role_tags=tuple(str(value) for value in item["role_tags"]),
                unknown_semantics=bool(item["unknown_semantics"]),
            )
            for item in raw["dropped"]
        ),
        requested_limit=int(raw["requested_limit"]),
        effective_count=int(raw["effective_count"]),
    )


def _milestone_from_payload(
    raw: dict[str, Any] | None,
) -> DeterministicMilestoneVector | None:
    if raw is None:
        return None
    if not isinstance(raw, dict):
        raise ValueError("deterministic milestone payload must be an object")
    expected = {field.name for field in fields(DeterministicMilestoneVector)}
    if set(raw) != expected:
        raise ValueError("deterministic milestone keys differ from schema")
    if not isinstance(raw["evidence"], list) or not isinstance(
        raw["diagnostics"],
        list,
    ):
        raise ValueError(
            "deterministic milestone evidence and diagnostics must be arrays"
        )
    return DeterministicMilestoneVector(
        terminal_class=DeterministicTerminalClass(raw["terminal_class"]),
        attacks_this_turn=raw["attacks_this_turn"],
        next_attacker_readiness=raw["next_attacker_readiness"],
        prize_clock_lower_bound=raw["prize_clock_lower_bound"],
        survival_redundancy=raw["survival_redundancy"],
        viable_backup_plan_count=raw["viable_backup_plan_count"],
        destroyed_critical_plan_count=raw[
            "destroyed_critical_plan_count"
        ],
        critical_resource_consumption=raw[
            "critical_resource_consumption"
        ],
        remaining_mobility=raw["remaining_mobility"],
        catastrophic_failure=raw["catastrophic_failure"],
        evidence=tuple(raw["evidence"]),
        diagnostics=tuple(raw["diagnostics"]),
        version=raw["version"],
    )


def _leaf_trace_from_payload(raw: dict[str, Any]) -> LeafTrace:
    values = dict(raw)
    if "deterministic_milestones" in values:
        values["deterministic_milestones"] = _milestone_from_payload(
            values["deterministic_milestones"]
        )
    return LeafTrace(**values)


def _estimate_trace_from_payload(raw: dict[str, Any]) -> EstimateTrace:
    values = dict(raw)
    for name in (
        "paired_candidate_milestones",
        "paired_baseline_milestones",
    ):
        if name in values:
            values[name] = tuple(
                _milestone_from_payload(item) for item in values[name]
            )
    return EstimateTrace(**values)


def _candidate_chance_analysis_from_payload(
    raw: dict[str, Any],
) -> CandidateChanceAnalysisTrace:
    if not isinstance(raw, dict):
        raise ValueError("candidate chance analysis must be an object")
    expected = {field.name for field in fields(CandidateChanceAnalysisTrace)}
    if set(raw) != expected:
        raise ValueError("candidate chance analysis keys differ from schema")
    if not isinstance(raw["candidates"], list) or not isinstance(
        raw["reason_codes"], list
    ):
        raise ValueError("candidate chance sequences must be JSON arrays")
    candidate_expected = {field.name for field in fields(CandidateChanceTrace)}
    candidates: list[CandidateChanceTrace] = []
    for item in raw["candidates"]:
        if not isinstance(item, dict) or set(item) != candidate_expected:
            raise ValueError("candidate chance record keys differ from schema")
        if not isinstance(item["reason_codes"], list) or not isinstance(
            item["requirement_ids"], list
        ):
            raise ValueError("candidate chance record sequences must be arrays")
        candidates.append(
            CandidateChanceTrace(
                candidate_id=item["candidate_id"],
                disposition=item["disposition"],
                reason_codes=tuple(item["reason_codes"]),
                comparison_scope_id=item["comparison_scope_id"],
                plan_id=item["plan_id"],
                requirement_ids=tuple(item["requirement_ids"]),
                deadline=item["deadline"],
                draws=item["draws"],
                attack_continuity_probability=item[
                    "attack_continuity_probability"
                ],
                method=item["method"],
                stochastic_version=item["stochastic_version"],
                strategic_state_fingerprint=item[
                    "strategic_state_fingerprint"
                ],
                belief_fingerprint=item["belief_fingerprint"],
                population=item["population"],
                total_combination_weight=item[
                    "total_combination_weight"
                ],
                achievement_state_count=item["achievement_state_count"],
                original_rank=item["original_rank"],
                chance_rank=item["chance_rank"],
            )
        )
    values = dict(raw)
    values["candidates"] = tuple(candidates)
    values["reason_codes"] = tuple(raw["reason_codes"])
    return CandidateChanceAnalysisTrace(**values)


def search_trace_from_json(serialized: str) -> SearchTrace:
    """Strictly load one trace and verify its stable decision fingerprint."""

    raw = json.loads(serialized)
    if not isinstance(raw, dict):
        raise ValueError("search trace must be a JSON object")
    trace_version = raw.get("trace_version")
    supported_versions = {
        SEARCH_TRACE_VERSION,
        *_LEGACY_SEARCH_TRACE_VERSIONS,
    }
    if trace_version not in supported_versions:
        raise ValueError("unsupported search trace version")
    supplied_fingerprint = raw.get("fingerprint")
    if (
        not isinstance(supplied_fingerprint, str)
        or not supplied_fingerprint.strip()
    ):
        raise ValueError(
            "serialized search trace fingerprint must be a non-empty string"
        )
    expected_keys = {field.name for field in fields(SearchTrace)}
    if trace_version == "search-trace.v6":
        expected_keys.difference_update(
            {"baseline_candidate_retention", "candidate_selection"}
        )
    if trace_version not in _TYPED_OVERRIDE_TRACE_VERSIONS:
        expected_keys.difference_update(
            {"override_basis", "override_evidence_class"}
        )
    if trace_version not in _CANDIDATE_CHANCE_TRACE_VERSIONS:
        expected_keys.discard("candidate_chance_analysis")
    if set(raw) != expected_keys:
        raise ValueError(
            "search trace keys differ from schema: "
            f"missing={sorted(expected_keys - set(raw))}, "
            f"extra={sorted(set(raw) - expected_keys)}"
        )
    retention_raw = raw.get("baseline_candidate_retention")
    retention = (
        None
        if retention_raw is None
        else _retention_trace_from_payload(retention_raw)
    )
    selection_raw = raw.get("candidate_selection")
    selection = (
        None
        if selection_raw is None
        else CandidateSelectionStageTrace(
            candidate_limit=int(selection_raw["candidate_limit"]),
            input_candidate_ids=tuple(
                str(value)
                for value in selection_raw["input_candidate_ids"]
            ),
            protected_candidate_ids=tuple(
                str(value)
                for value in selection_raw["protected_candidate_ids"]
            ),
            mandatory_candidate_ids=tuple(
                str(value)
                for value in selection_raw["mandatory_candidate_ids"]
            ),
            role_representative_candidate_ids=tuple(
                str(value)
                for value in selection_raw[
                    "role_representative_candidate_ids"
                ]
            ),
            ranked_fill_candidate_ids=tuple(
                str(value)
                for value in selection_raw["ranked_fill_candidate_ids"]
            ),
            selected_candidate_ids=tuple(
                str(value)
                for value in selection_raw["selected_candidate_ids"]
            ),
            dropped_candidate_ids=tuple(
                str(value)
                for value in selection_raw["dropped_candidate_ids"]
            ),
            overflow=bool(selection_raw["overflow"]),
            retention_report=_retention_trace_from_payload(
                selection_raw["retention_report"]
            ),
            reason_codes=tuple(
                str(value) for value in selection_raw["reason_codes"]
            ),
        )
    )
    chance_raw = raw.get("candidate_chance_analysis")
    chance_analysis = (
        None
        if chance_raw is None
        else _candidate_chance_analysis_from_payload(chance_raw)
    )
    return SearchTrace(
        root_observation_fingerprint=str(
            raw["root_observation_fingerprint"]
        ),
        representation_fingerprints=tuple(
            (str(key), str(value))
            for key, value in raw["representation_fingerprints"]
        ),
        deck_profile_fingerprint=str(raw["deck_profile_fingerprint"]),
        strategic_state_fingerprint=str(
            raw["strategic_state_fingerprint"]
        ),
        public_knowledge_fingerprint=str(
            raw["public_knowledge_fingerprint"]
        ),
        evaluator_and_ontology_versions=tuple(
            (str(key), str(value))
            for key, value in raw["evaluator_and_ontology_versions"]
        ),
        budget_config=BudgetConfig(**raw["budget_config"]),
        aggregation_config=tuple(
            (str(key), value) for key, value in raw["aggregation_config"]
        ),
        override_gate_config=tuple(
            (str(key), value) for key, value in raw["override_gate_config"]
        ),
        confidence_policy_version=str(raw["confidence_policy_version"]),
        evaluation_schedule=tuple(raw["evaluation_schedule"]),
        heuristic_baseline=str(raw["heuristic_baseline"]),
        emergency_legal_fallback=str(raw["emergency_legal_fallback"]),
        incoming_resolution_intent=raw["incoming_resolution_intent"],
        candidates=tuple(
            CandidateTrace(
                candidate_id=item["candidate_id"],
                selected_indices=tuple(item["selected_indices"]),
                role_tags=tuple(item["role_tags"]),
                heuristic_score=item["heuristic_score"],
                heuristic_confidence=item["heuristic_confidence"],
                unknown_semantics=item["unknown_semantics"],
                reason_codes=tuple(item["reason_codes"]),
                transition=(
                    TransitionTraceSummary(
                        transition_id=item["transition"]["transition_id"],
                        template_ids=tuple(
                            item["transition"]["template_ids"]
                        ),
                        binding_authorities=tuple(
                            item["transition"]["binding_authorities"]
                        ),
                        target_status=item["transition"]["target_status"],
                        exact_targets=tuple(
                            item["transition"]["exact_targets"]
                        ),
                        deferred_target_specs=tuple(
                            item["transition"]["deferred_target_specs"]
                        ),
                        consumed_windows=tuple(
                            item["transition"]["consumed_windows"]
                        ),
                        closed_windows=tuple(
                            item["transition"]["closed_windows"]
                        ),
                        earliest_time=item["transition"]["earliest_time"],
                        latest_time=item["transition"]["latest_time"],
                        outcome_nature=item["transition"]["outcome_nature"],
                        unresolved_fields=tuple(
                            item["transition"]["unresolved_fields"]
                        ),
                    )
                    if trace_version in _TRANSITION_TRACE_VERSIONS
                    else TransitionTraceSummary.unresolved()
                ),
                joint_plan_graph_fingerprint=(
                    str(item.get("joint_plan_graph_fingerprint", ""))
                    if trace_version in _JOINT_PLAN_TRACE_VERSIONS
                    else ""
                ),
                joint_plan_routes_lost=(
                    tuple(item.get("joint_plan_routes_lost", ()))
                    if trace_version in _JOINT_PLAN_TRACE_VERSIONS
                    else ()
                ),
                joint_plan_plans_disabled=(
                    tuple(item.get("joint_plan_plans_disabled", ()))
                    if trace_version in _JOINT_PLAN_TRACE_VERSIONS
                    else ()
                ),
                joint_plan_opportunity_cost_count=(
                    int(item.get("joint_plan_opportunity_cost_count", 0))
                    if trace_version in _JOINT_PLAN_TRACE_VERSIONS
                    else 0
                ),
                joint_plan_conflict_count=(
                    int(item.get("joint_plan_conflict_count", 0))
                    if trace_version in _JOINT_PLAN_TRACE_VERSIONS
                    else 0
                ),
                joint_plan_resource_slack_delta=(
                    item.get("joint_plan_resource_slack_delta")
                    if trace_version in _JOINT_PLAN_TRACE_VERSIONS
                    else None
                ),
                joint_plan_deadline_slack_delta=(
                    item.get("joint_plan_deadline_slack_delta")
                    if trace_version in _JOINT_PLAN_TRACE_VERSIONS
                    else None
                ),
                joint_plan_categorical=(
                    bool(item.get("joint_plan_categorical", False))
                    if trace_version in _JOINT_PLAN_TRACE_VERSIONS
                    else False
                ),
            )
            for item in raw["candidates"]
        ),
        sampled_world_summaries=tuple(
            SampledWorldSummary(
                world_id=item["world_id"],
                posterior_weight=item["posterior_weight"],
                opponent_deck_fingerprint=item[
                    "opponent_deck_fingerprint"
                ],
                zone_lengths=tuple(
                    (str(key), value)
                    for key, value in item["zone_lengths"]
                ),
                evidence_fingerprint=item["evidence_fingerprint"],
                sampler_version=item["sampler_version"],
                evaluation_schedule_group=item[
                    "evaluation_schedule_group"
                ],
                diagnostics=tuple(item["diagnostics"]),
                sample_weight=item["sample_weight"],
                represented_mass=item["represented_mass"],
                validation_mass=item["validation_mass"],
            )
            for item in raw["sampled_world_summaries"]
        ),
        native_failures=tuple(
            NativeFailureTrace(**item) for item in raw["native_failures"]
        ),
        structured_reasons=tuple(
            SearchReasonTrace(
                stage=item["stage"],
                code=item["code"],
                disposition=item["disposition"],
                candidate_id=item["candidate_id"],
                world_id=item["world_id"],
                evidence=tuple(
                    (str(key), str(value))
                    for key, value in item["evidence"]
                ),
            )
            for item in raw["structured_reasons"]
        ),
        random_event_summaries=tuple(
            (str(key), int(value))
            for key, value in raw["random_event_summaries"]
        ),
        leaf_evaluations=tuple(
            _leaf_trace_from_payload(item)
            for item in raw["leaf_evaluations"]
        ),
        candidate_estimates=tuple(
            _estimate_trace_from_payload(item)
            for item in raw["candidate_estimates"]
        ),
        chosen_candidate=str(raw["chosen_candidate"]),
        outgoing_resolution_intent=raw["outgoing_resolution_intent"],
        continuation_status=raw["continuation_status"],
        override_reason=tuple(raw["override_reason"]),
        fallback_reason=tuple(raw["fallback_reason"]),
        outcome=SearchOutcome(raw["outcome"]),
        budget_usage=BudgetUsage(**raw["budget_usage"]),
        elapsed_seconds=float(raw["elapsed_seconds"]),
        baseline_candidate_retention=retention,
        candidate_selection=selection,
        candidate_chance_analysis=chance_analysis,
        override_basis=OverrideBasis(
            raw.get("override_basis", OverrideBasis.NONE.value)
        ),
        override_evidence_class=SearchEvidenceClass(
            raw.get(
                "override_evidence_class",
                SearchEvidenceClass.UNRESOLVED.value,
            )
        ),
        trace_version=str(raw["trace_version"]),
        fingerprint=supplied_fingerprint,
    )


__all__ = [
    "SEARCH_TRACE_VERSION",
    "BudgetConfig",
    "BudgetUsage",
    "CandidateDropTrace",
    "CandidateChanceAnalysisTrace",
    "CandidateChanceTrace",
    "CandidateRetentionTrace",
    "CandidateSelectionStageTrace",
    "CandidateTrace",
    "TransitionTraceSummary",
    "EstimateTrace",
    "FallbackTraceRecord",
    "LeafTrace",
    "NativeFailureTrace",
    "SampledWorldSummary",
    "SearchDisposition",
    "SearchOutcome",
    "SearchReasonTrace",
    "SearchTrace",
    "search_trace_from_json",
    "trace_fingerprint",
    "world_summary",
]
