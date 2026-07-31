"""Stable serializable evidence for one searched decision."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, dataclass, fields
from enum import Enum
from typing import Any


SEARCH_TRACE_VERSION = "search-trace.v4"


class SearchOutcome(str, Enum):
    HEURISTIC_RETAINED = "heuristic_retained_after_search"
    SEARCH_OVERRIDE = "search_override"
    ORACLE_FORCED = "oracle_forced"
    SEARCH_SKIPPED = "search_skipped_by_gate"
    SEARCH_TIMEOUT = "search_timeout"
    SEARCH_ABORTED = "search_aborted_by_fault"
    FALLBACK = "fallback_after_policy_or_search_failure"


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
class CandidateTrace:
    candidate_id: str
    selected_indices: tuple[int, ...]
    role_tags: tuple[str, ...]
    heuristic_score: float
    heuristic_confidence: float
    unknown_semantics: bool
    reason_codes: tuple[str, ...]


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


@dataclass(frozen=True, kw_only=True)
class NativeFailureTrace:
    category: str
    world_id: str | None
    candidate_id: str | None
    native_code: int | None
    diagnostic: str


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


@dataclass(frozen=True, kw_only=True)
class EstimateTrace:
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
    trace_version: str = SEARCH_TRACE_VERSION
    fingerprint: str = ""

    def __post_init__(self) -> None:
        if not self.strategic_state_fingerprint:
            raise ValueError(
                "search trace strategic-state fingerprint must not be empty"
            )
        expected = trace_fingerprint(self)
        if self.fingerprint and self.fingerprint != expected:
            raise ValueError("search trace fingerprint mismatch")
        object.__setattr__(self, "fingerprint", expected)

    def to_payload(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["outcome"] = self.outcome.value
        return payload

    def to_json(self) -> str:
        return json.dumps(
            self.to_payload(),
            sort_keys=True,
            separators=(",", ":"),
        )


def _payload_without_fingerprint(trace: SearchTrace) -> dict[str, Any]:
    payload = asdict(trace)
    payload["outcome"] = trace.outcome.value
    payload["fingerprint"] = ""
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
    return SampledWorldSummary(
        world_id=str(redacted["world_id"]),
        posterior_weight=float(redacted["posterior_weight"]),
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
    )


def search_trace_from_json(serialized: str) -> SearchTrace:
    """Strictly load one trace and verify its content fingerprint."""

    raw = json.loads(serialized)
    if not isinstance(raw, dict):
        raise ValueError("search trace must be a JSON object")
    expected_keys = {field.name for field in fields(SearchTrace)}
    if set(raw) != expected_keys:
        raise ValueError(
            "search trace keys differ from schema: "
            f"missing={sorted(expected_keys - set(raw))}, "
            f"extra={sorted(set(raw) - expected_keys)}"
        )
    if raw.get("trace_version") != SEARCH_TRACE_VERSION:
        raise ValueError("unsupported search trace version")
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
            )
            for item in raw["sampled_world_summaries"]
        ),
        native_failures=tuple(
            NativeFailureTrace(**item) for item in raw["native_failures"]
        ),
        random_event_summaries=tuple(
            (str(key), int(value))
            for key, value in raw["random_event_summaries"]
        ),
        leaf_evaluations=tuple(
            LeafTrace(**item) for item in raw["leaf_evaluations"]
        ),
        candidate_estimates=tuple(
            EstimateTrace(**item) for item in raw["candidate_estimates"]
        ),
        chosen_candidate=str(raw["chosen_candidate"]),
        outgoing_resolution_intent=raw["outgoing_resolution_intent"],
        continuation_status=raw["continuation_status"],
        override_reason=tuple(raw["override_reason"]),
        fallback_reason=tuple(raw["fallback_reason"]),
        outcome=SearchOutcome(raw["outcome"]),
        budget_usage=BudgetUsage(**raw["budget_usage"]),
        elapsed_seconds=float(raw["elapsed_seconds"]),
        trace_version=str(raw["trace_version"]),
        fingerprint=str(raw["fingerprint"]),
    )


__all__ = [
    "SEARCH_TRACE_VERSION",
    "BudgetConfig",
    "BudgetUsage",
    "CandidateTrace",
    "EstimateTrace",
    "FallbackTraceRecord",
    "LeafTrace",
    "NativeFailureTrace",
    "SampledWorldSummary",
    "SearchOutcome",
    "SearchTrace",
    "search_trace_from_json",
    "trace_fingerprint",
    "world_summary",
]
