"""Authenticated full-fidelity heuristic decision trace serialization."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, fields, is_dataclass
from enum import Enum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .agenda import TurnAgenda
from .evaluator import (
    HeuristicAssessment,
    PlanPortfolioDominance,
    compare_plan_portfolios,
    explain_assessment_preference,
)


HEURISTIC_DECISION_TRACE_VERSION = "heuristic-decision-trace.v2"
LEGACY_HEURISTIC_DECISION_TRACE_VERSION = "heuristic-decision-trace.v1"


class HeuristicTraceError(ValueError):
    """A trace is malformed, unsupported, or fails authentication."""


def _canonical(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value) and not isinstance(value, type):
        return {
            item.name: _canonical(getattr(value, item.name))
            for item in fields(value)
        }
    if isinstance(value, Mapping):
        return {
            str(key): _canonical(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_canonical(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_canonical(item) for item in value), key=repr)
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    return repr(value)


def _json_clone(value: Any) -> Any:
    return json.loads(
        json.dumps(
            _canonical(value),
            sort_keys=True,
            separators=(",", ":"),
        )
    )


def _fingerprint(payload: Mapping[str, Any]) -> str:
    unsigned = {
        key: value for key, value in payload.items() if key != "trace_fingerprint"
    }
    return hashlib.sha256(
        json.dumps(
            unsigned,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


@dataclass(frozen=True, kw_only=True)
class LegacyHeuristicDecisionTrace:
    """Authenticated, read-only wrapper for the prior trace schema."""

    data: Mapping[str, Any]

    def __post_init__(self) -> None:
        cloned = _json_clone(self.data)
        if cloned.get("schema_version") != LEGACY_HEURISTIC_DECISION_TRACE_VERSION:
            raise HeuristicTraceError("unsupported legacy heuristic trace")
        if cloned.get("trace_fingerprint") != _fingerprint(cloned):
            raise HeuristicTraceError("legacy heuristic trace fingerprint mismatch")
        object.__setattr__(self, "data", MappingProxyType(cloned))


@dataclass(frozen=True, kw_only=True)
class HeuristicDecisionTrace:
    trace_id: str
    baseline_version: str
    strategic_state_fingerprint: str
    prompt_fingerprint: str
    selected_candidate_id: str
    selected_indices: tuple[int, ...]
    retained_candidates: tuple[Mapping[str, Any], ...]
    comparisons: tuple[Mapping[str, Any], ...]
    agenda_before: Mapping[str, Any] | None
    agenda_after: Mapping[str, Any] | None
    probability_estimates: tuple[Mapping[str, Any], ...]
    opponent_scenario_evidence: Mapping[str, Any]
    tactical_probe_results: tuple[Mapping[str, Any], ...]
    fallback: Mapping[str, Any]
    trace_fingerprint: str
    schema_version: str = HEURISTIC_DECISION_TRACE_VERSION

    def __post_init__(self) -> None:
        if not self.trace_id or not self.strategic_state_fingerprint:
            raise HeuristicTraceError("heuristic decision trace identity is missing")
        if self.schema_version != HEURISTIC_DECISION_TRACE_VERSION:
            raise HeuristicTraceError("unsupported heuristic decision trace version")
        candidate_rows = tuple(_json_clone(item) for item in self.retained_candidates)
        candidate_ids = tuple(item.get("candidate_id") for item in candidate_rows)
        if (
            not candidate_rows
            or len(candidate_ids) != len(set(candidate_ids))
            or self.selected_candidate_id not in candidate_ids
        ):
            raise HeuristicTraceError(
                "trace must contain every retained candidate exactly once"
            )
        object.__setattr__(
            self,
            "retained_candidates",
            tuple(MappingProxyType(item) for item in candidate_rows),
        )
        for name in (
            "comparisons",
            "probability_estimates",
            "tactical_probe_results",
        ):
            object.__setattr__(
                self,
                name,
                tuple(
                    MappingProxyType(_json_clone(item))
                    for item in getattr(self, name)
                ),
            )
        for name in (
            "agenda_before",
            "agenda_after",
            "opponent_scenario_evidence",
            "fallback",
        ):
            value = getattr(self, name)
            if value is not None:
                object.__setattr__(
                    self,
                    name,
                    MappingProxyType(_json_clone(value)),
                )
        if self.trace_fingerprint != _fingerprint(self.to_data()):
            raise HeuristicTraceError("heuristic decision trace fingerprint mismatch")

    def to_data(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "trace_id": self.trace_id,
            "baseline_version": self.baseline_version,
            "strategic_state_fingerprint": self.strategic_state_fingerprint,
            "prompt_fingerprint": self.prompt_fingerprint,
            "selected_candidate_id": self.selected_candidate_id,
            "selected_indices": list(self.selected_indices),
            "retained_candidates": _json_clone(self.retained_candidates),
            "comparisons": _json_clone(self.comparisons),
            "agenda_before": _json_clone(self.agenda_before),
            "agenda_after": _json_clone(self.agenda_after),
            "probability_estimates": _json_clone(self.probability_estimates),
            "opponent_scenario_evidence": _json_clone(
                self.opponent_scenario_evidence
            ),
            "tactical_probe_results": _json_clone(self.tactical_probe_results),
            "fallback": _json_clone(self.fallback),
            "trace_fingerprint": self.trace_fingerprint,
        }

    def to_json(self) -> str:
        return json.dumps(
            self.to_data(),
            sort_keys=True,
            separators=(",", ":"),
        )

    @classmethod
    def from_data(cls, raw: Mapping[str, Any]) -> HeuristicDecisionTrace:
        data = _json_clone(raw)
        expected = {
            "schema_version",
            "trace_id",
            "baseline_version",
            "strategic_state_fingerprint",
            "prompt_fingerprint",
            "selected_candidate_id",
            "selected_indices",
            "retained_candidates",
            "comparisons",
            "agenda_before",
            "agenda_after",
            "probability_estimates",
            "opponent_scenario_evidence",
            "tactical_probe_results",
            "fallback",
            "trace_fingerprint",
        }
        if set(data) != expected:
            raise HeuristicTraceError("heuristic trace keys differ from schema")
        return cls(
            trace_id=data["trace_id"],
            baseline_version=data["baseline_version"],
            strategic_state_fingerprint=data["strategic_state_fingerprint"],
            prompt_fingerprint=data["prompt_fingerprint"],
            selected_candidate_id=data["selected_candidate_id"],
            selected_indices=tuple(data["selected_indices"]),
            retained_candidates=tuple(data["retained_candidates"]),
            comparisons=tuple(data["comparisons"]),
            agenda_before=data["agenda_before"],
            agenda_after=data["agenda_after"],
            probability_estimates=tuple(data["probability_estimates"]),
            opponent_scenario_evidence=data["opponent_scenario_evidence"],
            tactical_probe_results=tuple(data["tactical_probe_results"]),
            fallback=data["fallback"],
            trace_fingerprint=data["trace_fingerprint"],
            schema_version=data["schema_version"],
        )


def _portfolio_fronts(
    assessments: Sequence[HeuristicAssessment],
) -> Mapping[str, int | None]:
    remaining = [
        item for item in assessments if item.plan_portfolio is not None
    ]
    fronts: dict[str, int | None] = {
        item.candidate.candidate_id: None for item in assessments
    }
    front_number = 0
    while remaining:
        front = [
            candidate
            for candidate in remaining
            if not any(
                other is not candidate
                and compare_plan_portfolios(
                    other.plan_portfolio,
                    candidate.plan_portfolio,
                )
                == PlanPortfolioDominance.FIRST_DOMINATES
                for other in remaining
            )
        ]
        if not front:
            front = [remaining[0]]
        for item in front:
            fronts[item.candidate.candidate_id] = front_number
        identities = {id(item) for item in front}
        remaining = [item for item in remaining if id(item) not in identities]
        front_number += 1
    return fronts


def _probability_rows(result: Any) -> tuple[dict[str, Any], ...]:
    rows: dict[tuple[str, str], dict[str, Any]] = {}
    for plan in result.strategic_state.plans:
        if plan.deadline_probability is not None:
            estimate = plan.deadline_probability
            rows[(plan.plan_id, "")] = {
                "plan_id": plan.plan_id,
                "requirement_id": None,
                "deadline": plan.deadline.value,
                "status": "joint_plan_deadline_probability",
                "lower_probability": estimate.lower_probability,
                "upper_probability": estimate.upper_probability,
                "exact": estimate.exact,
                "enumerated_outcomes": estimate.enumerated_outcomes,
                "diagnostics": list(estimate.diagnostics),
                "evidence": ["joint_multivariate_controlled_deck_model"],
            }
        for requirement in plan.requirements:
            reachability = requirement.reachability
            if reachability is None or reachability.probability is None:
                continue
            rows[(plan.plan_id, requirement.requirement_id)] = {
                "plan_id": plan.plan_id,
                "requirement_id": requirement.requirement_id,
                "deadline": requirement.deadline.value,
                "status": reachability.status.value,
                "lower_probability": reachability.probability[0],
                "upper_probability": reachability.probability[1],
                "confidence": reachability.confidence,
                "evidence": list(reachability.evidence),
            }
    return tuple(rows[key] for key in sorted(rows))


def build_heuristic_decision_trace(
    result: Any,
    *,
    trace_id: str | None,
    agenda_before: TurnAgenda | None,
) -> HeuristicDecisionTrace:
    """Capture every retained candidate and authenticate the full document."""

    assessment_by_id = {
        item.candidate.candidate_id: item for item in result.assessments
    }
    annotation_by_id = {
        item.candidate_id: item for item in result.annotations
    }
    transition_by_id = {
        item.candidate_id: item for item in result.transitions
    }
    probe_by_id = {
        item.candidate_id: item for item in result.tactical_probe_results
    }
    fronts = _portfolio_fronts(result.assessments)
    selected_assessment = result.selected_assessment
    candidate_rows: list[dict[str, Any]] = []
    comparisons: list[dict[str, Any]] = []
    for candidate in result.retained_candidates:
        candidate_id = candidate.candidate_id
        assessment = assessment_by_id[candidate_id]
        annotation = annotation_by_id[candidate_id]
        transition = transition_by_id[candidate_id]
        probe = probe_by_id.get(candidate_id)
        candidate_rows.append(
            {
                "candidate_id": candidate_id,
                "selected_indices": list(candidate.selected_indices),
                "semantic_identity": {
                    "role_tags": list(candidate.role_tags),
                    "source_components": [
                        item.stable_id for item in candidate.source_components
                    ],
                    "subject_references": [
                        item.stable_id for item in candidate.subject_references
                    ],
                    "target_references": [
                        item.stable_id for item in candidate.target_references
                    ],
                    "semantic_effect_ids": list(candidate.semantic_effect_ids),
                },
                "candidate": _canonical(candidate),
                "transition": _canonical(transition),
                "transition_unresolved_fields": list(
                    transition.unresolved_fields
                ),
                "assessment": _canonical(assessment),
                "component_scores": _canonical(assessment.components),
                "plan_impact": _canonical(annotation.plan_impact),
                "plans": {
                    "obligations_completed": list(
                        annotation.obligations_completed
                    ),
                    "obligations_preserved": list(
                        annotation.obligations_preserved
                    ),
                    "obligations_damaged": list(
                        annotation.obligations_damaged
                    ),
                    "enabled": list(annotation.plans_enabled),
                    "disabled": list(annotation.plans_disabled),
                    "routes_lost": list(
                        annotation.plan_impact.routes_lost
                        if annotation.plan_impact is not None
                        else ()
                    ),
                },
                "portfolio_vector": _canonical(assessment.plan_portfolio),
                "pareto_front": fronts[candidate_id],
                "probe_result": _canonical(probe),
            }
        )
        if candidate_id == result.selected_candidate.candidate_id:
            deciding_level = result.selection_deciding_level
        else:
            deciding_level = explain_assessment_preference(
                selected_assessment,
                assessment,
                posture=result.risk_posture,
            ).deciding_level
        comparisons.append(
            {
                "selected_candidate_id": result.selected_candidate.candidate_id,
                "alternative_candidate_id": candidate_id,
                "deciding_level": deciding_level.value,
            }
        )
    scenario_set = result.strategic_state.opponent_scenarios
    opponent_evidence = (
        {
            "available": False,
            "belief_summary": _canonical(result.strategic_state.belief_summary),
        }
        if scenario_set is None
        else {
            "available": True,
            "scenario_set": _canonical(scenario_set),
            "threat_envelopes": _canonical(
                result.strategic_state.threat_envelopes
            ),
            "control_projection": _canonical(
                result.strategic_state.control_projection
            ),
        }
    )
    fallback = {
        "candidate": _canonical(result.emergency_fallback),
        "generation_report": _canonical(result.generation_report),
        "retention_report": _canonical(result.retention_report),
        "selected_as_fallback": (
            result.selected_candidate.candidate_id
            == result.emergency_fallback.candidate_id
        ),
        "error": None,
    }
    unsigned = {
        "schema_version": HEURISTIC_DECISION_TRACE_VERSION,
        "trace_id": trace_id or result.selected_candidate.candidate_id,
        "baseline_version": result.version,
        "strategic_state_fingerprint": result.strategic_state.fingerprint,
        "prompt_fingerprint": result.generation_report.prompt_fingerprint,
        "selected_candidate_id": result.selected_candidate.candidate_id,
        "selected_indices": list(result.selected_indices),
        "retained_candidates": candidate_rows,
        "comparisons": comparisons,
        "agenda_before": _canonical(agenda_before),
        "agenda_after": _canonical(result.outgoing_agenda),
        "probability_estimates": list(_probability_rows(result)),
        "opponent_scenario_evidence": opponent_evidence,
        "tactical_probe_results": _canonical(result.tactical_probe_results),
        "fallback": fallback,
        "trace_fingerprint": "",
    }
    unsigned["trace_fingerprint"] = _fingerprint(unsigned)
    return HeuristicDecisionTrace.from_data(unsigned)


def read_heuristic_decision_trace(
    value: str | Mapping[str, Any],
) -> HeuristicDecisionTrace | LegacyHeuristicDecisionTrace:
    raw = json.loads(value) if isinstance(value, str) else _json_clone(value)
    if not isinstance(raw, Mapping):
        raise HeuristicTraceError("heuristic trace must be a JSON object")
    version = raw.get("schema_version")
    if version == HEURISTIC_DECISION_TRACE_VERSION:
        return HeuristicDecisionTrace.from_data(raw)
    if version == LEGACY_HEURISTIC_DECISION_TRACE_VERSION:
        return LegacyHeuristicDecisionTrace(data=raw)
    raise HeuristicTraceError("unsupported heuristic decision trace schema")


def write_heuristic_traces_ndjson(
    path: str | Path,
    traces: Sequence[HeuristicDecisionTrace],
) -> None:
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        "".join(trace.to_json() + "\n" for trace in traces),
        encoding="utf-8",
    )


__all__ = [
    "HEURISTIC_DECISION_TRACE_VERSION",
    "LEGACY_HEURISTIC_DECISION_TRACE_VERSION",
    "HeuristicDecisionTrace",
    "HeuristicTraceError",
    "LegacyHeuristicDecisionTrace",
    "build_heuristic_decision_trace",
    "read_heuristic_decision_trace",
    "write_heuristic_traces_ndjson",
]
