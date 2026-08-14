"""Versioned, immutable contracts for shared heuristic/search learning.

The learning layer deliberately consumes sparse structural features rather
than deck identifiers.  Deck fingerprints remain dataset metadata so complete
decks can be held out without becoming behavioral model inputs.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any, Mapping


FEATURE_SCHEMA_VERSION = "shared-structural-features.v4"
LEGACY_FEATURE_SCHEMA_VERSIONS = frozenset(
    {"shared-structural-features.v1", "shared-structural-features.v3"}
)
LEARNING_EXAMPLE_SCHEMA_VERSION = "learning-example.v1"
DATASET_SCHEMA_VERSION = "learning-dataset.v1"
DATASET_MANIFEST_SCHEMA_VERSION = "learning-dataset-manifest.v1"
POLICY_PRIOR_MODEL_VERSION = "sparse-linear-policy-prior.v3"
VALUE_MODEL_VERSION = "sparse-linear-leaf-value.v1"
ISOTONIC_CALIBRATION_VERSION = "isotonic-pav.v1"
MODEL_ARTIFACT_SCHEMA_VERSION = "learning-model-artifact.v1"


class LearningContractError(ValueError):
    """Raised when versioned learning data violates its public contract."""


def _require_current_feature_schema_version(
    value: object,
    *,
    owner: str,
) -> None:
    """Reject every feature schema except the runtime's exact current one."""

    if (
        isinstance(value, str)
        and value in LEGACY_FEATURE_SCHEMA_VERSIONS
    ):
        raise LearningContractError(
            f"{owner} feature schema {value!r} is legacy v1; re-encode "
            f"features with {FEATURE_SCHEMA_VERSION!r}"
        )
    if value != FEATURE_SCHEMA_VERSION:
        raise LearningContractError(
            f"{owner} feature schema {value!r} is unsupported; expected "
            f"{FEATURE_SCHEMA_VERSION!r}"
        )


def _json_data(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Mapping):
        return {
            str(key): _json_data(item)
            for key, item in sorted(value.items(), key=lambda pair: str(pair[0]))
        }
    if isinstance(value, (tuple, list)):
        return [_json_data(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_json_data(item) for item in value), key=repr)
    return value


def canonical_json(value: Any) -> str:
    """Serialize JSON-shaped learning data deterministically."""

    return json.dumps(
        _json_data(value),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    )


def canonical_fingerprint(value: Any) -> str:
    """Return a lowercase SHA-256 over :func:`canonical_json`."""

    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _finite_number(value: object, field_name: str) -> float:
    if (
        isinstance(value, bool)
        or not isinstance(value, (int, float))
        or not math.isfinite(float(value))
    ):
        raise LearningContractError(
            f"{field_name} must be a finite number, got {value!r}"
        )
    return float(value)


@dataclass(frozen=True, kw_only=True)
class SparseFeatures:
    """A canonical sparse vector with explicit missingness.

    Missing feature names are expanded as ``missing.<name> = 1`` for model
    consumption.  They are kept separate in serialized data so absence cannot
    be confused with an observed zero.
    """

    values: tuple[tuple[str, float], ...] = ()
    missing: tuple[str, ...] = ()
    schema_version: str = FEATURE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        _require_current_feature_schema_version(
            self.schema_version,
            owner="sparse features",
        )

        normalized: list[tuple[str, float]] = []
        seen: set[str] = set()
        for raw_name, raw_value in self.values:
            if not isinstance(raw_name, str) or not raw_name:
                raise LearningContractError(
                    "feature names must be non-empty strings"
                )
            if raw_name in seen:
                raise LearningContractError(
                    f"duplicate sparse feature {raw_name!r}"
                )
            seen.add(raw_name)
            value = _finite_number(raw_value, f"feature {raw_name!r}")
            if value != 0.0:
                normalized.append((raw_name, value))

        if any(
            not isinstance(name, str) or not name
            for name in self.missing
        ):
            raise LearningContractError(
                "missing feature names must be non-empty strings"
            )
        missing = tuple(sorted(set(self.missing)))
        overlap = seen.intersection(missing)
        if overlap:
            raise LearningContractError(
                "features cannot be both observed and missing: "
                + ", ".join(sorted(overlap))
            )

        object.__setattr__(self, "values", tuple(sorted(normalized)))
        object.__setattr__(self, "missing", missing)

    @classmethod
    def from_mapping(
        cls,
        values: Mapping[str, int | float] | None = None,
        *,
        missing: tuple[str, ...] = (),
        schema_version: str = FEATURE_SCHEMA_VERSION,
    ) -> SparseFeatures:
        return cls(
            values=tuple((name, value) for name, value in (values or {}).items()),
            missing=missing,
            schema_version=schema_version,
        )

    def as_mapping(self, *, include_missing: bool = True) -> Mapping[str, float]:
        values = dict(self.values)
        if include_missing:
            values.update(
                {f"missing.{name}": 1.0 for name in self.missing}
            )
        return MappingProxyType(dict(sorted(values.items())))

    def value(self, name: str, default: float = 0.0) -> float:
        return dict(self.values).get(name, default)

    def dot(self, weights: Mapping[str, float]) -> float:
        return sum(
            weights.get(name, 0.0) * value
            for name, value in self.as_mapping().items()
        )

    def combine(self, *others: SparseFeatures) -> SparseFeatures:
        values = dict(self.values)
        missing = set(self.missing)
        for other in others:
            if other.schema_version != self.schema_version:
                raise LearningContractError(
                    "cannot combine different feature schema versions"
                )
            for name, value in other.values:
                values[name] = values.get(name, 0.0) + value
            missing.update(other.missing)
        missing.difference_update(values)
        return SparseFeatures.from_mapping(
            values,
            missing=tuple(missing),
            schema_version=self.schema_version,
        )

    def prefixed(self, prefix: str) -> SparseFeatures:
        if not prefix:
            raise LearningContractError("feature prefix must not be empty")
        normalized = prefix if prefix.endswith(".") else prefix + "."
        return SparseFeatures(
            values=tuple(
                (normalized + name, value) for name, value in self.values
            ),
            missing=tuple(normalized + name for name in self.missing),
            schema_version=self.schema_version,
        )

    def to_data(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "values": [[name, value] for name, value in self.values],
            "missing": list(self.missing),
        }

    @classmethod
    def from_data(cls, raw: object) -> SparseFeatures:
        if not isinstance(raw, Mapping):
            raise LearningContractError("sparse features must be an object")
        expected = {"schema_version", "values", "missing"}
        if set(raw) != expected:
            raise LearningContractError(
                "sparse feature keys differ from the versioned schema"
            )
        values = raw["values"]
        missing = raw["missing"]
        if not isinstance(values, list) or not isinstance(missing, list):
            raise LearningContractError(
                "sparse feature values and missing masks must be lists"
            )
        parsed_values: list[tuple[str, float]] = []
        for item in values:
            if not isinstance(item, list) or len(item) != 2:
                raise LearningContractError(
                    "each sparse feature must be [name, value]"
                )
            parsed_values.append((item[0], item[1]))
        return cls(
            values=tuple(parsed_values),
            missing=tuple(missing),
            schema_version=raw["schema_version"],
        )

    @property
    def fingerprint(self) -> str:
        return canonical_fingerprint(self.to_data())


@dataclass(frozen=True, kw_only=True)
class CandidateFeatures:
    candidate_id: str
    features: SparseFeatures

    def __post_init__(self) -> None:
        if (
            not isinstance(self.candidate_id, str)
            or not self.candidate_id
        ):
            raise LearningContractError("candidate_id must not be empty")

    def to_data(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "features": self.features.to_data(),
        }

    @classmethod
    def from_data(cls, raw: object) -> CandidateFeatures:
        if not isinstance(raw, Mapping) or set(raw) != {
            "candidate_id",
            "features",
        }:
            raise LearningContractError(
                "candidate feature keys differ from the versioned schema"
            )
        return cls(
            candidate_id=raw["candidate_id"],
            features=SparseFeatures.from_data(raw["features"]),
        )


@dataclass(frozen=True, kw_only=True)
class PolicyExample:
    """One variable-candidate policy-distillation example."""

    example_id: str
    group_id: str
    deck_fingerprint: str
    context: SparseFeatures
    candidates: tuple[CandidateFeatures, ...]
    target_probabilities: tuple[tuple[str, float], ...]
    trace_fingerprint: str = ""
    weight: float = 1.0
    schema_version: str = LEARNING_EXAMPLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != LEARNING_EXAMPLE_SCHEMA_VERSION:
            raise LearningContractError(
                "unsupported policy example schema"
            )
        if not self.example_id or not self.group_id:
            raise LearningContractError(
                "policy example_id and group_id are required"
            )
        if not self.deck_fingerprint:
            raise LearningContractError(
                "deck_fingerprint is required as split metadata"
            )
        weight = _finite_number(self.weight, "policy example weight")
        if weight <= 0.0:
            raise LearningContractError(
                "policy example weight must be positive"
            )
        object.__setattr__(self, "weight", weight)

        candidates = tuple(
            sorted(self.candidates, key=lambda item: item.candidate_id)
        )
        candidate_ids = tuple(item.candidate_id for item in candidates)
        if not candidates or len(set(candidate_ids)) != len(candidate_ids):
            raise LearningContractError(
                "policy candidates must be non-empty and uniquely identified"
            )
        for candidate in candidates:
            if candidate.features.schema_version != self.context.schema_version:
                raise LearningContractError(
                    "context and candidate feature schemas must match"
                )

        targets: dict[str, float] = {}
        for candidate_id, raw_probability in self.target_probabilities:
            if not isinstance(candidate_id, str) or not candidate_id:
                raise LearningContractError(
                    "policy target IDs must be non-empty strings"
                )
            if candidate_id in targets:
                raise LearningContractError(
                    f"duplicate policy target {candidate_id!r}"
                )
            probability = _finite_number(
                raw_probability,
                f"target probability for {candidate_id!r}",
            )
            if probability < 0.0:
                raise LearningContractError(
                    "target probabilities must be non-negative"
                )
            targets[candidate_id] = probability
        if set(targets) != set(candidate_ids):
            raise LearningContractError(
                "policy target IDs must exactly match candidate IDs"
            )
        total = sum(targets.values())
        if total <= 0.0:
            raise LearningContractError(
                "policy target probabilities must have positive mass"
            )
        normalized_targets = tuple(
            sorted(
                (
                    candidate_id,
                    probability / total,
                )
                for candidate_id, probability in targets.items()
            )
        )
        object.__setattr__(self, "candidates", candidates)
        object.__setattr__(
            self,
            "target_probabilities",
            normalized_targets,
        )

    @property
    def feature_schema_version(self) -> str:
        return self.context.schema_version

    def target_mapping(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self.target_probabilities))

    def to_data(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "example_id": self.example_id,
            "group_id": self.group_id,
            "deck_fingerprint": self.deck_fingerprint,
            "trace_fingerprint": self.trace_fingerprint,
            "weight": self.weight,
            "context": self.context.to_data(),
            "candidates": [
                candidate.to_data() for candidate in self.candidates
            ],
            "target_probabilities": [
                [candidate_id, probability]
                for candidate_id, probability in self.target_probabilities
            ],
        }

    @classmethod
    def from_data(cls, raw: object) -> PolicyExample:
        if not isinstance(raw, Mapping):
            raise LearningContractError("policy example must be an object")
        expected = {
            "schema_version",
            "example_id",
            "group_id",
            "deck_fingerprint",
            "trace_fingerprint",
            "weight",
            "context",
            "candidates",
            "target_probabilities",
        }
        if set(raw) != expected:
            raise LearningContractError(
                "policy example keys differ from the versioned schema"
            )
        if raw["schema_version"] != LEARNING_EXAMPLE_SCHEMA_VERSION:
            raise LearningContractError("unsupported policy example schema")
        candidates = raw["candidates"]
        targets = raw["target_probabilities"]
        if not isinstance(candidates, list) or not isinstance(targets, list):
            raise LearningContractError(
                "policy candidates and targets must be lists"
            )
        parsed_targets: list[tuple[str, float]] = []
        for item in targets:
            if not isinstance(item, list) or len(item) != 2:
                raise LearningContractError(
                    "each policy target must be [candidate_id, probability]"
                )
            parsed_targets.append((item[0], item[1]))
        return cls(
            schema_version=raw["schema_version"],
            example_id=raw["example_id"],
            group_id=raw["group_id"],
            deck_fingerprint=raw["deck_fingerprint"],
            trace_fingerprint=raw["trace_fingerprint"],
            weight=raw["weight"],
            context=SparseFeatures.from_data(raw["context"]),
            candidates=tuple(
                CandidateFeatures.from_data(item) for item in candidates
            ),
            target_probabilities=tuple(parsed_targets),
        )


@dataclass(frozen=True, kw_only=True)
class ValueExample:
    """One nonterminal leaf target with an optional eventual outcome."""

    example_id: str
    group_id: str
    deck_fingerprint: str
    features: SparseFeatures
    target_utility: float
    terminal_outcome: float | None = None
    trace_fingerprint: str = ""
    phase: str = "unknown"
    weight: float = 1.0
    schema_version: str = LEARNING_EXAMPLE_SCHEMA_VERSION

    def __post_init__(self) -> None:
        if self.schema_version != LEARNING_EXAMPLE_SCHEMA_VERSION:
            raise LearningContractError(
                "unsupported value example schema"
            )
        if not self.example_id or not self.group_id:
            raise LearningContractError(
                "value example_id and group_id are required"
            )
        if not self.deck_fingerprint:
            raise LearningContractError(
                "deck_fingerprint is required as split metadata"
            )
        target = _finite_number(self.target_utility, "target utility")
        if not -1.0 <= target <= 1.0:
            raise LearningContractError(
                "target utility must be in [-1, 1]"
            )
        object.__setattr__(self, "target_utility", target)
        if self.terminal_outcome is not None:
            outcome = _finite_number(
                self.terminal_outcome,
                "terminal outcome",
            )
            if not -1.0 <= outcome <= 1.0:
                raise LearningContractError(
                    "terminal outcome must be in [-1, 1]"
                )
            object.__setattr__(self, "terminal_outcome", outcome)
        weight = _finite_number(self.weight, "value example weight")
        if weight <= 0.0:
            raise LearningContractError(
                "value example weight must be positive"
            )
        object.__setattr__(self, "weight", weight)
        if not isinstance(self.phase, str) or not self.phase:
            raise LearningContractError("value phase must not be empty")

    @property
    def feature_schema_version(self) -> str:
        return self.features.schema_version

    def to_data(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "example_id": self.example_id,
            "group_id": self.group_id,
            "deck_fingerprint": self.deck_fingerprint,
            "trace_fingerprint": self.trace_fingerprint,
            "phase": self.phase,
            "weight": self.weight,
            "target_utility": self.target_utility,
            "terminal_outcome": self.terminal_outcome,
            "features": self.features.to_data(),
        }

    @classmethod
    def from_data(cls, raw: object) -> ValueExample:
        if not isinstance(raw, Mapping):
            raise LearningContractError("value example must be an object")
        expected = {
            "schema_version",
            "example_id",
            "group_id",
            "deck_fingerprint",
            "trace_fingerprint",
            "phase",
            "weight",
            "target_utility",
            "terminal_outcome",
            "features",
        }
        if set(raw) != expected:
            raise LearningContractError(
                "value example keys differ from the versioned schema"
            )
        if raw["schema_version"] != LEARNING_EXAMPLE_SCHEMA_VERSION:
            raise LearningContractError("unsupported value example schema")
        return cls(
            schema_version=raw["schema_version"],
            example_id=raw["example_id"],
            group_id=raw["group_id"],
            deck_fingerprint=raw["deck_fingerprint"],
            trace_fingerprint=raw["trace_fingerprint"],
            phase=raw["phase"],
            weight=raw["weight"],
            target_utility=raw["target_utility"],
            terminal_outcome=raw["terminal_outcome"],
            features=SparseFeatures.from_data(raw["features"]),
        )


@dataclass(frozen=True, kw_only=True)
class CandidateScore:
    candidate_id: str
    logit: float
    probability: float


@dataclass(frozen=True, kw_only=True)
class PolicyPrediction:
    scores: tuple[CandidateScore, ...]
    ranked_candidate_ids: tuple[str, ...]

    def probability_for(self, candidate_id: str) -> float:
        for score in self.scores:
            if score.candidate_id == candidate_id:
                return score.probability
        raise KeyError(candidate_id)


@dataclass(frozen=True, kw_only=True)
class ValuePrediction:
    raw_utility: float
    calibrated_win_probability: float | None
    confidence: float
    terminal: bool
    diagnostics: tuple[str, ...] = ()


__all__ = [
    "CandidateFeatures",
    "CandidateScore",
    "DATASET_MANIFEST_SCHEMA_VERSION",
    "DATASET_SCHEMA_VERSION",
    "FEATURE_SCHEMA_VERSION",
    "ISOTONIC_CALIBRATION_VERSION",
    "LEGACY_FEATURE_SCHEMA_VERSIONS",
    "LEARNING_EXAMPLE_SCHEMA_VERSION",
    "LearningContractError",
    "MODEL_ARTIFACT_SCHEMA_VERSION",
    "POLICY_PRIOR_MODEL_VERSION",
    "PolicyExample",
    "PolicyPrediction",
    "SparseFeatures",
    "VALUE_MODEL_VERSION",
    "ValueExample",
    "ValuePrediction",
    "canonical_fingerprint",
    "canonical_json",
]
