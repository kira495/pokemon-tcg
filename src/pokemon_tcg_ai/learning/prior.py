"""Deterministic sparse-linear distillation for variable candidate sets."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from random import Random
from types import MappingProxyType

from .contracts import (
    FEATURE_SCHEMA_VERSION,
    POLICY_PRIOR_MODEL_VERSION,
    CandidateFeatures,
    CandidateScore,
    LearningContractError,
    PolicyExample,
    PolicyPrediction,
    SparseFeatures,
    _require_current_feature_schema_version,
    canonical_fingerprint,
)


@dataclass(frozen=True, kw_only=True)
class PriorTrainingConfig:
    epochs: int = 80
    learning_rate: float = 0.08
    l2: float = 0.0001
    gradient_clip: float = 10.0
    seed: int = 0

    def __post_init__(self) -> None:
        if (
            isinstance(self.epochs, bool)
            or not isinstance(self.epochs, int)
            or self.epochs <= 0
        ):
            raise LearningContractError("prior epochs must be positive")
        for name in ("learning_rate", "l2", "gradient_clip"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise LearningContractError(
                    f"prior {name} must be finite"
                )
        if self.learning_rate <= 0.0:
            raise LearningContractError(
                "prior learning_rate must be positive"
            )
        if self.l2 < 0.0:
            raise LearningContractError("prior l2 must be non-negative")
        if self.gradient_clip <= 0.0:
            raise LearningContractError(
                "prior gradient_clip must be positive"
            )

    def to_data(self) -> dict[str, int | float]:
        return {
            "epochs": self.epochs,
            "learning_rate": float(self.learning_rate),
            "l2": float(self.l2),
            "gradient_clip": float(self.gradient_clip),
            "seed": self.seed,
        }

    @classmethod
    def from_data(cls, raw: Mapping[str, object]) -> PriorTrainingConfig:
        expected = {
            "epochs",
            "learning_rate",
            "l2",
            "gradient_clip",
            "seed",
        }
        if set(raw) != expected:
            raise LearningContractError(
                "prior training config keys differ from its schema"
            )
        return cls(
            epochs=raw["epochs"],
            learning_rate=raw["learning_rate"],
            l2=raw["l2"],
            gradient_clip=raw["gradient_clip"],
            seed=raw["seed"],
        )


def _combined_features(
    context: SparseFeatures,
    candidate: CandidateFeatures,
) -> Mapping[str, float]:
    if candidate.features.schema_version != context.schema_version:
        raise LearningContractError(
            "candidate and context feature schemas must match"
        )
    context_values = context.as_mapping()
    candidate_values = candidate.features.as_mapping()
    combined = dict(context_values)
    for name, value in candidate_values.items():
        combined[name] = combined.get(name, 0.0) + value
    # A context-only linear term is identical for every candidate in one
    # prompt and therefore cancels exactly in the softmax.  Explicit,
    # bounded candidate×context terms are what make the shared prior capable
    # of learning that (for example) an attack role is good near a Prize win
    # but a recovery role is preferable in another state.  Bounds keep raw
    # deck counts and turn numbers from producing unscaled products while the
    # direct sparse features remain available to the model.
    for candidate_name, candidate_value in candidate_values.items():
        bounded_candidate = math.tanh(candidate_value)
        for context_name, context_value in context_values.items():
            interaction = bounded_candidate * math.tanh(context_value)
            if interaction == 0.0:
                continue
            combined[
                "interaction.candidate_context."
                f"{candidate_name}__x__{context_name}"
            ] = interaction
    return MappingProxyType(dict(sorted(combined.items())))


def _softmax(logits: Mapping[str, float]) -> dict[str, float]:
    if not logits:
        raise LearningContractError(
            "policy prediction requires at least one candidate"
        )
    maximum = max(logits.values())
    exponentials = {
        candidate_id: math.exp(logit - maximum)
        for candidate_id, logit in logits.items()
    }
    denominator = sum(exponentials.values())
    return {
        candidate_id: value / denominator
        for candidate_id, value in exponentials.items()
    }


@dataclass(frozen=True, kw_only=True)
class SparseLinearPolicyPrior:
    weights: tuple[tuple[str, float], ...]
    training_dataset_fingerprint: str
    training_config: PriorTrainingConfig
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    model_version: str = POLICY_PRIOR_MODEL_VERSION

    def __post_init__(self) -> None:
        if self.model_version != POLICY_PRIOR_MODEL_VERSION:
            raise LearningContractError(
                "unsupported sparse policy-prior model version"
            )
        _require_current_feature_schema_version(
            self.feature_schema_version,
            owner="policy-prior model",
        )
        if not self.training_dataset_fingerprint:
            raise LearningContractError(
                "policy-prior training dataset fingerprint is required"
            )
        normalized: list[tuple[str, float]] = []
        seen: set[str] = set()
        for name, raw_value in self.weights:
            if not isinstance(name, str) or not name or name in seen:
                raise LearningContractError(
                    "policy-prior weight names must be unique strings"
                )
            if (
                isinstance(raw_value, bool)
                or not isinstance(raw_value, (int, float))
                or not math.isfinite(float(raw_value))
            ):
                raise LearningContractError(
                    f"policy-prior weight {name!r} must be finite"
                )
            seen.add(name)
            value = float(raw_value)
            if value != 0.0:
                normalized.append((name, value))
        object.__setattr__(self, "weights", tuple(sorted(normalized)))

    def weight_mapping(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self.weights))

    def score(
        self,
        context: SparseFeatures,
        candidate: CandidateFeatures,
    ) -> float:
        if context.schema_version != self.feature_schema_version:
            raise LearningContractError(
                "policy-prior feature schema mismatch"
            )
        weights = self.weight_mapping()
        return sum(
            weights.get(name, 0.0) * value
            for name, value in _combined_features(context, candidate).items()
        )

    def predict(
        self,
        context: SparseFeatures,
        candidates: Sequence[CandidateFeatures],
    ) -> PolicyPrediction:
        ordered = tuple(
            sorted(candidates, key=lambda candidate: candidate.candidate_id)
        )
        identifiers = [candidate.candidate_id for candidate in ordered]
        if len(set(identifiers)) != len(identifiers):
            raise LearningContractError(
                "policy prediction candidate IDs must be unique"
            )
        logits = {
            candidate.candidate_id: self.score(context, candidate)
            for candidate in ordered
        }
        probabilities = _softmax(logits)
        scores = tuple(
            CandidateScore(
                candidate_id=candidate_id,
                logit=logits[candidate_id],
                probability=probabilities[candidate_id],
            )
            for candidate_id in sorted(logits)
        )
        ranked = tuple(
            sorted(
                logits,
                key=lambda candidate_id: (
                    -logits[candidate_id],
                    candidate_id,
                ),
            )
        )
        return PolicyPrediction(
            scores=scores,
            ranked_candidate_ids=ranked,
        )


def teacher_probabilities(
    values: Mapping[str, int | float],
    *,
    temperature: float = 1.0,
) -> tuple[tuple[str, float], ...]:
    """Convert valid teacher utilities to a stable soft ranking target."""

    if (
        isinstance(temperature, bool)
        or not isinstance(temperature, (int, float))
        or not math.isfinite(float(temperature))
        or temperature <= 0.0
    ):
        raise LearningContractError(
            "teacher temperature must be a positive finite number"
        )
    logits: dict[str, float] = {}
    for candidate_id, raw_value in values.items():
        if (
            not isinstance(candidate_id, str)
            or not candidate_id
            or isinstance(raw_value, bool)
            or not isinstance(raw_value, (int, float))
            or not math.isfinite(float(raw_value))
        ):
            raise LearningContractError(
                "teacher values require string IDs and finite utilities"
            )
        logits[candidate_id] = float(raw_value) / float(temperature)
    return tuple(sorted(_softmax(logits).items()))


def policy_example_from_teacher_values(
    *,
    example_id: str,
    group_id: str,
    deck_fingerprint: str,
    context: SparseFeatures,
    candidates: Sequence[CandidateFeatures],
    teacher_values: Mapping[str, int | float],
    temperature: float = 1.0,
    trace_fingerprint: str = "",
    weight: float = 1.0,
) -> PolicyExample:
    return PolicyExample(
        example_id=example_id,
        group_id=group_id,
        deck_fingerprint=deck_fingerprint,
        context=context,
        candidates=tuple(candidates),
        target_probabilities=teacher_probabilities(
            teacher_values,
            temperature=temperature,
        ),
        trace_fingerprint=trace_fingerprint,
        weight=weight,
    )


def _derived_dataset_fingerprint(
    examples: Sequence[PolicyExample],
) -> str:
    return canonical_fingerprint(
        [example.to_data() for example in sorted(
            examples,
            key=lambda item: item.example_id,
        )]
    )


def train_policy_prior(
    examples: Sequence[PolicyExample],
    *,
    config: PriorTrainingConfig | None = None,
    dataset_fingerprint: str | None = None,
) -> SparseLinearPolicyPrior:
    """Fit one shared candidate scorer with deterministic seeded SGD."""

    ordered_examples = tuple(
        sorted(examples, key=lambda example: example.example_id)
    )
    if not ordered_examples:
        raise LearningContractError(
            "policy-prior training requires at least one example"
        )
    feature_schema = ordered_examples[0].feature_schema_version
    if any(
        example.feature_schema_version != feature_schema
        for example in ordered_examples
    ):
        raise LearningContractError(
            "policy-prior examples use different feature schemas"
        )
    identifiers = [example.example_id for example in ordered_examples]
    if len(set(identifiers)) != len(identifiers):
        raise LearningContractError(
            "policy-prior example IDs must be unique"
        )

    resolved_config = config or PriorTrainingConfig()
    rng = Random(resolved_config.seed)
    weights: dict[str, float] = {}

    for _ in range(resolved_config.epochs):
        epoch_examples = list(ordered_examples)
        rng.shuffle(epoch_examples)
        for example in epoch_examples:
            candidate_features = {
                candidate.candidate_id: _combined_features(
                    example.context,
                    candidate,
                )
                for candidate in example.candidates
            }
            logits = {
                candidate_id: sum(
                    weights.get(name, 0.0) * value
                    for name, value in features.items()
                )
                for candidate_id, features in candidate_features.items()
            }
            probabilities = _softmax(logits)
            targets = example.target_mapping()
            gradient: dict[str, float] = {}
            for candidate_id in sorted(candidate_features):
                error = (
                    probabilities[candidate_id] - targets[candidate_id]
                ) * example.weight
                for name, value in candidate_features[candidate_id].items():
                    gradient[name] = (
                        gradient.get(name, 0.0) + error * value
                    )

            if resolved_config.l2:
                shrink = 1.0 - (
                    resolved_config.learning_rate * resolved_config.l2
                )
                for name in tuple(weights):
                    weights[name] *= shrink
            for name in sorted(gradient):
                clipped = max(
                    -resolved_config.gradient_clip,
                    min(resolved_config.gradient_clip, gradient[name]),
                )
                weights[name] = weights.get(name, 0.0) - (
                    resolved_config.learning_rate * clipped
                )

    return SparseLinearPolicyPrior(
        weights=tuple(weights.items()),
        training_dataset_fingerprint=(
            dataset_fingerprint
            or _derived_dataset_fingerprint(ordered_examples)
        ),
        training_config=resolved_config,
        feature_schema_version=feature_schema,
    )


__all__ = [
    "PriorTrainingConfig",
    "SparseLinearPolicyPrior",
    "policy_example_from_teacher_values",
    "teacher_probabilities",
    "train_policy_prior",
]
