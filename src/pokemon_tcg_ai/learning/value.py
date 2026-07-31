"""Deterministic sparse leaf value fitting and isotonic calibration."""

from __future__ import annotations

import bisect
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from random import Random
from types import MappingProxyType

from .contracts import (
    FEATURE_SCHEMA_VERSION,
    ISOTONIC_CALIBRATION_VERSION,
    VALUE_MODEL_VERSION,
    LearningContractError,
    SparseFeatures,
    ValueExample,
    ValuePrediction,
    _require_current_feature_schema_version,
    canonical_fingerprint,
)


@dataclass(frozen=True, kw_only=True)
class ValueTrainingConfig:
    epochs: int = 120
    learning_rate: float = 0.04
    l2: float = 0.0001
    gradient_clip: float = 10.0
    seed: int = 0
    minimum_calibration_samples: int = 2

    def __post_init__(self) -> None:
        if (
            isinstance(self.epochs, bool)
            or not isinstance(self.epochs, int)
            or self.epochs <= 0
        ):
            raise LearningContractError("value epochs must be positive")
        if (
            isinstance(self.minimum_calibration_samples, bool)
            or not isinstance(self.minimum_calibration_samples, int)
            or self.minimum_calibration_samples < 2
        ):
            raise LearningContractError(
                "minimum_calibration_samples must be at least two"
            )
        for name in ("learning_rate", "l2", "gradient_clip"):
            value = getattr(self, name)
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise LearningContractError(
                    f"value {name} must be finite"
                )
        if self.learning_rate <= 0.0:
            raise LearningContractError(
                "value learning_rate must be positive"
            )
        if self.l2 < 0.0:
            raise LearningContractError("value l2 must be non-negative")
        if self.gradient_clip <= 0.0:
            raise LearningContractError(
                "value gradient_clip must be positive"
            )

    def to_data(self) -> dict[str, int | float]:
        return {
            "epochs": self.epochs,
            "learning_rate": float(self.learning_rate),
            "l2": float(self.l2),
            "gradient_clip": float(self.gradient_clip),
            "seed": self.seed,
            "minimum_calibration_samples": (
                self.minimum_calibration_samples
            ),
        }

    @classmethod
    def from_data(cls, raw: Mapping[str, object]) -> ValueTrainingConfig:
        expected = {
            "epochs",
            "learning_rate",
            "l2",
            "gradient_clip",
            "seed",
            "minimum_calibration_samples",
        }
        if set(raw) != expected:
            raise LearningContractError(
                "value training config keys differ from its schema"
            )
        return cls(
            epochs=raw["epochs"],
            learning_rate=raw["learning_rate"],
            l2=raw["l2"],
            gradient_clip=raw["gradient_clip"],
            seed=raw["seed"],
            minimum_calibration_samples=raw[
                "minimum_calibration_samples"
            ],
        )


@dataclass(frozen=True, kw_only=True)
class IsotonicCalibration:
    """Monotone step mapping from raw utility to empirical win probability."""

    thresholds: tuple[float, ...]
    probabilities: tuple[float, ...]
    sample_count: int
    group_fingerprint: str
    version: str = ISOTONIC_CALIBRATION_VERSION

    def __post_init__(self) -> None:
        if self.version != ISOTONIC_CALIBRATION_VERSION:
            raise LearningContractError(
                "unsupported isotonic calibration version"
            )
        if (
            not self.thresholds
            or len(self.thresholds) != len(self.probabilities)
        ):
            raise LearningContractError(
                "isotonic thresholds and probabilities must align"
            )
        if (
            isinstance(self.sample_count, bool)
            or not isinstance(self.sample_count, int)
            or self.sample_count < len(self.thresholds)
        ):
            raise LearningContractError(
                "isotonic sample count is inconsistent"
            )
        previous_threshold = -math.inf
        previous_probability = -math.inf
        for threshold, probability in zip(
            self.thresholds,
            self.probabilities,
            strict=True,
        ):
            if (
                isinstance(threshold, bool)
                or not isinstance(threshold, (int, float))
                or not math.isfinite(float(threshold))
                or float(threshold) <= previous_threshold
            ):
                raise LearningContractError(
                    "isotonic thresholds must be finite and increasing"
                )
            if (
                isinstance(probability, bool)
                or not isinstance(probability, (int, float))
                or not math.isfinite(float(probability))
                or not 0.0 <= float(probability) <= 1.0
                or float(probability) < previous_probability
            ):
                raise LearningContractError(
                    "isotonic probabilities must be monotone in [0, 1]"
                )
            previous_threshold = float(threshold)
            previous_probability = float(probability)
        object.__setattr__(
            self,
            "thresholds",
            tuple(float(value) for value in self.thresholds),
        )
        object.__setattr__(
            self,
            "probabilities",
            tuple(float(value) for value in self.probabilities),
        )
        if not self.group_fingerprint:
            raise LearningContractError(
                "isotonic calibration group fingerprint is required"
            )

    def predict(self, raw_utility: float) -> float:
        if not math.isfinite(raw_utility):
            raise LearningContractError(
                "raw utility must be finite for calibration"
            )
        index = bisect.bisect_left(self.thresholds, raw_utility)
        if index >= len(self.probabilities):
            index = len(self.probabilities) - 1
        return self.probabilities[index]

    def to_data(self) -> dict[str, object]:
        return {
            "version": self.version,
            "thresholds": list(self.thresholds),
            "probabilities": list(self.probabilities),
            "sample_count": self.sample_count,
            "group_fingerprint": self.group_fingerprint,
        }

    @classmethod
    def from_data(cls, raw: object) -> IsotonicCalibration:
        if not isinstance(raw, Mapping):
            raise LearningContractError(
                "isotonic calibration must be an object"
            )
        expected = {
            "version",
            "thresholds",
            "probabilities",
            "sample_count",
            "group_fingerprint",
        }
        if set(raw) != expected:
            raise LearningContractError(
                "isotonic calibration keys differ from its schema"
            )
        if not isinstance(raw["thresholds"], list) or not isinstance(
            raw["probabilities"],
            list,
        ):
            raise LearningContractError(
                "isotonic thresholds and probabilities must be lists"
            )
        return cls(
            version=raw["version"],
            thresholds=tuple(raw["thresholds"]),
            probabilities=tuple(raw["probabilities"]),
            sample_count=raw["sample_count"],
            group_fingerprint=raw["group_fingerprint"],
        )


def fit_isotonic_calibration(
    raw_utilities: Sequence[int | float],
    outcomes: Sequence[int | float],
    *,
    weights: Sequence[int | float] | None = None,
    group_fingerprint: str | None = None,
) -> IsotonicCalibration:
    """Fit pool-adjacent-violators calibration without external packages."""

    if len(raw_utilities) != len(outcomes) or not raw_utilities:
        raise LearningContractError(
            "isotonic raw utilities and outcomes must align and be non-empty"
        )
    resolved_weights = (
        tuple(1.0 for _ in raw_utilities)
        if weights is None
        else tuple(float(value) for value in weights)
    )
    if len(resolved_weights) != len(raw_utilities):
        raise LearningContractError(
            "isotonic weights must align with samples"
        )

    samples: list[tuple[float, float, float]] = []
    for raw, outcome, weight in zip(
        raw_utilities,
        outcomes,
        resolved_weights,
        strict=True,
    ):
        if (
            isinstance(raw, bool)
            or not isinstance(raw, (int, float))
            or not math.isfinite(float(raw))
        ):
            raise LearningContractError(
                "isotonic raw utilities must be finite"
            )
        if (
            isinstance(outcome, bool)
            or not isinstance(outcome, (int, float))
            or not math.isfinite(float(outcome))
            or not 0.0 <= float(outcome) <= 1.0
        ):
            raise LearningContractError(
                "isotonic outcomes must be in [0, 1]"
            )
        if not math.isfinite(weight) or weight <= 0.0:
            raise LearningContractError(
                "isotonic weights must be positive and finite"
            )
        samples.append((float(raw), float(outcome), weight))
    samples.sort()

    # First collapse tied raw predictions so identical inputs always map to
    # the same calibrated probability.
    tied: list[list[float]] = []
    for raw, outcome, weight in samples:
        if tied and tied[-1][0] == raw:
            tied[-1][2] += weight
            tied[-1][3] += outcome * weight
        else:
            tied.append([raw, raw, weight, outcome * weight])

    # Blocks are [lower score, upper score, weight, positive mass].
    blocks: list[list[float]] = []
    for block in tied:
        blocks.append(block)
        while (
            len(blocks) >= 2
            and blocks[-2][3] / blocks[-2][2]
            > blocks[-1][3] / blocks[-1][2]
        ):
            right = blocks.pop()
            left = blocks.pop()
            blocks.append(
                [
                    left[0],
                    right[1],
                    left[2] + right[2],
                    left[3] + right[3],
                ]
            )

    thresholds = tuple(block[1] for block in blocks)
    probabilities = tuple(block[3] / block[2] for block in blocks)
    resolved_group_fingerprint = (
        group_fingerprint
        or canonical_fingerprint(
            [
                [raw, outcome, weight]
                for raw, outcome, weight in samples
            ]
        )
    )
    return IsotonicCalibration(
        thresholds=thresholds,
        probabilities=probabilities,
        sample_count=len(samples),
        group_fingerprint=resolved_group_fingerprint,
    )


@dataclass(frozen=True, kw_only=True)
class SparseLinearLeafValue:
    weights: tuple[tuple[str, float], ...]
    bias: float
    calibration: IsotonicCalibration | None
    training_dataset_fingerprint: str
    training_config: ValueTrainingConfig
    feature_schema_version: str = FEATURE_SCHEMA_VERSION
    model_version: str = VALUE_MODEL_VERSION

    def __post_init__(self) -> None:
        if self.model_version != VALUE_MODEL_VERSION:
            raise LearningContractError(
                "unsupported sparse leaf-value model version"
            )
        _require_current_feature_schema_version(
            self.feature_schema_version,
            owner="leaf-value model",
        )
        if not self.training_dataset_fingerprint:
            raise LearningContractError(
                "leaf-value training dataset fingerprint is required"
            )
        if (
            isinstance(self.bias, bool)
            or not isinstance(self.bias, (int, float))
            or not math.isfinite(float(self.bias))
        ):
            raise LearningContractError("leaf-value bias must be finite")
        object.__setattr__(self, "bias", float(self.bias))

        normalized: list[tuple[str, float]] = []
        seen: set[str] = set()
        for name, raw_value in self.weights:
            if not isinstance(name, str) or not name or name in seen:
                raise LearningContractError(
                    "leaf-value weight names must be unique strings"
                )
            if (
                isinstance(raw_value, bool)
                or not isinstance(raw_value, (int, float))
                or not math.isfinite(float(raw_value))
            ):
                raise LearningContractError(
                    f"leaf-value weight {name!r} must be finite"
                )
            seen.add(name)
            value = float(raw_value)
            if value != 0.0:
                normalized.append((name, value))
        object.__setattr__(self, "weights", tuple(sorted(normalized)))

    def weight_mapping(self) -> Mapping[str, float]:
        return MappingProxyType(dict(self.weights))

    def raw_utility(self, features: SparseFeatures) -> float:
        if features.schema_version != self.feature_schema_version:
            raise LearningContractError(
                "leaf-value feature schema mismatch"
            )
        linear = self.bias + features.dot(self.weight_mapping())
        return math.tanh(linear)

    def evaluate(
        self,
        features: SparseFeatures,
        *,
        terminal_utility: float | None = None,
    ) -> ValuePrediction:
        """Evaluate a leaf, with exact terminal decoding taking precedence."""

        if terminal_utility is not None:
            if (
                isinstance(terminal_utility, bool)
                or not isinstance(terminal_utility, (int, float))
                or not math.isfinite(float(terminal_utility))
                or not -1.0 <= float(terminal_utility) <= 1.0
            ):
                raise LearningContractError(
                    "terminal utility must be finite and in [-1, 1]"
                )
            utility = float(terminal_utility)
            return ValuePrediction(
                raw_utility=utility,
                calibrated_win_probability=(utility + 1.0) / 2.0,
                confidence=1.0,
                terminal=True,
                diagnostics=("terminal_precedence",),
            )

        utility = self.raw_utility(features)
        probability = (
            self.calibration.predict(utility)
            if self.calibration is not None
            else None
        )
        return ValuePrediction(
            raw_utility=utility,
            calibrated_win_probability=probability,
            confidence=1.0 if probability is not None else 0.5,
            terminal=False,
            diagnostics=(
                ()
                if probability is not None
                else ("uncalibrated_value",)
            ),
        )


def _derived_dataset_fingerprint(
    training_examples: Sequence[ValueExample],
    calibration_examples: Sequence[ValueExample],
) -> str:
    return canonical_fingerprint(
        {
            "training": [
                example.to_data()
                for example in sorted(
                    training_examples,
                    key=lambda item: item.example_id,
                )
            ],
            "calibration": [
                example.to_data()
                for example in sorted(
                    calibration_examples,
                    key=lambda item: item.example_id,
                )
            ],
        }
    )


def train_leaf_value(
    training_examples: Sequence[ValueExample],
    calibration_examples: Sequence[ValueExample],
    *,
    config: ValueTrainingConfig | None = None,
    dataset_fingerprint: str | None = None,
) -> SparseLinearLeafValue:
    """Fit a shared leaf utility and calibrate on disjoint terminal groups."""

    training = tuple(
        sorted(training_examples, key=lambda example: example.example_id)
    )
    calibration = tuple(
        sorted(calibration_examples, key=lambda example: example.example_id)
    )
    if not training:
        raise LearningContractError(
            "leaf-value training requires at least one training example"
        )
    resolved_config = config or ValueTrainingConfig()
    if len(calibration) < resolved_config.minimum_calibration_samples:
        raise LearningContractError(
            "insufficient disjoint terminal examples for calibration"
        )

    all_examples = (*training, *calibration)
    identifiers = [example.example_id for example in all_examples]
    if len(set(identifiers)) != len(identifiers):
        raise LearningContractError(
            "value training and calibration IDs must be disjoint"
        )
    training_groups = {example.group_id for example in training}
    calibration_groups = {example.group_id for example in calibration}
    overlap = training_groups.intersection(calibration_groups)
    if overlap:
        raise LearningContractError(
            "value calibration groups must be disjoint from training groups"
        )
    if any(example.terminal_outcome is None for example in calibration):
        raise LearningContractError(
            "calibration examples require eventual terminal outcomes"
        )
    feature_schema = training[0].feature_schema_version
    if any(
        example.feature_schema_version != feature_schema
        for example in all_examples
    ):
        raise LearningContractError(
            "value examples use different feature schemas"
        )

    rng = Random(resolved_config.seed)
    weights: dict[str, float] = {}
    bias = 0.0
    for _ in range(resolved_config.epochs):
        epoch_examples = list(training)
        rng.shuffle(epoch_examples)
        for example in epoch_examples:
            features = example.features.as_mapping()
            linear = bias + sum(
                weights.get(name, 0.0) * value
                for name, value in features.items()
            )
            prediction = math.tanh(linear)
            derivative = (
                (prediction - example.target_utility)
                * (1.0 - prediction * prediction)
                * example.weight
            )
            clipped_bias = max(
                -resolved_config.gradient_clip,
                min(resolved_config.gradient_clip, derivative),
            )
            bias -= resolved_config.learning_rate * clipped_bias

            if resolved_config.l2:
                shrink = 1.0 - (
                    resolved_config.learning_rate * resolved_config.l2
                )
                for name in tuple(weights):
                    weights[name] *= shrink
            for name, value in features.items():
                gradient = derivative * value
                clipped = max(
                    -resolved_config.gradient_clip,
                    min(resolved_config.gradient_clip, gradient),
                )
                weights[name] = weights.get(name, 0.0) - (
                    resolved_config.learning_rate * clipped
                )

    uncalibrated = SparseLinearLeafValue(
        weights=tuple(weights.items()),
        bias=bias,
        calibration=None,
        training_dataset_fingerprint=(
            dataset_fingerprint
            or _derived_dataset_fingerprint(training, calibration)
        ),
        training_config=resolved_config,
        feature_schema_version=feature_schema,
    )
    raw_utilities = tuple(
        uncalibrated.raw_utility(example.features)
        for example in calibration
    )
    outcomes = tuple(
        (example.terminal_outcome + 1.0) / 2.0
        for example in calibration
        if example.terminal_outcome is not None
    )
    group_fingerprint = canonical_fingerprint(
        sorted(calibration_groups)
    )
    fitted_calibration = fit_isotonic_calibration(
        raw_utilities,
        outcomes,
        weights=tuple(example.weight for example in calibration),
        group_fingerprint=group_fingerprint,
    )
    return replace(uncalibrated, calibration=fitted_calibration)


__all__ = [
    "IsotonicCalibration",
    "SparseLinearLeafValue",
    "ValueTrainingConfig",
    "fit_isotonic_calibration",
    "train_leaf_value",
]
