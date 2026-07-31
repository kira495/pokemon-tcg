"""Canonical, content-addressed policy-prior and leaf-value artifacts."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Mapping

from .contracts import (
    FEATURE_SCHEMA_VERSION,
    MODEL_ARTIFACT_SCHEMA_VERSION,
    POLICY_PRIOR_MODEL_VERSION,
    VALUE_MODEL_VERSION,
    LearningContractError,
    canonical_fingerprint,
    canonical_json,
)
from .prior import PriorTrainingConfig, SparseLinearPolicyPrior
from .value import (
    IsotonicCalibration,
    SparseLinearLeafValue,
    ValueTrainingConfig,
)


_SHA256_PATTERN = re.compile(r"^[0-9a-f]{64}$")


class ModelArtifactError(LearningContractError):
    """Raised when a model artifact is malformed or has been modified."""


class ArtifactCompatibilityError(ModelArtifactError):
    """Raised when a valid artifact cannot be consumed by this runtime."""


LearningModel = SparseLinearPolicyPrior | SparseLinearLeafValue


def _model_payload(model: LearningModel) -> tuple[str, dict[str, Any]]:
    if isinstance(model, SparseLinearPolicyPrior):
        return (
            "policy_prior",
            {
                "weights": [
                    [name, value] for name, value in model.weights
                ],
            },
        )
    if isinstance(model, SparseLinearLeafValue):
        return (
            "leaf_value",
            {
                "weights": [
                    [name, value] for name, value in model.weights
                ],
                "bias": model.bias,
                "calibration": (
                    model.calibration.to_data()
                    if model.calibration is not None
                    else None
                ),
            },
        )
    raise ModelArtifactError(
        f"unsupported learning model type {type(model).__name__}"
    )


def model_artifact_data(model: LearningModel) -> dict[str, Any]:
    if model.feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise ArtifactCompatibilityError(
            "cannot serialize a model from a legacy or foreign feature "
            "schema into this runtime's artifact format"
        )
    kind, payload = _model_payload(model)
    training_config = model.training_config.to_data()
    core = {
        "artifact_schema_version": MODEL_ARTIFACT_SCHEMA_VERSION,
        "model_kind": kind,
        "model_version": model.model_version,
        "feature_schema_version": model.feature_schema_version,
        "training_dataset_fingerprint": (
            model.training_dataset_fingerprint
        ),
        "training_config": training_config,
        "model_payload": payload,
    }
    return {
        **core,
        "artifact_fingerprint": canonical_fingerprint(core),
    }


def serialize_model_artifact(model: LearningModel) -> str:
    return canonical_json(model_artifact_data(model)) + "\n"


def _validate_artifact_envelope(raw: object) -> Mapping[str, Any]:
    if not isinstance(raw, Mapping):
        raise ModelArtifactError("model artifact must be an object")
    expected = {
        "artifact_schema_version",
        "model_kind",
        "model_version",
        "feature_schema_version",
        "training_dataset_fingerprint",
        "training_config",
        "model_payload",
        "artifact_fingerprint",
    }
    if set(raw) != expected:
        raise ModelArtifactError(
            "model artifact keys differ from the versioned schema"
        )
    if raw["artifact_schema_version"] != MODEL_ARTIFACT_SCHEMA_VERSION:
        raise ArtifactCompatibilityError(
            "unsupported model artifact schema"
        )
    for field_name in (
        "training_dataset_fingerprint",
        "artifact_fingerprint",
    ):
        value = raw[field_name]
        if not isinstance(value, str) or _SHA256_PATTERN.fullmatch(value) is None:
            raise ModelArtifactError(
                f"{field_name} must be a lowercase SHA-256"
            )
    core = {
        key: raw[key]
        for key in expected
        if key != "artifact_fingerprint"
    }
    actual = canonical_fingerprint(core)
    if raw["artifact_fingerprint"] != actual:
        raise ModelArtifactError("model artifact fingerprint mismatch")
    if not isinstance(raw["training_config"], Mapping):
        raise ModelArtifactError(
            "model artifact training_config must be an object"
        )
    if not isinstance(raw["model_payload"], Mapping):
        raise ModelArtifactError(
            "model artifact model_payload must be an object"
        )
    return raw


def _parse_weights(raw: object) -> tuple[tuple[str, float], ...]:
    if not isinstance(raw, list):
        raise ModelArtifactError("model weights must be a list")
    weights: list[tuple[str, float]] = []
    for item in raw:
        if not isinstance(item, list) or len(item) != 2:
            raise ModelArtifactError(
                "each model weight must be [feature_name, value]"
            )
        weights.append((item[0], item[1]))
    return tuple(weights)


def deserialize_model_artifact(
    text: str,
    *,
    expected_kind: str | None = None,
    expected_feature_schema_version: str = FEATURE_SCHEMA_VERSION,
    expected_model_version: str | None = None,
) -> LearningModel:
    try:
        raw = json.loads(text)
    except json.JSONDecodeError as exc:
        raise ModelArtifactError(
            f"invalid model artifact JSON: {exc.msg}"
        ) from exc
    artifact = _validate_artifact_envelope(raw)
    if expected_feature_schema_version != FEATURE_SCHEMA_VERSION:
        raise ArtifactCompatibilityError(
            "requested feature schema is incompatible with the runtime"
        )
    kind = artifact["model_kind"]
    if kind not in {"policy_prior", "leaf_value"}:
        raise ArtifactCompatibilityError(
            f"unsupported model kind {kind!r}"
        )
    if expected_kind is not None and kind != expected_kind:
        raise ArtifactCompatibilityError(
            f"expected {expected_kind!r}, artifact contains {kind!r}"
        )
    if (
        artifact["feature_schema_version"] != FEATURE_SCHEMA_VERSION
    ):
        raise ArtifactCompatibilityError(
            "model feature schema is incompatible with the runtime"
        )
    if (
        expected_model_version is not None
        and artifact["model_version"] != expected_model_version
    ):
        raise ArtifactCompatibilityError(
            "model version is incompatible with the requested version"
        )

    payload = artifact["model_payload"]
    if kind == "policy_prior":
        if artifact["model_version"] != POLICY_PRIOR_MODEL_VERSION:
            raise ArtifactCompatibilityError(
                "unsupported policy-prior model version"
            )
        if set(payload) != {"weights"}:
            raise ModelArtifactError(
                "policy-prior payload keys differ from its schema"
            )
        return SparseLinearPolicyPrior(
            weights=_parse_weights(payload["weights"]),
            training_dataset_fingerprint=artifact[
                "training_dataset_fingerprint"
            ],
            training_config=PriorTrainingConfig.from_data(
                artifact["training_config"]
            ),
            feature_schema_version=artifact["feature_schema_version"],
            model_version=artifact["model_version"],
        )

    if artifact["model_version"] != VALUE_MODEL_VERSION:
        raise ArtifactCompatibilityError(
            "unsupported leaf-value model version"
        )
    if set(payload) != {"weights", "bias", "calibration"}:
        raise ModelArtifactError(
            "leaf-value payload keys differ from its schema"
        )
    calibration_raw = payload["calibration"]
    calibration = (
        None
        if calibration_raw is None
        else IsotonicCalibration.from_data(calibration_raw)
    )
    return SparseLinearLeafValue(
        weights=_parse_weights(payload["weights"]),
        bias=payload["bias"],
        calibration=calibration,
        training_dataset_fingerprint=artifact[
            "training_dataset_fingerprint"
        ],
        training_config=ValueTrainingConfig.from_data(
            artifact["training_config"]
        ),
        feature_schema_version=artifact["feature_schema_version"],
        model_version=artifact["model_version"],
    )


def save_model_artifact(path: str | Path, model: LearningModel) -> None:
    Path(path).write_text(
        serialize_model_artifact(model),
        encoding="utf-8",
    )


def load_model_artifact(
    path: str | Path,
    *,
    expected_kind: str | None = None,
    expected_feature_schema_version: str = FEATURE_SCHEMA_VERSION,
    expected_model_version: str | None = None,
) -> LearningModel:
    try:
        text = Path(path).read_text(encoding="utf-8")
    except OSError as exc:
        raise ModelArtifactError(f"cannot load model artifact: {exc}") from exc
    return deserialize_model_artifact(
        text,
        expected_kind=expected_kind,
        expected_feature_schema_version=(
            expected_feature_schema_version
        ),
        expected_model_version=expected_model_version,
    )


__all__ = [
    "ArtifactCompatibilityError",
    "LearningModel",
    "ModelArtifactError",
    "deserialize_model_artifact",
    "load_model_artifact",
    "model_artifact_data",
    "save_model_artifact",
    "serialize_model_artifact",
]
