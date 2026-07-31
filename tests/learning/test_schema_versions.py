from __future__ import annotations

import pytest

from pokemon_tcg_ai.learning import (
    DatasetValidationError,
    LearningContractError,
    LearningDataset,
    PriorTrainingConfig,
    SparseFeatures,
    SparseLinearLeafValue,
    SparseLinearPolicyPrior,
    ValueTrainingConfig,
)


def _sparse_features(version: str) -> object:
    return SparseFeatures(schema_version=version)


def _policy_model(version: str) -> object:
    return SparseLinearPolicyPrior(
        weights=(),
        training_dataset_fingerprint="training",
        training_config=PriorTrainingConfig(),
        feature_schema_version=version,
    )


def _value_model(version: str) -> object:
    return SparseLinearLeafValue(
        weights=(),
        bias=0.0,
        calibration=None,
        training_dataset_fingerprint="training",
        training_config=ValueTrainingConfig(),
        feature_schema_version=version,
    )


def _dataset(version: str) -> object:
    return LearningDataset(feature_schema_version=version)


@pytest.mark.parametrize(
    ("factory", "error_type"),
    (
        (_sparse_features, LearningContractError),
        (_policy_model, LearningContractError),
        (_value_model, LearningContractError),
        (_dataset, DatasetValidationError),
    ),
)
def test_legacy_v1_feature_schemas_require_reencoding(
    factory,
    error_type,
):
    with pytest.raises(error_type, match=r"legacy v1.*re-encode"):
        factory("shared-structural-features.v1")


@pytest.mark.parametrize(
    ("factory", "error_type"),
    (
        (_sparse_features, LearningContractError),
        (_policy_model, LearningContractError),
        (_value_model, LearningContractError),
        (_dataset, DatasetValidationError),
    ),
)
def test_foreign_feature_schemas_are_unsupported(
    factory,
    error_type,
):
    with pytest.raises(error_type, match="unsupported"):
        factory("shared-structural-features.v999")
