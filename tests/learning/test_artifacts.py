from __future__ import annotations

import json
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

from pokemon_tcg_ai.learning import (
    ArtifactCompatibilityError,
    CandidateFeatures,
    LearningContractError,
    ModelArtifactError,
    PolicyExample,
    PriorTrainingConfig,
    SparseFeatures,
    SparseLinearLeafValue,
    SparseLinearPolicyPrior,
    ValueExample,
    ValueTrainingConfig,
    canonical_fingerprint,
    canonical_json,
    deserialize_model_artifact,
    load_model_artifact,
    save_model_artifact,
    serialize_model_artifact,
    train_leaf_value,
    train_policy_prior,
)


def _policy_model() -> SparseLinearPolicyPrior:
    context = SparseFeatures()
    good = CandidateFeatures(
        candidate_id="good",
        features=SparseFeatures.from_mapping({"candidate.good": 1.0}),
    )
    bad = CandidateFeatures(
        candidate_id="bad",
        features=SparseFeatures.from_mapping({"candidate.good": -1.0}),
    )
    return train_policy_prior(
        (
            PolicyExample(
                example_id="policy",
                group_id="train-policy",
                deck_fingerprint="deck-policy",
                context=context,
                candidates=(good, bad),
                target_probabilities=(("good", 1.0), ("bad", 0.0)),
            ),
        ),
        config=PriorTrainingConfig(epochs=20, seed=3),
    )


def _value_model() -> SparseLinearLeafValue:
    training = (
        ValueExample(
            example_id="train-loss",
            group_id="train-loss",
            deck_fingerprint="deck-a",
            features=SparseFeatures.from_mapping({"leaf.x": -1.0}),
            target_utility=-1.0,
        ),
        ValueExample(
            example_id="train-win",
            group_id="train-win",
            deck_fingerprint="deck-b",
            features=SparseFeatures.from_mapping({"leaf.x": 1.0}),
            target_utility=1.0,
        ),
    )
    calibration = (
        ValueExample(
            example_id="cal-loss",
            group_id="cal-loss",
            deck_fingerprint="deck-c",
            features=SparseFeatures.from_mapping({"leaf.x": -0.5}),
            target_utility=-0.5,
            terminal_outcome=-1.0,
        ),
        ValueExample(
            example_id="cal-win",
            group_id="cal-win",
            deck_fingerprint="deck-d",
            features=SparseFeatures.from_mapping({"leaf.x": 0.5}),
            target_utility=0.5,
            terminal_outcome=1.0,
        ),
    )
    return train_leaf_value(
        training,
        calibration,
        config=ValueTrainingConfig(
            epochs=20,
            seed=4,
            minimum_calibration_samples=2,
        ),
    )


class ModelArtifactTest(unittest.TestCase):
    def test_policy_and_value_artifacts_round_trip_canonically(self) -> None:
        for model, kind in (
            (_policy_model(), "policy_prior"),
            (_value_model(), "leaf_value"),
        ):
            with self.subTest(kind=kind):
                serialized = serialize_model_artifact(model)
                loaded = deserialize_model_artifact(
                    serialized,
                    expected_kind=kind,
                )
                self.assertEqual(loaded, model)
                self.assertEqual(
                    serialize_model_artifact(loaded),
                    serialized,
                )

                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / f"{kind}.json"
                    save_model_artifact(path, model)
                    self.assertEqual(
                        load_model_artifact(path, expected_kind=kind),
                        model,
                    )

    def test_payload_tampering_is_rejected(self) -> None:
        serialized = serialize_model_artifact(_policy_model())
        raw = json.loads(serialized)
        raw["model_payload"]["weights"][0][1] += 1.0
        tampered = canonical_json(raw)

        with self.assertRaisesRegex(
            ModelArtifactError,
            "fingerprint mismatch",
        ):
            deserialize_model_artifact(tampered)

    def test_feature_and_kind_compatibility_are_explicit(self) -> None:
        serialized = serialize_model_artifact(_value_model())
        with self.assertRaisesRegex(
            ArtifactCompatibilityError,
            "feature schema",
        ):
            deserialize_model_artifact(
                serialized,
                expected_feature_schema_version="future-features.v2",
            )
        with self.assertRaisesRegex(
            ArtifactCompatibilityError,
            "expected",
        ):
            deserialize_model_artifact(
                serialized,
                expected_kind="policy_prior",
            )

    def test_legacy_v1_artifacts_cannot_opt_back_into_a_v2_runtime(
        self,
    ) -> None:
        raw = json.loads(serialize_model_artifact(_policy_model()))
        raw["feature_schema_version"] = (
            "shared-structural-features.v1"
        )
        raw["artifact_fingerprint"] = canonical_fingerprint(
            {
                key: value
                for key, value in raw.items()
                if key != "artifact_fingerprint"
            }
        )
        legacy = canonical_json(raw)

        for expected in (
            None,
            "shared-structural-features.v1",
        ):
            with self.subTest(expected=expected):
                kwargs = (
                    {}
                    if expected is None
                    else {"expected_feature_schema_version": expected}
                )
                with self.assertRaisesRegex(
                    ArtifactCompatibilityError,
                    "feature schema",
                ):
                    deserialize_model_artifact(legacy, **kwargs)

        with self.assertRaisesRegex(
            LearningContractError,
            "legacy v1; re-encode",
        ):
            replace(
                _policy_model(),
                feature_schema_version="shared-structural-features.v1",
            )


if __name__ == "__main__":
    unittest.main()
