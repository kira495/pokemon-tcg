from __future__ import annotations

import unittest

from pokemon_tcg_ai.learning import (
    GeneralizationAxis,
    HeldOutSplitManifest,
    HoldoutContract,
    SplitPartition,
    SplitUnit,
    SplitValidationError,
    build_holdout_split,
    canonical_fingerprint,
    derive_holdout_contract,
)


def _source(name: str) -> dict[str, str]:
    return {
        "source_profile_fingerprint": canonical_fingerprint(
            {"profile": name}
        ),
        "source_definition_fingerprint": canonical_fingerprint(
            {"definitions": name}
        ),
    }


class HeldOutSplitTest(unittest.TestCase):
    def test_explicit_card_holdout_is_atomic_and_round_trips(self) -> None:
        units = (
            SplitUnit(
                unit_id="train",
                group_ids=("match-train",),
                deck_fingerprint="deck-a",
                **_source("train"),
                card_fingerprints=("card-common",),
                mechanic_roles=("attack",),
            ),
            SplitUnit(
                unit_id="validation",
                group_ids=("match-validation",),
                deck_fingerprint="deck-b",
                **_source("validation"),
                card_fingerprints=("card-common", "card-validation"),
                mechanic_roles=("attack", "gust"),
            ),
            SplitUnit(
                unit_id="test",
                group_ids=("match-test",),
                deck_fingerprint="deck-c",
                **_source("test"),
                card_fingerprints=("card-common", "card-test"),
                mechanic_roles=("attack", "recovery"),
            ),
        )
        contract = HoldoutContract(
            axis=GeneralizationAxis.CARD,
            validation_tokens=("card-validation",),
            test_tokens=("card-test",),
        )

        manifest = build_holdout_split(units, contract=contract)

        self.assertEqual(
            manifest.partition_for("train"), SplitPartition.TRAIN
        )
        self.assertEqual(
            manifest.partition_for("validation"),
            SplitPartition.VALIDATION,
        )
        self.assertEqual(
            manifest.partition_for("test"), SplitPartition.TEST
        )
        self.assertEqual(
            HeldOutSplitManifest.from_data(manifest.to_data()), manifest
        )
        tampered = manifest.to_data()
        tampered["units"][2]["card_fingerprints"] = ["card-common"]
        with self.assertRaisesRegex(
            SplitValidationError, "fingerprint mismatch"
        ):
            HeldOutSplitManifest.from_data(tampered)

    def test_mixed_validation_and_test_holdouts_are_rejected(self) -> None:
        unit = SplitUnit(
            unit_id="mixed",
            group_ids=("match",),
            deck_fingerprint="deck",
            **_source("mixed"),
            card_fingerprints=("validation-card", "test-card"),
        )
        contract = HoldoutContract(
            axis=GeneralizationAxis.CARD,
            validation_tokens=("validation-card",),
            test_tokens=("test-card",),
        )
        with self.assertRaisesRegex(
            SplitValidationError, "validation and test"
        ):
            build_holdout_split((unit,), contract=contract)

    def test_contract_derivation_is_order_independent_and_seeded(self) -> None:
        first = derive_holdout_contract(
            axis=GeneralizationAxis.DECK,
            tokens=("d4", "d1", "d3", "d2", "d5"),
            validation_fraction=0.2,
            test_fraction=0.2,
            seed="split-seed",
        )
        second = derive_holdout_contract(
            axis=GeneralizationAxis.DECK,
            tokens=("d2", "d5", "d1", "d4", "d3"),
            validation_fraction=0.2,
            test_fraction=0.2,
            seed="split-seed",
        )
        changed = derive_holdout_contract(
            axis=GeneralizationAxis.DECK,
            tokens=("d4", "d1", "d3", "d2", "d5"),
            validation_fraction=0.2,
            test_fraction=0.2,
            seed="different-seed",
        )

        self.assertEqual(first, second)
        self.assertNotEqual(first.fingerprint, changed.fingerprint)

    def test_absent_holdout_token_is_not_accepted_as_coverage(self) -> None:
        unit = SplitUnit(
            unit_id="unit",
            group_ids=("match",),
            deck_fingerprint="deck-a",
            **_source("unit"),
        )
        contract = HoldoutContract(
            axis=GeneralizationAxis.DECK,
            validation_tokens=(),
            test_tokens=("deck-never-observed",),
        )
        with self.assertRaisesRegex(
            SplitValidationError, "absent provenance"
        ):
            build_holdout_split((unit,), contract=contract)

    def test_loader_rejects_group_shared_across_partitions(self) -> None:
        manifest = build_holdout_split(
            (
                SplitUnit(
                    unit_id="train",
                    group_ids=("train-group",),
                    deck_fingerprint="train-deck",
                    **_source("train"),
                ),
                SplitUnit(
                    unit_id="test",
                    group_ids=("test-group",),
                    deck_fingerprint="test-deck",
                    **_source("test"),
                ),
            ),
            contract=HoldoutContract(
                axis=GeneralizationAxis.DECK,
                validation_tokens=(),
                test_tokens=("test-deck",),
            ),
        )
        tampered = manifest.to_data()
        tampered["units"][0]["group_ids"] = ["shared-group"]
        tampered["units"][1]["group_ids"] = ["shared-group"]
        tampered["units_fingerprint"] = ""
        tampered["fingerprint"] = ""
        with self.assertRaisesRegex(
            SplitValidationError, "cannot span multiple split units"
        ):
            HeldOutSplitManifest.from_data(tampered)

    def test_loader_rejects_empty_axis_provenance(self) -> None:
        manifest = build_holdout_split(
            (
                SplitUnit(
                    unit_id="train",
                    group_ids=("train-group",),
                    deck_fingerprint="train-deck",
                    **_source("train-card"),
                    card_fingerprints=("known-card",),
                ),
                SplitUnit(
                    unit_id="test",
                    group_ids=("test-group",),
                    deck_fingerprint="test-deck",
                    **_source("test-card"),
                    card_fingerprints=("held-out-card",),
                ),
            ),
            contract=HoldoutContract(
                axis=GeneralizationAxis.CARD,
                validation_tokens=(),
                test_tokens=("held-out-card",),
            ),
        )
        tampered = manifest.to_data()
        train = next(
            unit for unit in tampered["units"] if unit["unit_id"] == "train"
        )
        train["card_fingerprints"] = []
        train["inventory_fingerprint"] = ""
        tampered["units_fingerprint"] = ""
        tampered["fingerprint"] = ""
        with self.assertRaisesRegex(
            SplitValidationError, "non-empty card provenance"
        ):
            HeldOutSplitManifest.from_data(tampered)


if __name__ == "__main__":
    unittest.main()
