"""Manifest and classification tests (Iteration 3 gates, ADR-0007)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.feature_schema import (
    build_manifest,
    classification_for,
    feature_set_id,
    heuristic_features,
    load_manifest,
    save_manifest,
)
from pokemon_tcg_ai.features_joint import INTERACTION_SPECS_V1
from pokemon_tcg_ai.features_registry import load_feature_names


ROOT = Path(__file__).resolve().parents[1]


def _learned_names() -> tuple[list[str], list[str]]:
    return (
        list(load_feature_names(ROOT / "configs/features/v2_learned_state.txt")),
        list(load_feature_names(ROOT / "configs/features/v2_learned_action.txt")),
    )


class ClassificationTest(unittest.TestCase):
    def test_every_learned_name_classified(self) -> None:
        state_names, action_names = _learned_names()
        for name in (*state_names, *action_names):
            classification_for(name)  # must not raise

    def test_unclassified_name_raises(self) -> None:
        with self.assertRaises(ValueError):
            classification_for("zz_unclassifiable_thing")

    def test_key_classifications(self) -> None:
        self.assertEqual(classification_for("us_hand_is_bad"), "HEURISTIC")
        self.assertEqual(classification_for("action_kind_attack"), "RAW")
        self.assertEqual(classification_for("us_active_prize_value"), "DERIVED_EXACT")
        self.assertEqual(
            classification_for("us_modeled_active_damage_vs_opposing_est"),
            "DERIVED_ESTIMATED",
        )
        self.assertEqual(
            classification_for("us_active_best_attack_is_lethal"), "DERIVED_ESTIMATED"
        )
        self.assertEqual(
            classification_for("action_card_has_draw_effect"), "DERIVED_ESTIMATED"
        )


class ManifestTest(unittest.TestCase):
    def _manifest(self) -> dict:
        state_names, action_names = _learned_names()
        return build_manifest("test_schema", state_names, action_names, INTERACTION_SPECS_V1)

    def test_id_is_deterministic_and_key_order_insensitive(self) -> None:
        first = self._manifest()
        second = self._manifest()
        self.assertEqual(feature_set_id(first), feature_set_id(second))
        # Rebuilding a dict with different key insertion order: same id.
        reordered = {key: first[key] for key in reversed(list(first))}
        self.assertEqual(feature_set_id(first), feature_set_id(reordered))

    def test_column_order_is_identity(self) -> None:
        manifest = self._manifest()
        swapped = dict(manifest)
        swapped["action"] = list(reversed(manifest["action"]))
        self.assertNotEqual(feature_set_id(manifest), feature_set_id(swapped))

    def test_default_change_changes_id(self) -> None:
        manifest = self._manifest()
        altered = dict(manifest)
        altered["state"] = [dict(entry) for entry in manifest["state"]]
        altered["state"][0]["default"] = 123.0
        self.assertNotEqual(feature_set_id(manifest), feature_set_id(altered))

    def test_heuristic_set_enumerated(self) -> None:
        names = heuristic_features(self._manifest())
        self.assertIn("us_hand_is_bad", names)
        self.assertIn("joint_draw_when_hand_bad", names)
        self.assertGreaterEqual(len(names), 10)

    def test_unknown_registry_name_fails(self) -> None:
        with self.assertRaises(ValueError):
            build_manifest("bad", ["not_a_registry_name"], [], INTERACTION_SPECS_V1)

    def test_save_load_roundtrip_and_immutability(self) -> None:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
        manifest = self._manifest()
        path = save_manifest(directory, manifest)
        loaded, set_id = load_manifest(directory, "test_schema")
        self.assertEqual(feature_set_id(loaded), set_id)
        self.assertEqual(loaded["name"], "test_schema")
        # Editing a stored manifest must be detected on load.
        tampered = path.read_text().replace('"test_schema"', '"tampered"')
        path.write_text(tampered)
        with self.assertRaises(ValueError):
            load_manifest(directory, path.stem)

    def test_committed_manifest_verifies(self) -> None:
        directory = ROOT / "configs" / "features" / "manifests"
        manifest, set_id = load_manifest(directory, "v2_learned")
        self.assertEqual(feature_set_id(manifest), set_id)
        self.assertGreater(len(manifest["interactions"]), 20)


if __name__ == "__main__":
    unittest.main()
