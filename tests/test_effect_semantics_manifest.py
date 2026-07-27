from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.effect_semantics_manifest import (
    DEFAULT_EFFECT_SEMANTICS_MANIFEST_PATH,
    EffectSemanticsManifestError,
    build_effect_semantics_manifest,
    compare_effect_semantics_manifests,
    effect_semantics_manifest_fingerprint,
    load_effect_semantics_manifest,
)


ROOT = Path(__file__).resolve().parents[1]
CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"


class EffectSemanticsManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.checked = load_effect_semantics_manifest()
        cls.current = build_effect_semantics_manifest(CARD_DATA)

    def test_checked_manifest_matches_the_complete_compiled_corpus(
        self,
    ) -> None:
        self.assertEqual(self.current, self.checked)
        self.assertEqual(self.checked["effect_count"], 1481)
        self.assertEqual(len(self.checked["effects"]), 1481)
        self.assertEqual(
            self.checked["manifest_fingerprint"],
            (
                "020aa433f4cff21214bcd9c740259894"
                "25b6a06806eb19ff58465422a9b46504"
            ),
        )
        self.assertEqual(
            {entry["status"] for entry in self.checked["effects"].values()},
            {"exact"},
        )

    def test_diff_reports_exact_effects_and_affected_card_ids(self) -> None:
        previous = copy.deepcopy(self.checked)
        current = copy.deepcopy(self.checked)
        existing_ids = sorted(current["effects"])
        removed_id, changed_id = existing_ids[:2]
        removed_card_id = current["effects"][removed_id]["card_id"]
        changed_card_id = current["effects"][changed_id]["card_id"]
        del current["effects"][removed_id]
        current["effects"][changed_id]["body_sha256"] = "0" * 64
        added_id = "card:999999:card_rule:0"
        current["effects"][added_id] = {
            **current["effects"][changed_id],
            "card_id": 999999,
        }
        current["compiler_version"] = "test-compiler-version"
        current["effect_count"] = len(current["effects"])
        current["manifest_fingerprint"] = (
            effect_semantics_manifest_fingerprint(current)
        )

        diff = compare_effect_semantics_manifests(previous, current)

        self.assertEqual(diff.added_effect_ids, (added_id,))
        self.assertEqual(diff.removed_effect_ids, (removed_id,))
        self.assertEqual(diff.changed_effect_ids, (changed_id,))
        self.assertEqual(
            diff.affected_card_ids,
            tuple(
                sorted(
                    {
                        removed_card_id,
                        changed_card_id,
                        999999,
                    }
                )
            ),
        )
        self.assertEqual(
            diff.metadata_changes,
            ("compiler_version",),
        )
        self.assertTrue(diff.has_changes)

    def test_loader_rejects_tampering_without_a_fingerprint_update(
        self,
    ) -> None:
        tampered = copy.deepcopy(self.checked)
        effect_id = next(iter(tampered["effects"]))
        tampered["effects"][effect_id]["semantics_sha256"] = "f" * 64
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tampered.json"
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(
                EffectSemanticsManifestError,
                "fingerprint mismatch",
            ):
                load_effect_semantics_manifest(path)

    def test_default_manifest_path_is_the_checked_catalog(self) -> None:
        self.assertEqual(
            DEFAULT_EFFECT_SEMANTICS_MANIFEST_PATH,
            (
                ROOT
                / "src"
                / "pokemon_tcg_ai"
                / "catalogs"
                / "effect_semantics_v1.json"
            ),
        )


if __name__ == "__main__":
    unittest.main()
