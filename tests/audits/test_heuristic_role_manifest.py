from __future__ import annotations

import copy
import json
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.heuristics.role_manifest import (
    DEFAULT_ROLE_MANIFEST_PATH,
    RoleManifestError,
    build_role_manifest,
    load_role_manifest,
)

from tests import ROOT


CARD_DATA = ROOT / "data" / "EN_Card_Data.csv"


class HeuristicRoleManifestTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.checked = load_role_manifest()
        cls.current = build_role_manifest(load_card_db(CARD_DATA))

    def test_checked_manifest_matches_complete_card_corpus(self) -> None:
        self.assertEqual(self.current, self.checked)
        self.assertEqual(self.checked["ontology_version"], "mechanic-role.v3")
        self.assertEqual(self.checked["card_count"], 1267)
        self.assertEqual(self.checked["effect_count"], 1481)
        self.assertEqual(self.checked["evidence_count"], 3749)
        self.assertEqual(
            self.checked["component_role_fingerprint"],
            (
                "a99c671bc0410c3803af19d19282c663"
                "1c736cef6e926a9e6313bb9eea4e9535"
            ),
        )

    def test_loader_rejects_tampering(self) -> None:
        tampered = copy.deepcopy(self.checked)
        tampered["role_counts"]["damage_prevention"] += 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tampered.json"
            path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaisesRegex(
                RoleManifestError,
                "does not sum|fingerprint mismatch",
            ):
                load_role_manifest(path)

    def test_default_path_is_the_checked_catalog(self) -> None:
        self.assertEqual(
            DEFAULT_ROLE_MANIFEST_PATH,
            (
                ROOT
                / "src"
                / "pokemon_tcg_ai"
                / "catalogs"
                / "mechanic_roles_v3.json"
            ),
        )


if __name__ == "__main__":
    unittest.main()
