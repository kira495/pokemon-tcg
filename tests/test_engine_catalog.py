from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.engine_catalog import (
    DEFAULT_ENGINE_CATALOG_PATH,
    EngineCatalogError,
    load_engine_catalog,
)


ROOT = Path(__file__).resolve().parents[1]
NATIVE_LIBRARY = ROOT / "simulator" / "build" / "libcg.so"


class EngineCatalogTest(unittest.TestCase):
    def test_checked_snapshot_is_complete_and_self_authenticating(self) -> None:
        catalog = load_engine_catalog()
        self.assertEqual(len(catalog.cards), 1267)
        self.assertEqual(len(catalog.attacks), 1556)
        self.assertEqual(
            catalog.fingerprint,
            "ba5fd92f1f79bca1b132bf55f3ad43dfcdaea13887d4a362ca8ef47ed21a869a",
        )
        self.assertEqual(catalog.source["platform"], "darwin/arm64")
        self.assertTrue(catalog.source["library_sha256"])
        self.assertTrue(catalog.source["api_header_sha256"])
        self.assertTrue(catalog.source["api_type_header_sha256"])

        owned = [
            attack_id
            for card in catalog.cards.values()
            for attack_id in card.attack_ids
        ]
        self.assertEqual(len(owned), len(set(owned)))
        self.assertEqual(set(owned), set(catalog.attacks))

    def test_catalog_content_cannot_change_without_fingerprint_update(
        self,
    ) -> None:
        document = json.loads(
            DEFAULT_ENGINE_CATALOG_PATH.read_text(encoding="utf-8")
        )
        document["attacks"][0]["damage"] += 1
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tampered.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(
                EngineCatalogError,
                "fingerprint mismatch",
            ):
                load_engine_catalog(path)

    @unittest.skipUnless(
        NATIVE_LIBRARY.exists(),
        "native CABT library is not built",
    )
    def test_native_catalog_regenerates_to_the_checked_fingerprint(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "catalog.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "snapshot_engine_catalog.py"),
                    "--library",
                    str(NATIVE_LIBRARY),
                    "--output",
                    str(output),
                ],
                cwd=ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            regenerated = load_engine_catalog(output)
        checked = load_engine_catalog()
        self.assertEqual(regenerated.fingerprint, checked.fingerprint)
        self.assertEqual(regenerated.cards, checked.cards)
        self.assertEqual(regenerated.attacks, checked.attacks)


if __name__ == "__main__":
    unittest.main()
