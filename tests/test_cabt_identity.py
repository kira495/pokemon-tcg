from __future__ import annotations

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.cabt_identity import (
    DEFAULT_CABT_IDENTITY_PATH,
    CabtIdentityError,
    load_cabt_identity,
)


ROOT = Path(__file__).resolve().parents[1]
NATIVE_LIBRARY = ROOT / "simulator" / "build" / "libcg.so"


class CabtIdentityTest(unittest.TestCase):
    def test_checked_mapping_is_complete_and_self_authenticating(self) -> None:
        identity = load_cabt_identity()
        self.assertEqual(len(identity.attack_ids_by_card), 1267)
        self.assertEqual(len(identity.attack_owners), 1556)
        self.assertEqual(
            identity.fingerprint,
            (
                "fffa38d9f71eb8e7fb6e15236783d167"
                "ae6394d05cd10acb42f243d682d5bd72"
            ),
        )
        self.assertEqual(
            identity.source_catalog_fingerprint,
            (
                "ba5fd92f1f79bca1b132bf55f3ad43df"
                "cdaea13887d4a362ca8ef47ed21a869a"
            ),
        )
        self.assertEqual(identity.source["platform"], "darwin/arm64")
        self.assertTrue(identity.source["library_sha256"])
        self.assertTrue(identity.source["api_header_sha256"])
        self.assertTrue(identity.source["api_type_header_sha256"])

    def test_mapping_cannot_change_without_fingerprint_update(self) -> None:
        document = json.loads(
            DEFAULT_CABT_IDENTITY_PATH.read_text(encoding="utf-8")
        )
        document["card_attacks"]["24"].append(999999)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "tampered.json"
            path.write_text(json.dumps(document), encoding="utf-8")
            with self.assertRaisesRegex(
                CabtIdentityError,
                "fingerprint mismatch",
            ):
                load_cabt_identity(path)

    @unittest.skipUnless(
        NATIVE_LIBRARY.exists(),
        "native CABT library is not built",
    )
    def test_native_mapping_regenerates_to_checked_fingerprints(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            output = Path(directory) / "identity.json"
            subprocess.run(
                [
                    sys.executable,
                    str(ROOT / "scripts" / "snapshot_cabt_identity.py"),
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
            regenerated = load_cabt_identity(output)
        checked = load_cabt_identity()
        self.assertEqual(regenerated.fingerprint, checked.fingerprint)
        self.assertEqual(
            regenerated.source_catalog_fingerprint,
            checked.source_catalog_fingerprint,
        )
        self.assertEqual(
            regenerated.attack_ids_by_card,
            checked.attack_ids_by_card,
        )


if __name__ == "__main__":
    unittest.main()
