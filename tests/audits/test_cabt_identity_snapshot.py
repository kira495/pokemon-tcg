from __future__ import annotations

import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.cabt_identity import load_cabt_identity

from tests import ROOT


NATIVE_LIBRARY = ROOT / "simulator" / "build" / "libcg.so"
SNAPSHOT_COMMAND = (
    ROOT / "scripts" / "maintenance" / "snapshot_cabt_identity.py"
)


class CabtIdentitySnapshotAuditTest(unittest.TestCase):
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
                    str(SNAPSHOT_COMMAND),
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
        self.assertEqual(regenerated.trait_card_ids, checked.trait_card_ids)
        self.assertEqual(
            regenerated.energy_kind_card_ids,
            checked.energy_kind_card_ids,
        )
        self.assertEqual(
            regenerated.owner_group_card_ids,
            checked.owner_group_card_ids,
        )


if __name__ == "__main__":
    unittest.main()
