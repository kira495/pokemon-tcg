from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.cabt_identity import (
    DEFAULT_CABT_IDENTITY_PATH,
    CabtIdentityError,
    load_cabt_identity,
)


from tests import ROOT


class CabtIdentityTest(unittest.TestCase):
    def test_checked_mapping_is_complete_and_self_authenticating(self) -> None:
        identity = load_cabt_identity()
        self.assertEqual(len(identity.attack_ids_by_card), 1267)
        self.assertEqual(len(identity.attack_owners), 1556)
        self.assertEqual(
            identity.fingerprint,
            (
                "5566d7261dbd32179cab1008f9c53cfd"
                "1c51f859cff15bcdf259c8032665e486"
            ),
        )
        self.assertEqual(
            identity.source_catalog_fingerprint,
            (
                "1cc53cb53f5c88947cae881ea7992ff5"
                "111b395e7c25ffa7e9a50861845f2e99"
            ),
        )
        self.assertEqual(identity.source["platform"], "darwin/arm64")
        self.assertTrue(identity.source["library_sha256"])
        self.assertTrue(identity.source["api_header_sha256"])
        self.assertTrue(identity.source["api_type_header_sha256"])
        self.assertTrue(identity.source["identity_export_patch_sha256"])
        self.assertEqual(
            {
                key: len(card_ids)
                for key, card_ids in identity.trait_card_ids.items()
            },
            {
                "ace_spec": 29,
                "ancient": 14,
                "ex": 121,
                "future": 10,
                "mega_ex": 30,
                "pokemon_item": 5,
                "tera": 32,
            },
        )
        self.assertEqual(
            {
                key: len(card_ids)
                for key, card_ids in identity.energy_kind_card_ids.items()
            },
            {"basic": 8, "special": 12},
        )
        self.assertEqual(
            {
                key: len(card_ids)
                for key, card_ids in identity.owner_group_card_ids.items()
            },
            {
                "arven": 6,
                "cynthia": 8,
                "erika": 7,
                "ethan": 9,
                "hop": 12,
                "iono": 6,
                "larry": 8,
                "lillie": 4,
                "marnie": 8,
                "misty": 6,
                "n": 15,
                "steven": 7,
                "team_rocket": 52,
            },
        )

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

    def test_sparse_identity_schema_is_strict(self) -> None:
        cases = [
            (
                "unknown key",
                lambda document: document["trait_card_ids"].__setitem__(
                    "radiant", []
                ),
            ),
            (
                "missing key",
                lambda document: document["trait_card_ids"].pop("tera"),
            ),
            (
                "sorted",
                lambda document: document["trait_card_ids"]["ex"].__setitem__(
                    slice(0, 2),
                    list(reversed(document["trait_card_ids"]["ex"][:2])),
                ),
            ),
            (
                "duplicate",
                lambda document: document["trait_card_ids"]["ex"].insert(
                    0, document["trait_card_ids"]["ex"][0]
                ),
            ),
            (
                "unknown card IDs",
                lambda document: document["trait_card_ids"]["ex"].append(
                    999999
                ),
            ),
            (
                "unknown keys",
                lambda document: document[
                    "owner_group_card_ids"
                ].__setitem__("brock", []),
            ),
            (
                "multiple owner groups",
                lambda document: document["owner_group_card_ids"][
                    "arven"
                ].append(document["owner_group_card_ids"]["cynthia"][0]),
            ),
            (
                "both basic and special",
                lambda document: document["energy_kind_card_ids"][
                    "special"
                ].append(document["energy_kind_card_ids"]["basic"][0]),
            ),
        ]
        for message, mutate in cases:
            with self.subTest(message=message):
                document = json.loads(
                    DEFAULT_CABT_IDENTITY_PATH.read_text(encoding="utf-8")
                )
                mutate(document)
                for values in document["owner_group_card_ids"].values():
                    values.sort()
                for values in document["energy_kind_card_ids"].values():
                    values.sort()
                with tempfile.TemporaryDirectory() as directory:
                    path = Path(directory) / "invalid.json"
                    path.write_text(json.dumps(document), encoding="utf-8")
                    with self.assertRaisesRegex(CabtIdentityError, message):
                        load_cabt_identity(path)

if __name__ == "__main__":
    unittest.main()
