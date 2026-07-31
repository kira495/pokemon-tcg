"""Regenerate the compact CABT attack and static identity mapping."""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import platform
from pathlib import Path
from typing import Any


ROOT = Path(__file__).resolve().parents[2]
DEFAULT_LIBRARY = ROOT / "simulator" / "build" / "libcg.so"
DEFAULT_OUTPUT = (
    ROOT
    / "src"
    / "pokemon_tcg_ai"
    / "catalogs"
    / "cabt_identity_v3.json"
)
# simulator/ptcg_engine/Types.h. Keep these numeric export identities local to
# snapshot generation; runtime code consumes only the validated sparse lists.
_POKEMON_ITEM_TYPE = 2
_BASIC_ENERGY_CARD_TYPE = 5
_SPECIAL_ENERGY_CARD_TYPE = 6
# The supplied engine omits these CardMaster flags from AllCard. Apply the
# tracked simulator/patches/cabt_identity_export_flags.patch before building;
# keeping the tiny divergence as a patch avoids vendoring the licensed source.
_OWNER_EXPORT_FIELDS = {
    "arven": "arven",
    "cynthia": "cynthia",
    "erika": "erika",
    "ethan": "ethan",
    "hop": "hop",
    "iono": "iono",
    "larry": "larry",
    "lillie": "lillie",
    "marnie": "marnie",
    "misty": "misty",
    "n": "n",
    "steven": "steven",
    "team_rocket": "teamRocket",
}
_PATCH_PATH = (
    ROOT / "simulator" / "patches" / "cabt_identity_export_flags.patch"
)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _fingerprint(payload: dict[str, Any]) -> str:
    canonical = json.dumps(
        payload,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _read_catalog(library_path: Path) -> tuple[list[dict], list[dict]]:
    library = ctypes.cdll.LoadLibrary(str(library_path))
    library.GameInitialize()
    records: list[list[dict]] = []
    for function_name in ("AllCard", "AllAttack"):
        function = getattr(library, function_name)
        function.restype = ctypes.c_char_p
        raw = function()
        if raw is None:
            raise RuntimeError(f"CABT {function_name} returned null")
        value = json.loads(raw.decode("utf-8"))
        if not isinstance(value, list):
            raise RuntimeError(f"CABT {function_name} did not return an array")
        records.append(value)
    return records[0], records[1]


def snapshot_identity(library_path: Path, output_path: Path) -> None:
    cards, attacks = _read_catalog(library_path)
    cards = sorted(cards, key=lambda item: item["cardId"])
    required_export_fields = {
        "ancient",
        "future",
        *_OWNER_EXPORT_FIELDS.values(),
    }
    for card in cards:
        missing = sorted(required_export_fields - card.keys())
        if missing:
            raise RuntimeError(
                "CABT AllCard is missing identity export fields "
                f"{missing}; apply {_PATCH_PATH} and rebuild the library"
            )
    card_attacks = {
        str(card["cardId"]): card["attacks"]
        for card in cards
    }
    trait_card_ids = {
        "ace_spec": [
            card["cardId"] for card in cards if card["aceSpec"]
        ],
        "ancient": [
            card["cardId"] for card in cards if card["ancient"]
        ],
        "ex": [card["cardId"] for card in cards if card["ex"]],
        "future": [card["cardId"] for card in cards if card["future"]],
        "mega_ex": [
            card["cardId"] for card in cards if card["megaEx"]
        ],
        "pokemon_item": [
            card["cardId"]
            for card in cards
            if card["pokemonType"] == _POKEMON_ITEM_TYPE
        ],
        "tera": [card["cardId"] for card in cards if card["tera"]],
    }
    energy_kind_card_ids = {
        "basic": [
            card["cardId"]
            for card in cards
            if card["cardType"] == _BASIC_ENERGY_CARD_TYPE
        ],
        "special": [
            card["cardId"]
            for card in cards
            if card["cardType"] == _SPECIAL_ENERGY_CARD_TYPE
        ],
    }
    owner_group_card_ids = {
        owner_group: [
            card["cardId"]
            for card in cards
            if card[export_field]
        ]
        for owner_group, export_field in _OWNER_EXPORT_FIELDS.items()
    }
    owned = [
        attack_id
        for attack_ids in card_attacks.values()
        for attack_id in attack_ids
    ]
    attack_ids = [attack["attackId"] for attack in attacks]
    if len(owned) != len(set(owned)):
        raise RuntimeError("CABT assigns an attack ID to multiple cards")
    if set(owned) != set(attack_ids):
        raise RuntimeError(
            "CABT AllCard attack ownership and AllAttack identities disagree"
        )

    document = {
        "schema_version": 3,
        "identity_fingerprint": _fingerprint(
            {
                "card_attacks": card_attacks,
                "energy_kind_card_ids": energy_kind_card_ids,
                "owner_group_card_ids": owner_group_card_ids,
                "trait_card_ids": trait_card_ids,
            }
        ),
        "source_catalog_fingerprint": _fingerprint(
            {"cards": cards, "attacks": attacks}
        ),
        "source": {
            "platform": f"{platform.system().lower()}/{platform.machine()}",
            "library_sha256": _sha256_file(library_path),
            "api_header_sha256": _sha256_file(
                ROOT / "simulator" / "ptcg_engine" / "Api.h"
            ),
            "api_type_header_sha256": _sha256_file(
                ROOT / "simulator" / "ptcg_engine" / "ApiType.h"
            ),
            "identity_export_patch_sha256": _sha256_file(_PATCH_PATH),
        },
        "card_attacks": card_attacks,
        "energy_kind_card_ids": energy_kind_card_ids,
        "owner_group_card_ids": owner_group_card_ids,
        "trait_card_ids": trait_card_ids,
    }
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(
        json.dumps(document, ensure_ascii=False, indent=2, sort_keys=True)
        + "\n",
        encoding="utf-8",
    )
    print(
        json.dumps(
            {
                "output": str(output_path),
                "cards": len(card_attacks),
                "attacks": len(owned),
                "energy_kinds": {
                    key: len(card_ids)
                    for key, card_ids in energy_kind_card_ids.items()
                },
                "owner_groups": {
                    key: len(card_ids)
                    for key, card_ids in owner_group_card_ids.items()
                },
                "traits": {
                    key: len(card_ids)
                    for key, card_ids in trait_card_ids.items()
                },
                "identity_fingerprint": document["identity_fingerprint"],
                "source_catalog_fingerprint": document[
                    "source_catalog_fingerprint"
                ],
            },
            indent=2,
        )
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--library", type=Path, default=DEFAULT_LIBRARY)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    snapshot_identity(args.library.resolve(), args.output.resolve())


if __name__ == "__main__":
    main()
