"""Compact, validated CABT attack identity mapping."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any


CABT_IDENTITY_SCHEMA_VERSION = 1
DEFAULT_CABT_IDENTITY_PATH = (
    Path(__file__).resolve().parent / "catalogs" / "cabt_identity_v1.json"
)


class CabtIdentityError(ValueError):
    pass


@dataclass(frozen=True)
class AttackOwner:
    card_id: int
    component_index: int


@dataclass(frozen=True)
class CabtIdentity:
    schema_version: int
    fingerprint: str
    source_catalog_fingerprint: str
    source: Mapping[str, str]
    attack_ids_by_card: Mapping[int, tuple[int, ...]]
    attack_owners: Mapping[int, AttackOwner]


def cabt_identity_fingerprint(
    card_attacks: Mapping[str, Sequence[int]],
) -> str:
    canonical = json.dumps(
        {"card_attacks": card_attacks},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise CabtIdentityError(f"{path} must be an object")
    return value


def _string(raw: Mapping[str, Any], key: str, path: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise CabtIdentityError(f"{path}.{key} must be a string")
    return value


def load_cabt_identity(
    path: str | Path = DEFAULT_CABT_IDENTITY_PATH,
) -> CabtIdentity:
    identity_path = Path(path)
    try:
        document = json.loads(identity_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise CabtIdentityError(
            f"cannot load CABT identity mapping {identity_path}: {exc}"
        ) from exc

    raw = _object(document, "identity")
    schema_version = raw.get("schema_version")
    if (
        isinstance(schema_version, bool)
        or not isinstance(schema_version, int)
    ):
        raise CabtIdentityError("identity.schema_version must be an integer")
    if schema_version != CABT_IDENTITY_SCHEMA_VERSION:
        raise CabtIdentityError(
            f"unsupported CABT identity schema version {schema_version}"
        )

    raw_card_attacks = _object(
        raw.get("card_attacks"),
        "identity.card_attacks",
    )
    card_attacks: dict[str, tuple[int, ...]] = {}
    attack_ids_by_card: dict[int, tuple[int, ...]] = {}
    attack_owners: dict[int, AttackOwner] = {}
    for raw_card_id, raw_attack_ids in raw_card_attacks.items():
        if not isinstance(raw_card_id, str) or not raw_card_id.isdigit():
            raise CabtIdentityError(
                "identity.card_attacks keys must be decimal card IDs"
            )
        card_id = int(raw_card_id)
        if str(card_id) != raw_card_id:
            raise CabtIdentityError(
                f"identity.card_attacks has non-canonical card ID {raw_card_id!r}"
            )
        if isinstance(raw_attack_ids, (str, bytes)) or not isinstance(
            raw_attack_ids,
            Sequence,
        ):
            raise CabtIdentityError(
                f"identity.card_attacks.{raw_card_id} must be an array"
            )
        attack_ids: list[int] = []
        for component_index, attack_id in enumerate(raw_attack_ids):
            if isinstance(attack_id, bool) or not isinstance(attack_id, int):
                raise CabtIdentityError(
                    f"identity.card_attacks.{raw_card_id}"
                    f"[{component_index}] must be an integer"
                )
            if attack_id in attack_owners:
                owner = attack_owners[attack_id]
                raise CabtIdentityError(
                    f"attack {attack_id} belongs to both card "
                    f"{owner.card_id} and card {card_id}"
                )
            attack_ids.append(attack_id)
            attack_owners[attack_id] = AttackOwner(
                card_id=card_id,
                component_index=component_index,
            )
        card_attacks[raw_card_id] = tuple(attack_ids)
        attack_ids_by_card[card_id] = tuple(attack_ids)

    fingerprint = _string(raw, "identity_fingerprint", "identity")
    computed = cabt_identity_fingerprint(card_attacks)
    if computed != fingerprint:
        raise CabtIdentityError(
            "CABT identity fingerprint mismatch: "
            f"expected {fingerprint}, computed {computed}"
        )

    raw_source = _object(raw.get("source"), "identity.source")
    source: dict[str, str] = {}
    for key, value in raw_source.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise CabtIdentityError(
                "identity.source must map strings to strings"
            )
        source[key] = value

    return CabtIdentity(
        schema_version=schema_version,
        fingerprint=fingerprint,
        source_catalog_fingerprint=_string(
            raw,
            "source_catalog_fingerprint",
            "identity",
        ),
        source=MappingProxyType(source),
        attack_ids_by_card=MappingProxyType(attack_ids_by_card),
        attack_owners=MappingProxyType(attack_owners),
    )


__all__ = [
    "CABT_IDENTITY_SCHEMA_VERSION",
    "DEFAULT_CABT_IDENTITY_PATH",
    "AttackOwner",
    "CabtIdentity",
    "CabtIdentityError",
    "cabt_identity_fingerprint",
    "load_cabt_identity",
]
