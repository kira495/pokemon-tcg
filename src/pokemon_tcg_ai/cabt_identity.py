"""Compact, validated CABT attack and static identity mapping."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any


CABT_IDENTITY_SCHEMA_VERSION = 3
DEFAULT_CABT_IDENTITY_PATH = (
    Path(__file__).resolve().parent / "catalogs" / "cabt_identity_v3.json"
)
TRAIT_IDENTITY_KEYS = frozenset(
    {
        "ex",
        "mega_ex",
        "tera",
        "ace_spec",
        "pokemon_item",
        "ancient",
        "future",
    }
)
ENERGY_KIND_IDENTITY_KEYS = frozenset({"basic", "special"})
OWNER_GROUP_IDENTITY_KEYS = frozenset(
    {
        "hop",
        "lillie",
        "iono",
        "n",
        "ethan",
        "cynthia",
        "misty",
        "arven",
        "steven",
        "marnie",
        "erika",
        "larry",
        "team_rocket",
    }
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
    trait_card_ids: Mapping[str, frozenset[int]]
    energy_kind_card_ids: Mapping[str, frozenset[int]]
    owner_group_card_ids: Mapping[str, frozenset[int]]


def cabt_identity_fingerprint(
    card_attacks: Mapping[str, Sequence[int]],
    trait_card_ids: Mapping[str, Sequence[int]],
    energy_kind_card_ids: Mapping[str, Sequence[int]],
    owner_group_card_ids: Mapping[str, Sequence[int]],
) -> str:
    canonical = json.dumps(
        {
            "card_attacks": card_attacks,
            "energy_kind_card_ids": energy_kind_card_ids,
            "owner_group_card_ids": owner_group_card_ids,
            "trait_card_ids": trait_card_ids,
        },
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


def _sparse_card_id_sets(
    raw: Mapping[str, Any],
    *,
    key: str,
    expected_keys: frozenset[str],
    known_card_ids: frozenset[int],
) -> tuple[
    dict[str, tuple[int, ...]],
    Mapping[str, frozenset[int]],
]:
    path = f"identity.{key}"
    raw_sets = _object(raw.get(key), path)
    actual_keys = set(raw_sets)
    if actual_keys != expected_keys:
        unknown = sorted(actual_keys - expected_keys, key=repr)
        missing = sorted(expected_keys - actual_keys)
        details = []
        if unknown:
            details.append(f"unknown keys {unknown}")
        if missing:
            details.append(f"missing keys {missing}")
        raise CabtIdentityError(
            f"{path} must contain the exact supported key set: "
            + ", ".join(details)
        )

    canonical: dict[str, tuple[int, ...]] = {}
    loaded: dict[str, frozenset[int]] = {}
    for set_key in sorted(expected_keys):
        set_path = f"{path}.{set_key}"
        raw_ids = raw_sets[set_key]
        if isinstance(raw_ids, (str, bytes)) or not isinstance(
            raw_ids,
            Sequence,
        ):
            raise CabtIdentityError(f"{set_path} must be an array")
        ids: list[int] = []
        for index, card_id in enumerate(raw_ids):
            if isinstance(card_id, bool) or not isinstance(card_id, int):
                raise CabtIdentityError(
                    f"{set_path}[{index}] must be an integer"
                )
            ids.append(card_id)
        if len(ids) != len(set(ids)):
            raise CabtIdentityError(f"{set_path} contains duplicate card IDs")
        if ids != sorted(ids):
            raise CabtIdentityError(
                f"{set_path} card IDs must be sorted in ascending order"
            )
        unknown_ids = sorted(set(ids) - known_card_ids)
        if unknown_ids:
            raise CabtIdentityError(
                f"{set_path} contains unknown card IDs {unknown_ids}"
            )
        canonical[set_key] = tuple(ids)
        loaded[set_key] = frozenset(ids)
    return canonical, MappingProxyType(loaded)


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

    known_card_ids = frozenset(attack_ids_by_card)
    canonical_trait_ids, trait_card_ids = _sparse_card_id_sets(
        raw,
        key="trait_card_ids",
        expected_keys=TRAIT_IDENTITY_KEYS,
        known_card_ids=known_card_ids,
    )
    canonical_energy_kind_ids, energy_kind_card_ids = _sparse_card_id_sets(
        raw,
        key="energy_kind_card_ids",
        expected_keys=ENERGY_KIND_IDENTITY_KEYS,
        known_card_ids=known_card_ids,
    )
    canonical_owner_group_ids, owner_group_card_ids = _sparse_card_id_sets(
        raw,
        key="owner_group_card_ids",
        expected_keys=OWNER_GROUP_IDENTITY_KEYS,
        known_card_ids=known_card_ids,
    )
    owner_groups_by_card: dict[int, list[str]] = {}
    for owner_group, card_ids in owner_group_card_ids.items():
        for card_id in card_ids:
            owner_groups_by_card.setdefault(card_id, []).append(owner_group)
    ambiguous_owner_ids = {
        card_id: sorted(owner_groups)
        for card_id, owner_groups in owner_groups_by_card.items()
        if len(owner_groups) > 1
    }
    if ambiguous_owner_ids:
        raise CabtIdentityError(
            "identity.owner_group_card_ids assigns multiple owner groups to "
            f"one card: {ambiguous_owner_ids}"
        )
    overlapping_energy_ids = (
        energy_kind_card_ids["basic"] & energy_kind_card_ids["special"]
    )
    if overlapping_energy_ids:
        raise CabtIdentityError(
            "identity.energy_kind_card_ids assigns cards to both basic and "
            f"special energy: {sorted(overlapping_energy_ids)}"
        )

    fingerprint = _string(raw, "identity_fingerprint", "identity")
    computed = cabt_identity_fingerprint(
        card_attacks,
        canonical_trait_ids,
        canonical_energy_kind_ids,
        canonical_owner_group_ids,
    )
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
        trait_card_ids=trait_card_ids,
        energy_kind_card_ids=energy_kind_card_ids,
        owner_group_card_ids=owner_group_card_ids,
    )


__all__ = [
    "CABT_IDENTITY_SCHEMA_VERSION",
    "DEFAULT_CABT_IDENTITY_PATH",
    "ENERGY_KIND_IDENTITY_KEYS",
    "OWNER_GROUP_IDENTITY_KEYS",
    "TRAIT_IDENTITY_KEYS",
    "AttackOwner",
    "CabtIdentity",
    "CabtIdentityError",
    "cabt_identity_fingerprint",
    "load_cabt_identity",
]
