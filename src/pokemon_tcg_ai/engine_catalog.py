"""Validated access to the static CABT card and attack catalog snapshot."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from types import MappingProxyType
from typing import Any

from .models import WireEnergyType, decode_dense_energy


ENGINE_CATALOG_SCHEMA_VERSION = 1
DEFAULT_ENGINE_CATALOG_PATH = (
    Path(__file__).resolve().parent / "catalogs" / "cabt_engine_v1.json"
)


class EngineCardType(IntEnum):
    POKEMON = 0
    ITEM = 1
    TOOL = 2
    SUPPORTER = 3
    STADIUM = 4
    BASIC_ENERGY = 5
    SPECIAL_ENERGY = 6


class EnginePokemonType(IntEnum):
    NOT_POKEMON = 0
    NORMAL = 1
    POKEMON_ITEM = 2
    EX = 3
    MEGA_EX = 4


class EngineEvolutionType(IntEnum):
    NOT_POKEMON = 0
    BASIC = 1
    STAGE_1 = 2
    STAGE_2 = 3


class EngineCatalogError(ValueError):
    pass


@dataclass(frozen=True)
class EngineSkillRecord:
    name: str
    text: str


@dataclass(frozen=True)
class EngineAttackRecord:
    attack_id: int
    name: str
    text: str
    damage: int
    energies: tuple[WireEnergyType, ...]
    raw_energy_indices: tuple[int, ...]


@dataclass(frozen=True)
class EngineCardRecord:
    card_id: int
    name: str
    card_type: EngineCardType
    pokemon_type: EnginePokemonType
    evolution_type: EngineEvolutionType
    retreat_cost: int
    hp: int
    weakness: WireEnergyType | None
    resistance: WireEnergyType | None
    energy_type: WireEnergyType
    basic: bool
    stage1: bool
    stage2: bool
    ex: bool
    mega_ex: bool
    tera: bool
    ace_spec: bool
    evolves_from: str | None
    skills: tuple[EngineSkillRecord, ...]
    attack_ids: tuple[int, ...]


@dataclass(frozen=True)
class EngineCatalog:
    schema_version: int
    fingerprint: str
    source: Mapping[str, str]
    cards: Mapping[int, EngineCardRecord]
    attacks: Mapping[int, EngineAttackRecord]


def engine_catalog_fingerprint(
    cards: Sequence[Mapping[str, Any]],
    attacks: Sequence[Mapping[str, Any]],
) -> str:
    canonical = json.dumps(
        {"cards": cards, "attacks": attacks},
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _object(value: Any, path: str) -> Mapping[str, Any]:
    if not isinstance(value, Mapping):
        raise EngineCatalogError(f"{path} must be an object")
    return value


def _array(value: Any, path: str) -> Sequence[Any]:
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        raise EngineCatalogError(f"{path} must be an array")
    return value


def _int(raw: Mapping[str, Any], key: str, path: str) -> int:
    value = raw.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        raise EngineCatalogError(f"{path}.{key} must be an integer")
    return value


def _bool(raw: Mapping[str, Any], key: str, path: str) -> bool:
    value = raw.get(key)
    if not isinstance(value, bool):
        raise EngineCatalogError(f"{path}.{key} must be a boolean")
    return value


def _str(raw: Mapping[str, Any], key: str, path: str) -> str:
    value = raw.get(key)
    if not isinstance(value, str):
        raise EngineCatalogError(f"{path}.{key} must be a string")
    return value


def _optional_energy(value: Any, path: str) -> WireEnergyType | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        raise EngineCatalogError(f"{path} must be an energy index or null")
    return decode_dense_energy(value)


def _enum(enum_type: type[IntEnum], value: int, path: str) -> IntEnum:
    try:
        return enum_type(value)
    except ValueError as exc:
        raise EngineCatalogError(
            f"{path} has unknown {enum_type.__name__} value {value}"
        ) from exc


def _parse_attack(raw_value: Any, index: int) -> EngineAttackRecord:
    path = f"attacks[{index}]"
    raw = _object(raw_value, path)
    raw_energies = _array(raw.get("energies"), f"{path}.energies")
    energy_indices: list[int] = []
    for energy_index, value in enumerate(raw_energies):
        if isinstance(value, bool) or not isinstance(value, int):
            raise EngineCatalogError(
                f"{path}.energies[{energy_index}] must be an integer"
            )
        energy_indices.append(value)
    return EngineAttackRecord(
        attack_id=_int(raw, "attackId", path),
        name=_str(raw, "name", path).strip(),
        text=_str(raw, "text", path),
        damage=_int(raw, "damage", path),
        energies=tuple(decode_dense_energy(value) for value in energy_indices),
        raw_energy_indices=tuple(energy_indices),
    )


def _parse_card(raw_value: Any, index: int) -> EngineCardRecord:
    path = f"cards[{index}]"
    raw = _object(raw_value, path)
    raw_skills = _array(raw.get("skills"), f"{path}.skills")
    skills: list[EngineSkillRecord] = []
    for skill_index, raw_skill in enumerate(raw_skills):
        skill_path = f"{path}.skills[{skill_index}]"
        skill = _object(raw_skill, skill_path)
        skills.append(
            EngineSkillRecord(
                name=_str(skill, "name", skill_path).strip(),
                text=_str(skill, "text", skill_path),
            )
        )
    raw_attacks = _array(raw.get("attacks"), f"{path}.attacks")
    attack_ids: list[int] = []
    for attack_index, value in enumerate(raw_attacks):
        if isinstance(value, bool) or not isinstance(value, int):
            raise EngineCatalogError(
                f"{path}.attacks[{attack_index}] must be an integer"
            )
        attack_ids.append(value)

    evolves_from = raw.get("evolvesFrom")
    if evolves_from is not None and not isinstance(evolves_from, str):
        raise EngineCatalogError(f"{path}.evolvesFrom must be a string or null")
    card_type = _enum(
        EngineCardType,
        _int(raw, "cardType", path),
        f"{path}.cardType",
    )
    pokemon_type = _enum(
        EnginePokemonType,
        _int(raw, "pokemonType", path),
        f"{path}.pokemonType",
    )
    evolution_type = _enum(
        EngineEvolutionType,
        _int(raw, "evolutionType", path),
        f"{path}.evolutionType",
    )
    return EngineCardRecord(
        card_id=_int(raw, "cardId", path),
        name=_str(raw, "name", path),
        card_type=card_type,
        pokemon_type=pokemon_type,
        evolution_type=evolution_type,
        retreat_cost=_int(raw, "retreatCost", path),
        hp=_int(raw, "hp", path),
        weakness=_optional_energy(raw.get("weakness"), f"{path}.weakness"),
        resistance=_optional_energy(
            raw.get("resistance"),
            f"{path}.resistance",
        ),
        energy_type=_optional_energy(
            _int(raw, "energyType", path),
            f"{path}.energyType",
        ),
        basic=_bool(raw, "basic", path),
        stage1=_bool(raw, "stage1", path),
        stage2=_bool(raw, "stage2", path),
        ex=_bool(raw, "ex", path),
        mega_ex=_bool(raw, "megaEx", path),
        tera=_bool(raw, "tera", path),
        ace_spec=_bool(raw, "aceSpec", path),
        evolves_from=evolves_from or None,
        skills=tuple(skills),
        attack_ids=tuple(attack_ids),
    )


def load_engine_catalog(
    path: str | Path = DEFAULT_ENGINE_CATALOG_PATH,
) -> EngineCatalog:
    catalog_path = Path(path)
    try:
        document = json.loads(catalog_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise EngineCatalogError(
            f"cannot load CABT engine catalog {catalog_path}: {exc}"
        ) from exc
    raw = _object(document, "catalog")
    schema_version = _int(raw, "schema_version", "catalog")
    if schema_version != ENGINE_CATALOG_SCHEMA_VERSION:
        raise EngineCatalogError(
            f"unsupported engine catalog schema version {schema_version}"
        )
    fingerprint = _str(raw, "catalog_fingerprint", "catalog")
    raw_cards = _array(raw.get("cards"), "catalog.cards")
    raw_attacks = _array(raw.get("attacks"), "catalog.attacks")
    computed = engine_catalog_fingerprint(raw_cards, raw_attacks)
    if computed != fingerprint:
        raise EngineCatalogError(
            "engine catalog fingerprint mismatch: "
            f"expected {fingerprint}, computed {computed}"
        )

    cards: dict[int, EngineCardRecord] = {}
    for index, raw_card in enumerate(raw_cards):
        card = _parse_card(raw_card, index)
        if card.card_id in cards:
            raise EngineCatalogError(f"duplicate card id {card.card_id}")
        cards[card.card_id] = card
    attacks: dict[int, EngineAttackRecord] = {}
    for index, raw_attack in enumerate(raw_attacks):
        attack = _parse_attack(raw_attack, index)
        if attack.attack_id in attacks:
            raise EngineCatalogError(f"duplicate attack id {attack.attack_id}")
        attacks[attack.attack_id] = attack

    referenced_attacks: set[int] = set()
    for card in cards.values():
        for attack_id in card.attack_ids:
            if attack_id not in attacks:
                raise EngineCatalogError(
                    f"card {card.card_id} references missing attack {attack_id}"
                )
            if attack_id in referenced_attacks:
                raise EngineCatalogError(
                    f"attack {attack_id} belongs to multiple cards"
                )
            referenced_attacks.add(attack_id)
        flags = (card.basic, card.stage1, card.stage2)
        expected_flags = {
            EngineEvolutionType.NOT_POKEMON: (False, False, False),
            EngineEvolutionType.BASIC: (True, False, False),
            EngineEvolutionType.STAGE_1: (False, True, False),
            EngineEvolutionType.STAGE_2: (False, False, True),
        }[card.evolution_type]
        if flags != expected_flags:
            raise EngineCatalogError(
                f"card {card.card_id} evolution flags disagree with type"
            )
    unowned_attacks = set(attacks) - referenced_attacks
    if unowned_attacks:
        preview = ", ".join(
            str(attack_id) for attack_id in sorted(unowned_attacks)[:8]
        )
        raise EngineCatalogError(
            f"{len(unowned_attacks)} attacks have no owning card: {preview}"
        )

    source_value = _object(raw.get("source"), "catalog.source")
    source: dict[str, str] = {}
    for key, value in source_value.items():
        if not isinstance(key, str) or not isinstance(value, str):
            raise EngineCatalogError("catalog.source must map strings to strings")
        source[key] = value
    return EngineCatalog(
        schema_version=schema_version,
        fingerprint=fingerprint,
        source=MappingProxyType(source),
        cards=MappingProxyType(cards),
        attacks=MappingProxyType(attacks),
    )


__all__ = [
    "DEFAULT_ENGINE_CATALOG_PATH",
    "ENGINE_CATALOG_SCHEMA_VERSION",
    "EngineAttackRecord",
    "EngineCardRecord",
    "EngineCardType",
    "EngineCatalog",
    "EngineCatalogError",
    "EngineEvolutionType",
    "EnginePokemonType",
    "EngineSkillRecord",
    "engine_catalog_fingerprint",
    "load_engine_catalog",
]
