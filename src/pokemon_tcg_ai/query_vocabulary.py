"""Registered answers for query tokens emitted by the Effect IR grammar."""

from __future__ import annotations

import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, fields, is_dataclass
from enum import Enum
from types import MappingProxyType
from typing import Any

from .effect_ir import SemanticEffect
from .models import (
    CardDefinition,
    CardKind,
    CardTrait,
    EnergyKind,
    EnergyType,
    OwnerGroup,
    PokemonStage,
    StatusCondition,
    TrainerKind,
)


class QueryTokenScope(str, Enum):
    STATIC = "static"
    RUNTIME = "runtime"


StaticQueryResolver = Callable[[CardDefinition], bool]


@dataclass(frozen=True)
class QueryTokenResolver:
    token: str
    scope: QueryTokenScope
    resolver: StaticQueryResolver | None
    wildcard: bool = False
    historical: bool = False

    def matches(self, card: CardDefinition) -> bool:
        if self.scope != QueryTokenScope.STATIC or self.resolver is None:
            raise TypeError(f"{self.token} requires runtime state")
        return self.resolver(card)


def _equals(attribute: str, expected: Any) -> StaticQueryResolver:
    return lambda card: getattr(card, attribute) == expected


def _card_trait(trait: CardTrait) -> StaticQueryResolver:
    return lambda card: trait in card.traits


def _pokemon_type(energy_type: EnergyType) -> StaticQueryResolver:
    return lambda card: (
        card.card_kind == CardKind.POKEMON
        and card.energy_type == energy_type
    )


def _energy_type(energy_type: EnergyType) -> StaticQueryResolver:
    return lambda card: (
        card.card_kind == CardKind.ENERGY
        and card.energy_type == energy_type
    )


def _weakness(energy_type: EnergyType) -> StaticQueryResolver:
    return lambda card: card.weakness_type == energy_type


def _resistance(energy_type: EnergyType) -> StaticQueryResolver:
    return lambda card: card.resistance_type == energy_type


def _owner_group(owner_group: OwnerGroup) -> StaticQueryResolver:
    # Effect grammar owner-group tokens mean "<owner>'s Pokémon". Printed
    # Trainer/Energy names retain owner_group for indexing but do not answer
    # this query predicate.
    return lambda card: card.is_pokemon and card.owner_group == owner_group


_ENERGY_QUERY_TYPES: Mapping[str, EnergyType] = MappingProxyType(
    {
        "colorless": EnergyType.COLORLESS,
        "grass": EnergyType.GRASS,
        "fire": EnergyType.FIRE,
        "water": EnergyType.WATER,
        "lightning": EnergyType.LIGHTNING,
        "psychic": EnergyType.PSYCHIC,
        "fighting": EnergyType.FIGHTING,
        "darkness": EnergyType.DARKNESS,
        "metal": EnergyType.METAL,
        "dragon": EnergyType.DRAGON,
    }
)

_concrete_rule_box_resolvers: tuple[StaticQueryResolver, ...] = (
    lambda card: card.is_ex,
    lambda card: False,  # Historical Pokémon V; absent from this corpus.
)


def _any_rule_box(card: CardDefinition) -> bool:
    return any(resolver(card) for resolver in _concrete_rule_box_resolvers)


def _entries() -> tuple[QueryTokenResolver, ...]:
    static = QueryTokenScope.STATIC
    runtime = QueryTokenScope.RUNTIME
    entries = [
        QueryTokenResolver(
            "category:any_card",
            static,
            lambda card: True,
            wildcard=True,
        ),
        QueryTokenResolver(
            "category:pokemon",
            static,
            _equals("kind", CardKind.POKEMON),
        ),
        QueryTokenResolver(
            "category:energy",
            static,
            _equals("kind", CardKind.ENERGY),
        ),
        QueryTokenResolver(
            "category:trainer",
            static,
            _equals("kind", CardKind.TRAINER),
        ),
        QueryTokenResolver(
            "category:item",
            static,
            _equals("trainer_kind", TrainerKind.ITEM),
        ),
        QueryTokenResolver(
            "category:supporter",
            static,
            _equals("trainer_kind", TrainerKind.SUPPORTER),
        ),
        QueryTokenResolver(
            "category:stadium",
            static,
            _equals("trainer_kind", TrainerKind.STADIUM),
        ),
        QueryTokenResolver(
            "category:pokemon_tool",
            static,
            _equals("trainer_kind", TrainerKind.TOOL),
        ),
        QueryTokenResolver(
            "stage:basic",
            static,
            _equals("pokemon_stage", PokemonStage.BASIC),
        ),
        QueryTokenResolver(
            "stage:stage_1",
            static,
            _equals("pokemon_stage", PokemonStage.STAGE_1),
        ),
        QueryTokenResolver(
            "stage:stage_2",
            static,
            _equals("pokemon_stage", PokemonStage.STAGE_2),
        ),
        QueryTokenResolver(
            "stage:evolution",
            static,
            lambda card: card.pokemon_stage
            in {PokemonStage.STAGE_1, PokemonStage.STAGE_2},
        ),
        QueryTokenResolver(
            "rule_box:ex",
            static,
            lambda card: card.is_ex,
        ),
        QueryTokenResolver(
            "rule_box:v",
            static,
            _concrete_rule_box_resolvers[1],
            historical=True,
        ),
        QueryTokenResolver(
            "rule_box:any",
            static,
            _any_rule_box,
            wildcard=True,
        ),
        QueryTokenResolver(
            "energy_class:basic",
            static,
            _equals("energy_kind", EnergyKind.BASIC),
        ),
        QueryTokenResolver(
            "energy_class:special",
            static,
            _equals("energy_kind", EnergyKind.SPECIAL),
        ),
        QueryTokenResolver(
            "trait:tera",
            static,
            _card_trait(CardTrait.TERA),
        ),
        QueryTokenResolver(
            "trait:mega_evolution",
            static,
            _card_trait(CardTrait.MEGA_EX),
        ),
        QueryTokenResolver(
            "trait:ancient",
            static,
            _card_trait(CardTrait.ANCIENT),
        ),
        QueryTokenResolver(
            "trait:future",
            static,
            _card_trait(CardTrait.FUTURE),
        ),
        QueryTokenResolver(
            "has_attack:round",
            static,
            lambda card: any(
                attack.clean_name.casefold() == "round"
                for attack in card.attacks
            ),
        ),
    ]
    entries.extend(
        QueryTokenResolver(
            f"pokemon_type:{slug}",
            static,
            _pokemon_type(energy_type),
        )
        for slug, energy_type in _ENERGY_QUERY_TYPES.items()
    )
    entries.extend(
        QueryTokenResolver(
            f"energy_type:{slug}",
            static,
            _energy_type(energy_type),
        )
        for slug, energy_type in _ENERGY_QUERY_TYPES.items()
    )
    entries.extend(
        QueryTokenResolver(
            f"weakness:{slug}",
            static,
            _weakness(energy_type),
        )
        for slug, energy_type in _ENERGY_QUERY_TYPES.items()
    )
    entries.extend(
        QueryTokenResolver(
            f"resistance:{slug}",
            static,
            _resistance(energy_type),
        )
        for slug, energy_type in _ENERGY_QUERY_TYPES.items()
    )
    entries.extend(
        QueryTokenResolver(
            f"owner_group:{owner_group.value}",
            static,
            _owner_group(owner_group),
        )
        for owner_group in OwnerGroup
    )
    entries.extend(
        QueryTokenResolver(
            f"{namespace}:{status.value}",
            runtime,
            None,
        )
        for namespace in ("status", "special_condition")
        for status in StatusCondition
    )
    entries.extend(
        QueryTokenResolver(token, runtime, None)
        for token in (
            "source:active_pokemon",
            "source:benched_pokemon",
        )
    )
    return tuple(entries)


_QUERY_ENTRIES = _entries()
_query_vocabulary = {entry.token: entry for entry in _QUERY_ENTRIES}
if len(_query_vocabulary) != len(_QUERY_ENTRIES):
    raise RuntimeError("query vocabulary contains duplicate tokens")
QUERY_VOCABULARY: Mapping[str, QueryTokenResolver] = MappingProxyType(
    _query_vocabulary
)

_QUERY_TOKEN_PATTERN = re.compile(r"^[a-z_]+:[A-Za-z0-9_]+$")


def _iter_query_tokens(value: Any):
    if isinstance(value, Enum):
        return
    if isinstance(value, str):
        if _QUERY_TOKEN_PATTERN.fullmatch(value):
            yield value
        return
    if is_dataclass(value) and not isinstance(value, type):
        for field_info in fields(value):
            yield from _iter_query_tokens(getattr(value, field_info.name))
        return
    if isinstance(value, Mapping):
        for item in value.values():
            yield from _iter_query_tokens(item)
        return
    if isinstance(value, (tuple, list)):
        for item in value:
            yield from _iter_query_tokens(item)


def collect_query_tokens(
    effects: Iterable[SemanticEffect],
) -> frozenset[str]:
    """Collect query operands, excluding source metadata and printed text."""

    tokens: set[str] = set()
    for effect in effects:
        tokens.update(_iter_query_tokens(effect.activation))
        tokens.update(_iter_query_tokens(effect.body))
    return frozenset(tokens)


__all__ = [
    "QUERY_VOCABULARY",
    "QueryTokenResolver",
    "QueryTokenScope",
    "collect_query_tokens",
]
