"""Domain models for cards and runtime game state.

The project has two very different kinds of data:

* immutable card definitions loaded from the CSV card database
* mutable card instances and Pokemon-in-play objects from CABT observations

Keeping those separate prevents runtime state from being smuggled into card
metadata, or CSV metadata into board state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable, Mapping


class CardKind(str, Enum):
    POKEMON = "pokemon"
    ENERGY = "energy"
    TRAINER = "trainer"
    UNKNOWN = "unknown"


class PokemonStage(str, Enum):
    BASIC = "basic"
    STAGE_1 = "stage_1"
    STAGE_2 = "stage_2"
    NOT_POKEMON = "not_pokemon"

    @classmethod
    def from_label(cls, label: str) -> PokemonStage:
        if label == "Basic Pokemon" or label == "Basic Pokémon":
            return cls.BASIC
        if label == "Stage 1 Pokemon" or label == "Stage 1 Pokémon":
            return cls.STAGE_1
        if label == "Stage 2 Pokemon" or label == "Stage 2 Pokémon":
            return cls.STAGE_2
        return cls.NOT_POKEMON

    @property
    def level(self) -> int | None:
        if self == PokemonStage.BASIC:
            return 0
        if self == PokemonStage.STAGE_1:
            return 1
        if self == PokemonStage.STAGE_2:
            return 2
        return None


class EnergyType(str, Enum):
    GRASS = "G"
    FIRE = "R"
    WATER = "W"
    LIGHTNING = "L"
    PSYCHIC = "P"
    FIGHTING = "F"
    DARKNESS = "D"
    METAL = "M"
    DRAGON = "N"
    COLORLESS = "C"
    ANY = "A"
    UNKNOWN = "unknown"

    @classmethod
    def from_symbol(cls, symbol: str) -> EnergyType:
        clean = symbol.strip("{} ")
        for item in cls:
            if item.value == clean:
                return item
        if clean in {"竜", "Dragon"}:
            return cls.DRAGON
        return cls.UNKNOWN


class TrainerKind(str, Enum):
    ITEM = "item"
    SUPPORTER = "supporter"
    STADIUM = "stadium"
    TOOL = "tool"
    NOT_TRAINER = "not_trainer"

    @classmethod
    def from_label(cls, label: str) -> TrainerKind:
        mapping = {
            "Item": cls.ITEM,
            "Supporter": cls.SUPPORTER,
            "Stadium": cls.STADIUM,
            "Pokemon Tool": cls.TOOL,
            "Pokémon Tool": cls.TOOL,
        }
        return mapping.get(label, cls.NOT_TRAINER)


class Zone(str, Enum):
    ACTIVE = "active"
    BENCH = "bench"
    HAND = "hand"
    DECK = "deck"
    DISCARD = "discard"
    PRIZE = "prize"
    LOST = "lost"
    UNKNOWN = "unknown"

    @classmethod
    def from_area(cls, area: str | Zone | None) -> Zone:
        if isinstance(area, Zone):
            return area
        if not area:
            return cls.UNKNOWN
        normalized = str(area).lower()
        return {
            "active": cls.ACTIVE,
            "bench": cls.BENCH,
            "hand": cls.HAND,
            "deck": cls.DECK,
            "discard": cls.DISCARD,
            "prize": cls.PRIZE,
        }.get(normalized, cls.UNKNOWN)


class StatusCondition(str, Enum):
    ASLEEP = "asleep"
    BURNED = "burned"
    CONFUSED = "confused"
    PARALYZED = "paralyzed"
    POISONED = "poisoned"


class EffectKind(str, Enum):
    UNKNOWN = "unknown"
    DRAW = "draw"
    SEARCH = "search"
    ATTACH_ENERGY = "attach_energy"
    SWITCH = "switch"
    GUST = "gust"
    HEAL = "heal"
    DISCARD = "discard"
    RECOVER = "recover"
    BENCH = "bench"
    EVOLVE = "evolve"
    DAMAGE_MODIFIER = "damage_modifier"
    STATUS_CONDITION = "status_condition"
    PREVENT_DAMAGE = "prevent_damage"
    RETREAT_MODIFIER = "retreat_modifier"
    PRIZE_MODIFIER = "prize_modifier"
    DECK_MANIPULATION = "deck_manipulation"


class EffectTiming(str, Enum):
    UNKNOWN = "unknown"
    IMMEDIATE = "immediate"
    PASSIVE = "passive"
    ON_ATTACH = "on_attach"
    ON_ATTACK = "on_attack"
    ON_DAMAGE = "on_damage"
    ON_KNOCKOUT = "on_knockout"
    ON_PLAY = "on_play"
    ONCE_PER_TURN = "once_per_turn"
    CHECKUP = "checkup"
    END_OF_TURN = "end_of_turn"


@dataclass(frozen=True)
class EnergyCost:
    symbols: tuple[str, ...] = ()

    @property
    def total(self) -> int:
        return len(self.symbols)

    @property
    def typed(self) -> tuple[EnergyType, ...]:
        return tuple(EnergyType.from_symbol(symbol) for symbol in self.symbols if symbol != "C")

    @property
    def colorless_count(self) -> int:
        return sum(1 for symbol in self.symbols if symbol == "C")


@dataclass(frozen=True)
class EffectDefinition:
    source_card_id: int
    source_name: str
    source_kind: str
    raw_text: str
    kind: EffectKind = EffectKind.UNKNOWN
    timing: EffectTiming = EffectTiming.UNKNOWN
    tags: tuple[str, ...] = ()
    confidence: str = "raw"


@dataclass(frozen=True)
class AttackDefinition:
    name: str
    cost: str
    damage: str
    effect: str
    cost_symbols: tuple[str, ...] = ()
    effects: tuple[EffectDefinition, ...] = ()

    @property
    def is_ability(self) -> bool:
        return self.name.startswith("[Ability]")

    @property
    def clean_name(self) -> str:
        return self.name.removeprefix("[Ability]").strip()

    @property
    def energy_cost(self) -> EnergyCost:
        return EnergyCost(self.cost_symbols)


@dataclass(frozen=True)
class CardDefinition:
    card_id: int
    name: str
    stage_label: str
    rule: str
    category: str
    previous_stage: str
    hp: int | None
    card_type: str
    weakness: str
    resistance: str
    retreat: int | None
    attacks: tuple[AttackDefinition, ...] = ()
    expansion: str = ""
    collection_no: str = ""
    effects: tuple[EffectDefinition, ...] = ()

    @property
    def stage(self) -> str:
        """Compatibility name for the old CSV stage/type field."""
        return self.stage_label

    @property
    def kind(self) -> CardKind:
        if self.pokemon_stage != PokemonStage.NOT_POKEMON:
            return CardKind.POKEMON
        if "Energy" in self.stage_label:
            return CardKind.ENERGY
        if self.trainer_kind != TrainerKind.NOT_TRAINER:
            return CardKind.TRAINER
        return CardKind.UNKNOWN

    @property
    def pokemon_stage(self) -> PokemonStage:
        return PokemonStage.from_label(self.stage_label)

    @property
    def stage_level(self) -> int | None:
        return self.pokemon_stage.level

    @property
    def trainer_kind(self) -> TrainerKind:
        return TrainerKind.from_label(self.stage_label)

    @property
    def energy_type(self) -> EnergyType:
        return EnergyType.from_symbol(self.card_type)

    @property
    def is_pokemon(self) -> bool:
        return self.kind == CardKind.POKEMON

    @property
    def is_basic_pokemon(self) -> bool:
        return self.pokemon_stage == PokemonStage.BASIC

    @property
    def is_stage1(self) -> bool:
        return self.pokemon_stage == PokemonStage.STAGE_1

    @property
    def is_stage2(self) -> bool:
        return self.pokemon_stage == PokemonStage.STAGE_2

    @property
    def is_energy(self) -> bool:
        return self.kind == CardKind.ENERGY

    @property
    def is_basic_energy(self) -> bool:
        return self.stage_label == "Basic Energy"

    @property
    def is_special_energy(self) -> bool:
        return self.stage_label == "Special Energy"

    @property
    def is_trainer(self) -> bool:
        return self.kind == CardKind.TRAINER

    @property
    def is_ex(self) -> bool:
        return "ex" in self.rule.lower()

    @property
    def prize_worth(self) -> int:
        return 2 if self.is_ex else 1

    @property
    def has_ability(self) -> bool:
        return any(attack.is_ability for attack in self.attacks)

    @property
    def all_effect_text(self) -> str:
        parts = [self.name, self.stage_label, self.rule, self.category]
        parts.extend(attack.effect for attack in self.attacks)
        parts.extend(effect.raw_text for effect in self.effects)
        return " ".join(part for part in parts if part and part != "n/a").lower()


@dataclass(frozen=True)
class PokemonCardDefinition(CardDefinition):
    pass


@dataclass(frozen=True)
class EnergyCardDefinition(CardDefinition):
    pass


@dataclass(frozen=True)
class TrainerCardDefinition(CardDefinition):
    pass


@dataclass(frozen=True)
class EvolutionLink:
    parent_name: str
    child_card_id: int
    child_name: str
    child_stage: PokemonStage
    parent_card_ids: tuple[int, ...] = ()


@dataclass(frozen=True)
class EvolutionGraph:
    children_by_parent_name: Mapping[str, tuple[EvolutionLink, ...]]
    children_by_parent_card_id: Mapping[int, tuple[EvolutionLink, ...]]

    def children_for_name(self, name: str) -> tuple[EvolutionLink, ...]:
        return self.children_by_parent_name.get(name, ())

    def children_for_card_id(self, card_id: int) -> tuple[EvolutionLink, ...]:
        return self.children_by_parent_card_id.get(card_id, ())


@dataclass(frozen=True)
class CardInstance:
    card_id: int
    serial: int | None = None
    player_index: int | None = None
    zone: Zone = Zone.UNKNOWN
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> int:
        return self.card_id


@dataclass(frozen=True)
class AttachedEnergy:
    card: CardInstance

    @property
    def card_id(self) -> int:
        return self.card.card_id


@dataclass(frozen=True)
class AttachedTool:
    card: CardInstance

    @property
    def card_id(self) -> int:
        return self.card.card_id


@dataclass(frozen=True)
class PokemonInPlay:
    card_id: int
    name: str
    hp: int
    max_hp: int
    energies: tuple[int, ...] = ()
    area: str | Zone = Zone.UNKNOWN
    index: int = 0
    serial: int | None = None
    player_index: int | None = None
    appeared_this_turn: bool = False
    energy_cards: tuple[CardInstance, ...] = ()
    tools: tuple[CardInstance, ...] = ()
    pre_evolution: tuple[CardInstance, ...] = ()
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def zone(self) -> Zone:
        return Zone.from_area(self.area)

    @property
    def damage(self) -> int:
        return max(0, self.max_hp - self.hp)

    @property
    def energy_count(self) -> int:
        return len(self.energies) if self.energies else len(self.energy_cards)

    @property
    def is_active(self) -> bool:
        return self.zone == Zone.ACTIVE

    @property
    def is_bench(self) -> bool:
        return self.zone == Zone.BENCH


@dataclass(frozen=True)
class BenchState:
    pokemon: tuple[PokemonInPlay, ...] = ()
    max_length: int = 5

    def __iter__(self) -> Iterable[PokemonInPlay]:
        return iter(self.pokemon)

    def __len__(self) -> int:
        return len(self.pokemon)

    def __getitem__(self, index: int) -> PokemonInPlay:
        return self.pokemon[index]

    @property
    def current_length(self) -> int:
        return len(self.pokemon)

    @property
    def is_empty(self) -> bool:
        return not self.pokemon

    @property
    def available_slots(self) -> int:
        return max(0, self.max_length - len(self.pokemon))


@dataclass(frozen=True)
class HandSnapshot:
    cards: tuple[CardInstance, ...] = ()
    visible: bool = True
    count: int | None = None

    def __iter__(self) -> Iterable[CardInstance]:
        return iter(self.cards)

    def __len__(self) -> int:
        return self.count if self.count is not None else len(self.cards)

    def __getitem__(self, index: int) -> CardInstance:
        return self.cards[index]

    @property
    def raw_cards(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(card.raw for card in self.cards)


@dataclass(frozen=True)
class TurnFlags:
    first_player: int | None = None
    supporter_played: bool = False
    stadium_played: bool = False
    energy_attached: bool = False
    retreated: bool = False
    turn_action_count: int = 0


@dataclass(frozen=True)
class PlayerSnapshot:
    index: int
    active: PokemonInPlay | None
    bench: BenchState
    hand: HandSnapshot
    deck_count: int
    prizes_left: int
    discard: tuple[CardInstance, ...]
    prize_cards: tuple[CardInstance, ...] = ()
    statuses: frozenset[StatusCondition] = frozenset()
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def hand_count(self) -> int:
        return len(self.hand)

    @property
    def discard_count(self) -> int:
        return len(self.discard)


@dataclass(frozen=True)
class GameSnapshot:
    current_player: int
    turn: int
    us: PlayerSnapshot
    opponent: PlayerSnapshot
    raw: Mapping[str, Any]
    turn_flags: TurnFlags = field(default_factory=TurnFlags)
    stadium: tuple[CardInstance, ...] = ()
    looking: Any = None
    result: int | None = None

