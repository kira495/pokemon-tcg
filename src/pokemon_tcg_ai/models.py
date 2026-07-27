"""Domain models for cards and runtime game state.

The project has two very different kinds of data:

* immutable card definitions built from printed CSV and CABT identities
* mutable card instances and Pokemon-in-play objects from CABT observations

Keeping those separate prevents runtime state from being smuggled into card
metadata, or CSV metadata into board state.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum, IntEnum
from typing import Any, Mapping

from .cabt_protocol import AreaType, GameResult
from .effect_ir import SemanticEffect


class CardKind(str, Enum):
    POKEMON = "pokemon"
    ENERGY = "energy"
    TRAINER = "trainer"
    UNKNOWN = "unknown"


class PlayerIndex(IntEnum):
    PLAYER_0 = 0
    PLAYER_1 = 1


WirePlayerIndex = PlayerIndex | int


def decode_player_index(index: int) -> WirePlayerIndex:
    """Type known player identities while preserving future wire values."""

    if isinstance(index, bool):
        return index
    try:
        return PlayerIndex(index)
    except ValueError:
        return index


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
    """Canonical energy identity shared by CSV, engine, and observation data."""

    COLORLESS = "C"
    GRASS = "G"
    FIRE = "R"
    WATER = "W"
    LIGHTNING = "L"
    PSYCHIC = "P"
    FIGHTING = "F"
    DARKNESS = "D"
    METAL = "M"
    DRAGON = "N"
    ANY = "A"
    PSYCHIC_DARKNESS = "PD"
    UNKNOWN = "unknown"

    @classmethod
    def from_symbol(cls, symbol: str) -> EnergyType:
        clean = symbol.strip("{} ").replace("●", "C")
        aliases = {
            "竜": cls.DRAGON,
            "Dragon": cls.DRAGON,
            "PsychicAndDarkness": cls.PSYCHIC_DARKNESS,
            "Psychic|Darkness": cls.PSYCHIC_DARKNESS,
        }
        if clean in aliases:
            return aliases[clean]
        for item in cls:
            if item.value == clean:
                return item
        return cls.UNKNOWN

    @classmethod
    def from_dense_index(cls, index: int) -> EnergyType:
        if isinstance(index, bool):
            return cls.UNKNOWN
        dense = (
            cls.COLORLESS,
            cls.GRASS,
            cls.FIRE,
            cls.WATER,
            cls.LIGHTNING,
            cls.PSYCHIC,
            cls.FIGHTING,
            cls.DARKNESS,
            cls.METAL,
            cls.DRAGON,
            cls.ANY,
            cls.PSYCHIC_DARKNESS,
        )
        return dense[index] if 0 <= index < len(dense) else cls.UNKNOWN

    @classmethod
    def from_engine_mask(cls, mask: int) -> EnergyType:
        if isinstance(mask, bool):
            return cls.UNKNOWN
        return {
            0: cls.COLORLESS,
            1: cls.GRASS,
            2: cls.FIRE,
            4: cls.WATER,
            8: cls.LIGHTNING,
            16: cls.PSYCHIC,
            32: cls.FIGHTING,
            64: cls.DARKNESS,
            128: cls.METAL,
            256: cls.DRAGON,
            511: cls.ANY,
            80: cls.PSYCHIC_DARKNESS,
        }.get(mask, cls.UNKNOWN)

    @property
    def dense_index(self) -> int | None:
        dense = (
            EnergyType.COLORLESS,
            EnergyType.GRASS,
            EnergyType.FIRE,
            EnergyType.WATER,
            EnergyType.LIGHTNING,
            EnergyType.PSYCHIC,
            EnergyType.FIGHTING,
            EnergyType.DARKNESS,
            EnergyType.METAL,
            EnergyType.DRAGON,
            EnergyType.ANY,
            EnergyType.PSYCHIC_DARKNESS,
        )
        return dense.index(self) if self in dense else None

    @property
    def engine_mask(self) -> int | None:
        return {
            EnergyType.COLORLESS: 0,
            EnergyType.GRASS: 1,
            EnergyType.FIRE: 2,
            EnergyType.WATER: 4,
            EnergyType.LIGHTNING: 8,
            EnergyType.PSYCHIC: 16,
            EnergyType.FIGHTING: 32,
            EnergyType.DARKNESS: 64,
            EnergyType.METAL: 128,
            EnergyType.DRAGON: 256,
            EnergyType.ANY: 511,
            EnergyType.PSYCHIC_DARKNESS: 80,
        }.get(self)


WireEnergyType = EnergyType | int


def decode_dense_energy(index: int) -> WireEnergyType:
    """Decode known dense indices while preserving append-only future values."""

    decoded = EnergyType.from_dense_index(index)
    return index if decoded == EnergyType.UNKNOWN else decoded


class TrainerKind(str, Enum):
    ITEM = "item"
    SUPPORTER = "supporter"
    STADIUM = "stadium"
    # Pokemon Tool is a Trainer subtype, separate from Item.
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


class EnergyKind(str, Enum):
    BASIC = "basic"
    SPECIAL = "special"
    NOT_ENERGY = "not_energy"

    @classmethod
    def from_label(cls, label: str) -> EnergyKind:
        return {
            "Basic Energy": cls.BASIC,
            "Special Energy": cls.SPECIAL,
        }.get(label, cls.NOT_ENERGY)


class OwnerGroup(str, Enum):
    HOP = "hop"
    LILLIE = "lillie"
    IONO = "iono"
    N = "n"
    ETHAN = "ethan"
    CYNTHIA = "cynthia"
    MISTY = "misty"
    ARVEN = "arven"
    STEVEN = "steven"
    MARNIE = "marnie"
    ERIKA = "erika"
    LARRY = "larry"
    TEAM_ROCKET = "team_rocket"


class Zone(str, Enum):
    """Physical or observation-scoped location of a runtime card."""

    ACTIVE = "active"
    BENCH = "bench"
    HAND = "hand"
    DECK = "deck"
    DISCARD = "discard"
    PRIZE = "prize"
    STADIUM = "stadium"
    ENERGY = "energy"
    TOOL = "tool"
    PRE_EVOLUTION = "pre_evolution"
    LOOKING = "looking"
    UNKNOWN = "unknown"

    @classmethod
    def from_area(cls, area: str | Zone | AreaType | None) -> Zone:
        if isinstance(area, Zone):
            return area
        if isinstance(area, AreaType):
            return {
                AreaType.DECK: cls.DECK,
                AreaType.HAND: cls.HAND,
                AreaType.DISCARD: cls.DISCARD,
                AreaType.ACTIVE: cls.ACTIVE,
                AreaType.BENCH: cls.BENCH,
                AreaType.PRIZE: cls.PRIZE,
                AreaType.STADIUM: cls.STADIUM,
                AreaType.ENERGY: cls.ENERGY,
                AreaType.TOOL: cls.TOOL,
                AreaType.PRE_EVOLUTION: cls.PRE_EVOLUTION,
                AreaType.LOOKING: cls.LOOKING,
            }.get(area, cls.UNKNOWN)
        if not area:
            return cls.UNKNOWN
        normalized = str(area).lower()
        return {
            "active": cls.ACTIVE,
            "bench": cls.BENCH,
            "hand": cls.HAND,
            "deck": cls.DECK,
            "discard": cls.DISCARD,
            "trash": cls.DISCARD,
            "prize": cls.PRIZE,
            "stadium": cls.STADIUM,
            "energy": cls.ENERGY,
            "tool": cls.TOOL,
            "preevolution": cls.PRE_EVOLUTION,
            "pre_evolution": cls.PRE_EVOLUTION,
            "looking": cls.LOOKING,
        }.get(normalized, cls.UNKNOWN)


class StatusCondition(str, Enum):
    ASLEEP = "asleep"
    BURNED = "burned"
    CONFUSED = "confused"
    PARALYZED = "paralyzed"
    POISONED = "poisoned"


class BadStatus(str, Enum):
    ASLEEP = "asleep"
    PARALYZED = "paralyzed"
    CONFUSED = "confused"


@dataclass(frozen=True)
class SpecialConditions:
    """The legal CABT status shape for one Active Pokémon."""

    bad_status: BadStatus | None = None
    poisoned: bool = False
    burned: bool = False

    @property
    def all(self) -> frozenset[StatusCondition]:
        statuses: set[StatusCondition] = set()
        if self.bad_status is not None:
            statuses.add(StatusCondition(self.bad_status.value))
        if self.poisoned:
            statuses.add(StatusCondition.POISONED)
        if self.burned:
            statuses.add(StatusCondition.BURNED)
        return frozenset(statuses)


class TurnPlayerSource(str, Enum):
    TURN_START_LOG = "turn_start_log"
    TURN_FORMULA = "turn_formula"
    SETUP = "setup"
    UNKNOWN = "unknown"


class GameResultState(str, Enum):
    """Semantic state of CABT's losslessly preserved result value."""

    IN_PROGRESS = "in_progress"
    FINISHED = "finished"
    UNKNOWN = "unknown"


class ComponentKind(str, Enum):
    ATTACK = "attack"
    ABILITY = "ability"
    PLAY_EFFECT = "play_effect"
    ATTACH_EFFECT = "attach_effect"
    TERA_RULE = "tera_rule"
    CARD_RULE = "card_rule"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class ComponentReference:
    """Stable identity of one semantic component on one card definition."""

    card_id: int
    kind: ComponentKind
    component_index: int
    attack_id: int | None = None

    @property
    def stable_id(self) -> str:
        if self.attack_id is not None:
            return f"card:{self.card_id}:attack-id:{self.attack_id}"
        return (
            f"card:{self.card_id}:{self.kind.value}:"
            f"{self.component_index}"
        )


class CardTrait(str, Enum):
    EX = "ex"
    MEGA_EX = "mega_ex"
    TERA = "tera"
    ACE_SPEC = "ace_spec"
    POKEMON_ITEM = "pokemon_item"
    ANCIENT = "ancient"
    FUTURE = "future"


class PrintedDamageKind(str, Enum):
    NONE = "none"
    FIXED = "fixed"
    MULTIPLIER = "multiplier"
    PLUS = "plus"
    MINUS = "minus"
    UNKNOWN = "unknown"


@dataclass(frozen=True)
class PrintedDamage:
    """Printed CSV damage, separate from CABT's executable base damage."""

    raw: str = ""
    amount: int | None = None
    kind: PrintedDamageKind = PrintedDamageKind.NONE


@dataclass(frozen=True)
class EnergyCost:
    units: tuple[WireEnergyType, ...] = ()

    @property
    def total(self) -> int:
        return len(self.units)

    @property
    def typed(self) -> tuple[EnergyType, ...]:
        return tuple(
            energy
            for energy in self.units
            if isinstance(energy, EnergyType)
            and energy != EnergyType.COLORLESS
        )

    @property
    def colorless_count(self) -> int:
        return sum(
            energy == EnergyType.COLORLESS for energy in self.units
        )

    @property
    def symbols(self) -> tuple[str, ...]:
        return tuple(
            energy.value if isinstance(energy, EnergyType) else str(energy)
            for energy in self.units
        )


@dataclass(frozen=True)
class AttackDefinition:
    name: str
    cost: str
    damage: str
    effect: str
    attack_id: int | None = None
    card_id: int | None = None
    component_index: int = 0
    cost_types: tuple[WireEnergyType, ...] = ()
    printed_damage: PrintedDamage = field(default_factory=PrintedDamage)
    base_damage: int = 0
    semantic_effects: tuple[SemanticEffect, ...] = ()

    @property
    def is_ability(self) -> bool:
        return False

    @property
    def clean_name(self) -> str:
        return self.name.strip()

    @property
    def energy_cost(self) -> EnergyCost:
        return EnergyCost(self.cost_types)

    @property
    def cost_symbols(self) -> tuple[str, ...]:
        return self.energy_cost.symbols

    @property
    def component_reference(self) -> ComponentReference | None:
        if self.card_id is None:
            return None
        return ComponentReference(
            card_id=self.card_id,
            kind=ComponentKind.ATTACK,
            component_index=self.component_index,
            attack_id=self.attack_id,
        )


@dataclass(frozen=True)
class SkillDefinition:
    """One canonical ability, play effect, or attach effect."""

    component_index: int
    name: str
    text: str
    kind: ComponentKind
    card_id: int | None = None
    semantic_effects: tuple[SemanticEffect, ...] = ()

    @property
    def component_reference(self) -> ComponentReference | None:
        if self.card_id is None:
            return None
        return ComponentReference(
            card_id=self.card_id,
            kind=self.kind,
            component_index=self.component_index,
        )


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
    skills: tuple[SkillDefinition, ...] = ()
    expansion: str = ""
    collection_no: str = ""
    semantic_effects: tuple[SemanticEffect, ...] = ()
    card_kind: CardKind = CardKind.UNKNOWN
    pokemon_stage_value: PokemonStage = PokemonStage.NOT_POKEMON
    trainer_kind_value: TrainerKind = TrainerKind.NOT_TRAINER
    energy_kind_value: EnergyKind = EnergyKind.NOT_ENERGY
    energy_type_value: EnergyType = EnergyType.UNKNOWN
    evolves_from: str = ""
    weakness_type: EnergyType | None = None
    resistance_type: EnergyType | None = None
    traits: frozenset[CardTrait] = frozenset()
    owner_group: OwnerGroup | None = None
    cabt_identity_fingerprint: str = ""

    @property
    def stage(self) -> str:
        """Compatibility name for the old CSV stage/type field."""
        return self.stage_label

    @property
    def kind(self) -> CardKind:
        if self.card_kind != CardKind.UNKNOWN:
            return self.card_kind
        if self.pokemon_stage != PokemonStage.NOT_POKEMON:
            return CardKind.POKEMON
        if "Energy" in self.stage_label:
            return CardKind.ENERGY
        if self.trainer_kind != TrainerKind.NOT_TRAINER:
            return CardKind.TRAINER
        return CardKind.UNKNOWN

    @property
    def pokemon_stage(self) -> PokemonStage:
        if self.pokemon_stage_value != PokemonStage.NOT_POKEMON:
            return self.pokemon_stage_value
        return PokemonStage.from_label(self.stage_label)

    @property
    def stage_level(self) -> int | None:
        return self.pokemon_stage.level

    @property
    def trainer_kind(self) -> TrainerKind:
        if self.trainer_kind_value != TrainerKind.NOT_TRAINER:
            return self.trainer_kind_value
        return TrainerKind.from_label(self.stage_label)

    @property
    def energy_type(self) -> EnergyType:
        if self.energy_type_value != EnergyType.UNKNOWN:
            return self.energy_type_value
        return EnergyType.from_symbol(self.card_type)

    @property
    def energy_kind(self) -> EnergyKind:
        return self.energy_kind_value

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
        return self.energy_kind == EnergyKind.BASIC

    @property
    def is_special_energy(self) -> bool:
        return self.energy_kind == EnergyKind.SPECIAL

    @property
    def is_trainer(self) -> bool:
        return self.kind == CardKind.TRAINER

    @property
    def is_item(self) -> bool:
        return self.trainer_kind == TrainerKind.ITEM

    @property
    def is_supporter(self) -> bool:
        return self.trainer_kind == TrainerKind.SUPPORTER

    @property
    def is_stadium(self) -> bool:
        return self.trainer_kind == TrainerKind.STADIUM

    @property
    def is_tool(self) -> bool:
        return self.trainer_kind == TrainerKind.TOOL

    @property
    def is_ex(self) -> bool:
        return (
            CardTrait.EX in self.traits
            or CardTrait.MEGA_EX in self.traits
        )

    @property
    def is_mega_ex(self) -> bool:
        return CardTrait.MEGA_EX in self.traits

    @property
    def is_tera(self) -> bool:
        return CardTrait.TERA in self.traits

    @property
    def is_ace_spec(self) -> bool:
        return CardTrait.ACE_SPEC in self.traits

    @property
    def can_be_pokemon_in_play(self) -> bool:
        return self.is_pokemon or CardTrait.POKEMON_ITEM in self.traits

    @property
    def prize_worth(self) -> int:
        if self.is_mega_ex:
            return 3
        return 2 if self.is_ex else 1

    @property
    def has_ability(self) -> bool:
        return any(
            skill.kind == ComponentKind.ABILITY for skill in self.skills
        )

    @property
    def all_effect_text(self) -> str:
        parts = [self.name, self.stage_label, self.rule, self.category]
        parts.extend(attack.effect for attack in self.attacks)
        parts.extend(skill.text for skill in self.skills)
        parts.extend(effect.raw_text for effect in self.semantic_effects)
        return " ".join(part for part in parts if part and part != "n/a").lower()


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
class CardDefinitionIndex:
    """Immutable card-level indexes derived from one definition mapping."""

    cards: Mapping[int, CardDefinition]
    cards_by_name: Mapping[str, tuple[CardDefinition, ...]]
    cards_by_trait: Mapping[CardTrait, tuple[CardDefinition, ...]]
    cards_by_owner_group: Mapping[OwnerGroup, tuple[CardDefinition, ...]]
    evolution_graph: EvolutionGraph

    def named(self, name: str) -> tuple[CardDefinition, ...]:
        return self.cards_by_name.get(name, ())

    def with_trait(
        self,
        trait: CardTrait,
    ) -> tuple[CardDefinition, ...]:
        return self.cards_by_trait.get(trait, ())

    def owned_by(
        self,
        owner_group: OwnerGroup,
    ) -> tuple[CardDefinition, ...]:
        return self.cards_by_owner_group.get(owner_group, ())


@dataclass(frozen=True)
class CardReference:
    """Stable identity fields CABT exposes for a card."""

    card_id: int | None
    serial: int | None = None
    player_index: WirePlayerIndex | None = None


@dataclass(frozen=True, kw_only=True)
class SnapshotIssue:
    """A non-destructive snapshot parsing or invariant diagnostic."""

    code: str
    message: str
    path: tuple[str | int, ...]
    raw_value: Any = None


@dataclass(frozen=True)
class CardInstance:
    card_id: int
    serial: int | None = None
    player_index: WirePlayerIndex | None = None
    zone: Zone = Zone.UNKNOWN
    zone_index: int | None = None
    attached_to: CardReference | None = None
    host_zone: Zone | None = None
    host_index: int | None = None
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def id(self) -> int:
        return self.card_id

    @property
    def reference(self) -> CardReference:
        return CardReference(
            card_id=self.card_id,
            serial=self.serial,
            player_index=self.player_index,
        )


@dataclass(frozen=True)
class PokemonInPlay:
    card_id: int
    name: str
    hp: int
    max_hp: int
    energies: tuple[WireEnergyType, ...] = ()
    zone: Zone = Zone.UNKNOWN
    index: int = 0
    serial: int | None = None
    player_index: WirePlayerIndex | None = None
    appeared_this_turn: bool = False
    energy_cards: tuple[CardInstance | None, ...] = ()
    tools: tuple[CardInstance | None, ...] = ()
    evolution_stack: tuple[CardInstance | None, ...] = ()
    special_conditions: SpecialConditions = field(
        default_factory=SpecialConditions
    )
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def damage(self) -> int:
        return max(0, self.max_hp - self.hp)

    @property
    def energy_count(self) -> int:
        """Effective energy units, not the number of attached energy cards."""

        return len(self.energies)

    @property
    def energy_units(self) -> tuple[WireEnergyType, ...]:
        """Canonical known energies with future dense indices preserved."""

        return self.energies

    @property
    def energy_dense_indices(self) -> tuple[int, ...]:
        return tuple(
            energy.dense_index
            if isinstance(energy, EnergyType)
            and energy.dense_index is not None
            else int(energy)
            for energy in self.energies
        )

    @property
    def statuses(self) -> frozenset[StatusCondition]:
        return self.special_conditions.all

    @property
    def energy_card_count(self) -> int:
        return sum(card is not None for card in self.energy_cards)

    @property
    def known_energy_cards(self) -> tuple[CardInstance, ...]:
        return tuple(card for card in self.energy_cards if card is not None)

    @property
    def known_tools(self) -> tuple[CardInstance, ...]:
        return tuple(card for card in self.tools if card is not None)

    @property
    def known_evolution_stack(self) -> tuple[CardInstance, ...]:
        return tuple(
            card for card in self.evolution_stack if card is not None
        )

    @property
    def is_active(self) -> bool:
        return self.zone == Zone.ACTIVE

    @property
    def is_bench(self) -> bool:
        return self.zone == Zone.BENCH


@dataclass(frozen=True)
class TurnUsageSnapshot:
    first_player: PlayerIndex | None = None
    supporter_played: bool = False
    stadium_played: bool = False
    energy_attached: bool = False
    retreated: bool = False
    turn_action_count: int = 0


@dataclass(frozen=True)
class PlayerSnapshot:
    index: PlayerIndex
    active_slots: tuple[PokemonInPlay | None, ...]
    bench: tuple[PokemonInPlay | None, ...]
    bench_max: int
    hand: tuple[CardInstance | None, ...] | None
    hand_count: int
    deck_count: int
    prizes_left: int
    discard: tuple[CardInstance | None, ...]
    prize: tuple[CardInstance | None, ...] = ()
    deck: tuple[CardInstance | None, ...] | None = None
    active_special_conditions: SpecialConditions = field(
        default_factory=SpecialConditions
    )
    raw: Mapping[str, Any] = field(default_factory=dict)

    @property
    def active(self) -> PokemonInPlay | None:
        return self.active_slots[0] if self.active_slots else None

    @property
    def has_active_slot(self) -> bool:
        """Whether the Active spot is occupied, even when its card is hidden."""

        return bool(self.active_slots)

    @property
    def hand_visible(self) -> bool:
        return self.hand is not None

    @property
    def hand_cards(self) -> tuple[CardInstance, ...]:
        return tuple(card for card in (self.hand or ()) if card is not None)

    @property
    def prize_cards(self) -> tuple[CardInstance, ...]:
        return tuple(card for card in self.prize if card is not None)

    @property
    def statuses(self) -> frozenset[StatusCondition]:
        """Compatibility alias; statuses semantically belong to Active."""

        return self.active_special_conditions.all

    @property
    def discard_count(self) -> int:
        return len(self.discard)

    @property
    def raw_hand_cards(self) -> tuple[Mapping[str, Any], ...]:
        return tuple(card.raw for card in self.hand_cards)

    @property
    def bench_count(self) -> int:
        """Occupied bench slots, including hidden Pokémon."""

        return len(self.bench)

    @property
    def visible_bench(self) -> tuple[PokemonInPlay, ...]:
        return tuple(pokemon for pokemon in self.bench if pokemon is not None)

    @property
    def bench_available_slots(self) -> int:
        return max(0, self.bench_max - len(self.bench))


@dataclass(frozen=True)
class GameSnapshot:
    turn: int
    players: tuple[PlayerSnapshot, PlayerSnapshot]
    decision_player_index: PlayerIndex
    view_player_index: PlayerIndex
    first_player_index: PlayerIndex | None
    turn_player_index: PlayerIndex | None
    raw: Mapping[str, Any]
    turn_usage: TurnUsageSnapshot = field(default_factory=TurnUsageSnapshot)
    stadium: tuple[CardInstance | None, ...] = ()
    looking: tuple[CardInstance | None, ...] | None = None
    result: GameResult | int | None = None
    turn_player_source: TurnPlayerSource = TurnPlayerSource.UNKNOWN
    issues: tuple[SnapshotIssue, ...] = ()

    def player(self, player_index: WirePlayerIndex) -> PlayerSnapshot:
        if player_index not in (0, 1):
            raise IndexError(f"player index must be 0 or 1, got {player_index}")
        return self.players[int(player_index)]

    @property
    def active_player(self) -> PlayerIndex | None:
        """Compatibility name for the actual player whose turn it is."""

        return self.turn_player_index

    @property
    def us(self) -> PlayerSnapshot:
        """View-relative accessor over fixed-index internal players."""

        return self.player(self.view_player_index)

    @property
    def opponent(self) -> PlayerSnapshot:
        return self.player(PlayerIndex(1 - self.view_player_index))

    @property
    def decision_player(self) -> PlayerSnapshot:
        return self.player(self.decision_player_index)

    @property
    def result_state(self) -> GameResultState:
        if self.result == GameResult.IN_PROGRESS:
            return GameResultState.IN_PROGRESS
        if self.result in (
            GameResult.PLAYER_0_WIN,
            GameResult.PLAYER_1_WIN,
            GameResult.DRAW,
        ):
            return GameResultState.FINISHED
        return GameResultState.UNKNOWN

    @property
    def is_finished(self) -> bool:
        return self.result_state == GameResultState.FINISHED

    @property
    def winner_index(self) -> PlayerIndex | None:
        if self.result in (GameResult.PLAYER_0_WIN, 0):
            return PlayerIndex.PLAYER_0
        if self.result in (GameResult.PLAYER_1_WIN, 1):
            return PlayerIndex.PLAYER_1
        return None
