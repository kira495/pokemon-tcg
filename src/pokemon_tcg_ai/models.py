"""Small domain objects shared by the v1 policy.

These classes intentionally stay close to CABT's observation shape while giving
our strategy code stable names. Later ML/RL work can consume these same objects
or turn them into feature vectors.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


class Mode(str, Enum):
    SURVIVE = "SURVIVE"
    BUILD = "BUILD"
    PRESSURE = "PRESSURE"


@dataclass(frozen=True)
class AttackInfo:
    name: str
    cost: str
    damage: str
    effect: str


@dataclass(frozen=True)
class CardInfo:
    card_id: int
    name: str
    stage: str
    rule: str
    category: str
    previous_stage: str
    hp: int | None
    card_type: str
    weakness: str
    retreat: int | None
    attacks: tuple[AttackInfo, ...] = ()

    @property
    def is_pokemon(self) -> bool:
        return "Pokémon" in self.stage

    @property
    def is_basic_pokemon(self) -> bool:
        return self.stage == "Basic Pokémon"

    @property
    def is_stage1(self) -> bool:
        return self.stage == "Stage 1 Pokémon"

    @property
    def is_stage2(self) -> bool:
        return self.stage == "Stage 2 Pokémon"

    @property
    def is_energy(self) -> bool:
        return "Energy" in self.stage

    @property
    def is_trainer(self) -> bool:
        return self.stage in {"Item", "Supporter", "Stadium", "Pokémon Tool"}

    @property
    def all_effect_text(self) -> str:
        parts = [self.name, self.stage, self.rule, self.category]
        parts.extend(attack.effect for attack in self.attacks)
        return " ".join(part for part in parts if part and part != "n/a").lower()


@dataclass(frozen=True)
class PokemonState:
    card_id: int
    name: str
    hp: int
    max_hp: int
    energies: tuple[int, ...] = ()
    area: str = ""
    index: int = 0

    @property
    def damage(self) -> int:
        return max(0, self.max_hp - self.hp)

    @property
    def energy_count(self) -> int:
        return len(self.energies)


@dataclass(frozen=True)
class PlayerSnapshot:
    index: int
    active: PokemonState | None
    bench: tuple[PokemonState, ...]
    hand: tuple[dict[str, Any], ...]
    deck_count: int
    prizes_left: int
    discard: tuple[dict[str, Any], ...]


@dataclass(frozen=True)
class GameSnapshot:
    current_player: int
    turn: int
    us: PlayerSnapshot
    opponent: PlayerSnapshot
    raw: dict[str, Any]


@dataclass(frozen=True)
class ActionInfo:
    index: int
    label: str
    raw: dict[str, Any]
    card: dict[str, Any] | None = None
    target: PokemonState | None = None
    reasons: tuple[str, ...] = field(default_factory=tuple)


@dataclass(frozen=True)
class DecisionTrace:
    """Human-readable policy decision data for local debugging."""

    mode: Mode | None
    chosen_indices: tuple[int, ...]
    lines: tuple[str, ...]
