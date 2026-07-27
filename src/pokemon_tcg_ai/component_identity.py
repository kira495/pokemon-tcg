"""Shared stable identity for definition components and Effect IR sources."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class ComponentKind(str, Enum):
    ATTACK = "attack"
    ABILITY = "ability"
    PLAY_EFFECT = "play_effect"
    ATTACH_EFFECT = "attach_effect"
    TERA_RULE = "tera_rule"
    CARD_RULE = "card_rule"
    UNKNOWN = "unknown"


def component_stable_id(
    *,
    card_id: int,
    kind: ComponentKind | str,
    component_index: int,
    attack_id: int | None = None,
) -> str:
    """Return the only canonical textual identity for a card component."""

    if attack_id is not None:
        return f"card:{card_id}:attack-id:{attack_id}"
    kind_value = kind.value if isinstance(kind, ComponentKind) else kind
    return f"card:{card_id}:{kind_value}:{component_index}"


@dataclass(frozen=True)
class ComponentReference:
    """Stable identity of one semantic component on one card definition."""

    card_id: int
    kind: ComponentKind
    component_index: int
    attack_id: int | None = None

    @property
    def stable_id(self) -> str:
        return component_stable_id(
            card_id=self.card_id,
            kind=self.kind,
            component_index=self.component_index,
            attack_id=self.attack_id,
        )


__all__ = [
    "ComponentKind",
    "ComponentReference",
    "component_stable_id",
]
