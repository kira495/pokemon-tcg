"""Strict policy contract over :class:`ParsedObservation`.

Policies rank or select options; CABT remains the legality authority. Callers
must treat invalid output as a policy failure instead of silently repairing a
broken agent adapter.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from random import Random
from typing import Any

from ..actions import LegalActionOption, SelectionPrompt
from ..frozen_json import freeze_json
from ..links import DefinitionLink, OptionDefinitionLink
from ..models import CardDefinition, CardInstance, PokemonInPlay
from ..observation import ParsedObservation


RuntimeCard = CardInstance | PokemonInPlay


class PolicyError(RuntimeError):
    """A policy contract failure, separate from engine/representation errors."""


@dataclass(frozen=True, kw_only=True)
class RankedOption:
    choice_index: int
    score: float
    reason: str


@dataclass(frozen=True, kw_only=True)
class Decision:
    selected_indices: tuple[int, ...]
    ranked_options: tuple[RankedOption, ...] = ()
    diagnostics: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        object.__setattr__(self, "diagnostics", freeze_json(self.diagnostics))


@dataclass(frozen=True, kw_only=True)
class ActionView:
    """A legal option joined to runtime cards, definitions, and Effect IR IDs."""

    option: LegalActionOption
    links: OptionDefinitionLink
    subject: RuntimeCard | None
    target: RuntimeCard | None
    subject_definition: CardDefinition | None
    target_definition: CardDefinition | None
    subject_effect_ids: tuple[str, ...] = ()
    target_effect_ids: tuple[str, ...] = ()

    @property
    def choice_index(self) -> int:
        return self.option.choice_index


def _all_runtime_cards(parsed: ParsedObservation) -> tuple[RuntimeCard, ...]:
    snapshot = parsed.snapshot
    if snapshot is None:
        return ()
    found: list[RuntimeCard] = []
    for player in snapshot.players:
        found.extend(card for card in player.active_slots if card is not None)
        found.extend(card for card in player.bench if card is not None)
        found.extend(player.hand_cards)
        found.extend(card for card in player.discard if card is not None)
        found.extend(player.prize_cards)
        found.extend(card for card in (player.deck or ()) if card is not None)
        for pokemon in (*player.active_slots, *player.bench):
            if pokemon is None:
                continue
            found.extend(card for card in pokemon.energy_cards if card is not None)
            found.extend(card for card in pokemon.tools if card is not None)
            found.extend(
                card for card in pokemon.evolution_stack if card is not None
            )
    found.extend(card for card in snapshot.stadium if card is not None)
    found.extend(card for card in (snapshot.looking or ()) if card is not None)
    return tuple(found)


def _runtime_for(
    link: DefinitionLink | None,
    cards: tuple[RuntimeCard, ...],
) -> RuntimeCard | None:
    if link is None or link.runtime_card is None:
        return None
    reference = link.runtime_card
    serial_matches = [
        card
        for card in cards
        if reference.serial is not None
        and card.serial == reference.serial
        and (
            reference.player_index is None
            or card.player_index == reference.player_index
        )
    ]
    if len(serial_matches) == 1:
        return serial_matches[0]
    id_matches = [
        card
        for card in cards
        if reference.card_id is not None
        and card.card_id == reference.card_id
        and (
            reference.player_index is None
            or card.player_index == reference.player_index
        )
    ]
    return id_matches[0] if len(id_matches) == 1 else None


def _definition_for(
    link: DefinitionLink | None,
    definitions: Mapping[int, CardDefinition],
) -> CardDefinition | None:
    if link is None or link.definition_card_id is None:
        return None
    return definitions.get(link.definition_card_id)


def _effect_ids(link: DefinitionLink | None) -> tuple[str, ...]:
    if link is None:
        return ()
    return tuple(
        effect_id
        for candidate in link.candidates
        for effect_id in candidate.effect_ids
    )


def build_action_views(
    parsed: ParsedObservation,
    definitions: Mapping[int, CardDefinition],
) -> tuple[ActionView, ...]:
    prompt = parsed.actionable_prompt
    if prompt is None:
        return ()
    runtime_cards = _all_runtime_cards(parsed)
    links = parsed.definition_links.options
    if len(links) != len(prompt.options):
        raise PolicyError(
            "prompt option count differs from definition-link option count"
        )
    return tuple(
        ActionView(
            option=option,
            links=option_links,
            subject=_runtime_for(option_links.subject, runtime_cards),
            target=_runtime_for(option_links.target, runtime_cards),
            subject_definition=_definition_for(
                option_links.subject,
                definitions,
            ),
            target_definition=_definition_for(
                option_links.target,
                definitions,
            ),
            subject_effect_ids=_effect_ids(option_links.subject),
            target_effect_ids=_effect_ids(option_links.target),
        )
        for option, option_links in zip(prompt.options, links, strict=True)
    )


def legal_fallback(prompt: SelectionPrompt) -> tuple[int, ...]:
    """Deterministic legal baseline, used explicitly rather than silently."""

    option_count = len(prompt.options)
    maximum = prompt.max_count
    if option_count == 0 or maximum is None or maximum <= 0:
        return ()
    minimum = max(0, prompt.min_count or 0)
    count = min(max(minimum, 1), maximum, option_count)
    return tuple(range(count))


class Policy(ABC):
    """One fresh stateful policy instance for one seat in one match."""

    name = "policy"
    provenance = "project"

    def __init__(
        self,
        *,
        deck: Sequence[int],
        cards: Mapping[int, CardDefinition],
        seed: int,
        seat: int,
    ) -> None:
        self.deck = tuple(deck)
        self.cards = cards
        self.seed = seed
        self.seat = seat
        self.rng = Random(seed)

    @abstractmethod
    def decide(self, parsed: ParsedObservation) -> Decision:
        """Return a decision for an actionable canonical prompt."""


__all__ = [
    "ActionView",
    "Decision",
    "Policy",
    "PolicyError",
    "RankedOption",
    "RuntimeCard",
    "build_action_views",
    "legal_fallback",
]
