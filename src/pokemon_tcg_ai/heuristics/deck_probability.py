"""Exact controlled-deck draw and multi-piece probability bounds."""

from __future__ import annotations

import hashlib
import json
import math
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from math import comb
from types import MappingProxyType

from ..models import CardInstance, PlayerIndex, PokemonInPlay, Zone
from ..observation import ParsedObservation
from .contracts import DeckProfile


CONTROLLED_DECK_BELIEF_VERSION = "controlled-deck-belief.v1"
DEADLINE_PROBABILITY_VERSION = "deadline-probability.v1"


@dataclass(frozen=True, kw_only=True)
class DrawRequirement:
    requirement_id: str
    accepted_card_ids: frozenset[int]
    quantity: int = 1

    def __post_init__(self) -> None:
        if not self.requirement_id or not self.accepted_card_ids:
            raise ValueError("draw requirements need identity and satisfiers")
        if self.quantity < 1:
            raise ValueError("draw requirement quantity must be positive")
        if any(type(card_id) is not int for card_id in self.accepted_card_ids):
            raise ValueError("draw requirement card IDs must be integers")


@dataclass(frozen=True, kw_only=True)
class ControlledDeckBelief:
    player: PlayerIndex
    submitted_counts: Mapping[int, int]
    known_counts: Mapping[int, int]
    unknown_counts: Mapping[int, int]
    current_hand_counts: Mapping[int, int]
    known_deck_positions: Mapping[int, int]
    deck_size: int | None
    prize_size: int | None
    unknown_zone_sizes: Mapping[str, int]
    diagnostics: tuple[str, ...]
    fingerprint: str
    version: str = CONTROLLED_DECK_BELIEF_VERSION

    def __post_init__(self) -> None:
        if self.version != CONTROLLED_DECK_BELIEF_VERSION:
            raise ValueError("unsupported controlled deck belief version")
        if sum(self.submitted_counts.values()) != 60:
            raise ValueError("controlled submitted deck must contain 60 cards")
        for name in (
            "submitted_counts",
            "known_counts",
            "unknown_counts",
            "current_hand_counts",
            "known_deck_positions",
            "unknown_zone_sizes",
        ):
            values = dict(getattr(self, name))
            if any(type(key) not in {int, str} for key in values):
                raise ValueError(f"{name} keys are invalid")
            if any(type(value) is not int or value < 0 for value in values.values()):
                raise ValueError(f"{name} counts must be non-negative integers")
            object.__setattr__(
                self,
                name,
                MappingProxyType(dict(sorted(values.items(), key=lambda item: str(item[0])))),
            )
        if not self.fingerprint:
            raise ValueError("controlled deck belief fingerprint is required")
        object.__setattr__(self, "diagnostics", tuple(dict.fromkeys(self.diagnostics)))

    @property
    def consistent(self) -> bool:
        return not self.diagnostics

    @property
    def unknown_count(self) -> int:
        return sum(self.unknown_counts.values())


@dataclass(frozen=True, kw_only=True)
class DeadlineProbabilityEstimate:
    requirement_ids: tuple[str, ...]
    guaranteed_draws: int
    lower_probability: float
    upper_probability: float
    exact: bool
    enumerated_outcomes: int
    maximum_outcomes: int
    known_draw_cards: tuple[int, ...]
    diagnostics: tuple[str, ...] = ()
    version: str = DEADLINE_PROBABILITY_VERSION

    def __post_init__(self) -> None:
        if self.version != DEADLINE_PROBABILITY_VERSION:
            raise ValueError("unsupported deadline probability version")
        if not 0.0 <= self.lower_probability <= self.upper_probability <= 1.0:
            raise ValueError("deadline probability bounds must lie in [0, 1]")
        if self.exact and not math.isclose(
            self.lower_probability,
            self.upper_probability,
            abs_tol=1e-12,
        ):
            raise ValueError("exact deadline probability needs equal bounds")
        if self.guaranteed_draws < 0 or self.maximum_outcomes < 1:
            raise ValueError("deadline probability bounds are invalid")
        if not 0 <= self.enumerated_outcomes <= self.maximum_outcomes:
            raise ValueError("enumerated outcome count is invalid")
        object.__setattr__(
            self,
            "requirement_ids",
            tuple(dict.fromkeys(self.requirement_ids)),
        )
        object.__setattr__(self, "diagnostics", tuple(dict.fromkeys(self.diagnostics)))


def _pokemon_cards(pokemon: PokemonInPlay) -> Iterable[CardInstance | tuple[int, int | None]]:
    yield (pokemon.card_id, pokemon.serial)
    for card in (
        *pokemon.energy_cards,
        *pokemon.tools,
        *pokemon.evolution_stack,
    ):
        if card is not None:
            yield card


def _card_identity(card: CardInstance | tuple[int, int | None]) -> tuple[int, int | None]:
    if isinstance(card, tuple):
        return card
    return card.card_id, card.serial


def build_controlled_deck_belief(
    parsed: ParsedObservation,
    deck_profile: DeckProfile,
    *,
    player: PlayerIndex,
) -> ControlledDeckBelief:
    snapshot = parsed.snapshot
    if snapshot is None:
        raise ValueError("controlled deck belief requires a snapshot")
    view = snapshot.players[int(player)]
    submitted = Counter(dict(deck_profile.card_counts))
    seen_serials: set[int] = set()
    records: list[tuple[int, int | None, Zone, int | None]] = []

    def add(
        card: CardInstance | tuple[int, int | None],
        zone: Zone,
        position: int | None = None,
    ) -> None:
        card_id, serial = _card_identity(card)
        if serial is not None:
            if serial in seen_serials:
                return
            seen_serials.add(serial)
        records.append((card_id, serial, zone, position))

    for pokemon in (*view.active_slots, *view.bench):
        if pokemon is None:
            continue
        for card in _pokemon_cards(pokemon):
            zone = pokemon.zone if isinstance(card, tuple) else card.zone
            add(card, zone)
    for zone, cards in (
        (Zone.HAND, view.hand or ()),
        (Zone.DECK, view.deck or ()),
        (Zone.DISCARD, view.discard),
        (Zone.PRIZE, view.prize),
    ):
        for index, card in enumerate(cards):
            if card is not None:
                add(
                    card,
                    zone,
                    card.zone_index if card.zone_index is not None else index,
                )
    for zone, cards in (
        (Zone.STADIUM, snapshot.stadium),
        (Zone.LOOKING, snapshot.looking or ()),
    ):
        for card in cards:
            if card is not None and card.player_index == player:
                add(card, zone, card.zone_index)

    known = Counter(card_id for card_id, _serial, _zone, _position in records)
    diagnostics: list[str] = []
    unknown: Counter[int] = Counter()
    for card_id, count in submitted.items():
        residual = count - known.get(card_id, 0)
        if residual < 0:
            diagnostics.append(f"known_copies_exceed_submitted:{card_id}")
            residual = 0
        if residual:
            unknown[card_id] = residual
    unknown_card_ids = set(known).difference(submitted)
    diagnostics.extend(
        f"known_card_absent_from_submitted:{card_id}"
        for card_id in sorted(unknown_card_ids)
    )

    hand_counts = Counter(
        card_id
        for card_id, _serial, zone, _position in records
        if zone == Zone.HAND
    )
    deck_positions = {
        int(position): card_id
        for card_id, _serial, zone, position in records
        if zone == Zone.DECK and position is not None
    }
    known_by_zone = Counter(zone for _card, _serial, zone, _position in records)
    unknown_attachments = sum(
        card is None
        for pokemon in (*view.active_slots, *view.bench)
        if pokemon is not None
        for card in (
            *pokemon.energy_cards,
            *pokemon.tools,
            *pokemon.evolution_stack,
        )
    )
    unknown_zone_sizes = {
        "deck": max(0, (view.deck_count or 0) - known_by_zone[Zone.DECK]),
        "prize": max(0, (view.prizes_left or 0) - known_by_zone[Zone.PRIZE]),
        "hand": max(0, (view.hand_count or 0) - known_by_zone[Zone.HAND]),
        "attachments": unknown_attachments,
    }
    if sum(unknown_zone_sizes.values()) != sum(unknown.values()):
        diagnostics.append("unknown_pool_and_zone_sizes_disagree")
    payload = {
        "version": CONTROLLED_DECK_BELIEF_VERSION,
        "player": int(player),
        "submitted": sorted(submitted.items()),
        "known": sorted(known.items()),
        "unknown": sorted(unknown.items()),
        "hand": sorted(hand_counts.items()),
        "deck_positions": sorted(deck_positions.items()),
        "zones": sorted(unknown_zone_sizes.items()),
        "diagnostics": diagnostics,
    }
    return ControlledDeckBelief(
        player=player,
        submitted_counts=submitted,
        known_counts=known,
        unknown_counts=unknown,
        current_hand_counts=hand_counts,
        known_deck_positions=deck_positions,
        deck_size=view.deck_count,
        prize_size=view.prizes_left,
        unknown_zone_sizes=unknown_zone_sizes,
        diagnostics=tuple(diagnostics),
        fingerprint=hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
                "utf-8"
            )
        ).hexdigest(),
    )


def _requirements_satisfied(
    counts: Mapping[int, int],
    requirements: Sequence[DrawRequirement],
) -> bool:
    remaining = Counter(counts)
    units = tuple(
        requirement.accepted_card_ids
        for requirement in requirements
        for _ in range(requirement.quantity)
    )
    ordered = tuple(
        sorted(
            units,
            key=lambda accepted: (
                sum(remaining[card_id] for card_id in accepted),
                len(accepted),
                tuple(sorted(accepted)),
            ),
        )
    )

    def assign(index: int) -> bool:
        if index == len(ordered):
            return True
        for card_id in sorted(ordered[index]):
            if remaining[card_id] <= 0:
                continue
            remaining[card_id] -= 1
            if assign(index + 1):
                return True
            remaining[card_id] += 1
        return False

    return assign(0)


def probability_by_deadline(
    belief: ControlledDeckBelief,
    requirements: Sequence[DrawRequirement],
    *,
    guaranteed_draws: int,
    include_current_hand: bool = True,
    maximum_outcomes: int = 100_000,
) -> DeadlineProbabilityEstimate:
    """Enumerate exact multivariate draws, or return a bounded interval."""

    requirement_tuple = tuple(requirements)
    if not requirement_tuple:
        raise ValueError("deadline probability requires at least one requirement")
    if guaranteed_draws < 0:
        raise ValueError("guaranteed_draws must be non-negative")
    if maximum_outcomes < 1:
        raise ValueError("maximum_outcomes must be positive")
    diagnostics: list[str] = []
    if not belief.consistent:
        return DeadlineProbabilityEstimate(
            requirement_ids=tuple(item.requirement_id for item in requirement_tuple),
            guaranteed_draws=guaranteed_draws,
            lower_probability=0.0,
            upper_probability=1.0,
            exact=False,
            enumerated_outcomes=0,
            maximum_outcomes=maximum_outcomes,
            known_draw_cards=(),
            diagnostics=("controlled_deck_belief_inconsistent", *belief.diagnostics),
        )
    if belief.deck_size is None or guaranteed_draws > belief.deck_size:
        return DeadlineProbabilityEstimate(
            requirement_ids=tuple(item.requirement_id for item in requirement_tuple),
            guaranteed_draws=guaranteed_draws,
            lower_probability=0.0,
            upper_probability=1.0,
            exact=False,
            enumerated_outcomes=0,
            maximum_outcomes=maximum_outcomes,
            known_draw_cards=(),
            diagnostics=("guaranteed_draw_count_exceeds_known_deck",),
        )

    known_draw_cards = tuple(
        belief.known_deck_positions[position]
        for position in range(guaranteed_draws)
        if position in belief.known_deck_positions
    )
    unknown_draws = guaranteed_draws - len(known_draw_cards)
    population = belief.unknown_count
    if unknown_draws > population:
        return DeadlineProbabilityEstimate(
            requirement_ids=tuple(item.requirement_id for item in requirement_tuple),
            guaranteed_draws=guaranteed_draws,
            lower_probability=0.0,
            upper_probability=1.0,
            exact=False,
            enumerated_outcomes=0,
            maximum_outcomes=maximum_outcomes,
            known_draw_cards=known_draw_cards,
            diagnostics=("unknown_draw_count_exceeds_unknown_pool",),
        )
    base = Counter(belief.current_hand_counts if include_current_hand else {})
    base.update(known_draw_cards)
    if unknown_draws == 0:
        probability = float(_requirements_satisfied(base, requirement_tuple))
        return DeadlineProbabilityEstimate(
            requirement_ids=tuple(item.requirement_id for item in requirement_tuple),
            guaranteed_draws=guaranteed_draws,
            lower_probability=probability,
            upper_probability=probability,
            exact=True,
            enumerated_outcomes=1,
            maximum_outcomes=maximum_outcomes,
            known_draw_cards=known_draw_cards,
            diagnostics=(),
        )

    card_types = tuple(sorted(belief.unknown_counts.items()))
    denominator = comb(population, unknown_draws)
    processed_weight = 0
    success_weight = 0
    enumerated = 0
    exhausted = False
    drawn: Counter[int] = Counter()

    suffix_counts = [0] * (len(card_types) + 1)
    for index in range(len(card_types) - 1, -1, -1):
        suffix_counts[index] = suffix_counts[index + 1] + card_types[index][1]

    def visit(index: int, remaining_draws: int, ways: int) -> None:
        nonlocal processed_weight, success_weight, enumerated, exhausted
        if exhausted:
            return
        if remaining_draws < 0 or remaining_draws > suffix_counts[index]:
            return
        if index == len(card_types):
            if remaining_draws:
                return
            if enumerated >= maximum_outcomes:
                exhausted = True
                return
            enumerated += 1
            processed_weight += ways
            available = Counter(base)
            available.update(drawn)
            if _requirements_satisfied(available, requirement_tuple):
                success_weight += ways
            return
        card_id, copies = card_types[index]
        lower = max(0, remaining_draws - suffix_counts[index + 1])
        upper = min(copies, remaining_draws)
        for quantity in range(lower, upper + 1):
            if quantity:
                drawn[card_id] = quantity
            else:
                drawn.pop(card_id, None)
            visit(
                index + 1,
                remaining_draws - quantity,
                ways * comb(copies, quantity),
            )
            if exhausted:
                break
        drawn.pop(card_id, None)

    visit(0, unknown_draws, 1)
    lower = success_weight / denominator
    if exhausted:
        diagnostics.append("multivariate_enumeration_bound_exhausted")
        unresolved_weight = max(0, denominator - processed_weight)
        upper = (success_weight + unresolved_weight) / denominator
    else:
        upper = lower
        if processed_weight != denominator:
            diagnostics.append("multivariate_weight_reconciliation_failed")
            upper = min(1.0, lower + abs(denominator - processed_weight) / denominator)
    exact = not diagnostics and math.isclose(lower, upper, abs_tol=1e-12)
    return DeadlineProbabilityEstimate(
        requirement_ids=tuple(item.requirement_id for item in requirement_tuple),
        guaranteed_draws=guaranteed_draws,
        lower_probability=max(0.0, min(1.0, lower)),
        upper_probability=max(0.0, min(1.0, upper)),
        exact=exact,
        enumerated_outcomes=enumerated,
        maximum_outcomes=maximum_outcomes,
        known_draw_cards=known_draw_cards,
        diagnostics=tuple(diagnostics),
    )


__all__ = [
    "CONTROLLED_DECK_BELIEF_VERSION",
    "DEADLINE_PROBABILITY_VERSION",
    "ControlledDeckBelief",
    "DeadlineProbabilityEstimate",
    "DrawRequirement",
    "build_controlled_deck_belief",
    "probability_by_deadline",
]
