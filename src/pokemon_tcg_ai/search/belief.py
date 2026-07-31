"""Conservative hidden-card constraints, marginals, and world sampling.

This module deliberately keeps probability estimates separate from observed
state.  It answers small questions such as "what is the chance at least one of
these outs is in this zone?" under an explicit exchangeability assumption.  It
does not claim to reconstruct an opponent's exact hand or execute card rules.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from math import comb
from random import Random
from types import MappingProxyType

from ..models import (
    CardInstance,
    CardReference,
    GameSnapshot,
    PlayerSnapshot,
    PokemonInPlay,
    Zone,
    WirePlayerIndex,
)


CardCounts = Mapping[int, int]
ZoneSizes = Mapping[str, int]


@dataclass(frozen=True, kw_only=True)
class BeliefDiagnostic:
    """A contradiction or unsupported input that invalidates a posterior."""

    code: str
    message: str


@dataclass(frozen=True, kw_only=True)
class HiddenWorld:
    """One without-replacement allocation consistent with a belief."""

    cards_by_zone: Mapping[str, tuple[int, ...]]

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "cards_by_zone",
            MappingProxyType(
                {
                    zone: tuple(cards)
                    for zone, cards in self.cards_by_zone.items()
                }
            ),
        )


@dataclass(frozen=True, kw_only=True)
class HiddenZoneBelief:
    """A constrained multiset shared across exchangeable hidden zones.

    ``unassigned_counts`` contains cards whose hidden zone is unknown.
    ``known_cards_by_zone`` contains identities known to be in a zone even
    though the canonical snapshot does not expose a positional card there.
    """

    unassigned_counts: CardCounts
    unassigned_zone_sizes: ZoneSizes
    known_cards_by_zone: Mapping[str, tuple[int, ...]]
    known_positions_by_zone: Mapping[str, Mapping[int, int]] = field(
        default_factory=dict
    )
    diagnostics: tuple[BeliefDiagnostic, ...] = ()
    assumption: str = (
        "unassigned cards are exchangeable across the modeled hidden slots"
    )

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "unassigned_counts",
            MappingProxyType(dict(sorted(self.unassigned_counts.items()))),
        )
        object.__setattr__(
            self,
            "unassigned_zone_sizes",
            MappingProxyType(dict(self.unassigned_zone_sizes)),
        )
        object.__setattr__(
            self,
            "known_cards_by_zone",
            MappingProxyType(
                {
                    zone: tuple(cards)
                    for zone, cards in self.known_cards_by_zone.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "known_positions_by_zone",
            MappingProxyType(
                {
                    zone: MappingProxyType(dict(sorted(positions.items())))
                    for zone, positions in self.known_positions_by_zone.items()
                }
            ),
        )

    @property
    def is_consistent(self) -> bool:
        return not self.diagnostics

    @property
    def unassigned_count(self) -> int:
        return sum(self.unassigned_counts.values())

    @property
    def zone_names(self) -> tuple[str, ...]:
        return tuple(self.unassigned_zone_sizes)

    def zone_size(self, zone: str) -> int | None:
        residual = self.unassigned_zone_sizes.get(zone)
        if residual is None:
            return None
        return residual + len(self.known_cards_by_zone.get(zone, ()))

    def count_distribution(
        self,
        zone: str,
        target_card_ids: Iterable[int],
    ) -> tuple[float, ...] | None:
        """Return ``P(target count == k)`` for every count in ``zone``.

        The tuple index is the total target count, including cards already
        known to occupy the hidden zone.
        """

        if not self.is_consistent or zone not in self.unassigned_zone_sizes:
            return None

        targets = frozenset(target_card_ids)
        fixed_cards = self.known_cards_by_zone.get(zone, ())
        fixed_successes = sum(card_id in targets for card_id in fixed_cards)
        residual_draws = self.unassigned_zone_sizes[zone]
        successes = sum(
            count
            for card_id, count in self.unassigned_counts.items()
            if card_id in targets
        )
        residual = hypergeometric_distribution(
            population=self.unassigned_count,
            successes=successes,
            draws=residual_draws,
        )
        if residual is None:
            return None

        full_size = residual_draws + len(fixed_cards)
        distribution = [0.0] * (full_size + 1)
        for count, probability in enumerate(residual):
            distribution[fixed_successes + count] += probability
        return tuple(distribution)

    def expected_count(
        self,
        zone: str,
        target_card_ids: Iterable[int],
    ) -> float | None:
        distribution = self.count_distribution(zone, target_card_ids)
        if distribution is None:
            return None
        return sum(
            count * probability
            for count, probability in enumerate(distribution)
        )

    def probability_at_least(
        self,
        zone: str,
        target_card_ids: Iterable[int],
        minimum: int = 1,
    ) -> float | None:
        if minimum < 0:
            raise ValueError("minimum must be non-negative")
        distribution = self.count_distribution(zone, target_card_ids)
        if distribution is None:
            return None
        return sum(distribution[minimum:])

    def probability_in_next_draws(
        self,
        target_card_ids: Iterable[int],
        draws: int,
        *,
        deck_zone: str = "deck",
    ) -> float | None:
        """Return the chance of seeing a target in the next ordered draws.

        This marginalizes over both the hidden-zone allocation and random order
        within the modeled deck zone.
        """

        if draws < 0:
            raise ValueError("draws must be non-negative")
        deck_size = self.zone_size(deck_zone)
        if deck_size is None or draws > deck_size:
            return None
        if draws == 0:
            return 0.0 if self.is_consistent else None

        distribution = self.count_distribution(deck_zone, target_card_ids)
        if distribution is None:
            return None
        denominator = comb(deck_size, draws)
        probability = 0.0
        for target_count, zone_probability in enumerate(distribution):
            misses = deck_size - target_count
            miss_probability = (
                comb(misses, draws) / denominator
                if misses >= draws
                else 0.0
            )
            probability += zone_probability * (1.0 - miss_probability)
        return probability

    def sample(
        self,
        *,
        rng: Random | None = None,
        allowed_card_ids_by_zone: Mapping[str, frozenset[int]] | None = None,
    ) -> HiddenWorld | None:
        """Sample all modeled zones jointly, without replacement.

        Zone restrictions are applied before unrestricted allocations.  This
        matters for a hidden Active slot: allocating the deck first could
        otherwise consume the only remaining Pokémon and either fabricate an
        impossible Active or reject a world that had a valid allocation.
        """

        if not self.is_consistent:
            return None
        generator = rng or Random()
        allowed_by_zone = dict(allowed_card_ids_by_zone or {})
        pool = [
            card_id
            for card_id, count in self.unassigned_counts.items()
            for _ in range(count)
        ]
        sampled_by_zone: dict[str, list[int]] = {}
        constrained = [
            zone
            for zone in self.unassigned_zone_sizes
            if zone in allowed_by_zone
        ]
        unconstrained = [
            zone
            for zone in self.unassigned_zone_sizes
            if zone not in allowed_by_zone
        ]
        for zone in (*constrained, *unconstrained):
            size = self.unassigned_zone_sizes[zone]
            fixed = list(self.known_cards_by_zone.get(zone, ()))
            allowed = allowed_by_zone.get(zone)
            if allowed is not None and any(
                card not in allowed for card in fixed
            ):
                return None
            selected: list[int] = []
            for _ in range(size):
                eligible_indices = [
                    index
                    for index, card_id in enumerate(pool)
                    if allowed is None or card_id in allowed
                ]
                if not eligible_indices:
                    return None
                chosen_index = eligible_indices[
                    generator.randrange(len(eligible_indices))
                ]
                selected.append(pool.pop(chosen_index))
            cards = [*fixed, *selected]
            full_zone_size = len(cards)
            positions = self.known_positions_by_zone.get(zone, {})
            positioned: dict[int, int] = {}
            for position, card_id in positions.items():
                if position < 0 or position >= full_zone_size:
                    return None
                try:
                    cards.remove(card_id)
                except ValueError:
                    return None
                positioned[position] = card_id
            generator.shuffle(cards)
            materialized: list[int | None] = [None] * (
                len(cards) + len(positioned)
            )
            for position, card_id in positioned.items():
                materialized[position] = card_id
            remaining_cards = iter(cards)
            for position, card_id in enumerate(materialized):
                if card_id is None:
                    materialized[position] = next(remaining_cards)
            sampled_by_zone[zone] = [
                card_id
                for card_id in materialized
                if card_id is not None
            ]

        cards_by_zone = {
            zone: tuple(sampled_by_zone[zone])
            for zone in self.unassigned_zone_sizes
        }
        return HiddenWorld(cards_by_zone=cards_by_zone)


def hypergeometric_distribution(
    *,
    population: int,
    successes: int,
    draws: int,
) -> tuple[float, ...] | None:
    """Return an exact without-replacement count distribution.

    The result has length ``draws + 1`` and is indexed by successes drawn.
    Invalid population shapes return ``None`` instead of inventing a value.
    """

    if (
        population < 0
        or successes < 0
        or successes > population
        or draws < 0
        or draws > population
    ):
        return None
    if population == 0:
        return (1.0,) if draws == 0 else None

    denominator = comb(population, draws)
    distribution = [0.0] * (draws + 1)
    lower = max(0, draws - (population - successes))
    upper = min(draws, successes)
    for count in range(lower, upper + 1):
        distribution[count] = (
            comb(successes, count)
            * comb(population - successes, draws - count)
            / denominator
        )
    return tuple(distribution)


def build_hidden_zone_belief(
    deck: Sequence[int] | CardCounts,
    *,
    known_cards: Iterable[int] = (),
    zone_sizes: ZoneSizes,
    known_hidden_cards: Mapping[str, Sequence[int]] | None = None,
    known_card_positions: Mapping[str, Mapping[int, int]] | None = None,
) -> HiddenZoneBelief:
    """Constrain a complete deck against known identities and hidden slots."""

    raw_deck_counts = Counter(deck)
    known_counts = Counter(known_cards)
    fixed_by_zone = {
        zone: tuple(cards)
        for zone, cards in (known_hidden_cards or {}).items()
    }
    fixed_counts = Counter(
        card_id
        for cards in fixed_by_zone.values()
        for card_id in cards
    )
    evidence_counts = known_counts + fixed_counts
    diagnostics: list[BeliefDiagnostic] = []
    fixed_positions = {
        zone: dict(positions)
        for zone, positions in (known_card_positions or {}).items()
    }

    deck_counts: Counter[int] = Counter()
    for card_id, count in raw_deck_counts.items():
        if (
            isinstance(card_id, bool)
            or not isinstance(card_id, int)
            or isinstance(count, bool)
            or not isinstance(count, int)
            or count < 0
        ):
            diagnostics.append(
                BeliefDiagnostic(
                    code="invalid_deck_count",
                    message=(
                        f"deck entry {card_id!r}: {count!r} must be an "
                        "integer card ID with a non-negative integer count"
                    ),
                )
            )
        else:
            deck_counts[card_id] = count
    for card_id, count in evidence_counts.items():
        available = deck_counts.get(card_id, 0)
        if count > available:
            diagnostics.append(
                BeliefDiagnostic(
                    code="known_copies_exceed_deck",
                    message=(
                        f"evidence contains {count} copies of card {card_id}, "
                        f"but the deck hypothesis contains {available}"
                    ),
                )
            )

    residual_sizes: dict[str, int] = {}
    for zone, size in zone_sizes.items():
        fixed = len(fixed_by_zone.get(zone, ()))
        if isinstance(size, bool) or not isinstance(size, int):
            diagnostics.append(
                BeliefDiagnostic(
                    code="invalid_zone_size",
                    message=(
                        f"hidden zone {zone!r} size must be a non-negative "
                        f"integer, got {size!r}"
                    ),
                )
            )
            residual_sizes[zone] = 0
        elif size < 0:
            diagnostics.append(
                BeliefDiagnostic(
                    code="negative_zone_size",
                    message=f"hidden zone {zone!r} has negative size {size}",
                )
            )
            residual_sizes[zone] = 0
        elif fixed > size:
            diagnostics.append(
                BeliefDiagnostic(
                    code="known_hidden_exceeds_zone",
                    message=(
                        f"hidden zone {zone!r} has {fixed} known cards but "
                        f"only {size} slots"
                    ),
                )
            )
            residual_sizes[zone] = 0
        else:
            residual_sizes[zone] = size - fixed

        position_counts: Counter[int] = Counter()
        for position, card_id in fixed_positions.get(zone, {}).items():
            if (
                isinstance(position, bool)
                or not isinstance(position, int)
                or position < 0
                or not isinstance(size, int)
                or isinstance(size, bool)
                or position >= max(size, 0)
            ):
                diagnostics.append(
                    BeliefDiagnostic(
                        code="invalid_known_position",
                        message=(
                            f"known position {position!r} is outside hidden "
                            f"zone {zone!r} of size {size!r}"
                        ),
                    )
                )
                continue
            if (
                isinstance(card_id, bool)
                or not isinstance(card_id, int)
            ):
                diagnostics.append(
                    BeliefDiagnostic(
                        code="invalid_known_hidden_card",
                        message=(
                            f"known position {position} in {zone!r} has "
                            f"invalid card ID {card_id!r}"
                        ),
                    )
                )
                continue
            position_counts[card_id] += 1
        available_fixed = Counter(fixed_by_zone.get(zone, ()))
        for card_id, count in position_counts.items():
            if count > available_fixed.get(card_id, 0):
                diagnostics.append(
                    BeliefDiagnostic(
                        code="known_position_card_missing",
                        message=(
                            f"{count} positioned copies of card {card_id} in "
                            f"{zone!r} exceed {available_fixed.get(card_id, 0)} "
                            "fixed copies"
                        ),
                    )
                )

    unknown_zones = sorted(
        (set(fixed_by_zone) | set(fixed_positions)) - set(zone_sizes)
    )
    for zone in unknown_zones:
        diagnostics.append(
            BeliefDiagnostic(
                code="known_hidden_zone_missing",
                message=f"known hidden cards reference unmodeled zone {zone!r}",
            )
        )

    remaining = deck_counts - evidence_counts
    remaining_count = sum(remaining.values())
    hidden_slot_count = sum(residual_sizes.values())
    if remaining_count != hidden_slot_count:
        diagnostics.append(
            BeliefDiagnostic(
                code="hidden_slot_count_mismatch",
                message=(
                    f"{remaining_count} deck cards remain unassigned, but the "
                    f"modeled zones contain {hidden_slot_count} anonymous slots"
                ),
            )
        )

    return HiddenZoneBelief(
        unassigned_counts=remaining,
        unassigned_zone_sizes=residual_sizes,
        known_cards_by_zone=fixed_by_zone,
        known_positions_by_zone=fixed_positions,
        diagnostics=tuple(diagnostics),
    )


def condition_known_cards_in_zone(
    belief: HiddenZoneBelief,
    *,
    zone: str,
    card_ids: Sequence[int],
    additional_copies: bool = False,
) -> HiddenZoneBelief:
    """Add a hard lower bound for identities known to occupy one zone.

    Existing fixed cards satisfy the lower bound first unless
    ``additional_copies`` states that the new evidence names distinct physical
    cards.  Required copies are moved from the exchangeable pool into the zone
    without changing its total size.  Invalid evidence returns an inconsistent
    belief instead of silently reallocating a card from another known zone.
    """

    diagnostics = list(belief.diagnostics)
    requested: Counter[int] = Counter()
    for card_id in card_ids:
        if (
            isinstance(card_id, bool)
            or not isinstance(card_id, int)
        ):
            diagnostics.append(
                BeliefDiagnostic(
                    code="invalid_known_hidden_card",
                    message=(
                        f"known card in {zone!r} has invalid card ID "
                        f"{card_id!r}"
                    ),
                )
            )
        else:
            requested[card_id] += 1

    fixed_by_zone = {
        name: list(cards)
        for name, cards in belief.known_cards_by_zone.items()
    }
    fixed_counts = Counter(fixed_by_zone.get(zone, ()))
    additional = requested if additional_copies else requested - fixed_counts
    additional_count = sum(additional.values())
    residual_size = belief.unassigned_zone_sizes.get(zone)
    if residual_size is None:
        diagnostics.append(
            BeliefDiagnostic(
                code="known_hidden_zone_missing",
                message=f"known cards reference unmodeled zone {zone!r}",
            )
        )
        residual_size = 0
    if additional_count > residual_size:
        diagnostics.append(
            BeliefDiagnostic(
                code="known_hidden_exceeds_zone",
                message=(
                    f"known lower bound adds {additional_count} cards to "
                    f"{zone!r}, but only {residual_size} anonymous slots remain"
                ),
            )
        )

    remaining = Counter(belief.unassigned_counts)
    for card_id, count in additional.items():
        available = remaining.get(card_id, 0)
        if count > available:
            diagnostics.append(
                BeliefDiagnostic(
                    code="known_copies_exceed_deck",
                    message=(
                        f"known lower bound needs {count} additional copies of "
                        f"card {card_id} in {zone!r}, but only {available} "
                        "unassigned copies remain"
                    ),
                )
            )
        remaining[card_id] -= count
        if remaining[card_id] <= 0:
            del remaining[card_id]

    if not diagnostics:
        fixed_by_zone.setdefault(zone, []).extend(
            card_id
            for card_id, count in sorted(additional.items())
            for _ in range(count)
        )
        sizes = dict(belief.unassigned_zone_sizes)
        sizes[zone] = residual_size - additional_count
    else:
        sizes = dict(belief.unassigned_zone_sizes)

    return HiddenZoneBelief(
        unassigned_counts=(
            remaining if not diagnostics else belief.unassigned_counts
        ),
        unassigned_zone_sizes=sizes,
        known_cards_by_zone={
            name: tuple(cards)
            for name, cards in fixed_by_zone.items()
        },
        known_positions_by_zone=belief.known_positions_by_zone,
        diagnostics=tuple(diagnostics),
        assumption=belief.assumption,
    )


@dataclass(frozen=True, kw_only=True)
class _KnownSnapshotCard:
    card_id: int
    serial: int | None
    zone: Zone
    zone_index: int | None = None


def _pokemon_cards(pokemon: PokemonInPlay) -> Iterable[_KnownSnapshotCard]:
    yield _KnownSnapshotCard(
        card_id=pokemon.card_id,
        serial=pokemon.serial,
        zone=pokemon.zone,
        zone_index=pokemon.index,
    )
    for zone, cards in (
        (Zone.ENERGY, pokemon.energy_cards),
        (Zone.TOOL, pokemon.tools),
        (Zone.PRE_EVOLUTION, pokemon.evolution_stack),
    ):
        for card in cards:
            if card is not None:
                yield _KnownSnapshotCard(
                    card_id=card.card_id,
                    serial=card.serial,
                    zone=zone,
                    zone_index=card.zone_index,
                )


def _player_known_cards(player: PlayerSnapshot) -> Iterable[_KnownSnapshotCard]:
    for pokemon in (*player.active_slots, *player.bench):
        if pokemon is not None:
            yield from _pokemon_cards(pokemon)
    for zone, cards in (
        (Zone.HAND, player.hand or ()),
        (Zone.DECK, player.deck or ()),
        (Zone.DISCARD, player.discard),
        (Zone.PRIZE, player.prize),
    ):
        for card in cards:
            if card is not None:
                yield _KnownSnapshotCard(
                    card_id=card.card_id,
                    serial=card.serial,
                    zone=zone,
                    zone_index=card.zone_index,
                )


def _snapshot_known_cards(
    snapshot: GameSnapshot,
    player_index: WirePlayerIndex,
) -> tuple[_KnownSnapshotCard, ...]:
    player = snapshot.player(player_index)
    records = list(_player_known_cards(player))
    for zone, cards in (
        (Zone.STADIUM, snapshot.stadium),
        (Zone.LOOKING, snapshot.looking or ()),
    ):
        for card in cards:
            if card is not None and card.player_index == player.index:
                records.append(
                    _KnownSnapshotCard(
                        card_id=card.card_id,
                        serial=card.serial,
                        zone=zone,
                        zone_index=card.zone_index,
                    )
                )
    return tuple(records)


def known_card_counts(
    snapshot: GameSnapshot,
    player_index: WirePlayerIndex,
) -> Counter[int]:
    """Count every currently identified physical card owned by one player."""

    return Counter(
        reference.card_id
        for reference in known_card_references(snapshot, player_index)
        if reference.card_id is not None
    )


def known_card_references(
    snapshot: GameSnapshot,
    player_index: WirePlayerIndex,
) -> tuple[CardReference, ...]:
    """Return current physical identities, deduplicated by runtime serial."""

    if player_index not in (0, 1):
        raise IndexError(f"player index must be 0 or 1, got {player_index}")
    seen_serials: set[int] = set()
    references: list[CardReference] = []
    for record in _snapshot_known_cards(snapshot, player_index):
        if record.serial is not None:
            if record.serial in seen_serials:
                continue
            seen_serials.add(record.serial)
        references.append(
            CardReference(
                card_id=record.card_id,
                serial=record.serial,
                player_index=player_index,
            )
        )
    return tuple(references)


def _unknown_attachment_count(pokemon: PokemonInPlay) -> int:
    return sum(
        card is None
        for card in (
            *pokemon.energy_cards,
            *pokemon.tools,
            *pokemon.evolution_stack,
        )
    )


def _unknown_card_slots(
    cards: tuple[CardInstance | None, ...] | None,
    public_count: int | None,
) -> int:
    if cards is None:
        return max(0, public_count or 0)
    explicit_unknown = sum(card is None for card in cards)
    identified = sum(card is not None for card in cards)
    count_gap = max(0, (public_count or 0) - identified)
    return max(explicit_unknown, count_gap)


def hidden_zone_sizes(
    snapshot: GameSnapshot,
    player_index: WirePlayerIndex,
) -> Mapping[str, int]:
    """Return anonymous physical-card slots grouped by current zone."""

    if player_index not in (0, 1):
        raise IndexError(f"player index must be 0 or 1, got {player_index}")
    player = snapshot.player(player_index)
    active_unknown = sum(pokemon is None for pokemon in player.active_slots)
    bench_unknown = sum(pokemon is None for pokemon in player.bench)
    attachment_unknown = sum(
        _unknown_attachment_count(pokemon)
        for pokemon in (*player.active_slots, *player.bench)
        if pokemon is not None
    )
    sizes = {
        "active": active_unknown,
        "bench": bench_unknown,
        "hand": _unknown_card_slots(player.hand, player.hand_count),
        "deck": _unknown_card_slots(player.deck, player.deck_count),
        "discard": sum(card is None for card in player.discard),
        "prize": sum(card is None for card in player.prize),
        "attachments": attachment_unknown,
        # Anonymous Stadium/looking slots have no owner on the public wire.
        # Assigning them to each queried player would duplicate physical cards.
        # CABT's native world arrays do not request either zone.
        "stadium": 0,
        "looking": 0,
    }
    return MappingProxyType(
        {zone: size for zone, size in sizes.items() if size}
    )


def build_snapshot_belief(
    deck: Sequence[int] | CardCounts,
    snapshot: GameSnapshot,
    player_index: WirePlayerIndex,
    *,
    known_hidden_cards: Mapping[
        str,
        Sequence[int | CardReference],
    ]
    | None = None,
    allowed_restricted_zones: Iterable[str] = (),
) -> HiddenZoneBelief:
    """Build a hidden-zone belief directly from one parsed snapshot.

    Identified hand, deck, and Prize cards remain fixed in those zones rather
    than being removed from the world arrays.  Additional public constraints
    retain serial identity long enough to avoid counting the same physical
    copy twice when it is also exposed in the current snapshot.
    """

    if player_index not in (0, 1):
        raise IndexError(f"player index must be 0 or 1, got {player_index}")
    player = snapshot.player(player_index)
    records = _snapshot_known_cards(snapshot, player_index)
    diagnostics: list[BeliefDiagnostic] = []
    serial_locations: dict[int, _KnownSnapshotCard] = {}
    unique_records: list[_KnownSnapshotCard] = []
    for record in records:
        if record.serial is None:
            unique_records.append(record)
            continue
        previous = serial_locations.get(record.serial)
        if previous is None:
            serial_locations[record.serial] = record
            unique_records.append(record)
            continue
        if (
            previous.card_id != record.card_id
            or previous.zone != record.zone
        ):
            diagnostics.append(
                BeliefDiagnostic(
                    code="serial_location_conflict",
                    message=(
                        f"physical serial {record.serial} is exposed as "
                        f"{previous.card_id} in {previous.zone.value} and "
                        f"{record.card_id} in {record.zone.value}"
                    ),
                )
            )

    fixed_zones = frozenset({Zone.HAND, Zone.DECK, Zone.PRIZE})
    current_fixed: dict[str, list[CardReference]] = {}
    current_positions: dict[str, dict[int, int]] = {}
    for record in unique_records:
        if record.zone not in fixed_zones:
            continue
        current_fixed.setdefault(record.zone.value, []).append(
            CardReference(
                card_id=record.card_id,
                serial=record.serial,
                player_index=player.index,
            )
        )
        if record.zone_index is not None:
            positions = current_positions.setdefault(record.zone.value, {})
            previous_card = positions.get(record.zone_index)
            if (
                previous_card is not None
                and previous_card != record.card_id
            ):
                diagnostics.append(
                    BeliefDiagnostic(
                        code="known_position_conflict",
                        message=(
                            f"zone {record.zone.value!r} position "
                            f"{record.zone_index} contains both "
                            f"{previous_card} and {record.card_id}"
                        ),
                    )
                )
            positions[record.zone_index] = record.card_id

    merged_fixed = {
        zone: list(references)
        for zone, references in current_fixed.items()
    }
    anonymous_matches = Counter(
        (zone, reference.card_id)
        for zone, references in current_fixed.items()
        for reference in references
        if reference.serial is None
    )
    for zone, values in (known_hidden_cards or {}).items():
        for raw_reference in values:
            reference = (
                raw_reference
                if isinstance(raw_reference, CardReference)
                else CardReference(card_id=raw_reference)
            )
            if (
                isinstance(reference.card_id, bool)
                or not isinstance(reference.card_id, int)
            ):
                diagnostics.append(
                    BeliefDiagnostic(
                        code="invalid_known_hidden_card",
                        message=(
                            f"known hidden card in {zone!r} has invalid "
                            f"card ID {reference.card_id!r}"
                        ),
                    )
                )
                continue
            if reference.player_index not in (None, player.index):
                diagnostics.append(
                    BeliefDiagnostic(
                        code="known_hidden_owner_mismatch",
                        message=(
                            f"known hidden serial {reference.serial!r} is "
                            f"owned by {reference.player_index!r}, not "
                            f"player {int(player.index)}"
                        ),
                    )
                )
                continue
            if reference.serial is not None:
                previous = serial_locations.get(reference.serial)
                if previous is not None:
                    if (
                        previous.card_id != reference.card_id
                        or previous.zone.value != zone
                    ):
                        diagnostics.append(
                            BeliefDiagnostic(
                                code="serial_location_conflict",
                                message=(
                                    f"physical serial {reference.serial} is "
                                    f"currently {previous.card_id} in "
                                    f"{previous.zone.value}, conflicting with "
                                    f"known location {reference.card_id} in "
                                    f"{zone}"
                                ),
                            )
                        )
                    # The current snapshot already accounts for this copy.
                    continue
                serial_locations[reference.serial] = _KnownSnapshotCard(
                    card_id=reference.card_id,
                    serial=reference.serial,
                    zone=(
                        Zone(zone)
                        if zone in Zone._value2member_map_
                        else Zone.UNKNOWN
                    ),
                )
            else:
                match_key = (zone, reference.card_id)
                if anonymous_matches[match_key] > 0:
                    anonymous_matches[match_key] -= 1
                    continue
            merged_fixed.setdefault(zone, []).append(reference)

    fixed_ids = {
        zone: tuple(
            reference.card_id
            for reference in references
            if reference.card_id is not None
        )
        for zone, references in merged_fixed.items()
    }
    current_fixed_counts = Counter(
        reference.card_id
        for references in current_fixed.values()
        for reference in references
        if reference.card_id is not None
    )
    known = known_card_counts(snapshot, player_index)
    known.subtract(current_fixed_counts)
    known = Counter(
        {
            card_id: count
            for card_id, count in known.items()
            if count > 0
        }
    )

    sizes = dict(hidden_zone_sizes(snapshot, player_index))
    for zone, public_count in (
        ("hand", player.hand_count),
        ("deck", player.deck_count),
        ("prize", len(player.prize)),
    ):
        if (
            isinstance(public_count, int)
            and not isinstance(public_count, bool)
            and public_count >= 0
        ):
            sizes[zone] = public_count
    belief = build_hidden_zone_belief(
        deck,
        known_cards=known.elements(),
        zone_sizes=sizes,
        known_hidden_cards=fixed_ids,
        known_card_positions=current_positions,
    )
    allowed_restricted = frozenset(allowed_restricted_zones)
    restricted_zones = tuple(
        zone
        for zone in (
            "active",
            "bench",
            "discard",
            "attachments",
            "stadium",
            "looking",
        )
        if sizes.get(zone, 0) and zone not in allowed_restricted
    )
    if not restricted_zones and not diagnostics:
        return belief

    return HiddenZoneBelief(
        unassigned_counts=belief.unassigned_counts,
        unassigned_zone_sizes=belief.unassigned_zone_sizes,
        known_cards_by_zone=belief.known_cards_by_zone,
        known_positions_by_zone=belief.known_positions_by_zone,
        diagnostics=(
            *belief.diagnostics,
            *diagnostics,
            *(
                (
                    BeliefDiagnostic(
                        code="restricted_hidden_zone_unsupported",
                        message=(
                            "anonymous cards in "
                            f"{', '.join(restricted_zones)} require card-kind "
                            "or effect constraints before they can be sampled "
                            "safely"
                        ),
                    ),
                )
                if restricted_zones
                else ()
            ),
        ),
    )


__all__ = [
    "BeliefDiagnostic",
    "HiddenWorld",
    "HiddenZoneBelief",
    "build_hidden_zone_belief",
    "build_snapshot_belief",
    "condition_known_cards_in_zone",
    "hidden_zone_sizes",
    "hypergeometric_distribution",
    "known_card_counts",
    "known_card_references",
]
