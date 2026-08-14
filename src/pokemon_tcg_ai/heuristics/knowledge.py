"""Observer-scoped visible evidence and typed current-resource accounting.

The canonical observation remains the source of truth for the current state.
This module adds two deliberately separate views:

* :class:`PublicKnowledgeState` remembers one observer's visible evidence
  across prompts; player-perspective instances must never be merged.
* :class:`ResourceLedger` answers typed availability questions for one prompt.

Unknown hidden cards are never converted to zero.  Exact own-deck information
is represented as possible hidden supply until a location is actually known.
"""

from __future__ import annotations

import hashlib
import json
from collections import Counter
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import Enum
from types import MappingProxyType
from typing import TypeAlias

from ..actions import AttackOption, AttachOption, EvolveOption, RetreatOption
from ..cabt_protocol import AreaType, SelectContext
from ..events import (
    AttachEvent,
    DrawEvent,
    DrawRedactedEvent,
    EvolveEvent,
    MoveCardEvent,
    MoveCardRedactedEvent,
    ObservedEvent,
    PlayEvent,
    RuntimeEvent,
    ShuffleEvent,
)
from ..models import (
    CardDefinition,
    CardInstance,
    CardReference,
    EnergyType,
    PlayerIndex,
    PokemonInPlay,
    PokemonStage,
    WireEnergyType,
    Zone,
)
from ..observation import ParsedObservation
from .contracts import DeckProfile, MechanicRole


PUBLIC_KNOWLEDGE_VERSION = "public-knowledge.v2"
RESOURCE_LEDGER_VERSION = "resource-ledger.v6"

# Conservative possible-satisfier bound when a hidden zone's occupancy is
# unknown: no zone can hold more copies than one 60-card deck supplies.
_UNKNOWN_OCCUPANCY_SLOT_CAP = 60


class QuantityBasis(str, Enum):
    PHYSICAL_CARDS = "physical_cards"
    EFFECTIVE_UNITS = "effective_units"


class ActionWindow(str, Enum):
    SUPPORTER = "supporter"
    ATTACHMENT = "attachment"
    EVOLUTION = "evolution"
    RETREAT = "retreat"
    STADIUM = "stadium"
    ABILITY = "ability"
    ATTACK = "attack"


@dataclass(frozen=True, kw_only=True)
class CardSetQuery:
    card_ids: frozenset[int]
    owner: PlayerIndex
    allowed_zones: frozenset[Zone]


@dataclass(frozen=True, kw_only=True)
class MechanicRoleQuery:
    role: MechanicRole
    owner: PlayerIndex
    allowed_zones: frozenset[Zone]
    required_parameters: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "required_parameters",
            tuple(sorted(set(self.required_parameters))),
        )


@dataclass(frozen=True, kw_only=True)
class EvolutionPathQuery:
    target_card_ids: frozenset[int]
    compatible_stage: PokemonStage | None
    owner: PlayerIndex
    allowed_zones: frozenset[Zone]


@dataclass(frozen=True, kw_only=True)
class EnergyResourceQuery:
    energy_types: frozenset[EnergyType]
    quantity_basis: QuantityBasis
    owner: PlayerIndex
    allowed_zones: frozenset[Zone]


@dataclass(frozen=True, kw_only=True)
class ZoneCapacityQuery:
    zone: Zone
    owner: PlayerIndex


@dataclass(frozen=True, kw_only=True)
class ActionWindowQuery:
    window: ActionWindow
    owner: PlayerIndex


@dataclass(frozen=True, kw_only=True)
class BoardPresenceQuery:
    owner: PlayerIndex
    allowed_zones: frozenset[Zone]

    def __post_init__(self) -> None:
        board_zones = frozenset({Zone.ACTIVE, Zone.BENCH})
        if not self.allowed_zones:
            raise ValueError("board presence query requires at least one zone")
        if not self.allowed_zones <= board_zones:
            raise ValueError(
                "board presence query only supports Active and Bench"
            )


@dataclass(frozen=True, kw_only=True)
class PrizeTargetQuery:
    target_constraints: tuple[str, ...]
    prizes_required: int
    owner: PlayerIndex


ResourceQuery: TypeAlias = (
    CardSetQuery
    | MechanicRoleQuery
    | EvolutionPathQuery
    | EnergyResourceQuery
    | ZoneCapacityQuery
    | ActionWindowQuery
    | BoardPresenceQuery
    | PrizeTargetQuery
)


@dataclass(frozen=True, kw_only=True)
class ResourceEvidence:
    code: str
    owner: PlayerIndex
    zone: Zone | None = None
    card_id: int | None = None
    detail: str = ""


@dataclass(frozen=True, kw_only=True)
class ResourceCount:
    visible_now: int = 0
    known_hidden: int = 0
    possible_hidden: int = 0
    expected_hidden: float | None = None
    unavailable: int = 0
    recoverable: int = 0
    committed: int = 0
    confidence: float = 1.0
    evidence: tuple[ResourceEvidence, ...] = ()

    def __post_init__(self) -> None:
        integer_fields = (
            self.visible_now,
            self.known_hidden,
            self.possible_hidden,
            self.unavailable,
            self.recoverable,
            self.committed,
        )
        if any(
            isinstance(value, bool)
            or not isinstance(value, int)
            or value < 0
            for value in integer_fields
        ):
            raise ValueError("resource counts must be non-negative integers")
        if (
            self.expected_hidden is not None
            and (
                isinstance(self.expected_hidden, bool)
                or not isinstance(self.expected_hidden, (int, float))
                or self.expected_hidden < 0
            )
        ):
            raise ValueError(
                "expected_hidden must be a non-negative number or None"
            )
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("resource confidence must be in [0, 1]")
        object.__setattr__(self, "confidence", float(self.confidence))
        if self.expected_hidden is not None:
            object.__setattr__(
                self,
                "expected_hidden",
                float(self.expected_hidden),
            )

    @property
    def proven_available(self) -> int:
        return max(0, self.visible_now + self.known_hidden - self.committed)

    @property
    def possibly_available(self) -> int:
        return self.proven_available + self.possible_hidden


@dataclass(frozen=True, kw_only=True)
class PrizeTarget:
    owner: PlayerIndex
    reference: CardReference
    prizes: int
    hp: int | None
    attached_effective_energy: int
    zone: Zone


_CardKey: TypeAlias = tuple[PlayerIndex, Zone, int]
_RoleKey: TypeAlias = (
    tuple[PlayerIndex, Zone, MechanicRole, tuple[tuple[str, str], ...]]
)
_EnergyKey: TypeAlias = tuple[
    PlayerIndex,
    Zone,
    EnergyType,
    QuantityBasis,
]
_UntypedEnergyKey: TypeAlias = tuple[
    PlayerIndex,
    Zone,
    QuantityBasis,
]
_HiddenSlotKey: TypeAlias = tuple[PlayerIndex, Zone]


@dataclass(frozen=True, kw_only=True)
class ResourceLedger:
    """Immutable typed resource view for one observation."""

    card_counts: Mapping[_CardKey, ResourceCount]
    role_counts: Mapping[_RoleKey, ResourceCount]
    energy_counts: Mapping[_EnergyKey, ResourceCount]
    untyped_energy_counts: Mapping[_UntypedEnergyKey, ResourceCount]
    zone_capacity: Mapping[tuple[PlayerIndex, Zone], ResourceCount]
    board_presence: Mapping[tuple[PlayerIndex, Zone], ResourceCount]
    action_windows: Mapping[
        tuple[PlayerIndex, ActionWindow],
        ResourceCount,
    ]
    unknown_hidden_slots: Mapping[_HiddenSlotKey, int | None]
    exact_deck_owners: frozenset[PlayerIndex]
    prize_targets: tuple[PrizeTarget, ...]
    fingerprint: str
    diagnostics: tuple[str, ...] = ()
    version: str = RESOURCE_LEDGER_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "card_counts",
            MappingProxyType(dict(self.card_counts)),
        )
        object.__setattr__(
            self,
            "role_counts",
            MappingProxyType(dict(self.role_counts)),
        )
        object.__setattr__(
            self,
            "energy_counts",
            MappingProxyType(dict(self.energy_counts)),
        )
        object.__setattr__(
            self,
            "untyped_energy_counts",
            MappingProxyType(dict(self.untyped_energy_counts)),
        )
        object.__setattr__(
            self,
            "zone_capacity",
            MappingProxyType(dict(self.zone_capacity)),
        )
        object.__setattr__(
            self,
            "board_presence",
            MappingProxyType(dict(self.board_presence)),
        )
        object.__setattr__(
            self,
            "action_windows",
            MappingProxyType(dict(self.action_windows)),
        )
        object.__setattr__(
            self,
            "unknown_hidden_slots",
            MappingProxyType(dict(self.unknown_hidden_slots)),
        )
        if not self.fingerprint:
            raise ValueError("resource ledger fingerprint must not be empty")

    def query(self, query: ResourceQuery) -> ResourceCount:
        if isinstance(query, CardSetQuery):
            return self._with_owner_uncertainty(
                _combine_counts(
                count
                for (owner, zone, card_id), count in self.card_counts.items()
                if owner == query.owner
                and _zone_matches(zone, query.allowed_zones)
                and card_id in query.card_ids
                ),
                owner=query.owner,
                code="unprofiled_hidden_card_identity",
                allowed_zones=query.allowed_zones,
            )
        if isinstance(query, EvolutionPathQuery):
            return self._with_owner_uncertainty(
                _combine_counts(
                count
                for (owner, zone, card_id), count in self.card_counts.items()
                if owner == query.owner
                and _zone_matches(zone, query.allowed_zones)
                and card_id in query.target_card_ids
                ),
                owner=query.owner,
                code="unprofiled_hidden_evolution_identity",
                allowed_zones=query.allowed_zones,
            )
        if isinstance(query, MechanicRoleQuery):
            required = set(query.required_parameters)
            return self._with_owner_uncertainty(
                _combine_counts(
                count
                for (owner, zone, role, parameters), count
                in self.role_counts.items()
                if owner == query.owner
                and _zone_matches(zone, query.allowed_zones)
                and role == query.role
                and required.issubset(parameters)
                ),
                owner=query.owner,
                code="unprofiled_hidden_mechanic_roles",
                allowed_zones=query.allowed_zones,
            )
        if isinstance(query, EnergyResourceQuery):
            proven: list[ResourceCount] = []
            possible: list[ResourceCount] = []
            for (owner, zone, energy_type, basis), count in (
                self.energy_counts.items()
            ):
                if (
                    owner != query.owner
                    or not _zone_matches(zone, query.allowed_zones)
                    or basis != query.quantity_basis
                ):
                    continue
                verdicts = {
                    energy_type_satisfies(required, energy_type)
                    for required in query.energy_types
                }
                if True in verdicts:
                    proven.append(count)
                elif None in verdicts:
                    # An unprovably typed unit stays a possible satisfier;
                    # it is never discarded and never counted as proven.
                    possible.append(_as_possible_satisfier(count))
            untyped = _combine_counts(
                count
                for (owner, zone, basis), count
                in self.untyped_energy_counts.items()
                if owner == query.owner
                and _zone_matches(zone, query.allowed_zones)
                and basis == query.quantity_basis
            )
            return self._with_owner_uncertainty(
                _combine_counts((*proven, *possible, untyped)),
                owner=query.owner,
                code="unprofiled_hidden_energy_identity",
                allowed_zones=query.allowed_zones,
            )
        if isinstance(query, ZoneCapacityQuery):
            return self.zone_capacity.get(
                (query.owner, query.zone),
                ResourceCount(
                    confidence=0.0,
                    evidence=(
                        ResourceEvidence(
                            code="zone_capacity_unknown",
                            owner=query.owner,
                            zone=query.zone,
                        ),
                    ),
                ),
            )
        if isinstance(query, ActionWindowQuery):
            return self.action_windows.get(
                (query.owner, query.window),
                ResourceCount(
                    confidence=0.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_unknown",
                            owner=query.owner,
                            detail=query.window.value,
                        ),
                    ),
                ),
            )
        if isinstance(query, BoardPresenceQuery):
            return _combine_counts(
                self.board_presence.get(
                    (query.owner, zone),
                    ResourceCount(
                        confidence=0.0,
                        evidence=(
                            ResourceEvidence(
                                code="board_presence_unknown",
                                owner=query.owner,
                                zone=zone,
                            ),
                        ),
                    ),
                )
                for zone in query.allowed_zones
            )
        if isinstance(query, PrizeTargetQuery):
            matching = [
                target
                for target in self.prize_targets
                if target.owner == query.owner
            ]
            total = sum(target.prizes for target in matching)
            return ResourceCount(
                visible_now=total,
                confidence=0.5,
                evidence=tuple(
                    ResourceEvidence(
                        code="visible_prize_target",
                        owner=target.owner,
                        zone=target.zone,
                        card_id=target.reference.card_id,
                        detail=f"printed_prizes={target.prizes}",
                    )
                    for target in matching
                ),
                # Printed Prize worth is a useful liability signal, but live
                # effects can modify the actual award.
            )
        raise TypeError(f"unsupported resource query {type(query).__name__}")

    def _with_owner_uncertainty(
        self,
        count: ResourceCount,
        *,
        owner: PlayerIndex,
        code: str,
        allowed_zones: frozenset[Zone],
    ) -> ResourceCount:
        hidden_zones = (
            frozenset({Zone.HAND, Zone.DECK, Zone.PRIZE})
            if Zone.UNKNOWN in allowed_zones
            else allowed_zones
            & frozenset({Zone.HAND, Zone.DECK, Zone.PRIZE})
        )
        if not hidden_zones:
            return count
        slot_values = tuple(
            self.unknown_hidden_slots.get((owner, zone), 0)
            for zone in hidden_zones
        )
        slots = (
            None
            if any(value is None for value in slot_values)
            else sum(slot_values)
        )
        if slots is None:
            if owner in self.exact_deck_owners:
                # The profile residual already bounds possible copies; an
                # unknown occupancy only prevents tightening that bound.
                return count
            return ResourceCount(
                visible_now=count.visible_now,
                known_hidden=count.known_hidden,
                possible_hidden=_UNKNOWN_OCCUPANCY_SLOT_CAP,
                expected_hidden=None,
                unavailable=count.unavailable,
                recoverable=count.recoverable,
                committed=count.committed,
                confidence=0.0,
                evidence=(
                    *count.evidence,
                    ResourceEvidence(
                        code="hidden_zone_occupancy_unknown",
                        owner=owner,
                        detail=(
                            "zones="
                            + ",".join(
                                sorted(zone.value for zone in hidden_zones)
                            )
                        ),
                    ),
                ),
            )
        if owner in self.exact_deck_owners:
            possible_hidden = min(count.possible_hidden, slots)
            if possible_hidden == count.possible_hidden:
                return count
            return ResourceCount(
                visible_now=count.visible_now,
                known_hidden=count.known_hidden,
                possible_hidden=possible_hidden,
                expected_hidden=count.expected_hidden,
                unavailable=count.unavailable,
                recoverable=count.recoverable,
                committed=count.committed,
                confidence=count.confidence,
                evidence=(
                    *count.evidence,
                    ResourceEvidence(
                        code="hidden_zone_capacity_cap",
                        owner=owner,
                        detail=(
                            f"zones={','.join(sorted(zone.value for zone in hidden_zones))};"
                            f"anonymous_hidden_slots={slots}"
                        ),
                    ),
                ),
            )
        if slots == 0:
            return count
        return ResourceCount(
            visible_now=count.visible_now,
            known_hidden=count.known_hidden,
            possible_hidden=slots,
            expected_hidden=None,
            unavailable=count.unavailable,
            recoverable=count.recoverable,
            committed=count.committed,
            confidence=0.0,
            evidence=(
                *count.evidence,
                ResourceEvidence(
                    code=code,
                    owner=owner,
                    detail=(
                        f"zones={','.join(sorted(zone.value for zone in hidden_zones))};"
                        f"anonymous_hidden_slots={slots}"
                    ),
                ),
            ),
        )


def energy_type_satisfies(
    required: EnergyType,
    provided: EnergyType,
) -> bool | None:
    """Provable satisfier compatibility via engine masks.

    Mirrors the attack-readiness rule: a Colorless requirement accepts any
    Energy, multi-type units satisfy each covered type, and an unknown type
    on either side is unprovable (``None``) rather than a mismatch.
    """

    if required == EnergyType.COLORLESS:
        return True
    if required == EnergyType.UNKNOWN or provided == EnergyType.UNKNOWN:
        return None
    required_mask = required.engine_mask
    provided_mask = provided.engine_mask
    if required_mask is None or provided_mask is None:
        return None
    return bool(required_mask & provided_mask)


def _as_possible_satisfier(count: ResourceCount) -> ResourceCount:
    """Demote a count to a possible (never proven) satisfier."""

    return ResourceCount(
        possible_hidden=(
            count.visible_now + count.known_hidden + count.possible_hidden
        ),
        expected_hidden=count.expected_hidden,
        unavailable=count.unavailable,
        recoverable=count.recoverable,
        confidence=count.confidence,
        evidence=count.evidence,
    )


def _zone_matches(zone: Zone, allowed_zones: frozenset[Zone]) -> bool:
    if zone in allowed_zones:
        return True
    return (
        zone == Zone.UNKNOWN
        and bool(
            allowed_zones
            & frozenset({Zone.HAND, Zone.DECK, Zone.PRIZE})
        )
    )


def _combine_counts(counts: Iterable[ResourceCount]) -> ResourceCount:
    materialized = tuple(counts)
    if not materialized:
        return ResourceCount()
    expected_values = [
        count.expected_hidden
        for count in materialized
        if count.expected_hidden is not None
    ]
    expected = (
        sum(expected_values)
        if len(expected_values) == len(materialized)
        else None
    )
    return ResourceCount(
        visible_now=sum(count.visible_now for count in materialized),
        known_hidden=sum(count.known_hidden for count in materialized),
        possible_hidden=sum(count.possible_hidden for count in materialized),
        expected_hidden=expected,
        unavailable=sum(count.unavailable for count in materialized),
        recoverable=sum(count.recoverable for count in materialized),
        committed=sum(count.committed for count in materialized),
        confidence=min(count.confidence for count in materialized),
        evidence=tuple(
            evidence
            for count in materialized
            for evidence in count.evidence
        ),
    )


@dataclass(frozen=True, kw_only=True)
class KnownCardLocation:
    reference: CardReference
    owner: PlayerIndex
    zone: Zone
    shuffle_epoch: int
    evidence_code: str


@dataclass(frozen=True, kw_only=True)
class PublicKnowledgeState:
    """One observer's accumulated visible evidence, without probabilities.

    Despite the historical name, this includes public evidence plus identities
    legitimately visible only to that observer.  Instances from different
    player perspectives must never be shared or merged.
    """

    match_identity: str
    processed_observation_fingerprints: frozenset[str] = frozenset()
    processed_event_fingerprints: frozenset[str] = frozenset()
    known_card_locations: tuple[KnownCardLocation, ...] = ()
    visible_copy_counts: Mapping[tuple[PlayerIndex, int], int] = field(
        default_factory=dict
    )
    known_search_results: tuple[KnownCardLocation, ...] = ()
    shuffle_epochs: tuple[int, int] = (0, 0)
    redacted_zone_movements: Mapping[
        tuple[PlayerIndex, Zone, Zone],
        int,
    ] = field(default_factory=dict)
    contradictions: tuple[str, ...] = ()
    unsupported_evidence: tuple[str, ...] = ()
    update_fingerprint: str = ""
    version: str = PUBLIC_KNOWLEDGE_VERSION

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "visible_copy_counts",
            MappingProxyType(dict(self.visible_copy_counts)),
        )
        object.__setattr__(
            self,
            "redacted_zone_movements",
            MappingProxyType(dict(self.redacted_zone_movements)),
        )
        if not self.match_identity:
            raise ValueError("match_identity must not be empty")

    @classmethod
    def empty(cls, match_identity: str) -> PublicKnowledgeState:
        state = cls(match_identity=match_identity)
        return replace(
            state,
            update_fingerprint=_knowledge_fingerprint(state),
        )

    def update(
        self,
        parsed: ParsedObservation,
        *,
        observation_id: str | None = None,
    ) -> PublicKnowledgeState:
        """Ingest unseen events/snapshot from this state's one observer view."""

        observation_fingerprint = (
            observation_id
            if observation_id is not None
            else _observation_fingerprint(parsed)
        )
        if observation_fingerprint in self.processed_observation_fingerprints:
            return self
        processed_observations = set(
            self.processed_observation_fingerprints
        )
        processed_observations.add(observation_fingerprint)
        processed = set(self.processed_event_fingerprints)
        locations = {
            _reference_key(location.reference, location.owner): location
            for location in self.known_card_locations
        }
        search_results = list(self.known_search_results)
        shuffle_epochs = list(self.shuffle_epochs)
        redacted = Counter(self.redacted_zone_movements)
        contradictions = list(self.contradictions)
        unsupported = list(self.unsupported_evidence)

        for event in parsed.events:
            fingerprint = _event_fingerprint(
                event,
                observation_fingerprint=observation_fingerprint,
            )
            if fingerprint in processed:
                continue
            processed.add(fingerprint)
            owner = _event_owner(event)
            if owner is None:
                unsupported.append(
                    f"event_owner_unknown:{event.sequence_index}"
                )
                continue
            if isinstance(event, ShuffleEvent):
                shuffle_epochs[int(owner)] += 1
                continue
            if isinstance(event, MoveCardRedactedEvent):
                source = _event_zone(event.from_area)
                destination = _event_zone(event.to_area)
                redacted[(owner, source, destination)] += 1
                continue
            if isinstance(event, DrawRedactedEvent):
                # A redacted draw is a count-only deck->hand movement; it may
                # have moved any identity previously fixed in that deck.
                redacted[(owner, Zone.DECK, Zone.HAND)] += 1
                continue

            reference: CardReference | None = None
            destination: Zone | None = None
            evidence_code = type(event).__name__
            if isinstance(event, MoveCardEvent):
                reference = event.card
                destination = _event_zone(event.to_area)
                if (
                    _event_zone(event.from_area) == Zone.DECK
                    and destination == Zone.HAND
                ):
                    location = KnownCardLocation(
                        reference=reference,
                        owner=owner,
                        zone=destination,
                        shuffle_epoch=shuffle_epochs[int(owner)],
                        evidence_code="revealed_search_result",
                    )
                    search_results.append(location)
            elif isinstance(event, DrawEvent):
                reference = event.card
                destination = Zone.HAND
            elif isinstance(event, (PlayEvent, AttachEvent, EvolveEvent)):
                # The named card left the hand for a public destination that
                # the snapshot tracks directly.  Keeping a stale hidden-zone
                # location would fabricate a conflict with that snapshot.
                key = _reference_key(event.card, owner)
                previous = locations.get(key)
                if previous is not None and previous.zone in (
                    Zone.HAND,
                    Zone.DECK,
                ):
                    del locations[key]

            if (
                reference is not None
                and reference.card_id is not None
                and destination is not None
            ):
                key = _reference_key(reference, owner)
                previous = locations.get(key)
                if (
                    previous is not None
                    and previous.zone != destination
                    and reference.serial is None
                ):
                    contradictions.append(
                        "ambiguous_card_location_transition:"
                        f"{owner}:{reference.card_id}:"
                        f"{previous.zone.value}->{destination.value}"
                    )
                locations[key] = KnownCardLocation(
                    reference=reference,
                    owner=owner,
                    zone=destination,
                    shuffle_epoch=shuffle_epochs[int(owner)],
                    evidence_code=evidence_code,
                )

        # Snapshot reconciliation: a serial currently visible in a public
        # zone supersedes any stale hidden-zone record for the same copy.
        # Without this, a card revealed into hand and later played would be
        # reported as a location conflict and poison every belief.
        visible_serial_zones: dict[tuple[PlayerIndex, int], Zone] = {}
        for player in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1):
            for zone, card in _iter_player_cards(parsed, player):
                if card.serial is not None:
                    visible_serial_zones.setdefault(
                        (player, card.serial), zone
                    )
        for key, location in list(locations.items()):
            serial = location.reference.serial
            if serial is None:
                continue
            visible_zone = visible_serial_zones.get((location.owner, serial))
            if visible_zone is not None and visible_zone != location.zone:
                del locations[key]

        visible_counts = _visible_copy_counts(parsed)
        candidate = PublicKnowledgeState(
            match_identity=self.match_identity,
            processed_observation_fingerprints=frozenset(
                processed_observations
            ),
            processed_event_fingerprints=frozenset(processed),
            known_card_locations=tuple(
                sorted(
                    locations.values(),
                    key=lambda item: (
                        int(item.owner),
                        item.reference.serial
                        if item.reference.serial is not None
                        else -1,
                        item.reference.card_id
                        if item.reference.card_id is not None
                        else -1,
                        item.zone.value,
                    ),
                )
            ),
            visible_copy_counts=visible_counts,
            known_search_results=tuple(search_results),
            shuffle_epochs=(shuffle_epochs[0], shuffle_epochs[1]),
            redacted_zone_movements=dict(redacted),
            contradictions=tuple(dict.fromkeys(contradictions)),
            unsupported_evidence=tuple(dict.fromkeys(unsupported)),
        )
        return replace(
            candidate,
            update_fingerprint=_knowledge_fingerprint(candidate),
        )


def _observation_fingerprint(parsed: ParsedObservation) -> str:
    payload = {
        "raw": _jsonable(parsed.raw),
        "event_count": len(parsed.events),
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _jsonable(value: object) -> object:
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=repr)
    if isinstance(value, Enum):
        return value.value
    return value


def _event_fingerprint(
    event: RuntimeEvent,
    *,
    observation_fingerprint: str,
) -> str:
    payload = {
        "observation": observation_fingerprint,
        "type": type(event).__name__,
        "sequence": event.sequence_index,
        "raw": _jsonable(event.raw),
    }
    return hashlib.sha256(
        json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _event_owner(event: RuntimeEvent) -> PlayerIndex | None:
    raw = getattr(event, "player_index", None)
    if raw not in (0, 1):
        return None
    return PlayerIndex(raw)


def _event_zone(area: AreaType | int | None) -> Zone:
    return Zone.from_area(area)


def _reference_key(
    reference: CardReference,
    owner: PlayerIndex,
) -> tuple[PlayerIndex, str, int]:
    if reference.serial is not None:
        return (owner, "serial", reference.serial)
    return (owner, "card", reference.card_id or -1)


def _knowledge_fingerprint(state: PublicKnowledgeState) -> str:
    payload = {
        "version": state.version,
        "match_identity": state.match_identity,
        "observations": sorted(
            state.processed_observation_fingerprints
        ),
        "events": sorted(state.processed_event_fingerprints),
        "locations": [
            {
                "owner": int(location.owner),
                "card_id": location.reference.card_id,
                "serial": location.reference.serial,
                "zone": location.zone.value,
                "epoch": location.shuffle_epoch,
                "evidence": location.evidence_code,
            }
            for location in state.known_card_locations
        ],
        "search_results": [
            {
                "owner": int(location.owner),
                "card_id": location.reference.card_id,
                "serial": location.reference.serial,
                "zone": location.zone.value,
                "epoch": location.shuffle_epoch,
                "evidence": location.evidence_code,
            }
            for location in state.known_search_results
        ],
        "visible": [
            [int(owner), card_id, count]
            for (owner, card_id), count
            in sorted(state.visible_copy_counts.items())
        ],
        "shuffles": list(state.shuffle_epochs),
        "redacted": [
            [int(owner), source.value, destination.value, count]
            for (owner, source, destination), count
            in sorted(
                state.redacted_zone_movements.items(),
                key=lambda item: (
                    int(item[0][0]),
                    item[0][1].value,
                    item[0][2].value,
                ),
            )
        ],
        "contradictions": list(state.contradictions),
        "unsupported": list(state.unsupported_evidence),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def recompute_public_knowledge_fingerprint(
    state: PublicKnowledgeState,
) -> str:
    """Recompute, rather than trust, one knowledge state's content identity."""

    return _knowledge_fingerprint(state)


def _iter_player_cards(
    parsed: ParsedObservation,
    owner: PlayerIndex,
) -> Iterable[tuple[Zone, CardInstance | PokemonInPlay]]:
    snapshot = parsed.snapshot
    if snapshot is None:
        return
    player = snapshot.player(owner)
    for pokemon in player.active_slots:
        if pokemon is not None:
            yield (Zone.ACTIVE, pokemon)
            for card in pokemon.known_energy_cards:
                yield (Zone.ENERGY, card)
            for card in pokemon.known_tools:
                yield (Zone.TOOL, card)
            for card in pokemon.known_evolution_stack:
                yield (Zone.PRE_EVOLUTION, card)
    for pokemon in player.visible_bench:
        yield (Zone.BENCH, pokemon)
        for card in pokemon.known_energy_cards:
            yield (Zone.ENERGY, card)
        for card in pokemon.known_tools:
            yield (Zone.TOOL, card)
        for card in pokemon.known_evolution_stack:
            yield (Zone.PRE_EVOLUTION, card)
    for card in player.hand_cards:
        yield (Zone.HAND, card)
    for card in player.discard:
        if card is not None:
            yield (Zone.DISCARD, card)
    for card in player.prize_cards:
        yield (Zone.PRIZE, card)
    for card in player.deck or ():
        if card is not None:
            yield (Zone.DECK, card)


def _visible_copy_counts(
    parsed: ParsedObservation,
) -> Mapping[tuple[PlayerIndex, int], int]:
    counts: Counter[tuple[PlayerIndex, int]] = Counter()
    seen_serials: set[tuple[PlayerIndex, int]] = set()
    for owner in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1):
        for _, card in _iter_player_cards(parsed, owner):
            if card.serial is not None:
                serial_key = (owner, card.serial)
                if serial_key in seen_serials:
                    continue
                seen_serials.add(serial_key)
            counts[(owner, card.card_id)] += 1
    return dict(counts)


def _energy_type_for_card(
    card_id: int,
    definitions: Mapping[int, CardDefinition],
) -> EnergyType | None:
    definition = definitions.get(card_id)
    if definition is None or not definition.is_energy:
        return None
    return definition.energy_type


def _add_count(
    target: dict,
    key: object,
    count: ResourceCount,
) -> None:
    previous = target.get(key)
    target[key] = count if previous is None else _combine_counts((previous, count))


def build_resource_ledger(
    parsed: ParsedObservation,
    *,
    definitions: Mapping[int, CardDefinition],
    controlled_profile: DeckProfile | None = None,
    controlled_player: PlayerIndex | None = None,
    deck_profiles: Mapping[PlayerIndex, DeckProfile] | None = None,
) -> ResourceLedger:
    """Build a deterministic resource ledger from one canonical observation."""

    snapshot = parsed.snapshot
    if snapshot is None:
        payload = {"version": RESOURCE_LEDGER_VERSION, "missing": "snapshot"}
        fingerprint = hashlib.sha256(
            json.dumps(payload, sort_keys=True).encode("utf-8")
        ).hexdigest()
        return ResourceLedger(
            card_counts={},
            role_counts={},
            energy_counts={},
            untyped_energy_counts={},
            zone_capacity={},
            board_presence={},
            action_windows={},
            unknown_hidden_slots={},
            exact_deck_owners=frozenset(),
            prize_targets=(),
            fingerprint=fingerprint,
            diagnostics=("snapshot_missing",),
        )

    if controlled_player is None:
        controlled_player = snapshot.view_player_index
    profiles_by_owner = dict(deck_profiles or {})
    if controlled_profile is not None:
        existing = profiles_by_owner.get(controlled_player)
        if (
            existing is not None
            and existing.profile_fingerprint
            != controlled_profile.profile_fingerprint
        ):
            raise ValueError(
                "controlled profile conflicts with deck_profiles"
            )
        profiles_by_owner[controlled_player] = controlled_profile
    if any(
        owner not in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1)
        for owner in profiles_by_owner
    ):
        raise ValueError("deck profile owners must be PLAYER_0 or PLAYER_1")

    card_counts: dict[_CardKey, ResourceCount] = {}
    role_counts: dict[_RoleKey, ResourceCount] = {}
    energy_counts: dict[_EnergyKey, ResourceCount] = {}
    untyped_energy_counts: dict[
        _UntypedEnergyKey,
        ResourceCount,
    ] = {}
    zone_capacity: dict[tuple[PlayerIndex, Zone], ResourceCount] = {}
    board_presence: dict[
        tuple[PlayerIndex, Zone],
        ResourceCount,
    ] = {}
    action_windows: dict[
        tuple[PlayerIndex, ActionWindow],
        ResourceCount,
    ] = {}
    prize_targets: list[PrizeTarget] = []
    unknown_hidden_slots: dict[_HiddenSlotKey, int | None] = {}
    visible_by_owner: dict[PlayerIndex, Counter[int]] = {
        PlayerIndex.PLAYER_0: Counter(),
        PlayerIndex.PLAYER_1: Counter(),
    }

    evidence_by_owner_card_role: dict[
        PlayerIndex,
        dict[
            int,
            tuple[
                tuple[MechanicRole, tuple[tuple[str, str], ...]],
                ...,
            ],
        ],
    ] = {}
    for profile_owner, profile in profiles_by_owner.items():
        role_buffer: dict[
            int,
            set[tuple[MechanicRole, tuple[tuple[str, str], ...]]],
        ] = {}
        for evidence in profile.role_evidence:
            role_buffer.setdefault(
                evidence.source_component.card_id,
                set(),
            ).add((evidence.role, evidence.parameters))
        evidence_by_owner_card_role[profile_owner] = {
            card_id: tuple(sorted(roles, key=lambda item: item[0].value))
            for card_id, roles in role_buffer.items()
        }

    for owner in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1):
        player = snapshot.player(owner)
        for zone, occupied in (
            (Zone.ACTIVE, len(player.active_slots)),
            (Zone.BENCH, len(player.bench)),
        ):
            board_presence[(owner, zone)] = ResourceCount(
                visible_now=occupied,
                confidence=1.0,
                evidence=(
                    ResourceEvidence(
                        code="observed_occupied_board_slots",
                        owner=owner,
                        zone=zone,
                        detail=f"occupied={occupied}",
                    ),
                ),
            )
        # Unknown is not zero: a missing zone count leaves the number of
        # anonymous hidden slots unknown rather than proving the zone empty.
        hidden_hand = (
            None
            if player.hand_count is None
            else max(0, player.hand_count - len(player.hand_cards))
        )
        hidden_deck = (
            None
            if player.deck_count is None
            else max(
                0,
                player.deck_count
                - sum(card is not None for card in (player.deck or ())),
            )
        )
        hidden_prizes = max(
            0,
            len(player.prize) - len(player.prize_cards),
        )
        unknown_hidden_slots[(owner, Zone.HAND)] = hidden_hand
        unknown_hidden_slots[(owner, Zone.DECK)] = hidden_deck
        unknown_hidden_slots[(owner, Zone.PRIZE)] = hidden_prizes
        for zone, card in _iter_player_cards(parsed, owner):
            visible_by_owner[owner][card.card_id] += 1
            evidence = ResourceEvidence(
                code="visible_card",
                owner=owner,
                zone=zone,
                card_id=card.card_id,
            )
            _add_count(
                card_counts,
                (owner, zone, card.card_id),
                ResourceCount(visible_now=1, evidence=(evidence,)),
            )
            energy_type = _energy_type_for_card(card.card_id, definitions)
            if energy_type is not None:
                _add_count(
                    energy_counts,
                    (
                        owner,
                        zone,
                        energy_type,
                        QuantityBasis.PHYSICAL_CARDS,
                    ),
                    ResourceCount(visible_now=1, evidence=(evidence,)),
                )
            if owner in profiles_by_owner:
                for role, parameters in evidence_by_owner_card_role.get(
                    owner,
                    {},
                ).get(
                    card.card_id,
                    (),
                ):
                    _add_count(
                        role_counts,
                        (owner, zone, role, parameters),
                        ResourceCount(
                            visible_now=1,
                            evidence=(
                                ResourceEvidence(
                                    code="visible_role_provider",
                                    owner=owner,
                                    zone=zone,
                                    card_id=card.card_id,
                                    detail=role.value,
                                ),
                            ),
                        ),
                    )

        for pokemon in (
            *(card for card in player.active_slots if card is not None),
            *player.visible_bench,
        ):
            for unit in pokemon.energy_units:
                if isinstance(unit, EnergyType):
                    _add_count(
                        energy_counts,
                        (
                            owner,
                            pokemon.zone,
                            unit,
                            QuantityBasis.EFFECTIVE_UNITS,
                        ),
                        ResourceCount(
                            visible_now=1,
                            evidence=(
                                ResourceEvidence(
                                    code="observed_effective_energy_unit",
                                    owner=owner,
                                    zone=pokemon.zone,
                                    card_id=pokemon.card_id,
                                    detail=unit.value,
                                ),
                            ),
                        ),
                    )
                else:
                    _add_count(
                        untyped_energy_counts,
                        (
                            owner,
                            pokemon.zone,
                            QuantityBasis.EFFECTIVE_UNITS,
                        ),
                        ResourceCount(
                            possible_hidden=1,
                            evidence=(
                                ResourceEvidence(
                                    code="observed_untyped_effective_energy",
                                    owner=owner,
                                    zone=pokemon.zone,
                                    card_id=pokemon.card_id,
                                    detail=repr(unit),
                                ),
                            ),
                        ),
                    )

        available = player.bench_available_slots
        zone_capacity[(owner, Zone.BENCH)] = ResourceCount(
            visible_now=available or 0,
            confidence=1.0 if available is not None else 0.0,
            evidence=(
                ResourceEvidence(
                    code=(
                        "bench_capacity_observed"
                        if available is not None
                        else "bench_capacity_unknown"
                    ),
                    owner=owner,
                    zone=Zone.BENCH,
                ),
            ),
        )

        for pokemon in (
            *(card for card in player.active_slots if card is not None),
            *player.visible_bench,
        ):
            definition = definitions.get(pokemon.card_id)
            prizes = definition.prize_worth if definition is not None else 1
            prize_targets.append(
                PrizeTarget(
                    owner=owner,
                    reference=CardReference(
                        card_id=pokemon.card_id,
                        serial=pokemon.serial,
                        player_index=pokemon.player_index,
                    ),
                    prizes=prizes,
                    hp=pokemon.hp,
                    attached_effective_energy=pokemon.energy_count,
                    zone=pokemon.zone,
                )
            )

    for profile_owner, profile in profiles_by_owner.items():
        for card_id, printed in profile.card_counts.items():
            residual = max(
                0,
                printed - visible_by_owner[profile_owner][card_id],
            )
            if residual == 0:
                continue
            evidence = ResourceEvidence(
                code="exact_deck_residual",
                owner=profile_owner,
                card_id=card_id,
                detail=f"possible_hidden={residual}",
            )
            # Store the residual once on UNKNOWN so a union of hidden zones
            # cannot double-count the same physical copies.
            _add_count(
                card_counts,
                (profile_owner, Zone.UNKNOWN, card_id),
                ResourceCount(
                    possible_hidden=residual,
                    expected_hidden=None,
                    confidence=1.0,
                    evidence=(evidence,),
                ),
            )
            definition = definitions.get(card_id)
            if definition is not None and definition.is_energy:
                _add_count(
                    energy_counts,
                    (
                        profile_owner,
                        Zone.UNKNOWN,
                        definition.energy_type,
                        QuantityBasis.PHYSICAL_CARDS,
                    ),
                    ResourceCount(
                        possible_hidden=residual,
                        expected_hidden=None,
                        confidence=1.0,
                        evidence=(evidence,),
                    ),
                )
            for role, parameters in evidence_by_owner_card_role.get(
                profile_owner,
                {},
            ).get(card_id, ()):
                _add_count(
                    role_counts,
                    (
                        profile_owner,
                        Zone.UNKNOWN,
                        role,
                        parameters,
                    ),
                    ResourceCount(
                        possible_hidden=residual,
                        expected_hidden=None,
                        confidence=1.0,
                        evidence=(evidence,),
                    ),
                )

    decision_owner = snapshot.turn_player_index
    prompt = parsed.actionable_prompt
    main_prompt = bool(
        prompt is not None and prompt.context == SelectContext.MAIN
    )
    offered_window_types = {
        ActionWindow.ATTACHMENT: AttachOption,
        ActionWindow.EVOLUTION: EvolveOption,
        ActionWindow.RETREAT: RetreatOption,
        ActionWindow.ATTACK: AttackOption,
    }
    for owner in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1):
        is_turn = owner == decision_owner
        usage = snapshot.turn_usage
        quota_usage = {
            ActionWindow.SUPPORTER: usage.supporter_played,
            ActionWindow.STADIUM: usage.stadium_played,
        }
        for window, usage_flag in quota_usage.items():
            if not is_turn:
                count = ResourceCount(
                    unavailable=1,
                    confidence=1.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_not_actor_turn",
                            owner=owner,
                            detail=window.value,
                        ),
                    ),
                )
            elif usage_flag is True:
                count = ResourceCount(
                    unavailable=1,
                    confidence=1.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_quota_used",
                            owner=owner,
                            detail=window.value,
                        ),
                    ),
                )
            elif usage_flag is False:
                count = ResourceCount(
                    visible_now=1,
                    confidence=1.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_quota_unused",
                            owner=owner,
                            detail=window.value,
                        ),
                    ),
                )
            else:
                count = ResourceCount(
                    possible_hidden=1,
                    confidence=0.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_usage_unknown",
                            owner=owner,
                            detail=window.value,
                        ),
                    ),
                )
            action_windows[(owner, window)] = count
        action_windows[(owner, ActionWindow.ABILITY)] = ResourceCount(
            visible_now=int(is_turn),
            unavailable=int(not is_turn),
            confidence=1.0,
            evidence=(
                ResourceEvidence(
                    code=(
                        "action_window_actor_turn"
                        if is_turn
                        else "action_window_not_actor_turn"
                    ),
                    owner=owner,
                    detail=ActionWindow.ABILITY.value,
                ),
            ),
        )
        usage_by_window = {
            ActionWindow.ATTACHMENT: usage.energy_attached,
            ActionWindow.RETREAT: usage.retreated,
        }
        decisive_main_prompt = bool(
            main_prompt and snapshot.decision_player_index == owner
        )
        for window, option_type in offered_window_types.items():
            offered = bool(
                decisive_main_prompt
                and prompt is not None
                and any(
                    isinstance(option, option_type)
                    for option in prompt.options
                )
            )
            usage_flag = usage_by_window.get(window)
            quota_limited = window in usage_by_window
            if not is_turn:
                count = ResourceCount(
                    unavailable=1,
                    confidence=1.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_not_actor_turn",
                            owner=owner,
                            detail=window.value,
                        ),
                    ),
                )
            elif quota_limited and usage_flag is True:
                count = ResourceCount(
                    unavailable=1,
                    confidence=1.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_quota_used",
                            owner=owner,
                            detail=window.value,
                        ),
                    ),
                )
            elif decisive_main_prompt and not offered:
                count = ResourceCount(
                    unavailable=1,
                    confidence=1.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_not_offered_by_cabt",
                            owner=owner,
                            detail=window.value,
                        ),
                    ),
                )
            elif offered and usage_flag is not True:
                count = ResourceCount(
                    visible_now=1,
                    confidence=1.0,
                    evidence=(
                        ResourceEvidence(
                            code="action_window_offered_by_cabt",
                            owner=owner,
                            detail=window.value,
                        ),
                    ),
                )
            else:
                usage_known_unused = (
                    not quota_limited or usage_flag is False
                )
                count = ResourceCount(
                    possible_hidden=1,
                    confidence=0.5 if usage_known_unused else 0.0,
                    evidence=(
                        ResourceEvidence(
                            code=(
                                "action_window_legality_unproven"
                                if usage_known_unused
                                else "action_window_usage_unknown"
                            ),
                            owner=owner,
                            detail=(
                                f"{window.value}:offered={offered}:"
                                f"main={decisive_main_prompt}"
                            ),
                        ),
                    ),
                )
            action_windows[(owner, window)] = count

    payload = {
        "version": RESOURCE_LEDGER_VERSION,
        "cards": [
            [
                int(owner),
                zone.value,
                card_id,
                count.visible_now,
                count.known_hidden,
                count.possible_hidden,
                count.expected_hidden,
                count.unavailable,
                count.recoverable,
                count.committed,
                count.confidence,
            ]
            for (owner, zone, card_id), count in sorted(
                card_counts.items(),
                key=lambda item: (
                    int(item[0][0]),
                    item[0][1].value,
                    item[0][2],
                ),
            )
        ],
        "roles": [
            [
                int(owner),
                zone.value,
                role.value,
                list(parameters),
                count.visible_now,
                count.possible_hidden,
            ]
            for (owner, zone, role, parameters), count in sorted(
                role_counts.items(),
                key=lambda item: (
                    int(item[0][0]),
                    item[0][1].value,
                    item[0][2].value,
                    item[0][3],
                ),
            )
        ],
        "energies": [
            [
                int(owner),
                zone.value,
                energy.value,
                basis.value,
                count.visible_now,
                count.possible_hidden,
            ]
            for (owner, zone, energy, basis), count in sorted(
                energy_counts.items(),
                key=lambda item: (
                    int(item[0][0]),
                    item[0][1].value,
                    item[0][2].value,
                    item[0][3].value,
                ),
            )
        ],
        "untyped_energies": [
            [
                int(owner),
                zone.value,
                basis.value,
                count.possible_hidden,
            ]
            for (owner, zone, basis), count in sorted(
                untyped_energy_counts.items(),
                key=lambda item: (
                    int(item[0][0]),
                    item[0][1].value,
                    item[0][2].value,
                ),
            )
        ],
        "windows": [
            [
                int(owner),
                window.value,
                count.visible_now,
                count.unavailable,
                count.confidence,
            ]
            for (owner, window), count in sorted(
                action_windows.items(),
                key=lambda item: (int(item[0][0]), item[0][1].value),
            )
        ],
        "zone_capacity": [
            [
                int(owner),
                zone.value,
                count.visible_now,
                count.unavailable,
                count.confidence,
            ]
            for (owner, zone), count in sorted(
                zone_capacity.items(),
                key=lambda item: (int(item[0][0]), item[0][1].value),
            )
        ],
        "board_presence": [
            [
                int(owner),
                zone.value,
                count.visible_now,
                count.confidence,
            ]
            for (owner, zone), count in sorted(
                board_presence.items(),
                key=lambda item: (int(item[0][0]), item[0][1].value),
            )
        ],
        "prize_targets": [
            [
                int(target.owner),
                target.reference.card_id,
                target.reference.serial,
                (
                    int(target.reference.player_index)
                    if target.reference.player_index is not None
                    else None
                ),
                target.zone.value,
                target.prizes,
                target.hp,
                target.attached_effective_energy,
            ]
            for target in sorted(
                prize_targets,
                key=lambda item: (
                    int(item.owner),
                    item.zone.value,
                    item.reference.card_id
                    if item.reference.card_id is not None
                    else -1,
                    item.reference.serial
                    if item.reference.serial is not None
                    else -1,
                ),
            )
        ],
        "unknown_hidden_slots": [
            [int(owner), zone.value, slots]
            for (owner, zone), slots in sorted(
                unknown_hidden_slots.items(),
                key=lambda item: (
                    int(item[0][0]),
                    item[0][1].value,
                ),
            )
        ],
        "exact_deck_owners": sorted(
            int(owner) for owner in profiles_by_owner
        ),
    }
    fingerprint = hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()
    return ResourceLedger(
        card_counts=card_counts,
        role_counts=role_counts,
        energy_counts=energy_counts,
        untyped_energy_counts=untyped_energy_counts,
        zone_capacity=zone_capacity,
        board_presence=board_presence,
        action_windows=action_windows,
        unknown_hidden_slots=unknown_hidden_slots,
        exact_deck_owners=frozenset(profiles_by_owner),
        prize_targets=tuple(prize_targets),
        fingerprint=fingerprint,
    )


__all__ = [
    "ActionWindow",
    "ActionWindowQuery",
    "BoardPresenceQuery",
    "CardSetQuery",
    "EnergyResourceQuery",
    "EvolutionPathQuery",
    "KnownCardLocation",
    "MechanicRoleQuery",
    "PUBLIC_KNOWLEDGE_VERSION",
    "PrizeTarget",
    "PrizeTargetQuery",
    "PublicKnowledgeState",
    "QuantityBasis",
    "RESOURCE_LEDGER_VERSION",
    "ResourceCount",
    "ResourceEvidence",
    "ResourceLedger",
    "ResourceQuery",
    "ZoneCapacityQuery",
    "build_resource_ledger",
    "energy_type_satisfies",
    "recompute_public_knowledge_fingerprint",
]
