"""Opponent-perspective redaction of a root-observer parsed observation.

A root observation legitimately contains identities only the root may use:
its own hand, any revealed own-deck order, its Prize identities, and (via the
controlled :class:`~.contracts.DeckProfile`) the exact-deck residual.  An
opponent-scoped evidence view must expose none of those.  This module builds
that view conservatively: every root-private identity is removed while the
anonymous occupancy the opponent genuinely observes (hand size, deck count,
Prize count, board slots) is preserved.  Hiding too much only weakens the
simulated opponent; leaking anything breaks the observer contract, so every
ambiguous surface (unknown event owners, unparsed events, raw wire payloads)
is redacted rather than passed through.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import fields, is_dataclass, replace
from enum import Enum
from types import MappingProxyType

from ..events import (
    AttachEvent,
    DevolveEvent,
    DrawEvent,
    DrawRedactedEvent,
    EvolveEvent,
    EventVisibility,
    MoveCardEvent,
    MoveCardRedactedEvent,
    ObservedEvent,
    PlayEvent,
    ShuffleEvent,
    UnknownEvent,
)
from ..links import ObservationLinks
from ..models import (
    CardInstance,
    GameSnapshot,
    PlayerIndex,
    PlayerSnapshot,
    PokemonInPlay,
    SnapshotIssue,
    Zone,
)
from ..observation import (
    ObservationIssue,
    ObservationIssueSeverity,
    ParsedObservation,
)


OBSERVER_REDACTION_VERSION = "observer-redaction.v1"
ROOT_SUCCESSOR_PROJECTION_VERSION = "root-successor-projection.v1"

_PROJECTION_SURFACE_MARKER: Mapping[str, object] = MappingProxyType(
    {
        "root_successor_projection": MappingProxyType(
            {"version": ROOT_SUCCESSOR_PROJECTION_VERSION}
        )
    }
)

# Zones whose occupants stay hidden from the non-owning player.  LOOKING and
# UNKNOWN are treated as hidden because a card there is not provably public.
_HIDDEN_ZONES = frozenset(
    {Zone.HAND, Zone.DECK, Zone.PRIZE, Zone.LOOKING, Zone.UNKNOWN}
)
_ROOT_STABLE_ZONES = frozenset({Zone.HAND, Zone.DECK, Zone.PRIZE})


class RootSuccessorProjectionError(ValueError):
    """A structural failure that makes root-safe projection impossible."""

    def __init__(self, code: str, message: str) -> None:
        self.code = code
        self.message = message
        super().__init__(f"{code}: {message}")


def _jsonable(value: object) -> object:
    if is_dataclass(value) and not isinstance(value, type):
        return {
            field.name: _jsonable(getattr(value, field.name))
            for field in fields(value)
        }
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


def _source_fingerprint(parsed: ParsedObservation) -> str:
    payload = {
        "raw": _jsonable(parsed.raw),
        "event_count": len(parsed.events),
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def _redaction_marker(observer: PlayerIndex) -> dict[str, object]:
    return {
        "redacted_observer_view": {
            "version": OBSERVER_REDACTION_VERSION,
            "observer": int(observer),
        }
    }


def _event_owner_index(event: ObservedEvent) -> int | None:
    raw = getattr(event, "player_index", None)
    if raw not in (0, 1):
        return None
    return int(raw)


def _redact_player(
    player: PlayerSnapshot,
    observer: PlayerIndex,
) -> PlayerSnapshot:
    """Hide the non-observer's hand/deck/Prize identities, keep occupancy.

    Occupancy rules are asymmetric because the arrays mean different
    things: a present hand array is the owner's complete hand, so its
    slot count is a true occupancy lower bound; the deck array is only
    the revealed subset, so it may raise a contradicted wire count but
    must never fabricate one — a missing deck count stays unknown
    rather than becoming the (partial) number of revealed cards.
    """

    hand_slots = len(player.hand) if player.hand is not None else None
    if player.hand_count is None:
        hand_count = hand_slots
    elif hand_slots is None:
        hand_count = player.hand_count
    else:
        hand_count = max(player.hand_count, hand_slots)
    revealed_deck = sum(
        card is not None for card in (player.deck or ())
    )
    deck_count = (
        None
        if player.deck_count is None
        else max(player.deck_count, revealed_deck)
    )
    return replace(
        player,
        hand=None,
        hand_count=hand_count,
        deck=None,
        deck_count=deck_count,
        prize=(None,) * len(player.prize),
        raw=_redaction_marker(observer),
    )


def _redact_looking(
    looking: tuple[CardInstance | None, ...] | None,
) -> tuple[None, ...] | None:
    """Hide every looked-at identity, keeping only the slot count.

    The LOOKING zone of a root observation holds what the ROOT is
    currently looking at.  Card ownership does not prove the opponent
    saw those cards — the root scouting the opponent's own deck must not
    hand the simulated opponent knowledge of its own hidden identities
    it legitimately lacks — so every entry is anonymized.
    """

    if looking is None:
        return None
    return (None,) * len(looking)


def _redact_event(
    event: ObservedEvent,
    *,
    root_player: PlayerIndex,
    observer: PlayerIndex,
) -> ObservedEvent | None:
    """Downgrade root-private identity evidence to its redacted wire form.

    A hidden-zone identity is opponent-visible only when the card lands in a
    public zone.  CABT's ``player_index`` identifies the owner whose zone is
    being changed for Draw and MoveCard logs.  The card reference owner can
    still be absent after redaction, and a hidden destination is not a safe
    identity surface in this cross-observer handoff, so every such move is
    conservatively redacted regardless of attribution.  Unparsed events carry
    arbitrary raw payloads and are dropped outright.
    """

    owner = _event_owner_index(event)
    if isinstance(event, UnknownEvent):
        return None
    if isinstance(event, DrawEvent) and (
        owner is None or owner == int(root_player)
    ):
        return DrawRedactedEvent(
            sequence_index=event.sequence_index,
            log_type=event.log_type,
            raw=_redaction_marker(observer),
            visibility=EventVisibility.REDACTED,
            player_index=event.player_index,
        )
    if isinstance(event, MoveCardEvent):
        destination = Zone.from_area(event.to_area)
        if destination in _HIDDEN_ZONES:
            return MoveCardRedactedEvent(
                sequence_index=event.sequence_index,
                log_type=event.log_type,
                raw=_redaction_marker(observer),
                visibility=EventVisibility.REDACTED,
                player_index=event.player_index,
                from_area=event.from_area,
                to_area=event.to_area,
            )
    return event


def _redact_issue(issue: ObservationIssue) -> ObservationIssue:
    # Issue raw_value can embed the very zone payload being hidden (for
    # example a malformed hand array); the diagnostic code and path carry
    # the signal without the identities.
    if issue.raw_value is None:
        return issue
    return replace(issue, raw_value=None)


def _redact_snapshot_issue(issue: SnapshotIssue) -> SnapshotIssue:
    if issue.raw_value is None:
        return issue
    return replace(issue, raw_value=None)


def redact_observation_for_opponent(
    parsed: ParsedObservation,
    *,
    root_player: PlayerIndex,
) -> ParsedObservation:
    """Return the opponent-observer view of a root-observer observation.

    The result preserves everything the opponent of ``root_player`` can
    legitimately see — the public board, discard piles, anonymous hidden-zone
    occupancy, game scalars, and the opponent's own visible zones — while
    removing every root-private identity surface: hand/deck/Prize contents,
    root-owned looked-at cards, identity-bearing hidden-zone events, the
    root's selection prompt, derived facts, definition links, and all raw
    wire payloads that could embed those identities.  The root's exact-deck
    residual is excluded separately by never supplying the root's
    :class:`DeckProfile` when building evidence over this view.
    """

    observer = PlayerIndex(1 - int(root_player))
    snapshot = parsed.snapshot
    if snapshot is not None:
        players = tuple(
            _redact_player(player, observer)
            if player.index == root_player
            else player
            for player in snapshot.players
        )
        snapshot = replace(
            snapshot,
            players=(players[0], players[1]),
            view_player_index=observer,
            looking=_redact_looking(snapshot.looking),
            raw=_redaction_marker(observer),
            issues=tuple(
                _redact_snapshot_issue(issue) for issue in snapshot.issues
            ),
        )
    events = tuple(
        redacted
        for event in parsed.events
        if (
            redacted := _redact_event(
                event,
                root_player=root_player,
                observer=observer,
            )
        )
        is not None
    )
    links = parsed.definition_links
    marker = _redaction_marker(observer)
    marker["redacted_observer_view"]["source_sha256"] = _source_fingerprint(
        parsed
    )
    return ParsedObservation(
        snapshot=snapshot,
        prompt=None,
        events=events,
        search_begin_input=None,
        definition_links=ObservationLinks(
            catalog_fingerprint=links.catalog_fingerprint,
            link_fingerprint=None,
            definition_fingerprint=links.definition_fingerprint,
            prompt_context=None,
            prompt_effect=None,
            options=(),
            events=(),
        ),
        raw=marker,
        derived_facts=(),
        issues=tuple(_redact_issue(issue) for issue in parsed.issues),
    )


def _projection_surface_marker() -> Mapping[str, object]:
    return _PROJECTION_SURFACE_MARKER


def _sanitize_card(card: CardInstance | None) -> CardInstance | None:
    if card is None:
        return None
    return replace(card, raw=_projection_surface_marker())


def _sanitize_pokemon(
    pokemon: PokemonInPlay | None,
) -> PokemonInPlay | None:
    if pokemon is None:
        return None
    return replace(
        pokemon,
        energy_cards=tuple(_sanitize_card(card) for card in pokemon.energy_cards),
        tools=tuple(_sanitize_card(card) for card in pokemon.tools),
        evolution_stack=tuple(
            _sanitize_card(card) for card in pokemon.evolution_stack
        ),
        raw=_projection_surface_marker(),
    )


def _sanitize_player(player: PlayerSnapshot) -> PlayerSnapshot:
    return replace(
        player,
        active_slots=tuple(
            _sanitize_pokemon(pokemon) for pokemon in player.active_slots
        ),
        bench=tuple(_sanitize_pokemon(pokemon) for pokemon in player.bench),
        hand=(
            None
            if player.hand is None
            else tuple(_sanitize_card(card) for card in player.hand)
        ),
        discard=tuple(_sanitize_card(card) for card in player.discard),
        prize=tuple(_sanitize_card(card) for card in player.prize),
        deck=(
            None
            if player.deck is None
            else tuple(_sanitize_card(card) for card in player.deck)
        ),
        raw=_projection_surface_marker(),
    )


def _sanitize_event(event: ObservedEvent) -> ObservedEvent:
    typed_payload = {
        field.name: _jsonable(getattr(event, field.name))
        for field in fields(event)
        # Sequence indices are observation-local bookkeeping.  The line-event
        # ledger may renumber the typed event later, so embedding the source
        # index here would create a stale second authority in ``raw``.
        if field.name not in {"raw", "issues", "sequence_index"}
    }
    raw = (
        {
            "root_successor_public_event": {
                "version": ROOT_SUCCESSOR_PROJECTION_VERSION,
                "event": typed_payload,
            }
        }
        if event.visibility == EventVisibility.VISIBLE
        else _projection_surface_marker()
    )
    issues = (
        tuple(
            replace(issue, raw_value=None)
            if issue.raw_value is not None
            else issue
            for issue in event.issues
        )
        if event.visibility == EventVisibility.VISIBLE
        else ()
    )
    return replace(
        event,
        raw=raw,
        issues=issues,
    )


def _hidden_issue_path(path: tuple[str | int, ...]) -> bool:
    if not path:
        return False
    if path[0] in {"select", "search_begin_input"}:
        return True
    if len(path) >= 2 and path[:2] == ("current", "looking"):
        return True
    return bool(
        len(path) >= 4
        and path[:2] == ("current", "players")
        and path[3] in {"hand", "deck", "prize"}
    )


def _public_event_issue(
    issue: ObservationIssue,
    events: tuple[ObservedEvent, ...],
) -> ObservationIssue | None:
    for event in events:
        if event.visibility != EventVisibility.VISIBLE:
            continue
        for event_issue in event.issues:
            if (
                event_issue.code != issue.code
                or event_issue.message != issue.message
                or event_issue.path != issue.path
            ):
                continue
            path = event_issue.path
            if len(path) >= 2 and path[0] == "logs":
                path = ("logs", event.sequence_index, *path[2:])
            return replace(_redact_issue(issue), path=path)
    return None


def _public_projection_issues(
    issues: tuple[ObservationIssue, ...],
    events: tuple[ObservedEvent, ...],
) -> tuple[ObservationIssue, ...]:
    kept: list[ObservationIssue] = []
    for issue in issues:
        if issue.layer in {"prompt", "link"} or _hidden_issue_path(issue.path):
            continue
        if issue.layer == "event":
            public_issue = _public_event_issue(issue, events)
            if public_issue is None:
                continue
            kept.append(public_issue)
        else:
            kept.append(_redact_issue(issue))
    return tuple(kept)


def _sanitize_snapshot(snapshot: GameSnapshot) -> GameSnapshot:
    players = tuple(_sanitize_player(player) for player in snapshot.players)
    return replace(
        snapshot,
        players=(players[0], players[1]),
        stadium=tuple(_sanitize_card(card) for card in snapshot.stadium),
        looking=(
            None
            if snapshot.looking is None
            else tuple(_sanitize_card(card) for card in snapshot.looking)
        ),
        raw=_projection_surface_marker(),
        issues=tuple(
            _redact_snapshot_issue(issue)
            for issue in snapshot.issues
            if not _hidden_issue_path(issue.path)
        ),
    )


def _known_serials(cards: tuple[CardInstance | None, ...] | None) -> set[int]:
    return {
        card.serial
        for card in (cards or ())
        if card is not None and card.serial is not None
    }


def _pokemon_public_serials(pokemon: PokemonInPlay | None) -> set[int]:
    if pokemon is None:
        return set()
    serials = {pokemon.serial} if pokemon.serial is not None else set()
    for cards in (
        pokemon.energy_cards,
        pokemon.tools,
        pokemon.evolution_stack,
    ):
        serials.update(_known_serials(cards))
    return serials


def _public_serials(snapshot: GameSnapshot) -> set[int]:
    serials = _known_serials(snapshot.stadium)
    for player in snapshot.players:
        serials.update(_known_serials(player.discard))
        for pokemon in (*player.active_slots, *player.bench):
            serials.update(_pokemon_public_serials(pokemon))
    return serials


def _event_player(event: ObservedEvent) -> int | None:
    player = getattr(event, "player_index", None)
    if player not in (0, 1):
        return None
    return int(player)


def _invalidated_root_zones(
    events: tuple[ObservedEvent, ...],
    *,
    root_player: PlayerIndex,
) -> set[Zone]:
    """Return root hidden zones whose cached identities may have changed."""

    invalidated: set[Zone] = set()
    root = int(root_player)
    for event in events:
        if isinstance(event, UnknownEvent):
            invalidated.update(_ROOT_STABLE_ZONES)
            continue
        if isinstance(event, (DrawEvent, DrawRedactedEvent)):
            player = _event_player(event)
            if player is None or player == root:
                invalidated.update((Zone.HAND, Zone.DECK))
            continue
        if isinstance(event, ShuffleEvent):
            player = _event_player(event)
            if player is None or player == root:
                invalidated.add(Zone.DECK)
            continue
        if isinstance(event, (MoveCardEvent, MoveCardRedactedEvent)):
            # CABT identifies the owner whose zone is changed.  Projection
            # nevertheless invalidates every hidden endpoint here: redacted
            # handoffs can omit the card owner/reference needed to prove that
            # a cached root identity stayed put.  This is conservative, not an
            # attribution claim.
            for area in (event.from_area, event.to_area):
                zone = Zone.from_area(area)
                if zone in _ROOT_STABLE_ZONES:
                    invalidated.add(zone)
                elif zone in {Zone.LOOKING, Zone.UNKNOWN}:
                    invalidated.update(_ROOT_STABLE_ZONES)
            continue
        if isinstance(event, (PlayEvent, AttachEvent, EvolveEvent, DevolveEvent)):
            player = _event_player(event)
            if player is None or player == root:
                invalidated.add(Zone.HAND)
    return invalidated


def _counts_compatible(
    before: int | None,
    after: int | None,
) -> bool:
    return before is not None and after is not None and before == after


def _restore_stable_root_zones(
    *,
    trusted_root: PlayerSnapshot,
    successor_root: PlayerSnapshot,
    successor_snapshot: GameSnapshot,
    events: tuple[ObservedEvent, ...],
    root_player: PlayerIndex,
) -> tuple[PlayerSnapshot, tuple[str, ...]]:
    invalidated = _invalidated_root_zones(events, root_player=root_player)
    public_serials = _public_serials(successor_snapshot)

    hand_serials = _known_serials(trusted_root.hand)
    hand_stable = (
        trusted_root.hand is not None
        and _counts_compatible(
            trusted_root.hand_count,
            successor_root.hand_count,
        )
        and len(trusted_root.hand) == trusted_root.hand_count
        and Zone.HAND not in invalidated
        and hand_serials.isdisjoint(public_serials)
    )
    deck_serials = _known_serials(trusted_root.deck)
    deck_stable = (
        trusted_root.deck is not None
        and _counts_compatible(
            trusted_root.deck_count,
            successor_root.deck_count,
        )
        and Zone.DECK not in invalidated
        and deck_serials.isdisjoint(public_serials)
    )
    prize_serials = _known_serials(trusted_root.prize)
    prize_stable = (
        _counts_compatible(
            trusted_root.prizes_left,
            successor_root.prizes_left,
        )
        and len(trusted_root.prize) == trusted_root.prizes_left
        and len(successor_root.prize) == successor_root.prizes_left
        and Zone.PRIZE not in invalidated
        and prize_serials.isdisjoint(public_serials)
    )
    dropped_zones = tuple(
        zone.value
        for zone, had_identity, stable in (
            (Zone.HAND, trusted_root.hand is not None, hand_stable),
            (Zone.DECK, trusted_root.deck is not None, deck_stable),
            (
                Zone.PRIZE,
                any(card is not None for card in trusted_root.prize),
                prize_stable,
            ),
        )
        if had_identity and not stable
    )
    return (
        replace(
            successor_root,
            hand=(
                tuple(_sanitize_card(card) for card in trusted_root.hand)
                if hand_stable and trusted_root.hand is not None
                else None
            ),
            deck=(
                tuple(_sanitize_card(card) for card in trusted_root.deck)
                if deck_stable and trusted_root.deck is not None
                else None
            ),
            prize=(
                tuple(_sanitize_card(card) for card in trusted_root.prize)
                if prize_stable
                else tuple(None for _ in successor_root.prize)
            ),
        ),
        dropped_zones,
    )


def _card_payload(card: CardInstance | None) -> object:
    if card is None:
        return None
    return {
        "card_id": card.card_id,
        "serial": card.serial,
        "player_index": card.player_index,
        "zone": card.zone,
        "zone_index": card.zone_index,
        "attached_to": card.attached_to,
        "host_zone": card.host_zone,
        "host_index": card.host_index,
    }


def _pokemon_payload(pokemon: PokemonInPlay | None) -> object:
    if pokemon is None:
        return None
    return {
        "card_id": pokemon.card_id,
        "name": pokemon.name,
        "hp": pokemon.hp,
        "max_hp": pokemon.max_hp,
        "energies": pokemon.energies,
        "zone": pokemon.zone,
        "index": pokemon.index,
        "serial": pokemon.serial,
        "player_index": pokemon.player_index,
        "appeared_this_turn": pokemon.appeared_this_turn,
        "energy_cards": tuple(
            _card_payload(card) for card in pokemon.energy_cards
        ),
        "tools": tuple(_card_payload(card) for card in pokemon.tools),
        "evolution_stack": tuple(
            _card_payload(card) for card in pokemon.evolution_stack
        ),
        "special_conditions": pokemon.special_conditions,
    }


def _public_snapshot_payload(snapshot: GameSnapshot) -> object:
    return {
        "turn": snapshot.turn,
        "decision_player_index": snapshot.decision_player_index,
        "first_player_index": snapshot.first_player_index,
        "turn_player_index": snapshot.turn_player_index,
        "turn_player_source": snapshot.turn_player_source,
        "turn_usage": snapshot.turn_usage,
        "result": snapshot.result,
        "stadium": tuple(_card_payload(card) for card in snapshot.stadium),
        "looking_count": (
            None if snapshot.looking is None else len(snapshot.looking)
        ),
        "players": tuple(
            {
                "index": player.index,
                "active_slots": tuple(
                    _pokemon_payload(pokemon)
                    for pokemon in player.active_slots
                ),
                "bench": tuple(
                    _pokemon_payload(pokemon) for pokemon in player.bench
                ),
                "bench_max": player.bench_max,
                "hand_count": player.hand_count,
                "deck_count": player.deck_count,
                "prizes_left": player.prizes_left,
                "discard": tuple(
                    _card_payload(card) for card in player.discard
                ),
            }
            for player in snapshot.players
        ),
    }


def _event_payload(event: ObservedEvent) -> object:
    return {
        field.name: _jsonable(getattr(event, field.name))
        for field in fields(event)
        if field.name not in {"raw", "issues"}
    }


def _canonical_sha256(payload: object) -> str:
    return hashlib.sha256(
        json.dumps(
            _jsonable(payload),
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()


def _normalize_boundary(boundary: object) -> str:
    if isinstance(boundary, Enum):
        boundary = boundary.value
    if isinstance(boundary, bool) or not isinstance(boundary, (str, int)):
        raise RootSuccessorProjectionError(
            "invalid_boundary",
            "boundary must be a string, integer, or enum value",
        )
    normalized = str(boundary)
    if not normalized:
        raise RootSuccessorProjectionError(
            "invalid_boundary",
            "boundary must not be empty",
        )
    return normalized


def project_successor_for_root(
    trusted_root_view: ParsedObservation,
    actor_successor: ParsedObservation,
    *,
    root_player: PlayerIndex,
    root_observation_fingerprint: str,
    candidate_id: str,
    boundary: object,
    depth: int,
) -> ParsedObservation:
    """Project an actor-view successor into a conservative root-safe view.

    CABT remains the sole transition authority.  This function changes only
    what the heuristic layer is allowed to observe: public successor state is
    retained, opponent private identity is removed, and root hidden identity
    is carried forward only when counts, events, and public serials prove that
    the corresponding cached zone did not change.
    """

    if isinstance(root_player, bool) or root_player not in (0, 1):
        raise RootSuccessorProjectionError(
            "invalid_root_player",
            "root_player must be player 0 or player 1",
        )
    root = PlayerIndex(int(root_player))
    actor = PlayerIndex(1 - int(root))
    if trusted_root_view.snapshot is None:
        raise RootSuccessorProjectionError(
            "missing_trusted_root_snapshot",
            "trusted root observation has no parsed snapshot",
        )
    if actor_successor.snapshot is None:
        raise RootSuccessorProjectionError(
            "missing_actor_successor_snapshot",
            "actor successor has no parsed snapshot",
        )
    if trusted_root_view.snapshot.view_player_index != root:
        raise RootSuccessorProjectionError(
            "trusted_root_orientation_mismatch",
            "trusted observation is not viewed by root_player",
        )
    if actor_successor.snapshot.view_player_index != actor:
        raise RootSuccessorProjectionError(
            "actor_successor_orientation_mismatch",
            "successor is not viewed by the non-root actor",
        )
    if not isinstance(root_observation_fingerprint, str) or not (
        root_observation_fingerprint.strip()
    ):
        raise RootSuccessorProjectionError(
            "invalid_root_fingerprint",
            "root_observation_fingerprint must be a non-empty string",
        )
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise RootSuccessorProjectionError(
            "invalid_candidate_id",
            "candidate_id must be a non-empty string",
        )
    candidate = candidate_id
    if isinstance(depth, bool) or not isinstance(depth, int) or depth < 0:
        raise RootSuccessorProjectionError(
            "invalid_depth",
            "depth must be a non-negative integer",
        )

    # Reuse the existing observer redaction with the actor as its private root;
    # the resulting observer is exactly the search root.
    redacted = redact_observation_for_opponent(
        actor_successor,
        root_player=actor,
    )
    if redacted.snapshot is None:  # Defensive: validated above, kept typed.
        raise RootSuccessorProjectionError(
            "redaction_lost_snapshot",
            "actor successor redaction unexpectedly removed its snapshot",
        )
    public_issues = _public_projection_issues(
        redacted.issues,
        redacted.events,
    )
    public_errors = tuple(
        issue
        for issue in public_issues
        if issue.severity == ObservationIssueSeverity.ERROR
    )
    if public_errors:
        codes = ",".join(sorted({issue.code for issue in public_errors}))
        raise RootSuccessorProjectionError(
            "unsafe_public_successor_issue",
            f"actor successor has public structural error(s): {codes}",
        )
    snapshot = _sanitize_snapshot(redacted.snapshot)
    trusted_player = trusted_root_view.snapshot.player(root)
    successor_player = snapshot.player(root)
    restored_root, dropped_zones = _restore_stable_root_zones(
        trusted_root=trusted_player,
        successor_root=successor_player,
        successor_snapshot=snapshot,
        events=actor_successor.events,
        root_player=root,
    )
    players = list(snapshot.players)
    players[int(root)] = restored_root
    snapshot = replace(
        snapshot,
        players=(players[0], players[1]),
        view_player_index=root,
        raw=_projection_surface_marker(),
    )
    events = tuple(_sanitize_event(event) for event in redacted.events)
    public_sha256 = _canonical_sha256(_public_snapshot_payload(snapshot))
    event_sha256 = _canonical_sha256(
        tuple(_event_payload(event) for event in events)
    )
    marker_payload = {
        "version": ROOT_SUCCESSOR_PROJECTION_VERSION,
        "root_player": int(root),
        "root_observation_fingerprint": root_observation_fingerprint,
        "candidate_id": candidate,
        "boundary": _normalize_boundary(boundary),
        "depth": depth,
        "dropped_zones": dropped_zones,
        "public_sha256": public_sha256,
        "event_sha256": event_sha256,
    }
    marker = {
        "root_successor_projection": {
            **marker_payload,
            "projection_sha256": _canonical_sha256(marker_payload),
        }
    }
    links = redacted.definition_links
    projection_issues = tuple(
        ObservationIssue(
            layer="projection",
            code="root_hidden_zone_identity_dropped",
            message=(
                f"root {zone} identity could not be carried into the "
                "successor safely"
            ),
            path=("current", "players", int(root), zone),
            severity=ObservationIssueSeverity.WARNING,
        )
        for zone in dropped_zones
    )
    return ParsedObservation(
        snapshot=snapshot,
        prompt=None,
        events=events,
        search_begin_input=None,
        definition_links=ObservationLinks(
            catalog_fingerprint=links.catalog_fingerprint,
            link_fingerprint=None,
            definition_fingerprint=links.definition_fingerprint,
            prompt_context=None,
            prompt_effect=None,
            options=(),
            events=(),
        ),
        raw=marker,
        derived_facts=(),
        issues=(*public_issues, *projection_issues),
    )


__all__ = [
    "OBSERVER_REDACTION_VERSION",
    "ROOT_SUCCESSOR_PROJECTION_VERSION",
    "RootSuccessorProjectionError",
    "project_successor_for_root",
    "redact_observation_for_opponent",
]
