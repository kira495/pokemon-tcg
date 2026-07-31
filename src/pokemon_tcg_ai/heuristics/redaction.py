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
from dataclasses import replace
from enum import Enum

from ..events import (
    DrawEvent,
    DrawRedactedEvent,
    EventVisibility,
    MoveCardEvent,
    MoveCardRedactedEvent,
    ObservedEvent,
    UnknownEvent,
)
from ..links import ObservationLinks
from ..models import (
    CardInstance,
    PlayerIndex,
    PlayerSnapshot,
    SnapshotIssue,
    Zone,
)
from ..observation import ObservationIssue, ParsedObservation


OBSERVER_REDACTION_VERSION = "observer-redaction.v1"

# Zones whose occupants stay hidden from the non-owning player.  LOOKING and
# UNKNOWN are treated as hidden because a card there is not provably public.
_HIDDEN_ZONES = frozenset(
    {Zone.HAND, Zone.DECK, Zone.PRIZE, Zone.LOOKING, Zone.UNKNOWN}
)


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
    public zone.  A draw is the acting player moving their own card into
    their own hand, so opponent-attributed draws are that observer's
    legitimate self-knowledge; root or unattributed draws are redacted.  A
    MoveCard event's ``player_index`` describes the acting player, never the
    moved card's owner (the parser always leaves the card reference's owner
    unset), so an opponent-attributed effect can carry a ROOT card into a
    hidden zone — every hidden-destination move is therefore redacted
    regardless of attribution.  Unparsed events carry arbitrary raw payloads
    and are dropped outright.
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


__all__ = [
    "OBSERVER_REDACTION_VERSION",
    "redact_observation_for_opponent",
]
