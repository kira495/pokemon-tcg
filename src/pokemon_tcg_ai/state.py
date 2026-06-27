"""Convert CABT observations into small, policy-friendly snapshots."""

from __future__ import annotations

from typing import Any

from .models import GameSnapshot, PlayerSnapshot, PokemonState


AREA_ACTIVE = 4
AREA_BENCH = 5


def _pokemon_from_raw(raw: dict[str, Any] | None, area: str, index: int) -> PokemonState | None:
    if not raw:
        return None
    card_id = raw.get("id")
    if card_id is None:
        return None
    return PokemonState(
        card_id=int(card_id),
        name=raw.get("name") or f"card #{card_id}",
        hp=int(raw.get("hp") or 0),
        max_hp=int(raw.get("maxHp") or raw.get("hp") or 0),
        energies=tuple(int(e) for e in (raw.get("energies") or [])),
        area=area,
        index=index,
    )


def _player_snapshot(raw: dict[str, Any], index: int) -> PlayerSnapshot:
    active_cards = raw.get("active") or []
    active = _pokemon_from_raw(active_cards[0] if active_cards else None, "active", 0)
    bench = tuple(
        p for i, card in enumerate(raw.get("bench") or [])
        if (p := _pokemon_from_raw(card, "bench", i)) is not None
    )
    return PlayerSnapshot(
        index=index,
        active=active,
        bench=bench,
        hand=tuple(raw.get("hand") or []),
        deck_count=int(raw.get("deckCount") or 0),
        prizes_left=len(raw.get("prize") or []),
        discard=tuple(raw.get("discard") or []),
    )


def parse_snapshot(obs: dict[str, Any]) -> GameSnapshot | None:
    current = obs.get("current")
    if not current:
        return None

    player_index = int(current.get("yourIndex") or 0)
    players = current.get("players") or []
    us = _player_snapshot(players[player_index], player_index)
    opponent_index = 1 - player_index
    opponent = _player_snapshot(players[opponent_index], opponent_index)
    return GameSnapshot(
        current_player=player_index,
        turn=int(current.get("turn") or 0),
        us=us,
        opponent=opponent,
        raw=current,
    )


def card_from_hand(snapshot: GameSnapshot, hand_index: int) -> dict[str, Any] | None:
    if hand_index < 0 or hand_index >= len(snapshot.us.hand):
        return None
    return snapshot.us.hand[hand_index]


def target_from_option(snapshot: GameSnapshot, option: dict[str, Any]) -> PokemonState | None:
    area = option.get("inPlayArea")
    index = int(option.get("inPlayIndex") or 0)
    if area == AREA_ACTIVE:
        return snapshot.us.active
    if area == AREA_BENCH and 0 <= index < len(snapshot.us.bench):
        return snapshot.us.bench[index]
    return None

