"""Convert CABT observations into structured game snapshots."""

from __future__ import annotations

from typing import Any, Mapping

from .models import (
    CardDefinition,
    CardInstance,
    GameSnapshot,
    PlayerSnapshot,
    PokemonInPlay,
    StatusCondition,
    TurnUsageSnapshot,
    Zone,
)


AREA_HAND = 2
AREA_ACTIVE = 4
AREA_BENCH = 5


def _card_instance_from_raw(raw: Any, zone: Zone) -> CardInstance | None:
    if not isinstance(raw, Mapping):
        return None
    card_id = raw.get("id")
    if card_id is None:
        return None
    return CardInstance(
        card_id=int(card_id),
        serial=int(raw["serial"]) if raw.get("serial") is not None else None,
        player_index=int(raw["playerIndex"]) if raw.get("playerIndex") is not None else None,
        zone=zone,
        raw=dict(raw),
    )


def _card_instances(raw_cards: Any, zone: Zone) -> tuple[CardInstance, ...]:
    return tuple(
        card
        for raw in (raw_cards or ())
        if (card := _card_instance_from_raw(raw, zone)) is not None
    )


def _card_name(card_id: int, raw: Mapping[str, Any], cards: Mapping[int, CardDefinition] | None) -> str:
    if cards and card_id in cards:
        return cards[card_id].name
    return str(raw.get("name") or f"card #{card_id}")


def _pokemon_from_raw(
    raw: Any,
    zone: Zone,
    index: int,
    cards: Mapping[int, CardDefinition] | None,
) -> PokemonInPlay | None:
    if not isinstance(raw, Mapping):
        return None
    card_id = raw.get("id")
    if card_id is None:
        return None
    card_id = int(card_id)
    return PokemonInPlay(
        card_id=card_id,
        name=_card_name(card_id, raw, cards),
        hp=int(raw.get("hp") or 0),
        max_hp=int(raw.get("maxHp") or raw.get("hp") or 0),
        energies=tuple(int(e) for e in (raw.get("energies") or ())),
        zone=zone,
        index=index,
        serial=int(raw["serial"]) if raw.get("serial") is not None else None,
        player_index=int(raw["playerIndex"]) if raw.get("playerIndex") is not None else None,
        appeared_this_turn=bool(raw.get("appearThisTurn")),
        energy_cards=_card_instances(raw.get("energyCards"), zone),
        tools=_card_instances(raw.get("tools"), zone),
        evolution_stack=_card_instances(raw.get("preEvolution"), zone),
        raw=dict(raw),
    )


def _statuses(raw: Mapping[str, Any]) -> frozenset[StatusCondition]:
    found: set[StatusCondition] = set()
    if raw.get("asleep"):
        found.add(StatusCondition.ASLEEP)
    if raw.get("burned"):
        found.add(StatusCondition.BURNED)
    if raw.get("confused"):
        found.add(StatusCondition.CONFUSED)
    if raw.get("paralyzed"):
        found.add(StatusCondition.PARALYZED)
    if raw.get("poisoned"):
        found.add(StatusCondition.POISONED)
    return frozenset(found)


def _player_snapshot(
    raw: Mapping[str, Any],
    index: int,
    visible_hand: bool,
    cards: Mapping[int, CardDefinition] | None,
) -> PlayerSnapshot:
    active_cards = raw.get("active") or ()
    active = _pokemon_from_raw(active_cards[0] if active_cards else None, Zone.ACTIVE, 0, cards)
    bench_cards = tuple(
        pokemon
        for i, card in enumerate(raw.get("bench") or ())
        if (pokemon := _pokemon_from_raw(card, Zone.BENCH, i, cards)) is not None
    )
    prize_cards = _card_instances(raw.get("prize"), Zone.PRIZE)
    hand_cards = _card_instances(raw.get("hand"), Zone.HAND)
    hand_count = raw.get("handCount")

    return PlayerSnapshot(
        index=index,
        active=active,
        bench=bench_cards,
        bench_max=int(raw.get("benchMax") or 5),
        hand_cards=hand_cards,
        hand_count=int(hand_count) if hand_count is not None else len(hand_cards),
        hand_visible=visible_hand,
        deck_count=int(raw.get("deckCount") or 0),
        prizes_left=len(raw.get("prize") or ()),
        discard=_card_instances(raw.get("discard"), Zone.DISCARD),
        prize_cards=prize_cards,
        statuses=_statuses(raw),
        raw=dict(raw),
    )


def _turn_usage(current: Mapping[str, Any]) -> TurnUsageSnapshot:
    return TurnUsageSnapshot(
        first_player=int(current["firstPlayer"]) if current.get("firstPlayer") is not None else None,
        supporter_played=bool(current.get("supporterPlayed")),
        stadium_played=bool(current.get("stadiumPlayed")),
        energy_attached=bool(current.get("energyAttached")),
        retreated=bool(current.get("retreated")),
        turn_action_count=int(current.get("turnActionCount") or 0),
    )


def _active_player(current: Mapping[str, Any], perspective_player: int) -> int:
    for key in (
        "activePlayer",
        "activePlayerIndex",
        "currentPlayer",
        "currentPlayerIndex",
        "turnPlayer",
        "turnPlayerIndex",
    ):
        if current.get(key) is not None:
            return int(current[key])

    first_player = current.get("firstPlayer")
    turn = current.get("turn")
    if first_player is not None and turn is not None:
        return (int(first_player) + int(turn)) % 2

    return perspective_player


def parse_snapshot(
    obs: Mapping[str, Any],
    cards: Mapping[int, CardDefinition] | None = None,
) -> GameSnapshot | None:
    current = obs.get("current")
    if not isinstance(current, Mapping):
        return None

    players = current.get("players") or ()
    if len(players) < 2:
        return None

    player_index = int(current.get("yourIndex") or 0)
    opponent_index = 1 - player_index
    us = _player_snapshot(players[player_index], player_index, True, cards)
    opponent = _player_snapshot(players[opponent_index], opponent_index, False, cards)
    return GameSnapshot(
        active_player=_active_player(current, player_index),
        turn=int(current.get("turn") or 0),
        us=us,
        opponent=opponent,
        raw=dict(current),
        turn_usage=_turn_usage(current),
        stadium=_card_instances(current.get("stadium"), Zone.UNKNOWN),
        looking=current.get("looking"),
        result=int(current["result"]) if current.get("result") is not None else None,
    )


def card_from_hand(snapshot: GameSnapshot, hand_index: int) -> dict[str, Any] | None:
    if hand_index < 0 or hand_index >= len(snapshot.us.hand_cards):
        return None
    return dict(snapshot.us.hand_cards[hand_index].raw)


def target_from_option(snapshot: GameSnapshot, option: dict[str, Any]) -> PokemonInPlay | None:
    area = option.get("inPlayArea", option.get("area"))
    index = int(option.get("inPlayIndex", option.get("index")) or 0)
    player_index = int(option.get("playerIndex", snapshot.us.index))
    if player_index != snapshot.us.index:
        player = snapshot.opponent
    else:
        player = snapshot.us

    if area == AREA_ACTIVE:
        return player.active
    if area == AREA_BENCH and 0 <= index < len(player.bench):
        return player.bench[index]
    return None
