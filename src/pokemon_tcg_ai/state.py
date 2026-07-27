"""Lossless conversion of CABT ``current`` payloads into runtime snapshots."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from .cabt_protocol import AreaType, GameResult, decode_wire_enum
from .models import (
    BadStatus,
    CardDefinition,
    CardInstance,
    CardReference,
    decode_dense_energy,
    decode_player_index,
    GameSnapshot,
    PlayerIndex,
    PlayerSnapshot,
    PokemonInPlay,
    SnapshotIssue,
    SpecialConditions,
    TurnPlayerSource,
    TurnUsageSnapshot,
    WirePlayerIndex,
    Zone,
)


IssuePath = tuple[str | int, ...]


def _issue(
    issues: list[SnapshotIssue],
    *,
    code: str,
    message: str,
    path: IssuePath,
    raw_value: Any = None,
) -> None:
    issues.append(
        SnapshotIssue(
            code=code,
            message=message,
            path=path,
            raw_value=raw_value,
        )
    )


def _read_int(
    raw: Mapping[str, Any],
    key: str,
    issues: list[SnapshotIssue],
    path: IssuePath,
    *,
    required: bool = True,
) -> int | None:
    if key not in raw:
        if required:
            _issue(
                issues,
                code="missing_required_field",
                message=f"CABT field {key!r} is required",
                path=(*path, key),
            )
        return None
    value = raw[key]
    if value is None and not required:
        return None
    if isinstance(value, bool) or not isinstance(value, int):
        _issue(
            issues,
            code="invalid_integer_field",
            message=f"CABT field {key!r} must be an integer",
            path=(*path, key),
            raw_value=value,
        )
        return None
    return value


def _read_bool(
    raw: Mapping[str, Any],
    key: str,
    issues: list[SnapshotIssue],
    path: IssuePath,
) -> bool | None:
    value = raw.get(key)
    if not isinstance(value, bool):
        _issue(
            issues,
            code="invalid_boolean_field",
            message=f"CABT field {key!r} must be a boolean",
            path=(*path, key),
            raw_value=value,
        )
        return None
    return value


def _read_player_index(
    raw: Mapping[str, Any],
    key: str,
    issues: list[SnapshotIssue],
    path: IssuePath,
    *,
    required: bool = True,
    allow_unset: bool = False,
) -> WirePlayerIndex | None:
    value = _read_int(
        raw,
        key,
        issues,
        path,
        required=required,
    )
    if value is None:
        return None
    if allow_unset and value == -1:
        return None
    decoded = decode_player_index(value)
    if not isinstance(decoded, PlayerIndex):
        _issue(
            issues,
            code="unknown_player_index",
            message=f"unknown CABT player index {value}",
            path=(*path, key),
            raw_value=value,
        )
    return decoded


def _as_sequence(
    value: Any,
    issues: list[SnapshotIssue],
    path: IssuePath,
    *,
    nullable: bool = False,
) -> Sequence[Any] | None:
    if value is None and nullable:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _issue(
            issues,
            code="invalid_array_field",
            message="CABT field must be an array" + (" or null" if nullable else ""),
            path=path,
            raw_value=value,
        )
        return None if nullable else ()
    return value


def _card_instance_from_raw(
    raw: Any,
    zone: Zone,
    zone_index: int,
    issues: list[SnapshotIssue],
    path: IssuePath,
    *,
    attached_to: CardReference | None = None,
    host_zone: Zone | None = None,
    host_index: int | None = None,
) -> CardInstance | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        _issue(
            issues,
            code="invalid_card_shape",
            message="CABT card must be an object or a hidden null slot",
            path=path,
            raw_value=raw,
        )
        return None

    card_id = _read_int(raw, "id", issues, path)
    serial = _read_int(raw, "serial", issues, path)
    player_index = _read_player_index(
        raw,
        "playerIndex",
        issues,
        path,
    )
    if card_id is None:
        return None
    return CardInstance(
        card_id=card_id,
        serial=serial,
        player_index=player_index,
        zone=zone,
        zone_index=zone_index,
        attached_to=attached_to,
        host_zone=host_zone,
        host_index=host_index,
        raw=dict(raw),
    )


def _card_slots(
    raw_cards: Any,
    zone: Zone,
    issues: list[SnapshotIssue],
    path: IssuePath,
    *,
    nullable: bool = False,
    attached_to: CardReference | None = None,
    host_zone: Zone | None = None,
    host_index: int | None = None,
) -> tuple[CardInstance | None, ...] | None:
    values = _as_sequence(raw_cards, issues, path, nullable=nullable)
    if values is None:
        return None
    return tuple(
        _card_instance_from_raw(
            item,
            zone,
            index,
            issues,
            (*path, index),
            attached_to=attached_to,
            host_zone=host_zone,
            host_index=host_index,
        )
        for index, item in enumerate(values)
    )


def _attachment_slots(
    raw_cards: Any,
    zone: Zone,
    issues: list[SnapshotIssue],
    path: IssuePath,
    *,
    attached_to: CardReference,
    host_zone: Zone,
    host_index: int,
) -> tuple[CardInstance | None, ...]:
    slots = _card_slots(
        raw_cards,
        zone,
        issues,
        path,
        attached_to=attached_to,
        host_zone=host_zone,
        host_index=host_index,
    )
    return slots or ()


def _card_name(
    card_id: int,
    raw: Mapping[str, Any],
    cards: Mapping[int, CardDefinition] | None,
) -> str:
    if cards and card_id in cards:
        return cards[card_id].name
    return str(raw.get("name") or f"card #{card_id}")


def _pokemon_from_raw(
    raw: Any,
    zone: Zone,
    index: int,
    cards: Mapping[int, CardDefinition] | None,
    issues: list[SnapshotIssue],
    path: IssuePath,
) -> PokemonInPlay | None:
    if raw is None:
        return None
    if not isinstance(raw, Mapping):
        _issue(
            issues,
            code="invalid_pokemon_shape",
            message="CABT Pokémon must be an object or a hidden null slot",
            path=path,
            raw_value=raw,
        )
        return None

    card_id = _read_int(raw, "id", issues, path)
    serial = _read_int(raw, "serial", issues, path)
    player_index = _read_player_index(
        raw,
        "playerIndex",
        issues,
        path,
    )
    hp = _read_int(raw, "hp", issues, path)
    max_hp = _read_int(raw, "maxHp", issues, path)
    if card_id is None:
        return None

    host = CardReference(
        card_id=card_id,
        serial=serial,
        player_index=player_index,
    )
    raw_energies = _as_sequence(
        raw.get("energies"),
        issues,
        (*path, "energies"),
    )
    energies = []
    for energy_index, value in enumerate(raw_energies or ()):
        if isinstance(value, bool) or not isinstance(value, int):
            _issue(
                issues,
                code="invalid_energy_unit",
                message="effective CABT energy units must be integer indices",
                path=(*path, "energies", energy_index),
                raw_value=value,
            )
        else:
            energies.append(decode_dense_energy(value))

    appeared = raw.get("appearThisTurn")
    if not isinstance(appeared, bool):
        _issue(
            issues,
            code="invalid_boolean_field",
            message="CABT field 'appearThisTurn' must be a boolean",
            path=(*path, "appearThisTurn"),
            raw_value=appeared,
        )
        appeared = None

    return PokemonInPlay(
        card_id=card_id,
        name=_card_name(card_id, raw, cards),
        hp=hp,
        max_hp=max_hp,
        energies=tuple(energies),
        zone=zone,
        index=index,
        serial=serial,
        player_index=player_index,
        appeared_this_turn=appeared,
        energy_cards=_attachment_slots(
            raw.get("energyCards"),
            Zone.ENERGY,
            issues,
            (*path, "energyCards"),
            attached_to=host,
            host_zone=zone,
            host_index=index,
        ),
        tools=_attachment_slots(
            raw.get("tools"),
            Zone.TOOL,
            issues,
            (*path, "tools"),
            attached_to=host,
            host_zone=zone,
            host_index=index,
        ),
        evolution_stack=_attachment_slots(
            raw.get("preEvolution"),
            Zone.PRE_EVOLUTION,
            issues,
            (*path, "preEvolution"),
            attached_to=host,
            host_zone=zone,
            host_index=index,
        ),
        raw=dict(raw),
    )


def _pokemon_slots(
    raw_pokemon: Any,
    zone: Zone,
    cards: Mapping[int, CardDefinition] | None,
    issues: list[SnapshotIssue],
    path: IssuePath,
) -> tuple[PokemonInPlay | None, ...]:
    values = _as_sequence(raw_pokemon, issues, path)
    return tuple(
        _pokemon_from_raw(
            item,
            zone,
            index,
            cards,
            issues,
            (*path, index),
        )
        for index, item in enumerate(values or ())
    )


def _special_conditions(
    raw: Mapping[str, Any],
    issues: list[SnapshotIssue],
    path: IssuePath,
) -> SpecialConditions:
    bad_status_values = tuple(
        (
            condition,
            _read_bool(raw, field, issues, path),
        )
        for field, condition in (
            ("asleep", BadStatus.ASLEEP),
            ("paralyzed", BadStatus.PARALYZED),
            ("confused", BadStatus.CONFUSED),
        )
    )
    bad_statuses = tuple(
        condition
        for condition, enabled in bad_status_values
        if enabled is True
    )
    if len(bad_statuses) > 1:
        _issue(
            issues,
            code="conflicting_special_conditions",
            message="asleep, confused, and paralyzed are mutually exclusive",
            path=path,
            raw_value=sorted(condition.value for condition in bad_statuses),
        )
    return SpecialConditions(
        # Keep one deterministic value while retaining an invariant diagnostic.
        bad_status=bad_statuses[0] if bad_statuses else None,
        bad_status_known=all(
            enabled is not None for _, enabled in bad_status_values
        ),
        poisoned=_read_bool(raw, "poisoned", issues, path),
        burned=_read_bool(raw, "burned", issues, path),
    )


def _player_snapshot(
    raw: Any,
    index: int,
    cards: Mapping[int, CardDefinition] | None,
    issues: list[SnapshotIssue],
) -> PlayerSnapshot:
    path: IssuePath = ("current", "players", index)
    if not isinstance(raw, Mapping):
        _issue(
            issues,
            code="invalid_player_shape",
            message="CABT player state must be an object",
            path=path,
            raw_value=raw,
        )
        raw = {}

    special_conditions = _special_conditions(raw, issues, path)
    active_slots = _pokemon_slots(
        raw.get("active"),
        Zone.ACTIVE,
        cards,
        issues,
        (*path, "active"),
    )
    if len(active_slots) > 1:
        _issue(
            issues,
            code="invalid_active_slot_count",
            message="CABT Active array must contain zero or one slot",
            path=(*path, "active"),
            raw_value=len(active_slots),
        )
    if active_slots and active_slots[0] is not None:
        active_slots = (
            replace(
                active_slots[0],
                special_conditions=special_conditions,
            ),
            *active_slots[1:],
        )

    bench = _pokemon_slots(
        raw.get("bench"),
        Zone.BENCH,
        cards,
        issues,
        (*path, "bench"),
    )
    hand = _card_slots(
        raw.get("hand"),
        Zone.HAND,
        issues,
        (*path, "hand"),
        nullable=True,
    )
    raw_prize = raw.get("prize")
    prize = _card_slots(
        raw_prize,
        Zone.PRIZE,
        issues,
        (*path, "prize"),
    )
    discard = _card_slots(
        raw.get("discard"),
        Zone.DISCARD,
        issues,
        (*path, "discard"),
    )
    deck = _card_slots(
        raw.get("deck"),
        Zone.DECK,
        issues,
        (*path, "deck"),
        nullable=True,
    )

    bench_max = _read_int(raw, "benchMax", issues, path)
    hand_count = _read_int(raw, "handCount", issues, path)
    deck_count = _read_int(raw, "deckCount", issues, path)
    return PlayerSnapshot(
        index=PlayerIndex(index),
        active_slots=active_slots,
        bench=bench,
        bench_max=bench_max,
        hand=hand,
        hand_count=hand_count,
        deck_count=deck_count,
        prizes_left=(
            len(prize or ())
            if isinstance(raw_prize, Sequence)
            and not isinstance(raw_prize, (str, bytes))
            else None
        ),
        discard=discard or (),
        prize=prize or (),
        deck=deck,
        active_special_conditions=special_conditions,
        raw=dict(raw),
    )


def _turn_usage(
    current: Mapping[str, Any],
    issues: list[SnapshotIssue],
) -> TurnUsageSnapshot:
    path: IssuePath = ("current",)
    first_player = _read_player_index(
        current,
        "firstPlayer",
        issues,
        path,
        allow_unset=True,
    )
    return TurnUsageSnapshot(
        first_player=(
            first_player if isinstance(first_player, PlayerIndex) else None
        ),
        supporter_played=_read_bool(current, "supporterPlayed", issues, path),
        stadium_played=_read_bool(current, "stadiumPlayed", issues, path),
        energy_attached=_read_bool(current, "energyAttached", issues, path),
        retreated=_read_bool(current, "retreated", issues, path),
        turn_action_count=_read_int(
            current,
            "turnActionCount",
            issues,
            path,
        ),
    )


def _turn_player(
    *,
    turn: int | None,
    first_player: PlayerIndex | None,
    override: int | None,
    override_path: IssuePath,
    issues: list[SnapshotIssue],
) -> tuple[PlayerIndex | None, TurnPlayerSource]:
    if turn == 0:
        if override is not None:
            _issue(
                issues,
                code="turn_start_ignored_during_setup",
                message="TurnStart evidence is ignored while current.turn is setup",
                path=override_path,
                raw_value=override,
            )
        return None, TurnPlayerSource.SETUP

    formula_player = (
        turn_player_from_formula(turn, first_player)
        if turn is not None
        else None
    )
    if override is not None:
        if override in (0, 1):
            override_player = PlayerIndex(override)
            if (
                formula_player is not None
                and override_player != formula_player
            ):
                _issue(
                    issues,
                    code="turn_player_conflict",
                    message=(
                        "latest TurnStart log conflicts with "
                        "CABT turn/firstPlayer"
                    ),
                    path=override_path,
                    raw_value={
                        "turn_start": override_player,
                        "turn_formula": formula_player,
                    },
                )
            return override_player, TurnPlayerSource.TURN_START_LOG
        _issue(
            issues,
            code="invalid_turn_player_override",
            message="TurnStart player index must be 0 or 1",
            path=override_path,
            raw_value=override,
        )
    if formula_player is not None:
        return formula_player, TurnPlayerSource.TURN_FORMULA
    return None, TurnPlayerSource.UNKNOWN


def turn_player_from_formula(
    turn: int,
    first_player: PlayerIndex | None,
) -> PlayerIndex | None:
    """Derive the turn player from CABT's one-based turn counter."""

    if turn < 1 or first_player not in (0, 1):
        return None
    return PlayerIndex((int(first_player) + turn - 1) % 2)


def parse_snapshot(
    obs: Mapping[str, Any],
    cards: Mapping[int, CardDefinition] | None = None,
    *,
    turn_player_override: int | None = None,
    turn_player_override_path: IssuePath = ("logs",),
) -> GameSnapshot | None:
    """Parse ``obs['current']`` without collapsing hidden positional slots."""

    current = obs.get("current")
    if not isinstance(current, Mapping):
        return None

    raw_players = current.get("players")
    if (
        isinstance(raw_players, (str, bytes))
        or not isinstance(raw_players, Sequence)
        or len(raw_players) < 2
    ):
        return None

    issues: list[SnapshotIssue] = []
    if len(raw_players) != 2:
        _issue(
            issues,
            code="invalid_player_count",
            message="CABT current.players must contain exactly two players",
            path=("current", "players"),
            raw_value=len(raw_players),
        )
    players = (
        _player_snapshot(raw_players[0], 0, cards, issues),
        _player_snapshot(raw_players[1], 1, cards, issues),
    )

    path: IssuePath = ("current",)
    decision_player = _read_player_index(
        current,
        "yourIndex",
        issues,
        path,
    )
    if not isinstance(decision_player, PlayerIndex):
        _issue(
            issues,
            code="invalid_player_index",
            message="CABT yourIndex must be 0 or 1",
            path=("current", "yourIndex"),
            raw_value=decision_player,
        )
        decision_player = None

    turn = _read_int(current, "turn", issues, path)
    first_player = _read_player_index(
        current,
        "firstPlayer",
        issues,
        path,
        allow_unset=True,
    )
    first_player_index = (
        first_player if isinstance(first_player, PlayerIndex) else None
    )
    if first_player not in (-1, 0, 1, None):
        _issue(
            issues,
            code="invalid_first_player",
            message="CABT firstPlayer must be -1, 0, or 1",
            path=("current", "firstPlayer"),
            raw_value=first_player,
        )
    turn_player, turn_source = _turn_player(
        turn=turn,
        first_player=first_player_index,
        override=turn_player_override,
        override_path=turn_player_override_path,
        issues=issues,
    )

    raw_result = _read_int(current, "result", issues, path)
    result = decode_wire_enum(GameResult, raw_result)
    if raw_result is not None and not isinstance(result, GameResult):
        _issue(
            issues,
            code="unknown_game_result",
            message=f"unknown CABT game result value {raw_result}",
            path=("current", "result"),
            raw_value=raw_result,
        )

    stadium = _card_slots(
        current.get("stadium"),
        Zone.STADIUM,
        issues,
        ("current", "stadium"),
    )
    looking = _card_slots(
        current.get("looking"),
        Zone.LOOKING,
        issues,
        ("current", "looking"),
        nullable=True,
    )

    return GameSnapshot(
        turn=turn,
        players=players,
        decision_player_index=decision_player,
        view_player_index=decision_player,
        first_player_index=first_player_index,
        turn_player_index=turn_player,
        raw=dict(current),
        turn_usage=_turn_usage(current, issues),
        stadium=stadium or (),
        looking=looking,
        result=result,
        turn_player_source=turn_source,
        issues=tuple(issues),
    )
