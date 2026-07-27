"""Typed, lossless parsing for all 24 CABT observation log events."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .cabt_protocol import (
    AreaType,
    AREA_INTERNAL_OR_UNOBSERVED,
    FinishReason,
    GameResult,
    LogType,
    decode_wire_enum,
    wire_value,
)
from .frozen_json import freeze_json
from .models import (
    CardReference,
    decode_player_index,
    PlayerIndex,
    StatusCondition,
    WirePlayerIndex,
)


IssuePath = tuple[str | int, ...]
WireLogType = LogType | int | None
WireAreaType = AreaType | int | None
WireGameResult = GameResult | int | None
WireFinishReason = FinishReason | int | None


class EvidenceKind(str, Enum):
    """Whether a fact came from CABT or was safely inferred."""

    OBSERVED = "observed"
    DERIVED = "derived"


class EventVisibility(str, Enum):
    VISIBLE = "visible"
    REDACTED = "redacted"
    UNKNOWN = "unknown"


@dataclass(frozen=True, kw_only=True)
class EventIssue:
    code: str
    message: str
    path: IssuePath
    raw_value: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_value", freeze_json(self.raw_value))


@dataclass(frozen=True, kw_only=True)
class RuntimeEvent:
    sequence_index: int
    log_type: WireLogType
    raw: Any
    issues: tuple[EventIssue, ...] = ()
    evidence: EvidenceKind = EvidenceKind.OBSERVED
    visibility: EventVisibility = EventVisibility.VISIBLE

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw", freeze_json(self.raw))

    @property
    def raw_type(self) -> int | None:
        return wire_value(self.log_type)


@dataclass(frozen=True, kw_only=True)
class ShuffleEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None


@dataclass(frozen=True, kw_only=True)
class HasBasicPokemonEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    has_basic_pokemon: bool | None


@dataclass(frozen=True, kw_only=True)
class TurnStartEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None


@dataclass(frozen=True, kw_only=True)
class TurnEndEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None


@dataclass(frozen=True, kw_only=True)
class DrawEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference


@dataclass(frozen=True, kw_only=True)
class DrawRedactedEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None


@dataclass(frozen=True, kw_only=True)
class MoveCardEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference
    from_area: WireAreaType
    to_area: WireAreaType


@dataclass(frozen=True, kw_only=True)
class MoveCardRedactedEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    from_area: WireAreaType
    to_area: WireAreaType


@dataclass(frozen=True, kw_only=True)
class SwitchEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    active_card: CardReference
    bench_card: CardReference


@dataclass(frozen=True, kw_only=True)
class ChangeEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    before: CardReference
    after: CardReference


@dataclass(frozen=True, kw_only=True)
class PlayEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference


@dataclass(frozen=True, kw_only=True)
class AttachEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference
    target: CardReference


@dataclass(frozen=True, kw_only=True)
class EvolveEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference
    target: CardReference


@dataclass(frozen=True, kw_only=True)
class DevolveEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference
    target: CardReference


@dataclass(frozen=True, kw_only=True)
class MoveAttachedEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference
    before: CardReference
    after: CardReference


@dataclass(frozen=True, kw_only=True)
class AttackEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference
    attack_id: int | None


@dataclass(frozen=True, kw_only=True)
class HpChangeEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference
    value: int | None
    put_damage_counter: bool | None


@dataclass(frozen=True, kw_only=True)
class SpecialConditionEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    card: CardReference
    is_recover: bool | None
    condition: StatusCondition


@dataclass(frozen=True, kw_only=True)
class PoisonedEvent(SpecialConditionEvent):
    pass


@dataclass(frozen=True, kw_only=True)
class BurnedEvent(SpecialConditionEvent):
    pass


@dataclass(frozen=True, kw_only=True)
class AsleepEvent(SpecialConditionEvent):
    pass


@dataclass(frozen=True, kw_only=True)
class ParalyzedEvent(SpecialConditionEvent):
    pass


@dataclass(frozen=True, kw_only=True)
class ConfusedEvent(SpecialConditionEvent):
    pass


@dataclass(frozen=True, kw_only=True)
class CoinEvent(RuntimeEvent):
    player_index: WirePlayerIndex | None
    head: bool | None


@dataclass(frozen=True, kw_only=True)
class ResultEvent(RuntimeEvent):
    result: WireGameResult
    reason: WireFinishReason

    @property
    def winner_index(self) -> PlayerIndex | None:
        if self.result in (GameResult.PLAYER_0_WIN, 0):
            return PlayerIndex.PLAYER_0
        if self.result in (GameResult.PLAYER_1_WIN, 1):
            return PlayerIndex.PLAYER_1
        return None


@dataclass(frozen=True, kw_only=True)
class UnknownEvent(RuntimeEvent):
    reason: str


ObservedEvent = (
    ShuffleEvent
    | HasBasicPokemonEvent
    | TurnStartEvent
    | TurnEndEvent
    | DrawEvent
    | DrawRedactedEvent
    | MoveCardEvent
    | MoveCardRedactedEvent
    | SwitchEvent
    | ChangeEvent
    | PlayEvent
    | AttachEvent
    | EvolveEvent
    | DevolveEvent
    | MoveAttachedEvent
    | AttackEvent
    | HpChangeEvent
    | PoisonedEvent
    | BurnedEvent
    | AsleepEvent
    | ParalyzedEvent
    | ConfusedEvent
    | CoinEvent
    | ResultEvent
    | UnknownEvent
)


def _issue(
    issues: list[EventIssue],
    *,
    code: str,
    message: str,
    path: IssuePath,
    raw_value: Any = None,
) -> None:
    issues.append(
        EventIssue(
            code=code,
            message=message,
            path=path,
            raw_value=raw_value,
        )
    )


def _read_int(
    raw: Mapping[str, Any],
    key: str,
    issues: list[EventIssue],
    path: IssuePath,
) -> int | None:
    if key not in raw:
        _issue(
            issues,
            code="missing_required_field",
            message=f"CABT event field {key!r} is required",
            path=(*path, key),
        )
        return None
    value = raw[key]
    if isinstance(value, bool) or not isinstance(value, int):
        _issue(
            issues,
            code="invalid_integer_field",
            message=f"CABT event field {key!r} must be an integer",
            path=(*path, key),
            raw_value=value,
        )
        return None
    return value


def _read_bool(
    raw: Mapping[str, Any],
    key: str,
    issues: list[EventIssue],
    path: IssuePath,
) -> bool | None:
    if key not in raw:
        _issue(
            issues,
            code="missing_required_field",
            message=f"CABT event field {key!r} is required",
            path=(*path, key),
        )
        return None
    value = raw[key]
    if not isinstance(value, bool):
        _issue(
            issues,
            code="invalid_boolean_field",
            message=f"CABT event field {key!r} must be a boolean",
            path=(*path, key),
            raw_value=value,
        )
        return None
    return value


def _read_area(
    raw: Mapping[str, Any],
    key: str,
    issues: list[EventIssue],
    path: IssuePath,
) -> WireAreaType:
    value = _read_int(raw, key, issues, path)
    decoded = decode_wire_enum(AreaType, value)
    if value is not None and not isinstance(decoded, AreaType):
        _issue(
            issues,
            code="unknown_area_type",
            message=f"unknown CABT AreaType value {value}",
            path=(*path, key),
            raw_value=value,
        )
    elif decoded in AREA_INTERNAL_OR_UNOBSERVED:
        _issue(
            issues,
            code="internal_or_unobserved_area_on_wire",
            message=(
                f"engine-internal or previously unobserved AreaType "
                f"{decoded.name} appeared in a CABT event"
            ),
            path=(*path, key),
            raw_value=value,
        )
    return decoded


def _card(
    raw: Mapping[str, Any],
    issues: list[EventIssue],
    path: IssuePath,
    *,
    card_id_key: str = "cardId",
    serial_key: str = "serial",
) -> CardReference:
    # A log's playerIndex describes the event, not a card-identity field.
    return CardReference(
        card_id=_read_int(raw, card_id_key, issues, path),
        serial=_read_int(raw, serial_key, issues, path),
        player_index=None,
    )


def _decode_result(
    raw: Mapping[str, Any],
    issues: list[EventIssue],
    path: IssuePath,
) -> WireGameResult:
    value = _read_int(raw, "result", issues, path)
    decoded = decode_wire_enum(GameResult, value)
    if value is not None and not isinstance(decoded, GameResult):
        _issue(
            issues,
            code="unknown_game_result",
            message=f"unknown CABT game result value {value}",
            path=(*path, "result"),
            raw_value=value,
        )
    return decoded


def _decode_reason(
    raw: Mapping[str, Any],
    issues: list[EventIssue],
    path: IssuePath,
) -> WireFinishReason:
    value = _read_int(raw, "reason", issues, path)
    decoded = decode_wire_enum(FinishReason, value)
    if value is not None and not isinstance(decoded, FinishReason):
        _issue(
            issues,
            code="unknown_finish_reason",
            message=f"unknown CABT finish reason value {value}",
            path=(*path, "reason"),
            raw_value=value,
        )
    return decoded


def parse_event(raw_event: Any, sequence_index: int) -> ObservedEvent:
    """Parse one event while preserving its sequence position and raw payload."""

    path: IssuePath = ("logs", sequence_index)
    issues: list[EventIssue] = []
    if not isinstance(raw_event, Mapping):
        _issue(
            issues,
            code="invalid_event_shape",
            message="CABT event must be an object",
            path=path,
            raw_value=raw_event,
        )
        return UnknownEvent(
            sequence_index=sequence_index,
            log_type=None,
            raw=raw_event,
            issues=tuple(issues),
            visibility=EventVisibility.UNKNOWN,
            reason="invalid_event_shape",
        )

    raw = dict(raw_event)
    raw_type = _read_int(raw, "type", issues, path)
    log_type = decode_wire_enum(LogType, raw_type)
    if not isinstance(log_type, LogType):
        if raw_type is not None:
            _issue(
                issues,
                code="unknown_log_type",
                message=f"unknown CABT LogType value {raw_type}",
                path=(*path, "type"),
                raw_value=raw_type,
            )
        return UnknownEvent(
            sequence_index=sequence_index,
            log_type=log_type,
            raw=raw,
            issues=tuple(issues),
            visibility=EventVisibility.UNKNOWN,
            reason="unknown_or_invalid_log_type",
        )

    base: dict[str, Any] = {
        "sequence_index": sequence_index,
        "log_type": log_type,
        "raw": raw,
    }
    if log_type == LogType.RESULT:
        result = _decode_result(raw, issues, path)
        reason = _decode_reason(raw, issues, path)
        return ResultEvent(
            **base,
            result=result,
            reason=reason,
            issues=tuple(issues),
        )

    player_index = _read_int(raw, "playerIndex", issues, path)
    if player_index not in (0, 1, None):
        _issue(
            issues,
            code="invalid_player_index",
            message="CABT playerIndex must be 0 or 1",
            path=(*path, "playerIndex"),
            raw_value=player_index,
        )
    elif player_index is not None:
        player_index = decode_player_index(player_index)

    if log_type == LogType.SHUFFLE:
        return ShuffleEvent(
            **base,
            player_index=player_index,
            issues=tuple(issues),
        )
    if log_type == LogType.HAS_BASIC_POKEMON:
        has_basic = _read_bool(raw, "hasBasicPokemon", issues, path)
        return HasBasicPokemonEvent(
            **base,
            player_index=player_index,
            has_basic_pokemon=has_basic,
            issues=tuple(issues),
        )
    if log_type == LogType.TURN_START:
        return TurnStartEvent(
            **base,
            player_index=player_index,
            issues=tuple(issues),
        )
    if log_type == LogType.TURN_END:
        return TurnEndEvent(
            **base,
            player_index=player_index,
            issues=tuple(issues),
        )
    if log_type == LogType.DRAW_REVERSE:
        return DrawRedactedEvent(
            **base,
            player_index=player_index,
            issues=tuple(issues),
            visibility=EventVisibility.REDACTED,
        )
    if log_type == LogType.DRAW:
        card = _card(raw, issues, path)
        return DrawEvent(
            **base,
            player_index=player_index,
            card=card,
            issues=tuple(issues),
        )
    if log_type == LogType.MOVE_CARD_REVERSE:
        from_area = _read_area(raw, "fromArea", issues, path)
        to_area = _read_area(raw, "toArea", issues, path)
        return MoveCardRedactedEvent(
            **base,
            player_index=player_index,
            from_area=from_area,
            to_area=to_area,
            issues=tuple(issues),
            visibility=EventVisibility.REDACTED,
        )
    if log_type == LogType.MOVE_CARD:
        card = _card(raw, issues, path)
        from_area = _read_area(raw, "fromArea", issues, path)
        to_area = _read_area(raw, "toArea", issues, path)
        return MoveCardEvent(
            **base,
            player_index=player_index,
            card=card,
            from_area=from_area,
            to_area=to_area,
            issues=tuple(issues),
        )
    if log_type == LogType.SWITCH:
        active_card = _card(
            raw,
            issues,
            path,
            card_id_key="cardIdActive",
            serial_key="serialActive",
        )
        bench_card = _card(
            raw,
            issues,
            path,
            card_id_key="cardIdBench",
            serial_key="serialBench",
        )
        return SwitchEvent(
            **base,
            player_index=player_index,
            active_card=active_card,
            bench_card=bench_card,
            issues=tuple(issues),
        )
    if log_type == LogType.CHANGE:
        before = _card(
            raw,
            issues,
            path,
            card_id_key="cardIdBefore",
            serial_key="serialBefore",
        )
        after = _card(
            raw,
            issues,
            path,
            card_id_key="cardIdAfter",
            serial_key="serialAfter",
        )
        return ChangeEvent(
            **base,
            player_index=player_index,
            before=before,
            after=after,
            issues=tuple(issues),
        )
    if log_type == LogType.PLAY:
        card = _card(raw, issues, path)
        return PlayEvent(
            **base,
            player_index=player_index,
            card=card,
            issues=tuple(issues),
        )
    if log_type in (LogType.ATTACH, LogType.EVOLVE, LogType.DEVOLVE):
        card = _card(raw, issues, path)
        target = _card(
            raw,
            issues,
            path,
            card_id_key="cardIdTarget",
            serial_key="serialTarget",
        )
        cls = {
            LogType.ATTACH: AttachEvent,
            LogType.EVOLVE: EvolveEvent,
            LogType.DEVOLVE: DevolveEvent,
        }[log_type]
        return cls(
            **base,
            player_index=player_index,
            card=card,
            target=target,
            issues=tuple(issues),
        )
    if log_type == LogType.MOVE_ATTACHED:
        card = _card(raw, issues, path)
        before = _card(
            raw,
            issues,
            path,
            card_id_key="cardIdBefore",
            serial_key="serialBefore",
        )
        after = _card(
            raw,
            issues,
            path,
            card_id_key="cardIdAfter",
            serial_key="serialAfter",
        )
        return MoveAttachedEvent(
            **base,
            player_index=player_index,
            card=card,
            before=before,
            after=after,
            issues=tuple(issues),
        )
    if log_type == LogType.ATTACK:
        card = _card(raw, issues, path)
        attack_id = _read_int(raw, "attackId", issues, path)
        return AttackEvent(
            **base,
            player_index=player_index,
            card=card,
            attack_id=attack_id,
            issues=tuple(issues),
        )
    if log_type == LogType.HP_CHANGE:
        card = _card(raw, issues, path)
        value = _read_int(raw, "value", issues, path)
        put_damage_counter = _read_bool(
            raw,
            "putDamageCounter",
            issues,
            path,
        )
        return HpChangeEvent(
            **base,
            player_index=player_index,
            card=card,
            value=value,
            put_damage_counter=put_damage_counter,
            issues=tuple(issues),
        )
    if log_type in {
        LogType.POISONED,
        LogType.BURNED,
        LogType.ASLEEP,
        LogType.PARALYZED,
        LogType.CONFUSED,
    }:
        card = _card(raw, issues, path)
        is_recover = _read_bool(raw, "isRecover", issues, path)
        cls, condition = {
            LogType.POISONED: (PoisonedEvent, StatusCondition.POISONED),
            LogType.BURNED: (BurnedEvent, StatusCondition.BURNED),
            LogType.ASLEEP: (AsleepEvent, StatusCondition.ASLEEP),
            LogType.PARALYZED: (
                ParalyzedEvent,
                StatusCondition.PARALYZED,
            ),
            LogType.CONFUSED: (ConfusedEvent, StatusCondition.CONFUSED),
        }[log_type]
        return cls(
            **base,
            player_index=player_index,
            card=card,
            is_recover=is_recover,
            condition=condition,
            issues=tuple(issues),
        )
    if log_type == LogType.COIN:
        head = _read_bool(raw, "head", issues, path)
        return CoinEvent(
            **base,
            player_index=player_index,
            head=head,
            issues=tuple(issues),
        )

    raise AssertionError(f"unhandled known LogType: {log_type!r}")


def parse_events(raw_events: Any) -> tuple[ObservedEvent, ...]:
    """Parse a CABT logs array, retaining malformed entries as unknown events."""

    if raw_events is None:
        return ()
    if isinstance(raw_events, (str, bytes)) or not isinstance(
        raw_events,
        Sequence,
    ):
        return (
            UnknownEvent(
                sequence_index=0,
                log_type=None,
                raw=raw_events,
                issues=(
                    EventIssue(
                        code="invalid_logs_shape",
                        message="CABT logs must be an array",
                        path=("logs",),
                        raw_value=raw_events,
                    ),
                ),
                visibility=EventVisibility.UNKNOWN,
                reason="invalid_logs_shape",
            ),
        )
    return tuple(
        parse_event(raw_event, sequence_index)
        for sequence_index, raw_event in enumerate(raw_events)
    )


__all__ = [
    "AsleepEvent",
    "AttachEvent",
    "AttackEvent",
    "BurnedEvent",
    "ChangeEvent",
    "CoinEvent",
    "ConfusedEvent",
    "DevolveEvent",
    "DrawEvent",
    "DrawRedactedEvent",
    "EventIssue",
    "EventVisibility",
    "EvidenceKind",
    "EvolveEvent",
    "HasBasicPokemonEvent",
    "HpChangeEvent",
    "MoveAttachedEvent",
    "MoveCardEvent",
    "MoveCardRedactedEvent",
    "ObservedEvent",
    "ParalyzedEvent",
    "PlayEvent",
    "PoisonedEvent",
    "ResultEvent",
    "RuntimeEvent",
    "ShuffleEvent",
    "SpecialConditionEvent",
    "SwitchEvent",
    "TurnEndEvent",
    "TurnStartEvent",
    "UnknownEvent",
    "parse_event",
    "parse_events",
]
