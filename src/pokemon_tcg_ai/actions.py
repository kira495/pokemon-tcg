"""Lossless, typed parsing of CABT legal-selection prompts.

CABT remains the sole authority for legality.  This module mirrors the public
wire payload and validates its shape; it intentionally does not collapse raw
prompt triples into strategic action labels.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .cabt_protocol import (
    AreaType,
    AREA_INTERNAL_OR_UNOBSERVED,
    CABT_ADVISORY_FINGERPRINT,
    CABT_PROTOCOL_FINGERPRINT,
    CABT_PROTOCOL_SCHEMA_VERSION,
    CONTEXT_SELECT_TYPES,
    OptionType,
    SELECT_OPTION_TYPES,
    SelectContext,
    SelectType,
    SpecialConditionType,
    decode_wire_enum,
    wire_value,
)
from .frozen_json import freeze_json
from .models import decode_player_index, PlayerIndex, WirePlayerIndex


WireSelectType = SelectType | int | None
WireSelectContext = SelectContext | int | None
WireOptionType = OptionType | int | None
WireAreaType = AreaType | int | None
WireSpecialConditionType = SpecialConditionType | int | None
IssuePath = tuple[str | int, ...]


@dataclass(frozen=True, kw_only=True)
class ProtocolIssue:
    """A non-destructive CABT wire parsing or validation diagnostic."""

    code: str
    message: str
    path: IssuePath
    raw_value: Any = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_value", freeze_json(self.raw_value))


class PromptState(str, Enum):
    """Whether a parsed CABT selection is an actionable legal prompt."""

    ACTIVE = "active"
    INVALID = "invalid"
    GAME_FINISHED = "game_finished"


@dataclass(frozen=True, kw_only=True)
class ActionOption:
    """Base representation shared by every legal option payload."""

    choice_index: int
    option_type: WireOptionType
    raw: Any
    issues: tuple[ProtocolIssue, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw", freeze_json(self.raw))

    @property
    def index(self) -> int:
        """Compatibility name for the option's position in CABT's list."""

        return self.choice_index

    @property
    def raw_type(self) -> int | None:
        return wire_value(self.option_type)

    @property
    def is_known_type(self) -> bool:
        return isinstance(self.option_type, OptionType)


@dataclass(frozen=True, kw_only=True)
class NumberOption(ActionOption):
    number: int | None


@dataclass(frozen=True, kw_only=True)
class YesOption(ActionOption):
    pass


@dataclass(frozen=True, kw_only=True)
class NoOption(ActionOption):
    pass


@dataclass(frozen=True, kw_only=True)
class CardOption(ActionOption):
    area: WireAreaType
    area_index: int | None
    player_index: WirePlayerIndex | None


@dataclass(frozen=True, kw_only=True)
class ToolCardOption(ActionOption):
    area: WireAreaType
    area_index: int | None
    player_index: WirePlayerIndex | None
    tool_index: int | None


@dataclass(frozen=True, kw_only=True)
class EnergyCardOption(ActionOption):
    area: WireAreaType
    area_index: int | None
    player_index: WirePlayerIndex | None
    energy_index: int | None


@dataclass(frozen=True, kw_only=True)
class EnergyOption(ActionOption):
    area: WireAreaType
    area_index: int | None
    player_index: WirePlayerIndex | None
    energy_index: int | None
    count: int | None


@dataclass(frozen=True, kw_only=True)
class PlayOption(ActionOption):
    hand_index: int | None


@dataclass(frozen=True, kw_only=True)
class AttachOption(ActionOption):
    card_area: WireAreaType
    card_index: int | None
    in_play_area: WireAreaType
    in_play_index: int | None


@dataclass(frozen=True, kw_only=True)
class EvolveOption(ActionOption):
    evolution_area: WireAreaType
    evolution_index: int | None
    in_play_area: WireAreaType
    in_play_index: int | None


@dataclass(frozen=True, kw_only=True)
class AbilityOption(ActionOption):
    area: WireAreaType
    area_index: int | None


@dataclass(frozen=True, kw_only=True)
class DiscardOption(ActionOption):
    area: WireAreaType
    area_index: int | None


@dataclass(frozen=True, kw_only=True)
class RetreatOption(ActionOption):
    pass


@dataclass(frozen=True, kw_only=True)
class AttackOption(ActionOption):
    attack_id: int | None


@dataclass(frozen=True, kw_only=True)
class EndOption(ActionOption):
    pass


@dataclass(frozen=True, kw_only=True)
class SkillOption(ActionOption):
    card_id: int | None
    serial: int | None


@dataclass(frozen=True, kw_only=True)
class SpecialConditionOption(ActionOption):
    special_condition_type: WireSpecialConditionType


@dataclass(frozen=True, kw_only=True)
class UnknownOption(ActionOption):
    """An option whose type or outer JSON shape is not in this contract."""

    reason: str


LegalActionOption = (
    NumberOption
    | YesOption
    | NoOption
    | CardOption
    | ToolCardOption
    | EnergyCardOption
    | EnergyOption
    | PlayOption
    | AttachOption
    | EvolveOption
    | AbilityOption
    | DiscardOption
    | RetreatOption
    | AttackOption
    | EndOption
    | SkillOption
    | SpecialConditionOption
    | UnknownOption
)


@dataclass(frozen=True, kw_only=True)
class SelectionPrompt:
    """One complete CABT legal-selection prompt."""

    select_type: WireSelectType
    context: WireSelectContext
    min_count: int | None
    max_count: int | None
    remain_damage_counter: int | None
    remain_energy_cost: int | None
    context_card: Mapping[str, Any] | None
    effect: Mapping[str, Any] | None
    deck: tuple[Any, ...] | None
    options: tuple[LegalActionOption, ...]
    raw: Any
    issues: tuple[ProtocolIssue, ...] = ()
    state: PromptState = PromptState.ACTIVE
    protocol_schema_version: int = CABT_PROTOCOL_SCHEMA_VERSION
    protocol_fingerprint: str = CABT_PROTOCOL_FINGERPRINT
    protocol_advisory_fingerprint: str = CABT_ADVISORY_FINGERPRINT

    def __post_init__(self) -> None:
        object.__setattr__(self, "context_card", freeze_json(self.context_card))
        object.__setattr__(self, "effect", freeze_json(self.effect))
        object.__setattr__(self, "deck", freeze_json(self.deck))
        object.__setattr__(self, "raw", freeze_json(self.raw))

    @property
    def raw_type(self) -> int | None:
        return wire_value(self.select_type)

    @property
    def raw_context(self) -> int | None:
        return wire_value(self.context)

    @property
    def is_known_type(self) -> bool:
        return isinstance(self.select_type, SelectType)

    @property
    def is_known_context(self) -> bool:
        return isinstance(self.context, SelectContext)

    @property
    def is_actionable(self) -> bool:
        return self.state == PromptState.ACTIVE

    def validate_selection(
        self,
        selected_indices: Sequence[Any],
    ) -> tuple[ProtocolIssue, ...]:
        return validate_selection_indices(self, selected_indices)


def _issue(
    issues: list[ProtocolIssue],
    *,
    code: str,
    message: str,
    path: IssuePath,
    raw_value: Any = None,
) -> None:
    issues.append(
        ProtocolIssue(
            code=code,
            message=message,
            path=path,
            raw_value=raw_value,
        )
    )


def _read_int(
    raw: Mapping[str, Any],
    key: str,
    issues: list[ProtocolIssue],
    path: IssuePath,
) -> int | None:
    if key not in raw:
        _issue(
            issues,
            code="missing_required_field",
            message=f"CABT field {key!r} is required",
            path=(*path, key),
        )
        return None
    value = raw[key]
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


def _read_area(
    raw: Mapping[str, Any],
    key: str,
    issues: list[ProtocolIssue],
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
                f"{decoded.name} appeared in a CABT option"
            ),
            path=(*path, key),
            raw_value=value,
        )
    return decoded


def _read_special_condition(
    raw: Mapping[str, Any],
    issues: list[ProtocolIssue],
    path: IssuePath,
) -> WireSpecialConditionType:
    key = "specialConditionType"
    value = _read_int(raw, key, issues, path)
    decoded = decode_wire_enum(SpecialConditionType, value)
    if value is not None and not isinstance(decoded, SpecialConditionType):
        _issue(
            issues,
            code="unknown_special_condition_type",
            message=f"unknown CABT SpecialConditionType value {value}",
            path=(*path, key),
            raw_value=value,
        )
    return decoded


def _read_player_index(
    raw: Mapping[str, Any],
    issues: list[ProtocolIssue],
    path: IssuePath,
) -> WirePlayerIndex | None:
    value = _read_int(raw, "playerIndex", issues, path)
    if value is None:
        return None
    decoded = decode_player_index(value)
    if not isinstance(decoded, PlayerIndex):
        _issue(
            issues,
            code="unknown_player_index",
            message=f"unknown CABT player index {value}",
            path=(*path, "playerIndex"),
            raw_value=value,
        )
    return decoded


def parse_action_option(
    option: Any,
    choice_index: int,
) -> LegalActionOption:
    """Parse one option without dropping malformed or future payloads."""

    path: IssuePath = ("select", "option", choice_index)
    issues: list[ProtocolIssue] = []
    if not isinstance(option, Mapping):
        _issue(
            issues,
            code="invalid_option_shape",
            message="CABT option must be an object",
            path=path,
            raw_value=option,
        )
        return UnknownOption(
            choice_index=choice_index,
            option_type=None,
            raw=option,
            issues=tuple(issues),
            reason="invalid_option_shape",
        )

    raw = dict(option)
    raw_type = _read_int(raw, "type", issues, path)
    option_type = decode_wire_enum(OptionType, raw_type)
    if raw_type is None:
        return UnknownOption(
            choice_index=choice_index,
            option_type=None,
            raw=raw,
            issues=tuple(issues),
            reason="missing_or_invalid_option_type",
        )
    if not isinstance(option_type, OptionType):
        _issue(
            issues,
            code="unknown_option_type",
            message=f"unknown CABT OptionType value {raw_type}",
            path=(*path, "type"),
            raw_value=raw_type,
        )
        return UnknownOption(
            choice_index=choice_index,
            option_type=option_type,
            raw=raw,
            issues=tuple(issues),
            reason="unknown_option_type",
        )

    base = {
        "choice_index": choice_index,
        "option_type": option_type,
        "raw": raw,
    }
    if option_type == OptionType.NUMBER:
        number = _read_int(raw, "number", issues, path)
        return NumberOption(**base, number=number, issues=tuple(issues))
    if option_type == OptionType.YES:
        return YesOption(**base, issues=tuple(issues))
    if option_type == OptionType.NO:
        return NoOption(**base, issues=tuple(issues))
    if option_type == OptionType.CARD:
        area = _read_area(raw, "area", issues, path)
        area_index = _read_int(raw, "index", issues, path)
        player_index = _read_player_index(raw, issues, path)
        return CardOption(
            **base,
            area=area,
            area_index=area_index,
            player_index=player_index,
            issues=tuple(issues),
        )
    if option_type == OptionType.TOOL_CARD:
        area = _read_area(raw, "area", issues, path)
        area_index = _read_int(raw, "index", issues, path)
        player_index = _read_player_index(raw, issues, path)
        tool_index = _read_int(raw, "toolIndex", issues, path)
        return ToolCardOption(
            **base,
            area=area,
            area_index=area_index,
            player_index=player_index,
            tool_index=tool_index,
            issues=tuple(issues),
        )
    if option_type == OptionType.ENERGY_CARD:
        area = _read_area(raw, "area", issues, path)
        area_index = _read_int(raw, "index", issues, path)
        player_index = _read_player_index(raw, issues, path)
        energy_index = _read_int(raw, "energyIndex", issues, path)
        return EnergyCardOption(
            **base,
            area=area,
            area_index=area_index,
            player_index=player_index,
            energy_index=energy_index,
            issues=tuple(issues),
        )
    if option_type == OptionType.ENERGY:
        area = _read_area(raw, "area", issues, path)
        area_index = _read_int(raw, "index", issues, path)
        player_index = _read_player_index(raw, issues, path)
        energy_index = _read_int(raw, "energyIndex", issues, path)
        count = _read_int(raw, "count", issues, path)
        return EnergyOption(
            **base,
            area=area,
            area_index=area_index,
            player_index=player_index,
            energy_index=energy_index,
            count=count,
            issues=tuple(issues),
        )
    if option_type == OptionType.PLAY:
        hand_index = _read_int(raw, "index", issues, path)
        return PlayOption(
            **base,
            hand_index=hand_index,
            issues=tuple(issues),
        )
    if option_type == OptionType.ATTACH:
        card_area = _read_area(raw, "area", issues, path)
        card_index = _read_int(raw, "index", issues, path)
        in_play_area = _read_area(raw, "inPlayArea", issues, path)
        in_play_index = _read_int(raw, "inPlayIndex", issues, path)
        return AttachOption(
            **base,
            card_area=card_area,
            card_index=card_index,
            in_play_area=in_play_area,
            in_play_index=in_play_index,
            issues=tuple(issues),
        )
    if option_type == OptionType.EVOLVE:
        evolution_area = _read_area(raw, "area", issues, path)
        evolution_index = _read_int(raw, "index", issues, path)
        in_play_area = _read_area(raw, "inPlayArea", issues, path)
        in_play_index = _read_int(raw, "inPlayIndex", issues, path)
        return EvolveOption(
            **base,
            evolution_area=evolution_area,
            evolution_index=evolution_index,
            in_play_area=in_play_area,
            in_play_index=in_play_index,
            issues=tuple(issues),
        )
    if option_type == OptionType.ABILITY:
        area = _read_area(raw, "area", issues, path)
        area_index = _read_int(raw, "index", issues, path)
        return AbilityOption(
            **base,
            area=area,
            area_index=area_index,
            issues=tuple(issues),
        )
    if option_type == OptionType.DISCARD:
        area = _read_area(raw, "area", issues, path)
        area_index = _read_int(raw, "index", issues, path)
        return DiscardOption(
            **base,
            area=area,
            area_index=area_index,
            issues=tuple(issues),
        )
    if option_type == OptionType.RETREAT:
        return RetreatOption(**base, issues=tuple(issues))
    if option_type == OptionType.ATTACK:
        attack_id = _read_int(raw, "attackId", issues, path)
        return AttackOption(
            **base,
            attack_id=attack_id,
            issues=tuple(issues),
        )
    if option_type == OptionType.END:
        return EndOption(**base, issues=tuple(issues))
    if option_type == OptionType.SKILL:
        card_id = _read_int(raw, "cardId", issues, path)
        serial = _read_int(raw, "serial", issues, path)
        return SkillOption(
            **base,
            card_id=card_id,
            serial=serial,
            issues=tuple(issues),
        )
    if option_type == OptionType.SPECIAL_CONDITION:
        special_condition_type = _read_special_condition(raw, issues, path)
        return SpecialConditionOption(
            **base,
            special_condition_type=special_condition_type,
            issues=tuple(issues),
        )

    raise AssertionError(f"unhandled known OptionType: {option_type!r}")


def _optional_mapping(
    raw: Mapping[str, Any],
    key: str,
    issues: list[ProtocolIssue],
) -> Mapping[str, Any] | None:
    value = raw.get(key)
    if value is None:
        return None
    if not isinstance(value, Mapping):
        _issue(
            issues,
            code="invalid_object_field",
            message=f"CABT field {key!r} must be an object or null",
            path=("select", key),
            raw_value=value,
        )
        return None
    return dict(value)


def _optional_deck(
    raw: Mapping[str, Any],
    issues: list[ProtocolIssue],
) -> tuple[Any, ...] | None:
    value = raw.get("deck")
    if value is None:
        return None
    if isinstance(value, (str, bytes)) or not isinstance(value, Sequence):
        _issue(
            issues,
            code="invalid_deck_field",
            message="CABT field 'deck' must be an array or null",
            path=("select", "deck"),
            raw_value=value,
        )
        return None
    return tuple(dict(item) if isinstance(item, Mapping) else item for item in value)


def _decode_prompt_enum(
    raw: Mapping[str, Any],
    key: str,
    enum_type: type[SelectType] | type[SelectContext],
    unknown_code: str,
    issues: list[ProtocolIssue],
) -> WireSelectType | WireSelectContext:
    value = _read_int(raw, key, issues, ("select",))
    decoded = decode_wire_enum(enum_type, value)
    if value is not None and not isinstance(decoded, enum_type):
        _issue(
            issues,
            code=unknown_code,
            message=f"unknown CABT {enum_type.__name__} value {value}",
            path=("select", key),
            raw_value=value,
        )
    return decoded


def parse_selection_prompt(obs: Mapping[str, Any]) -> SelectionPrompt | None:
    """Parse ``obs['select']`` while preserving option positions and raw data."""

    select = obs.get("select")
    if select is None:
        return None
    if not isinstance(select, Mapping):
        issue = ProtocolIssue(
            code="invalid_select_shape",
            message="CABT select must be an object or null",
            path=("select",),
            raw_value=select,
        )
        return SelectionPrompt(
            select_type=None,
            context=None,
            min_count=None,
            max_count=None,
            remain_damage_counter=None,
            remain_energy_cost=None,
            context_card=None,
            effect=None,
            deck=None,
            options=(),
            raw=select,
            issues=(issue,),
            state=PromptState.INVALID,
        )

    raw = dict(select)
    issues: list[ProtocolIssue] = []
    select_type = _decode_prompt_enum(
        raw,
        "type",
        SelectType,
        "unknown_select_type",
        issues,
    )
    context = _decode_prompt_enum(
        raw,
        "context",
        SelectContext,
        "unknown_select_context",
        issues,
    )
    min_count = _read_int(raw, "minCount", issues, ("select",))
    max_count = _read_int(raw, "maxCount", issues, ("select",))
    remain_damage_counter = _read_int(
        raw,
        "remainDamageCounter",
        issues,
        ("select",),
    )
    remain_energy_cost = _read_int(
        raw,
        "remainEnergyCost",
        issues,
        ("select",),
    )

    raw_options = raw.get("option")
    if isinstance(raw_options, (str, bytes)) or not isinstance(raw_options, Sequence):
        _issue(
            issues,
            code="invalid_options_field",
            message="CABT field 'option' must be an array",
            path=("select", "option"),
            raw_value=raw_options,
        )
        raw_options = ()
    options = tuple(
        parse_action_option(option, choice_index)
        for choice_index, option in enumerate(raw_options)
    )
    for option in options:
        issues.extend(option.issues)

    if isinstance(select_type, SelectType):
        allowed_types = SELECT_OPTION_TYPES[select_type]
        for option in options:
            if isinstance(option.option_type, OptionType) and option.option_type not in allowed_types:
                _issue(
                    issues,
                    code="option_type_mismatch",
                    message=(
                        f"{option.option_type.name} is not valid for "
                        f"SelectType.{select_type.name}"
                    ),
                    path=("select", "option", option.choice_index, "type"),
                    raw_value=option.raw_type,
                )
    if isinstance(context, SelectContext) and isinstance(select_type, SelectType):
        expected_select_type = CONTEXT_SELECT_TYPES[context]
        if expected_select_type != select_type:
            _issue(
                issues,
                code="context_select_type_mismatch",
                message=(
                    f"SelectContext.{context.name} normally pairs with "
                    f"SelectType.{expected_select_type.name}, not "
                    f"SelectType.{select_type.name}"
                ),
                path=("select", "context"),
                raw_value=int(context),
            )
    if min_count is not None and min_count < 0:
        _issue(
            issues,
            code="negative_min_count",
            message="CABT minCount cannot be negative",
            path=("select", "minCount"),
            raw_value=min_count,
        )
    if max_count is not None and max_count < 0:
        _issue(
            issues,
            code="negative_max_count",
            message="CABT maxCount cannot be negative",
            path=("select", "maxCount"),
            raw_value=max_count,
        )
    if min_count is not None and max_count is not None and min_count > max_count:
        _issue(
            issues,
            code="invalid_count_range",
            message="CABT minCount cannot exceed maxCount",
            path=("select",),
            raw_value={"minCount": min_count, "maxCount": max_count},
        )

    context_card = _optional_mapping(raw, "contextCard", issues)
    effect = _optional_mapping(raw, "effect", issues)
    deck = _optional_deck(raw, issues)
    advisory_issue_codes = {
        "internal_or_unobserved_area_on_wire",
        "option_type_mismatch",
        "context_select_type_mismatch",
    }
    state = (
        PromptState.INVALID
        if any(issue.code not in advisory_issue_codes for issue in issues)
        else PromptState.ACTIVE
    )
    return SelectionPrompt(
        select_type=select_type,
        context=context,
        min_count=min_count,
        max_count=max_count,
        remain_damage_counter=remain_damage_counter,
        remain_energy_cost=remain_energy_cost,
        context_card=context_card,
        effect=effect,
        deck=deck,
        options=options,
        raw=raw,
        issues=tuple(issues),
        state=state,
    )


def parse_action_options(
    obs: Mapping[str, Any],
) -> tuple[LegalActionOption, ...]:
    """Compatibility convenience returning the parsed prompt's options."""

    prompt = parse_selection_prompt(obs)
    return () if prompt is None else prompt.options


def validate_selection_indices(
    prompt: SelectionPrompt,
    selected_indices: Sequence[Any],
) -> tuple[ProtocolIssue, ...]:
    """Validate the index list an agent intends to return to CABT."""

    issues: list[ProtocolIssue] = []
    if prompt.state == PromptState.GAME_FINISHED:
        _issue(
            issues,
            code="selection_on_finished_prompt",
            message="a finished-game prompt cannot accept a selection",
            path=("selection",),
            raw_value=selected_indices,
        )
        return tuple(issues)
    if prompt.state == PromptState.INVALID:
        _issue(
            issues,
            code="selection_on_invalid_prompt",
            message="an invalid prompt cannot accept a selection",
            path=("selection",),
            raw_value=selected_indices,
        )
        return tuple(issues)
    if isinstance(selected_indices, (str, bytes)) or not isinstance(
        selected_indices,
        Sequence,
    ):
        _issue(
            issues,
            code="invalid_selection_shape",
            message="selection must be a sequence of integer option indexes",
            path=("selection",),
            raw_value=selected_indices,
        )
        return tuple(issues)

    valid_indices: list[int] = []
    for position, value in enumerate(selected_indices):
        if isinstance(value, bool) or not isinstance(value, int):
            _issue(
                issues,
                code="invalid_selection_index",
                message="selected option index must be an integer",
                path=("selection", position),
                raw_value=value,
            )
            continue
        valid_indices.append(value)
        if value < 0 or value >= len(prompt.options):
            _issue(
                issues,
                code="selection_index_out_of_range",
                message=(
                    f"selected option index {value} is outside "
                    f"[0, {len(prompt.options)})"
                ),
                path=("selection", position),
                raw_value=value,
            )

    seen: set[int] = set()
    for position, value in enumerate(valid_indices):
        if value in seen:
            _issue(
                issues,
                code="duplicate_selection_index",
                message=f"selected option index {value} is duplicated",
                path=("selection", position),
                raw_value=value,
            )
        seen.add(value)

    count = len(selected_indices)
    if prompt.min_count is not None and count < prompt.min_count:
        _issue(
            issues,
            code="selection_below_min_count",
            message=(
                f"selection has {count} indexes but minCount is "
                f"{prompt.min_count}"
            ),
            path=("selection",),
            raw_value=count,
        )
    if prompt.max_count is not None and count > prompt.max_count:
        _issue(
            issues,
            code="selection_above_max_count",
            message=(
                f"selection has {count} indexes but maxCount is "
                f"{prompt.max_count}"
            ),
            path=("selection",),
            raw_value=count,
        )
    return tuple(issues)


__all__ = [
    "AbilityOption",
    "ActionOption",
    "AttachOption",
    "AttackOption",
    "CardOption",
    "DiscardOption",
    "EndOption",
    "EnergyCardOption",
    "EnergyOption",
    "EvolveOption",
    "LegalActionOption",
    "NoOption",
    "NumberOption",
    "PlayOption",
    "PromptState",
    "ProtocolIssue",
    "RetreatOption",
    "SelectionPrompt",
    "SkillOption",
    "SpecialConditionOption",
    "ToolCardOption",
    "UnknownOption",
    "YesOption",
    "parse_action_option",
    "parse_action_options",
    "parse_selection_prompt",
    "validate_selection_indices",
]
