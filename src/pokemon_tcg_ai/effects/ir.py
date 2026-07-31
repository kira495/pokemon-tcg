"""Canonical, non-executable representation for Pokémon card effects.

The classes in this module describe what printed effects mean.  They do not
decide legality, resolve the game, value an action, or reproduce CABT.  The IR
is deliberately able to retain partially understood effects through typed
opaque nodes so corpus coverage can be measured honestly.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, TypeAlias

from ..component_identity import (
    ComponentKind,
    ComponentReference,
    component_stable_id,
)


SCHEMA_VERSION = "effect-ir.v2"


class Confidence(str, Enum):
    EXACT_TEMPLATE = "exact_template"
    EXACT_OVERRIDE = "exact_override"
    PARTIAL = "partial"
    UNKNOWN = "unknown"


class CompilationStatus(str, Enum):
    EXACT = "exact"
    PARTIAL = "partial"
    OPAQUE = "opaque"
    SCHEMA_ERROR = "schema_error"


@dataclass(frozen=True)
class EffectQuality:
    """Compiler confidence carried with an effect but excluded from meaning."""

    status: CompilationStatus
    has_opaque_fragments: bool


class Severity(str, Enum):
    ERROR = "error"
    WARNING = "warning"
    INFO = "info"


class ValueType(str, Enum):
    ANY = "any"
    INT = "int"
    BOOL = "bool"
    STRING = "string"
    CARD = "card"
    POKEMON = "pokemon"
    PLAYER = "player"
    ATTACK = "attack"
    EFFECT = "effect"
    EVENT = "event"
    ENTITY_SET = "entity_set"
    ASSIGNMENT_SET = "assignment_set"
    STRUCTURED_RESULT = "structured_result"


class EntityKind(str, Enum):
    CARD = "card"
    POKEMON = "pokemon"
    PLAYER = "player"
    ATTACK = "attack"
    EFFECT = "effect"
    ATTACHMENT = "attachment"


class Chooser(str, Enum):
    SELF = "self"
    OPPONENT = "opponent"
    SYSTEM = "system"
    RANDOM = "random"


class TriggerKind(str, Enum):
    IMMEDIATE = "immediate"
    ATTACK_RESOLUTION = "attack_resolution"
    ACTIVATED_DURING_OWN_TURN = "activated_during_own_turn"
    ON_PLAY = "on_play"
    ON_ATTACH = "on_attach"
    ON_DAMAGE = "on_damage"
    ON_KNOCKOUT = "on_knockout"
    CHECKUP = "checkup"
    TURN_END = "turn_end"
    STATIC = "static"
    EVENT = "event"


class UsageScope(str, Enum):
    SOURCE_INSTANCE = "source_instance"
    CARD_NAME = "card_name"
    PLAYER = "player"
    GAME = "game"


class ResetWindow(str, Enum):
    TURN = "turn"
    GAME = "game"
    NEVER = "never"


class LifetimeAnchor(str, Enum):
    SOURCE = "source"
    TARGET = "target"
    GAME_STATE = "game_state"
    ATTACHMENT = "attachment"


class TemporalWindow(str, Enum):
    IMMEDIATE = "immediate"
    CURRENT_TURN = "current_turn"
    YOUR_NEXT_TURN = "your_next_turn"
    OPPONENT_NEXT_TURN = "opponent_next_turn"
    THROUGH_OPPONENT_NEXT_TURN = "through_opponent_next_turn"
    WHILE_CONDITION_HOLDS = "while_condition_holds"
    WHILE_SOURCE_IN_PLAY = "while_source_in_play"
    REST_OF_GAME = "rest_of_game"


class EventKind(str, Enum):
    ATTACK_RESOLUTION = "attack_resolution"
    DAMAGE = "damage"
    KNOCK_OUT = "knock_out"
    CARD_PLAYED = "card_played"
    CARD_MOVED = "card_moved"
    TURN_END = "turn_end"
    CHECKUP = "checkup"
    COIN_FLIPPED = "coin_flipped"
    CUSTOM = "custom"


class OperationKind(str, Enum):
    DEAL_PRIMARY_ATTACK_DAMAGE = "deal_primary_attack_damage"
    DEAL_EFFECT_DAMAGE = "deal_effect_damage"
    PLACE_DAMAGE_COUNTERS = "place_damage_counters"
    MOVE_DAMAGE_COUNTERS = "move_damage_counters"
    HEAL = "heal"
    KNOCK_OUT = "knock_out"
    MOVE_CARDS = "move_cards"
    DRAW_CARDS = "draw_cards"
    REVEAL_CARDS = "reveal_cards"
    LOOK_AT_CARDS = "look_at_cards"
    SHUFFLE_ZONE = "shuffle_zone"
    REORDER_ZONE = "reorder_zone"
    ATTACH_CARD = "attach_card"
    MOVE_ATTACHMENT = "move_attachment"
    REMOVE_ATTACHMENT = "remove_attachment"
    SWITCH = "switch"
    EVOLVE = "evolve"
    DEVOLVE = "devolve"
    APPLY_STATUS = "apply_status"
    REMOVE_STATUS = "remove_status"
    TAKE_PRIZE_CARDS = "take_prize_cards"
    SET_PRIZE_CARDS = "set_prize_cards"
    END_TURN = "end_turn"
    WIN_GAME = "win_game"
    RECORD_PAYMENT_SUCCESS = "record_payment_success"


class RuleKind(str, Enum):
    MODIFY_PROPERTY = "modify_property"
    RESTRICT_ACTION = "restrict_action"
    PREVENT_EVENT = "prevent_event"
    REPLACE_EVENT = "replace_event"
    GRANT_CAPABILITY = "grant_capability"
    REMOVE_CAPABILITY = "remove_capability"
    CONTEXTUAL_OVERRIDE = "contextual_override"


class NodeKind(str, Enum):
    NO_OP = "no_op"
    SEQUENCE = "sequence"
    SIMULTANEOUS = "simultaneous"
    PERFORM = "perform"
    CHOOSE = "choose"
    CONDITIONAL = "conditional"
    OPTIONAL = "optional"
    CHOICE = "choice"
    SAMPLE_RANDOM = "sample_random"
    FOR_EACH = "for_each"
    ASSIGN = "assign"
    COST_GATE = "cost_gate"
    INSTALL_RULE = "install_rule"
    INSTALL_TRIGGER = "install_trigger"
    INVOKE_REFERENCED_EFFECT = "invoke_referenced_effect"
    OPAQUE = "opaque"


# Exact operator signatures are part of the IR schema.  Keeping them here makes
# string-based expressions closed and auditable instead of silently accepting
# misspelled or structurally impossible operators.
_VALUE_EXPR_SIGNATURES: frozenset[tuple[str, ValueType, int]] = frozenset(
    {
        ("add", ValueType.INT, 1),
        ("add", ValueType.INT, 2),
        ("add_colorless_units", ValueType.INT, 1),
        ("all_cards_in_player_zone", ValueType.INT, 2),
        ("all_cards_in_zone", ValueType.INT, 1),
        ("all_damage", ValueType.INT, 1),
        ("all_damage_counters", ValueType.INT, 1),
        ("all_matching", ValueType.INT, 0),
        ("all_players", ValueType.ENTITY_SET, 0),
        ("attached_energy_count", ValueType.INT, 1),
        ("attached_energy_count", ValueType.INT, 2),
        ("attachments_of", ValueType.ENTITY_SET, 1),
        ("card_count", ValueType.INT, 3),
        ("cardinality", ValueType.INT, 1),
        ("cards_over_hand_size", ValueType.INT, 2),
        ("cards_until_hand_size", ValueType.INT, 1),
        ("chosen_attack_from_cards", ValueType.ATTACK, 1),
        ("chosen_count", ValueType.INT, 2),
        ("chosen_count_up_to", ValueType.INT, 1),
        ("counters_until_remaining_hp", ValueType.INT, 2),
        ("current_damage_counter_count_per_target", ValueType.INT, 1),
        ("damage_counter_count", ValueType.INT, 1),
        ("damage_dealt_by_attack", ValueType.INT, 1),
        ("damage_dealt_to", ValueType.INT, 1),
        ("damage_taken_last_turn", ValueType.INT, 1),
        ("energy_units", ValueType.STRUCTURED_RESULT, 2),
        ("energy_units_combination", ValueType.STRUCTURED_RESULT, 3),
        ("entity_count", ValueType.INT, 1),
        ("matching_card_count", ValueType.INT, 2),
        ("matching_card_count", ValueType.INT, 3),
        ("maximum_hp", ValueType.INT, 1),
        ("modify", ValueType.INT, 2),
        ("modify_printed_attack_damage", ValueType.INT, 2),
        ("multiply", ValueType.INT, 2),
        ("player_zone", ValueType.STRING, 2),
        ("pokemon_over_bench_size", ValueType.INT, 1),
        ("prize_card_count", ValueType.INT, 2),
        ("random_result_field", ValueType.INT, 2),
        ("random_result_field", ValueType.STRING, 2),
        ("remaining_hp", ValueType.INT, 1),
        ("repeat", ValueType.INT, 1),
        ("retreat_cost_units", ValueType.INT, 1),
        ("set", ValueType.ENTITY_SET, 2),
        ("set_difference", ValueType.ENTITY_SET, 2),
        ("source_and_all_attachments", ValueType.INT, 0),
        ("special_condition_count", ValueType.INT, 1),
        ("subtract", ValueType.INT, 1),
        ("subtract_colorless_units", ValueType.INT, 1),
        ("target_and_all_attachments", ValueType.INT, 0),
        ("tools_over_capacity", ValueType.INT, 1),
        ("zone_of_player", ValueType.STRING, 3),
        ("zone_size", ValueType.INT, 1),
    }
)

_PREDICATE_SIGNATURES: frozenset[tuple[str, int]] = frozenset(
    {
        ("acting_player_not_first_turn", 0),
        ("all", 2),
        ("all_entities_match_trait", 2),
        ("all_named_pokemon_in_play", 6),
        ("and", 2),
        ("any_entity_matches", 2),
        ("attached_to_matching", 2),
        ("attachment_count", 4),
        ("attack_of_card", 1),
        ("attacker_matches", 1),
        ("binding_is_nonempty", 1),
        ("can_pay_activation_costs", 0),
        ("card_matches_filter", 2),
        ("choice_result_is", 2),
        ("coin_face_count_compare", 4),
        ("coin_result_is", 2),
        ("compare", 3),
        ("distinct_energy_types", 0),
        ("energy_in_play_at_least", 2),
        ("entity_count_at_least", 2),
        ("entity_count_compare", 3),
        ("equals", 2),
        ("evolves_from", 1),
        ("evolves_from_any", 1),
        ("evolves_from_name", 1),
        ("evolves_into", 2),
        ("extra_energy_count_at_least", 2),
        ("greater_than", 2),
        ("has_attachment", 1),
        ("has_capability", 2),
        ("has_description", 1),
        ("has_least_remaining_hp", 1),
        ("has_named_ability", 2),
        ("has_status", 2),
        ("has_trait", 2),
        ("history_exists", 1),
        ("history_exists", 2),
        ("in_play", 1),
        ("in_set", 2),
        ("in_zone", 2),
        ("in_zone_during", 3),
        ("is_attached", 1),
        ("is_attachment_host", 2),
        ("is_players_first_turn", 1),
        ("is_source_pokemon", 1),
        ("matches_filter", 1),
        ("name_contains", 1),
        ("name_or_group", 1),
        ("named_card_in_zone", 2),
        ("named_pokemon_in_zone", 2),
        ("named_stadium_in_play", 1),
        ("not", 1),
        ("not_equal", 2),
        ("not_put_into_play_this_turn", 1),
        ("or", 2),
        ("or", 3),
        ("played_card_matches", 2),
        ("player_went_first", 1),
        ("previous_effect_marker", 1),
        ("previous_effect_marker", 2),
        ("previous_optional_effect_performed", 0),
        ("remaining_hp_equals_max_hp", 1),
        ("self_hand_size_is", 1),
        ("shared_pokemon_type_in_play", 0),
        ("special_condition_count_at_least", 2),
        ("turn_number_is", 1),
        ("turn_order_is", 1),
        ("until_first_matching_event", 1),
        ("zone_has_card", 2),
        ("zone_has_card", 3),
        ("zone_size_compare", 3),
    }
)

# Operators with meaningful scalar contracts receive argument-type validation
# in addition to their closed name/result/arity signature. ValueType.ANY is
# treated as an intentionally unresolved static type by the validator.
_VALUE_EXPR_ARGUMENT_TYPES: dict[
    tuple[str, int],
    tuple[frozenset[ValueType], ...],
] = {
    ("add", 1): (frozenset({ValueType.INT}),),
    ("add", 2): (
        frozenset({ValueType.INT}),
        frozenset({ValueType.INT}),
    ),
    ("add_colorless_units", 1): (frozenset({ValueType.INT}),),
    ("cards_over_hand_size", 2): (
        frozenset({ValueType.STRING}),
        frozenset({ValueType.INT}),
    ),
    ("cards_until_hand_size", 1): (frozenset({ValueType.INT}),),
    ("modify", 2): (
        frozenset({ValueType.STRING}),
        frozenset({ValueType.INT}),
    ),
    ("modify_printed_attack_damage", 2): (
        frozenset({ValueType.STRING}),
        frozenset({ValueType.INT}),
    ),
    ("multiply", 2): (
        frozenset({ValueType.INT}),
        frozenset({ValueType.INT, ValueType.STRUCTURED_RESULT}),
    ),
    ("pokemon_over_bench_size", 1): (frozenset({ValueType.INT}),),
    ("repeat", 1): (frozenset({ValueType.INT}),),
    ("subtract", 1): (frozenset({ValueType.INT}),),
    ("subtract_colorless_units", 1): (frozenset({ValueType.INT}),),
    ("tools_over_capacity", 1): (frozenset({ValueType.INT}),),
}

_PREDICATE_ARGUMENT_TYPES: dict[
    tuple[str, int],
    tuple[frozenset[ValueType], ...],
] = {
    ("all", 2): (
        frozenset({ValueType.BOOL}),
        frozenset({ValueType.BOOL}),
    ),
    ("and", 2): (
        frozenset({ValueType.BOOL}),
        frozenset({ValueType.BOOL}),
    ),
    ("compare", 3): (
        frozenset({ValueType.INT}),
        frozenset({ValueType.STRING}),
        frozenset({ValueType.INT}),
    ),
    ("entity_count_at_least", 2): (
        frozenset({ValueType.ENTITY_SET}),
        frozenset({ValueType.INT}),
    ),
    ("greater_than", 2): (
        frozenset({ValueType.INT}),
        frozenset({ValueType.INT}),
    ),
    ("not", 1): (frozenset({ValueType.BOOL}),),
    ("or", 2): (
        frozenset({ValueType.BOOL}),
        frozenset({ValueType.BOOL}),
    ),
    ("or", 3): (
        frozenset({ValueType.BOOL}),
        frozenset({ValueType.BOOL}),
        frozenset({ValueType.BOOL}),
    ),
}

_ENTITY_QUERY_OWNERS = frozenset({"any", "both", "opponent", "self"})
_ENTITY_QUERY_ZONES = frozenset(
    {"active", "bench", "deck", "discard", "hand", "in_play"}
)
_HISTORY_WINDOWS = frozenset({"opponent_last_turn"})
_HISTORY_AGGREGATIONS = frozenset({"exists"})


@dataclass(frozen=True)
class SourceLocation:
    field: str
    start: int
    end: int


@dataclass(frozen=True)
class EffectSource:
    card_id: int
    card_name: str
    component_kind: str
    component_name: str = ""
    component_index: int = 0
    attack_id: int | None = None
    source_row: int | None = None

    @property
    def component_reference(self) -> ComponentReference | None:
        try:
            kind = ComponentKind(self.component_kind)
        except (TypeError, ValueError):
            return None
        return ComponentReference(
            card_id=self.card_id,
            kind=kind,
            component_index=self.component_index,
            attack_id=self.attack_id,
        )

    @property
    def stable_id(self) -> str:
        return component_stable_id(
            card_id=self.card_id,
            kind=self.component_kind,
            component_index=self.component_index,
            attack_id=self.attack_id,
        )


@dataclass(frozen=True)
class Binding:
    name: str
    value_type: ValueType
    may_be_empty: bool = False


@dataclass(frozen=True)
class VarRef:
    binding: str
    value_type: ValueType = ValueType.ANY
    field: str | None = None


@dataclass(frozen=True)
class Literal:
    value: int | bool | str
    value_type: ValueType


@dataclass(frozen=True)
class ValueExpr:
    """Small typed expression tree used for quantities and scalar values."""

    operator: str
    value_type: ValueType
    args: tuple[SemanticValue, ...] = ()


@dataclass(frozen=True)
class Predicate:
    operator: str
    args: tuple[SemanticValue, ...] = ()


@dataclass(frozen=True)
class OpaquePredicate:
    raw_text: str
    source: SourceLocation


@dataclass(frozen=True)
class OpaqueValueExpr:
    raw_text: str
    source: SourceLocation
    value_type: ValueType = ValueType.ANY


@dataclass(frozen=True)
class OpaqueQueryConstraint:
    raw_text: str
    source: SourceLocation


@dataclass(frozen=True)
class EntityQuery:
    entity_kind: EntityKind
    owner: str = "any"
    zones: tuple[str, ...] = ()
    traits: tuple[str, ...] = ()
    constraints: tuple[Predicate | OpaqueQueryConstraint, ...] = ()


@dataclass(frozen=True)
class TargetSpec:
    chooser: Chooser
    min_count: int
    max_count: int | None
    query: EntityQuery
    distinct: bool = True
    ordered: bool = False


@dataclass(frozen=True)
class EventPattern:
    kind: EventKind
    actor: SemanticValue | None = None
    subject: SemanticValue | None = None
    object: SemanticValue | None = None
    source: SemanticValue | None = None
    cause: str = ""
    filters: tuple[Predicate | OpaquePredicate, ...] = ()


@dataclass(frozen=True)
class HistoryQuery:
    pattern: EventPattern
    window: str
    aggregation: str = "exists"


@dataclass(frozen=True)
class UsageLimit:
    count: int
    reset_window: ResetWindow
    scope: UsageScope


@dataclass(frozen=True)
class Lifetime:
    temporal_window: TemporalWindow
    anchor: LifetimeAnchor
    termination_condition: Predicate | OpaquePredicate | None = None


@dataclass(frozen=True)
class ActivationSpec:
    trigger: TriggerKind
    event_pattern: EventPattern | None = None
    prerequisites: Predicate | OpaquePredicate | None = None
    activation_costs: tuple[EffectNode, ...] = ()
    usage_limit: UsageLimit | None = None
    trigger_bindings: tuple[Binding, ...] = ()


@dataclass(frozen=True)
class Operation:
    kind: OperationKind
    target: SemanticValue | None = None
    amount: SemanticValue | None = None
    source: SemanticValue | None = None
    destination: SemanticValue | None = None
    parameters: tuple[tuple[str, SemanticValue], ...] = ()


@dataclass(frozen=True)
class RuleSpec:
    kind: RuleKind
    subject: SemanticValue | None = None
    event_pattern: EventPattern | None = None
    property_name: str = ""
    value: SemanticValue | None = None
    parameters: tuple[tuple[str, SemanticValue], ...] = ()


@dataclass(frozen=True)
class OpaqueRule:
    raw_text: str
    source: SourceLocation


@dataclass(frozen=True)
class NoOpNode:
    reason: str
    kind: NodeKind = field(default=NodeKind.NO_OP, init=False)


@dataclass(frozen=True)
class SequenceNode:
    children: tuple[EffectNode, ...]
    kind: NodeKind = field(default=NodeKind.SEQUENCE, init=False)


@dataclass(frozen=True)
class SimultaneousNode:
    children: tuple[EffectNode, ...]
    kind: NodeKind = field(default=NodeKind.SIMULTANEOUS, init=False)


@dataclass(frozen=True)
class PerformNode:
    operation: Operation
    bind: Binding | None = None
    kind: NodeKind = field(default=NodeKind.PERFORM, init=False)


@dataclass(frozen=True)
class ChooseNode:
    bind: Binding
    target: TargetSpec
    kind: NodeKind = field(default=NodeKind.CHOOSE, init=False)


@dataclass(frozen=True)
class ConditionalNode:
    predicate: Predicate | OpaquePredicate
    then_effect: EffectNode
    else_effect: EffectNode | None = None
    kind: NodeKind = field(default=NodeKind.CONDITIONAL, init=False)


@dataclass(frozen=True)
class OptionalNode:
    chooser: Chooser
    effect: EffectNode
    bind: Binding | None = None
    kind: NodeKind = field(default=NodeKind.OPTIONAL, init=False)


@dataclass(frozen=True)
class ChoiceOption:
    option_id: str
    effect: EffectNode


@dataclass(frozen=True)
class ChoiceNode:
    chooser: Chooser
    min_count: int
    max_count: int
    options: tuple[ChoiceOption, ...]
    bind: Binding | None = None
    kind: NodeKind = field(default=NodeKind.CHOICE, init=False)


@dataclass(frozen=True)
class SampleRandomNode:
    experiment: str
    bind: Binding
    parameters: tuple[tuple[str, SemanticValue], ...] = ()
    kind: NodeKind = field(default=NodeKind.SAMPLE_RANDOM, init=False)


@dataclass(frozen=True)
class ForEachNode:
    collection: SemanticValue
    bind: Binding
    effect: EffectNode
    simultaneous: bool = False
    kind: NodeKind = field(default=NodeKind.FOR_EACH, init=False)


@dataclass(frozen=True)
class AssignNode:
    items: SemanticValue
    destinations: EntityQuery
    bind: Binding
    chooser: Chooser
    kind: NodeKind = field(default=NodeKind.ASSIGN, init=False)


@dataclass(frozen=True)
class CostGateNode:
    costs: tuple[EffectNode, ...]
    effect: EffectNode
    bind: Binding | None = None
    kind: NodeKind = field(default=NodeKind.COST_GATE, init=False)


@dataclass(frozen=True)
class InstallRuleNode:
    rule: RuleSpec | OpaqueRule
    lifetime: Lifetime
    kind: NodeKind = field(default=NodeKind.INSTALL_RULE, init=False)


@dataclass(frozen=True)
class InstallTriggerNode:
    pattern: EventPattern
    effect: EffectNode
    lifetime: Lifetime
    occurrence: str = "any"
    captured_bindings: tuple[tuple[str, SemanticValue], ...] = ()
    trigger_bindings: tuple[Binding, ...] = ()
    kind: NodeKind = field(default=NodeKind.INSTALL_TRIGGER, init=False)


@dataclass(frozen=True)
class InvokeReferencedEffectNode:
    reference: SemanticValue
    mode: str
    cost_policy: str = ""
    source_context_policy: str = ""
    kind: NodeKind = field(default=NodeKind.INVOKE_REFERENCED_EFFECT, init=False)


@dataclass(frozen=True)
class OpaqueEffectNode:
    raw_text: str
    source: SourceLocation
    reason: str
    hints: tuple[str, ...] = ()
    kind: NodeKind = field(default=NodeKind.OPAQUE, init=False)


EffectNode: TypeAlias = (
    NoOpNode
    | SequenceNode
    | SimultaneousNode
    | PerformNode
    | ChooseNode
    | ConditionalNode
    | OptionalNode
    | ChoiceNode
    | SampleRandomNode
    | ForEachNode
    | AssignNode
    | CostGateNode
    | InstallRuleNode
    | InstallTriggerNode
    | InvokeReferencedEffectNode
    | OpaqueEffectNode
)

SemanticValue: TypeAlias = (
    VarRef
    | Literal
    | ValueExpr
    | Predicate
    | OpaquePredicate
    | OpaqueValueExpr
    | EntityQuery
    | TargetSpec
    | EventPattern
    | HistoryQuery
    | str
    | int
    | bool
)


@dataclass(frozen=True)
class SemanticEffect:
    source: EffectSource
    activation: ActivationSpec
    body: EffectNode
    raw_text: str
    schema_version: str = SCHEMA_VERSION
    compiler_version: str = ""
    quality: EffectQuality | None = field(
        default=None,
        compare=False,
        repr=False,
    )

    @property
    def effect_id(self) -> str:
        return self.source.stable_id


@dataclass(frozen=True)
class NodeProvenance:
    node_path: str
    source: SourceLocation
    confidence: Confidence
    parser_rule: str
    warnings: tuple[str, ...] = ()


@dataclass(frozen=True)
class ExtractionReport:
    effect_id: str
    parser_version: str
    overall_confidence: Confidence
    provenance: tuple[NodeProvenance, ...] = ()
    unmatched_spans: tuple[SourceLocation, ...] = ()
    warnings: tuple[str, ...] = ()
    schema_version: str = SCHEMA_VERSION


@dataclass(frozen=True)
class SchemaIssue:
    severity: Severity
    code: str
    path: str
    message: str


def _to_data(value: Any) -> Any:
    if isinstance(value, Enum):
        return value.value
    if is_dataclass(value):
        result = {"_type": value.__class__.__name__}
        for item in fields(value):
            result[item.name] = _to_data(getattr(value, item.name))
        return result
    if isinstance(value, tuple):
        return [_to_data(item) for item in value]
    if isinstance(value, list):
        return [_to_data(item) for item in value]
    if isinstance(value, (set, frozenset)):
        converted = [_to_data(item) for item in value]
        return sorted(
            converted,
            key=lambda item: json.dumps(
                item,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ),
        )
    if isinstance(value, Mapping):
        return {str(key): _to_data(item) for key, item in value.items()}
    return value


def to_data(value: Any) -> Any:
    """Convert IR values into deterministic JSON-compatible data."""

    return _to_data(value)


def canonical_json(value: Any) -> str:
    return json.dumps(to_data(value), ensure_ascii=False, sort_keys=True, separators=(",", ":"))


def canonical_body_json(effect: SemanticEffect) -> str:
    """Canonical effect body excluding activation, identity, text, and provenance."""

    return canonical_json(effect.body)


def canonical_semantics_json(effect: SemanticEffect) -> str:
    """Canonical activation plus body, excluding identity, text, and provenance."""

    return canonical_json({"activation": effect.activation, "body": effect.body})


def replace_refs(value: Any, mapping: dict[str, Any]) -> Any:
    """Rebuild an IR tree with reference strings swapped for other values."""

    if isinstance(value, (VarRef, Binding)):
        return value
    if isinstance(value, str) and not isinstance(value, Enum):
        return mapping.get(value, value)
    if isinstance(value, tuple):
        return tuple(replace_refs(item, mapping) for item in value)
    if is_dataclass(value) and not isinstance(value, type):
        changes = {}
        for field_info in fields(value):
            if not field_info.init:
                continue
            old = getattr(value, field_info.name)
            new = replace_refs(old, mapping)
            if new is not old:
                changes[field_info.name] = new
        if changes:
            import dataclasses as _dataclasses

            return _dataclasses.replace(value, **changes)
        return value
    return value


def walk_nodes(node: EffectNode):
    yield node
    if isinstance(node, (SequenceNode, SimultaneousNode)):
        for child in node.children:
            yield from walk_nodes(child)
    elif isinstance(node, ConditionalNode):
        yield from walk_nodes(node.then_effect)
        if node.else_effect is not None:
            yield from walk_nodes(node.else_effect)
    elif isinstance(node, OptionalNode):
        yield from walk_nodes(node.effect)
    elif isinstance(node, ChoiceNode):
        for option in node.options:
            yield from walk_nodes(option.effect)
    elif isinstance(node, ForEachNode):
        yield from walk_nodes(node.effect)
    elif isinstance(node, CostGateNode):
        for cost in node.costs:
            yield from walk_nodes(cost)
        yield from walk_nodes(node.effect)
    elif isinstance(node, InstallTriggerNode):
        yield from walk_nodes(node.effect)


def opaque_node_count(node: EffectNode) -> int:
    return sum(isinstance(item, OpaqueEffectNode) for item in walk_nodes(node))


def opaque_fragment_count(value: Any) -> int:
    """Count every unresolved node/value/predicate/query/rule in an IR value."""

    opaque_types = (
        OpaqueEffectNode,
        OpaquePredicate,
        OpaqueValueExpr,
        OpaqueQueryConstraint,
        OpaqueRule,
    )
    if isinstance(value, opaque_types):
        return 1
    if is_dataclass(value):
        return sum(
            opaque_fragment_count(getattr(value, item.name))
            for item in fields(value)
        )
    if isinstance(value, (tuple, list)):
        return sum(opaque_fragment_count(item) for item in value)
    if isinstance(value, Mapping):
        return sum(opaque_fragment_count(item) for item in value.values())
    return 0


def iter_opaque_fragments(value: Any, path: str = ""):
    """Yield ``(path, fragment)`` for every unresolved semantic fragment."""

    opaque_types = (
        OpaqueEffectNode,
        OpaquePredicate,
        OpaqueValueExpr,
        OpaqueQueryConstraint,
        OpaqueRule,
    )
    if isinstance(value, opaque_types):
        yield path, value
        return
    if is_dataclass(value):
        for item in fields(value):
            child_path = f"{path}.{item.name}" if path else item.name
            yield from iter_opaque_fragments(getattr(value, item.name), child_path)
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            yield from iter_opaque_fragments(item, f"{path}[{index}]")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            yield from iter_opaque_fragments(item, child_path)


def _binding_type_compatible(actual: ValueType, expected: ValueType) -> bool:
    return actual == expected or actual == ValueType.ANY or expected == ValueType.ANY


def _semantic_value_type(value: Any) -> ValueType | None:
    if isinstance(value, (Literal, VarRef, ValueExpr, OpaqueValueExpr)):
        return value.value_type if isinstance(value.value_type, ValueType) else None
    if isinstance(value, (Predicate, OpaquePredicate, HistoryQuery)):
        return ValueType.BOOL
    if isinstance(value, (EntityQuery, TargetSpec)):
        return ValueType.ENTITY_SET
    if isinstance(value, bool):
        return ValueType.BOOL
    if isinstance(value, int):
        return ValueType.INT
    if isinstance(value, str):
        return ValueType.STRING
    return None


def _validate_argument_types(
    arguments: tuple[Any, ...],
    expected_types: tuple[frozenset[ValueType], ...] | None,
    issues: list[SchemaIssue],
    path: str,
) -> None:
    if expected_types is None:
        return
    for index, (argument, allowed) in enumerate(zip(arguments, expected_types)):
        actual = _semantic_value_type(argument)
        if actual is not None and actual != ValueType.ANY and actual not in allowed:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_argument_type",
                    f"{path}.args[{index}]",
                    f"expected one of {sorted(item.value for item in allowed)}, "
                    f"got {actual.value}",
                )
            )


def _validate_enum_member(
    value: Any,
    expected: type[Enum],
    issues: list[SchemaIssue],
    path: str,
) -> None:
    if not isinstance(value, expected):
        issues.append(
            SchemaIssue(
                Severity.ERROR,
                "invalid_enum_member",
                path,
                f"expected {expected.__name__}, got {value!r}",
            )
        )


def _validate_named_values(
    values: Any,
    scope: dict[str, Binding],
    issues: list[SchemaIssue],
    path: str,
) -> None:
    if not isinstance(values, tuple):
        issues.append(
            SchemaIssue(
                Severity.ERROR,
                "invalid_parameter_collection",
                path,
                "named values must be a tuple of (name, value) pairs",
            )
        )
        return
    names: list[str] = []
    for index, entry in enumerate(values):
        entry_path = f"{path}[{index}]"
        if not isinstance(entry, tuple) or len(entry) != 2:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_parameter_entry",
                    entry_path,
                    "named value must be a (name, value) pair",
                )
            )
            continue
        name, item = entry
        if not isinstance(name, str) or not name:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_parameter_name",
                    entry_path,
                    "parameter names must be non-empty strings",
                )
            )
        else:
            names.append(name)
        _validate_value(item, scope, issues, f"{entry_path}.value")
    if len(names) != len(set(names)):
        issues.append(
            SchemaIssue(
                Severity.ERROR,
                "duplicate_parameter",
                path,
                "parameter names must be unique",
            )
        )


def _validate_value(
    value: Any,
    scope: dict[str, Binding],
    issues: list[SchemaIssue],
    path: str,
) -> None:
    if isinstance(value, SourceLocation):
        valid_offsets = (
            isinstance(value.start, int)
            and not isinstance(value.start, bool)
            and isinstance(value.end, int)
            and not isinstance(value.end, bool)
        )
        if not valid_offsets or value.start < 0 or value.end < value.start:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_source_span",
                    path,
                    "source span must satisfy 0 <= start <= end",
                )
            )
        if not isinstance(value.field, str) or not value.field:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_source_field",
                    path,
                    "source field cannot be empty",
                )
            )
        return
    if isinstance(value, Literal):
        _validate_enum_member(
            value.value_type,
            ValueType,
            issues,
            f"{path}.value_type",
        )
        valid_literal = (
            value.value_type == ValueType.BOOL
            and isinstance(value.value, bool)
        ) or (
            value.value_type == ValueType.INT
            and isinstance(value.value, int)
            and not isinstance(value.value, bool)
        ) or (
            value.value_type == ValueType.STRING
            and isinstance(value.value, str)
        )
        if not valid_literal:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "literal_type_mismatch",
                    path,
                    f"{value.value!r} does not match {value.value_type!r}",
                )
            )
        return
    if isinstance(value, Binding):
        if not isinstance(value.name, str) or not value.name:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_binding_name",
                    path,
                    "binding name cannot be empty",
                )
            )
        _validate_enum_member(
            value.value_type,
            ValueType,
            issues,
            f"{path}.value_type",
        )
        if not isinstance(value.may_be_empty, bool):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_binding_optional_flag",
                    f"{path}.may_be_empty",
                    "may_be_empty must be boolean",
                )
            )
        return
    if isinstance(value, VarRef):
        if not isinstance(value.binding, str) or not value.binding:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_variable_name",
                    path,
                    "variable reference cannot be empty",
                )
            )
            return
        _validate_enum_member(
            value.value_type,
            ValueType,
            issues,
            f"{path}.value_type",
        )
        if value.field is not None and not isinstance(value.field, str):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_variable_field",
                    f"{path}.field",
                    "variable field must be a string or None",
                )
            )
        binding = scope.get(value.binding)
        if binding is None:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "unbound_variable",
                    path,
                    f"binding {value.binding!r} is not in scope",
                )
            )
        elif (
            isinstance(value.value_type, ValueType)
            and not _binding_type_compatible(binding.value_type, value.value_type)
        ):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "binding_type_mismatch",
                    path,
                    f"{value.binding!r} has type {binding.value_type.value}, "
                    f"not {value.value_type.value}",
                )
            )
        return
    if isinstance(value, ValueExpr):
        _validate_enum_member(
            value.value_type,
            ValueType,
            issues,
            f"{path}.value_type",
        )
        if not isinstance(value.args, tuple):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_expression_arguments",
                    f"{path}.args",
                    "expression arguments must be a tuple",
                )
            )
            return
        signature = (value.operator, value.value_type, len(value.args))
        if signature not in _VALUE_EXPR_SIGNATURES:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_value_expression_signature",
                    path,
                    "unknown operator, result type, or argument count: "
                    f"{signature!r}",
                )
            )
        _validate_argument_types(
            value.args,
            _VALUE_EXPR_ARGUMENT_TYPES.get(
                (value.operator, len(value.args))
            ),
            issues,
            path,
        )
        for index, argument in enumerate(value.args):
            _validate_value(
                argument,
                scope,
                issues,
                f"{path}.args[{index}]",
            )
        return
    if isinstance(value, Predicate):
        if not isinstance(value.args, tuple):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_predicate_arguments",
                    f"{path}.args",
                    "predicate arguments must be a tuple",
                )
            )
            return
        signature = (value.operator, len(value.args))
        if signature not in _PREDICATE_SIGNATURES:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_predicate_signature",
                    path,
                    f"unknown predicate or argument count: {signature!r}",
                )
            )
        _validate_argument_types(
            value.args,
            _PREDICATE_ARGUMENT_TYPES.get(
                (value.operator, len(value.args))
            ),
            issues,
            path,
        )
        for index, argument in enumerate(value.args):
            _validate_value(
                argument,
                scope,
                issues,
                f"{path}.args[{index}]",
            )
        return
    if isinstance(value, EntityQuery):
        _validate_enum_member(
            value.entity_kind,
            EntityKind,
            issues,
            f"{path}.entity_kind",
        )
        if not isinstance(value.owner, str) or value.owner not in _ENTITY_QUERY_OWNERS:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "unknown_query_owner",
                    f"{path}.owner",
                    f"unknown entity-query owner {value.owner!r}",
                )
            )
        for index, zone in enumerate(value.zones):
            if zone not in _ENTITY_QUERY_ZONES:
                issues.append(
                    SchemaIssue(
                        Severity.ERROR,
                        "unknown_query_zone",
                        f"{path}.zones[{index}]",
                        f"unknown entity-query zone {zone!r}",
                    )
                )
        for index, trait in enumerate(value.traits):
            if not isinstance(trait, str) or not trait:
                issues.append(
                    SchemaIssue(
                        Severity.ERROR,
                        "invalid_query_trait",
                        f"{path}.traits[{index}]",
                        "query traits must be non-empty strings",
                    )
                )
        for index, constraint in enumerate(value.constraints):
            if not isinstance(
                constraint,
                (Predicate, OpaqueQueryConstraint),
            ):
                issues.append(
                    SchemaIssue(
                        Severity.ERROR,
                        "invalid_query_constraint",
                        f"{path}.constraints[{index}]",
                        "query constraints must be predicates",
                    )
                )
            _validate_value(
                constraint,
                scope,
                issues,
                f"{path}.constraints[{index}]",
            )
        return
    if isinstance(value, TargetSpec):
        _validate_enum_member(
            value.chooser,
            Chooser,
            issues,
            f"{path}.chooser",
        )
        valid_min = (
            isinstance(value.min_count, int)
            and not isinstance(value.min_count, bool)
        )
        valid_max = (
            value.max_count is None
            or (
                isinstance(value.max_count, int)
                and not isinstance(value.max_count, bool)
            )
        )
        if (
            not valid_min
            or not valid_max
            or value.min_count < 0
            or (
                value.max_count is not None
                and value.max_count < value.min_count
            )
        ):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_target_cardinality",
                    path,
                    "target count must satisfy 0 <= min_count <= max_count",
                )
            )
        _validate_value(value.query, scope, issues, f"{path}.query")
        return
    if isinstance(value, EventPattern):
        _validate_enum_member(
            value.kind,
            EventKind,
            issues,
            f"{path}.kind",
        )
        if not isinstance(value.cause, str):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_event_cause",
                    f"{path}.cause",
                    "event cause must be a string",
                )
            )
        for field_name in ("actor", "subject", "object", "source"):
            _validate_value(
                getattr(value, field_name),
                scope,
                issues,
                f"{path}.{field_name}",
            )
        for index, predicate in enumerate(value.filters):
            if not isinstance(predicate, (Predicate, OpaquePredicate)):
                issues.append(
                    SchemaIssue(
                        Severity.ERROR,
                        "invalid_event_filter",
                        f"{path}.filters[{index}]",
                        "event filters must be predicates",
                    )
                )
            _validate_value(
                predicate,
                scope,
                issues,
                f"{path}.filters[{index}]",
            )
        return
    if isinstance(value, UsageLimit):
        _validate_enum_member(
            value.reset_window,
            ResetWindow,
            issues,
            f"{path}.reset_window",
        )
        _validate_enum_member(
            value.scope,
            UsageScope,
            issues,
            f"{path}.scope",
        )
        if (
            not isinstance(value.count, int)
            or isinstance(value.count, bool)
            or value.count <= 0
        ):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "invalid_usage_count",
                    f"{path}.count",
                    "usage count must be positive",
                )
            )
        return
    if isinstance(value, Lifetime):
        _validate_enum_member(
            value.temporal_window,
            TemporalWindow,
            issues,
            f"{path}.temporal_window",
        )
        _validate_enum_member(
            value.anchor,
            LifetimeAnchor,
            issues,
            f"{path}.anchor",
        )
        _validate_value(
            value.termination_condition,
            scope,
            issues,
            f"{path}.termination_condition",
        )
        return
    if isinstance(value, HistoryQuery):
        if value.window not in _HISTORY_WINDOWS:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "unknown_history_window",
                    f"{path}.window",
                    f"unknown history window {value.window!r}",
                )
            )
        if value.aggregation not in _HISTORY_AGGREGATIONS:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "unknown_history_aggregation",
                    f"{path}.aggregation",
                    f"unknown history aggregation {value.aggregation!r}",
                )
            )
        _validate_value(value.pattern, scope, issues, f"{path}.pattern")
        return
    if isinstance(value, (Operation, RuleSpec)):
        _validate_enum_member(
            value.kind,
            OperationKind if isinstance(value, Operation) else RuleKind,
            issues,
            f"{path}.kind",
        )
        for item in fields(value):
            if item.name in {"kind", "parameters"}:
                continue
            _validate_value(
                getattr(value, item.name),
                scope,
                issues,
                f"{path}.{item.name}",
            )
        _validate_named_values(
            value.parameters,
            scope,
            issues,
            f"{path}.parameters",
        )
        return
    if isinstance(value, (OpaquePredicate, OpaqueValueExpr, OpaqueQueryConstraint, OpaqueRule)):
        _validate_value(value.source, scope, issues, f"{path}.source")
        issues.append(
            SchemaIssue(
                Severity.WARNING,
                "opaque_fragment",
                path,
                f"{value.__class__.__name__} preserves unresolved semantics",
            )
        )
        return
    if is_dataclass(value):
        for item in fields(value):
            _validate_value(getattr(value, item.name), scope, issues, f"{path}.{item.name}")
    elif isinstance(value, (tuple, list)):
        for index, item in enumerate(value):
            _validate_value(item, scope, issues, f"{path}[{index}]")
    elif isinstance(value, Mapping):
        for key, item in value.items():
            _validate_value(item, scope, issues, f"{path}.{key}")


def _add_binding(
    binding: Binding | None,
    scope: dict[str, Binding],
    issues: list[SchemaIssue],
    path: str,
) -> None:
    if binding is None:
        return
    _validate_value(binding, scope, issues, path)
    if (
        not isinstance(binding.name, str)
        or not binding.name
        or not isinstance(binding.value_type, ValueType)
        or not isinstance(binding.may_be_empty, bool)
    ):
        return
    if binding.name in scope:
        issues.append(
            SchemaIssue(
                Severity.ERROR,
                "duplicate_binding",
                path,
                f"binding {binding.name!r} already exists in this scope",
            )
        )
        return
    scope[binding.name] = binding


def _validate_node(
    node: EffectNode,
    scope: dict[str, Binding],
    issues: list[SchemaIssue],
    path: str,
) -> dict[str, Binding]:
    current = dict(scope)
    if isinstance(node, SequenceNode):
        if not node.children:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_sequence",
                    path,
                    "sequence must contain at least one child",
                )
            )
        for index, child in enumerate(node.children):
            current = _validate_node(child, current, issues, f"{path}.children[{index}]")
        return current
    if isinstance(node, NoOpNode):
        return current
    if isinstance(node, SimultaneousNode):
        if not node.children:
            issues.append(SchemaIssue(Severity.ERROR, "empty_simultaneous", path, "no children"))
        base_scope = dict(current)
        produced: dict[str, Binding] = {}
        for index, child in enumerate(node.children):
            inner = _validate_node(
                child,
                dict(base_scope),
                issues,
                f"{path}.children[{index}]",
            )
            for name, binding in inner.items():
                if name in base_scope:
                    continue
                if name in produced:
                    issues.append(
                        SchemaIssue(
                            Severity.ERROR,
                            "duplicate_simultaneous_binding",
                            f"{path}.children[{index}]",
                            f"binding {name!r} is produced by multiple simultaneous children",
                        )
                    )
                else:
                    produced[name] = binding
        current.update(produced)
        return current
    if isinstance(node, PerformNode):
        _validate_value(node.operation, current, issues, f"{path}.operation")
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, ChooseNode):
        _validate_value(node.target, current, issues, f"{path}.target")
        expected = ValueType.ENTITY_SET if node.target.min_count != 1 or node.target.max_count != 1 else ValueType.ANY
        if expected == ValueType.ENTITY_SET and node.bind.value_type != ValueType.ENTITY_SET:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "choice_binding_not_collection",
                    f"{path}.bind",
                    "a variable-cardinality choice must bind ENTITY_SET",
                )
            )
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, ConditionalNode):
        _validate_value(node.predicate, current, issues, f"{path}.predicate")
        then_scope = _validate_node(node.then_effect, dict(current), issues, f"{path}.then")
        else_scope = (
            _validate_node(node.else_effect, dict(current), issues, f"{path}.else")
            if node.else_effect is not None
            else dict(current)
        )
        branch_names = (set(then_scope) | set(else_scope)) - set(current)
        for name in sorted(branch_names):
            then_binding = then_scope.get(name)
            else_binding = else_scope.get(name)
            bindings = tuple(
                binding
                for binding in (then_binding, else_binding)
                if binding is not None
            )
            value_types = {binding.value_type for binding in bindings}
            compatible_types = (
                len(value_types) <= 1
                or ValueType.ANY in value_types
            )
            if not compatible_types:
                issues.append(
                    SchemaIssue(
                        Severity.ERROR,
                        "branch_binding_type_mismatch",
                        path,
                        f"binding {name!r} has incompatible branch types "
                        f"{sorted(item.value for item in value_types)}",
                    )
                )
            selected_type = next(
                (
                    binding.value_type
                    for binding in bindings
                    if binding.value_type != ValueType.ANY
                ),
                ValueType.ANY,
            )
            current[name] = Binding(
                name,
                selected_type,
                may_be_empty=(
                    then_binding is None
                    or else_binding is None
                    or any(binding.may_be_empty for binding in bindings)
                ),
            )
        return current
    if isinstance(node, OptionalNode):
        _validate_enum_member(
            node.chooser,
            Chooser,
            issues,
            f"{path}.chooser",
        )
        inner = _validate_node(node.effect, dict(current), issues, f"{path}.effect")
        # Bindings created inside an optional effect stay visible to later
        # siblings, but may be empty when the player declines the option.
        for name, binding in inner.items():
            if name not in current:
                current[name] = Binding(binding.name, binding.value_type, may_be_empty=True)
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, ChoiceNode):
        _validate_enum_member(
            node.chooser,
            Chooser,
            issues,
            f"{path}.chooser",
        )
        valid_cardinality = (
            isinstance(node.min_count, int)
            and not isinstance(node.min_count, bool)
            and isinstance(node.max_count, int)
            and not isinstance(node.max_count, bool)
        )
        if (
            not valid_cardinality
            or node.min_count < 0
            or node.max_count < node.min_count
            or node.max_count > len(node.options)
        ):
            issues.append(SchemaIssue(Severity.ERROR, "invalid_cardinality", path, "invalid choice count"))
        if not node.options:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_choice",
                    path,
                    "choice must contain at least one option",
                )
            )
        option_ids = [option.option_id for option in node.options]
        if any(not option_id for option_id in option_ids):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_choice_option_id",
                    path,
                    "choice option IDs cannot be empty",
                )
            )
        if len(option_ids) != len(set(option_ids)):
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "duplicate_choice_option_id",
                    path,
                    "choice option IDs must be unique",
                )
            )
        for index, option in enumerate(node.options):
            _validate_node(option.effect, dict(current), issues, f"{path}.options[{index}]")
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, SampleRandomNode):
        if not isinstance(node.experiment, str) or not node.experiment:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_random_experiment",
                    f"{path}.experiment",
                    "random experiment must be named",
                )
            )
        _validate_named_values(
            node.parameters,
            current,
            issues,
            f"{path}.parameters",
        )
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, ForEachNode):
        _validate_value(node.collection, current, issues, f"{path}.collection")
        inner = dict(current)
        _add_binding(node.bind, inner, issues, f"{path}.bind")
        result = _validate_node(node.effect, inner, issues, f"{path}.effect")
        for name, binding in result.items():
            if name not in current and name != node.bind.name:
                current[name] = Binding(
                    binding.name, binding.value_type, may_be_empty=True
                )
        return current
    if isinstance(node, AssignNode):
        _validate_enum_member(
            node.chooser,
            Chooser,
            issues,
            f"{path}.chooser",
        )
        _validate_value(node.items, current, issues, f"{path}.items")
        _validate_value(node.destinations, current, issues, f"{path}.destinations")
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, CostGateNode):
        if not node.costs:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_cost_gate",
                    path,
                    "cost gate must contain at least one cost",
                )
            )
        inner = dict(current)
        for index, cost in enumerate(node.costs):
            inner = _validate_node(cost, inner, issues, f"{path}.costs[{index}]")
        _validate_node(node.effect, inner, issues, f"{path}.effect")
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, InstallRuleNode):
        _validate_value(node.rule, current, issues, f"{path}.rule")
        _validate_value(node.lifetime, current, issues, f"{path}.lifetime")
        return current
    if isinstance(node, InstallTriggerNode):
        _validate_value(node.pattern, current, issues, f"{path}.pattern")
        if not isinstance(node.occurrence, str) or not node.occurrence:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_trigger_occurrence",
                    f"{path}.occurrence",
                    "trigger occurrence must be named",
                )
            )
        _validate_named_values(
            node.captured_bindings,
            current,
            issues,
            f"{path}.captured",
        )
        inner = dict(current)
        for binding in node.trigger_bindings:
            _add_binding(binding, inner, issues, f"{path}.trigger_bindings")
        _validate_node(node.effect, inner, issues, f"{path}.effect")
        return current
    if isinstance(node, InvokeReferencedEffectNode):
        _validate_value(node.reference, current, issues, f"{path}.reference")
        if not isinstance(node.mode, str) or not node.mode:
            issues.append(
                SchemaIssue(
                    Severity.ERROR,
                    "empty_reference_mode",
                    f"{path}.mode",
                    "referenced effect invocation mode must be named",
                )
            )
        return current
    if isinstance(node, OpaqueEffectNode):
        _validate_value(node.source, current, issues, f"{path}.source")
        issues.append(
            SchemaIssue(
                Severity.WARNING,
                "opaque_effect",
                path,
                node.reason,
            )
        )
        return current
    issues.append(SchemaIssue(Severity.ERROR, "unknown_node", path, repr(node)))
    return current


def validate_effect(effect: SemanticEffect) -> tuple[SchemaIssue, ...]:
    """Type/scope-check one semantic effect without executing it."""

    issues: list[SchemaIssue] = []
    _validate_enum_member(
        effect.activation.trigger,
        TriggerKind,
        issues,
        "activation.trigger",
    )
    scope: dict[str, Binding] = {}
    for binding in effect.activation.trigger_bindings:
        _add_binding(binding, scope, issues, "activation.trigger_bindings")
    _validate_value(effect.activation.event_pattern, scope, issues, "activation.event_pattern")
    _validate_value(effect.activation.prerequisites, scope, issues, "activation.prerequisites")
    _validate_value(effect.activation.usage_limit, scope, issues, "activation.usage_limit")
    for index, cost in enumerate(effect.activation.activation_costs):
        scope = _validate_node(cost, scope, issues, f"activation.costs[{index}]")
    _validate_node(effect.body, scope, issues, "body")
    return tuple(issues)


__all__ = [
    "ActivationSpec",
    "AssignNode",
    "Binding",
    "ChoiceNode",
    "ChoiceOption",
    "Chooser",
    "CompilationStatus",
    "Confidence",
    "ConditionalNode",
    "CostGateNode",
    "EffectNode",
    "EffectQuality",
    "EffectSource",
    "EntityKind",
    "EntityQuery",
    "EventKind",
    "EventPattern",
    "ExtractionReport",
    "ForEachNode",
    "HistoryQuery",
    "InstallRuleNode",
    "InstallTriggerNode",
    "InvokeReferencedEffectNode",
    "iter_opaque_fragments",
    "Lifetime",
    "LifetimeAnchor",
    "Literal",
    "NodeKind",
    "NoOpNode",
    "NodeProvenance",
    "OpaqueEffectNode",
    "OpaquePredicate",
    "OpaqueQueryConstraint",
    "OpaqueRule",
    "OpaqueValueExpr",
    "Operation",
    "OperationKind",
    "OptionalNode",
    "PerformNode",
    "Predicate",
    "ResetWindow",
    "RuleKind",
    "RuleSpec",
    "SCHEMA_VERSION",
    "SampleRandomNode",
    "SchemaIssue",
    "SemanticEffect",
    "SequenceNode",
    "Severity",
    "SimultaneousNode",
    "SourceLocation",
    "TargetSpec",
    "TemporalWindow",
    "TriggerKind",
    "UsageLimit",
    "UsageScope",
    "ValueExpr",
    "ValueType",
    "VarRef",
    "canonical_body_json",
    "canonical_json",
    "canonical_semantics_json",
    "opaque_fragment_count",
    "opaque_node_count",
    "to_data",
    "validate_effect",
    "walk_nodes",
]
