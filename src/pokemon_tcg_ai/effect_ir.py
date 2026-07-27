"""Canonical, non-executable representation for Pokémon card effects.

The classes in this module describe what printed effects mean.  They do not
decide legality, resolve the game, value an action, or reproduce CABT.  The IR
is deliberately able to retain partially understood effects through typed
opaque nodes so corpus coverage can be measured honestly.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field, fields, is_dataclass
from enum import Enum
from typing import Any, TypeAlias


SCHEMA_VERSION = "effect-ir.v1"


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
    def stable_id(self) -> str:
        if self.attack_id is not None:
            return f"card:{self.card_id}:attack-id:{self.attack_id}"
        return (
            f"card:{self.card_id}:{self.component_kind}:"
            f"{self.component_index}"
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
    if isinstance(value, dict):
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
    if isinstance(value, dict):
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
    elif isinstance(value, dict):
        for key, item in value.items():
            child_path = f"{path}.{key}" if path else str(key)
            yield from iter_opaque_fragments(item, child_path)


def _binding_type_compatible(actual: ValueType, expected: ValueType) -> bool:
    return actual == expected or actual == ValueType.ANY or expected == ValueType.ANY


def _validate_value(
    value: Any,
    scope: dict[str, Binding],
    issues: list[SchemaIssue],
    path: str,
) -> None:
    if isinstance(value, VarRef):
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
        elif not _binding_type_compatible(binding.value_type, value.value_type):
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
    if isinstance(value, (OpaquePredicate, OpaqueValueExpr, OpaqueQueryConstraint, OpaqueRule)):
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
    elif isinstance(value, dict):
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
        for index, child in enumerate(node.children):
            current = _validate_node(child, current, issues, f"{path}.children[{index}]")
        return current
    if isinstance(node, NoOpNode):
        return current
    if isinstance(node, SimultaneousNode):
        if not node.children:
            issues.append(SchemaIssue(Severity.ERROR, "empty_simultaneous", path, "no children"))
        for index, child in enumerate(node.children):
            inner = _validate_node(child, dict(current), issues, f"{path}.children[{index}]")
            for name, binding in inner.items():
                if name not in current:
                    current[name] = binding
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
            else {}
        )
        # Bindings created in a branch remain visible afterwards but may be
        # empty when that branch did not execute.
        for scope_map in (then_scope, else_scope):
            for name, binding in scope_map.items():
                if name not in current:
                    current[name] = Binding(
                        binding.name, binding.value_type, may_be_empty=True
                    )
        return current
    if isinstance(node, OptionalNode):
        inner = _validate_node(node.effect, dict(current), issues, f"{path}.effect")
        # Bindings created inside an optional effect stay visible to later
        # siblings, but may be empty when the player declines the option.
        for name, binding in inner.items():
            if name not in current:
                current[name] = Binding(binding.name, binding.value_type, may_be_empty=True)
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, ChoiceNode):
        if node.min_count < 0 or node.max_count < node.min_count:
            issues.append(SchemaIssue(Severity.ERROR, "invalid_cardinality", path, "invalid choice count"))
        for index, option in enumerate(node.options):
            _validate_node(option.effect, dict(current), issues, f"{path}.options[{index}]")
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, SampleRandomNode):
        _validate_value(node.parameters, current, issues, f"{path}.parameters")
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
        _validate_value(node.items, current, issues, f"{path}.items")
        _validate_value(node.destinations, current, issues, f"{path}.destinations")
        _add_binding(node.bind, current, issues, f"{path}.bind")
        return current
    if isinstance(node, CostGateNode):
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
        _validate_value(node.captured_bindings, current, issues, f"{path}.captured")
        inner = dict(current)
        for binding in node.trigger_bindings:
            _add_binding(binding, inner, issues, f"{path}.trigger_bindings")
        _validate_node(node.effect, inner, issues, f"{path}.effect")
        return current
    if isinstance(node, InvokeReferencedEffectNode):
        _validate_value(node.reference, current, issues, f"{path}.reference")
        return current
    if isinstance(node, OpaqueEffectNode):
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
    scope: dict[str, Binding] = {}
    for binding in effect.activation.trigger_bindings:
        _add_binding(binding, scope, issues, "activation.trigger_bindings")
    _validate_value(effect.activation.event_pattern, scope, issues, "activation.event_pattern")
    _validate_value(effect.activation.prerequisites, scope, issues, "activation.prerequisites")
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
