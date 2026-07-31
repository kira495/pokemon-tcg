"""Versioned mechanic-role extraction from definitions and descriptive IR.

Roles are strategic annotations only.  They do not execute an effect, decide
legality, or claim that a capability is usable in the current state.
"""

from __future__ import annotations

from dataclasses import fields, is_dataclass
from enum import Enum
from typing import Any, Iterable

from ..component_identity import ComponentKind, ComponentReference
from ..effects.ir import (
    CompilationStatus,
    CostGateNode,
    EffectNode,
    EntityQuery,
    EventKind,
    InstallRuleNode,
    Literal,
    NoOpNode,
    Operation,
    OperationKind,
    PerformNode,
    RuleKind,
    RuleSpec,
    SemanticEffect,
    TargetSpec,
    ValueExpr,
    iter_opaque_fragments,
    walk_nodes,
)
from ..models import CardDefinition, PrintedDamageKind
from .contracts import (
    MechanicRole,
    MechanicRoleEvidence,
    RolePolarity,
    SemanticSupport,
)


MECHANIC_ONTOLOGY_VERSION = "mechanic-role.v3"


_SUPPORT_BY_COMPILATION_STATUS = {
    CompilationStatus.EXACT: SemanticSupport.EXACT,
    CompilationStatus.PARTIAL: SemanticSupport.PARTIAL,
    CompilationStatus.OPAQUE: SemanticSupport.OPAQUE,
    CompilationStatus.SCHEMA_ERROR: SemanticSupport.SCHEMA_ERROR,
}

_CONFIDENCE_BY_SUPPORT = {
    SemanticSupport.EXACT: 1.0,
    SemanticSupport.PARTIAL: 0.65,
    SemanticSupport.OPAQUE: 0.0,
    SemanticSupport.SCHEMA_ERROR: 0.0,
    SemanticSupport.UNASSESSED: 0.5,
}


def _component_reference(effect: SemanticEffect) -> ComponentReference:
    reference = effect.source.component_reference
    if reference is not None:
        return reference
    return ComponentReference(
        card_id=effect.source.card_id,
        kind=ComponentKind.UNKNOWN,
        component_index=effect.source.component_index,
        attack_id=effect.source.attack_id,
    )


def _semantic_support(
    effect: SemanticEffect,
    *,
    has_opaque: bool,
) -> SemanticSupport:
    if effect.quality is None:
        return (
            SemanticSupport.OPAQUE
            if has_opaque
            else SemanticSupport.UNASSESSED
        )
    support = _SUPPORT_BY_COMPILATION_STATUS[effect.quality.status]
    if has_opaque and support == SemanticSupport.EXACT:
        return SemanticSupport.PARTIAL
    return support


def _semantic_strings(value: Any) -> tuple[str, ...]:
    found: list[str] = []

    def visit(item: Any) -> None:
        if item is None:
            return
        if isinstance(item, Literal):
            visit(item.value)
            return
        if isinstance(item, Enum):
            visit(item.value)
            return
        if isinstance(item, str):
            found.append(item.lower())
            return
        if isinstance(item, bool):
            found.append("true" if item else "false")
            return
        if isinstance(item, int):
            found.append(str(item))
            return
        if is_dataclass(item):
            for item_field in fields(item):
                visit(getattr(item, item_field.name))
            return
        if isinstance(item, dict):
            for key, nested in item.items():
                visit(key)
                visit(nested)
            return
        if isinstance(item, (tuple, list, set, frozenset)):
            for nested in item:
                visit(nested)

    visit(value)
    return tuple(found)


def _contains(value: Any, *fragments: str) -> bool:
    strings = _semantic_strings(value)
    return any(
        fragment.lower() in item
        for fragment in fragments
        for item in strings
    )


def _simple_label(value: Any) -> str | None:
    if isinstance(value, Literal):
        return str(value.value).lower()
    if isinstance(value, Enum):
        return str(value.value).lower()
    if isinstance(value, (str, int, bool)):
        return str(value).lower()
    return None


def _parameter_value(
    parameters: tuple[tuple[str, Any], ...],
    name: str,
) -> Any:
    return next(
        (value for key, value in parameters if key == name),
        None,
    )


def _query(value: Any) -> EntityQuery | None:
    if isinstance(value, TargetSpec):
        return value.query
    return value if isinstance(value, EntityQuery) else None


def _owner(value: Any) -> str:
    query = _query(value)
    if query is not None:
        return query.owner
    strings = _semantic_strings(value)
    if any(
        item in {"both", "each_player"}
        or item.startswith("both_")
        or ("both" in item and "opponent" in item)
        for item in strings
    ):
        return "both"
    if any("opponent" in item or "defending" in item for item in strings):
        return "opponent"
    if any(
        "self" in item
        or "source_pokemon" in item
        or "attacking_pokemon" in item
        for item in strings
    ):
        return "self"
    return "unknown"


def _zones(value: Any) -> tuple[str, ...]:
    query = _query(value)
    return tuple(query.zones) if query is not None else ()


def _chooser(value: Any) -> str | None:
    if isinstance(value, TargetSpec):
        return value.chooser.value
    return None


def _filter_traits(operation: Operation) -> tuple[str, ...]:
    value = _parameter_value(operation.parameters, "filter")
    query = _query(value)
    return tuple(query.traits) if query is not None else ()


def _polarity_for(
    role: MechanicRole,
    *,
    owner: str,
    self_cost: bool = False,
) -> RolePolarity:
    if role == MechanicRole.UNKNOWN_EFFECT:
        return RolePolarity.UNKNOWN
    if self_cost:
        return RolePolarity.SELF_COST
    if owner == "both":
        return RolePolarity.SYMMETRIC
    if owner == "opponent":
        if role in {
            MechanicRole.GUST,
            MechanicRole.STATUS,
            MechanicRole.HAND_DISRUPTION,
            MechanicRole.DECK_DISRUPTION,
            MechanicRole.ATTACK_LOCK,
            MechanicRole.ABILITY_LOCK,
            MechanicRole.MOVEMENT_LOCK,
            MechanicRole.RESOURCE_DENIAL,
            MechanicRole.DEVOLUTION,
            MechanicRole.DIRECT_KNOCKOUT,
            MechanicRole.SPREAD_DAMAGE,
            MechanicRole.DAMAGE_COUNTER_PLACEMENT,
            MechanicRole.ATTACK_DAMAGE,
            MechanicRole.ATTACK_SCALING,
            MechanicRole.DAMAGE_MODIFICATION,
            MechanicRole.DISCARD_EFFECT,
            MechanicRole.LOOK_OR_REORDER,
        }:
            return RolePolarity.OPPONENT_PRESSURE
        return RolePolarity.SELF_COST
    return RolePolarity.BENEFICIAL


def _base_parameters(
    *,
    semantic_kind: str,
    semantic_name: str,
    target: Any = None,
    source: Any = None,
    destination: Any = None,
) -> dict[str, str]:
    result = {
        "semantic_kind": semantic_kind,
        "semantic_name": semantic_name,
    }
    target_owner = _owner(target)
    if target_owner != "unknown":
        result["target_owner"] = target_owner
    target_zones = _zones(target)
    if target_zones:
        result["target_zones"] = ",".join(target_zones)
    chooser = _chooser(target)
    if chooser is not None:
        result["chooser"] = chooser
    source_label = _simple_label(source)
    if source_label is not None:
        result["source"] = source_label
    destination_label = _simple_label(destination)
    if destination_label is not None:
        result["destination"] = destination_label
    return result


def _role(
    role: MechanicRole,
    *,
    owner: str = "self",
    self_cost: bool = False,
    **parameters: str,
) -> tuple[MechanicRole, RolePolarity, dict[str, str]]:
    return (
        role,
        _polarity_for(role, owner=owner, self_cost=self_cost),
        parameters,
    )


def _move_card_roles(
    operation: Operation,
    *,
    in_cost: bool,
) -> list[tuple[MechanicRole, RolePolarity, dict[str, str]]]:
    source = _simple_label(operation.source) or ""
    destination = _simple_label(operation.destination) or ""
    source_owner = _owner(operation.source)
    traits = _filter_traits(operation)
    result: list[tuple[MechanicRole, RolePolarity, dict[str, str]]] = []
    parameters = {
        "source": source,
        "destination": destination,
    }
    if traits:
        parameters["filter_traits"] = ",".join(sorted(traits))

    if source.startswith("self_deck") and destination in {
        "self_hand",
        "self_hand_or_deck",
    }:
        result.append(_role(MechanicRole.TUTOR, **parameters))

    if source.startswith("self_discard") and destination.startswith("self_"):
        if any("category:energy" in trait for trait in traits):
            recovery_role = MechanicRole.ENERGY_RECOVERY
        elif any("category:pokemon" in trait for trait in traits):
            recovery_role = MechanicRole.POKEMON_RECOVERY
        else:
            recovery_role = MechanicRole.GENERAL_RECOVERY
        result.append(_role(recovery_role, **parameters))

    is_energy_movement = (
        "energy" in source
        or "attachment" in source
        or any("category:energy" in trait for trait in traits)
    )
    if (
        source_owner != "opponent"
        and is_energy_movement
        and destination in {"self_hand", "self_deck"}
    ):
        result.append(_role(MechanicRole.ENERGY_RECOVERY, **parameters))

    if destination == "self_discard" and (
        in_cost
        or source.startswith("self_hand")
        or source.startswith("source_pokemon")
        or source.startswith("self_in_play")
    ):
        result.append(
            _role(
                MechanicRole.DISCARD_COST,
                self_cost=True,
                **parameters,
            )
        )
    elif destination.endswith("discard"):
        owner = "opponent" if source.startswith("opponent") else "self"
        result.append(
            _role(
                MechanicRole.DISCARD_EFFECT,
                owner=owner,
                self_cost=owner == "self",
                **parameters,
            )
        )

    if source.startswith("opponent_hand"):
        result.append(
            _role(
                MechanicRole.HAND_DISRUPTION,
                owner="opponent",
                **parameters,
            )
        )
    if source.startswith("opponent_deck"):
        result.append(
            _role(
                MechanicRole.DECK_DISRUPTION,
                owner="opponent",
                **parameters,
            )
        )
    if (
        source.startswith(("self_deck", "self_hand", "self_discard"))
        and destination in {"self_active", "self_bench", "self_in_play"}
    ):
        result.append(_role(MechanicRole.BENCH_DEVELOPMENT, **parameters))

    if source_owner == "self" and source.startswith("self_in_play") and (
        destination.startswith("self_hand")
        or destination.startswith("self_deck")
    ):
        result.append(
            _role(
                MechanicRole.SWITCH_SELF,
                mode="return_from_play",
                **parameters,
            )
        )

    if source_owner == "opponent" and (
        source.startswith("opponent_in_play")
        or source.startswith("opponent_active")
    ) and (
        destination.startswith("opponent_hand")
        or destination.startswith("opponent_deck")
    ):
        result.append(
            _role(
                MechanicRole.RESOURCE_DENIAL,
                owner="opponent",
                resource_kind="in_play_pokemon",
                **parameters,
            )
        )

    if source_owner == "opponent" and (
        is_energy_movement or "tool" in source
    ):
        resource_kind = (
            "energy"
            if "energy" in source or "energy" in " ".join(traits)
            else "tool"
            if "tool" in source or "tool" in " ".join(traits)
            else "attachment"
        )
        result.append(
            _role(
                MechanicRole.RESOURCE_DENIAL,
                owner="opponent",
                resource_kind=resource_kind,
                **parameters,
            )
        )
    if (
        source.startswith("self_prizes")
        or destination.startswith("self_prizes")
    ):
        result.append(_role(MechanicRole.PRIZE_MODIFICATION, **parameters))
    return result


def _operation_roles(
    operation: Operation,
    *,
    in_cost: bool,
) -> list[tuple[MechanicRole, RolePolarity, dict[str, str]]]:
    kind = operation.kind
    target_owner = _owner(operation.target)
    parameters = _base_parameters(
        semantic_kind="operation",
        semantic_name=kind.value,
        target=operation.target,
        source=operation.source,
        destination=operation.destination,
    )
    result: list[tuple[MechanicRole, RolePolarity, dict[str, str]]] = []

    if kind == OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE:
        result.append(
            _role(
                MechanicRole.ATTACK_DAMAGE,
                owner="opponent",
                **parameters,
            )
        )
        if isinstance(operation.amount, ValueExpr):
            result.append(
                _role(
                    MechanicRole.ATTACK_SCALING,
                    owner="opponent",
                    expression=operation.amount.operator,
                    **parameters,
                )
            )
    elif kind == OperationKind.DEAL_EFFECT_DAMAGE:
        self_cost = target_owner == "self"
        damage_role = (
            MechanicRole.SPREAD_DAMAGE
            if "bench" in _zones(operation.target)
            or _contains(operation.target, "bench", "all_")
            else MechanicRole.ATTACK_DAMAGE
        )
        result.append(
            _role(
                damage_role,
                owner=target_owner,
                self_cost=self_cost,
                **parameters,
            )
        )
    elif kind in {
        OperationKind.PLACE_DAMAGE_COUNTERS,
        OperationKind.MOVE_DAMAGE_COUNTERS,
    }:
        result.append(
            _role(
                MechanicRole.DAMAGE_COUNTER_PLACEMENT,
                owner=target_owner,
                self_cost=target_owner == "self",
                **parameters,
            )
        )
        if "bench" in _zones(operation.target) or _contains(
            operation.target,
            "all_",
        ):
            result.append(
                _role(
                    MechanicRole.SPREAD_DAMAGE,
                    owner=target_owner,
                    **parameters,
                )
            )
    elif kind == OperationKind.KNOCK_OUT:
        result.append(
            _role(
                MechanicRole.DIRECT_KNOCKOUT,
                owner=target_owner,
                self_cost=target_owner == "self",
                **parameters,
            )
        )
    elif kind == OperationKind.DRAW_CARDS:
        result.append(
            _role(
                MechanicRole.DRAW,
                owner=target_owner,
                self_cost=target_owner == "opponent",
                **parameters,
            )
        )
    elif kind in {
        OperationKind.LOOK_AT_CARDS,
        OperationKind.REVEAL_CARDS,
        OperationKind.REORDER_ZONE,
    }:
        result.append(
            _role(
                MechanicRole.LOOK_OR_REORDER,
                owner=target_owner,
                **parameters,
            )
        )
    elif kind == OperationKind.MOVE_CARDS:
        result.extend(_move_card_roles(operation, in_cost=in_cost))
    elif kind == OperationKind.ATTACH_CARD:
        traits = _filter_traits(operation)
        resource_kind = (
            "tool"
            if any("tool" in trait for trait in traits)
            else "energy"
        )
        role = (
            MechanicRole.TOOL_SUPPORT
            if resource_kind == "tool"
            else MechanicRole.ENERGY_ACCELERATION
        )
        result.append(
            _role(
                role,
                owner=target_owner,
                self_cost=target_owner == "opponent",
                resource_kind=resource_kind,
                **parameters,
            )
        )
    elif kind in {
        OperationKind.MOVE_ATTACHMENT,
        OperationKind.REMOVE_ATTACHMENT,
    }:
        owner = _owner(operation.source)
        if owner == "opponent":
            result.append(
                _role(
                    MechanicRole.RESOURCE_DENIAL,
                    owner="opponent",
                    resource_kind="attachment",
                    **parameters,
                )
            )
        else:
            result.append(
                _role(
                    MechanicRole.ENERGY_ACCELERATION,
                    owner="self",
                    mode="move_attachment",
                    **parameters,
                )
            )
    elif kind == OperationKind.SWITCH:
        player = _simple_label(
            _parameter_value(operation.parameters, "player")
        ) or target_owner
        if player == "opponent":
            result.append(
                _role(
                    MechanicRole.GUST,
                    owner="opponent",
                    **parameters,
                )
            )
        elif player == "self":
            result.append(_role(MechanicRole.SWITCH_SELF, **parameters))
    elif kind == OperationKind.EVOLVE:
        result.append(_role(MechanicRole.EVOLUTION_SUPPORT, **parameters))
    elif kind == OperationKind.DEVOLVE:
        result.append(
            _role(
                MechanicRole.DEVOLUTION,
                owner=target_owner,
                self_cost=target_owner == "self",
                **parameters,
            )
        )
    elif kind == OperationKind.HEAL:
        result.append(
            _role(
                MechanicRole.HEAL,
                owner=target_owner,
                **parameters,
            )
        )
    elif kind == OperationKind.APPLY_STATUS:
        result.append(
            _role(
                MechanicRole.STATUS,
                owner=target_owner,
                self_cost=target_owner == "self",
                **parameters,
            )
        )
    elif kind == OperationKind.REMOVE_STATUS:
        result.append(
            _role(
                MechanicRole.STATUS_RECOVERY,
                owner=target_owner,
                **parameters,
            )
        )
    elif kind in {
        OperationKind.TAKE_PRIZE_CARDS,
        OperationKind.SET_PRIZE_CARDS,
    }:
        result.append(
            _role(
                MechanicRole.PRIZE_MODIFICATION,
                owner=target_owner,
                **parameters,
            )
        )
    elif kind == OperationKind.WIN_GAME:
        result.append(_role(MechanicRole.ALTERNATE_WIN, **parameters))
    return result


def _modification_direction(value: Any) -> str:
    """Classify the sign of a structured property modification."""

    if isinstance(value, Literal):
        if (
            not isinstance(value.value, bool)
            and isinstance(value.value, int)
            and value.value == 0
        ):
            return "set_zero"
        return "unknown"
    if not isinstance(value, ValueExpr):
        return "unknown"
    if value.operator in {"subtract", "subtract_colorless_units"}:
        return "decrease"
    if value.operator in {"add", "add_colorless_units"}:
        return "increase"
    if value.operator == "modify":
        labels = _semantic_strings(value.args[:1])
        if "less" in labels:
            return "decrease"
        if "more" in labels:
            return "increase"
    return "unknown"


def _rule_roles(
    rule: RuleSpec,
) -> list[tuple[MechanicRole, RolePolarity, dict[str, str]]]:
    kind = rule.kind
    owner = _owner(rule.subject)
    property_name = rule.property_name.lower()
    action = _simple_label(_parameter_value(rule.parameters, "action")) or ""
    capability = (
        _simple_label(_parameter_value(rule.parameters, "capability")) or ""
    )
    attack_name = _parameter_value(rule.parameters, "attack_name")
    parameters = _base_parameters(
        semantic_kind="rule",
        semantic_name=kind.value,
        target=rule.subject,
    )
    if property_name:
        parameters["property_name"] = property_name
    if action:
        parameters["action"] = action
    if capability:
        parameters["capability"] = capability
    result: list[tuple[MechanicRole, RolePolarity, dict[str, str]]] = []
    modification_direction = _modification_direction(rule.value)
    if (
        kind == RuleKind.MODIFY_PROPERTY
        and modification_direction != "unknown"
    ):
        parameters["modification_direction"] = modification_direction

    if kind == RuleKind.MODIFY_PROPERTY:
        if (
            "damage" in property_name
            or property_name in {"weakness", "poison_checkup_counters"}
        ):
            result.append(
                _role(
                    MechanicRole.DAMAGE_MODIFICATION,
                    owner=owner,
                    **parameters,
                )
            )
            if (
                property_name == "incoming_attack_damage"
                and modification_direction in {"decrease", "set_zero"}
            ):
                result.append(
                    _role(
                        MechanicRole.DAMAGE_PREVENTION,
                        owner=owner,
                        **parameters,
                    )
                )
        elif property_name == "maximum_hp":
            result.append(
                _role(
                    MechanicRole.DAMAGE_PREVENTION,
                    owner=owner,
                    **parameters,
                )
            )
        elif property_name == "retreat_cost":
            if modification_direction in {"decrease", "set_zero"}:
                result.append(
                    _role(
                        MechanicRole.RETREAT_SUPPORT,
                        owner=owner,
                        **parameters,
                    )
                )
            elif modification_direction == "increase":
                result.append(
                    _role(
                        MechanicRole.MOVEMENT_LOCK,
                        owner=owner,
                        self_cost=owner == "self",
                        **parameters,
                    )
                )
        elif property_name == "energy_provided":
            result.append(
                _role(
                    MechanicRole.ENERGY_ACCELERATION,
                    owner=owner,
                    mode=property_name,
                    **parameters,
                )
            )
        elif property_name == "attack_energy_cost":
            if modification_direction == "decrease":
                result.append(
                    _role(
                        MechanicRole.ENERGY_ACCELERATION,
                        owner=owner,
                        mode=property_name,
                        **parameters,
                    )
                )
            elif modification_direction == "increase":
                result.append(
                    _role(
                        MechanicRole.RESOURCE_DENIAL,
                        owner=owner,
                        self_cost=owner == "self",
                        resource_kind="attack_energy_cost",
                        **parameters,
                    )
                )
    elif kind == RuleKind.RESTRICT_ACTION:
        if action == "retreat" or _simple_label(attack_name) == "retreat":
            result.append(
                _role(
                    MechanicRole.MOVEMENT_LOCK,
                    owner=owner,
                    self_cost=owner == "self",
                    **parameters,
                )
            )
        elif action in {"attack", "use_attack"} or attack_name is not None:
            result.append(
                _role(
                    MechanicRole.ATTACK_LOCK,
                    owner=owner,
                    self_cost=owner == "self",
                    **parameters,
                )
            )
        elif action == "use_ability" or _contains(
            rule.parameters,
            "ability",
        ):
            result.append(
                _role(
                    MechanicRole.ABILITY_LOCK,
                    owner=owner,
                    self_cost=owner == "self",
                    **parameters,
                )
            )
        elif action in {"attach", "play_card_from_hand"}:
            resource_kind = (
                "energy" if action == "attach" else "action_window"
            )
            result.append(
                _role(
                    MechanicRole.RESOURCE_DENIAL,
                    owner=owner,
                    self_cost=owner == "self",
                    resource_kind=resource_kind,
                    **parameters,
                )
            )
    elif kind == RuleKind.PREVENT_EVENT:
        event = rule.event_pattern
        if event is not None and event.kind == EventKind.DAMAGE:
            result.append(
                _role(
                    MechanicRole.DAMAGE_PREVENTION,
                    owner=owner,
                    **parameters,
                )
            )
        elif (
            event is not None
            and event.kind == EventKind.ATTACK_RESOLUTION
        ):
            result.append(
                _role(
                    MechanicRole.ATTACK_LOCK,
                    owner=owner,
                    **parameters,
                )
            )
        elif _contains(event, "apply_special_condition"):
            result.append(
                _role(
                    MechanicRole.STATUS_RECOVERY,
                    owner=owner,
                    **parameters,
                )
            )
        elif (
            event is not None
            and event.kind == EventKind.CARD_MOVED
            and owner == "opponent"
        ):
            result.append(
                _role(
                    MechanicRole.RESOURCE_DENIAL,
                    owner="opponent",
                    resource_kind="card_movement",
                    **parameters,
                )
            )
        elif event is not None and _contains(
            event,
            "take_prize",
            "prize_for_knockout",
        ):
            result.append(
                _role(
                    MechanicRole.PRIZE_MODIFICATION,
                    owner=owner,
                    **parameters,
                )
            )
        elif _contains(rule.parameters, "status"):
            result.append(
                _role(
                    MechanicRole.STATUS_RECOVERY,
                    owner=owner,
                    **parameters,
                )
            )
    elif kind == RuleKind.REPLACE_EVENT:
        if (
            rule.event_pattern is not None
            and rule.event_pattern.kind == EventKind.KNOCK_OUT
        ):
            result.append(
                _role(
                    MechanicRole.DAMAGE_PREVENTION,
                    owner=owner,
                    **parameters,
                )
            )
    elif kind == RuleKind.REMOVE_CAPABILITY:
        if capability == "ability":
            result.append(
                _role(
                    MechanicRole.ABILITY_LOCK,
                    owner=owner,
                    **parameters,
                )
            )
        elif capability == "tool_effect":
            result.append(
                _role(
                    MechanicRole.RESOURCE_DENIAL,
                    owner=owner,
                    resource_kind="tool",
                    **parameters,
                )
            )
    elif kind == RuleKind.GRANT_CAPABILITY:
        if property_name in {"evolve_without_wait", "evolves_into"}:
            result.append(
                _role(MechanicRole.EVOLUTION_SUPPORT, **parameters)
            )
        elif property_name == "turn_action" and _contains(
            rule.value,
            "stadium",
        ):
            result.append(_role(MechanicRole.STADIUM_SUPPORT, **parameters))
        elif property_name in {"usable_attacks", "attacks_per_turn"}:
            result.append(_role(MechanicRole.ATTACK_SCALING, **parameters))
    elif kind == RuleKind.CONTEXTUAL_OVERRIDE:
        if "damage" in property_name or property_name == "base_damage":
            result.append(
                _role(
                    MechanicRole.DAMAGE_MODIFICATION,
                    owner=owner,
                    **parameters,
                )
            )
        elif "attack_cost" in property_name:
            result.append(
                _role(
                    MechanicRole.ENERGY_ACCELERATION,
                    owner=owner,
                    mode="attack_cost_override",
                    **parameters,
                )
            )
    return result


def _cost_node_ids(effect: SemanticEffect) -> set[int]:
    result: set[int] = set()
    for cost in effect.activation.activation_costs:
        result.update(id(node) for node in walk_nodes(cost))
    for node in walk_nodes(effect.body):
        if isinstance(node, CostGateNode):
            for cost in node.costs:
                result.update(id(item) for item in walk_nodes(cost))
    return result


def _evidence_sort_key(
    evidence: MechanicRoleEvidence,
) -> tuple[Any, ...]:
    return (
        evidence.source_component.stable_id,
        evidence.role.value,
        evidence.polarity.value,
        evidence.effect_ids,
        evidence.parameters,
        evidence.unresolved_parameters,
    )


def extract_effect_roles(
    effect: SemanticEffect,
) -> tuple[MechanicRoleEvidence, ...]:
    """Extract mechanic-level evidence from one descriptive semantic effect."""

    reference = _component_reference(effect)
    opaque_fragments = tuple(iter_opaque_fragments(effect))
    opaque_paths = tuple(path for path, _ in opaque_fragments)
    support = _semantic_support(effect, has_opaque=bool(opaque_fragments))
    confidence = _CONFIDENCE_BY_SUPPORT[support]
    cost_ids = _cost_node_ids(effect)
    found: list[MechanicRoleEvidence] = []

    all_nodes: list[EffectNode] = []
    for cost in effect.activation.activation_costs:
        all_nodes.extend(walk_nodes(cost))
    all_nodes.extend(walk_nodes(effect.body))

    for node in all_nodes:
        roles: Iterable[
            tuple[MechanicRole, RolePolarity, dict[str, str]]
        ] = ()
        if isinstance(node, PerformNode):
            roles = _operation_roles(
                node.operation,
                in_cost=id(node) in cost_ids,
            )
        elif isinstance(node, InstallRuleNode) and isinstance(
            node.rule,
            RuleSpec,
        ):
            roles = _rule_roles(node.rule)
        elif (
            reference.kind == ComponentKind.ATTACK
            and isinstance(node, NoOpNode)
            and "attack do nothing" in node.reason
        ):
            roles = (
                _role(
                    MechanicRole.ATTACK_SCALING,
                    owner="opponent",
                    mode="conditional_failure",
                ),
            )
        for role, polarity, role_parameters in roles:
            found.append(
                MechanicRoleEvidence(
                    role=role,
                    source_component=reference,
                    effect_ids=(effect.effect_id,),
                    semantic_status=support,
                    confidence=confidence,
                    polarity=polarity,
                    parameters=tuple(role_parameters.items()),
                    unresolved_parameters=opaque_paths,
                    ontology_version=MECHANIC_ONTOLOGY_VERSION,
                )
            )

    incomplete_semantics = support != SemanticSupport.EXACT
    unclassified_semantics = not found and not incomplete_semantics
    if incomplete_semantics or unclassified_semantics:
        reason = (
            "unresolved_semantics"
            if incomplete_semantics
            else "unclassified_semantics"
        )
        found.append(
            MechanicRoleEvidence(
                role=MechanicRole.UNKNOWN_EFFECT,
                source_component=reference,
                effect_ids=(effect.effect_id,),
                semantic_status=support,
                confidence=1.0,
                polarity=RolePolarity.UNKNOWN,
                parameters=(("reason", reason),),
                unresolved_parameters=(
                    opaque_paths
                    or (
                        ("quality",)
                        if incomplete_semantics
                        else ("mechanic_role",)
                    )
                ),
                ontology_version=MECHANIC_ONTOLOGY_VERSION,
            )
        )

    return tuple(sorted(set(found), key=_evidence_sort_key))


def _printed_attack_roles(
    card: CardDefinition,
) -> tuple[MechanicRoleEvidence, ...]:
    found: list[MechanicRoleEvidence] = []
    for attack in card.attacks:
        reference = attack.component_reference or ComponentReference(
            card_id=card.card_id,
            kind=ComponentKind.ATTACK,
            component_index=attack.component_index,
            attack_id=attack.attack_id,
        )
        printed = attack.printed_damage
        has_damage = (
            attack.base_damage > 0
            or printed.amount is not None
            or printed.kind
            not in {
                PrintedDamageKind.NONE,
                PrintedDamageKind.UNKNOWN,
            }
        )
        if has_damage:
            found.append(
                MechanicRoleEvidence(
                    role=MechanicRole.ATTACK_DAMAGE,
                    source_component=reference,
                    effect_ids=(),
                    semantic_status=SemanticSupport.EXACT,
                    confidence=1.0,
                    polarity=RolePolarity.OPPONENT_PRESSURE,
                    parameters=(("origin", "printed_damage"),),
                    ontology_version=MECHANIC_ONTOLOGY_VERSION,
                )
            )
        if printed.kind in {
            PrintedDamageKind.MULTIPLIER,
            PrintedDamageKind.PLUS,
            PrintedDamageKind.MINUS,
        }:
            found.append(
                MechanicRoleEvidence(
                    role=MechanicRole.ATTACK_SCALING,
                    source_component=reference,
                    effect_ids=(),
                    semantic_status=SemanticSupport.EXACT,
                    confidence=1.0,
                    polarity=RolePolarity.OPPONENT_PRESSURE,
                    parameters=(
                        ("origin", "printed_damage"),
                        ("damage_kind", printed.kind.value),
                    ),
                    ontology_version=MECHANIC_ONTOLOGY_VERSION,
                )
            )
        elif printed.kind == PrintedDamageKind.UNKNOWN:
            found.append(
                MechanicRoleEvidence(
                    role=MechanicRole.UNKNOWN_EFFECT,
                    source_component=reference,
                    effect_ids=(),
                    semantic_status=SemanticSupport.PARTIAL,
                    confidence=1.0,
                    polarity=RolePolarity.UNKNOWN,
                    parameters=(("reason", "unknown_printed_damage"),),
                    unresolved_parameters=("printed_damage",),
                    ontology_version=MECHANIC_ONTOLOGY_VERSION,
                )
            )
    return tuple(found)


def extract_card_roles(
    card: CardDefinition,
) -> tuple[MechanicRoleEvidence, ...]:
    """Extract all structural and semantic role evidence for one card."""

    found = list(_printed_attack_roles(card))
    effects = list(card.semantic_effects)
    for skill in card.skills:
        effects.extend(skill.semantic_effects)
    for attack in card.attacks:
        effects.extend(attack.semantic_effects)
    for effect in effects:
        found.extend(extract_effect_roles(effect))
    return tuple(sorted(set(found), key=_evidence_sort_key))


__all__ = [
    "MECHANIC_ONTOLOGY_VERSION",
    "extract_card_roles",
    "extract_effect_roles",
]
