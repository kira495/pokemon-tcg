"""Unified descriptive strategic-transition contracts.

Effect IR and printed definitions compile into reusable action templates.  A
current CABT prompt then binds those templates to the exact legal option
surface.  None of the objects in this module execute card text or claim that a
described change has occurred; CABT remains the legality and execution oracle.
"""

from __future__ import annotations

import hashlib
import math
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from ..actions import (
    AbilityOption,
    ActionOption,
    AttachOption,
    CardOption,
    DiscardOption,
    EndOption,
    EnergyCardOption,
    EnergyOption,
    EvolveOption,
    NumberOption,
    PlayOption,
    RetreatOption,
    SkillOption,
    SpecialConditionOption,
    ToolCardOption,
    UnknownOption,
    YesOption,
    NoOption,
    AttackOption,
)
from ..cabt_protocol import AreaType, OptionType, SelectContext
from ..component_identity import ComponentKind, ComponentReference
from ..effects.ir import (
    AssignNode,
    ChoiceNode,
    ChooseNode,
    ConditionalNode,
    CostGateNode,
    EntityQuery,
    ForEachNode,
    InstallRuleNode,
    InstallTriggerNode,
    InvokeReferencedEffectNode,
    Literal,
    NoOpNode,
    OpaqueEffectNode,
    OpaquePredicate,
    OpaqueValueExpr,
    Operation,
    OptionalNode,
    PerformNode,
    SampleRandomNode,
    SemanticEffect,
    SequenceNode,
    SimultaneousNode,
    TargetSpec,
    TriggerKind,
    ValueExpr,
    canonical_json,
    walk_nodes,
)
from ..links import DefinitionLink, LinkStatus, OptionDefinitionLink
from ..models import CardDefinition, CardReference, PlayerIndex, Zone
from ..observation import ParsedObservation
from ..probability import ProbabilityBound
from .candidates import CandidateSelection, StableEntityReference, prompt_fingerprint
from .contracts import DeckProfile, SemanticSupport
from .knowledge import ActionWindow


STRATEGIC_TRANSITION_VERSION = "strategic-transition.v1"
INTRINSIC_ACTION_SEMANTICS_VERSION = "intrinsic-action-semantics.v1"


class ActionKind(str, Enum):
    ATTACK = "attack"
    PLAY_CARD = "play_card"
    ATTACH = "attach"
    EVOLVE = "evolve"
    ABILITY = "ability"
    RETREAT = "retreat"
    BENCH = "bench"
    SELECT_TARGET = "select_target"
    SELECT_RESOURCE = "select_resource"
    PAY_COST = "pay_cost"
    CHOOSE = "choose"
    END_TURN = "end_turn"
    NO_OP = "no_op"
    TRIGGERED = "triggered"
    STATIC = "static"
    UNKNOWN = "unknown"


class TargetBindingStatus(str, Enum):
    EXACT = "exact"
    DEFERRED_TO_DEPENDENT_PROMPT = "deferred_to_dependent_prompt"
    AMBIGUOUS = "ambiguous"
    UNRESOLVED = "unresolved"
    NOT_APPLICABLE = "not_applicable"


class OutcomeNature(str, Enum):
    DETERMINISTIC = "deterministic"
    STOCHASTIC = "stochastic"
    CONTINGENT = "contingent"
    UNKNOWN = "unknown"


class TransitionAuthority(str, Enum):
    CABT_LEGAL = "cabt_legal"
    CABT_EXECUTED = "cabt_executed"
    EFFECT_IR_EXACT = "effect_ir_exact"
    EFFECT_IR_PARTIAL = "effect_ir_partial"
    PRINTED_DEFINITION = "printed_definition"
    PROFILE_DERIVED = "profile_derived"
    INTRINSIC_RULE = "intrinsic_rule"
    UNKNOWN = "unknown"


class SemanticTimepoint(str, Enum):
    SETUP = "setup"
    CURRENT_PROMPT = "current_prompt"
    CURRENT_EFFECT = "current_effect"
    OWN_TURN_MAIN = "own_turn_main"
    BEFORE_CURRENT_ATTACK = "before_current_attack"
    ATTACK_RESOLUTION = "attack_resolution"
    END_CURRENT_TURN = "end_current_turn"
    CHECKUP = "checkup"
    OPPONENT_TURN = "opponent_turn"
    OUR_NEXT_TURN = "our_next_turn"
    REST_OF_GAME = "rest_of_game"
    UNKNOWN = "unknown"

    @property
    def rank(self) -> int:
        return _TIMEPOINT_RANK[self]


_TIMEPOINT_RANK = {
    SemanticTimepoint.SETUP: 0,
    SemanticTimepoint.CURRENT_PROMPT: 1,
    SemanticTimepoint.CURRENT_EFFECT: 2,
    SemanticTimepoint.OWN_TURN_MAIN: 3,
    SemanticTimepoint.BEFORE_CURRENT_ATTACK: 4,
    SemanticTimepoint.ATTACK_RESOLUTION: 5,
    SemanticTimepoint.END_CURRENT_TURN: 6,
    SemanticTimepoint.CHECKUP: 7,
    SemanticTimepoint.OPPONENT_TURN: 8,
    SemanticTimepoint.OUR_NEXT_TURN: 9,
    SemanticTimepoint.REST_OF_GAME: 10,
    SemanticTimepoint.UNKNOWN: 99,
}


class OrderingRelation(str, Enum):
    BEFORE = "before"
    SIMULTANEOUS = "simultaneous"
    CLOSES_AFTER = "closes_after"
    DEPENDENT_PROMPT_AFTER = "dependent_prompt_after"


class ResourceConsumption(str, Enum):
    REUSABLE = "reusable"
    COMMITTED = "committed"
    CONSUMED = "consumed"


class RepeatabilityStatus(str, Enum):
    AVAILABLE = "available"
    EXHAUSTED = "exhausted"
    TARGET_SCOPED = "target_scoped"
    SOURCE_SCOPED = "source_scoped"
    UNBOUNDED_WHILE_LEGAL = "unbounded_while_legal"
    UNKNOWN = "unknown"


@dataclass(frozen=True, kw_only=True)
class TransitionTiming:
    earliest: SemanticTimepoint
    latest: SemanticTimepoint
    confidence: float
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("transition timing confidence must be in [0, 1]")
        if (
            self.earliest != SemanticTimepoint.UNKNOWN
            and self.latest != SemanticTimepoint.UNKNOWN
            and self.earliest.rank > self.latest.rank
        ):
            raise ValueError("transition earliest time cannot follow latest time")
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class TransitionTarget:
    status: TargetBindingStatus
    specifications: tuple[TargetSpec, ...] = ()
    exact_entities: tuple[StableEntityReference, ...] = ()
    alternative_components: tuple[ComponentReference, ...] = ()
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.status == TargetBindingStatus.EXACT and not self.exact_entities:
            raise ValueError("an exact transition target needs an entity")
        if (
            self.status == TargetBindingStatus.DEFERRED_TO_DEPENDENT_PROMPT
            and not self.specifications
        ):
            raise ValueError("a deferred target needs its Effect IR TargetSpec")
        object.__setattr__(
            self,
            "alternative_components",
            tuple(
                sorted(
                    set(self.alternative_components),
                    key=lambda item: item.stable_id,
                )
            ),
        )
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class TransitionRequirement:
    requirement_id: str
    code: str
    predicate: Any = None
    quantity: Any = None
    target: TransitionTarget | None = None
    consumption: ResourceConsumption = ResourceConsumption.REUSABLE
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.requirement_id or not self.code:
            raise ValueError("transition requirements need stable IDs and codes")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class TransitionCost:
    cost_id: str
    code: str
    operation: Operation | None = None
    resource: Any = None
    quantity: Any = None
    providers: tuple[StableEntityReference, ...] = ()
    consumption: ResourceConsumption = ResourceConsumption.CONSUMED
    mandatory: bool = True
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.cost_id or not self.code:
            raise ValueError("transition costs need stable IDs and codes")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class TransitionStateChange:
    change_id: str
    operation: Operation | None
    code: str
    guaranteed: bool
    authority: TransitionAuthority
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.change_id or not self.code:
            raise ValueError("transition state changes need stable IDs and codes")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class ActionWindowFootprint:
    consumed: tuple[ActionWindow, ...] = ()
    closed: tuple[ActionWindow, ...] = ()
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(
            self,
            "consumed",
            tuple(sorted(set(self.consumed), key=lambda item: item.value)),
        )
        object.__setattr__(
            self,
            "closed",
            tuple(sorted(set(self.closed), key=lambda item: item.value)),
        )
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class TransitionOrderingConstraint:
    constraint_id: str
    relation: OrderingRelation
    before: str
    after: str
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.constraint_id or not self.before or not self.after:
            raise ValueError("transition ordering constraints need stable endpoints")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class TransitionRepeatability:
    status: RepeatabilityStatus
    maximum_uses: int | None
    remaining_uses: int | None
    reset_window: str
    scope: str
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        for value in (self.maximum_uses, self.remaining_uses):
            if value is not None and (isinstance(value, bool) or value < 0):
                raise ValueError("transition repeatability counts must be non-negative")
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class TransitionOutcomeBranch:
    branch_id: str
    label: str
    probability: ProbabilityBound | None
    state_changes: tuple[TransitionStateChange, ...] = ()


@dataclass(frozen=True, kw_only=True)
class TransitionOutcome:
    nature: OutcomeNature
    branches: tuple[TransitionOutcomeBranch, ...] = ()
    branch_coverage: float = 0.0
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        coverage = float(self.branch_coverage)
        if not 0.0 <= coverage <= 1.0:
            raise ValueError("transition branch coverage must be in [0, 1]")
        if self.nature == OutcomeNature.DETERMINISTIC and coverage != 1.0:
            raise ValueError("deterministic transitions require complete coverage")
        if self.nature != OutcomeNature.STOCHASTIC and any(
            branch.probability is not None for branch in self.branches
        ):
            raise ValueError("only stochastic outcomes may carry probabilities")
        object.__setattr__(self, "branch_coverage", coverage)
        object.__setattr__(self, "evidence", tuple(dict.fromkeys(self.evidence)))


@dataclass(frozen=True, kw_only=True)
class SemanticActionTemplate:
    template_id: str
    action_kind: ActionKind
    source_card_id: int | None
    source_component: ComponentReference | None
    effect_ids: tuple[str, ...]
    role_tags: tuple[str, ...]
    activation_triggers: tuple[TriggerKind, ...]
    prerequisites: tuple[TransitionRequirement, ...]
    target: TransitionTarget
    resource_costs: tuple[TransitionCost, ...]
    state_changes: tuple[TransitionStateChange, ...]
    window_footprint: ActionWindowFootprint
    ordering_constraints: tuple[TransitionOrderingConstraint, ...]
    repeatability: TransitionRepeatability
    outcome: TransitionOutcome
    timing: TransitionTiming
    semantic_support: SemanticSupport
    confidence: float
    authorities: tuple[TransitionAuthority, ...]
    provenance: tuple[str, ...]
    unresolved_fields: tuple[str, ...] = ()
    version: str = STRATEGIC_TRANSITION_VERSION

    def __post_init__(self) -> None:
        if not self.template_id or (
            self.source_card_id is not None and self.source_card_id < 1
        ):
            raise ValueError("action template identity is invalid")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("action template confidence must be in [0, 1]")
        object.__setattr__(self, "effect_ids", tuple(sorted(set(self.effect_ids))))
        object.__setattr__(self, "role_tags", tuple(sorted(set(self.role_tags))))
        object.__setattr__(
            self,
            "activation_triggers",
            tuple(
                sorted(
                    set(self.activation_triggers),
                    key=lambda trigger: trigger.value,
                )
            ),
        )
        object.__setattr__(
            self,
            "authorities",
            tuple(sorted(set(self.authorities), key=lambda item: item.value)),
        )
        object.__setattr__(self, "provenance", tuple(dict.fromkeys(self.provenance)))
        object.__setattr__(
            self,
            "unresolved_fields",
            tuple(sorted(set(self.unresolved_fields))),
        )
        object.__setattr__(self, "confidence", float(self.confidence))


@dataclass(frozen=True, kw_only=True)
class OptionTransitionBinding:
    choice_index: int
    action_kind: ActionKind
    semantic_codes: tuple[str, ...]
    role_tags: tuple[str, ...]
    template_ids: tuple[str, ...]
    source_components: tuple[ComponentReference, ...]
    source_entities: tuple[StableEntityReference, ...]
    source_zones: tuple[Zone, ...]
    target: TransitionTarget
    prerequisites: tuple[TransitionRequirement, ...]
    resource_costs: tuple[TransitionCost, ...]
    state_changes: tuple[TransitionStateChange, ...]
    window_footprint: ActionWindowFootprint
    ordering_constraints: tuple[TransitionOrderingConstraint, ...]
    repeatability: TransitionRepeatability
    outcome: TransitionOutcome
    timing: TransitionTiming
    authorities: tuple[TransitionAuthority, ...]
    confidence: float
    unresolved_fields: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if self.choice_index < 0:
            raise ValueError("transition option choice_index must be non-negative")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("transition binding confidence must be in [0, 1]")
        object.__setattr__(self, "template_ids", tuple(sorted(set(self.template_ids))))
        object.__setattr__(self, "semantic_codes", tuple(sorted(set(self.semantic_codes))))
        object.__setattr__(self, "role_tags", tuple(sorted(set(self.role_tags))))
        object.__setattr__(self, "source_zones", tuple(sorted(set(self.source_zones), key=lambda item: item.value)))
        object.__setattr__(
            self,
            "source_components",
            tuple(sorted(set(self.source_components), key=lambda item: item.stable_id)),
        )
        object.__setattr__(
            self,
            "authorities",
            tuple(sorted(set(self.authorities), key=lambda item: item.value)),
        )
        object.__setattr__(
            self,
            "unresolved_fields",
            tuple(sorted(set(self.unresolved_fields))),
        )
        object.__setattr__(self, "confidence", float(self.confidence))


@dataclass(frozen=True, kw_only=True)
class BoundStrategicTransition:
    transition_id: str
    candidate_id: str
    prompt_fingerprint: str
    selected_indices: tuple[int, ...]
    option_bindings: tuple[OptionTransitionBinding, ...]
    action_kinds: tuple[ActionKind, ...]
    semantic_codes: tuple[str, ...]
    role_tags: tuple[str, ...]
    template_ids: tuple[str, ...]
    source_components: tuple[ComponentReference, ...]
    source_entities: tuple[StableEntityReference, ...]
    source_zones: tuple[Zone, ...]
    target: TransitionTarget
    prerequisites: tuple[TransitionRequirement, ...]
    resource_costs: tuple[TransitionCost, ...]
    state_changes: tuple[TransitionStateChange, ...]
    window_footprint: ActionWindowFootprint
    ordering_constraints: tuple[TransitionOrderingConstraint, ...]
    repeatability: TransitionRepeatability
    outcome: TransitionOutcome
    timing: TransitionTiming
    authorities: tuple[TransitionAuthority, ...]
    confidence: float
    unresolved_fields: tuple[str, ...]
    version: str = STRATEGIC_TRANSITION_VERSION

    def __post_init__(self) -> None:
        if not self.transition_id or not self.candidate_id or not self.prompt_fingerprint:
            raise ValueError("bound transition identity must not be empty")
        if tuple(
            binding.choice_index for binding in self.option_bindings
        ) != self.selected_indices:
            raise ValueError("bound transition option order must match candidate order")
        if not 0.0 <= float(self.confidence) <= 1.0:
            raise ValueError("bound transition confidence must be in [0, 1]")
        object.__setattr__(
            self,
            "source_zones",
            tuple(sorted(set(self.source_zones), key=lambda zone: zone.value)),
        )
        object.__setattr__(
            self,
            "unresolved_fields",
            tuple(sorted(set(self.unresolved_fields))),
        )
        object.__setattr__(self, "confidence", float(self.confidence))

    @property
    def protected(self) -> bool:
        critical_unknowns = {
            "action_kind",
            "cabt_option_semantics",
            "cabt_prompt_context",
            "candidate_semantics",
            "semantic_completeness",
            "state_changes",
            "static_template",
        }
        return bool(critical_unknowns.intersection(self.unresolved_fields)) or (
            self.outcome.nature == OutcomeNature.UNKNOWN
        )


@dataclass(frozen=True, kw_only=True)
class TransitionSurface:
    prompt_fingerprint: str
    actor: PlayerIndex
    minimum_selections: int
    maximum_selections: int
    option_bindings: tuple[OptionTransitionBinding, ...]
    fingerprint: str
    diagnostics: tuple[str, ...] = ()
    version: str = STRATEGIC_TRANSITION_VERSION

    def __post_init__(self) -> None:
        if not self.prompt_fingerprint or not self.fingerprint:
            raise ValueError("transition surface fingerprints must not be empty")
        indices = tuple(item.choice_index for item in self.option_bindings)
        if indices != tuple(range(len(indices))):
            raise ValueError("transition surface must cover every option in order")
        if self.minimum_selections < 0 or self.maximum_selections < self.minimum_selections:
            raise ValueError("transition surface selection bounds are invalid")

    def option(self, choice_index: int) -> OptionTransitionBinding:
        return self.option_bindings[choice_index]

    def bind_candidate(self, candidate: CandidateSelection) -> BoundStrategicTransition:
        if candidate.prompt_fingerprint != self.prompt_fingerprint:
            raise ValueError("candidate belongs to a different transition surface")
        bindings = tuple(self.option_bindings[index] for index in candidate.selected_indices)
        payload = {
            "version": STRATEGIC_TRANSITION_VERSION,
            "surface": self.fingerprint,
            "candidate": candidate.candidate_id,
            "indices": candidate.selected_indices,
        }
        transition_id = "transition:" + _fingerprint(payload)
        if not bindings:
            target = TransitionTarget(status=TargetBindingStatus.NOT_APPLICABLE)
            outcome = TransitionOutcome(
                nature=OutcomeNature.DETERMINISTIC,
                branches=(
                    TransitionOutcomeBranch(
                        branch_id=f"{transition_id}:no-op",
                        label="no_selection",
                        probability=None,
                    ),
                ),
                branch_coverage=1.0,
                evidence=("cabt_legal_empty_selection",),
            )
            repeatability = _unknown_repeatability("empty_selection")
            timing = _current_prompt_timing()
        else:
            target = _merge_targets(tuple(item.target for item in bindings))
            outcome = _merge_outcomes(tuple(item.outcome for item in bindings), transition_id)
            repeatability = _merge_repeatability(tuple(item.repeatability for item in bindings))
            timing = _merge_timing(tuple(item.timing for item in bindings))
        consumed = tuple(
            window for item in bindings for window in item.window_footprint.consumed
        )
        closed = tuple(window for item in bindings for window in item.window_footprint.closed)
        constraints = [
            constraint
            for item in bindings
            for constraint in item.ordering_constraints
        ]
        for left, right in zip(bindings, bindings[1:]):
            constraints.append(
                TransitionOrderingConstraint(
                    constraint_id=f"{transition_id}:selection:{left.choice_index}:{right.choice_index}",
                    relation=OrderingRelation.BEFORE,
                    before=f"option:{left.choice_index}",
                    after=f"option:{right.choice_index}",
                    evidence=("cabt_ordered_selection_tuple",),
                )
            )
        return BoundStrategicTransition(
            transition_id=transition_id,
            candidate_id=candidate.candidate_id,
            prompt_fingerprint=self.prompt_fingerprint,
            selected_indices=candidate.selected_indices,
            option_bindings=bindings,
            action_kinds=tuple(dict.fromkeys(item.action_kind for item in bindings)),
            semantic_codes=tuple(
                sorted({code for item in bindings for code in item.semantic_codes})
            ),
            role_tags=tuple(
                sorted(
                    {tag for item in bindings for tag in item.role_tags}
                    | set(candidate.role_tags)
                )
            ),
            template_ids=tuple(
                sorted({template_id for item in bindings for template_id in item.template_ids})
            ),
            source_components=tuple(
                sorted(
                    {component for item in bindings for component in item.source_components},
                    key=lambda component: component.stable_id,
                )
            ),
            source_entities=tuple(
                dict.fromkeys(entity for item in bindings for entity in item.source_entities)
            ),
            source_zones=tuple(
                sorted(
                    {zone for item in bindings for zone in item.source_zones},
                    key=lambda zone: zone.value,
                )
            ),
            target=target,
            prerequisites=tuple(item for binding in bindings for item in binding.prerequisites),
            resource_costs=tuple(item for binding in bindings for item in binding.resource_costs),
            state_changes=tuple(item for binding in bindings for item in binding.state_changes),
            window_footprint=ActionWindowFootprint(
                consumed=consumed,
                closed=closed,
                evidence=tuple(
                    evidence
                    for binding in bindings
                    for evidence in binding.window_footprint.evidence
                ),
            ),
            ordering_constraints=tuple(constraints),
            repeatability=repeatability,
            outcome=outcome,
            timing=timing,
            authorities=tuple(
                sorted(
                    {authority for item in bindings for authority in item.authorities},
                    key=lambda authority: authority.value,
                )
            ) or (TransitionAuthority.CABT_LEGAL,),
            confidence=min(
                (candidate.generation_confidence, *(item.confidence for item in bindings))
            ),
            unresolved_fields=tuple(
                sorted(
                    {
                        unresolved
                        for item in bindings
                        for unresolved in item.unresolved_fields
                    }
                    | ({"candidate_semantics"} if candidate.unknown_semantics else set())
                )
            ),
        )


def _fingerprint(value: object) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def _stable_id(prefix: str, payload: object) -> str:
    return f"{prefix}:" + _fingerprint(payload)


def _support(effects: Sequence[SemanticEffect]) -> tuple[SemanticSupport, float, tuple[str, ...]]:
    statuses = tuple(effect.quality.status.value if effect.quality is not None else "unassessed" for effect in effects)
    if not effects:
        return SemanticSupport.UNASSESSED, 0.65, ("semantic_effect_absent",)
    if any(status == "schema_error" for status in statuses):
        return SemanticSupport.SCHEMA_ERROR, 0.0, ("effect_ir_schema_error",)
    if any(status == "opaque" for status in statuses):
        return SemanticSupport.OPAQUE, 0.25, ("effect_ir_opaque",)
    if any(status == "partial" for status in statuses):
        return SemanticSupport.PARTIAL, 0.5, ("effect_ir_partial",)
    if all(status == "exact" for status in statuses):
        return SemanticSupport.EXACT, 1.0, ("effect_ir_exact",)
    return SemanticSupport.UNASSESSED, 0.65, ("effect_ir_quality_unassessed",)


def _action_kind_for_component(reference: ComponentReference | None) -> ActionKind:
    if reference is None:
        return ActionKind.UNKNOWN
    if reference.kind == ComponentKind.ATTACK:
        return ActionKind.ATTACK
    if reference.kind == ComponentKind.ABILITY:
        return ActionKind.ABILITY
    if reference.kind in {ComponentKind.PLAY_EFFECT, ComponentKind.ATTACH_EFFECT}:
        return ActionKind.PLAY_CARD
    if reference.kind in {ComponentKind.CARD_RULE, ComponentKind.TERA_RULE}:
        return ActionKind.STATIC
    return ActionKind.UNKNOWN


def _time_for_trigger(trigger: TriggerKind) -> TransitionTiming:
    mapping = {
        TriggerKind.IMMEDIATE: (SemanticTimepoint.CURRENT_EFFECT, SemanticTimepoint.CURRENT_EFFECT),
        TriggerKind.ATTACK_RESOLUTION: (SemanticTimepoint.ATTACK_RESOLUTION, SemanticTimepoint.ATTACK_RESOLUTION),
        TriggerKind.ACTIVATED_DURING_OWN_TURN: (SemanticTimepoint.OWN_TURN_MAIN, SemanticTimepoint.BEFORE_CURRENT_ATTACK),
        TriggerKind.ON_PLAY: (SemanticTimepoint.OWN_TURN_MAIN, SemanticTimepoint.BEFORE_CURRENT_ATTACK),
        TriggerKind.ON_ATTACH: (SemanticTimepoint.OWN_TURN_MAIN, SemanticTimepoint.BEFORE_CURRENT_ATTACK),
        TriggerKind.ON_DAMAGE: (SemanticTimepoint.CURRENT_EFFECT, SemanticTimepoint.REST_OF_GAME),
        TriggerKind.ON_KNOCKOUT: (SemanticTimepoint.CURRENT_EFFECT, SemanticTimepoint.REST_OF_GAME),
        TriggerKind.CHECKUP: (SemanticTimepoint.CHECKUP, SemanticTimepoint.CHECKUP),
        TriggerKind.TURN_END: (SemanticTimepoint.END_CURRENT_TURN, SemanticTimepoint.END_CURRENT_TURN),
        TriggerKind.STATIC: (SemanticTimepoint.SETUP, SemanticTimepoint.REST_OF_GAME),
        TriggerKind.EVENT: (SemanticTimepoint.CURRENT_EFFECT, SemanticTimepoint.REST_OF_GAME),
    }
    earliest, latest = mapping.get(
        trigger,
        (SemanticTimepoint.UNKNOWN, SemanticTimepoint.UNKNOWN),
    )
    return TransitionTiming(
        earliest=earliest,
        latest=latest,
        confidence=1.0 if trigger in mapping else 0.0,
        evidence=(f"effect_ir_trigger:{trigger.value}",),
    )


def _literal_int(value: Any) -> int | None:
    if isinstance(value, Literal) and type(value.value) is int:
        return value.value
    return None


def _operation_change(
    template_id: str,
    path: str,
    operation: Operation,
    *,
    guaranteed: bool,
    authority: TransitionAuthority,
) -> TransitionStateChange:
    return TransitionStateChange(
        change_id=f"{template_id}:change:{path}",
        operation=operation,
        code=operation.kind.value,
        guaranteed=guaranteed,
        authority=authority,
        evidence=(f"effect_ir_node:{path}",),
    )


def _costs_from_nodes(
    template_id: str,
    nodes: Iterable[Any],
    prefix: str,
) -> tuple[TransitionCost, ...]:
    costs: list[TransitionCost] = []
    for index, node in enumerate(nodes):
        for child in walk_nodes(node):
            if not isinstance(child, PerformNode):
                continue
            operation = child.operation
            costs.append(
                TransitionCost(
                    cost_id=f"{template_id}:cost:{prefix}:{index}:{len(costs)}",
                    code=operation.kind.value,
                    operation=operation,
                    resource=operation.source or operation.target,
                    quantity=operation.amount,
                    consumption=ResourceConsumption.CONSUMED,
                    evidence=(f"effect_ir_{prefix}_cost",),
                )
            )
    return tuple(costs)


def _ordering_for_node(
    template_id: str,
    node: Any,
    path: str = "body",
) -> tuple[TransitionOrderingConstraint, ...]:
    constraints: list[TransitionOrderingConstraint] = []
    if isinstance(node, SequenceNode):
        for index, (left, right) in enumerate(zip(node.children, node.children[1:])):
            constraints.append(
                TransitionOrderingConstraint(
                    constraint_id=f"{template_id}:order:{path}:{index}",
                    relation=OrderingRelation.BEFORE,
                    before=f"{path}.{index}:{left.kind.value}",
                    after=f"{path}.{index + 1}:{right.kind.value}",
                    evidence=("effect_ir_sequence",),
                )
            )
        for index, child in enumerate(node.children):
            constraints.extend(_ordering_for_node(template_id, child, f"{path}.{index}"))
    elif isinstance(node, SimultaneousNode):
        children = tuple(node.children)
        for index, (left, right) in enumerate(zip(children, children[1:])):
            constraints.append(
                TransitionOrderingConstraint(
                    constraint_id=f"{template_id}:simultaneous:{path}:{index}",
                    relation=OrderingRelation.SIMULTANEOUS,
                    before=f"{path}.{index}:{left.kind.value}",
                    after=f"{path}.{index + 1}:{right.kind.value}",
                    evidence=("effect_ir_simultaneous",),
                )
            )
        for index, child in enumerate(children):
            constraints.extend(_ordering_for_node(template_id, child, f"{path}.{index}"))
    elif isinstance(node, CostGateNode):
        for index, cost in enumerate(node.costs):
            constraints.append(
                TransitionOrderingConstraint(
                    constraint_id=f"{template_id}:cost-gate:{path}:{index}",
                    relation=OrderingRelation.BEFORE,
                    before=f"{path}.cost.{index}:{cost.kind.value}",
                    after=f"{path}.effect:{node.effect.kind.value}",
                    evidence=("effect_ir_cost_gate",),
                )
            )
            constraints.extend(_ordering_for_node(template_id, cost, f"{path}.cost.{index}"))
        constraints.extend(_ordering_for_node(template_id, node.effect, f"{path}.effect"))
    elif isinstance(node, ConditionalNode):
        constraints.extend(_ordering_for_node(template_id, node.then_effect, f"{path}.then"))
        if node.else_effect is not None:
            constraints.extend(_ordering_for_node(template_id, node.else_effect, f"{path}.else"))
    elif isinstance(node, OptionalNode):
        constraints.extend(_ordering_for_node(template_id, node.effect, f"{path}.optional"))
    elif isinstance(node, ChoiceNode):
        for option in node.options:
            constraints.extend(_ordering_for_node(template_id, option.effect, f"{path}.choice.{option.option_id}"))
    elif isinstance(node, ForEachNode):
        constraints.extend(_ordering_for_node(template_id, node.effect, f"{path}.each"))
    elif isinstance(node, InstallTriggerNode):
        constraints.extend(_ordering_for_node(template_id, node.effect, f"{path}.trigger"))
    return tuple(constraints)


def _coin_branches(template_id: str, random_nodes: Sequence[SampleRandomNode]) -> tuple[TransitionOutcomeBranch, ...] | None:
    if len(random_nodes) != 1 or random_nodes[0].experiment != "coin_flips":
        return None
    parameters = dict(random_nodes[0].parameters)
    count = _literal_int(parameters.get("count"))
    if count is None or count < 0 or count + 1 > 32:
        return None
    denominator = 2**count
    return tuple(
        TransitionOutcomeBranch(
            branch_id=f"{template_id}:coin-heads:{heads}",
            label=f"heads={heads}",
            probability=ProbabilityBound.exact(math.comb(count, heads) / denominator),
        )
        for heads in range(count + 1)
    )


def _effect_template(
    reference: ComponentReference,
    card_id: int,
    effects: Sequence[SemanticEffect],
    role_tags: Iterable[str],
) -> SemanticActionTemplate:
    effect_tuple = tuple(effects)
    template_id = f"action:{reference.stable_id}"
    support, confidence, support_evidence = _support(effect_tuple)
    prerequisites: list[TransitionRequirement] = []
    costs: list[TransitionCost] = []
    targets: list[TargetSpec] = []
    changes: list[TransitionStateChange] = []
    ordering: list[TransitionOrderingConstraint] = []
    random_nodes: list[SampleRandomNode] = []
    contingent = False
    opaque = False
    provenance: list[str] = []
    timing_values: list[TransitionTiming] = []
    usage_limits = []

    for effect_index, effect in enumerate(effect_tuple):
        activation = effect.activation
        timing_values.append(_time_for_trigger(activation.trigger))
        if activation.prerequisites is not None:
            prerequisites.append(
                TransitionRequirement(
                    requirement_id=f"{template_id}:prerequisite:{effect_index}",
                    code="activation_prerequisite",
                    predicate=activation.prerequisites,
                    evidence=("effect_ir_activation",),
                )
            )
        activation_costs = _costs_from_nodes(
            template_id,
            activation.activation_costs,
            f"activation:{effect_index}",
        )
        costs.extend(activation_costs)
        usage_limits.append(activation.usage_limit)
        ordering.extend(_ordering_for_node(template_id, effect.body, f"effect.{effect_index}"))
        conditional_depth = 0
        for node_index, node in enumerate(walk_nodes(effect.body)):
            path = f"effect.{effect_index}.node.{node_index}"
            if isinstance(node, ChooseNode):
                targets.append(node.target)
                contingent = True
                ordering.append(
                    TransitionOrderingConstraint(
                        constraint_id=f"{template_id}:dependent-prompt:{effect_index}:{node_index}",
                        relation=OrderingRelation.DEPENDENT_PROMPT_AFTER,
                        before=path,
                        after="dependent_prompt:"
                        + _fingerprint(node.target)[:16],
                        evidence=("effect_ir_choose_target",),
                    )
                )
            elif isinstance(node, AssignNode):
                contingent = True
            elif isinstance(node, (ConditionalNode, OptionalNode, ChoiceNode)):
                contingent = True
                conditional_depth += 1
                if isinstance(node, ConditionalNode):
                    prerequisites.append(
                        TransitionRequirement(
                            requirement_id=f"{template_id}:condition:{effect_index}:{node_index}",
                            code="condition",
                            predicate=node.predicate,
                            evidence=(f"effect_ir_node:{path}",),
                        )
                    )
            elif isinstance(node, SampleRandomNode):
                random_nodes.append(node)
                provenance.append(
                    "random:"
                    + node.experiment
                    + ":"
                    + canonical_json(node.parameters)
                )
            elif isinstance(node, CostGateNode):
                costs.extend(_costs_from_nodes(template_id, node.costs, path))
                contingent = True
            elif isinstance(node, PerformNode):
                changes.append(
                    _operation_change(
                        template_id,
                        path,
                        node.operation,
                        guaranteed=conditional_depth == 0 and not contingent,
                        authority=(
                            TransitionAuthority.EFFECT_IR_EXACT
                            if support == SemanticSupport.EXACT
                            else TransitionAuthority.EFFECT_IR_PARTIAL
                        ),
                    )
                )
            elif isinstance(node, (InstallRuleNode, InstallTriggerNode)):
                changes.append(
                    TransitionStateChange(
                        change_id=f"{template_id}:change:{path}",
                        operation=None,
                        code=node.kind.value,
                        guaranteed=not contingent,
                        authority=(
                            TransitionAuthority.EFFECT_IR_EXACT
                            if support == SemanticSupport.EXACT
                            else TransitionAuthority.EFFECT_IR_PARTIAL
                        ),
                        evidence=(f"effect_ir_node:{path}",),
                    )
                )
            elif isinstance(node, (OpaqueEffectNode, InvokeReferencedEffectNode)):
                opaque = True
                if isinstance(node, InvokeReferencedEffectNode):
                    provenance.append(
                        "referenced_effect:"
                        + node.mode
                        + ":"
                        + node.cost_policy
                    )

    target = (
        TransitionTarget(
            status=TargetBindingStatus.DEFERRED_TO_DEPENDENT_PROMPT,
            specifications=tuple(targets),
            evidence=("effect_ir_target_spec",),
        )
        if targets
        else TransitionTarget(status=TargetBindingStatus.NOT_APPLICABLE)
    )
    if random_nodes:
        branches = _coin_branches(template_id, random_nodes)
        outcome = TransitionOutcome(
            nature=OutcomeNature.STOCHASTIC,
            branches=branches or (),
            branch_coverage=1.0 if branches is not None and not opaque else 0.0,
            evidence=(
                "effect_ir_exact_coin_distribution"
                if branches is not None and not opaque
                else "effect_ir_stochastic_bounds_unknown"
            ,),
        )
    elif opaque or support in {SemanticSupport.OPAQUE, SemanticSupport.SCHEMA_ERROR}:
        outcome = TransitionOutcome(
            nature=OutcomeNature.UNKNOWN,
            branch_coverage=0.0,
            evidence=("effect_ir_outcome_incomplete",),
        )
    elif contingent:
        outcome = TransitionOutcome(
            nature=OutcomeNature.CONTINGENT,
            branch_coverage=0.0,
            evidence=("effect_ir_choice_or_condition",),
        )
    else:
        outcome = TransitionOutcome(
            nature=OutcomeNature.DETERMINISTIC,
            branches=(
                TransitionOutcomeBranch(
                    branch_id=f"{template_id}:deterministic",
                    label="described_effect",
                    probability=None,
                    state_changes=tuple(changes),
                ),
            ),
            branch_coverage=1.0,
            evidence=("effect_ir_no_random_node",),
        )

    present_limits = tuple(limit for limit in usage_limits if limit is not None)
    if present_limits:
        maximum = min(limit.count for limit in present_limits)
        reset = min((limit.reset_window.value for limit in present_limits), default="unknown")
        scope = min((limit.scope.value for limit in present_limits), default="unknown")
        repeatability = TransitionRepeatability(
            status=RepeatabilityStatus.SOURCE_SCOPED,
            maximum_uses=maximum,
            remaining_uses=None,
            reset_window=reset,
            scope=scope,
            evidence=("effect_ir_usage_limit",),
        )
    else:
        repeatability = _unknown_repeatability("effect_ir_usage_limit_absent")
    timing = _merge_timing(tuple(timing_values)) if timing_values else TransitionTiming(
        earliest=SemanticTimepoint.UNKNOWN,
        latest=SemanticTimepoint.UNKNOWN,
        confidence=0.0,
        evidence=("effect_ir_trigger_absent",),
    )
    unresolved = set()
    if opaque:
        unresolved.add("state_changes")
    if support != SemanticSupport.EXACT:
        unresolved.add("semantic_completeness")
    if random_nodes and not outcome.branches:
        unresolved.add("probability_bounds")
    return SemanticActionTemplate(
        template_id=template_id,
        action_kind=_action_kind_for_component(reference),
        source_card_id=card_id,
        source_component=reference,
        effect_ids=tuple(effect.effect_id for effect in effect_tuple),
        role_tags=tuple(role_tags),
        activation_triggers=tuple(
            effect.activation.trigger for effect in effect_tuple
        ),
        prerequisites=tuple(prerequisites),
        target=target,
        resource_costs=tuple(costs),
        state_changes=tuple(changes),
        window_footprint=_template_window(reference, effect_tuple),
        ordering_constraints=tuple(ordering),
        repeatability=repeatability,
        outcome=outcome,
        timing=timing,
        semantic_support=support,
        confidence=confidence,
        authorities=(
            TransitionAuthority.EFFECT_IR_EXACT
            if support == SemanticSupport.EXACT
            else TransitionAuthority.EFFECT_IR_PARTIAL,
        ),
        provenance=(reference.stable_id, *support_evidence, *provenance),
        unresolved_fields=tuple(unresolved),
    )


def _template_window(
    reference: ComponentReference,
    effects: Sequence[SemanticEffect],
) -> ActionWindowFootprint:
    consumed: list[ActionWindow] = []
    closed: list[ActionWindow] = []
    if reference.kind == ComponentKind.ATTACK:
        consumed.append(ActionWindow.ATTACK)
        closed.extend(ActionWindow)
    if reference.kind == ComponentKind.ABILITY:
        consumed.append(ActionWindow.ABILITY)
    triggers = {effect.activation.trigger for effect in effects}
    evidence = [f"effect_ir_trigger:{trigger.value}" for trigger in triggers]
    return ActionWindowFootprint(consumed=tuple(consumed), closed=tuple(closed), evidence=tuple(evidence))


def compile_action_templates(
    cards: Sequence[CardDefinition],
    *,
    role_tags_by_component: Mapping[ComponentReference, Iterable[str]] | None = None,
) -> tuple[SemanticActionTemplate, ...]:
    """Compile one deterministic template per semantic definition component."""

    roles = role_tags_by_component or {}
    effects_by_component: dict[ComponentReference, list[SemanticEffect]] = defaultdict(list)
    component_cards: dict[ComponentReference, int] = {}
    printed_attacks: dict[ComponentReference, Any] = {}
    attack_components: set[ComponentReference] = set()
    for card in cards:
        for attack in card.attacks:
            reference = attack.component_reference or ComponentReference(
                card_id=card.card_id,
                kind=ComponentKind.ATTACK,
                component_index=attack.component_index,
                attack_id=attack.attack_id,
            )
            attack_components.add(reference)
            printed_attacks[reference] = attack
            component_cards[reference] = card.card_id
            effects_by_component[reference].extend(attack.semantic_effects)
        for skill in card.skills:
            reference = skill.component_reference
            if reference is None:
                continue
            component_cards[reference] = card.card_id
            effects_by_component[reference].extend(skill.semantic_effects)
        for effect in card.semantic_effects:
            reference = effect.source.component_reference
            if reference is None:
                continue
            component_cards[reference] = card.card_id
            effects_by_component[reference].append(effect)
    references = set(effects_by_component) | attack_components
    return tuple(
        sorted(
            (
                _with_printed_attack_semantics(
                    _effect_template(
                        reference,
                        component_cards[reference],
                        tuple(effects_by_component.get(reference, ())),
                        roles.get(reference, ()),
                    ),
                    printed_attacks.get(reference),
                )
                for reference in references
            ),
            key=lambda template: template.template_id,
        )
    )


def _with_printed_attack_semantics(
    template: SemanticActionTemplate,
    attack: Any | None,
) -> SemanticActionTemplate:
    if attack is None:
        return template
    energy_requirement = TransitionRequirement(
        requirement_id=f"{template.template_id}:printed-energy",
        code="attached_attack_energy",
        quantity=tuple(attack.cost_types),
        consumption=ResourceConsumption.REUSABLE,
        evidence=("printed_attack_energy_cost",),
    )
    damage_change = TransitionStateChange(
        change_id=f"{template.template_id}:printed-damage",
        operation=None,
        code="printed_attack_damage",
        guaranteed=True,
        authority=TransitionAuthority.PRINTED_DEFINITION,
        evidence=(
            f"printed_damage:{attack.printed_damage.raw}",
            f"base_damage:{attack.base_damage}",
        ),
    )
    outcome = template.outcome
    if outcome.nature == OutcomeNature.DETERMINISTIC:
        branches = tuple(
            replace(
                branch,
                state_changes=(*branch.state_changes, damage_change),
            )
            for branch in outcome.branches
        )
        outcome = replace(outcome, branches=branches)
    no_effect_text = not template.effect_ids
    return replace(
        template,
        activation_triggers=tuple(
            {
                *template.activation_triggers,
                TriggerKind.ATTACK_RESOLUTION,
            }
        ),
        prerequisites=(energy_requirement, *template.prerequisites),
        state_changes=(damage_change, *template.state_changes),
        outcome=outcome,
        timing=TransitionTiming(
            earliest=SemanticTimepoint.ATTACK_RESOLUTION,
            latest=SemanticTimepoint.ATTACK_RESOLUTION,
            confidence=1.0,
            evidence=("printed_attack_timing",),
        ),
        semantic_support=(
            SemanticSupport.EXACT
            if no_effect_text
            else template.semantic_support
        ),
        confidence=1.0 if no_effect_text else template.confidence,
        authorities=(*template.authorities, TransitionAuthority.PRINTED_DEFINITION),
        provenance=(*template.provenance, "printed_attack_definition"),
        unresolved_fields=(
            tuple(
                field_name
                for field_name in template.unresolved_fields
                if field_name != "semantic_completeness"
            )
            if no_effect_text
            else template.unresolved_fields
        ),
    )


def _current_prompt_timing() -> TransitionTiming:
    return TransitionTiming(
        earliest=SemanticTimepoint.CURRENT_PROMPT,
        latest=SemanticTimepoint.CURRENT_PROMPT,
        confidence=1.0,
        evidence=("cabt_current_legal_option",),
    )


def _unknown_repeatability(evidence: str) -> TransitionRepeatability:
    return TransitionRepeatability(
        status=RepeatabilityStatus.UNKNOWN,
        maximum_uses=None,
        remaining_uses=None,
        reset_window="unknown",
        scope="unknown",
        evidence=(evidence,),
    )


def compile_intrinsic_action_templates() -> tuple[SemanticActionTemplate, ...]:
    """Return reusable rule-backed templates for CABT intrinsic actions."""

    kinds = (
        ActionKind.PLAY_CARD,
        ActionKind.ATTACH,
        ActionKind.EVOLVE,
        ActionKind.RETREAT,
        ActionKind.BENCH,
        ActionKind.ATTACK,
        ActionKind.ABILITY,
        ActionKind.SELECT_TARGET,
        ActionKind.SELECT_RESOURCE,
        ActionKind.PAY_COST,
        ActionKind.CHOOSE,
        ActionKind.END_TURN,
        ActionKind.UNKNOWN,
    )
    templates: list[SemanticActionTemplate] = []
    for kind in kinds:
        template_id = f"intrinsic:{kind.value}"
        selection = kind in {
            ActionKind.SELECT_TARGET,
            ActionKind.SELECT_RESOURCE,
            ActionKind.PAY_COST,
            ActionKind.CHOOSE,
        }
        unknown = kind == ActionKind.UNKNOWN
        target = TransitionTarget(
            status=(
                TargetBindingStatus.NOT_APPLICABLE
                if kind in {
                    ActionKind.END_TURN,
                    ActionKind.CHOOSE,
                    ActionKind.ABILITY,
                }
                else TargetBindingStatus.UNRESOLVED
            ),
            evidence=("intrinsic_target_bound_by_cabt",),
        )
        prerequisites = (
            (
                TransitionRequirement(
                    requirement_id=f"{template_id}:attack-energy",
                    code="attached_attack_energy",
                    quantity=None,
                    consumption=ResourceConsumption.REUSABLE,
                    evidence=("intrinsic_attack_rule",),
                ),
            )
            if kind == ActionKind.ATTACK
            else ()
        )
        costs: tuple[TransitionCost, ...] = ()
        if kind in {ActionKind.PLAY_CARD, ActionKind.ATTACH, ActionKind.EVOLVE, ActionKind.BENCH}:
            costs = (
                TransitionCost(
                    cost_id=f"{template_id}:committed-card",
                    code="commit_selected_card",
                    consumption=ResourceConsumption.COMMITTED,
                    evidence=("intrinsic_action_rule",),
                ),
            )
        elif kind in {ActionKind.RETREAT, ActionKind.PAY_COST}:
            costs = (
                TransitionCost(
                    cost_id=f"{template_id}:consumed-resource",
                    code=(
                        "retreat_payment"
                        if kind == ActionKind.RETREAT
                        else "consume_selected_resource"
                    ),
                    resource=(
                        "attached_energy"
                        if kind == ActionKind.RETREAT
                        else None
                    ),
                    consumption=ResourceConsumption.CONSUMED,
                    evidence=("intrinsic_action_rule",),
                ),
            )
        changes = (
            ()
            if selection or unknown
            else (
                TransitionStateChange(
                    change_id=f"{template_id}:described-change",
                    operation=None,
                    code=kind.value,
                    guaranteed=True,
                    authority=TransitionAuthority.INTRINSIC_RULE,
                    evidence=("intrinsic_rule_description",),
                ),
            )
        )
        window = ActionWindowFootprint(
            consumed=(
                (ActionWindow.ATTACHMENT,)
                if kind == ActionKind.ATTACH
                else (ActionWindow.EVOLUTION,)
                if kind == ActionKind.EVOLVE
                else (ActionWindow.RETREAT,)
                if kind == ActionKind.RETREAT
                else (ActionWindow.ATTACK,)
                if kind == ActionKind.ATTACK
                else (ActionWindow.ABILITY,)
                if kind == ActionKind.ABILITY
                else ()
            ),
            closed=(
                tuple(ActionWindow)
                if kind in {ActionKind.ATTACK, ActionKind.END_TURN}
                else ()
            ),
            evidence=("intrinsic_action_window",),
        )
        timing = (
            TransitionTiming(
                earliest=SemanticTimepoint.ATTACK_RESOLUTION,
                latest=SemanticTimepoint.ATTACK_RESOLUTION,
                confidence=1.0,
                evidence=("intrinsic_attack_timing",),
            )
            if kind == ActionKind.ATTACK
            else TransitionTiming(
                earliest=(
                    SemanticTimepoint.END_CURRENT_TURN
                    if kind == ActionKind.END_TURN
                    else SemanticTimepoint.CURRENT_PROMPT
                    if selection
                    else SemanticTimepoint.OWN_TURN_MAIN
                ),
                latest=(
                    SemanticTimepoint.END_CURRENT_TURN
                    if kind == ActionKind.END_TURN
                    else SemanticTimepoint.CURRENT_PROMPT
                    if selection
                    else SemanticTimepoint.BEFORE_CURRENT_ATTACK
                ),
                confidence=1.0,
                evidence=("intrinsic_action_timing",),
            )
        )
        outcome = TransitionOutcome(
            nature=(
                OutcomeNature.UNKNOWN
                if unknown
                else OutcomeNature.CONTINGENT
                if selection
                else OutcomeNature.DETERMINISTIC
            ),
            branches=(
                ()
                if selection or unknown
                else (
                    TransitionOutcomeBranch(
                        branch_id=f"{template_id}:rule",
                        label="intrinsic_rule_transition",
                        probability=None,
                        state_changes=changes,
                    ),
                )
            ),
            branch_coverage=0.0 if selection or unknown else 1.0,
            evidence=("intrinsic_rule_semantics",),
        )
        templates.append(
            SemanticActionTemplate(
                template_id=template_id,
                action_kind=kind,
                source_card_id=None,
                source_component=None,
                effect_ids=(),
                role_tags=(),
                activation_triggers=(),
                prerequisites=prerequisites,
                target=target,
                resource_costs=costs,
                state_changes=changes,
                window_footprint=window,
                ordering_constraints=(),
                repeatability=(
                    _unknown_repeatability("intrinsic_unknown_action")
                    if unknown
                    else _intrinsic_repeatability(kind)
                ),
                outcome=outcome,
                timing=timing,
                semantic_support=(
                    SemanticSupport.UNASSESSED
                    if unknown
                    else SemanticSupport.EXACT
                ),
                confidence=0.0 if unknown else 1.0,
                authorities=(
                    (TransitionAuthority.UNKNOWN,)
                    if unknown
                    else (TransitionAuthority.INTRINSIC_RULE,)
                ),
                provenance=(INTRINSIC_ACTION_SEMANTICS_VERSION,),
                unresolved_fields=(
                    ("action_kind",)
                    if unknown
                    else ("binding_target",)
                    if target.status == TargetBindingStatus.UNRESOLVED
                    else ()
                ),
            )
        )
    return tuple(templates)


def _reference(link: DefinitionLink | None) -> StableEntityReference | None:
    if link is None:
        return None
    runtime = link.runtime_card
    if (
        runtime is None
        and link.definition_card_id is None
        and not link.candidates
        and link.status == LinkStatus.NOT_APPLICABLE
    ):
        return None
    return StableEntityReference(
        card_id=(runtime.card_id if runtime is not None else link.definition_card_id),
        serial=(runtime.serial if runtime is not None else None),
        player_index=(
            int(runtime.player_index)
            if runtime is not None and runtime.player_index in (0, 1)
            else None
        ),
        component_references=tuple(candidate.reference for candidate in link.candidates),
        link_status=link.status,
    )


def _components(link: DefinitionLink | None) -> tuple[ComponentReference, ...]:
    return () if link is None else tuple(item.reference for item in link.candidates)


_TARGET_CONTEXTS = frozenset(
    {
        SelectContext.SETUP_ACTIVE_POKEMON,
        SelectContext.SETUP_BENCH_POKEMON,
        SelectContext.SWITCH,
        SelectContext.TO_ACTIVE,
        SelectContext.TO_BENCH,
        SelectContext.TO_FIELD,
        SelectContext.ATTACH_TO,
        SelectContext.DETACH_FROM,
        SelectContext.EFFECT_TARGET,
        SelectContext.HEAL,
        SelectContext.REMOVE_DAMAGE_COUNTER,
        SelectContext.AFFECT_SPECIAL_CONDITION,
        SelectContext.RECOVER_SPECIAL_CONDITION,
    }
)


def _action_kind(option: ActionOption, context: Any) -> ActionKind:
    if isinstance(option, AttackOption):
        return ActionKind.ATTACK
    if isinstance(option, PlayOption):
        return ActionKind.PLAY_CARD
    if isinstance(option, AttachOption):
        return ActionKind.ATTACH
    if isinstance(option, EvolveOption):
        return ActionKind.EVOLVE
    if isinstance(option, (AbilityOption, SkillOption)):
        return ActionKind.ABILITY
    if isinstance(option, RetreatOption):
        return ActionKind.RETREAT
    if isinstance(option, EndOption):
        return ActionKind.END_TURN
    if isinstance(option, (YesOption, NoOption, NumberOption, SpecialConditionOption)):
        return ActionKind.CHOOSE
    if isinstance(option, (DiscardOption, EnergyOption)) or context in {
        SelectContext.DISCARD,
        SelectContext.DISCARD_ENERGY,
        SelectContext.DISCARD_ENERGY_CARD,
        SelectContext.DISCARD_TOOL_CARD,
        SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
    }:
        return ActionKind.PAY_COST
    if context in _TARGET_CONTEXTS:
        return ActionKind.SELECT_TARGET
    if isinstance(option, (CardOption, ToolCardOption, EnergyCardOption)):
        return ActionKind.SELECT_RESOURCE
    if isinstance(option, UnknownOption):
        return ActionKind.UNKNOWN
    return ActionKind.UNKNOWN


def _exact_attack_target(parsed: ParsedObservation) -> StableEntityReference | None:
    snapshot = parsed.snapshot
    if snapshot is None or snapshot.decision_player_index is None:
        return None
    opponent = snapshot.player(PlayerIndex(1 - int(snapshot.decision_player_index)))
    active = opponent.active
    if active is None or active.card_id is None:
        return None
    return StableEntityReference(
        card_id=active.card_id,
        serial=active.serial,
        player_index=int(active.player_index),
        link_status=LinkStatus.CARD_ONLY,
    )


def _exact_own_active(parsed: ParsedObservation) -> StableEntityReference | None:
    snapshot = parsed.snapshot
    if snapshot is None or snapshot.decision_player_index is None:
        return None
    active = snapshot.player(snapshot.decision_player_index).active
    if active is None or active.card_id is None:
        return None
    return StableEntityReference(
        card_id=active.card_id,
        serial=active.serial,
        player_index=int(active.player_index),
        link_status=LinkStatus.CARD_ONLY,
    )


def _target_for_option(
    parsed: ParsedObservation,
    option: ActionOption,
    link: OptionDefinitionLink,
    templates: Sequence[SemanticActionTemplate],
) -> TransitionTarget:
    explicit = _reference(link.target)
    if (
        explicit is not None
        and explicit.serial is not None
        and explicit.link_status in {LinkStatus.EXACT, LinkStatus.CARD_ONLY}
    ):
        return TransitionTarget(
            status=TargetBindingStatus.EXACT,
            exact_entities=(explicit,),
            evidence=("cabt_option_target_link",),
        )
    if explicit is not None and explicit.link_status == LinkStatus.AMBIGUOUS:
        return TransitionTarget(
            status=TargetBindingStatus.AMBIGUOUS,
            alternative_components=explicit.component_references,
            evidence=("cabt_option_target_link_ambiguous",),
        )
    if isinstance(option, AttackOption):
        target = _exact_attack_target(parsed)
        if target is not None:
            return TransitionTarget(
                status=TargetBindingStatus.EXACT,
                exact_entities=(target,),
                evidence=("cabt_snapshot_opponent_active",),
            )
    if isinstance(option, RetreatOption):
        target = _exact_own_active(parsed)
        if target is not None:
            return TransitionTarget(
                status=TargetBindingStatus.EXACT,
                exact_entities=(target,),
                evidence=("cabt_snapshot_retreating_active",),
            )
    prompt = parsed.actionable_prompt
    if prompt is not None and prompt.context in _TARGET_CONTEXTS:
        selected = _reference(link.subject)
        if selected is not None:
            status = (
                TargetBindingStatus.EXACT
                if selected.link_status in {LinkStatus.EXACT, LinkStatus.CARD_ONLY}
                and selected.serial is not None
                else TargetBindingStatus.AMBIGUOUS
                if selected.link_status == LinkStatus.AMBIGUOUS
                else TargetBindingStatus.UNRESOLVED
            )
            return TransitionTarget(
                status=status,
                exact_entities=(selected,) if status == TargetBindingStatus.EXACT else (),
                alternative_components=selected.component_references,
                evidence=("cabt_dependent_target_selection",),
            )
    specifications = tuple(
        specification
        for template in templates
        for specification in template.target.specifications
    )
    if specifications:
        return TransitionTarget(
            status=TargetBindingStatus.DEFERRED_TO_DEPENDENT_PROMPT,
            specifications=specifications,
            evidence=("effect_ir_target_waits_for_cabt_prompt",),
        )
    if isinstance(option, (EndOption, NumberOption, YesOption, NoOption)):
        return TransitionTarget(status=TargetBindingStatus.NOT_APPLICABLE)
    return TransitionTarget(
        status=TargetBindingStatus.UNRESOLVED,
        evidence=("cabt_option_target_not_exposed",),
    )


def _intrinsic_window(kind: ActionKind, parsed: ParsedObservation) -> ActionWindowFootprint:
    if kind == ActionKind.ATTACH:
        return ActionWindowFootprint(consumed=(ActionWindow.ATTACHMENT,), evidence=("cabt_manual_attachment",))
    if kind == ActionKind.EVOLVE:
        return ActionWindowFootprint(consumed=(ActionWindow.EVOLUTION,), evidence=("cabt_evolution_target_window",))
    if kind == ActionKind.RETREAT:
        return ActionWindowFootprint(consumed=(ActionWindow.RETREAT,), evidence=("cabt_manual_retreat",))
    if kind == ActionKind.ATTACK:
        return ActionWindowFootprint(consumed=(ActionWindow.ATTACK,), closed=tuple(ActionWindow), evidence=("cabt_attack_ends_turn",))
    if kind == ActionKind.END_TURN:
        return ActionWindowFootprint(closed=tuple(ActionWindow), evidence=("cabt_end_closes_turn_windows",))
    if kind == ActionKind.ABILITY:
        return ActionWindowFootprint(consumed=(ActionWindow.ABILITY,), evidence=("cabt_ability_option",))
    if kind == ActionKind.PLAY_CARD:
        prompt = parsed.actionable_prompt
        raw_card = prompt.context_card if prompt is not None else None
        detail = canonical_json(raw_card) if raw_card is not None else ""
        consumed: tuple[ActionWindow, ...] = ()
        if "supporter" in detail.lower():
            consumed = (ActionWindow.SUPPORTER,)
        elif "stadium" in detail.lower():
            consumed = (ActionWindow.STADIUM,)
        return ActionWindowFootprint(consumed=consumed, evidence=("cabt_play_option",))
    return ActionWindowFootprint()


def _intrinsic_repeatability(kind: ActionKind) -> TransitionRepeatability:
    mapping = {
        ActionKind.ATTACH: (RepeatabilityStatus.AVAILABLE, 1, 1, "turn", "player"),
        ActionKind.RETREAT: (RepeatabilityStatus.AVAILABLE, 1, 1, "turn", "player"),
        ActionKind.ATTACK: (RepeatabilityStatus.AVAILABLE, 1, 1, "turn", "player"),
        ActionKind.EVOLVE: (RepeatabilityStatus.TARGET_SCOPED, 1, 1, "turn", "target"),
        ActionKind.ABILITY: (RepeatabilityStatus.SOURCE_SCOPED, None, None, "effect", "source"),
        ActionKind.END_TURN: (RepeatabilityStatus.AVAILABLE, 1, 1, "turn", "player"),
        ActionKind.CHOOSE: (RepeatabilityStatus.AVAILABLE, 1, 1, "prompt", "selection"),
        ActionKind.SELECT_TARGET: (RepeatabilityStatus.AVAILABLE, 1, 1, "prompt", "selection"),
        ActionKind.SELECT_RESOURCE: (RepeatabilityStatus.AVAILABLE, 1, 1, "prompt", "selection"),
        ActionKind.PAY_COST: (RepeatabilityStatus.AVAILABLE, 1, 1, "prompt", "selection"),
    }
    values = mapping.get(kind)
    if values is None:
        return TransitionRepeatability(
            status=RepeatabilityStatus.UNBOUNDED_WHILE_LEGAL,
            maximum_uses=None,
            remaining_uses=None,
            reset_window="cabt_legality",
            scope="player",
            evidence=("cabt_option_presence_only",),
        )
    status, maximum, remaining, reset, scope = values
    return TransitionRepeatability(
        status=status,
        maximum_uses=maximum,
        remaining_uses=remaining,
        reset_window=reset,
        scope=scope,
        evidence=("cabt_current_option_available",),
    )


def _intrinsic_costs_and_changes(
    option: ActionOption,
    kind: ActionKind,
    choice_index: int,
    source_entities: tuple[StableEntityReference, ...],
    target: TransitionTarget,
) -> tuple[tuple[TransitionCost, ...], tuple[TransitionStateChange, ...]]:
    prefix = f"intrinsic:{choice_index}:{kind.value}"
    costs: list[TransitionCost] = []
    changes: list[TransitionStateChange] = []
    if kind in {ActionKind.PLAY_CARD, ActionKind.BENCH}:
        costs.append(
            TransitionCost(
                cost_id=f"{prefix}:played-card",
                code="play_card_from_hand",
                providers=source_entities,
                consumption=ResourceConsumption.COMMITTED,
                evidence=("cabt_play_option",),
            )
        )
    elif kind in {ActionKind.ATTACH, ActionKind.EVOLVE}:
        costs.append(
            TransitionCost(
                cost_id=f"{prefix}:committed-card",
                code="commit_selected_card",
                providers=source_entities,
                consumption=ResourceConsumption.COMMITTED,
                evidence=("cabt_exact_legal_transition",),
            )
        )
    elif kind == ActionKind.PAY_COST:
        costs.append(
            TransitionCost(
                cost_id=f"{prefix}:selected-cost",
                code="consume_selected_resource",
                providers=source_entities,
                consumption=ResourceConsumption.CONSUMED,
                evidence=("cabt_cost_selection",),
            )
        )
    elif kind == ActionKind.RETREAT:
        costs.append(
            TransitionCost(
                cost_id=f"{prefix}:retreat-payment",
                code="retreat_payment",
                resource="attached_energy",
                quantity=None,
                providers=source_entities,
                consumption=ResourceConsumption.CONSUMED,
                evidence=("intrinsic_retreat_rule",),
            )
        )
    if kind in {
        ActionKind.ATTACH,
        ActionKind.EVOLVE,
        ActionKind.RETREAT,
        ActionKind.BENCH,
        ActionKind.END_TURN,
    }:
        changes.append(
            TransitionStateChange(
                change_id=f"{prefix}:state-change",
                operation=None,
                code=kind.value,
                guaranteed=True,
                authority=TransitionAuthority.INTRINSIC_RULE,
                evidence=("cabt_legal_intrinsic_action",),
            )
        )
    return tuple(costs), tuple(changes)


def _zone_from_area(area: Any) -> Zone | None:
    if area is None:
        return None
    zone = Zone.from_area(area)
    return None if zone == Zone.UNKNOWN else zone


def _source_zones(option: ActionOption) -> tuple[Zone, ...]:
    areas = []
    for attribute in (
        "area",
        "card_area",
        "evolution_area",
    ):
        zone = _zone_from_area(getattr(option, attribute, None))
        if zone is not None:
            areas.append(zone)
    if isinstance(option, PlayOption):
        areas.append(Zone.HAND)
    return tuple(sorted(set(areas), key=lambda item: item.value))


def _option_semantic_codes(
    option: ActionOption,
    context: Any,
    kind: ActionKind,
) -> tuple[str, ...]:
    codes = [
        f"context:{getattr(context, 'name', context)}",
        f"option:{getattr(option.option_type, 'name', option.option_type)}",
        f"action:{kind.value}",
    ]
    attack_id = getattr(option, "attack_id", None)
    if type(attack_id) is int:
        codes.append(f"attack_id:{attack_id}")
    return tuple(codes)


def _prompt_source_components(parsed: ParsedObservation) -> tuple[ComponentReference, ...]:
    for link in (parsed.definition_links.prompt_effect, parsed.definition_links.prompt_context):
        components = _components(link)
        if components:
            return components
    return ()


def _merge_template_fields(
    templates: Sequence[SemanticActionTemplate],
) -> tuple[
    tuple[TransitionRequirement, ...],
    tuple[TransitionCost, ...],
    tuple[TransitionStateChange, ...],
    tuple[TransitionOrderingConstraint, ...],
    TransitionOutcome,
    float,
    tuple[str, ...],
]:
    if not templates:
        return (
            (),
            (),
            (),
            (),
            TransitionOutcome(
                nature=OutcomeNature.UNKNOWN,
                branch_coverage=0.0,
                evidence=("no_static_template",),
            ),
            0.65,
            ("static_template",),
        )
    outcomes = tuple(template.outcome for template in templates)
    return (
        tuple(item for template in templates for item in template.prerequisites),
        tuple(item for template in templates for item in template.resource_costs),
        tuple(item for template in templates for item in template.state_changes),
        tuple(item for template in templates for item in template.ordering_constraints),
        _merge_outcomes(outcomes, "template-merge"),
        min(template.confidence for template in templates),
        tuple(
            sorted(
                {field for template in templates for field in template.unresolved_fields}
            )
        ),
    )


def build_transition_surface(
    parsed: ParsedObservation,
    *,
    deck_profile: DeckProfile | None,
) -> TransitionSurface:
    """Bind every current CABT option to descriptive transition semantics."""

    prompt = parsed.actionable_prompt
    snapshot = parsed.snapshot
    if prompt is None or snapshot is None or snapshot.decision_player_index is None:
        raise ValueError("transition surface requires an actionable CABT prompt and actor")
    if len(prompt.options) != len(parsed.definition_links.options):
        raise ValueError("transition surface option/link counts differ")
    prompt_identity = prompt_fingerprint(parsed)
    intrinsic_templates = {
        template.action_kind: template
        for template in compile_intrinsic_action_templates()
    }
    templates_by_component: dict[ComponentReference, list[SemanticActionTemplate]] = defaultdict(list)
    if deck_profile is not None:
        for template in deck_profile.action_templates:
            if template.source_component is not None:
                templates_by_component[template.source_component].append(template)
    profile_cards = {
        card.card_id: card for card in (deck_profile.cards if deck_profile else ())
    }
    prompt_components = _prompt_source_components(parsed)
    bindings: list[OptionTransitionBinding] = []
    diagnostics: list[str] = []

    for option, option_link in zip(prompt.options, parsed.definition_links.options):
        kind = _action_kind(option, prompt.context)
        subject_components = _components(option_link.subject)
        linked_reference = _reference(option_link.subject) or _reference(
            option_link.target
        )
        linked_definition = (
            profile_cards.get(linked_reference.card_id)
            if linked_reference is not None
            and linked_reference.card_id is not None
            else None
        )
        if (
            kind == ActionKind.PLAY_CARD
            and linked_definition is not None
            and linked_definition.is_basic_pokemon
        ):
            kind = ActionKind.BENCH
        source_components = prompt_components or subject_components
        templates = tuple(
            template
            for component in source_components
            for template in templates_by_component.get(component, ())
        )
        template_ids = tuple(template.template_id for template in templates)
        prerequisites, static_costs, static_changes, ordering, outcome, static_confidence, unresolved = _merge_template_fields(templates)
        source_reference = _reference(option_link.subject)
        if source_reference is None and kind in {
            ActionKind.SELECT_RESOURCE,
            ActionKind.PAY_COST,
        }:
            source_reference = _reference(option_link.target)
        if source_reference is None and kind == ActionKind.RETREAT:
            source_reference = _exact_own_active(parsed)
        source_entities = (source_reference,) if source_reference is not None else ()
        target = _target_for_option(parsed, option, option_link, templates)
        intrinsic_costs, intrinsic_changes = _intrinsic_costs_and_changes(
            option,
            kind,
            option.choice_index,
            source_entities,
            target,
        )
        unknown = set(unresolved)
        if not templates and kind in {
            ActionKind.ATTACH,
            ActionKind.EVOLVE,
            ActionKind.RETREAT,
            ActionKind.BENCH,
            ActionKind.END_TURN,
            ActionKind.CHOOSE,
            ActionKind.SELECT_TARGET,
            ActionKind.SELECT_RESOURCE,
            ActionKind.PAY_COST,
        }:
            unknown.discard("static_template")
        intrinsic_prerequisites: tuple[TransitionRequirement, ...] = ()
        if kind == ActionKind.ATTACK and not any(
            requirement.code == "attached_attack_energy"
            for requirement in prerequisites
        ):
            intrinsic_prerequisites = (
                TransitionRequirement(
                    requirement_id=f"intrinsic:{option.choice_index}:attack-energy",
                    code="attached_attack_energy",
                    quantity=None,
                    consumption=ResourceConsumption.REUSABLE,
                    evidence=("cabt_attack_option_currently_usable",),
                ),
            )
            unknown.add("attack_energy_requirement")
        if kind == ActionKind.RETREAT:
            unknown.update({"resource_cost_quantity", "replacement_target"})
        confidence = static_confidence
        if isinstance(option, UnknownOption) or option.issues:
            unknown.add("cabt_option_semantics")
            confidence = min(confidence, 0.25)
        if not isinstance(prompt.context, SelectContext):
            unknown.add("cabt_prompt_context")
            confidence = min(confidence, 0.25)
        if source_components and not templates and kind not in {
            ActionKind.ATTACH,
            ActionKind.EVOLVE,
            ActionKind.RETREAT,
            ActionKind.END_TURN,
            ActionKind.CHOOSE,
            ActionKind.SELECT_TARGET,
            ActionKind.SELECT_RESOURCE,
            ActionKind.PAY_COST,
        }:
            unknown.add("static_template")
        if target.status in {TargetBindingStatus.UNRESOLVED, TargetBindingStatus.AMBIGUOUS}:
            unknown.add("exact_target")
        if kind == ActionKind.UNKNOWN:
            unknown.add("action_kind")
        intrinsic_window = _intrinsic_window(kind, parsed)
        if kind == ActionKind.PLAY_CARD and linked_definition is not None:
            if linked_definition.is_supporter:
                intrinsic_window = ActionWindowFootprint(
                    consumed=(ActionWindow.SUPPORTER,),
                    evidence=("printed_supporter_rule",),
                )
            elif linked_definition.is_stadium:
                intrinsic_window = ActionWindowFootprint(
                    consumed=(ActionWindow.STADIUM,),
                    evidence=("printed_stadium_rule",),
                )
        template_windows = tuple(template.window_footprint for template in templates)
        window = ActionWindowFootprint(
            consumed=(
                *intrinsic_window.consumed,
                *(item for footprint in template_windows for item in footprint.consumed),
            ),
            closed=(
                *intrinsic_window.closed,
                *(item for footprint in template_windows for item in footprint.closed),
            ),
            evidence=(
                *intrinsic_window.evidence,
                *(item for footprint in template_windows for item in footprint.evidence),
            ),
        )
        repeatability = next(
            (
                template.repeatability
                for template in templates
                if template.repeatability.status != RepeatabilityStatus.UNKNOWN
            ),
            _intrinsic_repeatability(kind),
        )
        if set(intrinsic_window.consumed).intersection(
            {ActionWindow.SUPPORTER, ActionWindow.STADIUM}
        ):
            repeatability = TransitionRepeatability(
                status=RepeatabilityStatus.AVAILABLE,
                maximum_uses=1,
                remaining_uses=1,
                reset_window="turn",
                scope="player",
                evidence=("printed_once_per_turn_rule",),
            )
        authorities = {
            TransitionAuthority.CABT_LEGAL,
            TransitionAuthority.INTRINSIC_RULE,
            *(authority for template in templates for authority in template.authorities),
        }
        bindings.append(
            OptionTransitionBinding(
                choice_index=option.choice_index,
                action_kind=kind,
                semantic_codes=_option_semantic_codes(
                    option,
                    prompt.context,
                    kind,
                ),
                role_tags=tuple(
                    tag for template in templates for tag in template.role_tags
                ),
                template_ids=(
                    *template_ids,
                    intrinsic_templates.get(
                        kind,
                        intrinsic_templates[ActionKind.UNKNOWN],
                    ).template_id,
                ),
                source_components=source_components,
                source_entities=source_entities,
                source_zones=_source_zones(option),
                target=target,
                prerequisites=(*prerequisites, *intrinsic_prerequisites),
                resource_costs=(*static_costs, *intrinsic_costs),
                state_changes=(*static_changes, *intrinsic_changes),
                window_footprint=window,
                ordering_constraints=ordering,
                repeatability=repeatability,
                outcome=(
                    outcome
                    if templates
                    else TransitionOutcome(
                        nature=(
                            OutcomeNature.UNKNOWN
                            if kind == ActionKind.UNKNOWN
                            else OutcomeNature.CONTINGENT
                            if kind in {
                                ActionKind.CHOOSE,
                                ActionKind.SELECT_TARGET,
                                ActionKind.SELECT_RESOURCE,
                                ActionKind.PAY_COST,
                            }
                            else OutcomeNature.DETERMINISTIC
                        ),
                        branches=(
                            ()
                            if kind in {
                                ActionKind.UNKNOWN,
                                ActionKind.CHOOSE,
                                ActionKind.SELECT_TARGET,
                                ActionKind.SELECT_RESOURCE,
                                ActionKind.PAY_COST,
                            }
                            else (
                                TransitionOutcomeBranch(
                                    branch_id=f"intrinsic:{kind.value}:{option.choice_index}",
                                    label="cabt_intrinsic_transition",
                                    probability=None,
                                    state_changes=intrinsic_changes,
                                ),
                            )
                        ),
                        branch_coverage=(
                            1.0
                            if kind not in {
                                ActionKind.UNKNOWN,
                                ActionKind.CHOOSE,
                                ActionKind.SELECT_TARGET,
                                ActionKind.SELECT_RESOURCE,
                                ActionKind.PAY_COST,
                            }
                            else 0.0
                        ),
                        evidence=("intrinsic_action_semantics",),
                    )
                ),
                timing=_current_prompt_timing(),
                authorities=tuple(authorities),
                confidence=confidence,
                unresolved_fields=tuple(unknown),
            )
        )
        if unknown:
            diagnostics.append(
                f"option:{option.choice_index}:unresolved:{','.join(sorted(unknown))}"
            )
    surface_payload = {
        "version": STRATEGIC_TRANSITION_VERSION,
        "intrinsic": INTRINSIC_ACTION_SEMANTICS_VERSION,
        "prompt": prompt_identity,
        "actor": int(snapshot.decision_player_index),
        "minimum": prompt.min_count,
        "maximum": prompt.max_count,
        "bindings": bindings,
    }
    return TransitionSurface(
        prompt_fingerprint=prompt_identity,
        actor=snapshot.decision_player_index,
        minimum_selections=max(0, prompt.min_count or 0),
        maximum_selections=max(0, prompt.max_count or 0),
        option_bindings=tuple(bindings),
        fingerprint=_fingerprint(surface_payload),
        diagnostics=tuple(diagnostics),
    )


def bind_candidate_transitions(
    surface: TransitionSurface,
    candidates: Sequence[CandidateSelection],
) -> tuple[BoundStrategicTransition, ...]:
    return tuple(surface.bind_candidate(candidate) for candidate in candidates)


def _merge_targets(targets: Sequence[TransitionTarget]) -> TransitionTarget:
    if not targets:
        return TransitionTarget(status=TargetBindingStatus.NOT_APPLICABLE)
    exact = tuple(entity for target in targets for entity in target.exact_entities)
    specifications = tuple(spec for target in targets for spec in target.specifications)
    alternatives = tuple(component for target in targets for component in target.alternative_components)
    statuses = {target.status for target in targets}
    if exact and statuses <= {TargetBindingStatus.EXACT, TargetBindingStatus.NOT_APPLICABLE}:
        status = TargetBindingStatus.EXACT
    elif specifications and statuses <= {
        TargetBindingStatus.DEFERRED_TO_DEPENDENT_PROMPT,
        TargetBindingStatus.NOT_APPLICABLE,
    }:
        status = TargetBindingStatus.DEFERRED_TO_DEPENDENT_PROMPT
    elif TargetBindingStatus.AMBIGUOUS in statuses:
        status = TargetBindingStatus.AMBIGUOUS
    elif statuses == {TargetBindingStatus.NOT_APPLICABLE}:
        status = TargetBindingStatus.NOT_APPLICABLE
    else:
        status = TargetBindingStatus.UNRESOLVED
    return TransitionTarget(
        status=status,
        specifications=specifications,
        exact_entities=exact if status == TargetBindingStatus.EXACT else (),
        alternative_components=alternatives,
        evidence=tuple(evidence for target in targets for evidence in target.evidence),
    )


def _merge_outcomes(outcomes: Sequence[TransitionOutcome], prefix: str) -> TransitionOutcome:
    if not outcomes:
        return TransitionOutcome(
            nature=OutcomeNature.UNKNOWN,
            branch_coverage=0.0,
            evidence=("outcome_missing",),
        )
    natures = {outcome.nature for outcome in outcomes}
    if OutcomeNature.UNKNOWN in natures:
        nature = OutcomeNature.UNKNOWN
    elif OutcomeNature.STOCHASTIC in natures:
        nature = OutcomeNature.STOCHASTIC
    elif OutcomeNature.CONTINGENT in natures:
        nature = OutcomeNature.CONTINGENT
    else:
        nature = OutcomeNature.DETERMINISTIC
    branches = tuple(branch for outcome in outcomes for branch in outcome.branches)
    coverage = min(outcome.branch_coverage for outcome in outcomes)
    if nature != OutcomeNature.STOCHASTIC:
        branches = tuple(
            TransitionOutcomeBranch(
                branch_id=f"{prefix}:{index}:{branch.branch_id}",
                label=branch.label,
                probability=None,
                state_changes=branch.state_changes,
            )
            for index, branch in enumerate(branches)
        )
    return TransitionOutcome(
        nature=nature,
        branches=branches,
        branch_coverage=coverage,
        evidence=tuple(evidence for outcome in outcomes for evidence in outcome.evidence),
    )


def _merge_repeatability(values: Sequence[TransitionRepeatability]) -> TransitionRepeatability:
    if not values:
        return _unknown_repeatability("repeatability_missing")
    status = values[0].status if len({value.status for value in values}) == 1 else RepeatabilityStatus.UNKNOWN
    maxima = tuple(value.maximum_uses for value in values if value.maximum_uses is not None)
    remaining = tuple(value.remaining_uses for value in values if value.remaining_uses is not None)
    return TransitionRepeatability(
        status=status,
        maximum_uses=min(maxima) if maxima else None,
        remaining_uses=min(remaining) if remaining else None,
        reset_window=values[0].reset_window if len({value.reset_window for value in values}) == 1 else "mixed",
        scope=values[0].scope if len({value.scope for value in values}) == 1 else "mixed",
        evidence=tuple(evidence for value in values for evidence in value.evidence),
    )


def _merge_timing(values: Sequence[TransitionTiming]) -> TransitionTiming:
    if not values:
        return TransitionTiming(
            earliest=SemanticTimepoint.UNKNOWN,
            latest=SemanticTimepoint.UNKNOWN,
            confidence=0.0,
            evidence=("timing_missing",),
        )
    known_earliest = tuple(value.earliest for value in values if value.earliest != SemanticTimepoint.UNKNOWN)
    known_latest = tuple(value.latest for value in values if value.latest != SemanticTimepoint.UNKNOWN)
    return TransitionTiming(
        earliest=min(known_earliest, key=lambda item: item.rank) if known_earliest else SemanticTimepoint.UNKNOWN,
        latest=max(known_latest, key=lambda item: item.rank) if known_latest else SemanticTimepoint.UNKNOWN,
        confidence=min(value.confidence for value in values),
        evidence=tuple(evidence for value in values for evidence in value.evidence),
    )


__all__ = [
    "INTRINSIC_ACTION_SEMANTICS_VERSION",
    "STRATEGIC_TRANSITION_VERSION",
    "ActionKind",
    "ActionWindowFootprint",
    "BoundStrategicTransition",
    "OptionTransitionBinding",
    "OrderingRelation",
    "OutcomeNature",
    "RepeatabilityStatus",
    "ResourceConsumption",
    "SemanticActionTemplate",
    "SemanticTimepoint",
    "TargetBindingStatus",
    "TransitionAuthority",
    "TransitionCost",
    "TransitionOrderingConstraint",
    "TransitionOutcome",
    "TransitionOutcomeBranch",
    "TransitionRepeatability",
    "TransitionRequirement",
    "TransitionStateChange",
    "TransitionSurface",
    "TransitionTarget",
    "TransitionTiming",
    "bind_candidate_transitions",
    "build_transition_surface",
    "compile_action_templates",
]
