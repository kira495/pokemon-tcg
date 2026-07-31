"""Composable, mechanic-general planner annotations.

Planners never change a candidate's legal selection tuple.  They attach
bounded signals and inspectable strategic consequences for the evaluator.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Protocol

from ...actions import ActionOption
from ...links import OptionDefinitionLink
from ...models import (
    CardDefinition,
    CardReference,
    PlayerIndex,
    PokemonInPlay,
)
from ..candidates import (
    CandidateSelection,
    StableEntityReference,
    prompt_fingerprint,
)
from ..contracts import MechanicRole
from ..knowledge import (
    CardSetQuery,
    EnergyResourceQuery,
    EvolutionPathQuery,
    MechanicRoleQuery,
    QuantityBasis,
)
from ..plans import Obligation, Plan, PlanKind, Requirement
from ..strategic_state import StrategicState


PLANNER_ANNOTATION_VERSION = "planner-annotation.v2"


@dataclass(frozen=True, kw_only=True)
class PlannerSignal:
    """One normalized evaluator input contributed by a planner."""

    component: str
    value: float
    confidence: float
    code: str
    evidence: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if not self.component:
            raise ValueError("planner signal component must not be empty")
        if not self.code:
            raise ValueError("planner signal code must not be empty")
        if (
            isinstance(self.value, bool)
            or not isinstance(self.value, (int, float))
            or not math.isfinite(float(self.value))
            or not -1.0 <= float(self.value) <= 1.0
        ):
            raise ValueError("planner signal value must be finite in [-1, 1]")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("planner signal confidence must be in [0, 1]")
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "confidence", float(self.confidence))
        object.__setattr__(
            self,
            "evidence",
            tuple(sorted(set(self.evidence))),
        )


@dataclass(frozen=True, kw_only=True)
class PlannerAnnotation:
    """Composable semantic assessment for exactly one candidate."""

    candidate_id: str
    planner_codes: tuple[str, ...] = ()
    role_tags: tuple[str, ...] = ()
    signals: tuple[PlannerSignal, ...] = ()
    reason_codes: tuple[str, ...] = ()
    protected: bool = False
    obligations_completed: tuple[str, ...] = ()
    obligations_preserved: tuple[str, ...] = ()
    obligations_damaged: tuple[str, ...] = ()
    plans_enabled: tuple[str, ...] = ()
    plans_disabled: tuple[str, ...] = ()
    confidence: float = 1.0
    version: str = PLANNER_ANNOTATION_VERSION

    def __post_init__(self) -> None:
        if not self.candidate_id:
            raise ValueError("planner annotation candidate_id is required")
        if (
            isinstance(self.confidence, bool)
            or not isinstance(self.confidence, (int, float))
            or not 0.0 <= float(self.confidence) <= 1.0
        ):
            raise ValueError("planner annotation confidence must be in [0, 1]")
        for name in (
            "planner_codes",
            "role_tags",
            "reason_codes",
            "obligations_completed",
            "obligations_preserved",
            "obligations_damaged",
            "plans_enabled",
            "plans_disabled",
        ):
            object.__setattr__(
                self,
                name,
                tuple(sorted(set(getattr(self, name)))),
            )
        object.__setattr__(self, "confidence", float(self.confidence))

    @property
    def component_values(self) -> Mapping[str, float]:
        values: dict[str, float] = {}
        for signal in self.signals:
            values[signal.component] = (
                values.get(signal.component, 0.0) + signal.value
            )
        return {
            component: max(-1.0, min(1.0, value))
            for component, value in sorted(values.items())
        }

    @property
    def component_confidence(self) -> Mapping[str, float]:
        values: dict[str, list[float]] = {}
        for signal in self.signals:
            values.setdefault(signal.component, []).append(signal.confidence)
        return {
            component: min(confidences)
            for component, confidences in sorted(values.items())
        }


@dataclass(frozen=True, kw_only=True)
class PlannerContext:
    strategic_state: StrategicState
    definitions: Mapping[int, CardDefinition]

    @property
    def observation(self):
        return self.strategic_state.observation

    @property
    def prompt(self):
        return self.observation.actionable_prompt

    @property
    def snapshot(self):
        return self.observation.snapshot

    @property
    def actor(self) -> PlayerIndex:
        return self.strategic_state.decision_player

    @property
    def ledger(self):
        return self.strategic_state.resource_ledger

    def selected_options(
        self,
        candidate: CandidateSelection,
    ) -> tuple[ActionOption, ...]:
        prompt = self.prompt
        if prompt is None:
            return ()
        return tuple(
            prompt.options[index] for index in candidate.selected_indices
        )

    def selected_option_links(
        self,
        candidate: CandidateSelection,
    ) -> tuple[OptionDefinitionLink, ...]:
        return tuple(
            self.observation.definition_links.options[index]
            for index in candidate.selected_indices
        )

    def definition(
        self,
        reference: StableEntityReference | CardReference | None,
    ) -> CardDefinition | None:
        if reference is None or reference.card_id is None:
            return None
        return self.definitions.get(reference.card_id)

    def plans(
        self,
        *kinds: PlanKind,
    ) -> tuple[Plan, ...]:
        accepted = frozenset(kinds)
        return tuple(
            plan
            for plan in self.strategic_state.plans
            if plan.actor == self.actor
            and (not accepted or plan.kind in accepted)
        )

    def obligations_for_plans(
        self,
        plan_ids: Iterable[str],
    ) -> tuple[Obligation, ...]:
        accepted = frozenset(plan_ids)
        return tuple(
            obligation
            for obligation in self.strategic_state.obligations
            if obligation.plan_id in accepted
        )

    def requirement_for(
        self,
        obligation: Obligation,
    ) -> Requirement | None:
        return next(
            (
                requirement
                for plan in self.strategic_state.plans
                if plan.plan_id == obligation.plan_id
                for requirement in plan.requirements
                if requirement.requirement_id == obligation.requirement_id
            ),
            None,
        )

    def pokemon(
        self,
        reference: StableEntityReference | CardReference | None,
    ) -> PokemonInPlay | None:
        snapshot = self.snapshot
        if snapshot is None or reference is None:
            return None
        serial_matches: list[PokemonInPlay] = []
        card_matches: list[PokemonInPlay] = []
        for player in snapshot.players:
            for pokemon in (*player.active_slots, *player.bench):
                if pokemon is None:
                    continue
                if (
                    reference.player_index is not None
                    and pokemon.player_index != reference.player_index
                ):
                    continue
                if (
                    reference.serial is not None
                    and pokemon.serial == reference.serial
                ):
                    serial_matches.append(pokemon)
                if (
                    reference.card_id is not None
                    and pokemon.card_id == reference.card_id
                ):
                    card_matches.append(pokemon)
        if len(serial_matches) == 1:
            return serial_matches[0]
        return card_matches[0] if len(card_matches) == 1 else None


class Planner(Protocol):
    code: str

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        """Return this planner's contribution or None when not applicable."""


def signal(
    component: str,
    value: float,
    confidence: float,
    code: str,
    *evidence: str,
) -> PlannerSignal:
    return PlannerSignal(
        component=component,
        value=value,
        confidence=confidence,
        code=code,
        evidence=tuple(evidence),
    )


def annotation(
    candidate: CandidateSelection,
    *,
    planner: str,
    role_tags: Iterable[str] = (),
    signals: Iterable[PlannerSignal] = (),
    reason_codes: Iterable[str] = (),
    protected: bool = False,
    obligations_completed: Iterable[str] = (),
    obligations_preserved: Iterable[str] = (),
    obligations_damaged: Iterable[str] = (),
    plans_enabled: Iterable[str] = (),
    plans_disabled: Iterable[str] = (),
    confidence: float | None = None,
) -> PlannerAnnotation:
    contributions = tuple(signals)
    resolved_confidence = (
        min(
            (
                candidate.generation_confidence,
                *(item.confidence for item in contributions),
            )
        )
        if confidence is None
        else min(confidence, candidate.generation_confidence)
    )
    return PlannerAnnotation(
        candidate_id=candidate.candidate_id,
        planner_codes=(planner,),
        role_tags=tuple(role_tags),
        signals=contributions,
        reason_codes=tuple(reason_codes),
        protected=protected or candidate.unknown_semantics,
        obligations_completed=tuple(obligations_completed),
        obligations_preserved=tuple(obligations_preserved),
        obligations_damaged=tuple(obligations_damaged),
        plans_enabled=tuple(plans_enabled),
        plans_disabled=tuple(plans_disabled),
        confidence=resolved_confidence,
    )


def combine_annotations(
    candidate: CandidateSelection,
    annotations: Iterable[PlannerAnnotation | None],
) -> PlannerAnnotation:
    present = tuple(item for item in annotations if item is not None)
    if any(item.candidate_id != candidate.candidate_id for item in present):
        raise ValueError("cannot combine annotations for different candidates")
    return PlannerAnnotation(
        candidate_id=candidate.candidate_id,
        planner_codes=tuple(
            code for item in present for code in item.planner_codes
        ),
        role_tags=(
            *candidate.role_tags,
            *(tag for item in present for tag in item.role_tags),
        ),
        signals=tuple(
            item for annotation_item in present for item in annotation_item.signals
        ),
        reason_codes=tuple(
            reason
            for item in present
            for reason in item.reason_codes
        ),
        protected=candidate.unknown_semantics
        or any(item.protected for item in present),
        obligations_completed=tuple(
            obligation
            for item in present
            for obligation in item.obligations_completed
        ),
        obligations_preserved=tuple(
            obligation
            for item in present
            for obligation in item.obligations_preserved
        ),
        obligations_damaged=tuple(
            obligation
            for item in present
            for obligation in item.obligations_damaged
        ),
        plans_enabled=tuple(
            plan for item in present for plan in item.plans_enabled
        ),
        plans_disabled=tuple(
            plan for item in present for plan in item.plans_disabled
        ),
        confidence=min(
            (
                candidate.generation_confidence,
                *(item.confidence for item in present),
            )
        ),
    )


def annotate_candidate(
    context: PlannerContext,
    candidate: CandidateSelection,
    planners: Sequence[Planner],
) -> PlannerAnnotation:
    """Compose deterministic contributions without changing legality."""

    prompt = context.prompt
    if prompt is None or prompt.validate_selection(candidate.selected_indices):
        raise ValueError("planner received a candidate invalid for its prompt")
    expected = prompt_fingerprint(context.observation)
    if candidate.prompt_fingerprint != expected:
        # A stale candidate from another prompt can pass index validation
        # yet resolve every index to a semantically different option.
        raise ValueError(
            "planner received a candidate bound to a different prompt"
        )
    return combine_annotations(
        candidate,
        (
            planner.annotate(context, candidate)
            for planner in planners
        ),
    )


def annotate_candidates(
    context: PlannerContext,
    candidates: Sequence[CandidateSelection],
    planners: Sequence[Planner],
) -> tuple[PlannerAnnotation, ...]:
    return tuple(
        annotate_candidate(context, candidate, planners)
        for candidate in candidates
    )


def candidate_has_role(
    candidate: CandidateSelection,
    *roles: MechanicRole,
) -> bool:
    return any(role.value in candidate.role_tags for role in roles)


def entity_key(
    reference: StableEntityReference | CardReference,
) -> str:
    if reference.serial is not None:
        return f"serial:{reference.player_index}:{reference.serial}"
    return f"card:{reference.player_index}:{reference.card_id}"


def reference_matches(
    left: StableEntityReference | CardReference,
    right: StableEntityReference | CardReference,
) -> bool:
    if (
        left.player_index is not None
        and right.player_index is not None
        and left.player_index != right.player_index
    ):
        return False
    if left.serial is not None and right.serial is not None:
        return left.serial == right.serial
    return (
        left.card_id is not None
        and right.card_id is not None
        and left.card_id == right.card_id
    )


def candidate_card_references(
    candidate: CandidateSelection,
) -> tuple[StableEntityReference, ...]:
    return (*candidate.subject_references, *candidate.target_references)


def query_accepts_card(
    context: PlannerContext,
    query: object,
    card_id: int,
) -> bool:
    if getattr(query, "owner", context.actor) != context.actor:
        return False
    definition = context.definitions.get(card_id)
    if isinstance(query, CardSetQuery):
        return card_id in query.card_ids
    if isinstance(query, EvolutionPathQuery):
        return card_id in query.target_card_ids
    if isinstance(query, EnergyResourceQuery):
        return (
            query.quantity_basis == QuantityBasis.PHYSICAL_CARDS
            and definition is not None
            and definition.is_energy
            and (
                not query.energy_types
                or definition.energy_type in query.energy_types
            )
        )
    if isinstance(query, MechanicRoleQuery):
        profile = (
            context.strategic_state.actor_deck_profile
            or context.strategic_state.controlled_deck_profile
        )
        required = {
            f"{key}={value}"
            for key, value in query.required_parameters
        }
        return any(
            source.card_id == card_id
            and source.role == query.role
            and required.issubset(source.target_constraints)
            for source in profile.capability_sources
        )
    return False


def _actor_obligations(
    context: PlannerContext,
) -> tuple[Obligation, ...]:
    actor_plan_ids = {
        plan.plan_id
        for plan in context.strategic_state.plans
        if plan.actor == context.actor
    }
    return tuple(
        obligation
        for obligation in context.strategic_state.obligations
        if obligation.plan_id in actor_plan_ids
    )


@dataclass(frozen=True, kw_only=True)
class ObligationImpact:
    completed: tuple[str, ...] = ()
    preserved: tuple[str, ...] = ()
    damaged: tuple[str, ...] = ()
    plans_enabled: tuple[str, ...] = ()
    plans_disabled: tuple[str, ...] = ()
    unique_loss_value: float = 0.0
    confidence: float = 1.0


def acquisition_impact(
    context: PlannerContext,
    card_ids: Iterable[int],
) -> ObligationImpact:
    """Find obligations for which selected cards are direct satisfiers."""

    selected = tuple(card_ids)
    completed: list[str] = []
    plans: list[str] = []
    confidence = 1.0
    for obligation in _actor_obligations(context):
        requirement = context.requirement_for(obligation)
        if requirement is None:
            continue
        if any(
            query_accepts_card(
                context,
                query,
                card_id,
            )
            for card_id in selected
            for query in (
                requirement.resource_query,
                *requirement.alternatives,
            )
        ):
            completed.append(obligation.obligation_id)
            plans.append(obligation.plan_id)
            confidence = min(confidence, obligation.confidence)
    return ObligationImpact(
        completed=tuple(completed),
        plans_enabled=tuple(plans),
        confidence=confidence,
    )


def discard_obligation_impact(
    context: PlannerContext,
    card_ids: Iterable[int],
) -> ObligationImpact:
    """Evaluate the selected discard tuple jointly against all obligations."""

    selected = tuple(card_ids)
    completed: list[str] = []
    preserved: list[str] = []
    damaged: list[str] = []
    enabled: list[str] = []
    disabled: list[str] = []
    loss = 0.0
    confidence = 1.0

    for obligation in _actor_obligations(context):
        requirement = context.requirement_for(obligation)
        if requirement is None:
            continue
        queries = (
            requirement.resource_query,
            *requirement.alternatives,
        )
        matching_by_query = tuple(
            sum(
                query_accepts_card(context, query, card_id)
                for card_id in selected
            )
            for query in queries
        )
        if not any(matching_by_query):
            preserved.append(obligation.obligation_id)
            continue

        counts = tuple(context.ledger.query(query) for query in queries)
        remaining_possible = tuple(
            max(0, count.possibly_available - matching)
            for count, matching in zip(
                counts,
                matching_by_query,
                strict=True,
            )
        )
        remaining_proven = tuple(
            max(0, count.proven_available - matching)
            for count, matching in zip(
                counts,
                matching_by_query,
                strict=True,
            )
        )
        confidence = min(
            confidence,
            obligation.confidence,
            *(count.confidence for count in counts),
        )
        if all(
            remaining < requirement.quantity
            for remaining in remaining_possible
        ):
            damaged.append(obligation.obligation_id)
            disabled.append(obligation.plan_id)
            loss += (
                obligation.failure_cost
                * obligation.urgency
                * max(0.25, obligation.completion_value)
            )
        elif all(
            remaining < requirement.quantity
            for remaining in remaining_proven
        ):
            damaged.append(obligation.obligation_id)
            disabled.append(obligation.plan_id)
            loss += 0.5 * obligation.failure_cost * obligation.urgency
        else:
            preserved.append(obligation.obligation_id)
            enabled.append(obligation.plan_id)

    return ObligationImpact(
        completed=tuple(completed),
        preserved=tuple(preserved),
        damaged=tuple(damaged),
        plans_enabled=tuple(enabled),
        plans_disabled=tuple(disabled),
        unique_loss_value=min(1.0, loss),
        confidence=confidence,
    )


__all__ = [
    "PLANNER_ANNOTATION_VERSION",
    "ObligationImpact",
    "Planner",
    "PlannerAnnotation",
    "PlannerContext",
    "PlannerSignal",
    "acquisition_impact",
    "annotate_candidate",
    "annotate_candidates",
    "annotation",
    "candidate_card_references",
    "candidate_has_role",
    "combine_annotations",
    "discard_obligation_impact",
    "entity_key",
    "query_accepts_card",
    "reference_matches",
    "signal",
]
