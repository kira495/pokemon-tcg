"""Draw and information-gathering action annotations."""

from __future__ import annotations

from ...effects.ir import (
    ChoiceNode,
    ConditionalNode,
    CostGateNode,
    Literal,
    OperationKind,
    OptionalNode,
    PerformNode,
    SequenceNode,
    SimultaneousNode,
)
from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    candidate_has_role,
    signal,
)


def _literal_nonnegative_int(value: object) -> int | None:
    if isinstance(value, Literal):
        value = value.value
    if isinstance(value, bool) or not isinstance(value, int) or value < 0:
        return None
    return value


def _targets_self(value: object) -> bool:
    if isinstance(value, Literal):
        value = value.value
    if isinstance(value, str):
        label = value.lower()
        return "self" in label and "opponent" not in label
    return False


def _mandatory_self_draws(node: object) -> int:
    """Return only a statically proven lower bound on mandatory own draws."""

    if isinstance(node, PerformNode):
        operation = node.operation
        if (
            operation.kind == OperationKind.DRAW_CARDS
            and _targets_self(operation.target)
        ):
            return _literal_nonnegative_int(operation.amount) or 0
        return 0
    if isinstance(node, (SequenceNode, SimultaneousNode)):
        return sum(_mandatory_self_draws(child) for child in node.children)
    if isinstance(node, ConditionalNode):
        alternatives = [_mandatory_self_draws(node.then_effect)]
        alternatives.append(
            _mandatory_self_draws(node.else_effect)
            if node.else_effect is not None
            else 0
        )
        return min(alternatives)
    if isinstance(node, OptionalNode):
        return 0
    if isinstance(node, ChoiceNode):
        return min(
            (
                _mandatory_self_draws(option.effect)
                for option in node.options
            ),
            default=0,
        )
    if isinstance(node, CostGateNode):
        return sum(
            _mandatory_self_draws(cost) for cost in node.costs
        ) + _mandatory_self_draws(node.effect)
    return 0


def _candidate_effects(
    context: PlannerContext,
    candidate: CandidateSelection,
):
    accepted = frozenset(candidate.source_components)
    if not accepted:
        return ()
    effects = []
    for card_id in sorted({component.card_id for component in accepted}):
        definition = context.definitions.get(card_id)
        if definition is None:
            continue
        candidates = [
            *definition.semantic_effects,
            *(
                effect
                for skill in definition.skills
                for effect in skill.semantic_effects
            ),
            *(
                effect
                for attack in definition.attacks
                for effect in attack.semantic_effects
            ),
        ]
        effects.extend(
            effect
            for effect in candidates
            if effect.source.component_reference in accepted
        )
    by_id = {
        effect.effect_id: effect
        for effect in effects
    }
    return tuple(
        by_id[effect_id]
        for effect_id in sorted(by_id)
    )


class InformationPlanner:
    """Value actor-visible information without inventing hidden identities."""

    code = "information"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        draws = candidate_has_role(candidate, MechanicRole.DRAW)
        looks = candidate_has_role(
            candidate,
            MechanicRole.LOOK_OR_REORDER,
        )
        if not (draws or looks):
            return None

        tags = ["information_action"]
        reasons = []
        if draws:
            tags.append("draw_action")
            reasons.append("candidate_draws_actor_visible_cards")
        if looks:
            tags.append("look_or_reorder_action")
            reasons.append("candidate_reveals_or_reorders_actor_visible_cards")

        information_value = 0.8 if draws and looks else 0.65 if draws else 0.4
        signals = [
            signal(
                "information_gain",
                information_value,
                candidate.generation_confidence,
                "candidate_produces_actor_visible_information",
            )
        ]

        mandatory_draws = sum(
            _mandatory_self_draws(effect.body)
            for effect in _candidate_effects(context, candidate)
        )
        snapshot = context.snapshot
        deck_count = (
            snapshot.player(context.actor).deck_count
            if snapshot is not None
            else None
        )
        if (
            mandatory_draws > 0
            and deck_count is not None
            and mandatory_draws > deck_count
        ):
            tags.append("concrete_self_deck_out")
            reasons.append("mandatory_draw_exceeds_observed_deck")
            signals.append(
                signal(
                    "deck_out_risk",
                    1.0,
                    1.0,
                    "candidate_concretely_decks_out",
                    f"mandatory_draws={mandatory_draws}",
                    f"deck_count={deck_count}",
                )
            )

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
        )


__all__ = ["InformationPlanner"]
