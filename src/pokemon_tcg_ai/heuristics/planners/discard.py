"""Joint discard-set annotations with obligation shadow costs."""

from __future__ import annotations

from ...actions import CardOption, DiscardOption
from ...cabt_protocol import SelectContext
from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    candidate_card_references,
    candidate_has_role,
    discard_obligation_impact,
    signal,
)


_DISCARD_CONTEXTS = frozenset(
    {
        SelectContext.DISCARD,
        SelectContext.DISCARD_ENERGY_CARD,
        SelectContext.DISCARD_TOOL_CARD,
        SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        SelectContext.DISCARD_ENERGY,
    }
)


class DiscardPlanner:
    code = "discard"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        prompt = context.prompt
        if prompt is None:
            return None
        options = context.selected_options(candidate)
        if not (
            prompt.context in _DISCARD_CONTEXTS
            or any(
                isinstance(option, (CardOption, DiscardOption))
                for option in options
            )
            and candidate_has_role(candidate, MechanicRole.DISCARD_COST)
        ):
            return None

        card_ids = tuple(
            reference.card_id
            for reference in candidate_card_references(candidate)
            if reference.card_id is not None
        )
        impact = discard_obligation_impact(context, card_ids)
        tuple_size = len(candidate.selected_indices)
        signals = [
            signal(
                "resource_flexibility",
                -impact.unique_loss_value,
                impact.confidence,
                "joint_discard_obligation_loss",
                f"tuple_size={tuple_size}",
                f"damaged_obligations={len(impact.damaged)}",
            )
        ]
        tags = ["joint_discard_set"]
        reasons = ["discard_tuple_scored_jointly"]
        if impact.damaged:
            tags.extend(
                (
                    "obligation_damaging_discard",
                    "unique_obligation_resource_at_risk",
                )
            )
            reasons.append("discard_removes_required_satisfier")
            signals.append(
                signal(
                    "stranded_investment",
                    impact.unique_loss_value,
                    impact.confidence,
                    "discard_strands_active_plan",
                )
            )
        else:
            tags.append("obligation_preserving_discard")
            reasons.append("discard_preserves_known_plan_requirements")
            signals.append(
                signal(
                    "resource_flexibility",
                    0.25,
                    impact.confidence,
                    "discard_uses_redundant_resources",
                )
            )

        energy_cards = sum(
            (
                definition is not None and definition.is_energy
            )
            for card_id in card_ids
            for definition in (context.definitions.get(card_id),)
        )
        if energy_cards:
            tags.append("energy_discard")
            reasons.append("discard_contains_physical_energy")

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            obligations_preserved=impact.preserved,
            obligations_damaged=impact.damaged,
            plans_enabled=impact.plans_enabled,
            plans_disabled=impact.plans_disabled,
            confidence=impact.confidence,
        )


__all__ = ["DiscardPlanner"]
