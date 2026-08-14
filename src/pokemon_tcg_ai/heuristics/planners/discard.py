"""Joint discard-set annotations with obligation shadow costs."""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from ..transitions import ActionKind
from .base import (
    DiscardResource,
    PlannerAnnotation,
    PlannerContext,
    annotation,
    discard_obligation_impact,
    signal,
    transition_card_references,
    transition_has_action,
    transition_has_code,
    transition_has_role,
)


_DISCARD_CODES = (
    "context:DISCARD",
    "context:DISCARD_ENERGY_CARD",
    "context:DISCARD_TOOL_CARD",
    "context:DISCARD_CARD_OR_ATTACHED_CARD",
    "context:DISCARD_ENERGY",
)


class DiscardPlanner:
    code = "discard"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        if not (
            transition_has_code(context, candidate, *_DISCARD_CODES)
            or transition_has_action(context, candidate, ActionKind.PAY_COST)
            and transition_has_role(
                context,
                candidate,
                MechanicRole.DISCARD_COST,
            )
        ):
            return None

        transition = context.transition_for(candidate)
        references = transition_card_references(context, candidate)
        card_ids = tuple(
            reference.card_id
            for reference in references
            if reference.card_id is not None
        )
        discard_resources = tuple(
            DiscardResource(
                card_id=reference.card_id,
                serial=reference.serial,
                player_index=reference.player_index,
                zone=(binding.source_zones[0] if binding.source_zones else None),
            )
            for binding in transition.option_bindings
            for reference in binding.source_entities
            if reference.card_id is not None
        )
        impact = discard_obligation_impact(context, discard_resources)
        tuple_size = len(candidate.selected_indices)
        signals = []
        graph_plans = context.strategic_state.plan_graph.plans
        actor_plans = tuple(
            plan
            for plan in context.strategic_state.plans
            if plan.actor == context.actor
        )
        if actor_plans != graph_plans:
            # Compatibility for hand-authored planner contexts that replace
            # legacy Plan tuples without rebuilding the canonical graph.
            signals.append(
                signal(
                    "resource_flexibility",
                    -impact.unique_loss_value,
                    impact.confidence,
                    "legacy_stale_graph_discard_obligation_loss",
                )
            )
            if not impact.damaged:
                signals.append(
                    signal(
                        "resource_flexibility",
                        0.25,
                        impact.confidence,
                        "legacy_stale_graph_redundant_discard",
                    )
                )
        tags = ["joint_discard_set"]
        reasons = [
            "discard_tuple_scored_jointly",
            "plan_preservation_cost_owned_by_joint_allocator",
            f"discard_tuple_size:{tuple_size}",
        ]
        if impact.damaged:
            tags.extend(
                (
                    "obligation_damaging_discard",
                    "unique_obligation_resource_at_risk",
                )
            )
            reasons.append("discard_removes_required_satisfier")
            if impact.preserved:
                tags.append("obligation_preserving_discard")
                reasons.append(
                    "discard_preserves_other_known_plan_requirements"
                )
        else:
            tags.append("obligation_preserving_discard")
            reasons.append("discard_preserves_known_plan_requirements")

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
