"""Recovery, healing, and status-recovery annotations."""

from __future__ import annotations

from ...models import Zone
from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from .base import (
    PlannerAnnotation,
    PlannerContext,
    acquisition_impact,
    annotation,
    signal,
    transition_card_references,
    transition_has_code,
    transition_has_role,
)


_RECOVERY_ROLES = (
    MechanicRole.ENERGY_RECOVERY,
    MechanicRole.POKEMON_RECOVERY,
    MechanicRole.GENERAL_RECOVERY,
    MechanicRole.STATUS_RECOVERY,
    MechanicRole.HEAL,
)
_RECOVERY_CODES = (
    "context:HEAL",
    "context:REMOVE_DAMAGE_COUNTER",
    "context:RECOVER_SPECIAL_CONDITION",
)


class RecoveryPlanner:
    code = "recovery"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        transition = context.transition_for(candidate)
        discard_to_live_zone = (
            Zone.DISCARD in transition.source_zones
            and transition_has_code(
                context,
                candidate,
                "context:TO_HAND",
                "context:TO_DECK",
                "context:TO_DECK_BOTTOM",
                "context:ATTACH_FROM",
            )
        )
        if not (
            transition_has_role(context, candidate, *_RECOVERY_ROLES)
            or transition_has_code(context, candidate, *_RECOVERY_CODES)
            or discard_to_live_zone
        ):
            return None

        references = transition_card_references(context, candidate)
        card_ids = tuple(
            reference.card_id
            for reference in references
            if reference.card_id is not None
        )
        impact = acquisition_impact(context, card_ids, transition)
        tags = ["recovery"]
        reasons = ["candidate_restores_spent_or_damaged_resource"]
        signals = []
        confidence = min(
            candidate.generation_confidence,
            impact.confidence,
        )

        if transition_has_code(
            context,
            candidate,
            "context:HEAL",
            "context:REMOVE_DAMAGE_COUNTER",
        ) or transition_has_role(context, candidate, MechanicRole.HEAL):
            damage = max(
                (
                    pokemon.damage or 0
                    for reference in references
                    for pokemon in (context.pokemon(reference),)
                    if pokemon is not None
                ),
                default=0,
            )
            tags.append("healing")
            signals.append(
                signal(
                    "survival",
                    min(1.0, damage / 180.0),
                    1.0 if damage else 0.5,
                    "healing_targets_visible_damage",
                    f"visible_damage={damage}",
                )
            )
        if (
            transition_has_code(
                context,
                candidate,
                "context:RECOVER_SPECIAL_CONDITION",
            )
            or transition_has_role(
                context,
                candidate,
                MechanicRole.STATUS_RECOVERY,
            )
        ):
            tags.append("status_recovery")
            signals.append(
                signal(
                    "mobility",
                    0.5,
                    0.75,
                    "status_recovery_restores_action_access",
                )
            )

        optional_without_use = (
            context.strategic_state.transition_surface is not None
            and context.strategic_state.transition_surface.minimum_selections == 0
            and not impact.completed
            and not impact.advanced
        )
        if impact.completed:
            tags.append("obligation_recovery")
            reasons.append("recovered_card_satisfies_active_obligation")
            signals.append(
                signal(
                    "resource_sufficiency",
                    min(1.0, 0.4 + 0.2 * len(impact.completed)),
                    impact.confidence,
                    "recovery_restores_obligation_satisfier",
                )
            )
        elif impact.advanced:
            tags.append("obligation_recovery_progress")
            reasons.append("recovery_advances_multi_resource_obligation")
            signals.append(
                signal(
                    "resource_sufficiency",
                    min(0.5, 0.2 + 0.1 * len(impact.advanced)),
                    impact.confidence,
                    "recovery_partially_satisfies_obligation",
                )
            )
        elif optional_without_use:
            tags.append("defer_uncommitted_recovery")
            reasons.append("optional_recovery_has_no_active_obligation")
            signals.append(
                signal(
                    "action_window_cost",
                    0.5,
                    0.75,
                    "decline_recovery_without_horizon_use",
                )
            )
        else:
            signals.append(
                signal(
                    "resource_flexibility",
                    0.2,
                    0.6,
                    "recovery_adds_uncommitted_resource",
                )
            )

        if not context.plans():
            reasons.append("no_active_plan_deadline_for_recovery")
            signals.append(
                signal(
                    "action_window_cost",
                    0.2,
                    0.5,
                    "recovery_has_no_current_plan_use",
                )
            )

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            obligations_completed=impact.completed,
            plans_enabled=impact.plans_enabled,
            confidence=confidence,
        )


__all__ = ["RecoveryPlanner"]
