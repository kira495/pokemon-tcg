"""Recovery, healing, and status-recovery annotations."""

from __future__ import annotations

from ...actions import CardOption
from ...cabt_protocol import AreaType, SelectContext
from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from .base import (
    PlannerAnnotation,
    PlannerContext,
    acquisition_impact,
    annotation,
    candidate_card_references,
    candidate_has_role,
    signal,
)


_RECOVERY_ROLES = (
    MechanicRole.ENERGY_RECOVERY,
    MechanicRole.POKEMON_RECOVERY,
    MechanicRole.GENERAL_RECOVERY,
    MechanicRole.STATUS_RECOVERY,
    MechanicRole.HEAL,
)
_RECOVERY_CONTEXTS = frozenset(
    {
        SelectContext.HEAL,
        SelectContext.REMOVE_DAMAGE_COUNTER,
        SelectContext.RECOVER_SPECIAL_CONDITION,
    }
)


class RecoveryPlanner:
    code = "recovery"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        prompt = context.prompt
        if prompt is None:
            return None
        options = context.selected_options(candidate)
        discard_to_live_zone = any(
            isinstance(option, CardOption)
            and option.area == AreaType.DISCARD
            for option in options
        ) and prompt.context in {
            SelectContext.TO_HAND,
            SelectContext.TO_DECK,
            SelectContext.TO_DECK_BOTTOM,
            SelectContext.ATTACH_FROM,
        }
        if not (
            candidate_has_role(candidate, *_RECOVERY_ROLES)
            or prompt.context in _RECOVERY_CONTEXTS
            or discard_to_live_zone
        ):
            return None

        references = candidate_card_references(candidate)
        card_ids = tuple(
            reference.card_id
            for reference in references
            if reference.card_id is not None
        )
        impact = acquisition_impact(context, card_ids)
        tags = ["recovery"]
        reasons = ["candidate_restores_spent_or_damaged_resource"]
        signals = []
        confidence = min(
            candidate.generation_confidence,
            impact.confidence,
        )

        if prompt.context in {
            SelectContext.HEAL,
            SelectContext.REMOVE_DAMAGE_COUNTER,
        } or candidate_has_role(candidate, MechanicRole.HEAL):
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
            prompt.context == SelectContext.RECOVER_SPECIAL_CONDITION
            or candidate_has_role(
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
            prompt.min_count == 0
            and not impact.completed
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
