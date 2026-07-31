"""Mechanic-general tutor target annotations."""

from __future__ import annotations

from ...actions import CardOption
from ...cabt_protocol import SelectContext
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


_TUTOR_CONTEXTS = frozenset(
    {
        SelectContext.LOOK,
        SelectContext.EVOLVES_TO,
    }
)


class TutorPlanner:
    code = "tutor"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        prompt = context.prompt
        if prompt is None:
            return None
        if not (
            candidate_has_role(candidate, MechanicRole.TUTOR)
            or (
                prompt.context in _TUTOR_CONTEXTS
                and any(
                    isinstance(option, CardOption)
                    for option in context.selected_options(candidate)
                )
            )
        ):
            return None

        references = candidate_card_references(candidate)
        card_ids = tuple(
            reference.card_id
            for reference in references
            if reference.card_id is not None
        )
        impact = acquisition_impact(context, card_ids)
        tags = ["tutor_target"]
        reasons = ["candidate_is_semantic_tutor_target"]
        signals = []

        if impact.completed:
            tags.append("obligation_tutor")
            reasons.append("tutor_finds_active_obligation_satisfier")
            signals.extend(
                (
                    signal(
                        "resource_sufficiency",
                        min(1.0, 0.4 + 0.2 * len(impact.completed)),
                        impact.confidence,
                        "tutor_satisfies_obligation",
                        f"obligations={len(impact.completed)}",
                    ),
                    signal(
                        "prize_route_progress",
                        0.4,
                        impact.confidence,
                        "tutor_enables_plan",
                        f"plans={len(impact.plans_enabled)}",
                    ),
                )
            )
        else:
            signals.append(
                signal(
                    "resource_flexibility",
                    0.2,
                    0.6,
                    "tutor_target_not_bound_to_current_obligation",
                )
            )
            reasons.append("tutor_target_is_optional_resource")

        for card_id in card_ids:
            definition = context.definitions.get(card_id)
            if definition is None:
                continue
            if definition.is_energy:
                tags.append("energy_piece")
            if definition.is_pokemon and not definition.is_basic_pokemon:
                tags.append("evolution_piece")

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            obligations_completed=impact.completed,
            plans_enabled=impact.plans_enabled,
            confidence=impact.confidence,
        )


__all__ = ["TutorPlanner"]
