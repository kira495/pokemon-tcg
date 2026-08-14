"""Mechanic-general tutor target annotations."""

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


_TUTOR_CODES = (
    "context:LOOK",
    "context:EVOLVES_TO",
)
_TUTOR_ACQUISITION_CODES = (
    "context:TO_HAND",
    "context:TO_HAND_ENERGY",
)


class TutorPlanner:
    code = "tutor"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        transition = context.transition_for(candidate)
        if not (
            transition_has_role(context, candidate, MechanicRole.TUTOR)
            or transition_has_code(context, candidate, *_TUTOR_CODES)
            or (
                transition_has_code(
                    context,
                    candidate,
                    *_TUTOR_ACQUISITION_CODES,
                )
                and bool(
                    {Zone.DECK, Zone.LOOKING}.intersection(
                        transition.source_zones
                    )
                )
            )
        ):
            return None

        references = transition_card_references(context, candidate)
        card_ids = tuple(
            reference.card_id
            for reference in references
            if reference.card_id is not None
        )
        impact = acquisition_impact(context, card_ids, transition)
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
        elif impact.advanced:
            tags.extend(("obligation_tutor", "obligation_tutor_progress"))
            reasons.append("tutor_advances_multi_resource_obligation")
            signals.append(
                signal(
                    "resource_sufficiency",
                    min(0.5, 0.2 + 0.1 * len(impact.advanced)),
                    impact.confidence,
                    "tutor_partially_satisfies_obligation",
                    f"obligations={len(impact.advanced)}",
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
