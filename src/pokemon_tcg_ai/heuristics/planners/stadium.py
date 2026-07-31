"""Stadium play and activation annotations."""

from __future__ import annotations

from ...actions import AbilityOption, PlayOption
from ...cabt_protocol import AreaType
from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    candidate_card_references,
    candidate_has_role,
    signal,
)


class StadiumPlanner:
    code = "stadium"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        options = context.selected_options(candidate)
        definitions = tuple(
            definition
            for reference in candidate_card_references(candidate)
            for definition in (context.definition(reference),)
            if definition is not None
        )
        stadium_play = any(
            isinstance(option, PlayOption) for option in options
        ) and any(definition.is_stadium for definition in definitions)
        stadium_activation = any(
            isinstance(option, AbilityOption)
            and option.area == AreaType.STADIUM
            for option in options
        )
        if not (
            stadium_play
            or stadium_activation
            or candidate_has_role(candidate, MechanicRole.STADIUM_SUPPORT)
        ):
            return None

        tags = ["stadium"]
        reasons = [
            "stadium_play"
            if stadium_play
            else "stadium_activation"
        ]
        signals = [
            signal(
                "resource_flexibility",
                0.35,
                candidate.generation_confidence,
                "stadium_adds_shared_persistent_rule",
            )
        ]
        snapshot = context.snapshot
        if (
            stadium_play
            and snapshot is not None
            and any(card is not None for card in snapshot.stadium)
        ):
            signals.append(
                signal(
                    "action_window_cost",
                    0.2,
                    1.0,
                    "stadium_replaces_existing_stadium",
                )
            )
            reasons.append("existing_stadium_replaced")
        if candidate_has_role(
            candidate,
            MechanicRole.ENERGY_ACCELERATION,
            MechanicRole.DRAW,
            MechanicRole.TUTOR,
        ):
            tags.append("engine_stadium")
            signals.append(
                signal(
                    "resource_sufficiency",
                    0.4,
                    candidate.generation_confidence,
                    "stadium_supports_resource_engine",
                )
            )
        if candidate_has_role(
            candidate,
            MechanicRole.RESOURCE_DENIAL,
            MechanicRole.ABILITY_LOCK,
            MechanicRole.MOVEMENT_LOCK,
            MechanicRole.ATTACK_LOCK,
        ):
            tags.append("disruption_stadium")
            signals.append(
                signal(
                    "opponent_threat_denial",
                    0.4,
                    min(0.75, candidate.generation_confidence),
                    "stadium_applies_disruptive_rule",
                )
            )

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
        )


__all__ = ["StadiumPlanner"]
