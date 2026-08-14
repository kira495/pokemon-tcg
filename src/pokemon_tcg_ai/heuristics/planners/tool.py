"""Pokémon Tool play and target annotations."""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from ..transitions import ActionKind
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    signal,
    transition_card_references,
    transition_has_action,
    transition_has_code,
    transition_has_role,
)


class ToolPlanner:
    code = "tool"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        definitions = tuple(
            definition
            for reference in transition_card_references(context, candidate)
            for definition in (context.definition(reference),)
            if definition is not None
        )
        if not (
            transition_has_role(context, candidate, MechanicRole.TOOL_SUPPORT)
            or any(definition.is_tool for definition in definitions)
            or transition_has_code(context, candidate, "option:TOOL_CARD")
            or transition_has_action(context, candidate, ActionKind.PLAY_CARD)
            and any(definition.is_tool for definition in definitions)
        ):
            return None

        tags = ["tool"]
        reasons = ["tool_play_or_target"]
        signals = [
            signal(
                "resource_flexibility",
                0.25,
                candidate.generation_confidence,
                "tool_adds_persistent_capability",
            )
        ]
        if transition_has_role(
            context,
            candidate,
            MechanicRole.RETREAT_SUPPORT,
            MechanicRole.SWITCH_SELF,
        ):
            tags.append("mobility_tool")
            signals.append(
                signal(
                    "mobility",
                    0.6,
                    candidate.generation_confidence,
                    "tool_supports_movement",
                )
            )
        if transition_has_role(
            context,
            candidate,
            MechanicRole.DAMAGE_MODIFICATION,
            MechanicRole.DAMAGE_PREVENTION,
            MechanicRole.HEAL,
        ):
            tags.append("survival_tool")
            signals.append(
                signal(
                    "survival",
                    0.45,
                    candidate.generation_confidence,
                    "tool_supports_damage_or_survival",
                )
            )
        if transition_has_role(
            context,
            candidate,
            MechanicRole.ATTACK_DAMAGE,
            MechanicRole.ATTACK_SCALING,
            MechanicRole.ENERGY_ACCELERATION,
        ):
            tags.append("attack_tool")
            signals.append(
                signal(
                    "current_attack_readiness",
                    0.4,
                    candidate.generation_confidence,
                    "tool_supports_attack_plan",
                )
            )

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
        )


__all__ = ["ToolPlanner"]
