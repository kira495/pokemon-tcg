"""Opponent disruption and denial annotations."""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..contracts import MechanicRole, RolePolarity
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    signal,
    transition_has_role,
)


_DISRUPTION_ROLES = (
    MechanicRole.HAND_DISRUPTION,
    MechanicRole.DECK_DISRUPTION,
    MechanicRole.ATTACK_LOCK,
    MechanicRole.ABILITY_LOCK,
    MechanicRole.MOVEMENT_LOCK,
    MechanicRole.RESOURCE_DENIAL,
    MechanicRole.STATUS,
)


class DisruptionPlanner:
    code = "disruption"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        if not transition_has_role(context, candidate, *_DISRUPTION_ROLES):
            return None

        profile = (
            context.strategic_state.actor_deck_profile
            or context.strategic_state.controlled_deck_profile
        )
        relevant_sources = tuple(
            source
            for source in profile.capability_sources
            if source.source_component in candidate.source_components
            and source.role in _DISRUPTION_ROLES
        )
        pressure_sources = tuple(
            source
            for source in relevant_sources
            if source.polarity
            in {
                RolePolarity.OPPONENT_PRESSURE,
                RolePolarity.BENEFICIAL,
            }
        )
        symmetric_sources = tuple(
            source
            for source in relevant_sources
            if source.polarity == RolePolarity.SYMMETRIC
        )
        confidence = min(
            (
                candidate.generation_confidence,
                *(
                    source.confidence
                    for source in relevant_sources
                ),
            )
        )
        value = (
            min(1.0, 0.3 + 0.15 * len(pressure_sources))
            if pressure_sources
            else 0.15
        )
        tags = ["disruption"]
        reasons = ["semantic_disruption_role"]
        if symmetric_sources and not pressure_sources:
            tags.append("symmetric_disruption")
            reasons.append("disruption_affects_both_players")
            confidence = min(confidence, 0.65)
        if transition_has_role(
            context,
            candidate,
            MechanicRole.RESOURCE_DENIAL,
            MechanicRole.HAND_DISRUPTION,
            MechanicRole.DECK_DISRUPTION,
        ):
            tags.append("resource_denial")
        if transition_has_role(
            context,
            candidate,
            MechanicRole.ATTACK_LOCK,
            MechanicRole.ABILITY_LOCK,
            MechanicRole.MOVEMENT_LOCK,
        ):
            tags.append("action_lock")

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=(
                signal(
                    "opponent_threat_denial",
                    value,
                    confidence,
                    "candidate_applies_disruption",
                ),
                signal(
                    "resource_exhaustion",
                    0.35 if "resource_denial" in tags else 0.1,
                    confidence,
                    "candidate_reduces_opponent_options",
                ),
            ),
            reason_codes=reasons,
            confidence=confidence,
        )


__all__ = ["DisruptionPlanner"]
