"""Manual and effect-driven Energy placement annotations."""

from __future__ import annotations

from ...actions import AttachOption
from ..candidates import CandidateSelection
from ..knowledge import ActionWindow, ActionWindowQuery, EnergyResourceQuery
from ..plans import PlanKind
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    reference_matches,
    signal,
)


class EnergyPlanner:
    code = "energy"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        options = context.selected_options(candidate)
        if not any(isinstance(option, AttachOption) for option in options):
            return None

        target_states = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and any(
                reference_matches(
                    state.route.board_pokemon.reference,
                    target,
                )
                for target in candidate.target_references
            )
        )
        tags = ["energy_attachment"]
        reasons = ["legal_energy_attachment"]
        signals = []
        enabled_plans: set[str] = set()
        completed_obligations: set[str] = set()
        confidence = candidate.generation_confidence

        if target_states:
            best = min(
                target_states,
                key=lambda state: (
                    state.missing_energy_units
                    if state.missing_energy_units is not None
                    else 10**6,
                    state.timing != "current",
                    -state.route.base_damage,
                ),
            )
            confidence = min(confidence, best.confidence)
            missing = best.missing_energy_units
            progress = (
                1.0
                if missing == 1
                else 0.6
                if missing is not None and missing > 1
                else 0.25
            )
            component = (
                "current_attack_readiness"
                if best.timing == "current"
                else "next_attack_readiness"
            )
            signals.append(
                signal(
                    component,
                    progress,
                    best.confidence,
                    "attachment_advances_attack_cost",
                    f"missing_before={missing}",
                    f"timing={best.timing}",
                )
            )
            tags.append(
                "current_attacker_energy"
                if best.timing == "current"
                else "next_attacker_energy"
            )
            reasons.append("attachment_target_has_attack_route")

            target_key = (
                f"card:{best.route.board_pokemon.reference.card_id}:"
                f"serial:{best.route.board_pokemon.reference.serial}"
            )
            plans = tuple(
                plan
                for plan in context.plans(
                    PlanKind.ATTACK_THIS_TURN,
                    PlanKind.PREPARE_NEXT_ATTACKER,
                )
                if target_key in plan.target_entities
            )
            enabled_plans.update(plan.plan_id for plan in plans)
            for obligation in context.obligations_for_plans(enabled_plans):
                requirement = context.requirement_for(obligation)
                if requirement is not None and (
                    isinstance(
                        requirement.resource_query,
                        EnergyResourceQuery,
                    )
                    or (
                        isinstance(
                            requirement.resource_query,
                            ActionWindowQuery,
                        )
                        and requirement.resource_query.window
                        == ActionWindow.ATTACHMENT
                    )
                ):
                    completed_obligations.add(obligation.obligation_id)
        else:
            signals.append(
                signal(
                    "resource_flexibility",
                    0.2,
                    0.5,
                    "attachment_target_has_no_known_attack_route",
                )
            )
            reasons.append("attachment_value_uncertain")
            confidence = min(confidence, 0.5)

        snapshot = context.snapshot
        if (
            snapshot is not None
            and snapshot.turn_usage.energy_attached is True
        ):
            signals.append(
                signal(
                    "action_window_cost",
                    1.0,
                    1.0,
                    "manual_attachment_window_already_used",
                )
            )

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            obligations_completed=completed_obligations,
            plans_enabled=enabled_plans,
            confidence=confidence,
        )


__all__ = ["EnergyPlanner"]
