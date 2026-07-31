"""Current-attack planner annotations."""

from __future__ import annotations

from ...actions import AttackOption
from ..candidates import CandidateSelection
from ..plans import ObligationStatus, PlanKind
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    signal,
)


class AttackPlanner:
    code = "attack"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        attack_ids = tuple(
            option.attack_id
            for option in context.selected_options(candidate)
            if isinstance(option, AttackOption)
        )
        if not attack_ids:
            return None

        states = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and state.route.attack_id in attack_ids
            and state.timing == "current"
        )
        matching_plans = tuple(
            plan
            for plan in context.plans(
                PlanKind.WIN_NOW,
                PlanKind.ATTACK_THIS_TURN,
            )
            if any(
                f"attack:{attack_id}" in plan.target_entities
                for attack_id in attack_ids
            )
        )
        obligations = context.obligations_for_plans(
            plan.plan_id for plan in matching_plans
        )
        completed = tuple(
            obligation.obligation_id
            for obligation in obligations
            if obligation.status == ObligationStatus.SATISFIED
        )

        signals = []
        reasons = ["legal_attack_selection"]
        tags = ["attack", "current_attacker"]
        confidence = candidate.generation_confidence
        if states:
            best = max(
                states,
                key=lambda state: (
                    state.printed_ready is True,
                    state.route.base_damage,
                    -state.route.attack_index,
                ),
            )
            confidence = min(confidence, best.confidence)
            readiness = (
                0.0
                if not best.productive
                else 1.0
                if best.printed_ready is True
                else 0.0
                if best.printed_ready is False
                else 0.25
            )
            signals.append(
                signal(
                    "current_attack_readiness",
                    readiness,
                    best.confidence,
                    "printed_current_attack_readiness",
                    f"attack_id={best.route.attack_id}",
                )
            )
            if best.productive:
                tags.append("productive_attack")
                reasons.append("printed_productive_attack")
            else:
                tags.append("unproductive_attack")
                reasons.append("printed_attack_has_no_productive_damage")
            snapshot = context.snapshot
            opponent = (
                snapshot.player(1 - int(context.actor))
                if snapshot is not None
                else None
            )
            defender = opponent.active if opponent is not None else None
            if (
                defender is not None
                and defender.hp is not None
                and defender.hp > 0
            ):
                pressure = min(
                    1.0,
                    best.route.base_damage / defender.hp,
                )
                signals.append(
                    signal(
                        "immediate_prizes",
                        pressure,
                        min(0.75, best.confidence),
                        "printed_damage_pressure",
                        f"printed_damage={best.route.base_damage}",
                        f"visible_hp={defender.hp}",
                    )
                )
                if pressure >= 1.0:
                    tags.append("visible_knockout_pressure")
                    reasons.append("printed_damage_reaches_visible_hp")
        else:
            signals.append(
                signal(
                    "current_attack_readiness",
                    0.25,
                    0.5,
                    "cabt_offered_attack_without_static_state",
                )
            )
            reasons.append("static_attack_state_unresolved")
            confidence = min(confidence, 0.5)

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            obligations_completed=completed,
            plans_enabled=(plan.plan_id for plan in matching_plans),
            confidence=confidence,
        )


__all__ = ["AttackPlanner"]
