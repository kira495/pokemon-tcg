"""Turn-ending annotations."""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..plans import PlanKind
from ..transitions import ActionKind
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    signal,
    transition_has_action,
)


class EndTurnPlanner:
    code = "end_turn"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        if not transition_has_action(
            context,
            candidate,
            ActionKind.END_TURN,
        ):
            return None

        # A CABT-offered attack option is proof the attack is executable now,
        # regardless of printed-cost readiness (effects can alter costs).
        surface = context.strategic_state.transition_surface
        offered_attack_ids = frozenset(
            int(code.partition(":")[2])
            for binding in (
                surface.option_bindings if surface is not None else ()
            )
            if binding.action_kind == ActionKind.ATTACK
            for code in binding.semantic_codes
            if code.startswith("attack_id:")
        )
        current_ready = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and state.timing == "current"
            and state.productive
            and (
                state.printed_ready is True
                or state.route.attack_id in offered_attack_ids
            )
        )
        active_plans = context.plans(
            PlanKind.WIN_NOW,
            PlanKind.ATTACK_THIS_TURN,
        )
        disabled = tuple(plan.plan_id for plan in active_plans)
        damaged = tuple(
            obligation.obligation_id
            for obligation in context.obligations_for_plans(disabled)
        )
        if current_ready:
            signals = (
                signal(
                    "current_attack_readiness",
                    -1.0,
                    min(state.confidence for state in current_ready),
                    "end_forfeits_productive_attack",
                ),
                signal(
                    "action_window_cost",
                    0.75,
                    1.0,
                    "end_closes_remaining_turn_windows",
                ),
            )
            reasons = ("productive_attack_available_before_end",)
        else:
            signals = (
                signal(
                    "action_window_cost",
                    0.0,
                    0.75,
                    "end_avoids_unproductive_extra_actions",
                ),
            )
            reasons = ("no_known_productive_attack_before_end",)

        return annotation(
            candidate,
            planner=self.code,
            role_tags=("end_turn",),
            signals=signals,
            reason_codes=reasons,
            obligations_damaged=damaged,
            plans_disabled=disabled,
        )


__all__ = ["EndTurnPlanner"]
