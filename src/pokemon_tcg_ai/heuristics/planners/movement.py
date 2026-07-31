"""Retreat, switch, pivot, and escape-lock annotations."""

from __future__ import annotations

from ...actions import CardOption, RetreatOption
from ...cabt_protocol import SelectContext
from ...models import Zone
from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from ..plans import PlanKind
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    candidate_card_references,
    candidate_has_role,
    reference_matches,
    signal,
)


_MOVEMENT_CONTEXTS = frozenset(
    {
        SelectContext.SWITCH,
        SelectContext.TO_ACTIVE,
        SelectContext.TO_BENCH,
        SelectContext.TO_FIELD,
    }
)


class MovementPlanner:
    code = "movement"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        prompt = context.prompt
        if prompt is None:
            return None
        options = context.selected_options(candidate)
        references = candidate_card_references(candidate)
        own_references = tuple(
            reference
            for reference in references
            if reference.player_index == int(context.actor)
        )
        retreating = any(isinstance(option, RetreatOption) for option in options)
        switching = (
            prompt.context in _MOVEMENT_CONTEXTS
            and any(isinstance(option, CardOption) for option in options)
            and bool(own_references)
        )
        semantic_switch = candidate_has_role(
            candidate,
            MechanicRole.SWITCH_SELF,
            MechanicRole.RETREAT_SUPPORT,
        )
        if not (retreating or switching or semantic_switch):
            return None

        target_states = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and (
                (
                    retreating
                    and state.route.board_pokemon.position.zone == Zone.BENCH
                )
                or any(
                    reference_matches(
                        state.route.board_pokemon.reference,
                        reference,
                    )
                    for reference in own_references
                )
            )
        )
        ready_target = next(
            (
                state
                for state in target_states
                if (
                    state.timing == "current"
                    and state.printed_ready is True
                    and state.productive
                )
            ),
            None,
        )
        actor_current = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and state.timing == "current"
            and state.route.board_pokemon.position.zone == Zone.ACTIVE
        )
        active_is_stranded = bool(actor_current) and not any(
            state.printed_ready is True and state.productive
            for state in actor_current
        )

        tags = ["movement"]
        reasons = ["legal_retreat_or_switch"]
        signals = [
            signal(
                "mobility",
                0.5,
                candidate.generation_confidence,
                "candidate_changes_active_position",
            )
        ]
        enabled: set[str] = set()
        if ready_target is not None:
            tags.extend(("productive_pivot", "attack_ready_promotion"))
            signals.append(
                signal(
                    "current_attack_readiness",
                    1.0,
                    ready_target.confidence,
                    "movement_reaches_ready_attacker",
                )
            )
            reasons.append("movement_reaches_productive_attacker")
            target_key = (
                f"card:{ready_target.route.board_pokemon.reference.card_id}:"
                f"serial:{ready_target.route.board_pokemon.reference.serial}"
            )
            enabled.update(
                plan.plan_id
                for plan in context.plans(PlanKind.ATTACK_THIS_TURN)
                if target_key in plan.target_entities
            )
        if active_is_stranded:
            tags.append("escape_lock")
            signals.append(
                signal(
                    "stranded_investment",
                    -0.7,
                    0.75,
                    "movement_escapes_unproductive_active",
                )
            )
            reasons.append("active_has_no_known_productive_attack")

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            plans_enabled=enabled,
        )


__all__ = ["MovementPlanner"]
