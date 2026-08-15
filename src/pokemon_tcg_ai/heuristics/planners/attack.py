"""Current-attack planner annotations."""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..damage import apply_defender_modifiers
from ..plans import ObligationStatus, PlanKind
from ..transitions import ActionKind
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    signal,
    transition_has_action,
)


class AttackPlanner:
    code = "attack"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        transition = context.transition_for(candidate)
        if not transition_has_action(context, candidate, ActionKind.ATTACK):
            return self._preservation(context, candidate, transition)
        attack_ids = tuple(
            int(code.partition(":")[2])
            for code in transition.semantic_codes
            if code.startswith("attack_id:")
        )

        states = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and (not attack_ids or state.route.attack_id in attack_ids)
            and state.timing == "current"
        )
        matching_plans = tuple(
            plan
            for plan in context.plans(
                PlanKind.WIN_NOW,
                PlanKind.ATTACK_THIS_TURN,
            )
            if any(
                f"attack:{state.route.attack_id}" in plan.target_entities
                for state in states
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
                    state.route.effective_damage,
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
                reasons.append("estimated_productive_attack")
            else:
                tags.append("unproductive_attack")
                reasons.append("attack_has_no_estimated_damage")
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
                estimate = best.route.damage
                if estimate is not None:
                    applied = apply_defender_modifiers(
                        estimate,
                        attacker_definition=context.definitions.get(
                            best.route.attack_card_id
                        ),
                        defender_definition=context.definitions.get(
                            defender.card_id
                        ),
                    )
                    damage_value = applied.likely
                    damage_floor = applied.floor
                    damage_confidence = min(
                        best.confidence,
                        max(0.3, applied.confidence),
                    )
                    evidence = tuple(applied.provenance)
                else:
                    damage_value = best.route.base_damage
                    damage_floor = best.route.base_damage
                    damage_confidence = best.confidence
                    evidence = ("printed",)
                pressure = min(1.0, damage_value / defender.hp)
                signals.append(
                    signal(
                        "immediate_prizes",
                        pressure,
                        min(0.75, damage_confidence),
                        "estimated_damage_pressure",
                        f"estimated_damage={damage_value}",
                        f"visible_hp={defender.hp}",
                        *evidence,
                    )
                )
                if pressure >= 1.0:
                    tags.append("visible_knockout_pressure")
                    reasons.append("estimated_damage_reaches_visible_hp")
                if damage_floor >= defender.hp:
                    tags.append("guaranteed_knockout_pressure")
                    reasons.append("damage_floor_reaches_visible_hp")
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

    def _preservation(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
        transition,
    ) -> PlannerAnnotation | None:
        """Credit non-closing actions with the attack line they preserve.

        Attacking ends the turn, so a raw pressure signal on the attack alone
        makes the comparator attack before free development.  A setup action
        that keeps the offered attack available inherits its pressure at a
        small discount: development happens first and the attack still wins
        once nothing else adds value.
        """

        kinds = set(transition.action_kinds)
        if kinds & {ActionKind.END_TURN, ActionKind.RETREAT}:
            return None
        surface = context.strategic_state.transition_surface
        if surface is None:
            return None
        prompt = context.prompt
        if prompt is None or getattr(prompt.context, "name", None) != "MAIN":
            return None
        offered_attack_ids = frozenset(
            int(code.partition(":")[2])
            for binding in surface.option_bindings
            if binding.action_kind == ActionKind.ATTACK
            for code in binding.semantic_codes
            if code.startswith("attack_id:")
        )
        if not offered_attack_ids:
            return None
        ready = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and state.timing == "current"
            and state.productive
            and state.route.attack_id in offered_attack_ids
        )
        if not ready:
            return None
        best = max(ready, key=lambda state: state.route.effective_damage)
        # Evolving or otherwise replacing the ready attacker changes its
        # printed attacks, so that candidate does not preserve this line.
        attacker_serial = best.route.board_pokemon.reference.serial
        if ActionKind.EVOLVE in kinds and attacker_serial is not None and any(
            reference.serial == attacker_serial
            for reference in (
                *transition.target.exact_entities,
                *transition.source_entities,
            )
        ):
            return None
        snapshot = context.snapshot
        opponent = (
            snapshot.player(1 - int(context.actor))
            if snapshot is not None
            else None
        )
        defender = opponent.active if opponent is not None else None
        if defender is None or defender.hp is None or defender.hp <= 0:
            return None
        estimate = best.route.damage
        if estimate is not None:
            applied = apply_defender_modifiers(
                estimate,
                attacker_definition=context.definitions.get(
                    best.route.attack_card_id
                ),
                defender_definition=context.definitions.get(defender.card_id),
            )
            damage_value = applied.likely
            damage_floor = applied.floor
        else:
            damage_value = best.route.base_damage
            damage_floor = best.route.base_damage
        if damage_floor >= defender.hp:
            # "Take a guaranteed game-winning attack" is a strong invariant:
            # a floor-certain knockout is taken now, not after more setup.
            return None
        pressure = min(1.0, damage_value / defender.hp)
        # The preserved attack's plans stay fully enabled after this action:
        # the option remains offered, so ATTACK_THIS_TURN is still executable.
        # Carrying the same plan ids keeps the plan-portfolio axes tied with
        # the immediate attack, letting within-class value order the turn.
        preserved_plans = tuple(
            plan.plan_id
            for plan in context.plans(
                PlanKind.WIN_NOW,
                PlanKind.ATTACK_THIS_TURN,
            )
            if f"attack:{best.route.attack_id}" in plan.target_entities
        )
        return annotation(
            candidate,
            planner=self.code,
            role_tags=("attack_line_preserved",),
            signals=(
                signal(
                    "immediate_prizes",
                    0.95 * pressure,
                    0.7,
                    "action_preserves_offered_attack_line",
                    f"attack_id={best.route.attack_id}",
                ),
                signal(
                    "current_attack_readiness",
                    0.95,
                    0.7,
                    "action_preserves_attack_readiness",
                ),
            ),
            reason_codes=("attack_line_preserved_after_action",),
            plans_enabled=preserved_plans,
            confidence=0.7,
        )


__all__ = ["AttackPlanner"]
