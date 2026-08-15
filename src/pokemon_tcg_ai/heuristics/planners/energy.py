"""Manual and effect-driven Energy placement annotations."""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..damage import apply_defender_modifiers
from ..knowledge import (
    ActionWindow,
    ActionWindowQuery,
    EnergyResourceQuery,
    QuantityBasis,
    energy_type_satisfies,
)
from ..plans import ObligationStatus, PlanKind
from ..transitions import ActionKind
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    reference_matches,
    signal,
    transition_has_action,
)


def _route_pressure(context: PlannerContext, state) -> float:
    """Estimated prize pressure of one attack route against the defender."""

    snapshot = context.snapshot
    opponent = (
        snapshot.player(1 - int(context.actor))
        if snapshot is not None
        else None
    )
    defender = opponent.active if opponent is not None else None
    estimate = state.route.damage
    if estimate is not None and defender is not None:
        applied = apply_defender_modifiers(
            estimate,
            attacker_definition=context.definitions.get(
                state.route.attack_card_id
            ),
            defender_definition=context.definitions.get(defender.card_id),
        )
        damage_value = applied.likely
    else:
        damage_value = state.route.effective_damage
    if defender is not None and defender.hp is not None and defender.hp > 0:
        return min(1.0, damage_value / defender.hp)
    # No visible defender: normalize against a typical two-prize body.
    return min(1.0, damage_value / 200.0)


class EnergyPlanner:
    code = "energy"

    @staticmethod
    def _compatible_card_count(
        context: PlannerContext,
        query: EnergyResourceQuery,
        card_ids: tuple[int, ...],
    ) -> int:
        if (
            query.owner != context.actor
            or query.quantity_basis != QuantityBasis.PHYSICAL_CARDS
        ):
            return 0
        return sum(
            definition is not None
            and definition.is_energy
            and (
                not query.energy_types
                or any(
                    energy_type_satisfies(required, definition.energy_type)
                    is True
                    for required in query.energy_types
                )
            )
            for card_id in card_ids
            for definition in (context.definitions.get(card_id),)
        )

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        transition = context.transition_for(candidate)
        if not transition_has_action(context, candidate, ActionKind.ATTACH):
            return None
        attach_count = sum(
            binding.action_kind == ActionKind.ATTACH
            for binding in transition.option_bindings
        )
        selected_energy_card_ids = tuple(
            reference.card_id
            for reference in transition.source_entities
            if reference.card_id is not None
            and (definition := context.definitions.get(reference.card_id))
            is not None
            and definition.is_energy
        )

        target_states = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and any(
                reference_matches(
                    state.route.board_pokemon.reference,
                    target,
                )
                for target in transition.target.exact_entities
            )
        )
        tags = ["energy_attachment"]
        reasons = ["legal_energy_attachment"]
        signals = []
        enabled_plans: set[str] = set()
        completed_obligations: set[str] = set()
        confidence = candidate.generation_confidence

        if target_states:
            # Choose the route this attachment should advance by marginal
            # prize value per remaining attachment, not by nearest attack:
            # a two-Energy knockout route beats a one-Energy chip attack.
            def _route_key(state):
                missing = (
                    state.missing_energy_units
                    if state.missing_energy_units is not None
                    else 6
                )
                pressure = _route_pressure(context, state)
                advances = missing > 0
                return (
                    advances,
                    pressure / (missing + 1),
                    state.timing == "current",
                    -missing,
                )

            best = max(target_states, key=_route_key)
            best_pressure = _route_pressure(context, best)
            confidence = min(confidence, best.confidence)
            missing = best.missing_energy_units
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
            best_progress = 0.0
            for plan in plans:
                relevant = tuple(
                    obligation
                    for obligation in context.obligations_for_plans(
                        (plan.plan_id,)
                    )
                    if (
                        (requirement := context.requirement_for(obligation))
                        is not None
                        and (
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
                        )
                    )
                )
                plan_energy_advanced = False
                for obligation in relevant:
                    requirement = context.requirement_for(obligation)
                    assert requirement is not None
                    if isinstance(
                        requirement.resource_query,
                        EnergyResourceQuery,
                    ):
                        matching = self._compatible_card_count(
                            context,
                            requirement.resource_query,
                            selected_energy_card_ids,
                        )
                        plan_energy_advanced |= matching > 0
                        if requirement.quantity > 0:
                            best_progress = max(
                                best_progress,
                                min(1.0, matching / requirement.quantity),
                            )
                        completed = matching >= requirement.quantity
                    else:
                        completed = attach_count >= requirement.quantity
                    if completed:
                        completed_obligations.add(obligation.obligation_id)
                all_plan_requirements_completed = all(
                    obligation.status == ObligationStatus.SATISFIED
                    or obligation.obligation_id in completed_obligations
                    for obligation in context.obligations_for_plans(
                        (plan.plan_id,)
                    )
                )
                if plan_energy_advanced and all_plan_requirements_completed:
                    enabled_plans.add(plan.plan_id)

            if best_progress > 0.0:
                component = (
                    "current_attack_readiness"
                    if best.timing == "current"
                    else "next_attack_readiness"
                )
                # Scale progress by the route's prize pressure.  The gentle
                # slope keeps current-attacker timing dominant among non-KO
                # routes (a documented anchor); only a knockout-reaching
                # route earns the large bonus that can cross timings.
                pressure_scale = 0.45 + 0.25 * best_pressure + (
                    0.35 if best_pressure >= 1.0 else 0.0
                )
                signals.append(
                    signal(
                        component,
                        min(1.0, best_progress * pressure_scale),
                        best.confidence,
                        "compatible_attachment_advances_attack_cost",
                        f"missing_before={missing}",
                        f"timing={best.timing}",
                        f"route_pressure={round(best_pressure, 2)}",
                    )
                )
                tags.append(
                    "current_attacker_energy"
                    if best.timing == "current"
                    else "next_attacker_energy"
                )
                reasons.append("attachment_matches_typed_attack_requirement")
            else:
                signals.append(
                    signal(
                        "resource_flexibility",
                        0.1,
                        0.5,
                        "attachment_not_proven_to_match_attack_cost",
                    )
                )
                reasons.append("attachment_energy_compatibility_unproven")
                confidence = min(confidence, 0.5)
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
