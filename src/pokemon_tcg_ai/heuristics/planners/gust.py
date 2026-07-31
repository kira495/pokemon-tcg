"""Gust target and visible Prize-route annotations."""

from __future__ import annotations

from ...actions import CardOption
from ...cabt_protocol import SelectContext
from ..candidates import CandidateSelection
from ..contracts import MechanicRole
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    candidate_card_references,
    candidate_has_role,
    reference_matches,
    signal,
)


_GUST_CONTEXTS = frozenset(
    {
        SelectContext.SWITCH,
        SelectContext.TO_ACTIVE,
    }
)


class GustPlanner:
    code = "gust"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        prompt = context.prompt
        if prompt is None:
            return None
        references = candidate_card_references(candidate)
        targets_opponent = any(
            reference.player_index is not None
            and reference.player_index != int(context.actor)
            for reference in references
        )
        if not (
            candidate_has_role(candidate, MechanicRole.GUST)
            or (
                prompt.context in _GUST_CONTEXTS
                and targets_opponent
                and any(
                    isinstance(option, CardOption)
                    for option in context.selected_options(candidate)
                )
            )
        ):
            return None

        route = next(
            (
                route
                for route in context.strategic_state.prize_routes
                if route.actor == context.actor
            ),
            None,
        )
        route_step = next(
            (
                step
                for step in (route.steps if route is not None else ())
                if any(
                    reference_matches(step.target, reference)
                    for reference in references
                )
            ),
            None,
        )
        tags = ["gust"]
        reasons = ["opponent_promotion_target"]
        signals = []
        confidence = candidate.generation_confidence

        if route_step is not None:
            tags.append("prize_route_target")
            reasons.append("target_appears_in_visible_prize_route")
            confidence = min(
                confidence,
                route.confidence if route is not None else 0.5,
            )
            attacks_required = max(
                1,
                route_step.attacks_required_lower_bound,
            )
            route_progress = (
                min(1.0, 0.55 + 0.30 * route_step.prizes)
                if attacks_required == 1
                else min(
                    1.0,
                    (0.35 * route_step.prizes + 0.25)
                    / attacks_required,
                )
            )
            signals.append(
                signal(
                    "prize_route_progress",
                    route_progress,
                    confidence,
                    "gust_selects_prize_route_target",
                    f"prizes={route_step.prizes}",
                    (
                        "attacks_required="
                        f"{route_step.attacks_required_lower_bound}"
                    ),
                )
            )
            if route_step.attacks_required_lower_bound == 1:
                tags.extend(("gust_knockout_pressure", "gust_one_attack_route"))
                if (
                    route is not None
                    and route_step.prizes >= route.prizes_required
                ):
                    tags.append("gust_lethal_target")
                    reasons.append(
                        "one_attack_gust_target_covers_remaining_prizes"
                    )
                signals.append(
                    signal(
                        "immediate_prizes",
                        min(1.0, route_step.prizes / 3.0),
                        confidence,
                        "gust_target_one_attack_lower_bound",
                    )
                )

        target_pokemon = next(
            (
                context.pokemon(reference)
                for reference in references
                if context.pokemon(reference) is not None
            ),
            None,
        )
        target_definition = next(
            (
                context.definition(reference)
                for reference in references
                if context.definition(reference) is not None
            ),
            None,
        )
        ready_damage = 0
        if target_pokemon is not None and target_definition is not None:
            ready_damage = max(
                (
                    attack.base_damage
                    for attack in target_definition.attacks
                    if (
                        attack.base_damage > 0
                        and target_pokemon.energy_count
                        >= len(attack.cost_types)
                    )
                ),
                default=0,
            )
        if ready_damage > 0:
            tags.append("threat_removal")
            reasons.append("target_has_ready_visible_attack_threat")
            signals.append(
                signal(
                    "opponent_threat_denial",
                    min(1.0, ready_damage / 200.0),
                    1.0,
                    "gust_removes_ready_printed_attack",
                    f"printed_damage={ready_damage}",
                )
            )
        if target_pokemon is not None and target_pokemon.energy_count > 0:
            tags.append("energy_denial")
            reasons.append("target_has_visible_energy_investment")
            signals.append(
                signal(
                    "opponent_threat_denial",
                    min(1.0, target_pokemon.energy_count / 4.0),
                    1.0,
                    "gust_exposes_energy_investment",
                    f"effective_energy={target_pokemon.energy_count}",
                )
            )
        high_retreat = (
            target_definition is not None
            and target_definition.retreat is not None
            and target_definition.retreat >= 3
        )
        if high_retreat and ready_damage == 0:
            tags.append("stall_target")
            reasons.append("target_has_high_retreat_and_no_ready_attack")
            signals.append(
                signal(
                    "opponent_threat_denial",
                    min(0.75, 0.15 * target_definition.retreat),
                    1.0,
                    "gust_forces_high_retreat_stall_target",
                    f"retreat={target_definition.retreat}",
                )
            )
        elif (
            route_step is None
            and ready_damage == 0
            and (
                target_pokemon is None
                or target_pokemon.energy_count == 0
            )
        ):
            signals.append(
                signal(
                    "opponent_threat_denial",
                    0.05,
                    0.5,
                    "gust_target_has_no_known_route_or_denial_value",
                )
            )

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            confidence=confidence,
        )


__all__ = ["GustPlanner"]
