"""Evolution-path planner annotations."""

from __future__ import annotations

from ...actions import EvolveOption
from ...cabt_protocol import SelectContext
from ...models import CardReference, Zone
from ..candidates import CandidateSelection
from ..knowledge import EvolutionPathQuery
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    candidate_card_references,
    reference_matches,
    signal,
)


_EVOLUTION_CONTEXTS = frozenset(
    {
        SelectContext.EVOLVES_FROM,
        SelectContext.EVOLVES_TO,
        SelectContext.EVOLVE,
    }
)


class EvolutionPlanner:
    code = "evolution"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        prompt = context.prompt
        if prompt is None:
            return None
        if not (
            any(
                isinstance(option, EvolveOption)
                for option in context.selected_options(candidate)
            )
            or prompt.context in _EVOLUTION_CONTEXTS
        ):
            return None

        card_ids = tuple(
            reference.card_id
            for reference in candidate_card_references(candidate)
            if reference.card_id is not None
        )
        evolution_card_ids = tuple(
            reference.card_id
            for reference in candidate.subject_references
            for definition in (context.definition(reference),)
            if (
                reference.card_id is not None
                and definition is not None
                and definition.is_pokemon
                and not definition.is_basic_pokemon
            )
        )
        own_targets = tuple(
            reference
            for reference in candidate.target_references
            if reference.player_index == int(context.actor)
        )
        enabled: set[str] = set()
        completed: set[str] = set()
        confidence = candidate.generation_confidence
        for plan in context.plans():
            for requirement in plan.requirements:
                query = requirement.resource_query
                if not isinstance(query, EvolutionPathQuery):
                    continue
                if any(card_id in query.target_card_ids for card_id in card_ids):
                    enabled.add(plan.plan_id)
                    completed.update(
                        obligation.obligation_id
                        for obligation in context.obligations_for_plans(
                            (plan.plan_id,)
                        )
                        if obligation.requirement_id
                        == requirement.requirement_id
                    )
                    confidence = min(confidence, requirement.confidence)

        stage_progress = max(
            (
                definition.stage_level or 0
                for card_id in card_ids
                for definition in (context.definitions.get(card_id),)
                if definition is not None and definition.is_pokemon
            ),
            default=0,
        )
        value = min(1.0, 0.45 + 0.25 * stage_progress)
        tags = ["evolution", "evolution_progress"]
        reasons = ["legal_evolution_selection"]
        signals = [
            signal(
                "next_attack_readiness",
                value,
                confidence,
                "candidate_advances_evolution_path",
                f"stage_progress={stage_progress}",
            ),
            signal(
                "board_redundancy",
                0.2,
                confidence,
                "evolution_preserves_board_slot",
            ),
        ]

        profile = (
            context.strategic_state.actor_deck_profile
            or context.strategic_state.controlled_deck_profile
        )
        only_copy = bool(evolution_card_ids) and all(
            profile.card_counts.get(card_id, 0) == 1
            for card_id in evolution_card_ids
        )
        target_pokemon = next(
            (
                context.pokemon(reference)
                for reference in own_targets
                if context.pokemon(reference) is not None
            ),
            None,
        )
        target_is_exposed = (
            target_pokemon is not None
            and (
                target_pokemon.zone == Zone.ACTIVE
                or (
                    target_pokemon.hp is not None
                    and target_pokemon.max_hp is not None
                    and target_pokemon.hp <= target_pokemon.max_hp / 2
                )
            )
        )
        evolution_parents = {
            definition.evolves_from
            for card_id in evolution_card_ids
            for definition in (context.definitions.get(card_id),)
            if definition is not None and definition.evolves_from
        }
        snapshot = context.snapshot
        competing_route = False
        if snapshot is not None and evolution_parents:
            actor_board = snapshot.player(context.actor)
            for pokemon in (
                *actor_board.active_slots,
                *actor_board.visible_bench,
            ):
                if pokemon is None or any(
                    reference_matches(
                        CardReference(
                            card_id=pokemon.card_id,
                            serial=pokemon.serial,
                            player_index=pokemon.player_index,
                        ),
                        target,
                    )
                    for target in own_targets
                ):
                    continue
                definition = context.definitions.get(pokemon.card_id)
                if (
                    definition is not None
                    and definition.name in evolution_parents
                ):
                    competing_route = True
                    break
        urgent_route = any(
            state.actor == context.actor
            and state.route.attack_card_id in evolution_card_ids
            and state.timing == "current"
            and state.printed_ready is True
            and state.productive
            and any(
                reference_matches(
                    state.route.board_pokemon.reference,
                    target,
                )
                for target in own_targets
            )
            for state in context.strategic_state.attack_states
        )
        if (
            only_copy
            and competing_route
            and not urgent_route
            and target_pokemon is not None
        ):
            tags.append("scarce_evolution_route_at_risk")
            reasons.append(
                (
                    "only_evolution_copy_committed_to_nonurgent_exposed_route"
                    if target_is_exposed
                    else "only_evolution_copy_committed_to_nonurgent_route"
                )
            )
            signals.extend(
                (
                    signal(
                        "resource_flexibility",
                        -0.85,
                        1.0,
                        "preserve_only_evolution_copy",
                    ),
                    signal(
                        "stranded_investment",
                        0.65 if target_is_exposed else 0.4,
                        0.9,
                        "scarce_evolution_committed_to_exposed_target",
                    ),
                    signal(
                        "action_window_cost",
                        0.4,
                        1.0,
                        "nonurgent_evolution_closes_competing_route",
                    ),
                )
            )
        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=(
                *reasons,
                *(
                    ("evolution_obligation_satisfied",)
                    if completed
                    else ()
                ),
            ),
            obligations_completed=completed,
            plans_enabled=enabled,
            confidence=confidence,
        )


__all__ = ["EvolutionPlanner"]
