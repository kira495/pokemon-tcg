"""Bench development and promotion annotations."""

from __future__ import annotations

from ...actions import CardOption, PlayOption
from ...cabt_protocol import SelectContext
from ..candidates import CandidateSelection
from ..plans import PlanKind
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    candidate_card_references,
    reference_matches,
    signal,
)


_PROMOTION_CONTEXTS = frozenset(
    {
        SelectContext.SETUP_ACTIVE_POKEMON,
        SelectContext.SWITCH,
        SelectContext.TO_ACTIVE,
    }
)
_BENCH_CONTEXTS = frozenset(
    {
        SelectContext.SETUP_BENCH_POKEMON,
        SelectContext.TO_BENCH,
        SelectContext.TO_FIELD,
    }
)


class BenchPlanner:
    code = "bench"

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
        definitions = tuple(
            definition
            for reference in own_references
            for definition in (context.definition(reference),)
            if definition is not None
        )
        playing_basic = any(
            isinstance(option, PlayOption) for option in options
        ) and any(definition.is_basic_pokemon for definition in definitions)
        promoting = (
            prompt.context in _PROMOTION_CONTEXTS
            and any(isinstance(option, CardOption) for option in options)
            and bool(own_references)
        )
        placing_on_bench = prompt.context in _BENCH_CONTEXTS or playing_basic
        if not (promoting or placing_on_bench):
            return None

        tags = ["promotion" if promoting else "bench_development"]
        reasons = [
            "legal_promotion_target"
            if promoting
            else "legal_basic_bench_development"
        ]
        signals = []
        enabled: set[str] = set()
        confidence = candidate.generation_confidence

        matching_states = tuple(
            state
            for state in context.strategic_state.attack_states
            if state.actor == context.actor
            and any(
                reference_matches(
                    state.route.board_pokemon.reference,
                    reference,
                )
                for reference in own_references
            )
        )
        if matching_states:
            best = min(
                matching_states,
                key=lambda state: (
                    state.missing_energy_units
                    if state.missing_energy_units is not None
                    else 10**6,
                    -state.route.base_damage,
                ),
            )
            immediately_usable = best.timing == "current"
            value = (
                1.0
                if best.printed_ready is True and best.productive
                else 0.65
                if best.productive
                else 0.25
            )
            signals.append(
                signal(
                    (
                        "current_attack_readiness"
                        if promoting and immediately_usable
                        else "next_attack_readiness"
                    ),
                    value,
                    best.confidence,
                    "board_target_has_attack_route",
                    f"timing={best.timing}",
                )
            )
            tags.append(
                "attack_ready_promotion"
                if (
                    promoting
                    and immediately_usable
                    and best.printed_ready is True
                    and best.productive
                )
                else "next_attacker"
            )
            confidence = min(confidence, best.confidence)
            target_key = (
                f"card:{best.route.board_pokemon.reference.card_id}:"
                f"serial:{best.route.board_pokemon.reference.serial}"
            )
            enabled.update(
                plan.plan_id
                for plan in context.plans(
                    PlanKind.ATTACK_THIS_TURN,
                    PlanKind.PREPARE_NEXT_ATTACKER,
                )
                if target_key in plan.target_entities
            )

        for reference in own_references:
            pokemon = context.pokemon(reference)
            definition = context.definition(reference)
            if pokemon is not None and pokemon.hp is not None:
                durability = min(1.0, pokemon.hp / 300.0)
                signals.append(
                    signal(
                        "survival",
                        durability,
                        1.0,
                        "visible_promotion_durability",
                        f"remaining_hp={pokemon.hp}",
                    )
                )
                if pokemon.hp >= 180:
                    tags.append("survivor")
            if definition is not None:
                if definition.retreat == 0:
                    tags.append("free_pivot")
                    signals.append(
                        signal(
                            "mobility",
                            0.75,
                            1.0,
                            "printed_free_retreat",
                        )
                    )
                if definition.prize_worth == 1:
                    tags.append("low_prize_liability")
                    snapshot = context.snapshot
                    opponent_prizes = (
                        len(
                            snapshot.player(
                                1 - int(context.actor)
                            ).prize
                        )
                        if snapshot is not None
                        else None
                    )
                    critical_exchange = (
                        promoting
                        and opponent_prizes is not None
                        and opponent_prizes <= 2
                    )
                    signals.append(
                        signal(
                            "prize_liability",
                            -1.0 if critical_exchange else -0.35,
                            1.0,
                            (
                                "single_prize_promotion_avoids_multi_prize_loss"
                                if critical_exchange
                                else "single_prize_board_target"
                            ),
                        )
                    )
                    if critical_exchange:
                        reasons.append(
                            "opponent_near_game_end_single_prize_exchange"
                        )
                elif promoting:
                    snapshot = context.snapshot
                    opponent_prizes = (
                        len(
                            snapshot.player(
                                1 - int(context.actor)
                            ).prize
                        )
                        if snapshot is not None
                        else None
                    )
                    if (
                        opponent_prizes is not None
                        and opponent_prizes <= definition.prize_worth
                    ):
                        tags.append("multi_prize_promotion_at_risk")
                        reasons.append(
                            "promotion_can_concede_remaining_prizes"
                        )
                        signals.append(
                            signal(
                                "prize_liability",
                                1.0,
                                1.0,
                                "multi_prize_promotion_can_end_game",
                                f"printed_prizes={definition.prize_worth}",
                                f"opponent_prizes={opponent_prizes}",
                            )
                        )

        if placing_on_bench:
            survival_plans = context.plans(PlanKind.SURVIVE_OPPONENT_REPLY)
            enabled.update(plan.plan_id for plan in survival_plans)
            signals.append(
                signal(
                    "board_redundancy",
                    0.75,
                    1.0,
                    "candidate_adds_board_body",
                )
            )
            snapshot = context.snapshot
            available_slots = (
                snapshot.player(context.actor).bench_available_slots
                if snapshot is not None
                else None
            )
            if playing_basic and available_slots == 1:
                tags.append("last_bench_slot_at_risk")
                reasons.append("low_priority_basic_would_fill_last_bench_slot")
                signals.extend(
                    (
                        signal(
                            "resource_flexibility",
                            -1.0,
                            1.0,
                            "preserve_last_bench_slot",
                        ),
                        signal(
                            "action_window_cost",
                            1.0,
                            1.0,
                            "last_bench_slot_consumed",
                        ),
                        signal(
                            "prize_liability",
                            0.75,
                            1.0,
                            "unneeded_extra_prize_target_exposed",
                        ),
                    )
                )

        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            plans_enabled=enabled,
            confidence=confidence,
        )


__all__ = ["BenchPlanner"]
