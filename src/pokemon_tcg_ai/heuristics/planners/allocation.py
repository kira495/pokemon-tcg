"""Damage-counter allocation annotations (knockout first, then progress).

Discovery-v1 evidence: effect damage allocation prompts (Phantom Dive bench
counters) had no planner signal, so placement fell to stable index order.
The rule is universal: complete a knockout when the remaining counters reach
a target's HP, otherwise maximize progress on the highest-value target, and
never prefer placing avoidable counters on our own board.
"""

from __future__ import annotations

from ..candidates import CandidateSelection
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    signal,
)


_ALLOCATION_CODES = frozenset(
    {
        "context:DAMAGE_COUNTER",
        "context:DAMAGE_COUNTER_ANY",
        "context:DAMAGE",
    }
)


class AllocationPlanner:
    code = "allocation"

    def annotate(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
    ) -> PlannerAnnotation | None:
        surface = context.strategic_state.transition_surface
        if surface is None or not surface.option_bindings:
            return None
        prompt_codes = frozenset(
            code
            for binding in surface.option_bindings
            for code in binding.semantic_codes
        )
        if not (_ALLOCATION_CODES & prompt_codes):
            return None
        snapshot = context.snapshot
        prompt = context.prompt
        if snapshot is None or prompt is None:
            return None
        counters = prompt.remain_damage_counter or 0
        transition = context.transition_for(candidate)
        references = tuple(
            dict.fromkeys(
                (
                    *transition.target.exact_entities,
                    *transition.source_entities,
                )
            )
        )
        actor = int(context.actor)
        signals = []
        tags = ["damage_allocation"]
        reasons = []
        best_value = None
        for reference in references:
            if reference.serial is None or reference.player_index is None:
                continue
            player = snapshot.player(reference.player_index)
            target = next(
                (
                    pokemon
                    for pokemon in (*player.active_slots, *player.bench)
                    if pokemon is not None
                    and pokemon.serial == reference.serial
                ),
                None,
            )
            if target is None or target.hp is None or target.hp <= 0:
                continue
            if reference.player_index == actor:
                signals.append(
                    signal(
                        "survival",
                        -min(1.0, (counters * 10) / target.hp),
                        0.7,
                        "allocation_damages_own_board",
                    )
                )
                reasons.append("avoid_allocating_counters_to_own_board")
                continue
            if counters * 10 >= target.hp:
                value = ("ko", target.hp)
                if best_value is None or best_value[0] != "ko" or (
                    target.hp > best_value[1]
                ):
                    best_value = value
                signals.append(
                    signal(
                        "immediate_prizes",
                        0.85,
                        0.7,
                        "allocation_completes_knockout",
                        f"target_hp={target.hp}",
                        f"counters={counters}",
                    )
                )
                tags.append("allocation_knockout")
                reasons.append("counters_reach_target_hp")
            else:
                progress = min(1.0, (counters * 10) / target.hp)
                signals.append(
                    signal(
                        "prize_route_progress",
                        0.5 * progress,
                        0.6,
                        "allocation_advances_prize_route",
                        f"target_hp={target.hp}",
                        f"counters={counters}",
                    )
                )
                reasons.append("counters_advance_damage_on_target")
        if not signals:
            signals.append(
                signal(
                    "prize_route_progress",
                    0.0,
                    0.5,
                    "allocation_target_unresolved",
                )
            )
            reasons.append("allocation_target_unresolved")
        return annotation(
            candidate,
            planner=self.code,
            role_tags=tags,
            signals=signals,
            reason_codes=reasons,
            confidence=0.7,
        )


__all__ = ["AllocationPlanner"]
