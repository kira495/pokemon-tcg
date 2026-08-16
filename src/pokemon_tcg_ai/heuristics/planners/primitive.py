"""Primitive selection-context annotations (numbers, yes/no, setup tempo).

The discovery-v1 campaign showed numeric and yes/no prompts reaching the
comparator with zero component coverage, so stable index order silently
decided draw counts, mulligan draws, and the first-player choice.  This
planner gives every primitive selection context an explainable signal and a
non-tie reason using only TransitionSurface semantics.
"""

from __future__ import annotations

from ..candidates import CandidateSelection
from ..contracts import DeckProfile
from .base import (
    PlannerAnnotation,
    PlannerContext,
    annotation,
    signal,
)


_YES_CODE = "option:YES"
_NO_CODE = "option:NO"
_NUMBER_PREFIX = "number:"
_COUNT_CONTEXT_CODES = frozenset(
    {
        "context:DRAW_COUNT",
        "context:DAMAGE_COUNTER_COUNT",
        "context:REMOVE_DAMAGE_COUNTER_COUNT",
    }
)


def deck_prefers_going_first(profile: DeckProfile) -> tuple[bool, str]:
    """Explainable deck-tempo rule for the IS_FIRST setup choice.

    Going first trades the first attack and the turn-one Supporter for one
    turn of evolution and attachment tempo.  Stage-2 lines want that tempo;
    decks with a productive one-Energy Basic attack want the turn-one attack;
    everything else keeps the observed first-player advantage.

    The ``turn_one_attack -> go second`` branch was removed on 2026-08-16 on
    replay evidence (it fired on 49.7% of IS_FIRST prompts while winning seats
    of strong teams chose to go first on 93.0% of them) and **restored the same
    day** when the arena refuted it: without the branch, the policy scored
    0.425 [0.359, 0.494] head-to-head against this rule over 200 same-deck
    games -- a significant regression.  Strong players preferring to go first
    is a fact about their decks and their skill, not a counterfactual about
    ours.  See docs/evaluation/2026-08-16/ranker_and_is_first.md.
    """

    has_stage2_line = any(
        len(path) >= 3
        for paths in profile.evolution_graph.paths_by_target.values()
        for path in paths
    )
    if has_stage2_line:
        return True, "deck_tempo_stage2_setup_prefers_first"
    has_turn_one_attack = any(
        blueprint.base_damage > 0
        and len(blueprint.printed_energy_cost) <= 1
        and min(
            (len(path) for path in blueprint.evolution_path_options),
            default=1,
        )
        == 1
        for blueprint in profile.attack_blueprints
    )
    if has_turn_one_attack:
        return False, "deck_tempo_turn_one_attack_prefers_second"
    return True, "deck_tempo_default_first_player_advantage"


def _numbers(codes: tuple[str, ...]) -> tuple[int, ...]:
    values = []
    for code in codes:
        if code.startswith(_NUMBER_PREFIX):
            try:
                values.append(int(code[len(_NUMBER_PREFIX) :]))
            except ValueError:
                continue
    return tuple(values)


class PrimitivePlanner:
    code = "primitive"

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
        transition = context.transition_for(candidate)
        selected_codes = frozenset(transition.semantic_codes)
        if "context:IS_FIRST" in prompt_codes:
            return self._is_first(context, candidate, selected_codes)
        if "context:MULLIGAN" in prompt_codes:
            return self._mulligan(candidate, selected_codes)
        if "context:DRAW_COUNT" in prompt_codes:
            return self._draw_count(context, candidate, selected_codes)
        if "context:DAMAGE_COUNTER_COUNT" in prompt_codes or (
            "context:REMOVE_DAMAGE_COUNTER_COUNT" in prompt_codes
        ):
            return self._counter_count(
                context,
                candidate,
                transition,
                prompt_codes,
                selected_codes,
            )
        if "context:COIN_HEAD" in prompt_codes:
            return self._neutral(
                candidate,
                "coin_call_no_strategic_asymmetry",
            )
        if all(
            _YES_CODE in binding.semantic_codes
            or _NO_CODE in binding.semantic_codes
            for binding in surface.option_bindings
        ):
            return self._confirmation(candidate, selected_codes)
        return None

    def _is_first(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
        selected_codes: frozenset[str],
    ) -> PlannerAnnotation | None:
        selects_first = _YES_CODE in selected_codes
        selects_second = _NO_CODE in selected_codes
        if not (selects_first or selects_second):
            return self._neutral(candidate, "is_first_selection_unresolved")
        prefer_first, tempo_reason = deck_prefers_going_first(
            context.strategic_state.controlled_deck_profile
        )
        aligned = (selects_first and prefer_first) or (
            selects_second and not prefer_first
        )
        return annotation(
            candidate,
            planner=self.code,
            role_tags=("primitive_selection", "setup_tempo_choice"),
            signals=(
                signal(
                    "primitive_preference",
                    0.6 if aligned else -0.6,
                    0.7,
                    tempo_reason,
                    f"prefers_first={prefer_first}",
                ),
            ),
            reason_codes=(
                "is_first_resolved_by_deck_tempo_rule",
                tempo_reason,
            ),
            confidence=0.7,
        )

    def _mulligan(
        self,
        candidate: CandidateSelection,
        selected_codes: frozenset[str],
    ) -> PlannerAnnotation | None:
        accepts = _YES_CODE in selected_codes
        declines = _NO_CODE in selected_codes
        if not (accepts or declines):
            return self._neutral(candidate, "mulligan_selection_unresolved")
        # The mulligan prompt asks the non-mulliganing player whether to draw
        # extra cards; card advantage says accept.
        return annotation(
            candidate,
            planner=self.code,
            role_tags=("primitive_selection", "mulligan_choice"),
            signals=(
                signal(
                    "primitive_preference",
                    0.5 if accepts else -0.5,
                    0.6,
                    "mulligan_extra_draw_card_advantage",
                ),
            ),
            reason_codes=(
                "mulligan_extra_draw_accepted"
                if accepts
                else "mulligan_extra_draw_declined",
            ),
            confidence=0.6,
        )

    def _draw_count(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
        selected_codes: frozenset[str],
    ) -> PlannerAnnotation | None:
        surface = context.strategic_state.transition_surface
        offered = tuple(
            value
            for binding in surface.option_bindings
            for value in _numbers(binding.semantic_codes)
        )
        selected = _numbers(tuple(selected_codes))
        if not offered or not selected:
            return self._neutral(candidate, "number_values_unavailable")
        chosen = max(selected)
        top = max(offered)
        share = (chosen / top) if top > 0 else 0.0
        signals = [
            signal(
                "primitive_preference",
                share,
                0.7,
                "draw_count_valued_by_card_advantage",
                f"number={chosen}",
                f"max_number={top}",
            )
        ]
        snapshot = context.snapshot
        deck_count = (
            snapshot.player(context.actor).deck_count
            if snapshot is not None
            else None
        )
        if deck_count is not None and chosen >= deck_count:
            signals.append(
                signal(
                    "deck_out_risk",
                    1.0 if chosen > deck_count else 0.8,
                    0.9,
                    "draw_count_reaches_observed_deck",
                    f"number={chosen}",
                    f"deck_count={deck_count}",
                )
            )
        return annotation(
            candidate,
            planner=self.code,
            role_tags=("primitive_selection", "draw_count_choice"),
            signals=tuple(signals),
            reason_codes=("draw_count_valued_by_card_advantage",),
            confidence=0.7,
        )

    def _counter_count(
        self,
        context: PlannerContext,
        candidate: CandidateSelection,
        transition,
        prompt_codes: frozenset[str],
        selected_codes: frozenset[str],
    ) -> PlannerAnnotation | None:
        surface = context.strategic_state.transition_surface
        offered = tuple(
            value
            for binding in surface.option_bindings
            for value in _numbers(binding.semantic_codes)
        )
        selected = _numbers(tuple(selected_codes))
        if not offered or not selected:
            return self._neutral(candidate, "number_values_unavailable")
        chosen = max(selected)
        top = max(offered)
        share = (chosen / top) if top > 0 else 0.0
        if "context:REMOVE_DAMAGE_COUNTER_COUNT" in prompt_codes:
            value, confidence, code = (
                0.4 * share,
                0.5,
                "healing_amount_maximized",
            )
        else:
            targets = transition.target.exact_entities
            actor = int(context.actor)
            if targets and all(
                target.player_index is not None
                and target.player_index != actor
                for target in targets
            ):
                value, confidence, code = (
                    0.5 * share,
                    0.6,
                    "damage_counters_on_opponent_maximized",
                )
            elif targets and all(
                target.player_index == actor for target in targets
            ):
                value, confidence, code = (
                    -0.5 * share,
                    0.6,
                    "self_damage_counters_minimized",
                )
            else:
                value, confidence, code = (
                    0.0,
                    0.5,
                    "counter_count_target_unresolved",
                )
        return annotation(
            candidate,
            planner=self.code,
            role_tags=("primitive_selection", "counter_count_choice"),
            signals=(
                signal(
                    "primitive_preference",
                    value,
                    confidence,
                    code,
                    f"number={chosen}",
                    f"max_number={top}",
                ),
            ),
            reason_codes=(code,),
            confidence=confidence,
        )

    def _confirmation(
        self,
        candidate: CandidateSelection,
        selected_codes: frozenset[str],
    ) -> PlannerAnnotation | None:
        accepts = _YES_CODE in selected_codes
        declines = _NO_CODE in selected_codes
        if not (accepts or declines):
            return self._neutral(
                candidate,
                "confirmation_selection_unresolved",
            )
        # Optional effect confirmations are overwhelmingly beneficial to the
        # asked player; keep the prior mild so any real planner signal wins.
        return annotation(
            candidate,
            planner=self.code,
            role_tags=("primitive_selection", "confirmation_choice"),
            signals=(
                signal(
                    "primitive_preference",
                    0.2 if accepts else -0.2,
                    0.5,
                    "optional_confirmation_default_accept",
                ),
            ),
            reason_codes=(
                "optional_confirmation_accepted"
                if accepts
                else "optional_confirmation_declined",
            ),
            confidence=0.5,
        )

    def _neutral(
        self,
        candidate: CandidateSelection,
        code: str,
    ) -> PlannerAnnotation:
        return annotation(
            candidate,
            planner=self.code,
            role_tags=("primitive_selection",),
            signals=(
                signal("primitive_preference", 0.0, 0.5, code),
            ),
            reason_codes=(code,),
            confidence=0.5,
        )


__all__ = ["PrimitivePlanner", "deck_prefers_going_first"]
