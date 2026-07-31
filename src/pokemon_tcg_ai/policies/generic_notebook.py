"""Canonical port of the generic heuristic notebook baseline.

Source policy:
``notebook_splits/maximim-ptcg-generic-heuristic-baseline-agent``.
The scoring intent is retained, while all ``cg.api`` lookups and exception
fallbacks are replaced by typed observations, definition links, and explicit
decision diagnostics.
"""

from __future__ import annotations

from ..actions import (
    AttachOption,
    AttackOption,
    EndOption,
    NoOption,
    NumberOption,
    PlayOption,
    YesOption,
)
from ..cabt_protocol import OptionType, SelectContext
from ..models import CardDefinition, PokemonInPlay
from ..observation import ParsedObservation
from .base import (
    ActionView,
    Decision,
    Policy,
    RankedOption,
    build_action_views,
    legal_fallback,
)


DISCARD_CONTEXTS = frozenset(
    {
        SelectContext.DISCARD,
        SelectContext.DISCARD_ENERGY,
        SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        SelectContext.DISCARD_ENERGY_CARD,
        SelectContext.TO_DECK,
        SelectContext.TO_DECK_BOTTOM,
    }
)
FIELD_CONTEXTS = frozenset(
    {
        SelectContext.SWITCH,
        SelectContext.TO_ACTIVE,
        SelectContext.SETUP_ACTIVE_POKEMON,
        SelectContext.SETUP_BENCH_POKEMON,
        SelectContext.TO_BENCH,
        SelectContext.TO_FIELD,
    }
)


def _pokemon_value(
    pokemon: PokemonInPlay | None,
    definition: CardDefinition | None,
) -> float:
    if pokemon is None or definition is None:
        return 0.0
    score = (pokemon.hp or 0) + 30 * pokemon.energy_count
    score += 20 * len(pokemon.known_tools)
    if definition.attacks:
        score += 40
    score += 60 if definition.is_stage2 else 30 if definition.is_stage1 else 0
    return float(score)


def _best_damage(definition: CardDefinition | None) -> int:
    if definition is None:
        return 0
    return max((attack.base_damage for attack in definition.attacks), default=0)


class GenericHeuristicPolicy(Policy):
    name = "generic_notebook"
    provenance = (
        "notebook_splits/"
        "maximim-ptcg-generic-heuristic-baseline-agent"
    )
    max_turn_actions = 40

    def decide(self, parsed: ParsedObservation) -> Decision:
        prompt = parsed.actionable_prompt
        snapshot = parsed.snapshot
        if prompt is None or snapshot is None:
            raise ValueError("generic policy requires prompt and snapshot")
        views = build_action_views(parsed, self.cards)
        if not views or not prompt.max_count:
            return Decision(selected_indices=())

        scores = [self._score(parsed, view) for view in views]
        reverse = prompt.context not in DISCARD_CONTEXTS
        ranked_indices = sorted(
            range(len(views)),
            key=lambda index: (scores[index], -index if reverse else index),
            reverse=reverse,
        )

        minimum = max(0, prompt.min_count or 0)
        maximum = min(prompt.max_count, len(views))
        if prompt.context in DISCARD_CONTEXTS:
            count = minimum
        elif (
            prompt.context == SelectContext.SETUP_BENCH_POKEMON
            or prompt.context == SelectContext.TO_HAND
        ):
            count = maximum
        else:
            count = min(max(minimum, 1), maximum)
        selected = tuple(ranked_indices[:count])
        if prompt.validate_selection(selected):
            selected = legal_fallback(prompt)

        return Decision(
            selected_indices=selected,
            ranked_options=tuple(
                RankedOption(
                    choice_index=index,
                    score=scores[index],
                    reason=self._reason(views[index]),
                )
                for index in ranked_indices
            ),
            diagnostics={
                "ported_from": self.provenance,
                "effect_ids_considered": sorted(
                    {
                        effect_id
                        for view in views
                        for effect_id in (
                            *view.subject_effect_ids,
                            *view.target_effect_ids,
                        )
                    }
                ),
            },
        )

    def _score(self, parsed: ParsedObservation, view: ActionView) -> float:
        prompt = parsed.actionable_prompt
        snapshot = parsed.snapshot
        assert prompt is not None and snapshot is not None
        option = view.option

        if isinstance(option, NumberOption):
            return float(option.number or 0)
        if isinstance(option, YesOption):
            return (
                0.0
                if prompt.context == SelectContext.MULLIGAN
                else 100.0
            )
        if isinstance(option, NoOption):
            return (
                100.0
                if prompt.context == SelectContext.MULLIGAN
                else 0.0
            )
        if prompt.context == SelectContext.MAIN:
            return self._score_main(parsed, view)
        if prompt.context in DISCARD_CONTEXTS:
            return self._discard_value(view.subject_definition)
        if prompt.context in FIELD_CONTEXTS:
            pokemon = (
                view.subject
                if isinstance(view.subject, PokemonInPlay)
                else None
            )
            score = _pokemon_value(pokemon, view.subject_definition)
            if pokemon is None and view.subject_definition is not None:
                score = float(view.subject_definition.hp or 0)
                if view.subject_definition.attacks:
                    score += 40
            return score
        if prompt.context in {
            SelectContext.TO_HAND,
            SelectContext.LOOK,
            SelectContext.TO_PRIZE,
        }:
            return self._acquire_value(parsed, view)
        if isinstance(view.subject, PokemonInPlay):
            return _pokemon_value(view.subject, view.subject_definition)
        return 1.0

    def _score_main(
        self,
        parsed: ParsedObservation,
        view: ActionView,
    ) -> float:
        snapshot = parsed.snapshot
        assert snapshot is not None
        option = view.option
        raw_type = option.raw_type
        if raw_type == int(OptionType.EVOLVE):
            return 9000.0
        if isinstance(option, PlayOption):
            definition = view.subject_definition
            if definition is None:
                return 100.0
            if definition.is_pokemon:
                return 8000.0
            if definition.is_supporter:
                return (
                    5000.0
                    if snapshot.turn_usage.supporter_played is not True
                    else -1.0
                )
            if definition.is_stadium:
                return (
                    1500.0
                    if snapshot.turn_usage.stadium_played is not True
                    else -1.0
                )
            return 4000.0
        if raw_type == int(OptionType.ABILITY):
            return 7000.0
        if isinstance(option, AttachOption):
            target = (
                view.target if isinstance(view.target, PokemonInPlay) else None
            )
            score = 6000.0
            if target is not None and target.is_active:
                score += 500.0
            score += _best_damage(view.target_definition)
            if target is not None:
                score -= 10.0 * target.energy_count
            return score
        if isinstance(option, AttackOption):
            us = snapshot.us
            opponent = snapshot.opponent
            attacker = us.active if us is not None else None
            defender = opponent.active if opponent is not None else None
            attack = next(
                (
                    candidate
                    for candidate in (
                        view.subject_definition.attacks
                        if view.subject_definition is not None
                        else ()
                    )
                    if candidate.attack_id == option.attack_id
                ),
                None,
            )
            damage = attack.base_damage if attack is not None else 0
            if (
                attacker is not None
                and defender is not None
                and view.subject_definition is not None
                and view.target_definition is not None
                and damage > 0
            ):
                attack_type = view.subject_definition.energy_type
                if view.target_definition.weakness_type == attack_type:
                    damage *= 2
                elif view.target_definition.resistance_type == attack_type:
                    damage = max(0, damage - 30)
            score = 1000.0 + damage
            if defender is not None and defender.hp is not None and damage >= defender.hp:
                score += 5000.0
            return score
        if raw_type == int(OptionType.RETREAT):
            us = snapshot.us
            active = us.active if us is not None else None
            active_definition = (
                self.cards.get(active.card_id) if active is not None else None
            )
            bench_best = max(
                (
                    _best_damage(self.cards.get(pokemon.card_id))
                    for pokemon in (us.visible_bench if us is not None else ())
                ),
                default=0,
            )
            return (
                600.0
                if snapshot.turn_usage.retreated is not True
                and bench_best > _best_damage(active_definition)
                and _best_damage(active_definition) == 0
                else -1.0
            )
        if isinstance(option, EndOption):
            return 0.5
        return 50.0

    def _acquire_value(
        self,
        parsed: ParsedObservation,
        view: ActionView,
    ) -> float:
        definition = view.subject_definition
        snapshot = parsed.snapshot
        if definition is None or snapshot is None or snapshot.us is None:
            return 0.0
        duplicates = sum(
            card.card_id == definition.card_id
            for card in snapshot.us.hand_cards
        )
        score = 100.0 - 40.0 * duplicates
        if definition.is_pokemon:
            on_field = (
                len(snapshot.us.active_slots) + snapshot.us.bench_count
            )
            score += 80.0 if definition.is_basic_pokemon and on_field < 3 else 40.0
        elif definition.is_energy:
            score += 60.0
        else:
            score += 30.0
        return score

    @staticmethod
    def _discard_value(definition: CardDefinition | None) -> float:
        if definition is None:
            return 0.0
        if definition.is_basic_energy:
            return 1.0
        if definition.is_special_energy:
            return 2.0
        if definition.is_pokemon:
            return 9.0
        return 5.0

    @staticmethod
    def _reason(view: ActionView) -> str:
        subject = (
            view.subject_definition.name
            if view.subject_definition is not None
            else "unresolved"
        )
        effects = len(view.subject_effect_ids) + len(view.target_effect_ids)
        return (
            f"{type(view.option).__name__}; subject={subject}; "
            f"linked_effects={effects}"
        )


__all__ = ["GenericHeuristicPolicy"]
