"""Canonical port of the Mega Lucario v2 notebook policy.

Source:
``notebook_splits/yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit``.

The notebook's deck-specific plan and scores are retained, but its module
globals and ``cg.api`` objects are replaced by per-match policy state and the
canonical runtime/definition links.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass

from ..actions import (
    AbilityOption,
    AttachOption,
    AttackOption,
    CardOption,
    EvolveOption,
    NoOption,
    NumberOption,
    PlayOption,
    RetreatOption,
    YesOption,
)
from ..cabt_protocol import AreaType, OptionType, SelectContext
from ..models import CardDefinition, EnergyType, PokemonInPlay
from ..observation import ParsedObservation
from .base import (
    ActionView,
    Decision,
    Policy,
    RankedOption,
    build_action_views,
    legal_fallback,
)


class C:
    MAKUHITA = 673
    HARIYAMA = 674
    LUNATONE = 675
    SOLROCK = 676
    RIOLU = 677
    MEGA_LUCARIO_EX = 678
    CRUSTLE = 345
    BASIC_FIGHTING_ENERGY = 6
    DUSK_BALL = 1102
    SWITCH = 1123
    PREMIUM_POWER_PRO = 1141
    FIGHTING_GONG = 1142
    POKE_PAD = 1152
    HERO_CAPE = 1159
    BOSS_ORDERS = 1182
    CARMINE = 1192
    LILLIE_DETERMINATION = 1227
    GRAVITY_MOUNTAIN = 1252
    LUMIOSE_CITY = 1267
    LILLIES_PEARL = 1172
    LEGACY_ENERGY = 12


MEGA_BRAVE = 983
LOW_DECK_COUNT = 8


@dataclass
class AttackPlan:
    attacker: int = -1
    target: int = -1
    attack_index: int = -1
    remain_hp: int = -1
    needs_energy: bool = False


class LucarioNotebookPolicy(Policy):
    name = "lucario_notebook"
    provenance = (
        "notebook_splits/"
        "yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit"
    )
    max_turn_actions = 45

    def __init__(self, **kwargs) -> None:
        super().__init__(**kwargs)
        self.plan = AttackPlan()
        self.previous_turn: int | None = None
        self.ability_used = False

    def decide(self, parsed: ParsedObservation) -> Decision:
        prompt = parsed.actionable_prompt
        state = parsed.snapshot
        if prompt is None or state is None or state.us is None or state.opponent is None:
            raise ValueError("Lucario policy requires prompt and visible snapshot")
        if self.previous_turn != state.turn:
            self.previous_turn = state.turn
            self.ability_used = False
            self.plan = AttackPlan()

        views = build_action_views(parsed, self.cards)
        if not views or not prompt.max_count:
            return Decision(selected_indices=())
        board = _BoardFacts(self, parsed, views)
        if prompt.context == SelectContext.MAIN:
            board.plan_attack()
            if (
                (state.turn_usage.turn_action_count or 0)
                >= self.max_turn_actions
            ):
                end = next(
                    (
                        view.choice_index
                        for view in views
                        if view.option.raw_type == int(OptionType.END)
                    ),
                    None,
                )
                if end is not None:
                    return Decision(
                        selected_indices=(end,),
                        diagnostics={"forced_progress": True},
                    )

        scores = [board.score(view) for view in views]
        ranked = sorted(
            range(len(views)),
            key=lambda index: (scores[index], -index),
            reverse=True,
        )
        minimum = max(0, prompt.min_count or 0)
        count = min(
            max(minimum, 1),
            prompt.max_count,
            len(prompt.options),
        )
        selected = tuple(ranked[:count])
        if prompt.validate_selection(selected):
            selected = legal_fallback(prompt)
        board.remember_ability(views[selected[0]] if selected else None)
        return Decision(
            selected_indices=selected,
            ranked_options=tuple(
                RankedOption(
                    choice_index=index,
                    score=scores[index],
                    reason=board.reason(views[index]),
                )
                for index in ranked
            ),
            diagnostics={
                "ported_from": self.provenance,
                "plan": {
                    "attacker": self.plan.attacker,
                    "target": self.plan.target,
                    "attack_index": self.plan.attack_index,
                    "remain_hp": self.plan.remain_hp,
                    "needs_energy": self.plan.needs_energy,
                },
                "facing_crustle": board.facing_crustle,
                "ability_used": self.ability_used,
            },
        )


class _BoardFacts:
    def __init__(
        self,
        policy: LucarioNotebookPolicy,
        parsed: ParsedObservation,
        views: tuple[ActionView, ...],
    ) -> None:
        self.policy = policy
        self.state = parsed.snapshot
        self.prompt = parsed.actionable_prompt
        assert self.state is not None and self.prompt is not None
        assert self.state.us is not None and self.state.opponent is not None
        self.me = self.state.us
        self.opponent = self.state.opponent
        self.views = views
        self.my_board = tuple(
            pokemon
            for pokemon in (*self.me.active_slots, *self.me.bench)
        )
        self.opponent_board = tuple(
            pokemon
            for pokemon in (
                *self.opponent.active_slots,
                *self.opponent.bench,
            )
        )
        self.field_counts: Counter[int] = Counter(
            pokemon.card_id
            for pokemon in self.my_board
            if pokemon is not None
        )
        self.hand_counts: Counter[int] = Counter(
            card.card_id for card in self.me.hand_cards
        )
        self.discard_counts: Counter[int] = Counter(
            card.card_id for card in self.me.discard if card is not None
        )
        self.has_ready_hariyama_line = any(
            pokemon is not None
            and pokemon.card_id in {C.MAKUHITA, C.HARIYAMA}
            and pokemon.energy_count >= 3
            for pokemon in self.my_board
        )
        self.has_ready_lucario_line = any(
            pokemon is not None
            and pokemon.card_id in {C.RIOLU, C.MEGA_LUCARIO_EX}
            and pokemon.energy_count >= 2
            for pokemon in self.my_board
        )
        self.facing_crustle = any(
            pokemon is not None and pokemon.card_id == C.CRUSTLE
            for pokemon in self.opponent_board
        )
        self.can_switch = any(
            isinstance(view.option, RetreatOption)
            or (
                isinstance(view.option, PlayOption)
                and self._subject_id(view) == C.SWITCH
            )
            for view in views
        )
        self.can_gust = any(
            isinstance(view.option, PlayOption)
            and self._subject_id(view) == C.BOSS_ORDERS
            for view in views
        )
        self.can_attack = any(
            isinstance(view.option, AttackOption) for view in views
        )
        self.can_use_mega_brave = any(
            isinstance(view.option, AttackOption)
            and view.option.attack_id == MEGA_BRAVE
            for view in views
        )

    @staticmethod
    def _subject_id(view: ActionView) -> int | None:
        if view.subject_definition is not None:
            return view.subject_definition.card_id
        return view.subject.card_id if view.subject is not None else None

    def _definition(self, pokemon: PokemonInPlay) -> CardDefinition | None:
        return self.policy.cards.get(pokemon.card_id)

    def _prize_count(self, pokemon: PokemonInPlay) -> int:
        definition = self._definition(pokemon)
        count = definition.prize_worth if definition is not None else 1
        if any(
            card.card_id == C.LEGACY_ENERGY
            for card in pokemon.known_energy_cards
        ):
            count -= 1
        if (
            definition is not None
            and "Lillie" in definition.name
            and any(
                card.card_id == C.LILLIES_PEARL
                for card in pokemon.known_tools
            )
        ):
            count -= 1
        return max(0, count)

    def _target_score(self, pokemon: PokemonInPlay) -> int:
        definition = self._definition(pokemon)
        score = self._prize_count(pokemon) * 1000
        score += pokemon.energy_count * 150
        score += len(pokemon.known_tools) * 100
        if definition is not None:
            score += 250 if definition.is_stage2 else 130 if definition.is_stage1 else 0
        if pokemon.card_id in {144, 322, 323, 337}:
            score -= 200
        if pokemon.card_id == 112 and pokemon.energy_count >= 1:
            score += 300
        score += pokemon.hp or 0
        return score

    def _can_evolve(self, board_index: int) -> bool:
        for view in self.views:
            option = view.option
            if not isinstance(option, EvolveOption):
                continue
            target_index = option.in_play_index
            if option.in_play_area == AreaType.BENCH and target_index is not None:
                target_index += 1
            if target_index == board_index:
                return True
        return False

    def _base_attack(
        self,
        pokemon: PokemonInPlay,
        board_index: int,
        attack_index: int,
    ) -> tuple[int, int, int] | None:
        if (
            pokemon.card_id == C.MAKUHITA
            and attack_index == 0
            and self._can_evolve(board_index)
        ):
            return 3, 210, -100
        if pokemon.card_id == C.MEGA_LUCARIO_EX:
            if attack_index == 0:
                return (
                    1,
                    130,
                    60
                    * min(
                        3,
                        self.discard_counts[C.BASIC_FIGHTING_ENERGY],
                    )
                    - (
                        500
                        if self.me.prizes_left in {2, 3}
                        else 0
                    ),
                )
            return (
                2,
                270,
                -500 if self.me.prizes_left in {2, 3} else 0,
            )
        if attack_index == 1:
            return None
        if pokemon.card_id == C.HARIYAMA:
            return 3, 210, 0
        if (
            pokemon.card_id == C.SOLROCK
            and self.field_counts[C.LUNATONE] >= 1
        ):
            return 1, 70, 0
        return None

    def plan_attack(self) -> None:
        self.policy.plan = AttackPlan()
        if (self.state.turn or 0) < 2:
            return
        best_score = float("-inf")
        for attacker_index, attacker in enumerate(self.my_board):
            if attacker is None:
                continue
            if attacker_index != 0 and not self.can_switch:
                continue
            for attack_index in range(2):
                base = self._base_attack(
                    attacker,
                    attacker_index,
                    attack_index,
                )
                if base is None:
                    continue
                required, base_damage, base_score = base
                energy_count = attacker.energy_count
                if (
                    attack_index == 1
                    and attacker_index == 0
                    and energy_count >= 2
                    and not self.can_use_mega_brave
                ):
                    continue
                needs_energy = False
                if energy_count < required:
                    can_attach = (
                        self.hand_counts[C.BASIC_FIGHTING_ENERGY] >= 1
                        and self.state.turn_usage.energy_attached is not True
                    )
                    if can_attach:
                        energy_count += 1
                        needs_energy = energy_count >= required
                    if not needs_energy:
                        continue
                for target_index, target in enumerate(self.opponent_board):
                    if target is None:
                        continue
                    if target_index != 0 and not self.can_gust:
                        continue
                    damage = base_damage
                    target_definition = self._definition(target)
                    attacker_definition = self._definition(attacker)
                    if (
                        target_definition is not None
                        and target_definition.weakness_type == EnergyType.FIGHTING
                    ):
                        damage *= 2
                    elif (
                        target_definition is not None
                        and target_definition.resistance_type == EnergyType.FIGHTING
                    ):
                        damage = max(0, damage - 30)
                    immune = (
                        target.card_id == C.CRUSTLE
                        and attacker_definition is not None
                        and attacker_definition.is_ex
                    )
                    if immune:
                        damage = 0
                    score = float(self._target_score(target))
                    prize = (
                        self._prize_count(target)
                        if target.hp is not None and target.hp <= damage
                        else 0
                    )
                    if not prize and target.hp:
                        score *= damage / target.hp
                    if (
                        self.opponent.prizes_left is not None
                        and self.opponent.prizes_left <= prize
                    ):
                        score = 50000
                    if immune:
                        score = -10000
                    score += base_score
                    score += 220 if attacker_index == 0 else 0
                    score += 300 if target_index == 0 else 0
                    score += energy_count
                    if score > best_score:
                        best_score = score
                        self.policy.plan = AttackPlan(
                            attacker=attacker_index,
                            target=target_index,
                            attack_index=attack_index,
                            remain_hp=(target.hp or 0) - damage,
                            needs_energy=needs_energy,
                        )

    def score(self, view: ActionView) -> float:
        option = view.option
        if isinstance(option, NumberOption):
            return float(option.number or 0)
        if isinstance(option, YesOption):
            return 100.0 if self.prompt.context == SelectContext.IS_FIRST else 1.0
        if isinstance(option, NoOption):
            return 0.0
        if isinstance(option, CardOption):
            return self._score_card(view)
        if isinstance(option, PlayOption):
            return self._score_play(view)
        if isinstance(option, AttachOption):
            return self._score_attach(view)
        if isinstance(option, EvolveOption):
            return self._score_evolve(view)
        if isinstance(option, AbilityOption):
            return self._score_ability(view)
        if isinstance(option, RetreatOption):
            return 2000.0 if self.policy.plan.attacker >= 1 else -1.0
        if isinstance(option, AttackOption):
            return (
                1100.0
                if (option.attack_id == MEGA_BRAVE)
                == (self.policy.plan.attack_index == 1)
                else 1000.0
            )
        return 0.0

    def _score_card(self, view: ActionView) -> float:
        card = view.subject
        definition = view.subject_definition
        if self.prompt.context in {SelectContext.SWITCH, SelectContext.TO_ACTIVE}:
            if not isinstance(card, PokemonInPlay):
                return 0.0
            if card.player_index != self.state.view_player_index:
                return (
                    100.0
                    if card.index == self.policy.plan.target - 1
                    else 0.0
                )
            score = card.energy_count * 2.0
            board_index = card.index + (1 if card.is_bench else 0)
            if board_index == self.policy.plan.attacker:
                score += 100
            score += {
                C.MEGA_LUCARIO_EX: (
                    8 if self.me.prizes_left in {2, 3} else 20
                ),
                C.SOLROCK: 5,
                C.RIOLU: 4,
            }.get(card.card_id, 0)
            if card.card_id == C.HARIYAMA and card.energy_count >= 2:
                score += 15
            if card.card_id == C.MAKUHITA and card.energy_count >= 2:
                score += 10
            return score
        if self.prompt.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return float(
                {
                    C.SOLROCK: (
                        2
                        if self.state.first_player_index
                        == self.state.view_player_index
                        else 4
                    ),
                    C.RIOLU: 3,
                    C.MAKUHITA: 1,
                }.get(self._subject_id(view), 0)
            )
        if self.prompt.context == SelectContext.TO_HAND:
            return self._to_hand_score(self._subject_id(view))
        if (
            self.prompt.context == SelectContext.ATTACH_FROM
            and isinstance(card, PokemonInPlay)
        ):
            return self._energy_target_score(card)
        if definition is not None and definition.is_pokemon:
            return float(definition.hp or 0)
        return 0.0

    def _to_hand_score(self, card_id: int | None) -> float:
        if card_id is None:
            return 0.0
        score = 200.0 - self.hand_counts[card_id] * 100
        if card_id == C.MAKUHITA:
            score += -10 if self.field_counts[card_id] else 10
            score += 200 if self.facing_crustle else 0
        elif card_id == C.HARIYAMA:
            score += 20 if self.field_counts[C.MAKUHITA] else -20
            score += 250 if self.facing_crustle else 0
        elif card_id == C.LUNATONE:
            score += -250 if self.field_counts[card_id] else 60
        elif card_id == C.SOLROCK:
            score += -250 if self.field_counts[card_id] else 50
        elif card_id == C.RIOLU:
            line = (
                self.field_counts[C.RIOLU]
                + self.field_counts[C.MEGA_LUCARIO_EX]
            )
            score += -150 if line >= 2 else -3 if line else 40
        elif card_id == C.MEGA_LUCARIO_EX:
            score += 40 if self.field_counts[C.RIOLU] else -15
        elif card_id == C.BASIC_FIGHTING_ENERGY:
            score += (
                30
                if not self.policy.ability_used
                or self.state.turn_usage.energy_attached is not True
                else -1
            )
        return score

    def _score_play(self, view: ActionView) -> float:
        definition = view.subject_definition
        card_id = self._subject_id(view)
        if definition is None or card_id is None:
            return 0.0
        if definition.is_pokemon:
            if (
                card_id in {C.LUNATONE, C.SOLROCK}
                and self.field_counts[card_id]
            ):
                return -1.0
            if (
                card_id == C.RIOLU
                and self.field_counts[C.RIOLU]
                + self.field_counts[C.MEGA_LUCARIO_EX]
                >= 2
            ):
                return -1.0
            return 20000.0
        if card_id == C.SWITCH:
            return 6000.0 if self.policy.plan.attacker > 0 else -1.0
        if card_id == C.PREMIUM_POWER_PRO:
            if (
                self.state.turn_usage.supporter_played is True
                and self.policy.plan.remain_hp <= 0
            ):
                return -1.0
            if not self.can_attack:
                bridge = (
                    self.state.turn_usage.supporter_played is not True
                    and self.hand_counts[C.CARMINE] > 0
                    and self.hand_counts[C.LILLIE_DETERMINATION] == 0
                    and not self._low_deck()
                )
                return 3050.0 if bridge else -1.0
            return 5000.0
        if card_id == C.BOSS_ORDERS:
            return 3200.0 if self.policy.plan.target >= 1 else -1.0
        if card_id == C.CARMINE:
            return -1.0 if self._low_deck() else 3000.0
        if card_id == C.LILLIE_DETERMINATION:
            return -1.0 if self._low_deck() else 3100.0
        if card_id == C.GRAVITY_MOUNTAIN:
            stage2 = any(
                pokemon is not None
                and (self._definition(pokemon) or _NULL_DEFINITION).is_stage2
                for pokemon in self.opponent_board
            )
            stadium_present = any(
                card is not None for card in self.state.stadium
            )
            if stage2:
                return 3500.0
            if self.facing_crustle and stadium_present:
                return 3400.0
            return 1200.0 if stadium_present else -1.0
        return 10000.0

    def _energy_target_score(self, pokemon: PokemonInPlay) -> float:
        count = pokemon.energy_count
        score = 8000.0 + (10 if pokemon.is_active else 0)
        if pokemon.card_id in {C.MAKUHITA, C.HARIYAMA}:
            score += 1 if pokemon.card_id == C.HARIYAMA else 0
            score += 100 if count < 3 else 0
            score -= 50 if self.has_ready_hariyama_line else 0
            score += 900 if self.facing_crustle and count < 3 else 0
        elif pokemon.card_id == C.LUNATONE:
            score -= 100
        elif pokemon.card_id == C.SOLROCK:
            score += 20 if count < 1 else -100
        elif pokemon.card_id in {C.RIOLU, C.MEGA_LUCARIO_EX}:
            score += 1 if pokemon.card_id == C.MEGA_LUCARIO_EX else 0
            score += 100 if count < 2 else 0
            score -= 50 if self.has_ready_lucario_line else 0
            score -= 500 if self.facing_crustle else 0
        return score

    def _score_attach(self, view: ActionView) -> float:
        target = view.target
        if not isinstance(target, PokemonInPlay):
            return 0.0
        if self._subject_id(view) == C.HERO_CAPE:
            return 7000.0 + {
                C.RIOLU: 100,
                C.MEGA_LUCARIO_EX: 200,
            }.get(target.card_id, 0)
        score = self._energy_target_score(target)
        board_index = target.index + (1 if target.is_bench else 0)
        if (
            board_index == self.policy.plan.attacker
            and self.policy.plan.needs_energy
        ):
            score += 200
        return score

    def _score_evolve(self, view: ActionView) -> float:
        target = view.target
        if not isinstance(target, PokemonInPlay):
            return 0.0
        if (
            target.card_id == C.MAKUHITA
            and self.policy.plan.target == 0
            and not self.facing_crustle
        ):
            return -1.0
        if target.card_id == C.MAKUHITA and self.facing_crustle:
            return 9600.0 + target.energy_count
        return 9000.0 + target.energy_count

    def _score_ability(self, view: ActionView) -> float:
        card_id = self._subject_id(view)
        if card_id == C.LUMIOSE_CITY:
            return 1.0
        if card_id == C.LUNATONE and self._low_deck():
            return -1.0
        return 30000.0

    def _low_deck(self) -> bool:
        return (self.me.deck_count or 0) <= LOW_DECK_COUNT

    def remember_ability(self, view: ActionView | None) -> None:
        if (
            view is not None
            and self.prompt.context == SelectContext.MAIN
            and isinstance(view.option, AbilityOption)
            and self._subject_id(view) == C.LUNATONE
        ):
            self.policy.ability_used = True

    def reason(self, view: ActionView) -> str:
        definition = view.subject_definition
        return (
            f"{type(view.option).__name__}; "
            f"subject={definition.name if definition else self._subject_id(view)}; "
            f"plan={self.policy.plan.attacker}->{self.policy.plan.target}"
        )


class _NullDefinition:
    is_stage2 = False


_NULL_DEFINITION = _NullDefinition()


__all__ = ["LucarioNotebookPolicy"]
