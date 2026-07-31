"""Reviewed strategy ports from distinct notebook-agent families.

These policies intentionally share a canonical scoring engine.  The reviewed
notebooks differ mostly in card priorities, attacker lines, attack timing, and
target selection; expressing those differences as immutable profiles removes
their duplicated ``cg.api`` adapters, broad exception fallbacks, and module
globals while preserving the strategic identity that made each source useful.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from dataclasses import dataclass

from ..actions import (
    AttackOption,
    NoOption,
    NumberOption,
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
        SelectContext.DISCARD_ENERGY_CARD,
        SelectContext.DISCARD_TOOL_CARD,
        SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        SelectContext.TO_DECK,
        SelectContext.TO_DECK_BOTTOM,
    }
)
ACTIVE_CONTEXTS = frozenset(
    {
        SelectContext.SETUP_ACTIVE_POKEMON,
        SelectContext.TO_ACTIVE,
        SelectContext.SWITCH,
    }
)
BENCH_CONTEXTS = frozenset(
    {
        SelectContext.SETUP_BENCH_POKEMON,
        SelectContext.TO_BENCH,
        SelectContext.TO_FIELD,
    }
)
ACQUIRE_CONTEXTS = frozenset(
    {
        SelectContext.TO_HAND,
        SelectContext.LOOK,
        SelectContext.TO_PRIZE,
        SelectContext.EVOLVES_TO,
    }
)
HEAL_CONTEXTS = frozenset(
    {
        SelectContext.HEAL,
        SelectContext.REMOVE_DAMAGE_COUNTER,
    }
)
DAMAGE_CONTEXTS = frozenset(
    {
        SelectContext.DAMAGE,
        SelectContext.DAMAGE_COUNTER,
        SelectContext.DAMAGE_COUNTER_ANY,
    }
)


@dataclass(frozen=True, kw_only=True)
class ArchetypeProfile:
    preferred_active: Mapping[int, float]
    preferred_bench: Mapping[int, float]
    card_priority: Mapping[int, float]
    play_priority: Mapping[int, float]
    attach_priority: Mapping[int, float]
    attack_priority: Mapping[int, float]
    keep_priority: Mapping[int, float]
    attacker_ids: frozenset[int]
    setup_ids: frozenset[int]
    energy_card_ids: frozenset[int]
    go_first: bool = True
    low_deck_threshold: int = 7


class ReviewedArchetypePolicy(Policy):
    """Shared canonical implementation for reviewed deck-specific strategies."""

    profile: ArchetypeProfile

    def attack_score_adjustment(
        self,
        facts: "_Facts",
        option: AttackOption,
        view: ActionView,
    ) -> float:
        """Return archetype-specific value not captured by printed base damage."""

        return 0.0

    def decide(self, parsed: ParsedObservation) -> Decision:
        prompt = parsed.actionable_prompt
        snapshot = parsed.snapshot
        if (
            prompt is None
            or snapshot is None
            or snapshot.us is None
            or snapshot.opponent is None
        ):
            raise ValueError("archetype policy requires prompt and snapshot")
        views = build_action_views(parsed, self.cards)
        if not views or not prompt.max_count:
            return Decision(selected_indices=())

        facts = _Facts(self, parsed)
        scores = [facts.score(view) for view in views]
        ranked = sorted(
            range(len(views)),
            key=lambda index: (scores[index], -index),
            reverse=True,
        )
        count = facts.selection_count(scores, ranked)
        selected = tuple(ranked[:count])
        if prompt.validate_selection(selected):
            selected = legal_fallback(prompt)
        return Decision(
            selected_indices=selected,
            ranked_options=tuple(
                RankedOption(
                    choice_index=index,
                    score=scores[index],
                    reason=facts.reason(views[index]),
                )
                for index in ranked
            ),
            diagnostics={
                "ported_from": self.provenance,
                "port_style": "reviewed canonical strategy profile",
                "archetype": self.name,
                "field_counts": dict(facts.field_counts),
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


class _Facts:
    def __init__(
        self,
        policy: ReviewedArchetypePolicy,
        parsed: ParsedObservation,
    ) -> None:
        self.policy = policy
        self.profile = policy.profile
        self.parsed = parsed
        self.prompt = parsed.actionable_prompt
        self.snapshot = parsed.snapshot
        assert self.prompt is not None and self.snapshot is not None
        assert self.snapshot.us is not None
        assert self.snapshot.opponent is not None
        self.me = self.snapshot.us
        self.opponent = self.snapshot.opponent
        self.my_board = tuple(
            pokemon
            for pokemon in (*self.me.active_slots, *self.me.bench)
            if pokemon is not None
        )
        self.opponent_board = tuple(
            pokemon
            for pokemon in (
                *self.opponent.active_slots,
                *self.opponent.bench,
            )
            if pokemon is not None
        )
        self.field_counts: Counter[int] = Counter(
            pokemon.card_id for pokemon in self.my_board
        )
        self.hand_counts: Counter[int] = Counter(
            card.card_id for card in self.me.hand_cards
        )
        self.discard_counts: Counter[int] = Counter(
            card.card_id for card in self.me.discard if card is not None
        )

    def selection_count(
        self,
        scores: list[float],
        ranked: list[int],
    ) -> int:
        minimum = max(0, self.prompt.min_count or 0)
        maximum = min(
            self.prompt.max_count or 0,
            len(self.prompt.options),
        )
        if maximum == 0:
            return 0
        if self.prompt.context in DISCARD_CONTEXTS:
            return minimum
        if self.prompt.context in {
            SelectContext.SETUP_BENCH_POKEMON,
            SelectContext.TO_HAND,
        }:
            positive = sum(scores[index] > 0 for index in ranked[:maximum])
            return min(max(minimum, positive), maximum)
        if minimum == 0 and scores[ranked[0]] <= 0:
            return 0
        return min(max(minimum, 1), maximum)

    def score(self, view: ActionView) -> float:
        option = view.option
        context = self.prompt.context
        if isinstance(option, NumberOption):
            return float(option.number or 0)
        if isinstance(option, YesOption):
            if context == SelectContext.IS_FIRST:
                return 100.0 if self.profile.go_first else 0.0
            if context == SelectContext.MULLIGAN:
                return 0.0
            return 100.0
        if isinstance(option, NoOption):
            if context == SelectContext.IS_FIRST:
                return 0.0 if self.profile.go_first else 100.0
            if context == SelectContext.MULLIGAN:
                return 100.0
            return 0.0
        if context == SelectContext.MAIN:
            return self._main(view)
        if context in DISCARD_CONTEXTS:
            return -self._keep_value(view)
        if context in ACTIVE_CONTEXTS:
            return self._active_value(view)
        if context in BENCH_CONTEXTS:
            return self._bench_value(view)
        if context in ACQUIRE_CONTEXTS:
            return self._card_need(view)
        if context in HEAL_CONTEXTS:
            pokemon = self._pokemon(view)
            return float(pokemon.damage or 0) if pokemon is not None else 0.0
        if context in DAMAGE_CONTEXTS:
            return self._damage_target_value(view)
        if context in {
            SelectContext.ATTACH_FROM,
            SelectContext.ATTACH_TO,
            SelectContext.EFFECT_TARGET,
        }:
            pokemon = self._pokemon(view)
            return self._energy_target_value(pokemon)
        if isinstance(option, AttackOption):
            return self._attack_value(option, view)
        return self._card_need(view)

    def _main(self, view: ActionView) -> float:
        raw_type = view.option.raw_type
        card_id = self._card_id(view)
        if raw_type == int(OptionType.EVOLVE):
            return 9000.0 + self.profile.card_priority.get(card_id or -1, 0)
        if raw_type == int(OptionType.ABILITY):
            return 8500.0 + self.profile.card_priority.get(card_id or -1, 0)
        if raw_type == int(OptionType.PLAY):
            definition = view.subject_definition
            score = 7000.0 + self.profile.play_priority.get(
                card_id or -1,
                self.profile.card_priority.get(card_id or -1, 0),
            )
            if definition is not None and definition.is_pokemon:
                if (
                    self.me.bench_available_slots == 0
                    or (
                        self.field_counts[definition.card_id] >= 2
                        and definition.card_id not in self.profile.attacker_ids
                    )
                ):
                    return -1.0
                score += 300
            if (
                definition is not None
                and definition.is_supporter
                and self.snapshot.turn_usage.supporter_played is True
            ):
                return -1.0
            if (
                definition is not None
                and definition.is_stadium
                and self.snapshot.turn_usage.stadium_played is True
            ):
                return -1.0
            if (
                self._low_deck()
                and card_id is not None
                and card_id not in self.profile.setup_ids
            ):
                score -= 1200
            return score
        if raw_type == int(OptionType.ATTACH):
            target = (
                view.target
                if isinstance(view.target, PokemonInPlay)
                else None
            )
            score = 8000.0 + self._energy_target_value(target)
            score += self.profile.attach_priority.get(
                target.card_id if target is not None else -1,
                0,
            )
            return score
        if isinstance(view.option, AttackOption):
            return 1000.0 + self._attack_value(view.option, view)
        if raw_type == int(OptionType.RETREAT):
            active = self.me.active
            active_value = (
                self.profile.preferred_active.get(active.card_id, 0)
                if active is not None
                else 0
            )
            bench_best = max(
                (
                    self.profile.preferred_active.get(pokemon.card_id, 0)
                    for pokemon in self.me.visible_bench
                ),
                default=0,
            )
            return (
                6500.0
                if self.snapshot.turn_usage.retreated is not True
                and bench_best > active_value
                else -1.0
            )
        if raw_type == int(OptionType.END):
            return 0.0
        return 100.0

    def _attack_value(
        self,
        option: AttackOption,
        view: ActionView,
    ) -> float:
        attack_id = option.attack_id
        score = self.profile.attack_priority.get(attack_id or -1, 100.0)
        attack = next(
            (
                item
                for item in (
                    view.subject_definition.attacks
                    if view.subject_definition is not None
                    else ()
                )
                if item.attack_id == attack_id
            ),
            None,
        )
        damage = attack.base_damage if attack is not None else 0
        defender = self.opponent.active
        if defender is not None and defender.hp is not None:
            score += damage
            if damage >= defender.hp:
                score += 5000 * self._prize_value(defender)
        return score + self.policy.attack_score_adjustment(
            self,
            option,
            view,
        )

    def _active_value(self, view: ActionView) -> float:
        pokemon = self._pokemon(view)
        card_id = self._card_id(view)
        score = self.profile.preferred_active.get(card_id or -1, 0)
        if pokemon is not None:
            score += pokemon.energy_count * 40
            score += pokemon.hp or 0
        return score

    def _bench_value(self, view: ActionView) -> float:
        card_id = self._card_id(view)
        score = self.profile.preferred_bench.get(
            card_id or -1,
            self.profile.card_priority.get(card_id or -1, 0),
        )
        score -= 80 * self.field_counts[card_id or -1]
        return score

    def _card_need(self, view: ActionView) -> float:
        card_id = self._card_id(view)
        if card_id is None:
            return 0.0
        score = self.profile.card_priority.get(card_id, 10.0)
        score -= 60 * self.hand_counts[card_id]
        if card_id in self.profile.setup_ids and self.field_counts[card_id] == 0:
            score += 250
        if (
            card_id in self.profile.energy_card_ids
            and any(
                pokemon.card_id in self.profile.attacker_ids
                and pokemon.energy_count < 2
                for pokemon in self.my_board
            )
        ):
            score += 180
        return score

    def _keep_value(self, view: ActionView) -> float:
        card_id = self._card_id(view)
        if card_id is None:
            return 0.0
        score = self.profile.keep_priority.get(
            card_id,
            self.profile.card_priority.get(card_id, 50.0),
        )
        if self.hand_counts[card_id] > 1:
            score -= 80 * (self.hand_counts[card_id] - 1)
        if (
            card_id in self.profile.energy_card_ids
            and self.hand_counts[card_id] > 1
        ):
            score -= 100
        return score

    def _energy_target_value(
        self,
        pokemon: PokemonInPlay | None,
    ) -> float:
        if pokemon is None:
            return 0.0
        score = self.profile.attach_priority.get(pokemon.card_id, 0)
        score += 250 if pokemon.is_active else 0
        score += 300 if pokemon.card_id in self.profile.attacker_ids else 0
        score -= 90 * pokemon.energy_count
        return score

    def _damage_target_value(self, view: ActionView) -> float:
        pokemon = self._pokemon(view)
        if pokemon is None:
            return 0.0
        score = float(self._prize_value(pokemon) * 1000)
        score += 500 - (pokemon.hp or 500)
        if pokemon.hp is not None and pokemon.hp <= 60:
            score += 1000
        return score

    def _prize_value(self, pokemon: PokemonInPlay) -> int:
        definition = self.policy.cards.get(pokemon.card_id)
        return definition.prize_worth if definition is not None else 1

    def _low_deck(self) -> bool:
        return (
            self.me.deck_count is not None
            and self.me.deck_count <= self.profile.low_deck_threshold
        )

    @staticmethod
    def _pokemon(view: ActionView) -> PokemonInPlay | None:
        for value in (view.target, view.subject):
            if isinstance(value, PokemonInPlay):
                return value
        return None

    @staticmethod
    def _card_id(view: ActionView) -> int | None:
        if view.subject_definition is not None:
            return view.subject_definition.card_id
        if view.subject is not None:
            return view.subject.card_id
        if view.target_definition is not None:
            return view.target_definition.card_id
        if view.target is not None:
            return view.target.card_id
        return None

    def reason(self, view: ActionView) -> str:
        card_id = self._card_id(view)
        definition: CardDefinition | None = (
            self.policy.cards.get(card_id) if card_id is not None else None
        )
        return (
            f"{type(view.option).__name__}; "
            f"card={definition.name if definition else card_id}; "
            f"context={getattr(self.prompt.context, 'name', self.prompt.raw_context)}"
        )


class DragapultTempoPolicy(ReviewedArchetypePolicy):
    name = "dragapult_tempo_notebook"
    provenance = (
        "notebook_splits/zoli800-top-dragapult-ex-tempo-control-agent"
    )
    profile = ArchetypeProfile(
        preferred_active={121: 950, 235: 850, 119: 600, 120: 650},
        preferred_bench={119: 950, 120: 800, 121: 750, 235: 500},
        card_priority={
            119: 900,
            120: 850,
            121: 950,
            235: 700,
            1079: 820,
            1086: 800,
            1121: 780,
            1152: 720,
            1198: 840,
            1210: 760,
            1227: 650,
            2: 700,
            5: 700,
        },
        play_priority={
            1086: 930,
            1079: 940,
            1121: 880,
            1152: 820,
            1198: 900,
            1210: 860,
            1080: 780,
            1120: 540,
            1182: 500,
        },
        attach_priority={121: 700, 120: 550, 119: 500, 235: 50},
        attack_priority={154: 900, 323: 780, 153: 650},
        keep_priority={119: 900, 120: 850, 121: 950, 1079: 800},
        attacker_ids=frozenset({119, 120, 121, 235}),
        setup_ids=frozenset({119, 120, 121}),
        energy_card_ids=frozenset({2, 5}),
        go_first=True,
    )


class KiyotahDragapultPolicy(ReviewedArchetypePolicy):
    """Aggressive Phantom Dive sequencing from Kiyotah's sample agent."""

    name = "kiyotah_dragapult"
    provenance = (
        "notebook_splits/"
        "kiyotah-a-sample-rule-based-agent-dragapult-ex-deck"
    )
    profile = ArchetypeProfile(
        preferred_active={121: 1100, 235: 900, 120: 650, 119: 500},
        preferred_bench={119: 1050, 120: 950, 121: 850, 235: 450},
        card_priority={
            119: 950,
            120: 900,
            121: 1050,
            235: 650,
            1079: 950,
            1086: 900,
            1121: 880,
            1152: 760,
            1198: 980,
            1210: 720,
            1227: 700,
            2: 720,
            5: 720,
        },
        play_priority={
            1198: 1000,
            1079: 980,
            1086: 950,
            1121: 900,
            1152: 820,
            1210: 780,
            1182: 700,
            1120: 620,
        },
        attach_priority={121: 900, 120: 700, 119: 620, 235: 100},
        attack_priority={154: 1100, 153: 700, 323: 650},
        keep_priority={119: 950, 120: 900, 121: 1050, 1198: 900},
        attacker_ids=frozenset({119, 120, 121, 235}),
        setup_ids=frozenset({119, 120, 121}),
        energy_card_ids=frozenset({2, 5}),
        go_first=True,
    )


class IonoEnergyPolicy(ReviewedArchetypePolicy):
    """Build a wide Iono board and scale Voltaic Chain with field Energy."""

    name = "iono_energy"
    provenance = (
        "notebook_splits/"
        "kiyotah-a-sample-rule-based-agent-iono-s-deck"
    )
    profile = ArchetypeProfile(
        preferred_active={265: 1200, 269: 800, 268: 200, 270: 100},
        preferred_bench={268: 1050, 270: 1000, 265: 950, 269: 900, 271: 900},
        card_priority={
            265: 1050,
            268: 900,
            269: 1100,
            270: 880,
            271: 1080,
            1086: 950,
            1097: 820,
            1110: 760,
            1118: 780,
            1121: 850,
            1152: 800,
            1227: 760,
            1233: 920,
            1254: 850,
            4: 900,
        },
        play_priority={
            1086: 980,
            1152: 900,
            1233: 950,
            1254: 930,
            1097: 880,
            1118: 850,
            1110: 820,
            1121: 780,
            1227: 740,
        },
        attach_priority={265: 1800, 271: 1500, 269: 1200, 270: 800, 268: 500},
        attack_priority={363: 1200, 368: 900, 370: 700, 369: 450, 367: 350},
        keep_priority={265: 1050, 269: 1100, 271: 1080, 1233: 900, 4: 850},
        attacker_ids=frozenset({265, 268, 269, 270, 271}),
        setup_ids=frozenset({265, 268, 269, 270, 271}),
        energy_card_ids=frozenset({4}),
        go_first=False,
        low_deck_threshold=6,
    )

    def attack_score_adjustment(
        self,
        facts: _Facts,
        option: AttackOption,
        view: ActionView,
    ) -> float:
        if option.attack_id != 363:  # Voltaic Chain
            return 0.0
        total_energy = sum(pokemon.energy_count for pokemon in facts.my_board)
        extra_damage = 20 * total_energy
        defender = facts.opponent.active
        if (
            defender is not None
            and defender.hp is not None
            and 20 < defender.hp <= 20 + extra_damage
        ):
            extra_damage += 5000 * facts._prize_value(defender)
        return float(extra_damage)


class MegaAbomasnowPolicy(ReviewedArchetypePolicy):
    """Balance discard-powered Kyogre with Hammer-lanche deck density."""

    name = "mega_abomasnow"
    provenance = (
        "notebook_splits/"
        "kiyotah-a-sample-rule-based-agent-mega-abomasnow-ex-deck"
    )
    profile = ArchetypeProfile(
        preferred_active={723: 1150, 721: 1000, 722: 350},
        preferred_bench={722: 1050, 721: 900, 723: 850},
        card_priority={
            721: 900,
            722: 1000,
            723: 1100,
            1121: 850,
            1126: 900,
            1192: 720,
            1227: 760,
            1262: 820,
            3: 850,
        },
        play_priority={
            1126: 980,
            1121: 880,
            1262: 850,
            1227: 780,
            1192: 740,
        },
        attach_priority={723: 1200, 721: 950, 722: 700},
        attack_priority={1046: 1150, 1042: 1050, 1047: 900, 1043: 650},
        keep_priority={722: 1000, 723: 1100, 721: 900, 3: 700},
        attacker_ids=frozenset({721, 722, 723}),
        setup_ids=frozenset({721, 722, 723}),
        energy_card_ids=frozenset({3}),
        go_first=True,
        low_deck_threshold=8,
    )

    def attack_score_adjustment(
        self,
        facts: _Facts,
        option: AttackOption,
        view: ActionView,
    ) -> float:
        attack_id = option.attack_id
        if attack_id == 1042:  # Riptide
            effective_damage = 20 * facts.discard_counts[3]
        elif attack_id == 1046:  # Hammer-lanche
            deck_count = facts.me.deck_count or 0
            if deck_count <= 6:
                return -10000.0
            starting_water = Counter(self.deck)[3]
            visible_water = (
                facts.hand_counts[3]
                + facts.discard_counts[3]
                + sum(
                    pokemon.energy_count
                    for pokemon in facts.my_board
                )
            )
            estimated_water = max(0, starting_water - visible_water)
            expected_hits = min(6, deck_count) * estimated_water / deck_count
            effective_damage = int(100 * expected_hits)
        else:
            return 0.0

        score = float(effective_damage)
        defender = facts.opponent.active
        if (
            defender is not None
            and defender.hp is not None
            and effective_damage >= defender.hp
        ):
            score += 5000 * facts._prize_value(defender)
        return score


class KiyotahMegaLucarioPolicy(ReviewedArchetypePolicy):
    """Simpler multi-attacker Lucario/Hariyama/Solrock sequencing variant."""

    name = "kiyotah_mega_lucario"
    provenance = (
        "notebook_splits/"
        "kiyotah-a-sample-rule-based-agent-mega-lucario-ex-deck"
    )
    profile = ArchetypeProfile(
        preferred_active={678: 1150, 674: 950, 676: 750, 677: 500, 673: 400},
        preferred_bench={677: 1050, 673: 900, 675: 850, 676: 820, 678: 800},
        card_priority={
            673: 850,
            674: 900,
            675: 800,
            676: 850,
            677: 1000,
            678: 1100,
            1102: 850,
            1123: 780,
            1141: 820,
            1142: 920,
            1152: 850,
            1159: 900,
            1182: 760,
            1192: 700,
            1227: 740,
            1252: 680,
            6: 850,
        },
        play_priority={
            1142: 980,
            1152: 900,
            1102: 880,
            1159: 850,
            1141: 820,
            1123: 780,
            1182: 760,
            1227: 720,
            1192: 700,
            1252: 650,
        },
        attach_priority={678: 1200, 674: 1000, 677: 900, 673: 850, 676: 700},
        attack_priority={
            983: 1200,
            982: 1050,
            978: 1000,
            980: 750,
            981: 500,
            979: 450,
        },
        keep_priority={677: 1000, 678: 1100, 674: 900, 1142: 900, 6: 800},
        attacker_ids=frozenset({673, 674, 675, 676, 677, 678}),
        setup_ids=frozenset({673, 674, 675, 676, 677, 678}),
        energy_card_ids=frozenset({6}),
        go_first=True,
    )


class ArchaludonJudgePolicy(ReviewedArchetypePolicy):
    name = "archaludon_judge_notebook"
    provenance = (
        "notebook_splits/"
        "masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie"
    )
    profile = ArchetypeProfile(
        preferred_active={666: 900, 190: 850, 169: 550, 57: 500},
        preferred_bench={169: 950, 190: 850, 57: 450, 666: 350},
        card_priority={
            169: 900,
            190: 950,
            666: 780,
            57: 400,
            1121: 800,
            1152: 760,
            1185: 720,
            1227: 650,
            1244: 600,
            8: 780,
        },
        play_priority={
            1121: 900,
            1152: 850,
            1185: 780,
            1227: 700,
            1244: 650,
            1147: 600,
            1182: 520,
        },
        attach_priority={169: 750, 190: 900, 57: 500, 666: 150},
        attack_priority={253: 900, 224: 850},
        keep_priority={169: 900, 190: 950, 8: 780},
        attacker_ids=frozenset({169, 190, 57}),
        setup_ids=frozenset({169, 190, 666}),
        energy_card_ids=frozenset({8}),
        go_first=False,
    )


class AlakazamHandPolicy(ReviewedArchetypePolicy):
    name = "alakazam_hand_notebook"
    provenance = (
        "notebook_splits/"
        "ryotasueyoshi-rule-based-not-psychic-alakazam-best-5th"
    )
    profile = ArchetypeProfile(
        preferred_active={743: 1000, 742: 700, 741: 650, 305: 350},
        preferred_bench={741: 950, 742: 900, 743: 850, 305: 750, 66: 700},
        card_priority={
            741: 950,
            742: 900,
            743: 1000,
            305: 760,
            66: 720,
            1079: 850,
            1086: 820,
            1152: 800,
            1225: 760,
            1231: 760,
            19: 780,
            5: 680,
        },
        play_priority={
            1086: 930,
            1079: 920,
            1152: 880,
            1225: 820,
            1231: 820,
            1264: 700,
            1182: 600,
            1081: 550,
        },
        attach_priority={743: 900, 742: 780, 741: 720, 66: 420, 305: 350},
        attack_priority={1072: 1000, 1071: 720, 1070: 500},
        keep_priority={741: 900, 742: 900, 743: 1000, 1079: 850},
        attacker_ids=frozenset({741, 742, 743}),
        setup_ids=frozenset({741, 742, 743, 305, 66}),
        energy_card_ids=frozenset({5, 13, 19}),
        go_first=False,
    )


class CrustleWallPolicy(ReviewedArchetypePolicy):
    name = "crustle_wall_notebook"
    provenance = "notebook_splits/biohack44-beating-the-day-2-new"
    profile = ArchetypeProfile(
        preferred_active={345: 1000, 344: 650},
        preferred_bench={344: 950, 345: 900},
        card_priority={
            344: 950,
            345: 1000,
            1086: 850,
            1147: 780,
            1159: 850,
            1212: 700,
            1224: 600,
            1264: 650,
            1: 550,
            11: 600,
            14: 650,
            18: 650,
        },
        play_priority={
            1086: 920,
            1159: 850,
            1147: 820,
            1212: 780,
            1264: 700,
            1224: 600,
        },
        attach_priority={345: 1000, 344: 700},
        attack_priority={479: 900, 478: 800},
        keep_priority={344: 950, 345: 1000, 1159: 900},
        attacker_ids=frozenset({344, 345}),
        setup_ids=frozenset({344, 345}),
        energy_card_ids=frozenset({1, 11, 14, 18}),
        go_first=False,
    )


class CynthiaGarchompPolicy(ReviewedArchetypePolicy):
    name = "cynthia_garchomp_notebook"
    provenance = (
        "notebook_splits/"
        "masamikobayashi-a-sample-cynthia-garchomp-ex-deck"
    )
    profile = ArchetypeProfile(
        preferred_active={341: 850, 381: 1000, 380: 650, 379: 550},
        preferred_bench={379: 950, 380: 900, 381: 850, 341: 700, 342: 720},
        card_priority={
            379: 950,
            380: 900,
            381: 1000,
            341: 760,
            342: 740,
            387: 500,
            1086: 850,
            1142: 820,
            1152: 780,
            1173: 800,
            6: 700,
            20: 720,
        },
        play_priority={
            1086: 930,
            1142: 880,
            1152: 850,
            1173: 800,
            1141: 720,
            1227: 650,
            1182: 600,
        },
        attach_priority={381: 1000, 380: 800, 379: 700, 342: 450},
        attack_priority={532: 1000, 531: 900, 540: 780, 530: 650},
        keep_priority={379: 950, 380: 900, 381: 1000, 1173: 850},
        attacker_ids=frozenset({379, 380, 381, 387}),
        setup_ids=frozenset({379, 380, 381, 341, 342}),
        energy_card_ids=frozenset({6, 20}),
        go_first=False,
    )


class LibraryOutControlPolicy(ReviewedArchetypePolicy):
    name = "library_out_control_notebook"
    provenance = (
        "notebook_splits/"
        "soutasakurai-max-elo-1208-libraryout-w-crustle-great-tusk"
    )
    profile = ArchetypeProfile(
        preferred_active={58: 1000, 345: 950, 607: 800, 344: 600},
        preferred_bench={344: 900, 345: 880, 58: 850, 607: 700},
        card_priority={
            58: 1000,
            344: 900,
            345: 950,
            607: 750,
            1086: 820,
            1122: 760,
            1142: 800,
            1152: 780,
            1185: 900,
            1197: 850,
            1194: 700,
            1204: 700,
            11: 650,
            20: 700,
        },
        play_priority={
            1185: 950,
            1197: 900,
            1086: 880,
            1142: 860,
            1152: 830,
            1122: 800,
            1182: 650,
            1204: 640,
            1247: 600,
        },
        attach_priority={58: 1000, 345: 850, 607: 780, 344: 650},
        attack_priority={62: 1050, 479: 850, 874: 820, 63: 700, 478: 650},
        keep_priority={58: 1000, 344: 900, 345: 950, 1185: 850},
        attacker_ids=frozenset({58, 344, 345, 607}),
        setup_ids=frozenset({58, 344, 345}),
        energy_card_ids=frozenset({11, 20}),
        go_first=False,
        low_deck_threshold=10,
    )


__all__ = [
    "AlakazamHandPolicy",
    "ArchaludonJudgePolicy",
    "ArchetypeProfile",
    "CrustleWallPolicy",
    "CynthiaGarchompPolicy",
    "DragapultTempoPolicy",
    "IonoEnergyPolicy",
    "KiyotahDragapultPolicy",
    "KiyotahMegaLucarioPolicy",
    "LibraryOutControlPolicy",
    "MegaAbomasnowPolicy",
    "ReviewedArchetypePolicy",
]
