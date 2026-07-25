# Extracted from naoto714__en-mega-gengar-ex-outside-the-prize-race.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
770
770
770
770
1058
1058
1058
1059
1059
1059
772
772
833
833
898
898
649
649
649
1086
1086
1086
1086
1079
1079
1079
1079
1122
1122
1122
1152
1152
1121
1097
1118
1123
1123
1157
1247
1230
1230
1231
1231
1225
1225
1227
1227
1182
1194
1194
1194
7
7
7
7
7
7
7
7
7

# %% [notebook cell 3]
# [IPython cell magic] %%writefile main.py
from __future__ import annotations

import math
import os
from collections import defaultdict

from cg.api import (
    AreaType,
    Card,
    CardType,
    Observation,
    OptionType,
    Pokemon,
    SelectContext,
    all_card_data,
    to_observation_class,
)


class C:
    BASIC_DARK_ENERGY = 7

    MARNIES_MORPEKO = 649
    GASTLY = 770
    MEGA_GENGAR_EX = 772
    TOXEL = 833
    PECHARUNT = 898
    HAUNTER = 1058
    GENGAR = 1059

    RARE_CANDY = 1079
    BOXED_ORDER = 1084
    BUDDY_BUDDY_POFFIN = 1086
    ACCOMPANYING_FLUTE = 1091
    NIGHT_STRETCHER = 1097
    ULTRA_BALL = 1121
    POKEGEAR = 1122
    SWITCH = 1123
    ENERGY_RETRIEVAL = 1118
    RESCUE_BOARD = 1157
    POKE_PAD = 1152
    BOSS_ORDERS = 1182
    COLRESS_TENACITY = 1194
    HILDA = 1225
    LILLIES_DETERMINATION = 1227
    GRIMSLEYS_MOVE = 1230
    DAWN = 1231
    NEUTRALIZATION_ZONE = 1247


ATTACK_GASTLY_PETTY_GRUDGE = 1115
ATTACK_MORPEKO_SPIKY_WHEEL = 938
ATTACK_GENGAR_VOID_GALE = 1117
ATTACK_TOXEL_CALL_FOR_FAMILY = 1201
ATTACK_TOXEL_PLAYFUL_KICK = 1202
ATTACK_PECHARUNT_MOCHI_RUSH = 1296
ATTACK_HAUNTER_HAUNT = 1528
ATTACK_GENGAR_MIND_JACK = 1529

LOW_DECK = 7
POKEMON_IDS = {
    C.GASTLY,
    C.HAUNTER,
    C.GENGAR,
    C.MEGA_GENGAR_EX,
    C.TOXEL,
    C.PECHARUNT,
    C.MARNIES_MORPEKO,
}
SUPPORTERS = {
    C.BOSS_ORDERS,
    C.HILDA,
    C.LILLIES_DETERMINATION,
    C.GRIMSLEYS_MOVE,
    C.DAWN,
    C.COLRESS_TENACITY,
}


DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}


def get_card(
    obs: Observation,
    area,
    index: int | None,
    player_index: int | None,
) -> Pokemon | Card | None:
    if obs.current is None or area is None or index is None:
        return None
    try:
        area = AreaType(area)
    except Exception:
        return None
    try:
        player = obs.current.players[
            obs.current.yourIndex if player_index is None else player_index
        ]
        match area:
            case AreaType.DECK:
                return obs.select.deck[index] if obs.select and obs.select.deck else None
            case AreaType.HAND:
                return player.hand[index] if player.hand else None
            case AreaType.DISCARD:
                return player.discard[index]
            case AreaType.ACTIVE:
                return player.active[index]
            case AreaType.BENCH:
                return player.bench[index]
            case AreaType.PRIZE:
                return player.prize[index]
            case AreaType.STADIUM:
                return obs.current.stadium[index]
            case AreaType.LOOKING:
                return obs.current.looking[index] if obs.current.looking else None
            case _:
                return None
    except Exception:
        return None


def field_pokemon(player_state) -> list[tuple[AreaType, int, Pokemon]]:
    out: list[tuple[AreaType, int, Pokemon]] = []
    for idx, pokemon in enumerate(getattr(player_state, "active", []) or []):
        if pokemon is not None:
            out.append((AreaType.ACTIVE, idx, pokemon))
    for idx, pokemon in enumerate(getattr(player_state, "bench", []) or []):
        if pokemon is not None:
            out.append((AreaType.BENCH, idx, pokemon))
    return out


def card_id(card: Card | Pokemon | None) -> int:
    return int(getattr(card, "id", 0) or 0)


def data_for(card: Card | Pokemon | None):
    return card_table.get(card_id(card))


def energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return len(
        getattr(pokemon, "energyCards", None)
        or getattr(pokemon, "energies", None)
        or []
    )


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


class InfiniteShadowPolicy:
    def __init__(self, obs: Observation):
        self.obs = obs
        self.state = obs.current
        self.select = obs.select
        self.context = self.select.context
        self.my_index = self.state.yourIndex
        self.op_index = 1 - self.my_index
        self.me = self.state.players[self.my_index]
        self.opponent = self.state.players[self.op_index]
        self.active = self.me.active[0] if self.me.active else None
        self.op_active = self.opponent.active[0] if self.opponent.active else None
        self.deck_count = int(getattr(self.me, "deckCount", 0) or 0)
        self.op_bench_count = len(
            [p for p in getattr(self.opponent, "bench", []) or [] if p is not None]
        )

        self.field_counts = defaultdict(int)
        self.hand_counts = defaultdict(int)
        self.discard_counts = defaultdict(int)
        self.hand_dark = 0
        self._count_cards()
        self.mega_online = self.field_counts[C.MEGA_GENGAR_EX] > 0
        self.gengar_online = self.field_counts[C.GENGAR] > 0
        self.prepared_haunters = self.field_counts[C.HAUNTER]
        self.ready_gengars = [
            pokemon
            for _, _, pokemon in field_pokemon(self.me)
            if pokemon.id == C.GENGAR and energy_count(pokemon) >= 1
        ]

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        scores = [self._score_option(option) for option in self.select.option]
        ranked = [
            idx
            for idx, _ in sorted(
                enumerate(scores), key=lambda item: item[1], reverse=True
            )
        ]
        positives = [idx for idx in ranked if scores[idx] > 0]
        chosen = positives[: self.select.maxCount]
        if len(chosen) < self.select.minCount:
            for idx in ranked:
                if idx not in chosen:
                    chosen.append(idx)
                if len(chosen) >= self.select.minCount:
                    break
        return chosen[: self.select.maxCount]

    def _count_cards(self) -> None:
        for _, _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in getattr(self.me, "hand", []) or []:
            self.hand_counts[card.id] += 1
            if card.id == C.BASIC_DARK_ENERGY:
                self.hand_dark += 1
        for card in getattr(self.me, "discard", []) or []:
            self.discard_counts[card.id] += 1

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number or 0)
        if option.type == OptionType.YES:
            return 100 if self.context in (SelectContext.IS_FIRST, SelectContext.ACTIVATE) else 5
        if option.type == OptionType.NO:
            return 100 if self.context == SelectContext.MULLIGAN else 0
        if option.type == OptionType.CARD:
            return self._score_card(option)
        if option.type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
            return self._score_energy_option(option)
        if option.type == OptionType.PLAY:
            return self._score_play(option)
        if option.type == OptionType.ATTACH:
            return self._score_attach(option)
        if option.type == OptionType.EVOLVE:
            return self._score_evolve(option)
        if option.type == OptionType.ABILITY:
            return 1200
        if option.type == OptionType.RETREAT:
            return 18000 if self._should_retreat() else -1
        if option.type == OptionType.ATTACK:
            return self._score_attack(option)
        if option.type == OptionType.END:
            return -100
        return 10

    def _score_card(self, option) -> float:
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        if card is None:
            return 0
        if owner == self.op_index and isinstance(card, Pokemon):
            if self.context in (
                SelectContext.SETUP_BENCH_POKEMON,
                SelectContext.TO_BENCH,
                SelectContext.TO_FIELD,
            ):
                return 1000 + max(0, 150 - int(getattr(card, "hp", 0) or 0))
            return self._opponent_target_score(card)

        cid = card.id
        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return self._setup_active_score(cid)
        if self.context in (
            SelectContext.SETUP_BENCH_POKEMON,
            SelectContext.TO_BENCH,
            SelectContext.TO_FIELD,
        ):
            return self._bench_score(cid)
        if self.context in (SelectContext.TO_ACTIVE, SelectContext.SWITCH):
            return self._to_active_score(card)
        if self.context in (SelectContext.TO_HAND, SelectContext.LOOK):
            return self._to_hand_score(cid)
        if self.context in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            return self._evolution_score(cid)
        if self.context in (SelectContext.ATTACH_FROM, SelectContext.ATTACH_TO):
            if isinstance(card, Pokemon):
                return self._attach_target_score(card, option.area)
            return 12500 if cid == C.BASIC_DARK_ENERGY else 20
        if self.context in (SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return self._to_deck_score(cid)
        if self.context in (
            SelectContext.DISCARD,
            SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        ):
            return self._discard_score(cid)
        return self._to_hand_score(cid) * 0.1

    def _score_energy_option(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card is not None and card.id == C.BASIC_DARK_ENERGY:
            return 14000
        return 100

    def _setup_active_score(self, cid: int) -> float:
        if cid == C.TOXEL:
            return 2300
        if cid == C.MARNIES_MORPEKO:
            return 2200
        if cid == C.PECHARUNT:
            return 1900
        if cid == C.GASTLY:
            return 1500
        return 50

    def _bench_score(self, cid: int) -> float:
        if cid == C.MEGA_GENGAR_EX:
            return 30000 if not self.mega_online else 1200
        if cid == C.GENGAR:
            return 27000 if not self.gengar_online else 17500
        if cid == C.GASTLY:
            count = self.field_counts[C.GASTLY] + self.field_counts[C.HAUNTER]
            return 2400 if count < 3 else 400
        if cid == C.HAUNTER:
            return 2100 if self.prepared_haunters < 2 else 300
        if cid == C.TOXEL:
            return 1700 if self.field_counts[cid] < 1 else 180
        if cid == C.PECHARUNT:
            return 1350 if self.field_counts[cid] < 1 and self.mega_online else 140
        if cid == C.MARNIES_MORPEKO:
            return 1650 if self.field_counts[cid] < 1 else 180
        return self._to_hand_score(cid)

    def _to_active_score(self, card: Card | Pokemon) -> float:
        if not isinstance(card, Pokemon):
            return 0
        cid = card.id
        if cid == C.GENGAR and energy_count(card) >= 1:
            return 26000
        if cid == C.TOXEL and energy_count(card) >= 1 and self.state.turn <= 2:
            return 15000
        if cid == C.PECHARUNT:
            return 9000 if self.mega_online else 4000
        if cid == C.MARNIES_MORPEKO:
            return 12000
        if cid == C.HAUNTER and energy_count(card) >= 1:
            return 6500
        if cid == C.GASTLY:
            return 2800
        if cid == C.MEGA_GENGAR_EX:
            return 100
        return 800

    def _to_hand_score(self, cid: int) -> float:
        base = 120 - self.hand_counts[cid] * 20
        if cid == C.MEGA_GENGAR_EX:
            return base + (2700 if not self.mega_online else 500)
        if cid == C.GENGAR:
            return base + (2500 if not self.gengar_online else 1300)
        if cid == C.HAUNTER:
            return base + (2200 if self.prepared_haunters < 2 else 500)
        if cid == C.GASTLY:
            count = self.field_counts[C.GASTLY] + self.field_counts[C.HAUNTER]
            return base + (2100 if count < 3 else 350)
        if cid == C.MARNIES_MORPEKO:
            return base + (1500 if self.field_counts[cid] < 1 else 200)
        if cid == C.BASIC_DARK_ENERGY:
            return base + (1900 if self.hand_dark < 2 else 650)
        if cid == C.GRIMSLEYS_MOVE:
            return base + (2300 if not self.mega_online or not self.gengar_online else 550)
        if cid == C.DAWN:
            return base + (2450 if not self.mega_online or self.prepared_haunters < 2 else 500)
        if cid == C.RARE_CANDY:
            return base + (2150 if not self.mega_online or not self.gengar_online else 500)
        if cid == C.NEUTRALIZATION_ZONE:
            return base + (2400 if not self._neutralization_zone_in_play() else 300)
        if cid == C.RESCUE_BOARD:
            return base + 1150
        if cid in SUPPORTERS:
            return base + 850
        if cid in (C.POKE_PAD, C.POKEGEAR, C.BUDDY_BUDDY_POFFIN, C.ULTRA_BALL):
            return base + 950
        return base

    def _evolution_score(self, cid: int) -> float:
        if cid == C.MEGA_GENGAR_EX:
            return 29000 if not self.mega_online else 3000
        if cid == C.GENGAR:
            return 27500
        if cid == C.HAUNTER:
            return 23500 if self.prepared_haunters < 2 else 9000
        return self._to_hand_score(cid)

    def _to_deck_score(self, cid: int) -> float:
        if cid in (C.GASTLY, C.HAUNTER, C.GENGAR, C.MEGA_GENGAR_EX):
            return 1600
        if cid == C.BASIC_DARK_ENERGY:
            return 1500
        return 100

    def _discard_score(self, cid: int) -> float:
        if cid == C.BASIC_DARK_ENERGY:
            return 500 if self.hand_dark >= 3 else -500
        if cid in (C.PECHARUNT, C.TOXEL, C.MARNIES_MORPEKO) and self.field_counts[cid] >= 1:
            return 850
        if cid in (C.POKEGEAR, C.BUDDY_BUDDY_POFFIN) and self._rotation_online():
            return 700
        if cid in SUPPORTERS and self.hand_counts[cid] > 1:
            return 620
        if cid in (C.GASTLY, C.HAUNTER, C.GENGAR, C.MEGA_GENGAR_EX, C.RARE_CANDY, C.NEUTRALIZATION_ZONE):
            return -1600
        return 180

    def _score_play(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 0
        cid = card.id
        data = data_for(card)
        bench_free = getattr(self.me, "benchMax", 5) - len(getattr(self.me, "bench", []) or [])
        if data and data.cardType == CardType.POKEMON:
            if bench_free <= 0:
                return -1
            return 18000 + self._bench_score(cid)

        if cid == C.NEUTRALIZATION_ZONE:
            return 28500 if not self._neutralization_zone_in_play() else 1500
        if cid == C.RARE_CANDY:
            has_basic = self.field_counts[C.GASTLY] > 0
            has_stage2 = self.hand_counts[C.MEGA_GENGAR_EX] + self.hand_counts[C.GENGAR] > 0
            return 26000 if has_basic and has_stage2 else -1
        if cid == C.BUDDY_BUDDY_POFFIN:
            if self.deck_count <= LOW_DECK or self.field_counts[C.GASTLY] >= 3:
                return -1
            return 24800
        if cid == C.POKEGEAR:
            if self.deck_count <= LOW_DECK or self._rotation_online():
                return -1
            return 24000
        if cid == C.POKE_PAD:
            if self.deck_count <= LOW_DECK and self._rotation_online():
                return -1
            return 23800 if not self.gengar_online or self.prepared_haunters < 2 else 5400
        if cid == C.ULTRA_BALL:
            if self.deck_count <= LOW_DECK and self._rotation_online():
                return -1
            return 23000 if not self.mega_online or not self.gengar_online else 4500
        if cid == C.ACCOMPANYING_FLUTE:
            return 25200 if self._flute_shortens_ko() else -1
        if cid == C.BOXED_ORDER:
            setup_missing = not self.mega_online or not self.gengar_online
            return 24200 if self.state.turn <= 2 and setup_missing and not self._can_attack_now() else -1
        if cid == C.NIGHT_STRETCHER:
            return 22600 if self._has_recovery_target() else -1
        if cid == C.ENERGY_RETRIEVAL:
            return 22000 if self.discard_counts[C.BASIC_DARK_ENERGY] >= 2 and self.hand_dark == 0 else -1
        if cid == C.SWITCH:
            return 21800 if self._should_retreat() else -1
        if cid == C.RESCUE_BOARD:
            return 20500 if self.active and self.active.id != C.GENGAR and not getattr(self.active, "tools", []) else -1
        if cid == C.GRIMSLEYS_MOVE:
            if self.state.supporterPlayed or self.deck_count <= LOW_DECK:
                return -1
            return 24000 if not self.mega_online or not self.gengar_online else 4800
        if cid == C.DAWN:
            if self.state.supporterPlayed or self.deck_count <= LOW_DECK:
                return -1
            return 27000 if not self.mega_online or not self.gengar_online or self.prepared_haunters < 2 else 5200
        if cid == C.COLRESS_TENACITY:
            if self.state.supporterPlayed or self.deck_count <= LOW_DECK:
                return -1
            return 27800 if not self._neutralization_zone_in_play() else 4200
        if cid == C.HILDA:
            if self.state.supporterPlayed or self.deck_count <= LOW_DECK:
                return -1
            return 25000 if not self.mega_online or not self.gengar_online or self.hand_dark == 0 else 5200
        if cid == C.LILLIES_DETERMINATION:
            if self.state.supporterPlayed or self.deck_count <= 12:
                return -1
            setup_missing = not self.mega_online or not self.gengar_online
            return 23500 if setup_missing and len(getattr(self.me, "hand", []) or []) <= 5 else -1
        if cid == C.BOSS_ORDERS:
            if self.state.supporterPlayed or not self._active_gengar_ready():
                return -1
            return 20800 if self._best_bench_target_score() > self._opponent_target_score(self.op_active) + 700 else -1
        return 500

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        target = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or target is None:
            return 0
        if card.id == C.BASIC_DARK_ENERGY:
            return 10000 + self._attach_target_score(target, option.inPlayArea)
        if card.id == C.RESCUE_BOARD:
            if target.id in (C.TOXEL, C.PECHARUNT, C.GASTLY, C.HAUNTER) and not getattr(target, "tools", []):
                return 12500
            return -1
        return 100

    def _attach_target_score(self, pokemon: Pokemon, area) -> float:
        count = energy_count(pokemon)
        if pokemon.id == C.GENGAR and count == 0:
            return 9000 + (1200 if area == AreaType.ACTIVE or area == int(AreaType.ACTIVE) else 0)
        if pokemon.id == C.TOXEL and count == 0 and self.state.turn <= 2 and not self.gengar_online:
            return 5800
        if pokemon.id == C.HAUNTER and count == 0 and not self.gengar_online:
            return 2400
        if pokemon.id == C.PECHARUNT and count == 0:
            return 1000
        if pokemon.id == C.MEGA_GENGAR_EX:
            return -500
        return 100

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        target = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or target is None:
            return 0
        if card.id == C.MEGA_GENGAR_EX and target.id in (C.GASTLY, C.HAUNTER):
            return 30000 if not self.mega_online else 2500
        if card.id == C.GENGAR and target.id in (C.GASTLY, C.HAUNTER):
            return 28800
        if card.id == C.HAUNTER and target.id == C.GASTLY:
            return 26500 if self.prepared_haunters < 2 else 13000
        return 300

    def _score_attack(self, option) -> float:
        if option.attackId == ATTACK_GENGAR_MIND_JACK:
            damage = 10 + self.op_bench_count * 30
            score = 28000 + damage * 4
            if self.op_active is not None and self.op_active.hp <= damage:
                score += 5000 + prize_count(self.op_active) * 1200
            return score
        if option.attackId == ATTACK_TOXEL_CALL_FOR_FAMILY:
            missing = max(0, 3 - self.field_counts[C.GASTLY])
            return 21000 if self.state.turn <= 2 and missing > 0 and self.deck_count > LOW_DECK else 1800
        if option.attackId == ATTACK_HAUNTER_HAUNT:
            return 8500
        if option.attackId == ATTACK_PECHARUNT_MOCHI_RUSH:
            return 6200
        if option.attackId == ATTACK_MORPEKO_SPIKY_WHEEL:
            return 5000
        if option.attackId == ATTACK_GENGAR_VOID_GALE:
            return 4800
        if option.attackId in (ATTACK_GASTLY_PETTY_GRUDGE, ATTACK_TOXEL_PLAYFUL_KICK):
            return 2500
        return 1000

    def _neutralization_zone_in_play(self) -> bool:
        return any(
            card is not None and card.id == C.NEUTRALIZATION_ZONE
            for card in getattr(self.state, "stadium", []) or []
        )

    def _rotation_online(self) -> bool:
        return self.mega_online and self.gengar_online and (
            self.prepared_haunters >= 1 or self.field_counts[C.GENGAR] >= 2
        )

    def _active_gengar_ready(self) -> bool:
        return bool(
            self.active and self.active.id == C.GENGAR and energy_count(self.active) >= 1
        )

    def _can_attack_now(self) -> bool:
        return any(option.type == OptionType.ATTACK for option in self.select.option or [])

    def _should_retreat(self) -> bool:
        if not self.ready_gengars:
            return False
        return not self._active_gengar_ready()

    def _mind_jack_damage(self, bench_count: int) -> int:
        return 10 + max(0, min(5, bench_count)) * 30

    def _flute_shortens_ko(self) -> bool:
        if not self._active_gengar_ready() or self.op_active is None or self.op_bench_count >= 5:
            return False
        hp = max(1, int(getattr(self.op_active, "hp", 0) or 0))
        before = self._mind_jack_damage(self.op_bench_count)
        after = self._mind_jack_damage(self.op_bench_count + 1)
        return math.ceil(hp / after) < math.ceil(hp / before)

    def _opponent_target_score(self, pokemon: Pokemon | None) -> float:
        if pokemon is None:
            return 0
        hp = int(getattr(pokemon, "hp", 0) or 0)
        damage = self._mind_jack_damage(self.op_bench_count)
        hits = math.ceil(max(1, hp) / max(1, damage))
        score = prize_count(pokemon) * 1900 + energy_count(pokemon) * 250
        score += max(0, 5 - hits) * 1300
        data = data_for(pokemon)
        if data and data.megaEx:
            score += 1700
        elif data and data.ex:
            score += 900
        return score

    def _best_bench_target_score(self) -> float:
        return max(
            (self._opponent_target_score(p) for p in getattr(self.opponent, "bench", []) or [] if p is not None),
            default=0,
        )

    def _has_recovery_target(self) -> bool:
        return any(
            self.discard_counts[cid] > 0
            for cid in (C.GASTLY, C.HAUNTER, C.GENGAR, C.MEGA_GENGAR_EX, C.BASIC_DARK_ENERGY)
        )


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return list(my_deck)
    return InfiniteShadowPolicy(obs).choose()


_DIAG = {"calls": 0, "fallback": 0, "last_error": ""}


def _select_from_raw(obs_dict):
    if isinstance(obs_dict, dict):
        return obs_dict.get("select")
    return getattr(obs_dict, "select", None)


def _field(obj, name, default=None):
    if isinstance(obj, dict):
        return obj.get(name, default)
    return getattr(obj, name, default)


def _as_int(value, default=0) -> int:
    try:
        return int(value)
    except Exception:
        return default


def _fallback_selection(obs_dict) -> list[int]:
    select = _select_from_raw(obs_dict)
    if not select:
        return list(my_deck)
    options = _field(select, "option", []) or []
    n_options = len(options)
    min_count = max(0, _as_int(_field(select, "minCount", 0), 0))
    max_count = max(0, _as_int(_field(select, "maxCount", min_count), min_count))
    limit = min(max_count, n_options)
    if limit <= 0:
        return []
    return list(range(min(min_count, limit)))


def _normalize_selection(selection, obs_dict) -> list[int]:
    select = _select_from_raw(obs_dict)
    if not select:
        return list(my_deck)
    options = _field(select, "option", []) or []
    n_options = len(options)
    min_count = max(0, _as_int(_field(select, "minCount", 0), 0))
    max_count = max(0, _as_int(_field(select, "maxCount", min_count), min_count))
    limit = min(max_count, n_options)
    if limit <= 0:
        return []

    cleaned: list[int] = []
    seen: set[int] = set()
    if isinstance(selection, list):
        for idx in selection:
            if not isinstance(idx, int) or idx in seen or idx < 0 or idx >= n_options:
                continue
            cleaned.append(idx)
            seen.add(idx)
            if len(cleaned) >= limit:
                break
    target_count = min(min_count, limit)
    if len(cleaned) < target_count:
        for idx in range(n_options):
            if idx in seen:
                continue
            cleaned.append(idx)
            seen.add(idx)
            if len(cleaned) >= target_count:
                break
    return cleaned[:limit]


def agent(obs_dict: dict) -> list[int]:
    _DIAG["calls"] += 1
    try:
        selection = _policy_agent(obs_dict)
    except Exception as exc:
        _DIAG["fallback"] += 1
        _DIAG["last_error"] = f"{type(exc).__name__}: {exc}"
        return _fallback_selection(obs_dict)

    normalized = _normalize_selection(selection, obs_dict)
    if normalized != selection:
        _DIAG["fallback"] += 1
    return normalized
