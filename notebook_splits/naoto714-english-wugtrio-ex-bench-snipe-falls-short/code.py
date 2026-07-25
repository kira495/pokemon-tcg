# Extracted from naoto714__english-wugtrio-ex-bench-snipe-falls-short.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
50
50
50
50
52
52
52
52
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
3
1086
1086
1086
1086
1121
1121
1121
1121
1082
1127
1127
1118
1118
1118
1118
1097
1097
1184
1184
1119
1119
1119
1225
1225
1225
1225
1189
1189
1192
1192
1239
1239

# %% [notebook cell 3]
# [IPython cell magic] %%writefile main.py
from __future__ import annotations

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
    WIGLETT = 50
    WUGTRIO_EX = 52
    FINIZEN = 105
    PALAFIN = 51
    KYOGRE = 721
    BASIC_WATER_ENERGY = 3

    BUDDY_BUDDY_POFFIN = 1086
    HYPER_AROMA = 1082
    NIGHT_STRETCHER = 1097
    ENERGY_RETRIEVAL = 1118
    ENERGY_SEARCH = 1119
    ULTRA_BALL = 1121
    TERA_ORB = 1127
    LANAS_AID = 1184
    SALVATORE = 1189
    CARMINE = 1192
    LARRYS_SKILL = 1206
    HILDA = 1225
    NAVEEN = 1239


ATTACK_WIGLETT_LUCKY_FIND = 49
ATTACK_PALAFIN_VANGUARD_PUNCH = 51
ATTACK_WUGTRIO_TRICOLOR_PUMP = 53
ATTACK_WUGTRIO_NUMBING_HOLD = 54
ATTACK_KYOGRE_RIPTIDE = 1042

LOW_DECK_COUNT = 8

PRIORITY_IDS = {
    # Alakazam
    741: 1500,  # Abra
    109: 1450,  # Abra
    742: 1700,  # Kadabra
    858: 900,  # Psyduck
    343: 750,  # Shaymin
    # Lucario/Hariyama
    677: 1650,  # Riolu
    333: 1450,
    974: 1450,
    673: 1500,  # Makuhita
    # Dragapult
    120: 1750,  # Drakloak
    119: 1600,  # Dreepy
    235: 650,  # Budew
    # Starmie/Froslass/water setup targets
    1030: 1550,  # Staryu
    360: 1550,  # Misty's Staryu
    105: 1400,  # Finizen
    206: 800,  # Feebas
    103: 1450,  # Snorunt
    860: 1450,  # Snorunt
    104: 1350,  # Froslass
    361: 1250,  # Misty's Starmie
    # Crustle / Hop setup
    344: 1300,  # Dwebble
    532: 1200,
    878: 1150,  # Hop's Phantump
    879: 1050,  # Hop's Trevenant
    305: 700,  # Dunsparce
}

POKEMON_RECOVERY_IDS = {C.WIGLETT, C.WUGTRIO_EX, C.FINIZEN, C.PALAFIN, C.KYOGRE}
SEARCH_ITEM_IDS = {C.BUDDY_BUDDY_POFFIN, C.HYPER_AROMA, C.ULTRA_BALL, C.TERA_ORB}
SUPPORTER_IDS = {C.HILDA, C.LARRYS_SKILL, C.CARMINE, C.NAVEEN, C.LANAS_AID, C.SALVATORE}

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}


class SnipePlan:
    def __init__(self, target: int = -1, discard_count: int = 0, score: float = -1.0):
        self.target = target
        self.discard_count = discard_count
        self.score = score

    @property
    def damage(self) -> int:
        return self.discard_count * 60


pre_turn = -1
last_tricolor_plan = {"turn": -1, "target": -1, "discard_count": 0}


def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    player = obs.current.players[player_index]
    match area:
        case AreaType.DECK:
            return obs.select.deck[index]
        case AreaType.HAND:
            return player.hand[index]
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
            return obs.current.looking[index]
        case _:
            return None


def field_pokemon(player_state) -> list[tuple[int, Pokemon]]:
    out: list[tuple[int, Pokemon]] = []
    for pokemon in player_state.active:
        if pokemon is not None:
            out.append((0, pokemon))
    for idx, pokemon in enumerate(player_state.bench):
        if pokemon is not None:
            out.append((idx + 1, pokemon))
    return out


def energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return len(getattr(pokemon, "energyCards", None) or getattr(pokemon, "energies", []) or [])


def is_energy_card(card: Card | Pokemon | None) -> bool:
    if card is None:
        return False
    data = card_table.get(card.id)
    if data is None:
        return False
    return data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY)


def prize_count(pokemon: Pokemon) -> int:
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    return max(0, count)


def is_bench_protected(pokemon: Pokemon, board_index: int) -> bool:
    data = card_table.get(pokemon.id)
    return board_index > 0 and bool(data and data.tera)


class WugtrioPolicy:
    def __init__(self, obs: Observation):
        self.obs = obs
        self.state = obs.current
        self.select = obs.select
        self.context = self.select.context
        self.my_index = self.state.yourIndex
        self.op_index = 1 - self.my_index
        self.me = self.state.players[self.my_index]
        self.opponent = self.state.players[self.op_index]

        self.field_counts = defaultdict(int)
        self.hand_counts = defaultdict(int)
        self.discard_counts = defaultdict(int)
        self.hand_energy_count = 0
        self.can_attack = False
        self.can_retreat_or_switch = False
        self.can_use_tricolor = False
        self.can_use_numbing = False

        self._count_cards()
        self._scan_main_options()
        self.tricolor_plan = self._plan_tricolor()

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        if self._is_tricolor_discard_context():
            return self._choose_tricolor_discards()

        scores = [self._score_option(option) for option in self.select.option]
        ranked = [i for i, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        self._remember_tricolor_attack(ranked)
        return ranked[: self.select.maxCount]

    def _count_cards(self) -> None:
        for _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in self.me.hand:
            self.hand_counts[card.id] += 1
            if is_energy_card(card):
                self.hand_energy_count += 1
        for card in self.me.discard:
            self.discard_counts[card.id] += 1

    def _scan_main_options(self) -> None:
        if self.context != SelectContext.MAIN:
            return
        for option in self.select.option:
            if option.type == OptionType.ATTACK:
                self.can_attack = True
                if option.attackId == ATTACK_WUGTRIO_TRICOLOR_PUMP:
                    self.can_use_tricolor = True
                elif option.attackId == ATTACK_WUGTRIO_NUMBING_HOLD:
                    self.can_use_numbing = True
            elif option.type in (OptionType.RETREAT,):
                self.can_retreat_or_switch = True
            elif option.type == OptionType.PLAY:
                card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
                if card and card.id in (1123, 1107, 1203):
                    self.can_retreat_or_switch = True

    def _my_board(self) -> list[Pokemon | None]:
        return self.me.active + self.me.bench

    def _opponent_board(self) -> list[Pokemon | None]:
        return self.opponent.active + self.opponent.bench

    def _active(self) -> Pokemon | None:
        return self.me.active[0] if self.me.active else None

    def _has_ready_wugtrio(self) -> bool:
        return any(
            pokemon is not None and pokemon.id == C.WUGTRIO_EX and energy_count(pokemon) >= 1
            for pokemon in self._my_board()
        )

    def _plan_tricolor(self) -> SnipePlan:
        max_discards = min(3, self.hand_energy_count)
        if max_discards <= 0:
            return SnipePlan()

        best = SnipePlan()
        for board_index, pokemon in enumerate(self._opponent_board()):
            if pokemon is None or is_bench_protected(pokemon, board_index):
                continue
            needed = min(3, max(1, (pokemon.hp + 59) // 60))
            if needed > max_discards:
                continue
            damage = needed * 60
            score = self._target_score(pokemon, board_index, damage, needed)
            if score > best.score:
                best = SnipePlan(target=board_index, discard_count=needed, score=score)

        if best.target < 0 and max_discards >= 3:
            for board_index, pokemon in enumerate(self._opponent_board()):
                if pokemon is None or is_bench_protected(pokemon, board_index):
                    continue
                score = self._target_score(pokemon, board_index, 180, 3) - 700
                if score > best.score:
                    best = SnipePlan(target=board_index, discard_count=3, score=score)
        return best

    def _active_tricolor_plan(self) -> SnipePlan:
        if last_tricolor_plan["turn"] == self.state.turn and last_tricolor_plan["discard_count"] > 0:
            return SnipePlan(
                target=last_tricolor_plan["target"],
                discard_count=last_tricolor_plan["discard_count"],
                score=self.tricolor_plan.score,
            )
        return self.tricolor_plan

    def _target_score(self, pokemon: Pokemon, board_index: int, damage: int, discard_count: int) -> float:
        priority = PRIORITY_IDS.get(pokemon.id, 0)
        can_ko = pokemon.hp <= damage
        prizes = prize_count(pokemon)
        score = priority
        score += prizes * 450
        score += 240 if board_index > 0 else 100
        score += min(180, pokemon.hp)
        score += energy_count(pokemon) * 130
        if can_ko:
            score += 2200 + prizes * 700
            score -= (discard_count - 1) * 120
        else:
            score += (damage / max(1, pokemon.hp)) * 500
            score -= 600
        data = card_table.get(pokemon.id)
        if data and data.stage1:
            score += 220
        if data and data.stage2:
            score += 100
        if board_index > 0 and priority == 0 and not can_ko:
            score -= 400
        return score

    def _should_use_numbing(self) -> bool:
        active = self._active()
        op_active = self.opponent.active[0] if self.opponent.active else None
        if active is None or active.id != C.WUGTRIO_EX or energy_count(active) < 2 or op_active is None:
            return False
        if self.tricolor_plan.score >= 2600:
            return False
        return op_active.hp <= 140 or self.hand_energy_count <= 1

    def _is_tricolor_discard_context(self) -> bool:
        if last_tricolor_plan["turn"] != self.state.turn or last_tricolor_plan["discard_count"] <= 0:
            return False
        if self.context in (
            SelectContext.DISCARD,
            SelectContext.DISCARD_ENERGY_CARD,
            SelectContext.DISCARD_ENERGY,
        ):
            return any(self._option_is_hand_energy(option) for option in self.select.option)
        return False

    def _option_is_hand_energy(self, option) -> bool:
        if option.type == OptionType.CARD:
            card = get_card(self.obs, option.area, option.index, option.playerIndex)
            return option.playerIndex == self.my_index and option.area == AreaType.HAND and is_energy_card(card)
        if option.type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
            return True
        return False

    def _choose_tricolor_discards(self) -> list[int]:
        needed = min(
            int(last_tricolor_plan["discard_count"]),
            int(self.select.maxCount),
            len(self.select.option),
        )
        energy_options = [idx for idx, option in enumerate(self.select.option) if self._option_is_hand_energy(option)]
        if not energy_options or needed <= 0:
            return []
        return energy_options[:needed]

    def _remember_tricolor_attack(self, ranked: list[int]) -> None:
        if self.context != SelectContext.MAIN or not ranked:
            return
        option = self.select.option[ranked[0]]
        if option.type == OptionType.ATTACK and option.attackId == ATTACK_WUGTRIO_TRICOLOR_PUMP:
            last_tricolor_plan["turn"] = self.state.turn
            last_tricolor_plan["target"] = self.tricolor_plan.target
            last_tricolor_plan["discard_count"] = self.tricolor_plan.discard_count

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return option.number
        if option.type == OptionType.YES:
            return 100 if self.context == SelectContext.IS_FIRST else 1
        if option.type == OptionType.NO:
            return 0
        if option.type == OptionType.CARD:
            return self._score_card_choice(option)
        if option.type == OptionType.PLAY:
            return self._score_play(option)
        if option.type == OptionType.ATTACH:
            return self._score_attach(option)
        if option.type == OptionType.EVOLVE:
            return self._score_evolve(option)
        if option.type == OptionType.RETREAT:
            return 7000 if self._should_retreat() else -1
        if option.type == OptionType.ATTACK:
            return self._score_attack(option)
        if option.type == OptionType.END:
            return 1
        return 0

    def _score_card_choice(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, option.playerIndex)
        if card is None:
            return 0

        if option.playerIndex != self.my_index and isinstance(card, Pokemon):
            plan = self._active_tricolor_plan()
            damage = max(60, plan.damage)
            return self._target_score(card, self._option_board_index(option), damage, max(1, plan.discard_count))

        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if isinstance(card, Pokemon):
                if option.playerIndex == self.my_index:
                    return self._active_choice_score(option, card)
                plan = self._active_tricolor_plan()
                return 10000 if self._option_board_index(option) == plan.target else 0

        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            if card.id == C.WIGLETT:
                return 1000
            if card.id == C.FINIZEN:
                return 700
            if card.id == C.KYOGRE:
                return 250
            return 0

        if self.context == SelectContext.SETUP_BENCH_POKEMON:
            if card.id == C.WIGLETT:
                return 900 - self.field_counts[C.WIGLETT] * 120
            if card.id == C.FINIZEN:
                return 780 - self.field_counts[C.FINIZEN] * 130
            if card.id == C.KYOGRE:
                return 180 if self.field_counts[C.KYOGRE] == 0 else 20
            return 0

        if self.context == SelectContext.TO_BENCH:
            if card.id == C.WIGLETT:
                return 900 if self.field_counts[C.WIGLETT] < 3 else 250
            if card.id == C.FINIZEN:
                return 760 if self.field_counts[C.FINIZEN] < 2 else 120
            if card.id == C.KYOGRE:
                return 210 if self.field_counts[C.KYOGRE] < 1 else 30
            return 0

        if self.context == SelectContext.TO_HAND:
            return self._to_hand_score(card)

        if self.context in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            if card.id == C.WUGTRIO_EX:
                return 1200
            if card.id == C.PALAFIN:
                return 950
            return self._to_hand_score(card)

        if self.context == SelectContext.ATTACH_FROM and isinstance(card, Pokemon):
            return self._attach_target_score(card, option.area == AreaType.ACTIVE)

        if self.context in (SelectContext.DISCARD, SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return self._discard_or_deck_score(card, discard=self.context == SelectContext.DISCARD)

        return 0

    def _option_board_index(self, option) -> int:
        if getattr(option, "area", None) == AreaType.ACTIVE or getattr(option, "inPlayArea", None) == AreaType.ACTIVE:
            return 0
        return getattr(option, "index", getattr(option, "inPlayIndex", 0)) + 1

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        base = 200 - self.hand_counts[card.id] * 40
        if card.id == C.WUGTRIO_EX:
            return base + (900 if self.field_counts[C.WIGLETT] > self.field_counts[C.WUGTRIO_EX] else 350)
        if card.id == C.WIGLETT:
            return base + (760 if self.field_counts[C.WIGLETT] < 3 else 80)
        if card.id == C.PALAFIN:
            return base + (650 if self.field_counts[C.FINIZEN] > self.field_counts[C.PALAFIN] else 100)
        if card.id == C.FINIZEN:
            return base + (520 if self.field_counts[C.FINIZEN] < 2 else 60)
        if card.id == C.BASIC_WATER_ENERGY:
            return base + (850 if self.hand_energy_count < 3 else 250)
        if card.id == C.KYOGRE:
            return base + (320 if self.field_counts[C.KYOGRE] == 0 else 60)
        if card.id in SEARCH_ITEM_IDS:
            return base + 260
        if card.id in (C.ENERGY_RETRIEVAL, C.ENERGY_SEARCH):
            return base + 420
        if card.id in SUPPORTER_IDS:
            return base + 230
        return base

    def _discard_or_deck_score(self, card: Card | Pokemon, discard: bool) -> float:
        if discard:
            if card.id == C.BASIC_WATER_ENERGY:
                return 620 if self.hand_energy_count >= 4 or self.discard_counts[C.ENERGY_RETRIEVAL] == 0 else 160
            if card.id in (C.CARMINE, C.NAVEEN, C.LARRYS_SKILL) and self.hand_counts[card.id] > 1:
                return 520
            if card.id == C.ENERGY_SEARCH and self.hand_energy_count >= 2:
                return 460
            if card.id in (C.WUGTRIO_EX, C.WIGLETT):
                return -100
            return 180
        if card.id in POKEMON_RECOVERY_IDS:
            return 700
        if card.id == C.BASIC_WATER_ENERGY:
            return 500
        return 120

    def _score_play(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 0
        data = card_table[card.id]
        if data.cardType == CardType.POKEMON:
            return self._score_play_pokemon(card)
        return self._score_play_trainer(card)

    def _score_play_pokemon(self, card: Card) -> float:
        bench_free = self.me.benchMax - len(self.me.bench)
        if bench_free <= 0:
            return -1
        if card.id == C.WIGLETT:
            return 20500 + max(0, 3 - self.field_counts[C.WIGLETT]) * 300
        if card.id == C.FINIZEN:
            return 20300 + max(0, 2 - self.field_counts[C.FINIZEN]) * 220
        if card.id == C.KYOGRE:
            return 20200 if self.field_counts[C.KYOGRE] == 0 else 200
        return 100

    def _score_play_trainer(self, card: Card) -> float:
        if card.id == C.BUDDY_BUDDY_POFFIN:
            if self.field_counts[C.WIGLETT] < 3 and not self._low_deck(2):
                return 19000
            return -1
        if card.id == C.HYPER_AROMA:
            if self.field_counts[C.WIGLETT] > self.field_counts[C.WUGTRIO_EX] and self.hand_counts[C.WUGTRIO_EX] < 2:
                return 18800
            if self.field_counts[C.FINIZEN] > self.field_counts[C.PALAFIN] and self.hand_counts[C.PALAFIN] == 0:
                return 15000
            return 3000
        if card.id == C.TERA_ORB:
            if self.field_counts[C.WIGLETT] > self.field_counts[C.WUGTRIO_EX] and self.hand_counts[C.WUGTRIO_EX] == 0:
                return 18000
            return 5000
        if card.id == C.ULTRA_BALL:
            if self.hand_counts[C.WUGTRIO_EX] == 0 and self.field_counts[C.WIGLETT] > self.field_counts[C.WUGTRIO_EX]:
                return 17600
            if self.hand_counts[C.PALAFIN] == 0 and self.field_counts[C.FINIZEN] > self.field_counts[C.PALAFIN]:
                return 13500
            if self.field_counts[C.KYOGRE] == 0 and self.hand_counts[C.KYOGRE] == 0:
                return 6500
            return 2500
        if card.id == C.ENERGY_RETRIEVAL:
            if self.discard_counts[C.BASIC_WATER_ENERGY] >= 2 and self.hand_energy_count <= 3:
                return 17400
            if self.discard_counts[C.BASIC_WATER_ENERGY] >= 1 and self.hand_energy_count <= 1:
                return 16000
            return -1
        if card.id == C.ENERGY_SEARCH:
            if self.hand_energy_count < 3 and not self._low_deck(1):
                return 16500
            return 2500
        if card.id == C.NIGHT_STRETCHER:
            if self.discard_counts[C.WUGTRIO_EX] > 0 and self.field_counts[C.WIGLETT] > 0:
                return 14500
            if self.discard_counts[C.WIGLETT] > 0 and self.field_counts[C.WIGLETT] < 2:
                return 14000
            if self.discard_counts[C.BASIC_WATER_ENERGY] > 0 and self.hand_energy_count < 2:
                return 12800
            return -1
        if card.id == C.HILDA:
            if self.state.supporterPlayed:
                return -1
            if self.field_counts[C.WIGLETT] > self.field_counts[C.WUGTRIO_EX] or self.hand_energy_count < 2:
                return 15000
            return 5000
        if card.id == C.SALVATORE:
            if self.state.supporterPlayed:
                return -1
            if self.field_counts[C.WIGLETT] > self.field_counts[C.WUGTRIO_EX]:
                return 16800
            if self.field_counts[C.FINIZEN] > self.field_counts[C.PALAFIN]:
                return 13200
            return -1
        if card.id == C.LARRYS_SKILL:
            if self.state.supporterPlayed:
                return -1
            if self.field_counts[C.WIGLETT] == 0 or self.hand_counts[C.WUGTRIO_EX] == 0 or self.hand_energy_count == 0:
                return 13200
            return -1
        if card.id == C.CARMINE:
            if self.state.supporterPlayed or self._low_deck(5):
                return -1
            if self.state.turn <= 2 and (self.field_counts[C.WIGLETT] < 2 or self.hand_counts[C.WUGTRIO_EX] == 0):
                return 12500
            return -1
        if card.id == C.NAVEEN:
            if self.state.supporterPlayed or self._low_deck(5):
                return -1
            if self.hand_energy_count == 0 or self.hand_counts[C.WUGTRIO_EX] == 0:
                return 10500
            return -1
        if card.id == C.LANAS_AID:
            if self.state.supporterPlayed:
                return -1
            if self.discard_counts[C.WIGLETT] + self.discard_counts[C.KYOGRE] + self.discard_counts[C.BASIC_WATER_ENERGY] >= 2:
                return 11800
            return -1
        return 1000

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None or card.id != C.BASIC_WATER_ENERGY:
            return 0
        return 9000 + self._attach_target_score(pokemon, option.inPlayArea == AreaType.ACTIVE)

    def _attach_target_score(self, pokemon: Pokemon, active: bool) -> float:
        e_count = energy_count(pokemon)
        score = 0
        if pokemon.id == C.WUGTRIO_EX:
            score = 1800 if e_count == 0 else 650 if e_count == 1 and active and self._should_use_numbing() else -100
        elif pokemon.id == C.WIGLETT:
            score = 1500 if e_count == 0 else -100
        elif pokemon.id == C.PALAFIN:
            score = 1450 if e_count == 0 else -60
        elif pokemon.id == C.FINIZEN:
            score = 950 if e_count == 0 else -80
        elif pokemon.id == C.KYOGRE:
            score = 550 if e_count == 0 and self.discard_counts[C.BASIC_WATER_ENERGY] >= 3 else -50
        else:
            score = -100
        if active:
            score += 130
        return score

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.WUGTRIO_EX and pokemon.id == C.WIGLETT:
            score = 11000 + energy_count(pokemon) * 500 + pokemon.hp
            if option.inPlayArea == AreaType.ACTIVE:
                score += 500
            return score
        if card.id == C.PALAFIN and pokemon.id == C.FINIZEN:
            score = 9400 + energy_count(pokemon) * 450 + pokemon.hp
            if option.inPlayArea == AreaType.ACTIVE:
                score += 300
            return score
        return 500

    def _score_attack(self, option) -> float:
        active = self._active()
        if option.attackId == ATTACK_WUGTRIO_TRICOLOR_PUMP:
            if active is not None and active.id == C.WUGTRIO_EX and self.tricolor_plan.discard_count > 0:
                return 12000 + self.tricolor_plan.score
            return -1
        if option.attackId == ATTACK_WUGTRIO_NUMBING_HOLD:
            return 9000 if self._should_use_numbing() else 2800
        if option.attackId == ATTACK_PALAFIN_VANGUARD_PUNCH:
            op_active = self.opponent.active[0] if self.opponent.active else None
            if op_active is not None and op_active.hp <= 130:
                return 9800 + prize_count(op_active) * 600
            return 6200
        if option.attackId == ATTACK_WIGLETT_LUCKY_FIND:
            if self.field_counts[C.WUGTRIO_EX] == 0 or self.hand_counts[C.ENERGY_RETRIEVAL] == 0:
                return 7600
            return 1400
        if option.attackId == ATTACK_KYOGRE_RIPTIDE:
            water_in_discard = self.discard_counts[C.BASIC_WATER_ENERGY]
            return 7200 + water_in_discard * 250 if water_in_discard >= 4 else 1200
        return 1000

    def _active_choice_score(self, option, card: Pokemon) -> float:
        score = energy_count(card) * 250 + card.hp
        if card.id == C.WUGTRIO_EX:
            score += 2500
            if energy_count(card) >= 1:
                score += 2000
            if option.index == self.tricolor_plan.target - 1:
                score += 100
        elif card.id == C.WIGLETT:
            score += 550
        elif card.id == C.PALAFIN:
            score += 2000 + energy_count(card) * 550
        elif card.id == C.FINIZEN:
            score += 700 + energy_count(card) * 250
        elif card.id == C.KYOGRE:
            score += 900 + self.discard_counts[C.BASIC_WATER_ENERGY] * 80
        return score

    def _should_retreat(self) -> bool:
        active = self._active()
        if active is None:
            return False
        if active.id == C.WUGTRIO_EX and energy_count(active) >= 1:
            return False
        return any(
            pokemon is not None and pokemon.id == C.WUGTRIO_EX and energy_count(pokemon) >= 1
            for pokemon in self.me.bench
        )

    def _low_deck(self, draw_count: int) -> bool:
        return self.me.deckCount <= LOW_DECK_COUNT + draw_count


_DIAG = {"calls": 0, "fallback": 0}


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck

    global pre_turn
    global last_tricolor_plan
    if pre_turn != obs.current.turn:
        pre_turn = obs.current.turn
        last_tricolor_plan = {"turn": -1, "target": -1, "discard_count": 0}

    return WugtrioPolicy(obs).choose()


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
        return my_deck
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
        return my_deck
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
            if not isinstance(idx, int):
                continue
            if idx in seen or idx < 0 or idx >= n_options:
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
