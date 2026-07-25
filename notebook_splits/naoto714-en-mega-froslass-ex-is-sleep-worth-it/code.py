# Extracted from naoto714__en-mega-froslass-ex-is-sleep-worth-it.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
860
860
860
860
861
861
861
861
305
305
66
66
140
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
1102
1102
1121
1121
1121
1145
1145
1145
1082
1097
1097
1118
1118
1123
1123
1163
1163
1262
1262
1182
1182
1225
1225
1225
1227
1227
1227
1192
1192
1189
1189

# %% [notebook cell 3]
# [IPython cell magic] %%writefile main.py
from __future__ import annotations

import os
from collections import defaultdict

from cg.api import (
    AreaType,
    Card,
    CardType,
    EnergyType,
    Observation,
    OptionType,
    Pokemon,
    SelectContext,
    SpecialConditionType,
    all_card_data,
    to_observation_class,
)


class C:
    BASIC_WATER_ENERGY = 3

    DUNSPARCE = 305
    DUDUNSPARCE = 66
    FEZANDIPITI_EX = 140
    SNORUNT = 860
    MEGA_FROSLASS_EX = 861

    HYPER_AROMA = 1082
    BUDDY_BUDDY_POFFIN = 1086
    NIGHT_STRETCHER = 1097
    DUSK_BALL = 1102
    ENERGY_RETRIEVAL = 1118
    ULTRA_BALL = 1121
    SWITCH = 1123
    MEGA_SIGNAL = 1145
    POKE_PAD = 1152
    POWERGLASS = 1163
    BOSS_ORDERS = 1182
    SALVATORE = 1189
    CARMINE = 1192
    HILDA = 1225
    LILLIES_DETERMINATION = 1227
    SURFING_BEACH = 1262


ATTACK_CHILLY = 1239
ATTACK_RESENTFUL_REFRAIN = 1240
ATTACK_ABSOLUTE_SNOW = 1241

SLEEP_MODE = "sleep"
SLEEP_AGGRESSIVE = False
LOW_DECK_COUNT = 8

FROSLASS_LINE = {C.SNORUNT, C.MEGA_FROSLASS_EX}
DRAGAPULT_LINE = {119, 120, 121}
BASIC_SETUP = {C.SNORUNT, C.DUNSPARCE, C.FEZANDIPITI_EX}
SUPPORTERS = {C.BOSS_ORDERS, C.SALVATORE, C.CARMINE, C.HILDA, C.LILLIES_DETERMINATION}
SEARCH_ITEMS = {C.BUDDY_BUDDY_POFFIN, C.DUSK_BALL, C.ULTRA_BALL, C.MEGA_SIGNAL, C.HYPER_AROMA}
RECOVERY_IDS = FROSLASS_LINE | {C.DUNSPARCE, C.DUDUNSPARCE, C.FEZANDIPITI_EX, C.BASIC_WATER_ENERGY}

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}


def configured_sleep_mode() -> str:
    if SLEEP_MODE in {"damage", "sleep", "hybrid"}:
        return SLEEP_MODE
    return "sleep" if SLEEP_AGGRESSIVE else "damage"


def get_card(obs: Observation, area, index: int | None, player_index: int | None) -> Pokemon | Card | None:
    if obs.current is None or area is None or index is None:
        return None
    try:
        area = AreaType(area)
    except Exception:
        return None
    try:
        player = obs.current.players[obs.current.yourIndex if player_index is None else player_index]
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


def field_pokemon(player_state) -> list[tuple[int, Pokemon]]:
    out: list[tuple[int, Pokemon]] = []
    for pokemon in getattr(player_state, "active", []) or []:
        if pokemon is not None:
            out.append((0, pokemon))
    for idx, pokemon in enumerate(getattr(player_state, "bench", []) or []):
        if pokemon is not None:
            out.append((idx + 1, pokemon))
    return out


def card_id(card: Card | Pokemon | None) -> int:
    return int(getattr(card, "id", 0) or 0)


def data_for(card: Card | Pokemon | None):
    return card_table.get(card_id(card))


def energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return len(getattr(pokemon, "energyCards", None) or getattr(pokemon, "energies", None) or [])


def has_water_energy(pokemon: Pokemon | None) -> bool:
    if pokemon is None:
        return False
    for card in getattr(pokemon, "energyCards", []) or []:
        if card.id == C.BASIC_WATER_ENERGY:
            return True
    return any(int(e) == C.BASIC_WATER_ENERGY for e in (getattr(pokemon, "energies", []) or []))


def is_energy(card: Card | Pokemon | None) -> bool:
    data = data_for(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


def hand_count(player_state) -> int:
    hand = getattr(player_state, "hand", None)
    if hand:
        return len(hand)
    return int(getattr(player_state, "handCount", 0) or 0)


def adjusted_water_damage(raw_damage: int, target: Pokemon | None) -> int:
    if target is None:
        return raw_damage
    data = data_for(target)
    if not data:
        return raw_damage
    damage = raw_damage
    if data.weakness == EnergyType.WATER:
        damage *= 2
    if data.resistance == EnergyType.WATER:
        damage = max(0, damage - 30)
    return damage


def has_sleep(pokemon: Pokemon | None) -> bool:
    if pokemon is None:
        return False
    conditions = getattr(pokemon, "specialConditions", None) or getattr(pokemon, "conditions", None) or []
    for condition in conditions:
        try:
            if int(condition) == int(SpecialConditionType.SLEEP):
                return True
        except Exception:
            if str(condition).lower().endswith("sleep"):
                return True
    return False


class FroslassPolicy:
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
        self.sleep_mode = configured_sleep_mode()

        self.field_counts = defaultdict(int)
        self.hand_counts = defaultdict(int)
        self.discard_counts = defaultdict(int)
        self.hand_water = 0
        self.active_ready = False
        self.backup_ready = False
        self.op_hand = hand_count(self.opponent)

        self._count_cards()
        self.active_ready = self.active is not None and self.active.id == C.MEGA_FROSLASS_EX and has_water_energy(self.active)
        self.backup_ready = any(
            pokemon.id == C.MEGA_FROSLASS_EX and has_water_energy(pokemon)
            for board_index, pokemon in field_pokemon(self.me)
            if board_index > 0
        )

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        scores = [self._score_option(option) for option in self.select.option]
        ranked = [idx for idx, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        return ranked[: self.select.maxCount]

    def _count_cards(self) -> None:
        for _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in self.me.hand:
            self.hand_counts[card.id] += 1
            if card.id == C.BASIC_WATER_ENERGY:
                self.hand_water += 1
        for card in self.me.discard:
            self.discard_counts[card.id] += 1

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return option.number
        if option.type == OptionType.YES:
            return 100 if self.context in (SelectContext.IS_FIRST, SelectContext.ACTIVATE) else 1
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
        if option.type == OptionType.ABILITY:
            return self._score_ability(option)
        if option.type == OptionType.RETREAT:
            return 13000 if self._should_retreat() else -1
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
            return self._target_score(card, self._option_board_index(option))

        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if isinstance(card, Pokemon):
                if option.playerIndex == self.my_index:
                    return self._active_choice_score(card)
                return self._target_score(card, self._option_board_index(option))
            return 0
        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return self._setup_active_score(card)
        if self.context in (SelectContext.SETUP_BENCH_POKEMON, SelectContext.TO_BENCH):
            return self._bench_score(card)
        if self.context == SelectContext.TO_HAND:
            return self._to_hand_score(card)
        if self.context in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            return self._evolution_card_score(card)
        if self.context == SelectContext.ATTACH_FROM and isinstance(card, Pokemon):
            return self._attach_target_score(card, option.area == AreaType.ACTIVE)
        if self.context in (SelectContext.DISCARD, SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return self._discard_or_deck_score(card, discard=self.context == SelectContext.DISCARD)
        return self._to_hand_score(card) * 0.1

    def _option_board_index(self, option) -> int:
        area = getattr(option, "area", None)
        if area == AreaType.ACTIVE or area == int(AreaType.ACTIVE):
            return 0
        return int(getattr(option, "index", 0) or 0) + 1

    def _setup_active_score(self, card: Card | Pokemon) -> float:
        if card.id == C.SNORUNT:
            return 1200
        if card.id == C.DUNSPARCE:
            return 780
        if card.id == C.FEZANDIPITI_EX:
            return 450
        return 0

    def _bench_score(self, card: Card | Pokemon) -> float:
        if card.id == C.SNORUNT:
            count = self.field_counts[C.SNORUNT] + self.field_counts[C.MEGA_FROSLASS_EX]
            return 1400 if count < 2 else 850 if count < 3 else 180
        if card.id == C.DUNSPARCE:
            return 760 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 120
        if card.id == C.FEZANDIPITI_EX:
            return 520 if self.field_counts[C.FEZANDIPITI_EX] == 0 else -20
        return 40

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        base = 120 - self.hand_counts[card.id] * 25
        if card.id == C.MEGA_FROSLASS_EX:
            need = self.field_counts[C.SNORUNT] > self.field_counts[C.MEGA_FROSLASS_EX]
            return base + (1800 if need else 550)
        if card.id == C.SNORUNT:
            count = self.field_counts[C.SNORUNT] + self.field_counts[C.MEGA_FROSLASS_EX]
            return base + (1500 if count < 2 else 500 if count < 3 else 100)
        if card.id == C.BASIC_WATER_ENERGY:
            desired = 3 if self._sleep_plan_enabled() else 2
            return base + (1250 if self.hand_water < desired else 350)
        if card.id == C.DUDUNSPARCE:
            return base + (650 if self.field_counts[C.DUNSPARCE] > self.field_counts[C.DUDUNSPARCE] and self.me.deckCount > 10 else 90)
        if card.id == C.DUNSPARCE:
            return base + (520 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 80)
        if card.id == C.FEZANDIPITI_EX:
            return base + (460 if self.field_counts[C.FEZANDIPITI_EX] == 0 else 40)
        if card.id in SEARCH_ITEMS:
            return base + 720
        if card.id in SUPPORTERS:
            return base + 520
        if card.id == C.ENERGY_RETRIEVAL:
            return base + (650 if self.discard_counts[C.BASIC_WATER_ENERGY] >= 2 else 180)
        if card.id == C.NIGHT_STRETCHER:
            return base + (600 if self._has_useful_discard() else 160)
        if card.id == C.POWERGLASS:
            return base + (520 if self.active_ready else 170)
        if card.id in (C.SWITCH, C.SURFING_BEACH):
            return base + (420 if self.backup_ready else 120)
        return base

    def _evolution_card_score(self, card: Card | Pokemon) -> float:
        if card.id == C.MEGA_FROSLASS_EX:
            return 1800
        if card.id == C.DUDUNSPARCE:
            return 500 if self.me.deckCount > 10 else -1
        return self._to_hand_score(card)

    def _discard_or_deck_score(self, card: Card | Pokemon, discard: bool) -> float:
        if discard:
            if card.id == C.BASIC_WATER_ENERGY:
                if self.hand_water >= (4 if self._sleep_plan_enabled() else 3):
                    return 620
                return 90
            if card.id in (C.CARMINE, C.LILLIES_DETERMINATION, C.HILDA, C.SALVATORE) and self.hand_counts[card.id] > 1:
                return 560
            if card.id in SEARCH_ITEMS and self._has_main_line():
                return 420
            if card.id == C.DUNSPARCE and self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] >= 1:
                return 300
            if card.id in FROSLASS_LINE:
                return -650
            return 160
        if card.id in RECOVERY_IDS:
            return 700
        return 120

    def _score_play(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 0
        data = data_for(card)
        if data and data.cardType == CardType.POKEMON:
            return self._score_play_pokemon(card)
        return self._score_play_trainer(card)

    def _score_play_pokemon(self, card: Card | Pokemon) -> float:
        if self.me.benchMax - len(self.me.bench) <= 0:
            return -1
        if card.id == C.SNORUNT:
            return 21000 + max(0, 3 - self.field_counts[C.SNORUNT] - self.field_counts[C.MEGA_FROSLASS_EX]) * 300
        if card.id == C.DUNSPARCE:
            return 20200 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 200
        if card.id == C.FEZANDIPITI_EX:
            return 19800 if self.field_counts[C.FEZANDIPITI_EX] == 0 else -1
        return 100

    def _score_play_trainer(self, card: Card | Pokemon) -> float:
        if card.id == C.BUDDY_BUDDY_POFFIN:
            if self.field_counts[C.SNORUNT] < 2 or self.field_counts[C.DUNSPARCE] < 1:
                return 19000
            return -1
        if card.id == C.HYPER_AROMA:
            if self.field_counts[C.SNORUNT] > self.field_counts[C.MEGA_FROSLASS_EX]:
                return 18800
            if self.field_counts[C.DUNSPARCE] > self.field_counts[C.DUDUNSPARCE]:
                return 12000
            return 3000
        if card.id == C.MEGA_SIGNAL:
            if self.hand_counts[C.MEGA_FROSLASS_EX] == 0 and self.field_counts[C.SNORUNT] > self.field_counts[C.MEGA_FROSLASS_EX]:
                return 18400
            return 3600
        if card.id in (C.DUSK_BALL, C.ULTRA_BALL):
            if not self._has_main_line() or self.field_counts[C.SNORUNT] > self.field_counts[C.MEGA_FROSLASS_EX]:
                return 17800
            if self.hand_water == 0:
                return 9500
            return 2600
        if card.id == C.ENERGY_RETRIEVAL:
            if self.discard_counts[C.BASIC_WATER_ENERGY] >= 2 and self.hand_water <= (2 if self._sleep_plan_enabled() else 1):
                return 16600
            return -1
        if card.id == C.NIGHT_STRETCHER:
            if self.discard_counts[C.MEGA_FROSLASS_EX] > 0 and self.field_counts[C.SNORUNT] > 0:
                return 14500
            if self.discard_counts[C.SNORUNT] > 0 and self.field_counts[C.SNORUNT] < 2:
                return 14000
            if self.discard_counts[C.BASIC_WATER_ENERGY] > 0 and self.hand_water < 1:
                return 12000
            return -1
        if card.id == C.SWITCH:
            return 13200 if self._should_switch_item() else -1
        if card.id == C.SURFING_BEACH:
            return 10500 if self._should_switch_item() or self.backup_ready else 1200
        if card.id == C.BOSS_ORDERS:
            if self.state.supporterPlayed:
                return -1
            return 15600 if self._best_boss_target()[1] is not None else -1
        if card.id == C.SALVATORE:
            if self.state.supporterPlayed:
                return -1
            if self.field_counts[C.SNORUNT] > self.field_counts[C.MEGA_FROSLASS_EX]:
                return 17600
            return -1
        if card.id == C.HILDA:
            if self.state.supporterPlayed:
                return -1
            if self.hand_counts[C.MEGA_FROSLASS_EX] == 0 or self.hand_water == 0:
                return 16600
            return 4200
        if card.id == C.LILLIES_DETERMINATION:
            if self.state.supporterPlayed or self.me.deckCount <= LOW_DECK_COUNT:
                return -1
            if not self.active_ready or self.hand_water == 0:
                return 15800
            return 3800
        if card.id == C.CARMINE:
            if self.state.supporterPlayed or self.me.deckCount <= LOW_DECK_COUNT:
                return -1
            if self.state.turn <= 2 and (not self._has_main_line() or self.hand_counts[C.MEGA_FROSLASS_EX] == 0):
                return 15400
            return -1
        return 1000

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.BASIC_WATER_ENERGY:
            return 9000 + self._attach_target_score(pokemon, option.inPlayArea == AreaType.ACTIVE)
        if card.id == C.POWERGLASS:
            if pokemon.id == C.MEGA_FROSLASS_EX:
                return 8500 + (900 if option.inPlayArea == AreaType.ACTIVE else 300)
            return -1
        return 0

    def _attach_target_score(self, pokemon: Pokemon, active: bool) -> float:
        e_count = energy_count(pokemon)
        score = -120
        if pokemon.id == C.MEGA_FROSLASS_EX:
            if e_count == 0:
                score = 2300
            elif self._sleep_plan_enabled() and e_count < 3:
                score = 1200
            elif not self._sleep_plan_enabled() and e_count < 3 and self._has_backup_one_energy():
                score = 550
            else:
                score = -160
        elif pokemon.id == C.SNORUNT:
            score = 1900 if e_count == 0 else -140
        elif pokemon.id == C.DUNSPARCE:
            score = 220 if e_count == 0 and not self.active_ready else -120
        if active:
            score += 180
        return score

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.MEGA_FROSLASS_EX and pokemon.id == C.SNORUNT:
            score = 17000 + energy_count(pokemon) * 900 + pokemon.hp
            if option.inPlayArea == AreaType.ACTIVE:
                score += 900
            if self.field_counts[C.MEGA_FROSLASS_EX] >= 2 and pokemon.hp == getattr(data_for(pokemon), "hp", pokemon.hp):
                score -= 800
            return score
        if card.id == C.DUDUNSPARCE and pokemon.id == C.DUNSPARCE:
            return 9000 if self.me.deckCount > 10 else -1
        return 500

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card is None:
            return 0
        if card.id == C.DUDUNSPARCE:
            return 16000 if self.me.deckCount > 10 and len(field_pokemon(self.me)) > 1 and not self.active_ready else 5000
        if card.id == C.FEZANDIPITI_EX:
            return 15500 if self.me.deckCount > 8 and not self.active_ready else 5200
        return 5000

    def _score_attack(self, option) -> float:
        if self.active is None:
            return 0
        if option.attackId == ATTACK_RESENTFUL_REFRAIN:
            return self._resentful_score()
        if option.attackId == ATTACK_ABSOLUTE_SNOW:
            return self._snow_score()
        if option.attackId == ATTACK_CHILLY:
            return 800
        return 1000

    def _resentful_score(self) -> float:
        if self.active is None or self.op_active is None:
            return 0
        damage = adjusted_water_damage(50 * self.op_hand, self.op_active)
        score = 11000 + damage
        if damage >= self.op_active.hp:
            score += 3500 + prize_count(self.op_active) * 900
        if damage < 100:
            score -= 1800
        return score

    def _snow_score(self) -> float:
        if self.active is None or self.op_active is None:
            return 0
        damage = adjusted_water_damage(150, self.op_active)
        rr_damage = adjusted_water_damage(50 * self.op_hand, self.op_active)
        score = 9400 + damage
        if damage >= self.op_active.hp:
            score += 3800 + prize_count(self.op_active) * 900
        if rr_damage >= self.op_active.hp and damage < self.op_active.hp:
            score -= 3500
        if self._sleep_plan_enabled():
            if self.op_hand <= 3:
                score += 2300
            elif self.op_hand == 4 and (energy_count(self.op_active) >= 2 or prize_count(self.op_active) >= 2) and not has_sleep(self.op_active):
                score += 1600
        else:
            if self.op_hand <= 2:
                score += 1700
            elif self.op_hand >= 3:
                score -= 1200
        if has_sleep(self.op_active):
            score -= 500
        return score

    def _active_choice_score(self, pokemon: Pokemon) -> float:
        score = pokemon.hp + energy_count(pokemon) * 260
        if pokemon.id == C.MEGA_FROSLASS_EX:
            score += 6000
            if has_water_energy(pokemon):
                score += 5000
            if self._sleep_plan_enabled() and energy_count(pokemon) >= 3:
                score += 700
        elif pokemon.id == C.SNORUNT:
            score += 1100
        elif pokemon.id == C.DUDUNSPARCE:
            score += 900
        elif pokemon.id == C.DUNSPARCE:
            score += 600
        elif pokemon.id == C.FEZANDIPITI_EX:
            score += 400
        return score

    def _target_score(self, pokemon: Pokemon, board_index: int) -> float:
        rr_damage = adjusted_water_damage(50 * self.op_hand, pokemon)
        snow_damage = adjusted_water_damage(150, pokemon)
        best_damage = max(rr_damage, snow_damage if self._snow_plan_relevant(pokemon) else 0)
        score = prize_count(pokemon) * 600 + energy_count(pokemon) * 160 + min(pokemon.hp, 330)
        if board_index == 0:
            score += 180
        if best_damage >= pokemon.hp:
            score += 2600 + prize_count(pokemon) * 900
        if pokemon.id in (678, 743, 121, 1031, 190, 107, 879):
            score += 1200
        return score

    def _snow_plan_relevant(self, pokemon: Pokemon) -> bool:
        if self._sleep_plan_enabled():
            return self.op_hand <= 4 or energy_count(pokemon) >= 2
        return self.op_hand <= 2

    def _best_boss_target(self) -> tuple[int, Pokemon | None, float]:
        best = (-1, None, -1.0)
        if not self.active_ready:
            return best
        for board_index, pokemon in field_pokemon(self.opponent):
            if board_index == 0:
                continue
            score = self._target_score(pokemon, board_index)
            rr_damage = adjusted_water_damage(50 * self.op_hand, pokemon)
            snow_damage = adjusted_water_damage(150, pokemon)
            can_ko = rr_damage >= pokemon.hp or (self._snow_plan_relevant(pokemon) and snow_damage >= pokemon.hp)
            if can_ko:
                score += 2000
            elif score < 3000:
                continue
            if score > best[2]:
                best = (board_index, pokemon, score)
        return best

    def _has_useful_discard(self) -> bool:
        return any(self.discard_counts[card_id] > 0 for card_id in RECOVERY_IDS)

    def _has_main_line(self) -> bool:
        return self.field_counts[C.SNORUNT] + self.field_counts[C.MEGA_FROSLASS_EX] > 0

    def _has_backup_one_energy(self) -> bool:
        return any(
            pokemon.id == C.MEGA_FROSLASS_EX and has_water_energy(pokemon)
            for board_index, pokemon in field_pokemon(self.me)
            if board_index > 0
        )

    def _sleep_plan_enabled(self) -> bool:
        if self.sleep_mode == "sleep":
            return True
        if self.sleep_mode == "hybrid":
            return not self._opponent_has_dragapult_line()
        return False

    def _opponent_has_dragapult_line(self) -> bool:
        return any(pokemon.id in DRAGAPULT_LINE for _, pokemon in field_pokemon(self.opponent))

    def _should_retreat(self) -> bool:
        if self.active is None:
            return False
        if self.active.id == C.MEGA_FROSLASS_EX and has_water_energy(self.active):
            return False
        return self.backup_ready

    def _should_switch_item(self) -> bool:
        return self._should_retreat()


_DIAG = {"calls": 0, "fallback": 0}


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck
    return FroslassPolicy(obs).choose()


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
