# Extracted from naoto714__en-hearthflame-ogerpon-ex-280-falls-short.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
# [IPython cell magic] %%writefile deck.csv
666
666
666
666
99
99
99
99
358
358
358
46
46
791
1127
1127
1127
1127
1121
1121
1121
1119
1119
1118
1118
1097
1123
1123
1123
1163
1163
1158
1235
1235
1235
1232
1232
1227
1227
1192
1191
1191
1211
1182
1260
1260
2
2
2
2
2
2
2
2
2
2
2
2
2
2

# %% [notebook cell 4]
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
    BASIC_FIRE_ENERGY = 2

    GOUGING_FIRE_EX = 46
    CHI_YU = 31
    HEARTHFLAME_OGERPON_EX = 99
    CERULEDGE_EX = 320
    HEARTHFLAME_OGERPON = 358
    CINDERACE = 666
    HEATMOR = 572
    MOLTRES = 791
    CHARCADET = 796
    TURTONATOR = 1027

    NIGHT_STRETCHER = 1097
    ENERGY_RETRIEVAL = 1118
    ENERGY_SEARCH = 1119
    ULTRA_BALL = 1121
    SWITCH = 1123
    TERA_ORB = 1127
    MAXIMUM_BELT = 1158
    POWERGLASS = 1163
    SPARKLING_CRYSTAL = 1165
    DELUXE_BOMB = 1167
    BOSS_ORDERS = 1182
    KIERAN = 1191
    CARMINE = 1192
    CRISPIN = 1198
    BLACK_BELTS_TRAINING = 1211
    LILLIES_DETERMINATION = 1227
    FIREBREATHER = 1232
    WAITRESS = 1235
    GRAVITY_MOUNTAIN = 1252
    RISKY_RUINS = 1260


ATTACK_GOUGING_FIRE_HEAT_BLAST = 44
ATTACK_GOUGING_FIRE_BLAZE_BLITZ = 45
ATTACK_OGERPON_WRATHFUL_HEARTH = 124
ATTACK_OGERPON_DYNAMIC_BLAZE = 125
ATTACK_CHI_YU_ALLURE = 19
ATTACK_CHI_YU_GROUND_MELTER = 20
ATTACK_HEARTHFLAME_FIRE_KAGURA = 495
ATTACK_HEARTHFLAME_SEARING_FLAME = 496
ATTACK_HEATMOR_LICKING_CATCH = 816
ATTACK_HEATMOR_FIRE_CLAWS = 817
ATTACK_CINDERACE_TURBO_FLARE = 965
ATTACK_CERULEDGE_ABYSSAL_FLAMES = 446
ATTACK_CERULEDGE_RAGING_AMETHYST = 447
ATTACK_MOLTRES_FIGHTING_WINGS = 1143
ATTACK_TURTONATOR_HEAT_BREATH = 1482


PRIMARY_ATTACKERS = {
    C.HEARTHFLAME_OGERPON_EX,
    C.CERULEDGE_EX,
    C.GOUGING_FIRE_EX,
    C.HEATMOR,
    C.MOLTRES,
    C.TURTONATOR,
}

SETUP_BASICS = {
    C.CINDERACE,
    C.HEARTHFLAME_OGERPON_EX,
    C.HEARTHFLAME_OGERPON,
    C.CHARCADET,
    C.GOUGING_FIRE_EX,
    C.CHI_YU,
    C.HEATMOR,
    C.MOLTRES,
    C.TURTONATOR,
}

SUPPORTERS = {
    C.BOSS_ORDERS,
    C.KIERAN,
    C.BLACK_BELTS_TRAINING,
    C.CARMINE,
    C.CRISPIN,
    C.LILLIES_DETERMINATION,
    C.FIREBREATHER,
    C.WAITRESS,
}

SEARCH_ITEMS = {
    C.TERA_ORB,
    C.ULTRA_BALL,
    C.ENERGY_SEARCH,
    C.ENERGY_RETRIEVAL,
    C.NIGHT_STRETCHER,
}

RECOVERY_IDS = {
    C.HEARTHFLAME_OGERPON_EX,
    C.CERULEDGE_EX,
    C.HEARTHFLAME_OGERPON,
    C.CHARCADET,
    C.GOUGING_FIRE_EX,
    C.CHI_YU,
    C.CINDERACE,
    C.HEATMOR,
    C.MOLTRES,
    C.TURTONATOR,
    C.BASIC_FIRE_ENERGY,
}

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}

_DIAG = {"calls": 0, "fallback": 0}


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


def is_energy(card: Card | Pokemon | None) -> bool:
    data = data_for(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


def is_fire_energy(card: Card | Pokemon | None) -> bool:
    return card_id(card) == C.BASIC_FIRE_ENERGY


def energy_cards(pokemon: Pokemon | None) -> list[Card]:
    return list(getattr(pokemon, "energyCards", None) or [])


def energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    cards = energy_cards(pokemon)
    if cards:
        return len(cards)
    return len(getattr(pokemon, "energies", None) or [])


def fire_energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    cards = energy_cards(pokemon)
    if cards:
        return sum(1 for card in cards if card.id == C.BASIC_FIRE_ENERGY)
    return sum(1 for energy in (getattr(pokemon, "energies", None) or []) if int(energy) == C.BASIC_FIRE_ENERGY)


def damage_on(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return max(0, int(getattr(pokemon, "maxHp", 0) or 0) - int(getattr(pokemon, "hp", 0) or 0))


def is_evolved(pokemon: Pokemon | None) -> bool:
    data = data_for(pokemon)
    return bool(data and (data.stage1 or data.stage2))


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


class HearthflamePolicy:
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

        self.field_counts = defaultdict(int)
        self.hand_counts = defaultdict(int)
        self.discard_counts = defaultdict(int)
        self.hand_fire = 0
        self.hand_energy = 0
        self.deck_count = int(getattr(self.me, "deckCount", 0) or 0)
        self._count_cards()

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        scores = [self._score_option(option) for option in self.select.option]
        ranked = [idx for idx, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        want = self.select.maxCount
        if self.select.minCount == 0 and self._best_score(scores) < 0:
            return []
        return ranked[:want]

    def _best_score(self, scores: list[float]) -> float:
        return max(scores) if scores else -1

    def _count_cards(self) -> None:
        for _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in self.me.hand or []:
            self.hand_counts[card.id] += 1
            if is_energy(card):
                self.hand_energy += 1
            if card.id == C.BASIC_FIRE_ENERGY:
                self.hand_fire += 1
        for card in self.me.discard or []:
            self.discard_counts[card.id] += 1

    def _my_board(self) -> list[Pokemon | None]:
        return list(self.me.active or []) + list(self.me.bench or [])

    def _opponent_active(self) -> Pokemon | None:
        return self.opponent.active[0] if self.opponent.active else None

    def _has_attached_tool(self, pokemon: Pokemon | None) -> bool:
        return bool(getattr(pokemon, "tools", None) or [])

    def _has_sparkling_crystal(self, pokemon: Pokemon | None) -> bool:
        return any(card.id == C.SPARKLING_CRYSTAL for card in (getattr(pokemon, "tools", None) or []))

    def _has_maximum_belt(self, pokemon: Pokemon | None) -> bool:
        return any(card.id == C.MAXIMUM_BELT for card in (getattr(pokemon, "tools", None) or []))

    def _has_powerglass(self, pokemon: Pokemon | None) -> bool:
        return any(card.id == C.POWERGLASS for card in (getattr(pokemon, "tools", None) or []))

    def _dynamic_ready(self, pokemon: Pokemon | None) -> bool:
        needed = 2 if self._has_sparkling_crystal(pokemon) else 3
        return pokemon is not None and pokemon.id == C.HEARTHFLAME_OGERPON_EX and fire_energy_count(pokemon) >= needed

    def _wrathful_damage(self, pokemon: Pokemon | None) -> int:
        return 20 * (damage_on(pokemon) // 10)

    def _target_value(self, pokemon: Pokemon | None, active: bool = False) -> float:
        if pokemon is None:
            return 0
        data = data_for(pokemon)
        hp = max(0, int(getattr(pokemon, "hp", 0) or 0))
        score = 100 + min(380, hp * 1.15) + energy_count(pokemon) * 120
        if data:
            if data.megaEx:
                score += 760
            elif data.ex:
                score += 460
            if data.stage2:
                score += 420
            elif data.stage1:
                score += 240
            if data.energyType == 3:
                score -= 80
        if is_evolved(pokemon):
            score += 420
        if active:
            score += 180
        return score

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number or 0)
        if option.type == OptionType.YES:
            return 100 if self.context in (SelectContext.IS_FIRST, SelectContext.ACTIVATE) else 20
        if option.type == OptionType.NO:
            return 100 if self.context == SelectContext.MULLIGAN else 5
        if option.type == OptionType.CARD:
            return self._score_card_option(option)
        if option.type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
            return self._score_energy_option(option)
        if option.type == OptionType.PLAY:
            return self._score_play(option)
        if option.type == OptionType.ATTACH:
            return self._score_attach(option)
        if option.type == OptionType.EVOLVE:
            return self._score_evolve(option)
        if option.type == OptionType.ABILITY:
            return self._score_ability(option)
        if option.type == OptionType.RETREAT:
            return 13000 if self._should_retreat() else 35
        if option.type == OptionType.ATTACK:
            return self._score_attack(option)
        if option.type == OptionType.END:
            return 5
        return 1

    def _score_card_option(self, option) -> float:
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        if card is None:
            return 1
        if owner != self.my_index and isinstance(card, Pokemon):
            return self._target_value(card, active=option.area == AreaType.ACTIVE)
        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            return self._to_active_score(card)
        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return self._setup_active_score(card)
        if self.context in (SelectContext.SETUP_BENCH_POKEMON, SelectContext.TO_BENCH, SelectContext.TO_FIELD):
            return self._bench_score(card)
        if self.context == SelectContext.TO_HAND:
            return self._to_hand_score(card)
        if self.context == SelectContext.ATTACH_FROM and isinstance(card, Pokemon):
            return self._attach_target_score(card, active=False)
        if self.context in (SelectContext.DISCARD, SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
            return self._discard_score(card)
        if self.context in (SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return self._to_deck_score(card)
        if self.context in (SelectContext.DAMAGE, SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY, SelectContext.EFFECT_TARGET):
            return self._target_value(card, active=False)
        return self._to_hand_score(card) * 0.1

    def _score_energy_option(self, option) -> float:
        card = self._attached_card_from_option(option)
        pokemon = self._attached_pokemon_from_option(option)
        if self.context in (SelectContext.DISCARD_ENERGY_CARD, SelectContext.DISCARD_ENERGY):
            if pokemon and pokemon.id == C.HEARTHFLAME_OGERPON_EX and fire_energy_count(pokemon) <= 2:
                return 20
            return 500
        if self.context in (SelectContext.TO_HAND_ENERGY, SelectContext.TO_DECK_ENERGY):
            return 800 if card and card.id == C.BASIC_FIRE_ENERGY else 180
        return 100

    def _score_play(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 1
        data = data_for(card)
        if data and data.cardType == CardType.POKEMON:
            return self._score_play_pokemon(card)
        return self._score_play_trainer(card)

    def _score_play_pokemon(self, card: Card | Pokemon) -> float:
        bench_free = int(getattr(self.me, "benchMax", 5) or 5) - len(self.me.bench or [])
        if bench_free <= 0:
            return -1
        return 20000 + self._bench_score(card)

    def _score_play_trainer(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.TERA_ORB:
            if self.deck_count <= 8:
                return 100
            return 18100 if self.field_counts[C.HEARTHFLAME_OGERPON_EX] < 2 else 4200
        if cid == C.ULTRA_BALL:
            if self.deck_count <= 8:
                return 100
            return 17200 if self.field_counts[C.HEARTHFLAME_OGERPON_EX] < 2 else 7600
        if cid == C.ENERGY_SEARCH:
            return 15000 if self.hand_fire < 2 else 3400
        if cid == C.ENERGY_RETRIEVAL:
            return 13200 if self.discard_counts[C.BASIC_FIRE_ENERGY] >= 2 and self.hand_fire < 3 else 700
        if cid == C.NIGHT_STRETCHER:
            return 12000 if any(self.discard_counts[cid] > 0 for cid in RECOVERY_IDS) else 500
        if cid == C.SWITCH:
            return 12600 if self._should_switch_item() else 80
        if cid == C.POWERGLASS:
            active = self.active
            if active and active.id == C.HEARTHFLAME_OGERPON_EX and not self._has_attached_tool(active):
                return 12500 if fire_energy_count(active) >= 2 else 6400
            return 420
        if cid == C.MAXIMUM_BELT:
            target = self._best_ogerpon()
            if target and not self._has_attached_tool(target):
                return 19000
            return 300
        if cid == C.DELUXE_BOMB:
            target = self._best_ogerpon()
            if target and not self._has_attached_tool(target):
                return 18800
            return 300
        if cid == C.SPARKLING_CRYSTAL:
            target = self._best_ogerpon()
            if target and not self._has_attached_tool(target):
                return 19000
            return 300
        if cid == C.RISKY_RUINS:
            if self.state.turn <= 4 and any(
                pokemon and pokemon.id in (677, 1030, 119, 741)
                for _, pokemon in field_pokemon(self.opponent)
            ):
                return 12800
            if any(prize_count(pokemon) > 1 and not is_evolved(pokemon) for _, pokemon in field_pokemon(self.opponent)):
                return 6200
            return 1600
        if cid == C.GRAVITY_MOUNTAIN:
            if any(data_for(pokemon) and data_for(pokemon).stage2 for _, pokemon in field_pokemon(self.opponent)):
                return 10400
            return 1500
        if cid in SUPPORTERS:
            return self._supporter_score(cid)
        return 1000

    def _supporter_score(self, cid: int) -> float:
        if self.state.supporterPlayed:
            return -1
        if cid == C.CRISPIN:
            return 16800 if self._needs_fire_acceleration() else 3200
        if cid == C.FIREBREATHER:
            return 12800 if self.hand_fire <= 1 and self.deck_count > 12 else 2600
        if cid == C.WAITRESS:
            return 11600 if self._needs_fire_acceleration() else 2700
        if cid == C.LILLIES_DETERMINATION:
            if self.deck_count <= 8:
                return -1
            return 15000 if len(self.me.hand or []) <= 4 or self.field_counts[C.HEARTHFLAME_OGERPON_EX] == 0 else 4200
        if cid == C.CARMINE:
            if self.deck_count <= 8:
                return -1
            return 14800 if self.state.turn <= 2 or len(self.me.hand or []) <= 3 else 1800
        if cid == C.KIERAN:
            active = self.active
            op = self._opponent_active()
            if active and active.id == C.HEARTHFLAME_OGERPON_EX and op is not None and self._dynamic_ready(active):
                if self._dynamic_damage(active) + 30 >= getattr(op, "hp", 999):
                    return 18400
            if self._has_bench_ready_attacker():
                return 12000
            return 2200
        if cid == C.BLACK_BELTS_TRAINING:
            active = self.active
            op = self._opponent_active()
            if (
                active
                and active.id == C.HEARTHFLAME_OGERPON_EX
                and op is not None
                and prize_count(op) > 1
                and self._dynamic_ready(active)
                and self._dynamic_damage(active) + 40 >= getattr(op, "hp", 999)
            ):
                return 18600
            return 2400
        if cid == C.BOSS_ORDERS:
            if self._best_boss_target()[1] > 0:
                return 15400
            return -1
        return 1000

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.BASIC_FIRE_ENERGY:
            return 9000 + self._attach_target_score(pokemon, option.inPlayArea == AreaType.ACTIVE)
        if card.id in (C.POWERGLASS, C.SPARKLING_CRYSTAL, C.MAXIMUM_BELT, C.DELUXE_BOMB):
            return 8500 + self._tool_target_score(pokemon, card.id)
        return 200

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.CERULEDGE_EX:
            return 15000 + self.discard_counts[C.BASIC_FIRE_ENERGY] * 220 + energy_count(pokemon) * 400
        return 500

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        cid = card_id(card) or option.cardId
        if cid == C.POWERGLASS:
            return 26000
        return 5000

    def _score_attack(self, option) -> float:
        active = self.active
        if active is None:
            return 0
        op = self._opponent_active()
        op_hp = max(0, int(getattr(op, "hp", 0) or 0))
        if option.attackId == ATTACK_OGERPON_DYNAMIC_BLAZE:
            score = 12000 + self._dynamic_damage(active) * 8
            if op is not None and is_evolved(op):
                score += 7000
            if op_hp and self._dynamic_damage(active) >= op_hp:
                score += 9000
            if not self._has_powerglass(active):
                score -= 700 if fire_energy_count(active) >= 3 and self.hand_fire == 0 else 0
            return score
        if option.attackId == ATTACK_OGERPON_WRATHFUL_HEARTH:
            dmg = self._wrathful_damage(active)
            score = 4200 + dmg * 8
            if op_hp and dmg >= op_hp:
                score += 6000
            if dmg < 120:
                score -= 1800
            return score
        if option.attackId == ATTACK_HEARTHFLAME_FIRE_KAGURA:
            return 15000 if self._needs_fire_acceleration() else 5200
        if option.attackId == ATTACK_HEATMOR_LICKING_CATCH:
            return 15500 if self._needs_fire_acceleration() or self.hand_fire <= 1 else 4200
        if option.attackId == ATTACK_HEATMOR_FIRE_CLAWS:
            return 4200
        if option.attackId == ATTACK_CINDERACE_TURBO_FLARE:
            return 21000 if self._needs_fire_acceleration() else 5200
        if option.attackId == ATTACK_CERULEDGE_ABYSSAL_FLAMES:
            dmg = 30 + self.discard_counts[C.BASIC_FIRE_ENERGY] * 20
            score = 9000 + dmg * 9
            if op_hp and dmg >= op_hp:
                score += 8000
            return score
        if option.attackId == ATTACK_CERULEDGE_RAGING_AMETHYST:
            return 10800 + (8000 if op_hp and 280 >= op_hp else 0)
        if option.attackId == ATTACK_GOUGING_FIRE_BLAZE_BLITZ:
            score = 11000
            if op is not None and not is_evolved(op):
                score += 3000
            if op_hp and 260 >= op_hp:
                score += 7000
            return score
        if option.attackId == ATTACK_GOUGING_FIRE_HEAT_BLAST:
            return 5200 + (4500 if op_hp and 60 >= op_hp else 0)
        if option.attackId == ATTACK_HEARTHFLAME_SEARING_FLAME:
            return 7600
        if option.attackId == ATTACK_MOLTRES_FIGHTING_WINGS:
            score = 7600
            if op is not None and prize_count(op) > 1:
                score += 3600
            if op_hp and 110 >= op_hp:
                score += 5200
            return score
        if option.attackId == ATTACK_CHI_YU_ALLURE:
            return 7600 if len(self.me.hand or []) <= 4 and self.deck_count > 8 else 2200
        if option.attackId == ATTACK_CHI_YU_GROUND_MELTER:
            dmg = 120 if self.state.stadium else 60
            return 5800 + (5000 if op_hp and dmg >= op_hp else 0)
        if option.attackId == ATTACK_TURTONATOR_HEAT_BREATH:
            return 5200
        return 2000

    def _setup_active_score(self, card: Card | Pokemon) -> float:
        if card.id == C.CINDERACE:
            return 1850
        if card.id == C.HEARTHFLAME_OGERPON:
            return 1400
        if card.id == C.CHI_YU:
            return 1180
        if card.id == C.GOUGING_FIRE_EX:
            return 920
        if card.id == C.CHARCADET:
            return 880
        if card.id == C.HEATMOR:
            return 1280
        if card.id == C.MOLTRES:
            return 1000
        if card.id == C.TURTONATOR:
            return 900
        if card.id == C.HEARTHFLAME_OGERPON_EX:
            return 820
        return 80

    def _bench_score(self, card: Card | Pokemon) -> float:
        if card.id == C.HEARTHFLAME_OGERPON_EX:
            return 1500 if self.field_counts[C.HEARTHFLAME_OGERPON_EX] < 3 else 260
        if card.id == C.HEARTHFLAME_OGERPON:
            return 1280 if self.field_counts[C.HEARTHFLAME_OGERPON] < 2 else 220
        if card.id == C.GOUGING_FIRE_EX:
            return 930 if self.field_counts[C.GOUGING_FIRE_EX] < 1 else 160
        if card.id == C.CHARCADET:
            return 840 if self.field_counts[C.CHARCADET] + self.field_counts[C.CERULEDGE_EX] < 2 else 120
        if card.id == C.HEATMOR:
            return 860 if self.field_counts[C.HEATMOR] < 1 and self.field_counts[C.HEARTHFLAME_OGERPON] == 0 else 120
        if card.id == C.CHI_YU:
            return 820 if self.field_counts[C.CHI_YU] < 1 else 130
        if card.id == C.MOLTRES:
            return 760 if self.field_counts[C.MOLTRES] < 1 else 110
        if card.id == C.TURTONATOR:
            return 650 if self.field_counts[C.TURTONATOR] < 1 else 80
        return 100

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        base = 100 - self.hand_counts[card.id] * 25
        if card.id == C.HEARTHFLAME_OGERPON_EX:
            return base + (1600 if self.field_counts[C.HEARTHFLAME_OGERPON_EX] < 2 else 250)
        if card.id == C.HEARTHFLAME_OGERPON:
            return base + (1300 if self.field_counts[C.HEARTHFLAME_OGERPON] < 2 else 220)
        if card.id == C.GOUGING_FIRE_EX:
            return base + (760 if self.field_counts[C.GOUGING_FIRE_EX] < 1 else 150)
        if card.id == C.CHARCADET:
            return base + (760 if self.field_counts[C.CHARCADET] + self.field_counts[C.CERULEDGE_EX] < 2 else 140)
        if card.id == C.CERULEDGE_EX:
            return base + (1200 if self.field_counts[C.CHARCADET] > self.field_counts[C.CERULEDGE_EX] else 300)
        if card.id == C.HEATMOR:
            return base + (620 if self.field_counts[C.HEATMOR] < 1 else 120)
        if card.id == C.CINDERACE:
            return base - 300
        if card.id == C.MAXIMUM_BELT:
            return base + 1500
        if card.id == C.SPARKLING_CRYSTAL:
            return base + 1500
        if card.id == C.POWERGLASS:
            return base + 700
        if card.id == C.BASIC_FIRE_ENERGY:
            return base + (1400 if self.hand_fire < 2 else 360)
        if card.id in (C.TERA_ORB, C.ULTRA_BALL):
            return base + 980
        if card.id in SUPPORTERS:
            return base + 740
        if card.id in (C.ENERGY_SEARCH, C.ENERGY_RETRIEVAL):
            return base + 680
        return base

    def _discard_score(self, card: Card | Pokemon) -> float:
        if card.id == C.BASIC_FIRE_ENERGY:
            return 700 if self.hand_fire >= 3 or self.discard_counts[C.BASIC_FIRE_ENERGY] < 2 else 100
        if card.id in (C.HEARTHFLAME_OGERPON_EX, C.SPARKLING_CRYSTAL, C.MAXIMUM_BELT, C.DELUXE_BOMB):
            return -900
        if card.id == C.CINDERACE:
            return 780
        if card.id == C.CERULEDGE_EX and self.field_counts[C.CHARCADET] == 0:
            return 500
        if card.id == C.HEARTHFLAME_OGERPON and self.field_counts[C.HEARTHFLAME_OGERPON] == 0:
            return -500
        if card.id in SUPPORTERS and self.hand_counts[card.id] > 1:
            return 520
        if card.id in SEARCH_ITEMS and self.field_counts[C.HEARTHFLAME_OGERPON_EX] >= 2:
            return 420
        return 160

    def _to_deck_score(self, card: Card | Pokemon) -> float:
        if card.id in RECOVERY_IDS:
            return 760
        if card.id == C.SPARKLING_CRYSTAL:
            return 900
        return 120

    def _attach_target_score(self, pokemon: Pokemon, active: bool) -> float:
        score = -80
        if pokemon.id == C.HEARTHFLAME_OGERPON_EX:
            needed = 2 if self._has_sparkling_crystal(pokemon) else 3
            score = 2450 if fire_energy_count(pokemon) < needed else 260
        elif pokemon.id == C.GOUGING_FIRE_EX:
            score = 1250 if fire_energy_count(pokemon) < 3 and not self._has_ready_ogerpon_ex() else 240
        elif pokemon.id == C.CERULEDGE_EX:
            score = 1800 if fire_energy_count(pokemon) < 1 else 260
        elif pokemon.id == C.CHARCADET:
            score = 1250 if fire_energy_count(pokemon) < 1 and self.field_counts[C.CERULEDGE_EX] == 0 else 160
        elif pokemon.id == C.CINDERACE:
            score = 1600 if energy_count(pokemon) == 0 and self._needs_fire_acceleration() else -80
        elif pokemon.id == C.HEATMOR:
            score = 1350 if energy_count(pokemon) == 0 and self._needs_fire_acceleration() else 80
        elif pokemon.id == C.HEARTHFLAME_OGERPON:
            score = 1480 if energy_count(pokemon) == 0 and not self._has_ready_ogerpon_ex() else 80
        elif pokemon.id == C.MOLTRES:
            score = 900 if energy_count(pokemon) == 0 else 120
        elif pokemon.id == C.CHI_YU:
            score = 720 if energy_count(pokemon) < 2 and not self._has_ready_ogerpon_ex() else 60
        elif pokemon.id == C.TURTONATOR:
            score = 520 if energy_count(pokemon) < 3 else 40
        if active:
            score += 250
        return score

    def _tool_target_score(self, pokemon: Pokemon, tool_id: int) -> float:
        if self._has_attached_tool(pokemon):
            return -500
        if pokemon.id == C.HEARTHFLAME_OGERPON_EX:
            if tool_id == C.MAXIMUM_BELT:
                return 2800
            if tool_id == C.DELUXE_BOMB:
                return 2700
            return 2600 if tool_id == C.SPARKLING_CRYSTAL else 1500
        return -200

    def _to_active_score(self, card: Card | Pokemon) -> float:
        if not isinstance(card, Pokemon):
            return 0
        if self._dynamic_ready(card):
            return 2600
        if card.id == C.CINDERACE and self._needs_fire_acceleration():
            return 2200
        if card.id == C.HEARTHFLAME_OGERPON and self._needs_fire_acceleration():
            return 1900
        if card.id == C.CERULEDGE_EX and fire_energy_count(card) >= 1:
            return 2000
        if card.id == C.HEATMOR and self._needs_fire_acceleration():
            return 1700
        if card.id == C.GOUGING_FIRE_EX and fire_energy_count(card) >= 3:
            return 1800
        if card.id == C.MOLTRES and energy_count(card) > 0:
            return 1300
        if card.id == C.CHI_YU and len(self.me.hand or []) <= 4:
            return 1000
        if card.id == C.HEARTHFLAME_OGERPON_EX:
            return 900 + fire_energy_count(card) * 250
        return 100

    def _should_retreat(self) -> bool:
        active = self.active
        if active is None:
            return False
        if active.id == C.HEARTHFLAME_OGERPON_EX:
            return False
        return self._has_bench_ready_attacker() or (
            active.id not in (C.HEARTHFLAME_OGERPON, C.CHI_YU) and self._best_ogerpon() is not None
        )

    def _should_switch_item(self) -> bool:
        return self._has_bench_ready_attacker() or (
            self.active is not None
            and self.active.id != C.HEARTHFLAME_OGERPON
            and self._needs_fire_acceleration()
            and any(pokemon and pokemon.id == C.HEARTHFLAME_OGERPON for pokemon in self.me.bench or [])
        )

    def _best_ogerpon(self) -> Pokemon | None:
        candidates = [
            pokemon
            for pokemon in self._my_board()
            if pokemon is not None and pokemon.id == C.HEARTHFLAME_OGERPON_EX
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda pokemon: (self._dynamic_ready(pokemon), fire_energy_count(pokemon), pokemon.hp))

    def _has_ready_ogerpon_ex(self) -> bool:
        return any(self._dynamic_ready(pokemon) for pokemon in self._my_board() if pokemon is not None)

    def _has_bench_ready_attacker(self) -> bool:
        for pokemon in self.me.bench or []:
            if pokemon is None:
                continue
            if self._dynamic_ready(pokemon):
                return True
            if pokemon.id == C.CERULEDGE_EX and fire_energy_count(pokemon) >= 1:
                return True
            if pokemon.id == C.GOUGING_FIRE_EX and fire_energy_count(pokemon) >= 3:
                return True
            if pokemon.id == C.MOLTRES and fire_energy_count(pokemon) >= 1:
                return True
        return False

    def _needs_fire_acceleration(self) -> bool:
        target = self._best_ogerpon()
        if target is None:
            return True
        return not self._dynamic_ready(target)

    def _dynamic_damage(self, active: Pokemon | None) -> int:
        op = self._opponent_active()
        if active is None or active.id != C.HEARTHFLAME_OGERPON_EX:
            return 0
        damage = 280 if is_evolved(op) else 140
        if op is not None and prize_count(op) > 1 and self._has_maximum_belt(active):
            damage += 50
        return damage

    def _best_boss_target(self) -> tuple[Pokemon | None, float]:
        best = (None, -1.0)
        active_damage = self._dynamic_damage(self.active)
        for board_index, pokemon in field_pokemon(self.opponent):
            if board_index == 0:
                continue
            score = self._target_value(pokemon)
            if self.active and self.active.id == C.HEARTHFLAME_OGERPON_EX:
                possible = 280 if is_evolved(pokemon) else 140
                if possible >= max(0, getattr(pokemon, "hp", 0) or 0):
                    score += 2500
                if possible > active_damage:
                    score += 1200
            if score > best[1]:
                best = (pokemon, score)
        return best

    def _attached_card_from_option(self, option) -> Card | None:
        return get_card(self.obs, getattr(option, "area", None), getattr(option, "index", None), self.my_index)

    def _attached_pokemon_from_option(self, option) -> Pokemon | None:
        return get_card(
            self.obs,
            getattr(option, "inPlayArea", None),
            getattr(option, "inPlayIndex", None),
            self.my_index,
        )


def fallback(obs_dict: dict) -> list[int]:
    select = obs_dict.get("select") if isinstance(obs_dict, dict) else None
    if not select:
        return my_deck
    options = select.get("option") or []
    try:
        min_count = max(0, int(select.get("minCount", 0) or 0))
        max_count = max(0, int(select.get("maxCount", 0) or 0))
    except Exception:
        min_count = 0
        max_count = 0
    if max_count == 0:
        return []
    count = min(len(options), max_count)
    if count < min_count:
        count = min(len(options), min_count)
    return list(range(count))


def agent(obs_dict: dict) -> list[int]:
    _DIAG["calls"] += 1
    try:
        if obs_dict.get("select") is None:
            return my_deck
        obs = to_observation_class(obs_dict)
        if obs.current is None or obs.select is None:
            return fallback(obs_dict)
        return HearthflamePolicy(obs).choose()
    except Exception:
        _DIAG["fallback"] += 1
        return fallback(obs_dict)
