# Extracted from naoto714__en-archeops-draw-search-solrock-lunatone.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
1138
1138
1138
1138
603
603
603
603
604
604
604
604
675
675
675
676
676
676
1102
1102
1102
1102
1152
1152
1152
1152
1121
1121
1121
1121
1142
1142
1142
1142
1097
1247
1194
1194
1189
1189
1192
1192
1192
1227
1227
1227
1123
6
6
6
6
6
6
6
6
6
6
20
20
20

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
    BASIC_FIGHTING_ENERGY = 6
    ROCK_FIGHTING_ENERGY = 20

    DUNSPARCE = 305
    DUDUNSPARCE = 66
    MAKUHITA = 673
    HARIYAMA = 674
    ARCHEN = 603
    ARCHEOPS = 604
    LUNATONE = 675
    SOLROCK = 676
    LARRYS_STARLY = 1003
    ANTIQUE_PLUME_FOSSIL = 1138

    RARE_CANDY = 1079
    BUDDY_BUDDY_POFFIN = 1086
    NIGHT_STRETCHER = 1097
    DUSK_BALL = 1102
    ULTRA_BALL = 1121
    SWITCH = 1123
    POKEMON_CATCHER = 1124
    FIGHT_GONG = 1142
    PREMIUM_POWER_PRO = 1141
    POKE_PAD = 1152
    SURVIVAL_BRACE = 1155
    BOSS_ORDERS = 1182
    SALVATORE = 1189
    COLRESS_TENACITY = 1194
    CARMINE = 1192
    LARRYS_SKILL = 1206
    LILLIES_DETERMINATION = 1227
    HILDA = 1225
    DAWN = 1231
    GRAND_TREE = 1249
    NEUTRALIZATION_ZONE = 1247


SETUP_BASICS = {C.ANTIQUE_PLUME_FOSSIL, C.LUNATONE, C.SOLROCK, C.LARRYS_STARLY, C.DUNSPARCE, C.MAKUHITA}
ARCH_LINE = {C.ANTIQUE_PLUME_FOSSIL, C.ARCHEN, C.ARCHEOPS}
ENERGY_IDS = {C.BASIC_FIGHTING_ENERGY, C.ROCK_FIGHTING_ENERGY}
RECOVERY_IDS = ARCH_LINE | {C.LUNATONE, C.SOLROCK, C.LARRYS_STARLY, C.DUNSPARCE, C.DUDUNSPARCE, C.MAKUHITA, C.HARIYAMA}
SUPPORTERS = {C.BOSS_ORDERS, C.CARMINE, C.LARRYS_SKILL, C.SALVATORE, C.COLRESS_TENACITY, C.LILLIES_DETERMINATION, C.HILDA, C.DAWN}
SEARCH_ITEMS = {C.BUDDY_BUDDY_POFFIN, C.DUSK_BALL, C.POKE_PAD, C.ULTRA_BALL, C.FIGHT_GONG, C.RARE_CANDY}

TARGET_PRIORITY = {
    678: 5000,  # Mega Lucario ex -> Riolu
    1031: 4800,  # Mega Starmie ex -> Staryu
    743: 4600,  # Alakazam -> Kadabra
    245: 4300,  # older Alakazam
    190: 3600,  # Archaludon ex
    121: 3400,  # Dragapult ex
    345: 3200,  # Crustle
    269: 3000,  # Iono's Bellibolt ex
    674: 2600,  # Hariyama
    361: 2400,  # Misty's Starmie
}

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}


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


def is_energy(card: Card | Pokemon | None) -> bool:
    data = data_for(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


def has_fighting_energy(pokemon: Pokemon | None) -> bool:
    if pokemon is None:
        return False
    for card in getattr(pokemon, "energyCards", []) or []:
        if card.id in ENERGY_IDS:
            return True
    return any(int(e) == C.BASIC_FIGHTING_ENERGY for e in (getattr(pokemon, "energies", []) or []))


def is_evolved(pokemon: Pokemon | None) -> bool:
    data = data_for(pokemon)
    return bool(data and (data.stage1 or data.stage2))


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


class ArcheopsPolicy:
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
        self.hand_energy = 0
        self.hand_basic_fighting = 0
        self.ready_archeops = False
        self.active = self.me.active[0] if self.me.active else None
        self.best_devolve_target = self._best_devolve_target()

        self._count_cards()
        self.ready_archeops = any(
            pokemon.id == C.ARCHEOPS and energy_count(pokemon) >= 2 and has_fighting_energy(pokemon)
            for _, pokemon in field_pokemon(self.me)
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
            if is_energy(card):
                self.hand_energy += 1
            if card.id == C.BASIC_FIGHTING_ENERGY:
                self.hand_basic_fighting += 1
        for card in self.me.discard:
            self.discard_counts[card.id] += 1

    def _best_devolve_target(self) -> tuple[int, Pokemon | None, float]:
        best = (-1, None, -1.0)
        for board_index, pokemon in field_pokemon(self.opponent):
            if not is_evolved(pokemon):
                continue
            score = self._devolve_target_score(pokemon, board_index)
            if score > best[2]:
                best = (board_index, pokemon, score)
        return best

    def _devolve_target_score(self, pokemon: Pokemon, board_index: int) -> float:
        score = TARGET_PRIORITY.get(pokemon.id, 1800)
        score += prize_count(pokemon) * 550
        score += energy_count(pokemon) * 180
        score += 900 if board_index == 0 else 180
        if pokemon.id in (C.ARCHEN, C.ARCHEOPS):
            score -= 2000
        if pokemon.hp <= 100:
            score += 700
        data = data_for(pokemon)
        if data and data.stage2:
            score += 350
        return score

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return option.number
        if option.type == OptionType.YES:
            return 100 if self.context in (SelectContext.IS_FIRST, SelectContext.ACTIVATE, SelectContext.MORE_DEVOLVE) else 1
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
            return 15000 if self._should_retreat() else -1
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
            return self._devolve_target_score(card, self._option_board_index(option))

        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            return self._active_choice_score(card) if isinstance(card, Pokemon) else 0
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
        if card.id == C.ANTIQUE_PLUME_FOSSIL:
            return 1200
        if card.id == C.SOLROCK:
            return 1120
        if card.id == C.LUNATONE:
            return 1080
        if card.id == C.LARRYS_STARLY:
            return 700
        if card.id == C.DUNSPARCE:
            return 650
        return 0

    def _bench_score(self, card: Card | Pokemon) -> float:
        if card.id == C.ANTIQUE_PLUME_FOSSIL:
            return 1400 if self.field_counts[C.ANTIQUE_PLUME_FOSSIL] + self.field_counts[C.ARCHEN] + self.field_counts[C.ARCHEOPS] < 3 else 300
        if card.id == C.SOLROCK:
            return 1280 if self.field_counts[C.SOLROCK] < 1 else 180
        if card.id == C.LUNATONE:
            if self.field_counts[C.LUNATONE] >= 1:
                return 160
            return 1320 if self.field_counts[C.SOLROCK] > 0 else 940
        if card.id == C.LARRYS_STARLY:
            return 950 if self.field_counts[C.LARRYS_STARLY] < 2 and not self.ready_archeops else 120
        if card.id == C.DUNSPARCE:
            return 720 if self.field_counts[C.DUNSPARCE] < 1 else 80
        if card.id == C.MAKUHITA:
            return 760 if self.field_counts[C.MAKUHITA] < 2 else 100
        return 60

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        base = 100 - self.hand_counts[card.id] * 20
        if card.id == C.ARCHEOPS:
            return base + (1700 if self._has_fossil_without_archeops() else 700)
        if card.id == C.RARE_CANDY:
            return base + (1500 if self.field_counts[C.ANTIQUE_PLUME_FOSSIL] > 0 and self.field_counts[C.ARCHEOPS] < 2 else 300)
        if card.id == C.ARCHEN:
            return base + (1300 if self.field_counts[C.ANTIQUE_PLUME_FOSSIL] > self.field_counts[C.ARCHEN] else 350)
        if card.id == C.HARIYAMA:
            return base + (900 if self.field_counts[C.MAKUHITA] > self.field_counts[C.HARIYAMA] else 180)
        if card.id == C.MAKUHITA:
            return base + (650 if self.field_counts[C.MAKUHITA] < 2 else 100)
        if card.id == C.ANTIQUE_PLUME_FOSSIL:
            return base + (1250 if self.field_counts[C.ANTIQUE_PLUME_FOSSIL] + self.field_counts[C.ARCHEN] + self.field_counts[C.ARCHEOPS] < 3 else 150)
        if card.id == C.SOLROCK:
            return base + (1200 if self.field_counts[C.SOLROCK] < 1 else 120)
        if card.id == C.LUNATONE:
            if self.field_counts[C.LUNATONE] > 0:
                return base + 100
            return base + (1350 if self.field_counts[C.SOLROCK] > 0 else 850)
        if card.id in ENERGY_IDS:
            return base + (1100 if self.hand_energy < 2 else 300)
        if card.id in SEARCH_ITEMS:
            return base + 650
        if card.id in SUPPORTERS:
            return base + 500
        if card.id in (C.DUSK_BALL, C.POKE_PAD):
            return base + 620
        if card.id == C.NIGHT_STRETCHER:
            return base + 420
        if card.id == C.SWITCH:
            return base + (650 if self.ready_archeops else 120)
        if card.id == C.SURVIVAL_BRACE:
            return base + (700 if self.field_counts[C.ARCHEOPS] > 0 else 90)
        return base

    def _evolution_card_score(self, card: Card | Pokemon) -> float:
        if card.id == C.ARCHEOPS:
            return 1800
        if card.id == C.ARCHEN:
            return 1200
        if card.id == C.DUDUNSPARCE:
            return 550
        if card.id == C.HARIYAMA:
            return 900
        return self._to_hand_score(card)

    def _discard_or_deck_score(self, card: Card | Pokemon, discard: bool) -> float:
        if discard:
            if card.id in ENERGY_IDS:
                return 650 if self.hand_energy >= 3 and self.hand_basic_fighting >= 2 else 90
            if card.id in (C.CARMINE, C.LARRYS_SKILL, C.LILLIES_DETERMINATION, C.HILDA) and self.hand_counts[card.id] > 1:
                return 620
            if card.id in (C.SOLROCK, C.LUNATONE) and self.field_counts[card.id] > 0:
                return 460
            if card.id == C.BUDDY_BUDDY_POFFIN and self.field_counts[C.LARRYS_STARLY] + self.field_counts[C.DUNSPARCE] >= 2:
                return 560
            if card.id == C.HARIYAMA and self.hand_counts[C.HARIYAMA] > 1:
                return 300
            if card.id == C.ARCHEN and self.hand_counts[C.ARCHEN] > 1:
                return 360
            if card.id in ARCH_LINE:
                return -500
            return 180
        if card.id in RECOVERY_IDS or card.id in ENERGY_IDS:
            return 700
        return 120

    def _score_play(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 0
        data = data_for(card)
        if card.id in SETUP_BASICS:
            return self._score_play_basic(card)
        if data and data.cardType == CardType.POKEMON:
            return self._score_play_basic(card)
        return self._score_play_trainer(card)

    def _score_play_basic(self, card: Card | Pokemon) -> float:
        bench_free = self.me.benchMax - len(self.me.bench)
        if bench_free <= 0:
            return -1
        return 20000 + self._bench_score(card)

    def _score_play_trainer(self, card: Card | Pokemon) -> float:
        if card.id == C.RARE_CANDY:
            if self.field_counts[C.ANTIQUE_PLUME_FOSSIL] > 0 and self.hand_counts[C.ARCHEOPS] > 0:
                return 19000
            return -1
        if card.id == C.ULTRA_BALL:
            if self.hand_counts[C.ARCHEOPS] == 0 or self.hand_counts[C.ARCHEN] == 0:
                return 18200
            return 5000
        if card.id == C.FIGHT_GONG:
            if (
                self.hand_energy < 2
                or self.field_counts[C.ANTIQUE_PLUME_FOSSIL] + self.field_counts[C.ARCHEN] + self.field_counts[C.ARCHEOPS] < 2
                or self.field_counts[C.SOLROCK] + self.field_counts[C.LUNATONE] < 2
            ):
                return 17600
            return 3000
        if card.id in (C.POKE_PAD, C.DUSK_BALL):
            if self.hand_counts[C.ARCHEOPS] == 0 or self.hand_counts[C.ARCHEN] == 0:
                return 17200
            return 4500
        if card.id == C.GRAND_TREE:
            if self.field_counts[C.ARCHEOPS] < 2 and self.field_counts[C.ANTIQUE_PLUME_FOSSIL] + self.field_counts[C.ARCHEN] > 0:
                return 17800
            return 2000
        if card.id == C.BUDDY_BUDDY_POFFIN:
            if self.field_counts[C.LARRYS_STARLY] + self.field_counts[C.DUNSPARCE] < 2:
                return 15000
            return -1
        if card.id == C.NIGHT_STRETCHER:
            if self.discard_counts[C.ARCHEOPS] > 0 or self.discard_counts[C.ARCHEN] > 0:
                return 13000
            if self.discard_counts[C.BASIC_FIGHTING_ENERGY] > 0 and self.hand_energy < 2:
                return 11000
            return -1
        if card.id == C.SWITCH:
            return 12800 if self._should_switch_item() else -1
        if card.id == C.POKEMON_CATCHER:
            if any(board_index > 0 and is_evolved(pokemon) for board_index, pokemon in field_pokemon(self.opponent)):
                return 14600
            return -1
        if card.id == C.NEUTRALIZATION_ZONE:
            if any(prize_count(pokemon) > 1 for _, pokemon in field_pokemon(self.opponent)):
                return 18000
            return 2500
        if card.id == C.PREMIUM_POWER_PRO:
            op_active = self.opponent.active[0] if self.opponent.active else None
            if self.active and self.active.id == C.ARCHEOPS and op_active and 100 < op_active.hp <= 130:
                return 15600
            return 2500
        if card.id == C.SURVIVAL_BRACE:
            return 12000 if self.active and self.active.id == C.ARCHEOPS else 6000 if self.field_counts[C.ARCHEOPS] else -1
        if card.id == C.BOSS_ORDERS:
            if self.state.supporterPlayed:
                return -1
            if any(board_index > 0 and is_evolved(pokemon) for board_index, pokemon in field_pokemon(self.opponent)):
                return 15500
            return -1
        if card.id == C.SALVATORE:
            if self.state.supporterPlayed:
                return -1
            if self.field_counts[C.ANTIQUE_PLUME_FOSSIL] > self.field_counts[C.ARCHEN] + self.field_counts[C.ARCHEOPS]:
                return 17000
            return -1
        if card.id == C.COLRESS_TENACITY:
            if self.state.supporterPlayed:
                return -1
            if self.hand_counts[C.NEUTRALIZATION_ZONE] == 0 or self.hand_energy < 2:
                return 16600
            return 3500
        if card.id == C.LILLIES_DETERMINATION:
            if self.state.supporterPlayed or self.me.deckCount <= 8:
                return -1
            if self.hand_counts[C.ARCHEOPS] == 0 or self.hand_counts[C.ARCHEN] == 0 or not self.ready_archeops:
                return 16400
            return 3600
        if card.id == C.DAWN:
            if self.state.supporterPlayed:
                return -1
            if self.hand_counts[C.ARCHEOPS] == 0 or self.hand_counts[C.ARCHEN] == 0 or self.field_counts[C.ANTIQUE_PLUME_FOSSIL] < 2:
                return 16500
            return 4200
        if card.id == C.HILDA:
            if self.state.supporterPlayed:
                return -1
            if self.hand_counts[C.ARCHEOPS] == 0 or self.hand_energy < 2:
                return 16000
            return 4500
        if card.id == C.LARRYS_SKILL:
            if self.state.supporterPlayed:
                return -1
            if self.hand_counts[C.ARCHEOPS] == 0 or self.hand_counts[C.RARE_CANDY] == 0 or self.hand_energy == 0:
                return 15000
            return -1
        if card.id == C.CARMINE:
            if self.state.supporterPlayed or self.me.deckCount <= 8:
                return -1
            if self.state.turn <= 2 and self.field_counts[C.ARCHEOPS] == 0:
                return 15800
            if not self.ready_archeops and (self.hand_counts[C.ARCHEOPS] == 0 or self.hand_counts[C.ARCHEN] == 0):
                return 12500
            return -1
        return 1000

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id in ENERGY_IDS:
            return 9000 + self._attach_target_score(pokemon, option.inPlayArea == AreaType.ACTIVE)
        if card.id == C.SURVIVAL_BRACE:
            return 8500 + (1500 if pokemon.id == C.ARCHEOPS else 0)
        return 0

    def _attach_target_score(self, pokemon: Pokemon, active: bool) -> float:
        e_count = energy_count(pokemon)
        score = -100
        if pokemon.id == C.ARCHEOPS:
            score = 2200 if e_count < 2 else -200
        elif pokemon.id == C.ARCHEN:
            score = 1700 if e_count < 2 else -180
        elif pokemon.id == C.ANTIQUE_PLUME_FOSSIL:
            score = 1500 if e_count < 2 else -180
        elif pokemon.id == C.LARRYS_STARLY:
            score = 650 if e_count == 0 and not self.ready_archeops else -80
        elif pokemon.id == C.DUNSPARCE:
            score = 250 if e_count == 0 and not self.ready_archeops else -90
        elif pokemon.id == C.SOLROCK:
            score = 650 if e_count == 0 and self.field_counts[C.LUNATONE] > 0 and not self.ready_archeops else -120
        elif pokemon.id == C.LUNATONE:
            score = -250
        elif pokemon.id == C.HARIYAMA:
            score = 1200 if e_count < 3 and not self.ready_archeops else 250
        elif pokemon.id == C.MAKUHITA:
            score = 850 if e_count < 2 and not self.ready_archeops else -80
        if active:
            score += 180
        return score

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.ARCHEOPS:
            score = 16000 + energy_count(pokemon) * 700 + pokemon.hp
            if option.inPlayArea == AreaType.ACTIVE:
                score += 600
            return score
        if card.id == C.ARCHEN:
            return 12000 + energy_count(pokemon) * 500 + pokemon.hp
        if card.id == C.DUDUNSPARCE:
            return 5000 if self.me.deckCount > 8 else -1
        if card.id == C.HARIYAMA:
            score = 12500
            if any(board_index > 0 and is_evolved(pokemon) for board_index, pokemon in field_pokemon(self.opponent)):
                score += 3000
            return score
        return 500

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card is None:
            return 0
        if card.id == C.ARCHEOPS:
            _, target, score = self.best_devolve_target
            if target is not None:
                return 30000 + score
            return -1
        if card.id == C.LUNATONE:
            if self.field_counts[C.SOLROCK] > 0 and self.hand_basic_fighting > 0 and self.me.deckCount > 8:
                return 28500 if not self.ready_archeops else 12000
            return -1
        if card.id == C.GRAND_TREE:
            if self.field_counts[C.ARCHEOPS] < 2 and self.field_counts[C.ANTIQUE_PLUME_FOSSIL] + self.field_counts[C.ARCHEN] > 0:
                return 28500
            return 1
        if card.id == C.DUDUNSPARCE:
            return 18000 if self.me.deckCount > 10 and len(field_pokemon(self.me)) > 1 and not self.ready_archeops else 1000
        if card.id == C.HARIYAMA:
            if any(board_index > 0 and is_evolved(pokemon) for board_index, pokemon in field_pokemon(self.opponent)):
                return 26000
            return 8000
        return 5000

    def _score_attack(self, option) -> float:
        if self.active is None:
            return 0
        if self.active.id == C.ARCHEOPS:
            op_active = self.opponent.active[0] if self.opponent.active else None
            score = 15000
            if op_active is not None:
                score += prize_count(op_active) * 500
                if op_active.hp <= 100:
                    score += 2500
                if is_evolved(op_active):
                    score += TARGET_PRIORITY.get(op_active.id, 900)
            return score
        if self.active.id == C.LARRYS_STARLY and self.hand_energy < 2:
            return 7000
        if self.active.id == C.ARCHEN:
            return 3000
        if self.active.id == C.SOLROCK:
            return 5200 if self.field_counts[C.LUNATONE] > 0 and energy_count(self.active) > 0 else 1200
        if self.active.id == C.LUNATONE:
            return 1000
        if self.active.id == C.HARIYAMA:
            return 12000
        if self.active.id == C.MAKUHITA:
            return 2500
        return 1000

    def _active_choice_score(self, card: Pokemon) -> float:
        score = card.hp + energy_count(card) * 300
        if card.id == C.ARCHEOPS:
            score += 6000
            if energy_count(card) >= 2 and has_fighting_energy(card):
                score += 5000
        elif card.id == C.ARCHEN:
            score += 1400
        elif card.id == C.ANTIQUE_PLUME_FOSSIL:
            score += 850
        elif card.id == C.LARRYS_STARLY:
            score += 600 if self.hand_energy < 2 else 80
        elif card.id == C.SOLROCK:
            score += 1600 if self.field_counts[C.LUNATONE] > 0 else 500
        elif card.id == C.LUNATONE:
            score += 1400 if self.field_counts[C.SOLROCK] > 0 else 450
        elif card.id == C.HARIYAMA:
            score += 3600 + energy_count(card) * 350
        elif card.id == C.MAKUHITA:
            score += 900
        return score

    def _has_fossil_without_archeops(self) -> bool:
        return self.field_counts[C.ANTIQUE_PLUME_FOSSIL] + self.field_counts[C.ARCHEN] > self.field_counts[C.ARCHEOPS]

    def _should_retreat(self) -> bool:
        if self.active is None:
            return False
        if self.active.id == C.ARCHEOPS and energy_count(self.active) >= 2:
            return False
        return any(
            pokemon.id == C.ARCHEOPS and energy_count(pokemon) >= 2 and has_fighting_energy(pokemon)
            for _, pokemon in field_pokemon(self.me)
        )

    def _should_switch_item(self) -> bool:
        return self._should_retreat()


_DIAG = {"calls": 0, "fallback": 0}


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck
    return ArcheopsPolicy(obs).choose()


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
