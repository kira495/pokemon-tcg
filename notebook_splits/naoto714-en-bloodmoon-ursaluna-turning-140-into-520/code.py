# Extracted from naoto714__en-bloodmoon-ursaluna-turning-140-into-520.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 12]
# [IPython cell magic] %%writefile deck.csv
135
135
135
135
1073
1073
1073
1073
1074
1074
1074
1074
65
65
66
66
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
6
6
6
6
6
6
1086
1086
1086
1086
1142
1142
1142
1142
1123
1123
1123
1123
1118
11
11
1247
1189
1189
1189
1194
1194
1182
1182
1182
1227
1184
1194
1194

# %% [notebook cell 13]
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
    MIST_ENERGY = 11

    BLOODMOON_URSALUNA = 135
    DUNSPARCE = 65
    DUDUNSPARCE = 66
    LUNATONE = 675
    SOLROCK = 676
    BUNNELBY = 1073
    DIGGERSBY = 1074

    BUDDY_BUDDY_POFFIN = 1086
    PRIME_CATCHER = 1088
    ENERGY_RETRIEVAL = 1118
    ULTRA_BALL = 1121
    SWITCH = 1123
    HEAVY_BATON = 1160
    COUNTER_GAIN = 1168
    PREMIUM_POWER_PRO = 1141
    FIGHTING_GONG = 1142
    POKE_PAD = 1152
    BOSS_ORDERS = 1182
    LANAS_AID = 1184
    SALVATORE = 1189
    CARMINE = 1192
    COLRESS_TENACITY = 1194
    JUDGE = 1213
    HILDA = 1225
    LILLIES_DETERMINATION = 1227
    TARRAGON = 1238
    NEUTRALIZATION_ZONE = 1247
    LIVELY_STADIUM = 1251


ATTACK_MAD_BITE = 175
ATTACK_COSMIC_BEAM = 980
ATTACK_EARTHQUAKE = 1550

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

MODE = "diggersby" if C.DIGGERSBY in my_deck else "lunasol"

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}

SUPPORTERS = {
    C.BOSS_ORDERS,
    C.CARMINE,
    C.LILLIES_DETERMINATION,
    C.TARRAGON,
}

CORE_POKEMON = {
    C.BLOODMOON_URSALUNA,
    C.LUNATONE,
    C.SOLROCK,
    C.BUNNELBY,
    C.DIGGERSBY,
    C.DUNSPARCE,
    C.DUDUNSPARCE,
}

_DIAG = {"calls": 0, "fallback": 0, "last_error": ""}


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
        player = obs.current.players[obs.current.yourIndex if player_index is None else player_index]
        if area == AreaType.DECK:
            return obs.select.deck[index] if obs.select and obs.select.deck else None
        if area == AreaType.HAND:
            return player.hand[index] if player.hand else None
        if area == AreaType.DISCARD:
            return player.discard[index]
        if area == AreaType.ACTIVE:
            return player.active[index]
        if area == AreaType.BENCH:
            return player.bench[index]
        if area == AreaType.PRIZE:
            return player.prize[index]
        if area == AreaType.STADIUM:
            return obs.current.stadium[index]
        if area == AreaType.LOOKING:
            return obs.current.looking[index] if obs.current.looking else None
    except Exception:
        return None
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
    cards = list(getattr(pokemon, "energyCards", None) or [])
    if cards:
        return len(cards)
    return len(getattr(pokemon, "energies", None) or [])


def has_tool(pokemon: Pokemon | None, tool_id: int) -> bool:
    if pokemon is None:
        return False
    return any(card_id(tool) == tool_id for tool in (getattr(pokemon, "tools", None) or []))


def damage_on(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return max(0, int(getattr(pokemon, "maxHp", 0) or 0) - int(getattr(pokemon, "hp", 0) or 0))


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


def is_energy(card: Card | Pokemon | None) -> bool:
    data = data_for(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


class BloodmoonPolicy:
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

        self.field_counts = defaultdict(int)
        self.hand_counts = defaultdict(int)
        self.discard_counts = defaultdict(int)
        self.hand_fighting = 0
        self.hand_energy = 0
        self.discard_fighting = 0
        self._count_cards()

    def _count_cards(self) -> None:
        for _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in self.me.hand or []:
            self.hand_counts[card.id] += 1
            if is_energy(card):
                self.hand_energy += 1
            if card.id == C.BASIC_FIGHTING_ENERGY:
                self.hand_fighting += 1
        for card in self.me.discard or []:
            self.discard_counts[card.id] += 1
            if card.id == C.BASIC_FIGHTING_ENERGY:
                self.discard_fighting += 1

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        scores = [self._score_option(option) for option in self.select.option]
        ranked = [idx for idx, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]
        if self.select.minCount == 0 and max(scores, default=-1) < 0:
            return []
        return ranked[: self.select.maxCount]

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number or 0)
        if option.type == OptionType.YES:
            if self.context == SelectContext.IS_FIRST:
                return 10
            return 100
        if option.type == OptionType.NO:
            if self.context in (SelectContext.IS_FIRST, SelectContext.MULLIGAN):
                return 200
            return 10
        if option.type == OptionType.CARD:
            return self._score_card_choice(option)
        if option.type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
            return self._score_energy_choice(option)
        if option.type == OptionType.PLAY:
            return self._score_play(option)
        if option.type == OptionType.ATTACH:
            return self._score_attach(option)
        if option.type == OptionType.EVOLVE:
            return self._score_evolve(option)
        if option.type == OptionType.ABILITY:
            return self._score_ability(option)
        if option.type == OptionType.RETREAT:
            return 22000 if self._should_switch() else -1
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
            return self._opponent_target_score(card)

        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return self._setup_active_score(card)
        if self.context in (SelectContext.SETUP_BENCH_POKEMON, SelectContext.TO_BENCH):
            return self._bench_score(card)
        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            return self._active_choice_score(card) if isinstance(card, Pokemon) else 0
        if self.context == SelectContext.TO_HAND:
            return self._to_hand_score(card)
        if self.context in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            if card.id in (C.DIGGERSBY, C.BUNNELBY):
                return 2400
            if card.id in (C.DUDUNSPARCE, C.DUNSPARCE):
                return 1600
            return self._to_hand_score(card)
        if self.context == SelectContext.ATTACH_FROM and isinstance(card, Pokemon):
            return self._attach_target_score(card, option.area == AreaType.ACTIVE)
        if self.context == SelectContext.DISCARD:
            return self._discard_score(card)
        if self.context in (SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return self._to_deck_score(card)
        return self._to_hand_score(card) * 0.1

    def _score_energy_choice(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, option.playerIndex)
        if card is not None and card.id == C.BASIC_FIGHTING_ENERGY:
            return 1200
        return 100

    def _setup_active_score(self, card: Card | Pokemon) -> float:
        if MODE == "lunasol":
            if card.id == C.SOLROCK:
                return 1500
            if card.id == C.LUNATONE:
                return 900
        else:
            if card.id == C.BUNNELBY:
                return 1500
            if card.id == C.DUNSPARCE:
                return 850
        if card.id == C.BLOODMOON_URSALUNA:
            return 100
        return 300

    def _bench_score(self, card: Card | Pokemon) -> float:
        if card.id == C.BLOODMOON_URSALUNA:
            return 1900 if self.hand_fighting >= 2 and self._marker_ready_or_active() else 450
        if MODE == "lunasol":
            if card.id == C.SOLROCK:
                return 1700 if self.field_counts[C.SOLROCK] < 2 else 150
            if card.id == C.LUNATONE:
                return 1800 if self.field_counts[C.LUNATONE] < 1 else 100
        else:
            if card.id == C.BUNNELBY:
                return 1700 if self.field_counts[C.BUNNELBY] + self.field_counts[C.DIGGERSBY] < 2 else 120
            if card.id == C.DUNSPARCE:
                return 900 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 1 else 100
        return 200

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        base = 100 - self.hand_counts[card.id] * 20
        if card.id == C.BASIC_FIGHTING_ENERGY:
            return base + (1900 if self.hand_fighting < 3 else 650)
        if card.id == C.BLOODMOON_URSALUNA:
            return base + (1800 if self.field_counts[C.BLOODMOON_URSALUNA] < 1 else 700)
        if MODE == "lunasol":
            if card.id == C.SOLROCK:
                return base + (1700 if self.field_counts[C.SOLROCK] < 1 else 350)
            if card.id == C.LUNATONE:
                return base + (1650 if self.field_counts[C.LUNATONE] < 1 else 250)
        else:
            if card.id == C.DIGGERSBY:
                return base + (1900 if self.field_counts[C.BUNNELBY] > self.field_counts[C.DIGGERSBY] else 500)
            if card.id == C.BUNNELBY:
                return base + (1600 if self.field_counts[C.BUNNELBY] + self.field_counts[C.DIGGERSBY] < 2 else 250)
            if card.id == C.DUDUNSPARCE:
                return base + (1050 if self.field_counts[C.DUNSPARCE] > self.field_counts[C.DUDUNSPARCE] else 220)
            if card.id == C.DUNSPARCE:
                return base + (700 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 1 else 120)
        if card.id in (C.FIGHTING_GONG, C.POKE_PAD, C.ULTRA_BALL):
            return base + 800
        if card.id in (C.ENERGY_RETRIEVAL, C.TARRAGON):
            return base + (1200 if self.discard_fighting >= 2 else 350)
        if card.id == C.SWITCH:
            return base + 700
        if card.id == C.BOSS_ORDERS:
            return base + (1100 if self._has_damaged_bench_target() else 400)
        if card.id in SUPPORTERS:
            return base + 450
        return base

    def _discard_score(self, card: Card | Pokemon) -> float:
        if card.id == C.BASIC_FIGHTING_ENERGY:
            return 600 if self.hand_fighting > 4 else -500
        if card.id in SUPPORTERS and self.hand_counts[card.id] > 1:
            return 520
        if card.id == C.BLOODMOON_URSALUNA and self.hand_counts[card.id] > 1:
            return 300
        if MODE == "lunasol" and card.id in (C.SOLROCK, C.LUNATONE) and self.field_counts[card.id] > 0:
            return 380
        if MODE == "diggersby" and card.id == C.BUNNELBY and self.field_counts[C.BUNNELBY] + self.field_counts[C.DIGGERSBY] >= 2:
            return 380
        if card.id in (C.DUNSPARCE, C.DUDUNSPARCE) and self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] > 0:
            return 320
        if card.id in (C.ENERGY_RETRIEVAL, C.FIGHTING_GONG) and self.hand_counts[card.id] > 1:
            return 300
        return 80

    def _to_deck_score(self, card: Card | Pokemon) -> float:
        if card.id in CORE_POKEMON or card.id == C.BASIC_FIGHTING_ENERGY:
            return 800
        return 150

    def _score_play(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 0
        data = data_for(card)
        if data and data.cardType == CardType.POKEMON:
            if self.me.benchMax - len(self.me.bench) <= 0:
                return -1
            if card.id == C.BLOODMOON_URSALUNA and self.hand_fighting < 2:
                return -1
            return 20000 + self._bench_score(card)
        return self._score_play_trainer(card)

    def _score_play_trainer(self, card: Card | Pokemon) -> float:
        if card.id == C.FIGHTING_GONG:
            if self.hand_fighting < 3 or self.hand_counts[C.BLOODMOON_URSALUNA] == 0 or not self._has_marker_available():
                return 19000
            return 3500
        if card.id == C.BUDDY_BUDDY_POFFIN:
            if MODE == "diggersby" and self.field_counts[C.BUNNELBY] + self.field_counts[C.DIGGERSBY] < 2:
                return 19200
            return -1
        if card.id == C.POKE_PAD:
            if self.hand_counts[C.BLOODMOON_URSALUNA] == 0 or not self._has_marker_available():
                return 18800
            return 3000
        if card.id == C.ULTRA_BALL:
            if MODE == "diggersby" and self.field_counts[C.BUNNELBY] > 0 and self.hand_counts[C.DIGGERSBY] == 0:
                return 18700
            if self.hand_counts[C.BLOODMOON_URSALUNA] == 0:
                return 16500
            return 2200
        if card.id == C.ENERGY_RETRIEVAL:
            return 18600 if self.discard_fighting >= 2 and self.hand_fighting < 3 else -1
        if card.id == C.SWITCH:
            return 23000 if self._should_switch() else -1
        if card.id == C.PRIME_CATCHER:
            return 24500 if self._has_damaged_bench_target() or self._should_switch() else -1
        if card.id == C.NEUTRALIZATION_ZONE:
            if any(prize_count(pokemon) > 1 for _, pokemon in field_pokemon(self.opponent)):
                return 18000
            return 2500
        if card.id == C.PREMIUM_POWER_PRO:
            if self.active and self.active.id == C.BLOODMOON_URSALUNA and self._power_pro_changes_ko():
                return 21000
            return 1800
        if card.id == C.LIVELY_STADIUM:
            stadium_id = self.state.stadium[0].id if self.state.stadium else 0
            return 19500 if stadium_id == 1244 else 4500
        if card.id == C.BOSS_ORDERS:
            if self.state.supporterPlayed:
                return -1
            return 22000 if self._has_damaged_bench_target() else -1
        if card.id == C.TARRAGON:
            if self.state.supporterPlayed:
                return -1
            recoverable = self.discard_fighting + self.discard_counts[C.BLOODMOON_URSALUNA]
            if MODE == "lunasol":
                recoverable += self.discard_counts[C.SOLROCK] + self.discard_counts[C.LUNATONE]
            else:
                recoverable += self.discard_counts[C.BUNNELBY] + self.discard_counts[C.DIGGERSBY]
            return 20500 if recoverable >= 3 and (self.hand_fighting < 3 or self.hand_counts[C.BLOODMOON_URSALUNA] == 0) else -1
        if card.id == C.LANAS_AID:
            if self.state.supporterPlayed:
                return -1
            recoverable = self.discard_fighting + sum(self.discard_counts[p] for p in CORE_POKEMON)
            return 19800 if recoverable >= 3 else -1
        if card.id == C.SALVATORE:
            if self.state.supporterPlayed:
                return -1
            return 23000 if MODE == "diggersby" and self.field_counts[C.BUNNELBY] > 0 else -1
        if card.id == C.HILDA:
            if self.state.supporterPlayed:
                return -1
            return 20500 if MODE == "diggersby" and (self.hand_counts[C.DIGGERSBY] == 0 or self.hand_fighting < 3) else -1
        if card.id == C.COLRESS_TENACITY:
            if self.state.supporterPlayed:
                return -1
            return 19000 if self.hand_counts[C.NEUTRALIZATION_ZONE] == 0 or self.hand_fighting < 3 else -1
        if card.id == C.JUDGE:
            if self.state.supporterPlayed or self.me.deckCount <= 8:
                return -1
            return 18000 if any(p.id in {741, 742, 743} for _, p in field_pokemon(self.opponent)) else 3000
        if card.id == C.LILLIES_DETERMINATION:
            if self.state.supporterPlayed or self.me.deckCount <= 8:
                return -1
            return 17500 if len(self.me.hand) <= 5 or self.state.turn <= 3 else 3500
        if card.id == C.CARMINE:
            if self.state.supporterPlayed or self.me.deckCount <= 8:
                return -1
            if self.hand_fighting >= 2 and self.hand_counts[C.BLOODMOON_URSALUNA] > 0:
                return 2200
            return 16800 if self.state.turn <= 2 or len(self.me.hand) <= 3 else 2500
        return 1000

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.BASIC_FIGHTING_ENERGY:
            return 10000 + self._attach_target_score(pokemon, option.inPlayArea == AreaType.ACTIVE)
        if card.id == C.MIST_ENERGY:
            if pokemon.id == C.BLOODMOON_URSALUNA and energy_count(pokemon) >= 2:
                return 20500
            if pokemon.id == C.DIGGERSBY and energy_count(pokemon) < 1:
                return 14500
            return 500
        if card.id == C.COUNTER_GAIN:
            if not self._counter_gain_live():
                return 500
            if pokemon.id == C.BLOODMOON_URSALUNA and energy_count(pokemon) >= 2 and damage_on(self.op_active) > 0:
                return 20500
            if pokemon.id == C.DIGGERSBY and energy_count(pokemon) == 0 and damage_on(self.op_active) == 0:
                return 19500
            return 12000 if pokemon.id == C.BLOODMOON_URSALUNA else 3000
        if card.id == C.HEAVY_BATON:
            active_bonus = 4500 if option.inPlayArea == AreaType.ACTIVE else 0
            return 14000 + active_bonus + (2500 if pokemon.id == C.BLOODMOON_URSALUNA else 100)
        return 0

    def _attach_target_score(self, pokemon: Pokemon, active: bool) -> float:
        count = energy_count(pokemon)
        if pokemon.id == C.BLOODMOON_URSALUNA:
            score = 3500 if not self._ursaluna_ready(pokemon) else -300
        elif MODE == "lunasol" and pokemon.id == C.SOLROCK:
            score = 1900 if count < 1 and self.field_counts[C.LUNATONE] > 0 else -200
        elif MODE == "diggersby" and pokemon.id in (C.BUNNELBY, C.DIGGERSBY):
            score = 1900 if not self._diggersby_ready(pokemon) else -200
        else:
            score = -400
        if active:
            score += 150
        return score

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.DIGGERSBY:
            return 24000 + energy_count(pokemon) * 500 + (500 if option.inPlayArea == AreaType.ACTIVE else 0)
        if card.id == C.DUDUNSPARCE:
            return 13500 if self.me.deckCount > 10 else -1
        return 500

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card is None:
            return 0
        if card.id == C.BLOODMOON_URSALUNA:
            return 30000 if self.hand_fighting > 0 and energy_count(card) < 2 else -1
        if card.id == C.LUNATONE:
            return 26000 if self.field_counts[C.SOLROCK] > 0 and self.hand_fighting > 4 and self.me.deckCount > 8 else -1
        if card.id == C.DUDUNSPARCE:
            return 20500 if self.me.deckCount > 10 else -1
        return 4000

    def _score_attack(self, option) -> float:
        if self.active is None:
            return 0
        if option.attackId == ATTACK_MAD_BITE or self.active.id == C.BLOODMOON_URSALUNA:
            score = 16000 + damage_on(self.op_active) * 20
            if self._mad_bite_kos(self.op_active):
                score += 8000 + prize_count(self.op_active) * 1200
            return score
        if option.attackId == ATTACK_COSMIC_BEAM or self.active.id == C.SOLROCK:
            return 15500 if self.field_counts[C.LUNATONE] > 0 else 1200
        if option.attackId == ATTACK_EARTHQUAKE or self.active.id == C.DIGGERSBY:
            return 16000
        if self.active.id == C.BUNNELBY:
            return 3500
        if self.active.id == C.LUNATONE:
            return 1200
        return 1000

    def _active_choice_score(self, pokemon: Pokemon) -> float:
        score = pokemon.hp + energy_count(pokemon) * 250
        if pokemon.id == C.BLOODMOON_URSALUNA:
            score += 5000 if self._ursaluna_ready(pokemon) and damage_on(self.op_active) > 0 else 1200
            if self._ursaluna_ready(pokemon) and self._mad_bite_kos(self.op_active):
                score += 6000
        elif MODE == "lunasol" and pokemon.id == C.SOLROCK:
            score += 4200 if energy_count(pokemon) >= 1 and self.field_counts[C.LUNATONE] > 0 else 700
        elif MODE == "diggersby" and pokemon.id == C.DIGGERSBY:
            score += 4200 if self._diggersby_ready(pokemon) else 700
        elif MODE == "diggersby" and pokemon.id == C.BUNNELBY:
            score += 800
        elif pokemon.id == C.LUNATONE:
            score += 300
        return score

    def _opponent_target_score(self, pokemon: Pokemon) -> float:
        damage = damage_on(pokemon)
        score = prize_count(pokemon) * 1200 + damage * 12 + energy_count(pokemon) * 180 + pokemon.hp
        if damage > 0:
            score += 4000
            if 100 + 3 * damage >= pokemon.hp:
                score += 6000
        return score

    def _mad_bite_kos(self, pokemon: Pokemon | None) -> bool:
        if pokemon is None:
            return False
        return 100 + 3 * damage_on(pokemon) >= pokemon.hp

    def _power_pro_changes_ko(self) -> bool:
        if self.op_active is None:
            return False
        damage = damage_on(self.op_active)
        normal = 100 + 3 * damage
        return normal < self.op_active.hp <= normal + 30

    def _has_damaged_bench_target(self) -> bool:
        return any(index > 0 and damage_on(pokemon) > 0 for index, pokemon in field_pokemon(self.opponent))

    def _ursaluna_ready(self, pokemon: Pokemon | None) -> bool:
        if pokemon is None or pokemon.id != C.BLOODMOON_URSALUNA:
            return False
        if energy_count(pokemon) >= 3:
            return True
        return (
            energy_count(pokemon) >= 2
            and self._counter_gain_live()
            and has_tool(pokemon, C.COUNTER_GAIN)
        )

    def _counter_gain_live(self) -> bool:
        my_prizes = len(getattr(self.me, "prize", None) or [])
        op_prizes = len(getattr(self.opponent, "prize", None) or [])
        return my_prizes > op_prizes

    def _diggersby_ready(self, pokemon: Pokemon | None) -> bool:
        if pokemon is None or pokemon.id != C.DIGGERSBY:
            return False
        return energy_count(pokemon) >= 1 or (
            self._counter_gain_live() and has_tool(pokemon, C.COUNTER_GAIN)
        )

    def _has_marker_available(self) -> bool:
        if MODE == "lunasol":
            return (
                self.field_counts[C.SOLROCK] > 0
                or self.hand_counts[C.SOLROCK] > 0
            ) and (
                self.field_counts[C.LUNATONE] > 0
                or self.hand_counts[C.LUNATONE] > 0
            )
        return (
            self.field_counts[C.BUNNELBY] + self.field_counts[C.DIGGERSBY] > 0
            or self.hand_counts[C.BUNNELBY] > 0
        )

    def _marker_ready_or_active(self) -> bool:
        if self.active is not None:
            if MODE == "lunasol" and self.active.id == C.SOLROCK and energy_count(self.active) >= 1 and self.field_counts[C.LUNATONE] > 0:
                return True
            if MODE == "diggersby" and self.active.id == C.DIGGERSBY and self._diggersby_ready(self.active):
                return True
        for _, pokemon in field_pokemon(self.me):
            if MODE == "lunasol" and pokemon.id == C.SOLROCK and energy_count(pokemon) >= 1 and self.field_counts[C.LUNATONE] > 0:
                return True
            if MODE == "diggersby" and pokemon.id == C.DIGGERSBY and self._diggersby_ready(pokemon):
                return True
        return False

    def _should_switch(self) -> bool:
        if self.active is None:
            return False
        if self.active.id == C.BLOODMOON_URSALUNA and self._ursaluna_ready(self.active):
            return False
        if MODE == "lunasol" and self.active.id == C.SOLROCK and energy_count(self.active) >= 1 and self.field_counts[C.LUNATONE] > 0 and damage_on(self.op_active) == 0:
            return False
        if MODE == "diggersby" and self.active.id == C.DIGGERSBY and self._diggersby_ready(self.active) and damage_on(self.op_active) == 0:
            return False
        for _, pokemon in field_pokemon(self.me):
            if pokemon.id == C.BLOODMOON_URSALUNA and self._ursaluna_ready(pokemon) and damage_on(self.op_active) > 0:
                return True
            if MODE == "lunasol" and pokemon.id == C.SOLROCK and energy_count(pokemon) >= 1 and self.field_counts[C.LUNATONE] > 0 and damage_on(self.op_active) == 0:
                return True
            if MODE == "diggersby" and pokemon.id == C.DIGGERSBY and self._diggersby_ready(pokemon) and damage_on(self.op_active) == 0:
                return True
        return False


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck
    return BloodmoonPolicy(obs).choose()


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
