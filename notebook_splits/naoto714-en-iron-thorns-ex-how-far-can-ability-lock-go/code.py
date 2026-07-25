# Extracted from naoto714__en-iron-thorns-ex-how-far-can-ability-lock-go.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
37
37
37
37
87
87
87
87
313
313
313
313
80
80
80
80
1121
1121
1121
1121
1192
1192
1192
1192
1227
1227
1227
1227
1182
1182
1182
1123
1123
1123
1123
1116
1116
1116
1163
1163
1118
1097
1119
1089
11
11
4
4
4
4
4
4
4
4
4
5
5
5
5
5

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
    MIST_ENERGY = 11
    BASIC_LIGHTNING_ENERGY = 4
    BASIC_PSYCHIC_ENERGY = 5

    IRON_THORNS_EX = 37
    IRON_CROWN_EX = 80
    MIRAIDON = 87
    MIRAIDON_EX = 313

    REBOOT_POD = 1089
    NIGHT_STRETCHER = 1097
    ENERGY_SWITCH = 1116
    ENERGY_RETRIEVAL = 1118
    ENERGY_SEARCH = 1119
    ULTRA_BALL = 1121
    SWITCH = 1123
    POWERGLASS = 1163
    BOSS_ORDERS = 1182
    CARMINE = 1192
    LILLIES_DETERMINATION = 1227


ATTACK_VOLT_CYCLONE = 29
ATTACK_TWIN_SHOTELS = 95
ATTACK_PEAK_ACCELERATION = 105
ATTACK_SPARKING_STRIKE = 106
ATTACK_REPULSION_BOLT = 436
ATTACK_CYBER_DRIVE = 437

FUTURE_POKEMON = {
    C.IRON_THORNS_EX,
    C.IRON_CROWN_EX,
    C.MIRAIDON,
    C.MIRAIDON_EX,
}

DRAGAPULT_ENGINE_IDS = {119, 120, 121}
ALAKAZAM_ENGINE_IDS = {66, 305, 741, 742, 743}
ABOMASNOW_ENGINE_IDS = {721, 722, 723}

PRIMARY_ATTACKERS = {
    C.IRON_THORNS_EX,
    C.MIRAIDON_EX,
}

SUPPORTERS = {
    C.BOSS_ORDERS,
    C.CARMINE,
    C.LILLIES_DETERMINATION,
}

SEARCH_AND_RECOVERY = {
    C.REBOOT_POD,
    C.NIGHT_STRETCHER,
    C.ENERGY_SWITCH,
    C.ENERGY_RETRIEVAL,
    C.ENERGY_SEARCH,
    C.ULTRA_BALL,
}

RECOVERY_IDS = FUTURE_POKEMON | {
    C.BASIC_LIGHTNING_ENERGY,
    C.BASIC_PSYCHIC_ENERGY,
    C.MIST_ENERGY,
}

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}

_DIAG = {"calls": 0, "fallback": 0, "last_error": ""}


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


def energy_cards(pokemon: Pokemon | None) -> list[Card]:
    return list(getattr(pokemon, "energyCards", None) or [])


def energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    cards = energy_cards(pokemon)
    if cards:
        return len(cards)
    return len(getattr(pokemon, "energies", None) or [])


def typed_energy_count(pokemon: Pokemon | None, energy_id: int) -> int:
    if pokemon is None:
        return 0
    cards = energy_cards(pokemon)
    if cards:
        return sum(1 for card in cards if card.id == energy_id)
    return sum(1 for energy in (getattr(pokemon, "energies", None) or []) if int(energy) == energy_id)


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


class IronThornsPolicy:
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
        self.hand_lightning = 0
        self.hand_psychic = 0
        self.hand_energy = 0
        self.deck_count = int(getattr(self.me, "deckCount", 0) or 0)
        self.opponent_ids = {pokemon.id for _, pokemon in field_pokemon(self.opponent)}
        self._count_cards()

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        scores = [self._score_option(option) for option in self.select.option]
        ranked = [idx for idx, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        if self.select.minCount == 0 and max(scores, default=-1) < 0:
            return []
        return ranked[: self.select.maxCount]

    def _count_cards(self) -> None:
        for _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in self.me.hand or []:
            self.hand_counts[card.id] += 1
            if is_energy(card):
                self.hand_energy += 1
            if card.id == C.BASIC_LIGHTNING_ENERGY:
                self.hand_lightning += 1
            elif card.id == C.BASIC_PSYCHIC_ENERGY:
                self.hand_psychic += 1
        for card in self.me.discard or []:
            self.discard_counts[card.id] += 1

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number or 0)
        if option.type == OptionType.YES:
            return 20 if self.context == SelectContext.IS_FIRST else 80
        if option.type == OptionType.NO:
            return 120 if self.context in (SelectContext.IS_FIRST, SelectContext.MULLIGAN) else 10
        if option.type == OptionType.CARD:
            return self._score_card_option(option)
        if option.type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
            return self._score_energy_option(option)
        if option.type == OptionType.PLAY:
            return self._score_play(option)
        if option.type == OptionType.ATTACH:
            return self._score_attach(option)
        if option.type == OptionType.ABILITY:
            return self._score_ability(option)
        if option.type == OptionType.RETREAT:
            return 12800 if self._should_retreat() else 20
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
            if pokemon and pokemon.id in PRIMARY_ATTACKERS and energy_count(pokemon) <= 2:
                return 30
            return 600
        if self.context in (SelectContext.TO_HAND_ENERGY, SelectContext.TO_DECK_ENERGY):
            return self._energy_need_score(card)
        if self.context == SelectContext.ATTACH_FROM:
            return self._energy_need_score(card) + self._attach_target_score(pokemon, active=False) * 0.2
        return self._energy_need_score(card)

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
        if cid == C.ULTRA_BALL:
            if self.deck_count <= 8:
                return 100
            if self.field_counts[C.MIRAIDON] == 0 and self.state.turn <= 4:
                return 17600
            if self.field_counts[C.IRON_THORNS_EX] == 0:
                return 17000
            if self.field_counts[C.IRON_CROWN_EX] < 2:
                return 12800
            return 6200
        if cid == C.REBOOT_POD:
            future_count = sum(self.field_counts[pokemon_id] for pokemon_id in FUTURE_POKEMON)
            discarded_energy = self.discard_counts[C.BASIC_LIGHTNING_ENERGY] + self.discard_counts[C.BASIC_PSYCHIC_ENERGY]
            if future_count >= 2 and discarded_energy >= 2:
                return 19600 + future_count * 500
            if future_count >= 2 and discarded_energy >= 1 and self._needs_attack_energy():
                return 14200
            return 300
        if cid == C.ENERGY_SEARCH:
            return 13400 if self.hand_energy <= 1 else 2600
        if cid == C.ENERGY_RETRIEVAL:
            discarded_energy = self.discard_counts[C.BASIC_LIGHTNING_ENERGY] + self.discard_counts[C.BASIC_PSYCHIC_ENERGY]
            return 12600 if discarded_energy >= 2 and self.hand_energy <= 2 else 600
        if cid == C.NIGHT_STRETCHER:
            if any(self.discard_counts[recover_id] > 0 for recover_id in RECOVERY_IDS):
                if len([pokemon for pokemon in self._my_board() if pokemon is not None]) <= 2:
                    return 15000
                return 11200
            return 400
        if cid == C.ENERGY_SWITCH:
            return 13700 if self._needs_energy_switch() else 500
        if cid == C.SWITCH:
            return 13200 if self._should_switch_item() else 90
        if cid == C.POWERGLASS:
            target = self._best_powerglass_target()
            return 12600 if target is not None else 250
        if cid in SUPPORTERS:
            return self._supporter_score(cid)
        return 1000

    def _supporter_score(self, cid: int) -> float:
        if self.state.supporterPlayed:
            return -1
        if cid == C.BOSS_ORDERS:
            return 15400 if self._best_boss_target()[1] > 0 else -1
        if cid == C.LILLIES_DETERMINATION:
            if self.deck_count <= 8:
                return -1
            if len(self.me.hand or []) <= 4 or self.field_counts[C.MIRAIDON] == 0:
                return 15100
            return 4300
        if cid == C.CARMINE:
            if self.deck_count <= 8:
                return -1
            if self.state.turn <= 2 or len(self.me.hand or []) <= 3:
                return 14900
            return 1900
        return 1000

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id in (C.BASIC_LIGHTNING_ENERGY, C.BASIC_PSYCHIC_ENERGY, C.MIST_ENERGY):
            return 9000 + self._attach_target_score(pokemon, option.inPlayArea == AreaType.ACTIVE, card.id)
        if card.id == C.POWERGLASS:
            return 8500 + self._tool_target_score(pokemon)
        return 200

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
        if option.attackId == ATTACK_PEAK_ACCELERATION:
            score = 18200 if self._needs_acceleration() else 5200
            if self.state.turn <= 4:
                score += 4500
            if op_hp and self._future_damage(40, active) >= op_hp:
                score += 6000
            return score
        if option.attackId == ATTACK_VOLT_CYCLONE:
            dmg = self._future_damage(140, active)
            score = 9400 + dmg * 7
            if self._lock_is_valuable():
                score += 3600
            if op_hp and dmg >= op_hp:
                score += 9000
            return score
        if option.attackId == ATTACK_REPULSION_BOLT:
            dmg = self._future_damage(160 if damage_on(op) > 0 else 60, active)
            score = 7200 + dmg * 8
            if damage_on(op) > 0:
                score += 2800
            if op_hp and dmg >= op_hp:
                score += 8500
            return score
        if option.attackId == ATTACK_CYBER_DRIVE:
            dmg = self._future_damage(220, active)
            score = 10200 + dmg * 7
            if op_hp and dmg >= op_hp:
                score += 9000
            if self._lock_is_valuable() and self._ready_iron_thorns() is not None:
                score -= 1200
            return score
        if option.attackId == ATTACK_SPARKING_STRIKE:
            dmg = self._future_damage(160, active)
            score = 6000 + dmg * 6
            if op_hp and dmg >= op_hp:
                score += 7200
            return score
        if option.attackId == ATTACK_TWIN_SHOTELS:
            return 7600 if self._opponent_has_low_bench() else 4200
        return 2000

    def _setup_active_score(self, card: Card | Pokemon) -> float:
        if card.id == C.MIRAIDON:
            return 1900
        if card.id == C.IRON_THORNS_EX:
            return 1550
        if card.id == C.MIRAIDON_EX:
            return 1120
        if card.id == C.IRON_CROWN_EX:
            return 680
        return 80

    def _bench_score(self, card: Card | Pokemon) -> float:
        if card.id == C.IRON_CROWN_EX:
            return 1600 if self.field_counts[C.IRON_CROWN_EX] < 3 else 260
        if card.id == C.IRON_THORNS_EX:
            return 1500 if self.field_counts[C.IRON_THORNS_EX] < 2 else 280
        if card.id == C.MIRAIDON_EX:
            return 1340 if self.field_counts[C.MIRAIDON_EX] < 2 else 250
        if card.id == C.MIRAIDON:
            return 1450 if self.field_counts[C.MIRAIDON] < 1 else 180
        return 100

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        base = 100 - self.hand_counts[card.id] * 25
        if card.id == C.MIRAIDON and self.field_counts[C.MIRAIDON] == 0:
            return base + 1600
        if card.id == C.IRON_THORNS_EX:
            return base + (1500 if self.field_counts[C.IRON_THORNS_EX] < 2 else 260)
        if card.id == C.IRON_CROWN_EX:
            return base + (1450 if self.field_counts[C.IRON_CROWN_EX] < 3 else 220)
        if card.id == C.MIRAIDON_EX:
            return base + (1320 if self.field_counts[C.MIRAIDON_EX] < 2 else 250)
        if card.id == C.BASIC_LIGHTNING_ENERGY:
            return base + (1250 if self.hand_lightning < 2 else 360)
        if card.id == C.BASIC_PSYCHIC_ENERGY:
            return base + (1080 if self.hand_psychic < 1 else 320)
        if card.id == C.MIST_ENERGY:
            return base + (900 if self._mist_energy_is_relevant() else 160)
        if card.id in (C.ULTRA_BALL, C.ENERGY_SEARCH, C.ENERGY_SWITCH):
            return base + 860
        if card.id in SUPPORTERS:
            return base + 730
        if card.id == C.NIGHT_STRETCHER:
            return base + 800
        if card.id == C.REBOOT_POD:
            return base + 1100
        if card.id == C.POWERGLASS:
            return base + 540
        return base

    def _discard_score(self, card: Card | Pokemon) -> float:
        if card.id in (C.BASIC_LIGHTNING_ENERGY, C.BASIC_PSYCHIC_ENERGY):
            discarded = self.discard_counts[C.BASIC_LIGHTNING_ENERGY] + self.discard_counts[C.BASIC_PSYCHIC_ENERGY]
            return 820 if discarded < 3 or self.hand_energy >= 3 else 80
        if card.id == C.MIST_ENERGY:
            return -450 if self._mist_energy_is_relevant() else 180
        if card.id == C.REBOOT_POD:
            return -1200
        if card.id in PRIMARY_ATTACKERS and self.field_counts[card.id] == 0:
            return -700
        if card.id == C.IRON_CROWN_EX and self.field_counts[C.IRON_CROWN_EX] < 2:
            return -600
        if card.id in SUPPORTERS and self.hand_counts[card.id] > 1:
            return 560
        if card.id in SEARCH_AND_RECOVERY and self._board_is_developed():
            return 440
        return 160

    def _to_deck_score(self, card: Card | Pokemon) -> float:
        if card.id in RECOVERY_IDS:
            return 760
        if card.id == C.REBOOT_POD:
            return 900
        return 120

    def _attach_target_score(self, pokemon: Pokemon | None, active: bool, energy_id: int | None = None) -> float:
        if pokemon is None:
            return -100
        score = -60
        if pokemon.id == C.IRON_THORNS_EX:
            score = 2450 if not self._iron_thorns_ready(pokemon) else 300
            if energy_id == C.BASIC_LIGHTNING_ENERGY and typed_energy_count(pokemon, C.BASIC_LIGHTNING_ENERGY) == 0:
                score += 720
            if energy_id == C.MIST_ENERGY:
                score += 760 if typed_energy_count(pokemon, C.BASIC_LIGHTNING_ENERGY) >= 1 and energy_count(pokemon) < 3 else -700
        elif pokemon.id == C.MIRAIDON_EX:
            score = 2300 if not self._miraidon_ex_ready(pokemon) else 280
            if energy_id == C.BASIC_LIGHTNING_ENERGY and typed_energy_count(pokemon, C.BASIC_LIGHTNING_ENERGY) == 0:
                score += 620
            if energy_id == C.BASIC_PSYCHIC_ENERGY and typed_energy_count(pokemon, C.BASIC_PSYCHIC_ENERGY) == 0:
                score += 620
            if energy_id == C.MIST_ENERGY:
                has_colors = (
                    typed_energy_count(pokemon, C.BASIC_LIGHTNING_ENERGY) >= 1
                    and typed_energy_count(pokemon, C.BASIC_PSYCHIC_ENERGY) >= 1
                )
                score += 860 if has_colors and energy_count(pokemon) < 3 else -700
        elif pokemon.id == C.MIRAIDON:
            score = 1700 if energy_count(pokemon) == 0 and self.state.turn <= 4 else 260
            if energy_id == C.BASIC_LIGHTNING_ENERGY and typed_energy_count(pokemon, C.BASIC_LIGHTNING_ENERGY) < 2:
                score += 360
            if energy_id == C.BASIC_PSYCHIC_ENERGY and typed_energy_count(pokemon, C.BASIC_PSYCHIC_ENERGY) == 0:
                score += 300
        elif pokemon.id == C.IRON_CROWN_EX:
            score = 1050 if not self._iron_crown_ready(pokemon) and self.field_counts[C.IRON_CROWN_EX] <= 2 else 120
            if energy_id == C.BASIC_PSYCHIC_ENERGY and typed_energy_count(pokemon, C.BASIC_PSYCHIC_ENERGY) == 0:
                score += 520
            if energy_id == C.MIST_ENERGY:
                score += 520 if typed_energy_count(pokemon, C.BASIC_PSYCHIC_ENERGY) >= 1 and energy_count(pokemon) < 3 else -650
        if active:
            score += 280
        if energy_id == C.MIST_ENERGY and self._mist_energy_is_relevant() and active and pokemon.id in PRIMARY_ATTACKERS:
            score += 900
        return score

    def _tool_target_score(self, pokemon: Pokemon | None) -> float:
        if pokemon is None or self._has_attached_tool(pokemon):
            return -500
        if pokemon.id == C.IRON_THORNS_EX:
            return 1850
        if pokemon.id == C.MIRAIDON_EX:
            return 1550
        return -120

    def _to_active_score(self, card: Card | Pokemon) -> float:
        if not isinstance(card, Pokemon):
            return 0
        if self._lock_is_valuable() and card.id == C.IRON_THORNS_EX:
            return 2800 if self._iron_thorns_ready(card) else 1600 + energy_count(card) * 320
        if self._miraidon_ex_ready(card):
            return 2500
        if self._iron_thorns_ready(card):
            return 2300
        if card.id == C.MIRAIDON and self._needs_acceleration():
            return 2200
        if self._iron_crown_ready(card) and self._opponent_has_low_bench():
            return 1500
        return 100 + energy_count(card) * 260

    def _target_value(self, pokemon: Pokemon | None, active: bool = False) -> float:
        if pokemon is None:
            return 0
        data = data_for(pokemon)
        hp = max(0, int(getattr(pokemon, "hp", 0) or 0))
        score = 90 + min(430, hp * 1.1) + energy_count(pokemon) * 125
        if data:
            if data.megaEx:
                score += 850
            elif data.ex:
                score += 520
            if data.stage2:
                score += 450
            elif data.stage1:
                score += 260
            if data.energyType == 6:
                score -= 140
        score += self._engine_target_bonus(pokemon)
        if hp <= self._best_available_front_damage() and hp > 0:
            score += 1900
        if is_evolved(pokemon):
            score += 380
        if active:
            score += 180
        return score

    def _should_retreat(self) -> bool:
        active = self.active
        if active is None:
            return False
        if active.id == C.IRON_THORNS_EX and self._lock_is_valuable() and self._iron_thorns_ready(active):
            return False
        return self._has_bench_ready_attacker() or (
            active.id == C.MIRAIDON and not self._needs_acceleration() and self._ready_iron_thorns() is not None
        )

    def _should_switch_item(self) -> bool:
        if self._lock_is_valuable() and self.active and self.active.id != C.IRON_THORNS_EX:
            return self._ready_iron_thorns() is not None
        return self._has_bench_ready_attacker() and not self._active_is_best_attacker()

    def _needs_energy_switch(self) -> bool:
        active = self.active
        if active and (self._iron_thorns_ready(active) or self._miraidon_ex_ready(active)):
            return False
        return self._has_overcharged_pokemon() and (self._ready_iron_thorns() is not None or self._ready_miraidon_ex() is not None)

    def _needs_acceleration(self) -> bool:
        ready_attackers = sum(
            1
            for pokemon in self._my_board()
            if self._iron_thorns_ready(pokemon) or self._miraidon_ex_ready(pokemon)
        )
        if ready_attackers == 0:
            return True
        return self.state.turn <= 4 and ready_attackers < 2

    def _needs_attack_energy(self) -> bool:
        return any(
            pokemon.id in FUTURE_POKEMON and energy_count(pokemon) < 3
            for pokemon in self._my_board()
            if pokemon is not None
        )

    def _board_is_developed(self) -> bool:
        return self.field_counts[C.IRON_THORNS_EX] >= 1 and self.field_counts[C.IRON_CROWN_EX] >= 2

    def _lock_is_valuable(self) -> bool:
        op = self._opponent_active()
        if op is None:
            return True
        data = data_for(op)
        if data and (data.ex or data.megaEx or data.skills):
            return True
        return any(data_for(pokemon) and (data_for(pokemon).ex or data_for(pokemon).megaEx or data_for(pokemon).skills) for _, pokemon in field_pokemon(self.opponent))

    def _future_damage(self, base: int, attacker: Pokemon | None) -> int:
        if attacker is None:
            return base
        bonus = 0 if attacker.id == C.IRON_CROWN_EX else 20 * self.field_counts[C.IRON_CROWN_EX]
        return base + bonus

    def _best_available_front_damage(self) -> int:
        best = 0
        for pokemon in self._my_board():
            if pokemon is None:
                continue
            if self._iron_thorns_ready(pokemon):
                best = max(best, self._future_damage(140, pokemon))
            if self._miraidon_ex_ready(pokemon):
                best = max(best, self._future_damage(220, pokemon))
            if self._miraidon_ready(pokemon):
                best = max(best, self._future_damage(160, pokemon))
        return best

    def _opponent_has_low_bench(self) -> bool:
        return any(
            board_index > 0
            and 0 < max(0, int(getattr(pokemon, "hp", 0) or 0)) <= (100 if self._engine_target_bonus(pokemon) > 0 else 60)
            for board_index, pokemon in field_pokemon(self.opponent)
        )

    def _best_boss_target(self) -> tuple[Pokemon | None, float]:
        best = (None, -1.0)
        active_damage = self._best_available_front_damage()
        for board_index, pokemon in field_pokemon(self.opponent):
            if board_index == 0:
                continue
            hp = max(0, int(getattr(pokemon, "hp", 0) or 0))
            score = self._target_value(pokemon)
            score += self._engine_target_bonus(pokemon)
            if hp and active_damage >= hp:
                score += 2400
            if data_for(pokemon) and (data_for(pokemon).stage1 or data_for(pokemon).stage2 or data_for(pokemon).ex):
                score += 600
            if score > best[1]:
                best = (pokemon, score)
        return best

    def _engine_target_bonus(self, pokemon: Pokemon | None) -> float:
        if pokemon is None:
            return 0
        cid = pokemon.id
        if self.opponent_ids & DRAGAPULT_ENGINE_IDS:
            if cid == 119:
                return 3100
            if cid == 120:
                return 2600
            if cid == 121:
                return 650
        if self.opponent_ids & ALAKAZAM_ENGINE_IDS:
            if cid == 741:
                return 3200
            if cid == 742:
                return 2700
            if cid == 305:
                return 1700
            if cid == 66:
                return 1200
            if cid == 743:
                return 850
        if self.opponent_ids & ABOMASNOW_ENGINE_IDS:
            if cid == 722:
                return 3200
            if cid == 721:
                return 2100
            if cid == 723:
                return 500
        return 0

    def _best_powerglass_target(self) -> Pokemon | None:
        candidates = [
            pokemon
            for pokemon in self._my_board()
            if pokemon and pokemon.id in PRIMARY_ATTACKERS and not self._has_attached_tool(pokemon)
        ]
        if not candidates:
            return None
        return max(candidates, key=lambda pokemon: (pokemon.id == C.IRON_THORNS_EX, energy_count(pokemon), pokemon.hp))

    def _energy_need_score(self, card: Card | None) -> float:
        if card is None:
            return 100
        if card.id == C.BASIC_LIGHTNING_ENERGY:
            return 1000 if self.hand_lightning < 2 else 360
        if card.id == C.BASIC_PSYCHIC_ENERGY:
            return 900 if self.hand_psychic < 1 else 330
        if card.id == C.MIST_ENERGY:
            return 820 if self._mist_energy_is_relevant() else 120
        return 80

    def _mist_energy_is_relevant(self) -> bool:
        return bool(self.opponent_ids & (ALAKAZAM_ENGINE_IDS | DRAGAPULT_ENGINE_IDS))

    def _my_board(self) -> list[Pokemon | None]:
        return list(self.me.active or []) + list(self.me.bench or [])

    def _opponent_active(self) -> Pokemon | None:
        return self.opponent.active[0] if self.opponent.active else None

    def _has_attached_tool(self, pokemon: Pokemon | None) -> bool:
        return bool(getattr(pokemon, "tools", None) or [])

    def _iron_thorns_ready(self, pokemon: Pokemon | None) -> bool:
        return (
            pokemon is not None
            and pokemon.id == C.IRON_THORNS_EX
            and typed_energy_count(pokemon, C.BASIC_LIGHTNING_ENERGY) >= 1
            and energy_count(pokemon) >= 3
        )

    def _miraidon_ex_ready(self, pokemon: Pokemon | None) -> bool:
        return (
            pokemon is not None
            and pokemon.id == C.MIRAIDON_EX
            and typed_energy_count(pokemon, C.BASIC_LIGHTNING_ENERGY) >= 1
            and typed_energy_count(pokemon, C.BASIC_PSYCHIC_ENERGY) >= 1
            and energy_count(pokemon) >= 3
        )

    def _miraidon_ready(self, pokemon: Pokemon | None) -> bool:
        return (
            pokemon is not None
            and pokemon.id == C.MIRAIDON
            and typed_energy_count(pokemon, C.BASIC_LIGHTNING_ENERGY) >= 2
            and typed_energy_count(pokemon, C.BASIC_PSYCHIC_ENERGY) >= 1
            and energy_count(pokemon) >= 3
        )

    def _iron_crown_ready(self, pokemon: Pokemon | None) -> bool:
        return (
            pokemon is not None
            and pokemon.id == C.IRON_CROWN_EX
            and typed_energy_count(pokemon, C.BASIC_PSYCHIC_ENERGY) >= 1
            and energy_count(pokemon) >= 3
        )

    def _ready_iron_thorns(self) -> Pokemon | None:
        candidates = [pokemon for pokemon in self._my_board() if self._iron_thorns_ready(pokemon)]
        return max(candidates, key=lambda pokemon: (self._future_damage(140, pokemon), pokemon.hp), default=None)

    def _ready_miraidon_ex(self) -> Pokemon | None:
        candidates = [pokemon for pokemon in self._my_board() if self._miraidon_ex_ready(pokemon)]
        return max(candidates, key=lambda pokemon: (self._future_damage(220, pokemon), pokemon.hp), default=None)

    def _has_bench_ready_attacker(self) -> bool:
        return any(
            pokemon and (self._iron_thorns_ready(pokemon) or self._miraidon_ex_ready(pokemon) or self._miraidon_ready(pokemon))
            for pokemon in self.me.bench or []
        )

    def _active_is_best_attacker(self) -> bool:
        if self.active is None:
            return False
        active_score = self._to_active_score(self.active)
        return active_score >= max((self._to_active_score(pokemon) for pokemon in self.me.bench or [] if pokemon), default=0)

    def _has_overcharged_pokemon(self) -> bool:
        return any(pokemon and pokemon.id not in PRIMARY_ATTACKERS and energy_count(pokemon) >= 2 for pokemon in self._my_board())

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


def normalize_selection(selection: list[int], obs_dict: dict) -> list[int]:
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
    out: list[int] = []
    for idx in selection or []:
        if isinstance(idx, int) and 0 <= idx < len(options) and idx not in out:
            out.append(idx)
        if len(out) >= max_count:
            break
    if len(out) < min_count:
        for idx in range(len(options)):
            if idx not in out:
                out.append(idx)
            if len(out) >= min(max_count, min_count):
                break
    return out[:max_count]


def agent(obs_dict: dict) -> list[int]:
    _DIAG["calls"] += 1
    try:
        if obs_dict.get("select") is None:
            return my_deck
        obs = to_observation_class(obs_dict)
        if obs.current is None or obs.select is None:
            return fallback(obs_dict)
        return normalize_selection(IronThornsPolicy(obs).choose(), obs_dict)
    except Exception as exc:
        _DIAG["fallback"] += 1
        _DIAG["last_error"] = f"{type(exc).__name__}: {exc}"
        return fallback(obs_dict)
