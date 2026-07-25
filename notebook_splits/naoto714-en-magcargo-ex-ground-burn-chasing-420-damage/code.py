# Extracted from naoto714__en-magcargo-ex-ground-burn-chasing-420-damage.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 12]
# [IPython cell magic] %%writefile deck.csv
30
30
30
30
76
76
76
76
572
572
572
358
358
358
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
2
2
2
2
2
2
1165
1248
1248
1248
1248
1127
1127
1127
1127
1121
1121
1121
1121
1102
1102
1225
1225
1225
1225
1227
1192
1182
1182
1123
1123
1097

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
    BASIC_FIRE_ENERGY = 2

    MAGCARGO_EX = 30
    HOOTHOOT = 64
    SLUGMA = 76
    NOCTOWL = 173
    HEARTHFLAME_OGERPON = 358
    HEATMOR = 572

    NIGHT_STRETCHER = 1097
    DUSK_BALL = 1102
    ULTRA_BALL = 1121
    SWITCH = 1123
    TERA_ORB = 1127
    ENERGY_RECYCLER = 1139
    SPARKLING_CRYSTAL = 1165
    BOSS_ORDERS = 1182
    CARMINE = 1192
    HILDA = 1225
    LILLIES_DETERMINATION = 1227
    FIREBREATHER = 1232
    ACADEMY_AT_NIGHT = 1248


ATTACK_HOT_MAGMA = 17
ATTACK_GROUND_BURN = 18
ATTACK_SLUGMA_ROASTING_HEAT = 90
ATTACK_OGERPON_FIRE_KAGURA = 495
ATTACK_OGERPON_SEARING_FLAME = 496
ATTACK_HEATMOR_LICKING_CATCH = 816
ATTACK_HEATMOR_FIRE_CLAWS = 817

MAGCARGO_LINE = {C.SLUGMA, C.MAGCARGO_EX}
SETUP_BASICS = {C.SLUGMA, C.HEARTHFLAME_OGERPON, C.HEATMOR}
SEARCH_ITEMS = {C.TERA_ORB, C.ULTRA_BALL, C.DUSK_BALL}
DRAW_SUPPORTERS = {C.CARMINE, C.HILDA, C.LILLIES_DETERMINATION, C.FIREBREATHER}
TRAINERS_FOR_NOCTOWL = {
    C.NIGHT_STRETCHER,
    C.ACADEMY_AT_NIGHT,
    C.BOSS_ORDERS,
    C.HILDA,
    C.SWITCH,
    C.TERA_ORB,
    C.ULTRA_BALL,
    C.SPARKLING_CRYSTAL,
    C.ENERGY_RECYCLER,
}

PRIORITY_SMALL_TARGETS = {
    119,  # Dreepy
    120,  # Drakloak
    169,  # Duraludon
    235,  # Budew
    305,  # Dunsparce
    344,  # Dwebble
    345,  # Crustle
    666,  # Cinderace
    677,  # Riolu
    741,  # Abra
    742,  # Kadabra
    858,  # Psyduck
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


def is_energy(card: Card | Pokemon | None) -> bool:
    data = data_for(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


def energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return len(getattr(pokemon, "energyCards", None) or getattr(pokemon, "energies", None) or [])


def fire_energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    cards = getattr(pokemon, "energyCards", None)
    if cards is not None:
        return sum(1 for card in cards if card.id == C.BASIC_FIRE_ENERGY)
    return sum(1 for energy in (getattr(pokemon, "energies", []) or []) if int(energy) == C.BASIC_FIRE_ENERGY)


def has_tool(pokemon: Pokemon | None, tool_id: int) -> bool:
    return pokemon is not None and any(card.id == tool_id for card in (getattr(pokemon, "tools", []) or []))


def has_any_tool(pokemon: Pokemon | None) -> bool:
    return pokemon is not None and bool(getattr(pokemon, "tools", []) or [])


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


def damage_on(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    data = data_for(pokemon)
    return max(0, int(getattr(data, "hp", pokemon.hp) or pokemon.hp) - int(pokemon.hp))


def stadium_id(state) -> int:
    for card in getattr(state, "stadium", []) or []:
        if card is not None:
            return int(card.id)
    return 0


class MagcargoPolicy:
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
        self.hand_fire = 0
        self.has_academy = stadium_id(self.state) == C.ACADEMY_AT_NIGHT
        self.can_attack_ground_burn = False

        self._count_cards()
        self.has_tera_in_play = any(p.id == C.MAGCARGO_EX for _, _, p in field_pokemon(self.me))
        self.active_ready = self._ground_burn_ready(self.active)
        self.backup_ready = any(
            self._ground_burn_ready(pokemon)
            for area, _, pokemon in field_pokemon(self.me)
            if area != AreaType.ACTIVE
        )
        for option in self.select.option or []:
            if option.type == OptionType.ATTACK and option.attackId == ATTACK_GROUND_BURN:
                self.can_attack_ground_burn = True

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        scores = [self._score_option(option) for option in self.select.option]
        ranked = [idx for idx, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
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
            if card.id == C.BASIC_FIRE_ENERGY:
                self.hand_fire += 1
        for card in getattr(self.me, "discard", []) or []:
            self.discard_counts[card.id] += 1

    def _ground_burn_ready(self, pokemon: Pokemon | None) -> bool:
        if pokemon is None or pokemon.id != C.MAGCARGO_EX:
            return False
        fires = fire_energy_count(pokemon)
        total = energy_count(pokemon)
        if has_tool(pokemon, C.SPARKLING_CRYSTAL):
            return fires >= 2
        return fires >= 2 and total >= 3

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number)
        if option.type == OptionType.YES:
            return 1
        if option.type == OptionType.NO:
            return 0
        if option.type == OptionType.CARD:
            return self._score_card(option)
        if option.type == OptionType.PLAY:
            return self._score_play(option)
        if option.type == OptionType.ATTACH:
            return self._score_attach(option)
        if option.type == OptionType.EVOLVE:
            return self._score_evolve(option)
        if option.type == OptionType.ABILITY:
            return self._score_ability(option)
        if option.type == OptionType.RETREAT:
            return 9500 if self.backup_ready and card_id(self.active) != C.MAGCARGO_EX else -1
        if option.type == OptionType.ATTACK:
            return self._score_attack(option)
        if option.type == OptionType.END:
            return -100
        return 100

    def _score_card(self, option) -> float:
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        if card is None:
            return 0

        if owner == self.op_index and isinstance(card, Pokemon):
            return self._opponent_target_score(card)

        cid = card.id
        if self.context in (SelectContext.SETUP_ACTIVE_POKEMON,):
            if cid == C.SLUGMA:
                return 940
            if cid == C.HEATMOR:
                return 850
            if cid == C.HEARTHFLAME_OGERPON:
                return 800
            return 100

        if self.context in (SelectContext.SETUP_BENCH_POKEMON, SelectContext.TO_BENCH):
            if cid == C.SLUGMA:
                return 1200 - self.field_counts[C.SLUGMA] * 180
            if cid == C.HEARTHFLAME_OGERPON:
                return 900 - self.field_counts[C.HEARTHFLAME_OGERPON] * 280
            if cid == C.HEATMOR:
                return 780 - self.field_counts[C.HEATMOR] * 220
            return 100

        if owner == self.my_index and isinstance(card, Pokemon):
            return self._own_pokemon_target_score(card)

        if self.context in (SelectContext.TO_HAND, SelectContext.LOOK):
            return self._to_hand_score(cid)

        if self.context in (SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            if cid == C.BASIC_FIRE_ENERGY:
                return 12000 if self.active_ready or self.can_attack_ground_burn else 5000
            if cid in (C.MAGCARGO_EX, C.SLUGMA):
                return -200
            return 100

        if self.context in (SelectContext.DISCARD, SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
            return self._discard_score(cid)

        return self._to_hand_score(cid) if owner == self.my_index else 100

    def _to_hand_score(self, cid: int) -> float:
        if cid == C.BASIC_FIRE_ENERGY:
            if self.hand_fire == 0 or self.has_academy or self.active_ready:
                return 1400
            return 700
        if cid == C.MAGCARGO_EX:
            return 1250 if self.field_counts[C.SLUGMA] > self.field_counts[C.MAGCARGO_EX] else 450
        if cid == C.SLUGMA:
            return 1180 if self.field_counts[C.SLUGMA] < 2 else 250
        if cid == C.SPARKLING_CRYSTAL:
            return 1150 if self.has_tera_in_play or self.hand_counts[C.MAGCARGO_EX] else 500
        if cid == C.ACADEMY_AT_NIGHT:
            return 1050 if not self.has_academy else 250
        if cid == C.NIGHT_STRETCHER:
            if self.discard_counts[C.MAGCARGO_EX] or self.discard_counts[C.SLUGMA]:
                return 1020
            if self.discard_counts[C.BASIC_FIRE_ENERGY] and (self.active_ready or self.has_academy):
                return 820
            return 260
        if cid == C.HEARTHFLAME_OGERPON:
            return 900 if self.field_counts[C.HEARTHFLAME_OGERPON] < 1 and not self.active_ready else 160
        if cid == C.HEATMOR:
            return 760 if self.field_counts[C.HEATMOR] < 2 and self.field_counts[C.SLUGMA] < 2 else 120
        if cid in TRAINERS_FOR_NOCTOWL:
            return 600
        if cid in DRAW_SUPPORTERS:
            return 500
        return 100

    def _discard_score(self, cid: int) -> float:
        if cid == C.BASIC_FIRE_ENERGY:
            return 350 if self.hand_fire > 2 else -500
        if cid in (C.HEATMOR, C.HEARTHFLAME_OGERPON) and self.field_counts[C.SLUGMA] >= 2:
            return 250
        if cid in (C.MAGCARGO_EX, C.SLUGMA, C.SPARKLING_CRYSTAL, C.NIGHT_STRETCHER):
            return -1000
        return 80

    def _own_pokemon_target_score(self, pokemon: Pokemon) -> float:
        if pokemon.id == C.MAGCARGO_EX:
            score = 8000 + fire_energy_count(pokemon) * 900
            if self._ground_burn_ready(pokemon):
                score += 3000
            if has_any_tool(pokemon):
                score -= 1000
            return score
        if pokemon.id == C.SLUGMA:
            return 4500 + fire_energy_count(pokemon) * 700
        if pokemon.id == C.HEARTHFLAME_OGERPON:
            return 2100
        if pokemon.id == C.HEATMOR:
            return 1700
        return 100

    def _opponent_target_score(self, pokemon: Pokemon) -> float:
        score = 1000 + prize_count(pokemon) * 1400 + energy_count(pokemon) * 220
        hp = int(getattr(pokemon, "hp", 0) or 0)
        if hp <= 140:
            score += 900
        elif hp <= 280:
            score += 1800
        else:
            score += 1300
        data = data_for(pokemon)
        if data and (data.ex or data.megaEx):
            score += 1600
        if pokemon.id in PRIORITY_SMALL_TARGETS:
            score += 5200
        if hp <= 90:
            score += 2100
        elif hp <= 160 and data and not data.ex and not data.megaEx:
            score += 900
        # Library-out Crustle/Cornerstone style walls are bad targets when alternatives exist.
        if pokemon.id in {345, 387}:
            score -= 800
        return score

    def _non_ex_attack_target_score(self) -> float:
        pokemon = self.op_active
        if pokemon is None:
            return 0
        hp = int(getattr(pokemon, "hp", 0) or 0)
        score = 0
        if pokemon.id in PRIORITY_SMALL_TARGETS:
            score += 4000
        if hp <= 60:
            score += 5200
        elif hp <= 80:
            score += 4300
        elif hp <= 150:
            score += 1700
        return score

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
            if cid == C.SLUGMA:
                return 22000 - self.field_counts[C.SLUGMA] * 1100
            if cid == C.HEARTHFLAME_OGERPON:
                return 18800 if self.field_counts[C.HEARTHFLAME_OGERPON] < 1 and not self.active_ready else 5200
            if cid == C.HEATMOR:
                return 16500 if self.field_counts[C.HEATMOR] < 2 and self.field_counts[C.SLUGMA] < 2 else 3600
            return 300

        if cid == C.ACADEMY_AT_NIGHT:
            return 20500 if not self.has_academy and self.hand_fire > 0 else 8000
        if cid == C.TERA_ORB:
            return 19800 if self.field_counts[C.MAGCARGO_EX] < 2 else 6000
        if cid == C.ULTRA_BALL:
            return 19000 if self.field_counts[C.SLUGMA] < 2 or self.field_counts[C.MAGCARGO_EX] < self.field_counts[C.SLUGMA] else 6500
        if cid == C.DUSK_BALL:
            return 18200 if self.field_counts[C.SLUGMA] < 2 or self.field_counts[C.MAGCARGO_EX] < 1 else 6000
        if cid == C.SPARKLING_CRYSTAL:
            return 17600 if any(p.id == C.MAGCARGO_EX and not has_any_tool(p) for _, _, p in field_pokemon(self.me)) else -50000
        if cid == C.HILDA:
            return 17200 if not self.state.supporterPlayed and self.field_counts[C.SLUGMA] > self.field_counts[C.MAGCARGO_EX] else -1
        if cid == C.LILLIES_DETERMINATION:
            return 14200 if not self.state.supporterPlayed and not self.active_ready else -1
        if cid == C.CARMINE:
            return 13800 if not self.state.supporterPlayed and not self.active_ready else -1
        if cid == C.FIREBREATHER:
            if self.state.supporterPlayed:
                return -1
            return 13600 if self.hand_fire == 0 or (self.has_academy and self.active_ready) else 7200
        if cid == C.NIGHT_STRETCHER:
            if self.discard_counts[C.MAGCARGO_EX] or self.discard_counts[C.SLUGMA]:
                return 13900
            if self.discard_counts[C.BASIC_FIRE_ENERGY] >= 1 and (self.active_ready or self.has_academy):
                return 11800
            return -1
        if cid == C.ENERGY_RECYCLER:
            return 13200 if self.discard_counts[C.BASIC_FIRE_ENERGY] >= 3 and (self.active_ready or self.has_academy) else -1
        if cid == C.SWITCH:
            return 12800 if card_id(self.active) != C.MAGCARGO_EX and self.backup_ready else -1
        if cid == C.BOSS_ORDERS:
            return 12600 if not self.state.supporterPlayed and (self.active_ready or self.can_attack_ground_burn) else -1
        return 900

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.SPARKLING_CRYSTAL:
            if pokemon.id == C.MAGCARGO_EX and not has_any_tool(pokemon):
                return 22000 + fire_energy_count(pokemon) * 500
            return -50000
        if card.id != C.BASIC_FIRE_ENERGY:
            return 100
        return 9000 + self._attach_target_score(pokemon, option.inPlayArea)

    def _attach_target_score(self, pokemon: Pokemon, area: AreaType) -> float:
        if pokemon.id == C.MAGCARGO_EX:
            need = 2 if has_tool(pokemon, C.SPARKLING_CRYSTAL) else 3
            missing = max(0, need - energy_count(pokemon))
            score = 5000 + missing * 1200 + fire_energy_count(pokemon) * 500
            if area == AreaType.ACTIVE:
                score += 1300
            return score
        if pokemon.id == C.SLUGMA:
            score = 3600 + max(0, 2 - fire_energy_count(pokemon)) * 900
            if area == AreaType.ACTIVE:
                score += 250
            return score
        if pokemon.id == C.HEARTHFLAME_OGERPON and area == AreaType.ACTIVE and not self.active_ready:
            return 2800
        if pokemon.id == C.HEATMOR and self.field_counts[C.SLUGMA] < 2 and area == AreaType.ACTIVE:
            return 1900
        return 100

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        target = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or target is None:
            return 0
        if card.id == C.MAGCARGO_EX and target.id == C.SLUGMA:
            score = 18000 + fire_energy_count(target) * 1200
            if option.inPlayArea == AreaType.ACTIVE:
                score += 900
            return score
        if card.id == C.NOCTOWL and target.id == C.HOOTHOOT:
            return 16500 if self.has_tera_in_play else 3500
        return 600

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card is None:
            return 0
        if card.id == C.ACADEMY_AT_NIGHT:
            if self.hand_fire > 0 and (self.can_attack_ground_burn or self.active_ready):
                return 24500
            if self.hand_fire > 0 and self.field_counts[C.MAGCARGO_EX] > 0:
                return 14500
            return -1
        if card.id == C.NOCTOWL:
            return 21000
        return 5000

    def _score_attack(self, option) -> float:
        if option.attackId == ATTACK_GROUND_BURN:
            score = 18000
            if self.has_academy and self.hand_fire > 0:
                score += 2500
            if self.op_active is not None:
                score += prize_count(self.op_active) * 900 + min(360, self.op_active.hp)
            return score
        if option.attackId == ATTACK_HOT_MAGMA:
            return 7200
        if option.attackId == ATTACK_HEATMOR_LICKING_CATCH:
            if self._non_ex_attack_target_score() >= 4000:
                return 1200
            return 9800 if self.field_counts[C.SLUGMA] < 2 or self.field_counts[C.MAGCARGO_EX] < 1 else 2600
        if option.attackId == ATTACK_HEATMOR_FIRE_CLAWS:
            return 2600 + self._non_ex_attack_target_score()
        if option.attackId == ATTACK_OGERPON_FIRE_KAGURA:
            if self._non_ex_attack_target_score() >= 4000:
                return 1400
            return 11800 if not self.active_ready else 1800
        if option.attackId == ATTACK_OGERPON_SEARING_FLAME:
            return 2600 + self._non_ex_attack_target_score()
        if option.attackId == ATTACK_SLUGMA_ROASTING_HEAT:
            return 1200
        return 1000


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return list(my_deck)
    policy = MagcargoPolicy(obs)
    return policy.choose()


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
