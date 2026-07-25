# Extracted from naoto714__en-empoleon-ex-metang-steel-acceleration.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
804
804
804
804
805
805
835
835
835
835
85
85
85
85
86
86
86
86
1079
1079
1079
1079
1086
1086
1086
1086
1121
1121
1121
1121
1152
1152
1152
1152
1097
1097
1123
1123
1225
1225
1225
1225
1231
1231
1235
8
8
8
8
8
8
8
8
8
8
8
8
8
8
8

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
    METAL_ENERGY = 8

    BELDUM = 85
    METANG = 86
    PIPLUP = 804
    PRINPLUP = 805
    EMPOLEON_EX = 835

    RARE_CANDY = 1079
    BUDDY_BUDDY_POFFIN = 1086
    NIGHT_STRETCHER = 1097
    ULTRA_BALL = 1121
    SWITCH = 1123
    IRON_DEFENDER = 1140
    POKE_PAD = 1152
    HILDA = 1225
    DAWN = 1231
    WAITRESS = 1235
    FULL_METAL_LAB = 1244


ATTACK_METANG_BEAM = 104
ATTACK_PIPLUP_FRIEND_CALL = 1161
ATTACK_EMPOLEON_IRON_FEATHERS = 1204
SUPPORTERS = {C.HILDA, C.DAWN, C.WAITRESS}
DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

card_table = {card.cardId: card for card in all_card_data()}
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
        player = obs.current.players[
            obs.current.yourIndex if player_index is None else player_index
        ]
        match AreaType(area):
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
    except Exception:
        return None
    return None


def card_id(card: Card | Pokemon | None) -> int:
    return int(getattr(card, "id", 0) or 0)


def data_for(card: Card | Pokemon | None):
    return card_table.get(card_id(card))


def field_pokemon(player) -> list[Pokemon]:
    return [
        pokemon
        for pokemon in list(getattr(player, "active", None) or [])
        + list(getattr(player, "bench", None) or [])
        if pokemon is not None
    ]


def energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    cards = getattr(pokemon, "energyCards", None)
    return len(cards) if cards is not None else len(getattr(pokemon, "energies", None) or [])


def metal_energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    cards = getattr(pokemon, "energyCards", None)
    if cards is not None:
        return sum(card_id(card) == C.METAL_ENERGY for card in cards)
    return sum(int(energy) == C.METAL_ENERGY for energy in getattr(pokemon, "energies", None) or [])


class EmpoleonPolicy:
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
        for pokemon in field_pokemon(self.me):
            self.field_counts[card_id(pokemon)] += 1
        for card in getattr(self.me, "hand", None) or []:
            self.hand_counts[card_id(card)] += 1
        for card in getattr(self.me, "discard", None) or []:
            self.discard_counts[card_id(card)] += 1
        self.bench_free = int(getattr(self.me, "benchMax", 5) or 5) - len(
            getattr(self.me, "bench", None) or []
        )

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        scores = [self._score_option(option) for option in self.select.option]
        ranked = sorted(range(len(scores)), key=lambda index: scores[index], reverse=True)
        chosen = [index for index in ranked if scores[index] > 0][: self.select.maxCount]
        for index in ranked:
            if len(chosen) >= self.select.minCount:
                break
            if index not in chosen:
                chosen.append(index)
        return chosen[: self.select.maxCount]

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number or 0)
        if option.type == OptionType.YES:
            return -1000 if self.context == SelectContext.IS_FIRST else 1000
        if option.type == OptionType.NO:
            return 1000 if self.context in (SelectContext.IS_FIRST, SelectContext.MULLIGAN) else 0
        if option.type == OptionType.CARD:
            return self._score_card(option)
        if option.type in (OptionType.ENERGY, OptionType.ENERGY_CARD):
            return 14000 if card_id(get_card(self.obs, option.area, option.index, self.my_index)) == C.METAL_ENERGY else 100
        if option.type == OptionType.PLAY:
            return self._score_play(option)
        if option.type == OptionType.ATTACH:
            return self._score_attach(option)
        if option.type == OptionType.EVOLVE:
            return self._score_evolve(option)
        if option.type == OptionType.ABILITY:
            return self._score_ability(option)
        if option.type == OptionType.RETREAT:
            return 50000 if self._should_retreat() else -1
        if option.type == OptionType.ATTACK:
            return self._score_attack(option)
        if option.type == OptionType.END:
            return -100
        return 0

    def _score_card(self, option) -> float:
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        if card is None:
            return 0
        if owner == self.op_index:
            return self._opponent_card_score(card)

        cid = card_id(card)
        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return 5000 if cid == C.PIPLUP else 3500 if cid == C.BELDUM else 0
        if self.context in (
            SelectContext.SETUP_BENCH_POKEMON,
            SelectContext.TO_BENCH,
            SelectContext.TO_FIELD,
        ):
            return self._bench_score(cid)
        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            return self._active_score(card) if isinstance(card, Pokemon) else 0
        if self.context in (SelectContext.TO_HAND, SelectContext.LOOK):
            return self._to_hand_score(cid)
        if self.context in (SelectContext.ATTACH_FROM, SelectContext.ATTACH_TO):
            if isinstance(card, Pokemon):
                return self._attach_target_score(card)
            return 15000 if cid == C.METAL_ENERGY else 100
        if self.context in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            return self._to_hand_score(cid)
        if self.context in (SelectContext.DISCARD, SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
            return self._discard_score(cid)
        if self.context in (SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return self._to_hand_score(cid) * 0.2
        return self._to_hand_score(cid) * 0.05

    def _bench_score(self, cid: int) -> float:
        if self.bench_free <= 0:
            return -1
        if cid == C.PIPLUP:
            return 9000 if self.field_counts[cid] < 2 else 800
        if cid == C.BELDUM:
            line_count = self.field_counts[C.BELDUM] + self.field_counts[C.METANG]
            return 8500 if line_count < 2 else 3000 if line_count < 3 else 300
        return 100

    def _active_score(self, pokemon: Pokemon) -> float:
        cid = card_id(pokemon)
        if cid == C.EMPOLEON_EX:
            return 35000 + energy_count(pokemon) * 4000
        if cid == C.PIPLUP and self._needs_setup_supporter():
            return 12000
        if cid == C.METANG:
            return 1600
        return 500

    def _to_hand_score(self, cid: int) -> float:
        base = 100 - self.hand_counts[cid] * 15
        if cid == C.EMPOLEON_EX:
            return base + (16000 if self.field_counts[C.PIPLUP] > 0 and self.field_counts[cid] == 0 else 5000)
        if cid == C.PRINPLUP:
            return base + (10000 if self.field_counts[C.PIPLUP] > 0 and self.hand_counts[C.EMPOLEON_EX] == 0 else 1000)
        if cid == C.METANG:
            return base + (13000 if self.field_counts[C.BELDUM] > self.field_counts[C.METANG] else 1500)
        if cid == C.PIPLUP:
            return base + (10000 if self.field_counts[cid] == 0 else 500)
        if cid == C.BELDUM:
            return base + (8500 if self.field_counts[C.BELDUM] + self.field_counts[C.METANG] < 2 else 500)
        if cid == C.METAL_ENERGY:
            return base + (9000 if not self._has_ready_empoleon() else 1800)
        if cid == C.RARE_CANDY:
            return base + (12000 if self.field_counts[C.PIPLUP] and self.hand_counts[C.EMPOLEON_EX] else 1200)
        if cid == C.HILDA:
            return base + (11000 if self._needs_evolution() else 1500)
        if cid == C.DAWN:
            return base + (10000 if self.field_counts[C.PIPLUP] == 0 or self.field_counts[C.BELDUM] == 0 else 1000)
        if cid == C.WAITRESS:
            return base + (9000 if self._needs_energy() else 500)
        if cid == C.FULL_METAL_LAB:
            return base + 8000
        if cid == C.IRON_DEFENDER:
            return base + (7000 if self._active_empoleon_ready() else 300)
        return base + 500

    def _score_play(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 0
        cid = card_id(card)
        data = data_for(card)
        if data and data.cardType == CardType.POKEMON:
            return 20000 + self._bench_score(cid)
        if cid == C.RARE_CANDY:
            return 30000 if self.field_counts[C.PIPLUP] and self.hand_counts[C.EMPOLEON_EX] else -1
        if cid == C.BUDDY_BUDDY_POFFIN:
            needs_piplup = self.field_counts[C.PIPLUP] < 2
            needs_beldum = self.field_counts[C.BELDUM] + self.field_counts[C.METANG] < 2
            return 28000 if self.bench_free > 0 and (needs_piplup or needs_beldum) else -1
        if cid == C.ULTRA_BALL:
            return 26000 if len(self.me.hand or []) >= 3 and self._needs_evolution() else 3000
        if cid == C.POKE_PAD:
            return 24000 if self._needs_evolution() or self.field_counts[C.PIPLUP] == 0 else 1200
        if cid == C.NIGHT_STRETCHER:
            return 21000 if any(self.discard_counts[x] for x in (C.EMPOLEON_EX, C.PIPLUP, C.BELDUM, C.METANG)) else -1
        if cid == C.SWITCH:
            return 28000 if self._should_retreat() else -1
        if cid == C.FULL_METAL_LAB:
            return 26500 if not self._full_metal_lab_in_play() else -1
        if cid == C.IRON_DEFENDER:
            return 25500 if self._active_empoleon_ready() else -1
        if cid == C.HILDA:
            return 27000 if not self.state.supporterPlayed and self._needs_evolution() else -1
        if cid == C.DAWN:
            return 25000 if not self.state.supporterPlayed and (self.field_counts[C.PIPLUP] == 0 or self.field_counts[C.BELDUM] == 0) else -1
        if cid == C.WAITRESS:
            return 24500 if not self.state.supporterPlayed and self._needs_energy() else -1
        return 0

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        target = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card_id(card) != C.METAL_ENERGY or not isinstance(target, Pokemon):
            return 0
        return 10000 + self._attach_target_score(target)

    def _attach_target_score(self, pokemon: Pokemon) -> float:
        cid = card_id(pokemon)
        if cid == C.EMPOLEON_EX:
            return 12000 if energy_count(pokemon) < 3 else 300
        if cid == C.PIPLUP and self.field_counts[C.EMPOLEON_EX] == 0:
            return 2200 if energy_count(pokemon) == 0 else 100
        return 100

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        target = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or target is None:
            return 0
        if card_id(card) == C.EMPOLEON_EX and card_id(target) in (C.PIPLUP, C.PRINPLUP):
            return 31000
        if card_id(card) == C.METANG and card_id(target) == C.BELDUM:
            return 29000
        if card_id(card) == C.PRINPLUP and card_id(target) == C.PIPLUP:
            return 21000
        return 100

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card_id(card) == C.METANG:
            return 32000
        return 100

    def _score_attack(self, option) -> float:
        if option.attackId == ATTACK_EMPOLEON_IRON_FEATHERS:
            return 36000
        if option.attackId == ATTACK_PIPLUP_FRIEND_CALL:
            return 26000 if self._needs_setup_supporter() else 1000
        if option.attackId == ATTACK_METANG_BEAM:
            return 1200
        return 0

    def _discard_score(self, cid: int) -> float:
        if cid == C.METAL_ENERGY:
            return 3000 if self.hand_counts[cid] > 3 else 500
        if cid in (C.PIPLUP, C.BELDUM) and self.field_counts[cid] > 0:
            return 1800
        if cid in (C.EMPOLEON_EX, C.METANG, C.PRINPLUP, C.RARE_CANDY):
            return -5000
        return 200

    def _opponent_card_score(self, card: Card | Pokemon) -> float:
        if not isinstance(card, Pokemon):
            return 0
        score = int(getattr(card, "hp", 0) or 0) + energy_count(card) * 200
        if card_id(card) in (741, 742, 743):
            score += 8000
        return score

    def _has_ready_empoleon(self) -> bool:
        return any(
            card_id(pokemon) == C.EMPOLEON_EX and metal_energy_count(pokemon) >= 2 and energy_count(pokemon) >= 3
            for pokemon in field_pokemon(self.me)
        )

    def _active_empoleon_ready(self) -> bool:
        return bool(
            card_id(self.active) == C.EMPOLEON_EX
            and metal_energy_count(self.active) >= 2
            and energy_count(self.active) >= 3
        )

    def _full_metal_lab_in_play(self) -> bool:
        return any(
            card_id(card) == C.FULL_METAL_LAB
            for card in getattr(self.state, "stadium", None) or []
            if card is not None
        )

    def _needs_evolution(self) -> bool:
        return (
            self.field_counts[C.PIPLUP] > self.field_counts[C.EMPOLEON_EX]
            or self.field_counts[C.BELDUM] > self.field_counts[C.METANG]
        )

    def _needs_energy(self) -> bool:
        return not self._has_ready_empoleon() and self.hand_counts[C.METAL_ENERGY] == 0

    def _needs_setup_supporter(self) -> bool:
        return self._needs_evolution() or self._needs_energy()

    def _should_retreat(self) -> bool:
        return self._has_ready_empoleon() and card_id(self.active) != C.EMPOLEON_EX


def _fallback_selection(obs_dict) -> list[int]:
    select = obs_dict.get("select") if isinstance(obs_dict, dict) else None
    if not select:
        return list(my_deck)
    options = select.get("option") or []
    maximum = min(int(select.get("maxCount") or 0), len(options))
    minimum = min(int(select.get("minCount") or 0), maximum)
    if maximum <= 0:
        return []
    order = {
        int(OptionType.ATTACK): 100,
        int(OptionType.PLAY): 90,
        int(OptionType.ATTACH): 80,
        int(OptionType.EVOLVE): 70,
        int(OptionType.ABILITY): 60,
        int(OptionType.CARD): 50,
        int(OptionType.YES): 40,
        int(OptionType.NUMBER): 30,
        int(OptionType.END): 1,
    }
    ranked = sorted(
        range(len(options)),
        key=lambda index: order.get(int(options[index].get("type", -1)), 0),
        reverse=True,
    )
    return ranked[: max(minimum, maximum)]


def _normalize_selection(selection, obs_dict) -> list[int]:
    select = obs_dict.get("select") if isinstance(obs_dict, dict) else None
    if not select:
        return list(my_deck)
    options = select.get("option") or []
    maximum = min(int(select.get("maxCount") or 0), len(options))
    minimum = min(int(select.get("minCount") or 0), maximum)
    if maximum <= 0:
        return []
    output: list[int] = []
    for index in selection or []:
        if isinstance(index, int) and 0 <= index < len(options) and index not in output:
            output.append(index)
        if len(output) >= maximum:
            break
    for index in range(len(options)):
        if len(output) >= minimum:
            break
        if index not in output:
            output.append(index)
    return output[:maximum]


def agent(obs_dict: dict) -> list[int]:
    _DIAG["calls"] += 1
    if not isinstance(obs_dict, dict):
        _DIAG["fallback"] += 1
        return []
    if obs_dict.get("select") is None:
        return list(my_deck)
    try:
        obs = to_observation_class(obs_dict)
        if obs.current is None or obs.select is None:
            return _normalize_selection(_fallback_selection(obs_dict), obs_dict)
        selection = EmpoleonPolicy(obs).choose()
    except Exception as exc:
        _DIAG["fallback"] += 1
        _DIAG["last_error"] = f"{type(exc).__name__}: {exc}"
        return _normalize_selection(_fallback_selection(obs_dict), obs_dict)
    return _normalize_selection(selection, obs_dict)
