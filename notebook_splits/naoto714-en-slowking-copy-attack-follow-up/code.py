# Extracted from naoto714__en-slowking-copy-attack-follow-up.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 14]
# [IPython cell magic] %%writefile deck.csv
162
162
162
162
163
163
163
163
183
183
183
144
144
144
115
184
5
5
5
5
5
5
5
5
19
19
19
19
1158
1097
1097
1122
1122
1122
1123
1123
1146
1146
1146
1152
1152
1152
1152
1163
1182
1182
1189
1189
1189
1194
1194
1225
1225
1227
1227
1227
1248
1248
1248
1248

# %% [notebook cell 15]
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
    BASIC_PSYCHIC_ENERGY = 5
    TELEPATH_PSYCHIC_ENERGY = 19

    CONKELDURR = 115
    KYUREM = 144
    SLOWPOKE = 162
    SLOWKING = 163
    SMOOCHUM = 183
    LATIAS_EX = 184

    NIGHT_STRETCHER = 1097
    POKEGEAR = 1122
    SWITCH = 1123
    WONDER_PATCH = 1146
    POKE_PAD = 1152
    MAXIMUM_BELT = 1158
    POWER_HOURGLASS = 1163
    BOSS_ORDERS = 1182
    SALVATORE = 1189
    COLRESS_TENACITY = 1194
    HILDA = 1225
    LILLIES_DETERMINATION = 1227
    ACADEMY_AT_NIGHT = 1248
    FULL_METAL_LAB = 1244


ATTACK_CONKELDURR_GUTSY_SWING = 146
ATTACK_KYUREM_TRIFROST = 188
ATTACK_SLOWPOKE_DANGLE_TAIL = 211
ATTACK_SLOWKING_SEEK_INSPIRATION = 213
ATTACK_SLOWKING_SUPER_PSY_BOLT = 214
ATTACK_SMOOCHUM_DELIGHTFUL_KISS = 242

PSYCHIC_ENERGY_IDS = {C.BASIC_PSYCHIC_ENERGY, C.TELEPATH_PSYCHIC_ENERGY}
SLOWKING_LINE = {C.SLOWPOKE, C.SLOWKING}
PAYLOAD_IDS = {C.KYUREM, C.CONKELDURR}
SUPPORTERS = {
    C.BOSS_ORDERS,
    C.SALVATORE,
    C.COLRESS_TENACITY,
    C.HILDA,
    C.LILLIES_DETERMINATION,
}
SHUFFLE_CARDS = {
    C.POKE_PAD,
    C.POKEGEAR,
    C.SALVATORE,
    C.COLRESS_TENACITY,
    C.HILDA,
    C.LILLIES_DETERMINATION,
}


DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

card_table = {card.cardId: card for card in all_card_data()}

# Only prompt-to-prompt state is retained. Multi-turn progress is reconstructed
# from the observable board so a previous game or turn cannot leak into a plan.
_PROMPT_MEMORY = {
    "turn_key": None,
    "payload_stacked": False,
    "payload_id": 0,
    "copied_attack": 0,
}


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
                return (
                    obs.select.deck[index] if obs.select and obs.select.deck else None
                )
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
    result: list[tuple[AreaType, int, Pokemon]] = []
    for index, pokemon in enumerate(getattr(player_state, "active", None) or []):
        if pokemon is not None:
            result.append((AreaType.ACTIVE, index, pokemon))
    for index, pokemon in enumerate(getattr(player_state, "bench", None) or []):
        if pokemon is not None:
            result.append((AreaType.BENCH, index, pokemon))
    return result


def card_id(card: Card | Pokemon | None) -> int:
    return int(getattr(card, "id", 0) or 0)


def data_for(card: Card | Pokemon | None):
    return card_table.get(card_id(card))


def energy_count(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    cards = getattr(pokemon, "energyCards", None)
    if cards is not None:
        return len(cards)
    return len(getattr(pokemon, "energies", None) or [])


def has_psychic_energy(pokemon: Pokemon | None) -> bool:
    if pokemon is None:
        return False
    cards = getattr(pokemon, "energyCards", None)
    if cards is not None:
        return any(card.id in PSYCHIC_ENERGY_IDS for card in cards)
    return any(
        int(energy) in PSYCHIC_ENERGY_IDS
        for energy in (getattr(pokemon, "energies", None) or [])
    )


def has_tool(pokemon: Pokemon | None, tool_id: int | None = None) -> bool:
    tools = list(getattr(pokemon, "tools", None) or []) if pokemon else []
    if tool_id is None:
        return bool(tools)
    return any(card.id == tool_id for card in tools)


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    if data.megaEx:
        return 3
    if data.ex:
        return 2
    return 1


def stadium_id(state) -> int:
    for card in getattr(state, "stadium", None) or []:
        if card is not None:
            return int(card.id)
    return 0


def effect_id(select) -> int:
    return card_id(getattr(select, "effect", None))


class SlowkingTriFrostPolicy:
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

        turn_key = (self.state.turn, self.my_index)
        if _PROMPT_MEMORY["turn_key"] != turn_key:
            _PROMPT_MEMORY.update(
                turn_key=turn_key,
                payload_stacked=False,
                payload_id=0,
                copied_attack=0,
            )
        self.payload_stacked = bool(_PROMPT_MEMORY["payload_stacked"])

        self.field_counts = defaultdict(int)
        self.hand_counts = defaultdict(int)
        self.discard_counts = defaultdict(int)
        for _, _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in getattr(self.me, "hand", None) or []:
            self.hand_counts[card.id] += 1
        for card in getattr(self.me, "discard", None) or []:
            self.discard_counts[card.id] += 1

        self.hand_size = len(getattr(self.me, "hand", None) or [])
        self.bench_free = int(getattr(self.me, "benchMax", 5) or 5) - len(
            getattr(self.me, "bench", None) or []
        )
        self.has_academy = stadium_id(self.state) == C.ACADEMY_AT_NIGHT
        self.can_seek_inspiration = any(
            option.type == OptionType.ATTACK
            and option.attackId == ATTACK_SLOWKING_SEEK_INSPIRATION
            for option in self.select.option or []
        )
        self.ready_slowkings = [
            pokemon
            for _, _, pokemon in field_pokemon(self.me)
            if self._slowking_ready(pokemon)
        ]

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []

        scores = [self._score_option(option) for option in self.select.option]
        ranked = sorted(
            range(len(scores)), key=lambda index: scores[index], reverse=True
        )

        if (
            self.context == SelectContext.TO_BENCH
            and effect_id(self.select) == C.TELEPATH_PSYCHIC_ENERGY
        ):
            return self._choose_telepath_bench(scores, ranked)

        if self._is_smoochum_energy_search():
            target = self._best_smoochum_target()
            wanted = max(0, 2 - energy_count(target)) if target else 0
            count = min(wanted, self.select.maxCount, len(ranked))
            if count < self.select.minCount:
                count = self.select.minCount
            return ranked[:count]

        positive = [index for index in ranked if scores[index] > 0]
        chosen = positive[: self.select.maxCount]
        if len(chosen) < self.select.minCount:
            for index in ranked:
                if index not in chosen:
                    chosen.append(index)
                if len(chosen) >= self.select.minCount:
                    break
        return chosen[: self.select.maxCount]

    def _choose_telepath_bench(
        self, scores: list[float], ranked: list[int]
    ) -> list[int]:
        role_limits = {
            C.SMOOCHUM: 1 if self.field_counts[C.SMOOCHUM] == 0 else 0,
            C.LATIAS_EX: 1 if self.field_counts[C.LATIAS_EX] == 0 else 0,
            C.SLOWPOKE: max(0, 3 - self._slowking_line_count()),
        }
        role_counts = defaultdict(int)
        chosen: list[int] = []
        for index in ranked:
            option = self.select.option[index]
            card = get_card(
                self.obs,
                option.area,
                option.index,
                self.my_index if option.playerIndex is None else option.playerIndex,
            )
            cid = card_id(card)
            if scores[index] <= 0 or role_counts[cid] >= role_limits.get(cid, 0):
                continue
            chosen.append(index)
            role_counts[cid] += 1
            if len(chosen) >= self.select.maxCount:
                break
        if len(chosen) < self.select.minCount:
            for index in ranked:
                if index not in chosen:
                    chosen.append(index)
                if len(chosen) >= self.select.minCount:
                    break
        return chosen[: self.select.maxCount]

    def record(self, selection: list[int]) -> None:
        if not selection:
            return
        first = self.select.option[selection[0]]

        if self.context == SelectContext.MAIN and first.type == OptionType.PLAY:
            card = get_card(self.obs, AreaType.HAND, first.index, self.my_index)
            if card_id(card) in SHUFFLE_CARDS:
                _PROMPT_MEMORY["payload_stacked"] = False
                _PROMPT_MEMORY["payload_id"] = 0

        if (
            self.context == SelectContext.TO_DECK
            and effect_id(self.select) == C.ACADEMY_AT_NIGHT
        ):
            card = get_card(
                self.obs,
                first.area,
                first.index,
                self.my_index if first.playerIndex is None else first.playerIndex,
            )
            if card_id(card) in PAYLOAD_IDS:
                _PROMPT_MEMORY["payload_stacked"] = True
                _PROMPT_MEMORY["payload_id"] = card_id(card)

        if first.type == OptionType.ATTACK:
            if first.attackId in (
                ATTACK_KYUREM_TRIFROST,
                ATTACK_CONKELDURR_GUTSY_SWING,
            ):
                _PROMPT_MEMORY["copied_attack"] = first.attackId

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number or 0)
        if option.type == OptionType.YES:
            if self.context == SelectContext.IS_FIRST:
                return -1000
            return 1000 if self.context == SelectContext.ACTIVATE else 10
        if option.type == OptionType.NO:
            if self.context in (SelectContext.IS_FIRST, SelectContext.MULLIGAN):
                return 1000
            return 0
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
            return self._score_ability(option)
        if option.type == OptionType.RETREAT:
            return 46000 if self._should_retreat() else -1
        if option.type == OptionType.ATTACK:
            return self._score_attack(option)
        if option.type == OptionType.END:
            return 0
        return 100

    def _score_card(self, option) -> float:
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        if card is None:
            return 0

        if owner == self.op_index and isinstance(card, Pokemon):
            if self.context in (SelectContext.DAMAGE, SelectContext.EFFECT_TARGET):
                return self._trifrost_target_score(card, option.area)
            return self._boss_target_score(card, option.area)

        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return self._setup_active_score(card.id)
        if self.context == SelectContext.SETUP_BENCH_POKEMON:
            return self._bench_score(card.id)
        if self.context in (SelectContext.TO_BENCH, SelectContext.TO_FIELD):
            return self._telepath_bench_score(card.id)
        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            return self._active_score(card) if isinstance(card, Pokemon) else 0
        if self.context in (SelectContext.TO_HAND, SelectContext.LOOK):
            return self._to_hand_score(card.id)
        if self.context in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            return 30000 if card.id == C.SLOWKING else 100
        if self.context in (SelectContext.ATTACH_FROM, SelectContext.ATTACH_TO):
            if isinstance(card, Pokemon):
                return self._effect_attach_target_score(card, option.area)
            return self._energy_choice_score(card.id)
        if self.context == SelectContext.TO_DECK:
            if effect_id(self.select) == C.ACADEMY_AT_NIGHT:
                return self._payload_choice_score(card.id)
            return self._recycle_score(card.id)
        if self.context == SelectContext.TO_DECK_BOTTOM:
            return self._recycle_score(card.id)
        if self.context in (
            SelectContext.DISCARD,
            SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        ):
            return self._discard_score(card.id)
        return self._to_hand_score(card.id) * 0.05

    def _setup_active_score(self, cid: int) -> float:
        if cid == C.SMOOCHUM:
            return 5000
        if cid == C.LATIAS_EX:
            return 3800
        if cid == C.SLOWPOKE:
            return 3200
        if cid == C.KYUREM:
            return 200
        return 10

    def _bench_score(self, cid: int) -> float:
        if cid == C.SLOWPOKE:
            return 4300 - self._slowking_line_count() * 500
        if cid == C.SMOOCHUM:
            return 3600 if self.field_counts[C.SMOOCHUM] == 0 else 300
        if cid == C.LATIAS_EX:
            return 3300 if self.field_counts[C.LATIAS_EX] == 0 else -1
        if cid == C.KYUREM:
            return -500
        return 10

    def _telepath_bench_score(self, cid: int) -> float:
        if cid == C.SMOOCHUM:
            return 5000 if self.field_counts[C.SMOOCHUM] == 0 else 200
        if cid == C.SLOWPOKE:
            lines = self._slowking_line_count()
            return 4700 if lines == 0 else 3600 if lines < 3 else 100
        if cid == C.LATIAS_EX:
            need_pivot = self.active is not None and self.active.id != C.SMOOCHUM
            return 4500 if self.field_counts[C.LATIAS_EX] == 0 and need_pivot else 1800
        return -100

    def _to_hand_score(self, cid: int) -> float:
        preferred = self._preferred_payload_id()
        if cid == preferred:
            return 26000 if self.ready_slowkings else 12500
        if cid in PAYLOAD_IDS:
            return 19500 if self.ready_slowkings else 7500
        if cid == C.SLOWKING:
            return 24000 if self.field_counts[C.SLOWPOKE] > 0 else 3500
        if cid == C.SLOWPOKE:
            return 17000 if self._slowking_line_count() < 2 else 2500
        if cid == C.SMOOCHUM:
            return 15000 if self.field_counts[C.SMOOCHUM] == 0 else 1000
        if cid == C.BASIC_PSYCHIC_ENERGY:
            return 16500
        if cid == C.TELEPATH_PSYCHIC_ENERGY:
            return 19000 if self._telepath_setup_needed() else 15500
        if cid == C.ACADEMY_AT_NIGHT:
            return 18000 if not self.has_academy else 1200
        if cid == C.POWER_HOURGLASS:
            return 17500 if self._hourglass_target() is not None else 2500
        if cid == C.POKE_PAD:
            return 13500
        if cid == C.WONDER_PATCH:
            return 12000 if self.discard_counts[C.BASIC_PSYCHIC_ENERGY] else 2200
        if cid in SUPPORTERS:
            return self._supporter_need_score(cid)
        return 500

    def _score_energy_option(self, option) -> float:
        card = get_card(
            self.obs,
            option.area,
            option.index,
            self.my_index if option.playerIndex is None else option.playerIndex,
        )
        return self._energy_choice_score(card_id(card))

    def _energy_choice_score(self, cid: int) -> float:
        if cid == C.BASIC_PSYCHIC_ENERGY:
            return 20000
        if cid == C.TELEPATH_PSYCHIC_ENERGY:
            return 17000
        return 100

    def _score_play(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 0
        cid = card.id
        data = data_for(card)

        if data and data.cardType == CardType.POKEMON:
            if self.bench_free <= 0:
                return -1
            if cid == C.SLOWPOKE:
                return 30000 - self._slowking_line_count() * 1300
            if cid == C.SMOOCHUM:
                return 28000 if self.field_counts[C.SMOOCHUM] == 0 else -1
            if cid == C.LATIAS_EX:
                return 32000 if self._latias_pivot_needed() else 5000
            return -1

        if self.payload_stacked and cid in SHUFFLE_CARDS:
            return -1
        if cid == C.POKE_PAD:
            if self.ready_slowkings and not self._payload_in_hand():
                return 42000
            if (
                self.field_counts[C.SLOWPOKE] > self.field_counts[C.SLOWKING]
                and not self.hand_counts[C.SLOWKING]
            ):
                return 37000
            if self._slowking_line_count() < 2:
                return 31500
            return 7000
        if cid == C.POKEGEAR:
            if self.state.supporterPlayed:
                return -1
            return 34500 if self._missing_priority_supporter() else 12000
        if cid == C.SWITCH:
            return 40000 if self._should_switch() else -1
        if cid == C.WONDER_PATCH:
            if (
                self.discard_counts[C.BASIC_PSYCHIC_ENERGY]
                and self._best_bench_energy_target()
            ):
                return 38500
            return -1
        if cid == C.NIGHT_STRETCHER:
            preferred = self._preferred_payload_id()
            if (
                self.ready_slowkings
                and not self._payload_in_hand()
                and self.discard_counts[preferred]
            ):
                return 41500
            if (
                self.discard_counts[C.SLOWKING]
                or self.discard_counts[C.BASIC_PSYCHIC_ENERGY]
            ):
                return 24500
            return -1
        if cid == C.ACADEMY_AT_NIGHT:
            if self.has_academy:
                return -1
            return 37500 if self.can_seek_inspiration or self.ready_slowkings else 23000
        if cid == C.SALVATORE:
            if self.state.supporterPlayed or not self.field_counts[C.SLOWPOKE]:
                return -1
            return 42500 if not self.ready_slowkings else 31500
        if cid == C.BOSS_ORDERS:
            if self.state.supporterPlayed:
                return -1
            return 41000 if self._should_boss() else -1
        if cid == C.COLRESS_TENACITY:
            if self.state.supporterPlayed:
                return -1
            need = not self.has_academy or not self._energy_in_hand()
            return 35500 if need else 6500
        if cid == C.HILDA:
            if self.state.supporterPlayed:
                return -1
            need_evolution = (
                self.field_counts[C.SLOWPOKE] > self.hand_counts[C.SLOWKING]
            )
            return 35000 if need_evolution or not self._energy_in_hand() else 7000
        if cid == C.LILLIES_DETERMINATION:
            if (
                self.state.supporterPlayed
                or self.state.turn <= 0
                or self.me.deckCount <= 8
            ):
                return -1
            return (
                32500
                if self.hand_size <= 4 and not self._attack_route_ready()
                else 6500
            )
        return 500

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(
            self.obs,
            option.inPlayArea,
            option.inPlayIndex,
            self.my_index,
        )
        if card is None or pokemon is None:
            return 0
        if card.id == C.POWER_HOURGLASS:
            if has_tool(pokemon):
                return -1
            if pokemon.id == C.SLOWKING:
                return (
                    44000
                    + energy_count(pokemon) * 800
                    + (2500 if option.inPlayArea == AreaType.ACTIVE else 0)
                )
            if pokemon.id == C.SLOWPOKE:
                return 34000 + energy_count(pokemon) * 500
            return -1
        if card.id == C.MAXIMUM_BELT:
            if has_tool(pokemon) or pokemon.id != C.SLOWKING or self.op_active is None:
                return -1
            opponent_data = data_for(self.op_active)
            if not opponent_data or not (opponent_data.ex or opponent_data.megaEx):
                return -1
            without_belt = self._psychic_damage(
                self.op_active, 250, True, include_belt=False
            )
            with_belt = self._psychic_damage(
                self.op_active, 250, True, include_belt=True
            )
            if without_belt < self.op_active.hp <= with_belt:
                return 51000 + (2000 if option.inPlayArea == AreaType.ACTIVE else 0)
            return 9000
        if card.id not in PSYCHIC_ENERGY_IDS:
            return 100

        target_data = data_for(pokemon)
        is_psychic = bool(
            target_data and int(target_data.energyType) == C.BASIC_PSYCHIC_ENERGY
        )
        if card.id == C.TELEPATH_PSYCHIC_ENERGY and self._telepath_setup_needed():
            if not is_psychic:
                return -1
            score = 50000
            if option.inPlayArea == AreaType.ACTIVE:
                score += 1200
            if pokemon.id == C.SMOOCHUM:
                score += 500
            return score

        score = self._energy_target_score(pokemon, option.inPlayArea)
        if card.id == C.TELEPATH_PSYCHIC_ENERGY and not is_psychic:
            score -= 6000
        return 10000 + score

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        target = get_card(
            self.obs,
            option.inPlayArea,
            option.inPlayIndex,
            self.my_index,
        )
        if card_id(card) != C.SLOWKING or card_id(target) != C.SLOWPOKE:
            return 100
        score = 39000 + energy_count(target) * 1800
        if option.inPlayArea == AreaType.BENCH:
            score += 1200
        return score

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card_id(card) != C.ACADEMY_AT_NIGHT:
            return 100
        if self.payload_stacked:
            return -1
        return 47000 if self.can_seek_inspiration and self._payload_in_hand() else -1

    def _score_attack(self, option) -> float:
        if option.attackId == ATTACK_KYUREM_TRIFROST:
            return 65000
        if option.attackId == ATTACK_CONKELDURR_GUTSY_SWING:
            return 63000
        if option.attackId == ATTACK_SLOWKING_SEEK_INSPIRATION:
            return 60000 if self.payload_stacked else -1000
        if option.attackId == ATTACK_SLOWKING_SUPER_PSY_BOLT:
            if (
                self.op_active is not None
                and self._psychic_damage(self.op_active, 120, True) >= self.op_active.hp
            ):
                return 36000
            return 12000
        if option.attackId == ATTACK_SMOOCHUM_DELIGHTFUL_KISS:
            return 43000 if self._best_smoochum_target() is not None else 1500
        if option.attackId == ATTACK_SLOWPOKE_DANGLE_TAIL:
            useful = any(self.discard_counts[cid] for cid in (C.SLOWKING, *PAYLOAD_IDS))
            return 9500 if useful else 1200
        return 500

    def _payload_choice_score(self, cid: int) -> float:
        preferred = self._preferred_payload_id()
        if cid == preferred:
            return 50000
        if cid in PAYLOAD_IDS:
            return 30000
        return -1000

    def _preferred_payload_id(self) -> int:
        if self.op_active is None:
            return C.KYUREM

        conk_damage = self._psychic_damage(self.op_active, 250, True)
        conk_ko = conk_damage >= self.op_active.hp
        target_scores = sorted(
            (
                self._trifrost_target_score(pokemon, area)
                for area, _, pokemon in field_pokemon(self.opponent)
            ),
            reverse=True,
        )[:3]
        trifrost_kos = sum(
            1
            for area, _, pokemon in field_pokemon(self.opponent)
            if not self._bench_protected(pokemon, area)
            and self._psychic_damage(pokemon, 110, area == AreaType.ACTIVE)
            >= pokemon.hp
        )

        if self.op_active.id == 678 and conk_ko:
            return C.CONKELDURR
        if self.op_active.id == 190 and conk_ko:
            return C.CONKELDURR
        if trifrost_kos >= 2:
            return C.KYUREM
        if len(target_scores) >= 3 and sum(target_scores) >= 7000:
            return C.KYUREM
        if conk_ko:
            return C.CONKELDURR
        return C.KYUREM if len(target_scores) >= 2 else C.CONKELDURR

    def _trifrost_target_score(self, pokemon: Pokemon, area: AreaType) -> float:
        if self._bench_protected(pokemon, area):
            return -5000
        damage = self._psychic_damage(pokemon, 110, area == AreaType.ACTIVE)
        can_ko = damage >= pokemon.hp
        score = prize_count(pokemon) * 900 + energy_count(pokemon) * 180
        score += min(damage, pokemon.hp) * 5
        if can_ko:
            score += 5000 + prize_count(pokemon) * 1400
        data = data_for(pokemon)
        if data and (data.stage1 or data.stage2):
            score += 500
        if pokemon.id in {343, 677, 673, 675, 676, 741, 742, 305, 169, 57}:
            score += 1400
        return score

    def _boss_target_score(self, pokemon: Pokemon, area: AreaType) -> float:
        if area == AreaType.ACTIVE:
            return -1000
        score = prize_count(pokemon) * 1300 + energy_count(pokemon) * 300 + pokemon.hp
        if pokemon.id == 343:
            score += 12000
        conk_ko = self._psychic_damage(pokemon, 250, True) >= pokemon.hp
        if conk_ko:
            score += 5200 + prize_count(pokemon) * 1200
        return score

    def _psychic_damage(
        self,
        pokemon: Pokemon,
        base: int,
        active: bool,
        *,
        include_belt: bool = True,
    ) -> int:
        damage = base
        data = data_for(pokemon)
        if data and active:
            belt_available = (
                has_tool(self.active, C.MAXIMUM_BELT)
                or self.hand_counts[C.MAXIMUM_BELT] > 0
            )
            if include_belt and belt_available and (data.ex or data.megaEx):
                damage += 50
            if int(data.weakness or 0) == C.BASIC_PSYCHIC_ENERGY:
                damage *= 2
            if int(data.resistance or 0) == C.BASIC_PSYCHIC_ENERGY:
                damage = max(0, damage - 30)
        if (
            data
            and int(data.energyType) == 8
            and stadium_id(self.state) == C.FULL_METAL_LAB
        ):
            damage = max(0, damage - 30)
        return damage

    def _bench_protected(self, pokemon: Pokemon, area: AreaType) -> bool:
        if area != AreaType.BENCH:
            return False
        has_shaymin = any(
            candidate.id == 343 for _, _, candidate in field_pokemon(self.opponent)
        )
        data = data_for(pokemon)
        has_rule_box = bool(data and (data.ex or data.megaEx))
        return has_shaymin and not has_rule_box

    def _discard_score(self, cid: int) -> float:
        if cid == C.BASIC_PSYCHIC_ENERGY:
            return 1200 if self.hand_counts[cid] >= 2 else 300
        if cid in SUPPORTERS and self.hand_counts[cid] >= 2:
            return 1000
        if cid in (C.POKEGEAR, C.SWITCH) and self.hand_counts[cid] >= 2:
            return 850
        if cid in PAYLOAD_IDS:
            return 100 if self.hand_counts[cid] >= 2 else -1800
        if cid in SLOWKING_LINE or cid in (
            C.TELEPATH_PSYCHIC_ENERGY,
            C.POWER_HOURGLASS,
        ):
            return -2200
        return 400

    def _recycle_score(self, cid: int) -> float:
        if cid in PAYLOAD_IDS:
            return 3000
        if cid == C.SLOWKING:
            return 2500
        if cid == C.SLOWPOKE:
            return 2200
        if cid == C.SMOOCHUM:
            return 1200
        return 100

    def _effect_attach_target_score(self, pokemon: Pokemon, area: AreaType) -> float:
        if effect_id(self.select) == C.WONDER_PATCH and area != AreaType.BENCH:
            return -1
        if self.active is not None and self.active.id == C.SMOOCHUM:
            target = self._best_smoochum_target()
            if target is pokemon:
                return 30000
        return self._energy_target_score(pokemon, area)

    def _energy_target_score(self, pokemon: Pokemon, area: AreaType) -> float:
        if pokemon.id not in SLOWKING_LINE:
            return -3000
        count = energy_count(pokemon)
        if count >= 2:
            return -2500
        score = 9000 + count * 5000
        if pokemon.id == C.SLOWKING:
            score += 1800
        if area == AreaType.BENCH:
            score += 500
        if has_tool(pokemon, C.POWER_HOURGLASS):
            score += 700
        return score

    def _active_score(self, pokemon: Pokemon) -> float:
        if self._slowking_ready(pokemon):
            return 30000 + (2500 if has_tool(pokemon, C.POWER_HOURGLASS) else 0)
        if pokemon.id == C.SMOOCHUM and self._best_smoochum_target() is not None:
            return 28000
        if pokemon.id == C.SLOWKING:
            return 12000 + energy_count(pokemon) * 2500
        if pokemon.id == C.SLOWPOKE:
            return 8000 + energy_count(pokemon) * 1500
        if pokemon.id == C.LATIAS_EX:
            return 4500
        return 500

    def _slowking_ready(self, pokemon: Pokemon | None) -> bool:
        return (
            card_id(pokemon) == C.SLOWKING
            and energy_count(pokemon) >= 2
            and has_psychic_energy(pokemon)
        )

    def _slowking_line_count(self) -> int:
        return self.field_counts[C.SLOWPOKE] + self.field_counts[C.SLOWKING]

    def _payload_in_hand(self) -> bool:
        return any(self.hand_counts[cid] for cid in PAYLOAD_IDS)

    def _energy_in_hand(self) -> bool:
        return any(self.hand_counts[cid] for cid in PSYCHIC_ENERGY_IDS)

    def _telepath_setup_needed(self) -> bool:
        if self.bench_free <= 0:
            return False
        missing_smoochum = self.field_counts[C.SMOOCHUM] == 0
        missing_pivot = (
            self.field_counts[C.LATIAS_EX] == 0
            and self.active is not None
            and self.active.id != C.SMOOCHUM
        )
        missing_line = self._slowking_line_count() < 2
        return missing_smoochum or missing_pivot or missing_line

    def _latias_pivot_needed(self) -> bool:
        return (
            self.field_counts[C.LATIAS_EX] == 0
            and self.active is not None
            and self.active.id not in (C.SMOOCHUM, C.SLOWKING)
        )

    def _best_bench_energy_target(self) -> Pokemon | None:
        candidates = [
            pokemon
            for area, _, pokemon in field_pokemon(self.me)
            if area == AreaType.BENCH
            and pokemon.id in SLOWKING_LINE
            and energy_count(pokemon) < 2
        ]
        return max(
            candidates,
            key=lambda pokemon: (energy_count(pokemon), pokemon.id == C.SLOWKING),
            default=None,
        )

    def _best_smoochum_target(self) -> Pokemon | None:
        return self._best_bench_energy_target()

    def _hourglass_target(self) -> Pokemon | None:
        candidates = [
            pokemon
            for _, _, pokemon in field_pokemon(self.me)
            if pokemon.id in SLOWKING_LINE and not has_tool(pokemon)
        ]
        return max(
            candidates,
            key=lambda pokemon: (pokemon.id == C.SLOWKING, energy_count(pokemon)),
            default=None,
        )

    def _is_smoochum_energy_search(self) -> bool:
        if self.active is None or self.active.id != C.SMOOCHUM:
            return False
        if self.select.maxCount != 2 or not self.select.option:
            return False
        cards = [
            get_card(
                self.obs,
                option.area,
                option.index,
                self.my_index if option.playerIndex is None else option.playerIndex,
            )
            for option in self.select.option
        ]
        return bool(cards) and all(
            card_id(card) == C.BASIC_PSYCHIC_ENERGY for card in cards
        )

    def _should_retreat(self) -> bool:
        if self.active is None or self._slowking_ready(self.active):
            return False
        if self.active.id == C.SMOOCHUM:
            return bool(self.ready_slowkings)
        if (
            any(
                pokemon.id == C.SMOOCHUM
                for area, _, pokemon in field_pokemon(self.me)
                if area == AreaType.BENCH
            )
            and self._best_smoochum_target() is not None
        ):
            return True
        return any(
            self._slowking_ready(pokemon)
            for area, _, pokemon in field_pokemon(self.me)
            if area == AreaType.BENCH
        )

    def _should_switch(self) -> bool:
        return self._should_retreat()

    def _should_boss(self) -> bool:
        if not self._attack_route_ready():
            return False
        if any(
            area == AreaType.BENCH and pokemon.id == 343
            for area, _, pokemon in field_pokemon(self.opponent)
        ):
            return True
        return any(
            area == AreaType.BENCH
            and self._psychic_damage(pokemon, 250, True) >= pokemon.hp
            and prize_count(pokemon) >= 2
            for area, _, pokemon in field_pokemon(self.opponent)
        )

    def _supporter_need_score(self, cid: int) -> float:
        if cid == C.SALVATORE:
            return 23000 if self.field_counts[C.SLOWPOKE] else 1200
        if cid == C.COLRESS_TENACITY:
            return 22000 if not self.has_academy or not self._energy_in_hand() else 3000
        if cid == C.HILDA:
            return (
                21000
                if self.field_counts[C.SLOWPOKE] or not self._energy_in_hand()
                else 3000
            )
        if cid == C.BOSS_ORDERS:
            return 20500 if self._should_boss() else 1800
        if cid == C.LILLIES_DETERMINATION:
            return 16500 if self.hand_size <= 4 else 4000
        return 1000

    def _missing_priority_supporter(self) -> bool:
        if self.field_counts[C.SLOWPOKE] and not self.ready_slowkings:
            return not self.hand_counts[C.SALVATORE]
        if not self.has_academy:
            return not self.hand_counts[C.COLRESS_TENACITY]
        return not any(self.hand_counts[cid] for cid in SUPPORTERS)

    def _attack_route_ready(self) -> bool:
        academy_available = self.has_academy or self.hand_counts[C.ACADEMY_AT_NIGHT]
        return bool(
            self.can_seek_inspiration and academy_available and self._payload_in_hand()
        )


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return list(my_deck)
    policy = SlowkingTriFrostPolicy(obs)
    selection = policy.choose()
    policy.record(selection)
    return selection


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
    min_count = max(0, _as_int(_field(select, "minCount", 0), 0))
    max_count = max(0, _as_int(_field(select, "maxCount", min_count), min_count))
    limit = min(max_count, len(options))
    if limit <= 0:
        return []
    return list(range(min(min_count, limit)))


def _normalize_selection(selection, obs_dict) -> list[int]:
    select = _select_from_raw(obs_dict)
    if not select:
        return list(my_deck)
    options = _field(select, "option", []) or []
    min_count = max(0, _as_int(_field(select, "minCount", 0), 0))
    max_count = max(0, _as_int(_field(select, "maxCount", min_count), min_count))
    limit = min(max_count, len(options))
    if limit <= 0:
        return []

    cleaned: list[int] = []
    seen: set[int] = set()
    if isinstance(selection, list):
        for index in selection:
            if (
                not isinstance(index, int)
                or index in seen
                or not 0 <= index < len(options)
            ):
                continue
            cleaned.append(index)
            seen.add(index)
            if len(cleaned) >= limit:
                break
    while len(cleaned) < min(min_count, limit):
        for index in range(len(options)):
            if index not in seen:
                cleaned.append(index)
                seen.add(index)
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
