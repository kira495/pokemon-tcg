# Extracted from naoto714__en-glaceon-ex-exact-6-puzzle-vs-fast-meta.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
145
145
317
317
249
243
243
243
243
330
330
140
3
3
3
3
3
3
1
1
1
7
7
7
1086
1086
1086
1086
1127
1127
1127
1127
1121
1121
1121
1121
1165
1189
1189
1189
1225
1225
1198
1198
1198
1198
1227
1227
1122
1122
1122
1182
1182
1182
1182
1123
1123
1123
1123
1097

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
    all_card_data,
    to_observation_class,
)


class C:
    BASIC_GRASS_ENERGY = 1
    BASIC_WATER_ENERGY = 3
    BASIC_DARK_ENERGY = 7

    EEVEE_COLORFUL = 145
    EEVEE_EX = 249
    EEVEE_BOOSTED = 317
    SYLVEON = 330
    VAPOREON_EX = 241
    GLACEON_EX = 243
    CYNTHIAS_FEEBAS = 365
    CYNTHIAS_MILOTIC = 366
    SNORUNT = 860
    GLALIE = 940
    DUNSPARCE = 305
    DUDUNSPARCE = 66
    FEZANDIPITI_EX = 140

    BUDDY_BUDDY_POFFIN = 1086
    NIGHT_STRETCHER = 1097
    DUSK_BALL = 1102
    ULTRA_BALL = 1121
    POKEGEAR_30 = 1122
    SWITCH = 1123
    POKEMON_CATCHER = 1124
    TERA_ORB = 1127
    SPARKLING_CRYSTAL = 1165
    BOSS_ORDERS = 1182
    SALVATORE = 1189
    CARMINE = 1192
    CRISPIN = 1198
    HILDA = 1225
    LILLIES_DETERMINATION = 1227
    SURFING_BEACH = 1262


ATTACK_COLORFUL_CATCH = 189
ATTACK_SEVERE_SQUALL = 331
ATTACK_FROST_BULLET = 334
ATTACK_EUCLASE = 335
ATTACK_AQUA_SPLIT = 506
ATTACK_DAMAGE_BEAT = 1348
ATTACK_CRAZY_HEADBUTT = 1349

LOW_DECK_COUNT = 8

EEVEE_IDS = {C.EEVEE_COLORFUL, C.EEVEE_EX, C.EEVEE_BOOSTED}
GLACEON_LINE = EEVEE_IDS | {C.GLACEON_EX, C.VAPOREON_EX, C.SYLVEON}
MILOTIC_LINE = {C.CYNTHIAS_FEEBAS, C.CYNTHIAS_MILOTIC}
GLALIE_LINE = {C.SNORUNT, C.GLALIE}
BASIC_SETUP = EEVEE_IDS | {C.CYNTHIAS_FEEBAS, C.SNORUNT, C.DUNSPARCE, C.FEZANDIPITI_EX}
SEARCH_ITEMS = {C.BUDDY_BUDDY_POFFIN, C.DUSK_BALL, C.ULTRA_BALL, C.POKEGEAR_30, C.TERA_ORB}
SUPPORTERS = {C.BOSS_ORDERS, C.SALVATORE, C.CARMINE, C.CRISPIN, C.HILDA, C.LILLIES_DETERMINATION}
RECOVERY_IDS = GLACEON_LINE | MILOTIC_LINE | GLALIE_LINE | {C.DUNSPARCE, C.DUDUNSPARCE, C.BASIC_WATER_ENERGY}
EUCLASE_ENERGIES = {C.BASIC_GRASS_ENERGY, C.BASIC_WATER_ENERGY, C.BASIC_DARK_ENERGY}

PRIORITY_IDS = {
    # Lucario
    677: 1800,  # Riolu
    678: 1200,  # Mega Lucario ex
    673: 1500,  # Makuhita
    674: 900,  # Hariyama
    675: 800,  # Lunatone
    676: 800,  # Solrock
    # Alakazam
    741: 1700,  # Abra
    742: 1400,  # Kadabra
    743: 1000,  # Alakazam
    858: 1000,  # Psyduck
    # Dragapult
    119: 1600,  # Dreepy
    120: 1700,  # Drakloak
    121: 1200,  # Dragapult ex
    235: 700,  # Budew
    # Water / Froslass / Starmie setup
    1030: 1500,  # Staryu
    360: 1500,  # Misty's Staryu
    103: 1300,  # Snorunt
    860: 1300,  # Snorunt
    861: 1000,  # Mega Froslass ex
    105: 1000,  # Finizen
    # Steel tempo
    169: 1300,  # Duraludon
    190: 1100,  # Archaludon ex
    665: 1400,  # Scorbunny
    666: 1300,  # Cinderace
    # LO / bench engines
    305: 800,  # Dunsparce
    344: 1100,  # Dwebble
    345: 600,  # Crustle
}

BOSS_KO_TARGET_IDS = {
    677,  # Riolu
    673,  # Makuhita
    675,  # Lunatone
    676,  # Solrock
    741,  # Abra
    742,  # Kadabra
    119,  # Dreepy
    120,  # Drakloak
    235,  # Budew
    1030,  # Staryu
    360,  # Misty's Staryu
    103,  # Snorunt
    860,  # Snorunt
    105,  # Finizen
    169,  # Duraludon
    665,  # Scorbunny
    666,  # Cinderace
    305,  # Dunsparce
    344,  # Dwebble
}

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}

pre_turn = -1
last_attack_plan = {"turn": -1, "mode": "", "target": -1}


class TargetPlan:
    def __init__(self, target: int = -1, score: float = -1.0):
        self.target = target
        self.score = score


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


def energy_ids(pokemon: Pokemon | None) -> list[int]:
    if pokemon is None:
        return []
    cards = getattr(pokemon, "energyCards", None)
    if cards is not None:
        return [int(card.id) for card in cards]
    return [int(energy) for energy in (getattr(pokemon, "energies", []) or [])]


def energy_count(pokemon: Pokemon | None) -> int:
    return len(energy_ids(pokemon))


def has_tool(pokemon: Pokemon | None, tool_id: int) -> bool:
    return pokemon is not None and any(card.id == tool_id for card in (getattr(pokemon, "tools", []) or []))


def has_any_tool(pokemon: Pokemon | None) -> bool:
    return pokemon is not None and bool(getattr(pokemon, "tools", []) or [])


def is_energy(card: Card | Pokemon | None) -> bool:
    data = data_for(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


def max_hp(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    data = data_for(pokemon)
    return int(getattr(data, "hp", pokemon.hp) or pokemon.hp)


def damage_on(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return max(0, max_hp(pokemon) - int(getattr(pokemon, "hp", 0) or 0))


def damage_counters(pokemon: Pokemon | None) -> int:
    return damage_on(pokemon) // 10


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


class GlaceonPolicy:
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
        self.hand_energy = defaultdict(int)
        self.can_frost = False
        self.can_euclase = False

        self._count_cards()
        self.has_tera_in_play = any(pokemon.id in (C.GLACEON_EX, C.VAPOREON_EX) for _, _, pokemon in field_pokemon(self.me))
        self.active_glaceon_ready = self._frost_ready(self.active)
        self.active_vaporeon_ready = self._vaporeon_ready(self.active)
        self.active_sylveon_wall = self._sylveon_wall(self.active)
        self.backup_glaceon_ready = any(
            self._frost_ready(pokemon)
            for area, _, pokemon in field_pokemon(self.me)
            if area != AreaType.ACTIVE
        )
        self.backup_vaporeon_ready = any(
            self._vaporeon_ready(pokemon)
            for area, _, pokemon in field_pokemon(self.me)
            if area != AreaType.ACTIVE
        )
        self.backup_sylveon_wall = any(
            self._sylveon_wall(pokemon)
            for area, _, pokemon in field_pokemon(self.me)
            if area != AreaType.ACTIVE
        )
        for option in self.select.option or []:
            if option.type == OptionType.ATTACK and option.attackId == ATTACK_FROST_BULLET:
                self.can_frost = True
            if option.type == OptionType.ATTACK and option.attackId == ATTACK_EUCLASE:
                self.can_euclase = True

        self.euclase_plan = self._plan_euclase()
        self.frost_plan = self._plan_frost_bullet()

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        scores = [self._score_option(option) for option in self.select.option]
        ranked = [idx for idx, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        self._remember_attack(ranked)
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
            if card.id in EUCLASE_ENERGIES:
                self.hand_energy[card.id] += 1
        for card in getattr(self.me, "discard", []) or []:
            self.discard_counts[card.id] += 1

    def _opponent_board(self) -> list[tuple[int, Pokemon]]:
        out: list[tuple[int, Pokemon]] = []
        for idx, pokemon in enumerate(getattr(self.opponent, "active", []) or []):
            if pokemon is not None:
                out.append((idx, pokemon))
        for idx, pokemon in enumerate(getattr(self.opponent, "bench", []) or []):
            if pokemon is not None:
                out.append((idx + 1, pokemon))
        return out

    def _frost_ready(self, pokemon: Pokemon | None) -> bool:
        if pokemon is None or pokemon.id != C.GLACEON_EX:
            return False
        energies = energy_ids(pokemon)
        return C.BASIC_WATER_ENERGY in energies and (len(energies) >= 2 or has_tool(pokemon, C.SPARKLING_CRYSTAL))

    def _vaporeon_ready(self, pokemon: Pokemon | None) -> bool:
        if pokemon is None or pokemon.id != C.VAPOREON_EX:
            return False
        energies = energy_ids(pokemon)
        return C.BASIC_WATER_ENERGY in energies and (len(energies) >= 2 or has_tool(pokemon, C.SPARKLING_CRYSTAL))

    def _op_active_is_ex(self) -> bool:
        data = data_for(self.op_active)
        return bool(data and data.ex)

    def _opponent_has_lucario_pressure(self) -> bool:
        return any(pokemon.id in (677, 678, 673, 674) for _, pokemon in self._opponent_board())

    def _sylveon_wall(self, pokemon: Pokemon | None) -> bool:
        return bool(pokemon is not None and pokemon.id == C.SYLVEON and self._op_active_is_ex())

    def _euclase_energy_pressure(self) -> bool:
        return self.euclase_plan.target >= 0 or any(damage_counters(p) in (3, 4, 5, 6) for _, p in self._opponent_board())

    def _plan_euclase(self) -> TargetPlan:
        best = TargetPlan()
        for board_index, pokemon in self._opponent_board():
            if damage_counters(pokemon) != 6:
                continue
            score = self._exact6_target_score(pokemon, board_index)
            if score > best.score:
                best = TargetPlan(board_index, score)
        return best

    def _plan_frost_bullet(self) -> TargetPlan:
        best = TargetPlan()
        for board_index, pokemon in self._opponent_board():
            if board_index == 0:
                continue
            score = self._frost_mark_score(pokemon, board_index)
            if score > best.score:
                best = TargetPlan(board_index, score)
        return best

    def _target_base(self, pokemon: Pokemon, board_index: int) -> float:
        score = PRIORITY_IDS.get(pokemon.id, 0)
        score += prize_count(pokemon) * 700
        score += energy_count(pokemon) * 180
        score += min(260, pokemon.hp)
        if board_index > 0:
            score += 180
        data = data_for(pokemon)
        if data and data.stage1:
            score += 160
        if data and data.stage2:
            score += 260
        return score

    def _exact6_target_score(self, pokemon: Pokemon, board_index: int) -> float:
        score = 20000 + self._target_base(pokemon, board_index)
        score += prize_count(pokemon) * 2200
        if pokemon.hp <= 80:
            score -= 800
        return score

    def _frost_mark_score(self, pokemon: Pokemon, board_index: int) -> float:
        counters = damage_counters(pokemon)
        score = self._target_base(pokemon, board_index)
        if pokemon.hp <= 30:
            return 19000 + score + prize_count(pokemon) * 1600
        if counters == 3:
            return 16500 + score + prize_count(pokemon) * 1200
        if counters == 0:
            return 11800 + score
        if counters in (1, 2):
            return 9800 + score - counters * 500
        if counters in (4, 5):
            return 5200 + score - counters * 700
        if counters == 6:
            return 400 + score * 0.1
        return 200 + score * 0.05

    def _active_attack_value(self, damage: int) -> float:
        if self.op_active is None:
            return 0
        adjusted = adjusted_water_damage(damage, self.op_active)
        score = adjusted + prize_count(self.op_active) * 420 + energy_count(self.op_active) * 120
        if adjusted >= self.op_active.hp:
            score += 3600 + prize_count(self.op_active) * 1000
        return score

    def _severe_squall_score(self) -> float:
        score = 0.0
        for board_index, pokemon in self._opponent_board():
            data = data_for(pokemon)
            if not data or not data.ex:
                continue
            if board_index > 0 and data.tera:
                continue
            counters = damage_counters(pokemon)
            if pokemon.hp <= 60:
                score += 3600 + prize_count(pokemon) * 1300 + self._target_base(pokemon, board_index)
            elif counters == 0:
                score += 2600 + prize_count(pokemon) * 900 + self._target_base(pokemon, board_index)
            elif counters == 6:
                score -= 700
            else:
                score += 300
        return score

    def _active_plan(self) -> tuple[str, int]:
        if last_attack_plan["turn"] == self.state.turn and last_attack_plan["mode"]:
            return str(last_attack_plan["mode"]), int(last_attack_plan["target"])
        return "", -1

    def _remember_attack(self, ranked: list[int]) -> None:
        if self.context != SelectContext.MAIN or not ranked:
            return
        option = self.select.option[ranked[0]]
        if option.type == OptionType.ATTACK and option.attackId == ATTACK_EUCLASE:
            last_attack_plan.update({"turn": self.state.turn, "mode": "euclase", "target": self.euclase_plan.target})
        elif option.type == OptionType.ATTACK and option.attackId in (ATTACK_FROST_BULLET, ATTACK_AQUA_SPLIT):
            last_attack_plan.update({"turn": self.state.turn, "mode": "frost", "target": self.frost_plan.target})
        else:
            last_attack_plan.update({"turn": self.state.turn, "mode": "", "target": -1})

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number)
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
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        if card is None:
            return 0

        if owner == self.op_index and isinstance(card, Pokemon):
            mode, target = self._active_plan()
            board_index = self._option_board_index(option)
            if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
                boss_plan = self._best_boss_target()
                if boss_plan.target >= 0:
                    return 36000 if board_index == boss_plan.target else self._boss_target_score(card, board_index)
            if mode == "euclase":
                return 30000 if board_index == target else self._exact6_target_score(card, board_index)
            if mode == "frost":
                return 30000 if board_index == target else self._frost_mark_score(card, board_index)
            if damage_counters(card) == 6:
                return self._exact6_target_score(card, board_index)
            return self._target_base(card, board_index)

        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if isinstance(card, Pokemon) and owner == self.my_index:
                return self._active_choice_score(card)
            if isinstance(card, Pokemon):
                return self._target_base(card, self._option_board_index(option))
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
        if self.context in (SelectContext.DISCARD, SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
            return self._discard_score(card)
        if self.context in (SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return 700 if card.id in RECOVERY_IDS or is_energy(card) else 90
        return self._to_hand_score(card) * 0.1

    def _option_board_index(self, option) -> int:
        area = getattr(option, "area", None)
        if area == AreaType.ACTIVE or area == int(AreaType.ACTIVE):
            return 0
        return int(getattr(option, "index", 0) or 0) + 1

    def _setup_active_score(self, card: Card | Pokemon) -> float:
        if card.id == C.EEVEE_BOOSTED:
            return 1400
        if card.id == C.EEVEE_COLORFUL:
            return 1100
        if card.id == C.SNORUNT:
            return 740
        if card.id == C.DUNSPARCE:
            return 650
        if card.id == C.FEZANDIPITI_EX:
            return 240
        return 0

    def _bench_score(self, card: Card | Pokemon) -> float:
        if card.id in EEVEE_IDS:
            count = self.field_counts[C.GLACEON_EX] + sum(self.field_counts[eid] for eid in EEVEE_IDS)
            vaporeon_count = self.field_counts[C.VAPOREON_EX]
            return 1500 if count < 2 else 980 if count < 3 or vaporeon_count == 0 else 260
        if card.id == C.CYNTHIAS_FEEBAS:
            count = self.field_counts[C.CYNTHIAS_FEEBAS] + self.field_counts[C.CYNTHIAS_MILOTIC]
            return 680 if count < 1 else 120
        if card.id == C.SNORUNT:
            count = self.field_counts[C.SNORUNT] + self.field_counts[C.GLALIE]
            return 850 if count < 1 else 430 if count < 2 else 60
        if card.id == C.DUNSPARCE:
            return 720 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 80
        if card.id == C.FEZANDIPITI_EX:
            return 430 if self.field_counts[C.FEZANDIPITI_EX] == 0 else -20
        return 40

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        base = 120 - self.hand_counts[cid] * 20
        if cid == C.GLACEON_EX:
            need = sum(self.field_counts[eid] for eid in EEVEE_IDS) > self.field_counts[C.GLACEON_EX]
            return base + (1800 if need else 520)
        if cid == C.VAPOREON_EX:
            need = sum(self.field_counts[eid] for eid in EEVEE_IDS) > self.field_counts[C.GLACEON_EX] + self.field_counts[C.VAPOREON_EX]
            return base + (1250 if need or self.field_counts[C.VAPOREON_EX] == 0 else 320)
        if cid == C.SYLVEON:
            need = sum(self.field_counts[eid] for eid in EEVEE_IDS) > self.field_counts[C.SYLVEON]
            if self._opponent_has_lucario_pressure() or self._op_active_is_ex():
                return base + (1500 if need else 520)
            return base + (360 if need else 90)
        if cid == C.CYNTHIAS_MILOTIC:
            need = self.field_counts[C.CYNTHIAS_FEEBAS] > self.field_counts[C.CYNTHIAS_MILOTIC]
            return base + (820 if need else 160)
        if cid == C.CYNTHIAS_FEEBAS:
            count = self.field_counts[C.CYNTHIAS_FEEBAS] + self.field_counts[C.CYNTHIAS_MILOTIC]
            return base + (520 if count < 1 else 100)
        if cid in EEVEE_IDS:
            count = self.field_counts[C.GLACEON_EX] + sum(self.field_counts[eid] for eid in EEVEE_IDS)
            return base + (1450 if count < 2 else 420 if count < 3 else 90)
        if cid == C.GLALIE:
            need = self.field_counts[C.SNORUNT] > self.field_counts[C.GLALIE]
            return base + (820 if need else 160)
        if cid == C.SNORUNT:
            count = self.field_counts[C.SNORUNT] + self.field_counts[C.GLALIE]
            return base + (620 if count < 1 else 180)
        if cid == C.BASIC_WATER_ENERGY:
            return base + (1350 if self.hand_energy[cid] == 0 else 700 if self._euclase_energy_pressure() else 260)
        if cid in (C.BASIC_GRASS_ENERGY, C.BASIC_DARK_ENERGY):
            need_color = self.field_counts[C.GLACEON_EX] > 0 or self.hand_counts[C.GLACEON_EX] > 0
            return base + (1050 if need_color and self.hand_energy[cid] == 0 else 520 if need_color else 220)
        if cid == C.SPARKLING_CRYSTAL:
            return base + (950 if self.has_tera_in_play or self.hand_counts[C.GLACEON_EX] else 260)
        if cid == C.DUDUNSPARCE:
            return base + (640 if self.field_counts[C.DUNSPARCE] > self.field_counts[C.DUDUNSPARCE] and self.me.deckCount > 10 else 90)
        if cid == C.DUNSPARCE:
            return base + (500 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 80)
        if cid == C.FEZANDIPITI_EX:
            return base + (430 if self.field_counts[C.FEZANDIPITI_EX] == 0 else 40)
        if cid in SEARCH_ITEMS:
            return base + 690
        if cid == C.POKEMON_CATCHER:
            return base + (620 if self.active_glaceon_ready or self.backup_glaceon_ready else 120)
        if cid == C.BOSS_ORDERS:
            return base + (880 if self.active_glaceon_ready or self.backup_glaceon_ready else 320)
        if cid in SUPPORTERS:
            return base + 480
        if cid == C.NIGHT_STRETCHER:
            return base + (640 if self._has_useful_discard() else 120)
        if cid == C.SWITCH:
            return base + (420 if self.backup_glaceon_ready or self.backup_vaporeon_ready else 90)
        if cid == C.SURFING_BEACH:
            return base + (520 if self.backup_glaceon_ready or self.backup_vaporeon_ready else 150)
        return base

    def _evolution_card_score(self, card: Card | Pokemon) -> float:
        if card.id == C.GLACEON_EX:
            return 1900
        if card.id == C.VAPOREON_EX:
            return 1450
        if card.id == C.SYLVEON:
            return 1550 if self._opponent_has_lucario_pressure() or self._op_active_is_ex() else 520
        if card.id == C.CYNTHIAS_MILOTIC:
            return 820
        if card.id == C.GLALIE:
            return 760
        if card.id == C.DUDUNSPARCE:
            return 520 if self.me.deckCount > 10 else -1
        return self._to_hand_score(card)

    def _discard_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid in (C.BASIC_GRASS_ENERGY, C.BASIC_DARK_ENERGY):
            return 420 if self.hand_energy[cid] > 1 and not self._euclase_energy_pressure() else -120
        if cid == C.BASIC_WATER_ENERGY:
            return 280 if self.hand_energy[cid] > 2 else -600
        if cid in (C.CARMINE, C.HILDA, C.LILLIES_DETERMINATION, C.CRISPIN) and self.hand_counts[cid] > 1:
            return 540
        if cid in SEARCH_ITEMS and self._has_main_line():
            return 360
        if cid == C.SNORUNT and self.field_counts[C.SNORUNT] + self.field_counts[C.GLALIE] >= 1:
            return 160
        if cid in GLACEON_LINE or cid == C.SPARKLING_CRYSTAL:
            return -900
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
        bench_free = getattr(self.me, "benchMax", 5) - len(getattr(self.me, "bench", []) or [])
        if bench_free <= 0:
            return -1
        if card.id in EEVEE_IDS:
            count = self.field_counts[C.GLACEON_EX] + sum(self.field_counts[eid] for eid in EEVEE_IDS)
            boosted = 400 if card.id == C.EEVEE_BOOSTED else 0
            return 22000 + boosted - count * 900
        if card.id == C.CYNTHIAS_FEEBAS:
            count = self.field_counts[C.CYNTHIAS_FEEBAS] + self.field_counts[C.CYNTHIAS_MILOTIC]
            return 12600 - count * 1400
        if card.id == C.SNORUNT:
            count = self.field_counts[C.SNORUNT] + self.field_counts[C.GLALIE]
            return 15000 - count * 1300
        if card.id == C.DUNSPARCE:
            return 14200 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 1200
        if card.id == C.FEZANDIPITI_EX:
            return 13500 if self.field_counts[C.FEZANDIPITI_EX] == 0 else -1
        return 300

    def _score_play_trainer(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.BUDDY_BUDDY_POFFIN:
            need_basics = sum(self.field_counts[eid] for eid in EEVEE_IDS) < 2 or self.field_counts[C.DUNSPARCE] < 1
            return 20500 if need_basics else -1
        if cid == C.POKEGEAR_30:
            if self.state.supporterPlayed or self.me.deckCount <= LOW_DECK_COUNT:
                return -1
            if self.hand_counts[C.BOSS_ORDERS] == 0 and self._best_boss_target().target >= 0:
                return 20600
            if self._needs_crispin_energy() and self.hand_counts[C.CRISPIN] == 0:
                return 17100
            if sum(self.field_counts[eid] for eid in EEVEE_IDS) > self.field_counts[C.GLACEON_EX] and self.hand_counts[C.SALVATORE] == 0:
                return 16600
            if self.hand_counts[C.GLACEON_EX] == 0 or self.hand_energy[C.BASIC_WATER_ENERGY] == 0:
                return 12400
            return 2600
        if cid == C.POKEMON_CATCHER:
            plan = self._best_boss_target()
            return 17800 + min(plan.score, 7000) if plan.target >= 0 else -1
        if cid == C.TERA_ORB:
            if self.hand_counts[C.GLACEON_EX] == 0 and self.field_counts[C.GLACEON_EX] < 2:
                return 19800
            if self.hand_counts[C.VAPOREON_EX] == 0 and self.field_counts[C.VAPOREON_EX] < 1:
                return 14200
            return 5600
        if cid in (C.ULTRA_BALL, C.DUSK_BALL):
            if not self._has_main_line() or self.field_counts[C.GLACEON_EX] < min(2, sum(self.field_counts[eid] for eid in EEVEE_IDS)):
                return 19000
            if self._need_sylveon_wall() and self.hand_counts[C.SYLVEON] == 0:
                return 15600
            if self.field_counts[C.VAPOREON_EX] < 1 and sum(self.field_counts[eid] for eid in EEVEE_IDS) > self.field_counts[C.GLACEON_EX]:
                return 13200
            if self.field_counts[C.CYNTHIAS_FEEBAS] > self.field_counts[C.CYNTHIAS_MILOTIC]:
                return 9000
            if self._need_glalie() and self.hand_counts[C.GLALIE] == 0:
                return 9800
            return 3800
        if cid == C.SPARKLING_CRYSTAL:
            return 17600 if any(p.id == C.GLACEON_EX and not has_any_tool(p) for _, _, p in field_pokemon(self.me)) else -50000
        if cid == C.SALVATORE:
            if self.state.supporterPlayed:
                return -1
            if sum(self.field_counts[eid] for eid in EEVEE_IDS) > self.field_counts[C.GLACEON_EX]:
                return 18400
            if self._need_sylveon_wall():
                return 14600
            if self.field_counts[C.CYNTHIAS_FEEBAS] > self.field_counts[C.CYNTHIAS_MILOTIC]:
                return 8200
            if self._need_glalie():
                return 8400
            return -1
        if cid == C.HILDA:
            if self.state.supporterPlayed:
                return -1
            if self._need_sylveon_wall() and self.hand_counts[C.SYLVEON] == 0:
                return 15800
            if self.hand_counts[C.GLACEON_EX] == 0 or self.hand_energy[C.BASIC_WATER_ENERGY] == 0:
                return 17200
            return 4300
        if cid == C.CRISPIN:
            if self.state.supporterPlayed:
                return -1
            if self._needs_crispin_energy():
                return 16600
            return 3600
        if cid == C.LILLIES_DETERMINATION:
            if self.state.supporterPlayed or self.me.deckCount <= LOW_DECK_COUNT:
                return -1
            return 15400 if not self.active_glaceon_ready else 3200
        if cid == C.CARMINE:
            if self.state.supporterPlayed or self.me.deckCount <= LOW_DECK_COUNT:
                return -1
            if self.state.turn <= 2 and not self.active_glaceon_ready:
                return 15000
            return -1
        if cid == C.NIGHT_STRETCHER:
            if self.discard_counts[C.GLACEON_EX] and sum(self.field_counts[eid] for eid in EEVEE_IDS) > 0:
                return 13600
            if any(self.discard_counts[eid] for eid in EEVEE_IDS) and sum(self.field_counts[eid] for eid in EEVEE_IDS) < 2:
                return 12400
            if self.discard_counts[C.BASIC_WATER_ENERGY] and self.hand_energy[C.BASIC_WATER_ENERGY] == 0:
                return 10800
            return -1
        if cid == C.SWITCH:
            return 13000 if self._should_switch_item() else -1
        if cid == C.SURFING_BEACH:
            return 11600 if self._should_switch_item() or self.backup_glaceon_ready or self.backup_vaporeon_ready else 1200
        if cid == C.BOSS_ORDERS:
            if self.state.supporterPlayed:
                return -1
            plan = self._best_boss_target()
            return 26000 + min(plan.score, 10000) if plan.target >= 0 else -1
        return 900

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.SPARKLING_CRYSTAL:
            if pokemon.id == C.GLACEON_EX and not has_any_tool(pokemon):
                return 22000 + energy_count(pokemon) * 500
            return -50000
        if card.id in EUCLASE_ENERGIES:
            return 9000 + self._attach_target_score(pokemon, option.inPlayArea == AreaType.ACTIVE, card.id)
        return 100

    def _attach_target_score(self, pokemon: Pokemon, active: bool, energy_id: int | None = None) -> float:
        energies = set(energy_ids(pokemon))
        score = -120
        if pokemon.id == C.GLACEON_EX:
            if energy_id is None:
                score = 3600 if energy_count(pokemon) < 3 else 800
                if self.euclase_plan.target >= 0:
                    score += 900
                if active:
                    score += 250
                return score
            missing = EUCLASE_ENERGIES - energies
            if energy_id == C.BASIC_WATER_ENERGY and C.BASIC_WATER_ENERGY in missing:
                score = 3600
            elif energy_id in missing:
                score = 2900 if C.BASIC_WATER_ENERGY in energies or self._euclase_energy_pressure() else 1450
            elif energy_count(pokemon) < 2:
                score = 1500
            elif energy_count(pokemon) < 3 and self.euclase_plan.target >= 0:
                score = 1200
            else:
                score = -80
        elif pokemon.id == C.VAPOREON_EX:
            if energy_id is None:
                score = 3100 if energy_count(pokemon) < 2 else 450
                if active:
                    score += 250
                return score
            if energy_id == C.BASIC_WATER_ENERGY and C.BASIC_WATER_ENERGY not in energies:
                score = 3300
            elif energy_count(pokemon) < 2:
                score = 1300
            else:
                score = -80
        elif pokemon.id in EEVEE_IDS:
            if energy_id is None:
                score = 2800 if energy_count(pokemon) < 2 else 300
                if active:
                    score += 250
                return score
            if energy_id == C.BASIC_WATER_ENERGY and C.BASIC_WATER_ENERGY not in energies:
                score = 2800
            elif energy_id in EUCLASE_ENERGIES and energy_count(pokemon) < 2 and self._euclase_energy_pressure():
                score = 1200
            else:
                score = -80
        elif pokemon.id == C.GLALIE:
            score = 1500 if energy_id == C.BASIC_WATER_ENERGY and C.BASIC_WATER_ENERGY not in energies else -100
        elif pokemon.id == C.SNORUNT:
            score = 1300 if energy_id == C.BASIC_WATER_ENERGY and C.BASIC_WATER_ENERGY not in energies else -100
        elif pokemon.id == C.CYNTHIAS_MILOTIC:
            if energy_id is None:
                score = 1000 if energy_count(pokemon) < 2 else -80
                if active:
                    score += 120
                return score
            score = 1500 if energy_id == C.BASIC_WATER_ENERGY and C.BASIC_WATER_ENERGY not in energies else -100
        elif pokemon.id == C.CYNTHIAS_FEEBAS:
            if energy_id is None:
                return 120 if energy_count(pokemon) == 0 else -120
            score = 1100 if energy_id == C.BASIC_WATER_ENERGY and C.BASIC_WATER_ENERGY not in energies else -100
        elif pokemon.id == C.DUNSPARCE:
            score = 180 if energy_count(pokemon) == 0 and not self.active_glaceon_ready else -100
        if active:
            score += 250
        return score

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.GLACEON_EX and pokemon.id in EEVEE_IDS:
            score = 19000 + energy_count(pokemon) * 900 + pokemon.hp
            if option.inPlayArea == AreaType.ACTIVE:
                score += 1200
            if pokemon.id == C.EEVEE_BOOSTED:
                score += 450
            return score
        if card.id == C.VAPOREON_EX and pokemon.id in EEVEE_IDS:
            score = 15600 + energy_count(pokemon) * 700 + pokemon.hp
            if self.field_counts[C.VAPOREON_EX] == 0:
                score += 1500
            if option.inPlayArea == AreaType.ACTIVE:
                score += 700
            return score
        if card.id == C.SYLVEON and pokemon.id in EEVEE_IDS:
            score = 10800 + pokemon.hp
            if self._opponent_has_lucario_pressure() or self._op_active_is_ex():
                score += 5200
            if option.inPlayArea == AreaType.ACTIVE:
                score += 1600
            return score
        if card.id == C.CYNTHIAS_MILOTIC and pokemon.id == C.CYNTHIAS_FEEBAS:
            return 9000 + energy_count(pokemon) * 450
        if card.id == C.GLALIE and pokemon.id == C.SNORUNT:
            return 8600 + energy_count(pokemon) * 500
        if card.id == C.DUDUNSPARCE and pokemon.id == C.DUNSPARCE:
            return 8200 if self.me.deckCount > 10 else -1
        return 500

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card is None:
            return 0
        if card.id == C.DUDUNSPARCE:
            return 15800 if self.me.deckCount > 10 and len(field_pokemon(self.me)) > 1 and not self.active_glaceon_ready else 4200
        if card.id == C.FEZANDIPITI_EX:
            return 15000 if self.me.deckCount > 8 and not self.active_glaceon_ready else 5000
        if card.id == C.SURFING_BEACH:
            return 12500 if self._should_switch_item() or self.backup_glaceon_ready or self.backup_vaporeon_ready else -1
        return 5000

    def _score_attack(self, option) -> float:
        if option.attackId == ATTACK_EUCLASE:
            if self.euclase_plan.target >= 0:
                return 23000 + self.euclase_plan.score
            return 500
        if option.attackId == ATTACK_SEVERE_SQUALL:
            if self.euclase_plan.target >= 0:
                return 700
            return 17000 + self._severe_squall_score()
        if option.attackId == ATTACK_FROST_BULLET:
            score = 14500 + self._active_attack_value(110)
            if self.frost_plan.target >= 0:
                score += self.frost_plan.score
            if self.euclase_plan.target >= 0:
                score -= 7000
            return score
        if option.attackId == ATTACK_AQUA_SPLIT:
            score = 11800 + self._active_attack_value(60)
            if self.frost_plan.target >= 0:
                score += self.frost_plan.score * 0.8
            if self.euclase_plan.target >= 0:
                score -= 5000
            return score
        if option.attackId == ATTACK_DAMAGE_BEAT:
            if self.op_active is None:
                return 1000
            damage = adjusted_water_damage(damage_counters(self.op_active) * 20, self.op_active)
            score = 6500 + damage
            if damage >= self.op_active.hp:
                score += 4200 + prize_count(self.op_active) * 900
            if self.active_glaceon_ready:
                score -= 2200
            return score
        if option.attackId == ATTACK_CRAZY_HEADBUTT:
            return 5200 + self._active_attack_value(140)
        if option.attackId == ATTACK_COLORFUL_CATCH:
            return 7800 if self.hand_energy[C.BASIC_WATER_ENERGY] == 0 or self._euclase_energy_pressure() else 1400
        return 1000

    def _active_choice_score(self, pokemon: Pokemon) -> float:
        score = pokemon.hp + energy_count(pokemon) * 260
        if pokemon.id == C.GLACEON_EX:
            score += 6200
            if self._frost_ready(pokemon):
                score += 5200
            if self.euclase_plan.target >= 0:
                score += 800
        elif pokemon.id == C.VAPOREON_EX:
            score += 5400
            if self._vaporeon_ready(pokemon):
                score += 4400
            if self.euclase_plan.target < 0:
                score += 700
        elif pokemon.id == C.SYLVEON:
            score += 3600
            if self._sylveon_wall(pokemon):
                score += 7200
            if self._opponent_has_lucario_pressure():
                score += 1800
        elif pokemon.id in EEVEE_IDS:
            score += 1600
            if pokemon.id == C.EEVEE_BOOSTED:
                score += 400
        elif pokemon.id == C.CYNTHIAS_MILOTIC:
            score += 2200 + damage_counters(self.op_active) * 100
        elif pokemon.id == C.CYNTHIAS_FEEBAS:
            score += 500
        elif pokemon.id == C.GLALIE:
            score += 2400 + damage_counters(self.op_active) * 150
        elif pokemon.id == C.SNORUNT:
            score += 800
        elif pokemon.id == C.DUDUNSPARCE:
            score += 700
        elif pokemon.id == C.DUNSPARCE:
            score += 520
        elif pokemon.id == C.FEZANDIPITI_EX:
            score += 260
        return score

    def _best_boss_target(self) -> TargetPlan:
        best = TargetPlan()
        if not self.active_glaceon_ready:
            return best
        for board_index, pokemon in self._opponent_board():
            if board_index == 0:
                continue
            score = self._boss_target_score(pokemon, board_index)
            if score > best.score:
                best = TargetPlan(board_index, score)
        return best

    def _boss_target_score(self, pokemon: Pokemon, board_index: int) -> float:
        if board_index == 0:
            return -1
        damage = adjusted_water_damage(110, pokemon)
        if damage < pokemon.hp:
            return -1
        data = data_for(pokemon)
        is_basic = bool(data and data.basic)
        score = 14000 + self._target_base(pokemon, board_index)
        if pokemon.id in (677, 673):
            score += 7000
        elif pokemon.id in BOSS_KO_TARGET_IDS:
            score += 3600
        elif prize_count(pokemon) <= 1 and is_basic:
            score -= 2600
        score += prize_count(pokemon) * 1300
        score += energy_count(pokemon) * 300
        return score

    def _has_main_line(self) -> bool:
        return (
            self.field_counts[C.GLACEON_EX] > 0
            or self.field_counts[C.VAPOREON_EX] > 0
            or sum(self.field_counts[eid] for eid in EEVEE_IDS) > 0
        )

    def _need_glalie(self) -> bool:
        return self.field_counts[C.SNORUNT] > self.field_counts[C.GLALIE] and self.field_counts[C.GLALIE] < 1

    def _need_sylveon_wall(self) -> bool:
        if not (self._opponent_has_lucario_pressure() or self._op_active_is_ex()):
            return False
        if self.field_counts[C.SYLVEON] > 0 or self.hand_counts[C.SYLVEON] > 0:
            return False
        return sum(self.field_counts[eid] for eid in EEVEE_IDS) > self.field_counts[C.GLACEON_EX]

    def _needs_crispin_energy(self) -> bool:
        if self.hand_energy[C.BASIC_WATER_ENERGY] == 0 and self._has_main_line():
            return True
        if self._euclase_energy_pressure() or self.field_counts[C.GLACEON_EX] > 0 or self.hand_counts[C.GLACEON_EX] > 0:
            distinct = sum(1 for eid in EUCLASE_ENERGIES if self.hand_energy[eid] > 0)
            return distinct < 2 or self.euclase_plan.target >= 0
        return False

    def _has_useful_discard(self) -> bool:
        return any(self.discard_counts[cid] > 0 for cid in RECOVERY_IDS)

    def _should_switch_item(self) -> bool:
        if self.active is None:
            return False
        if self.active_sylveon_wall:
            return False
        if self.backup_sylveon_wall and not self.active_glaceon_ready and self.euclase_plan.target < 0:
            return True
        if self.active.id == C.GLACEON_EX and self._frost_ready(self.active):
            return False
        if self.active.id == C.VAPOREON_EX and self._vaporeon_ready(self.active) and self.euclase_plan.target < 0:
            return False
        return self.backup_glaceon_ready or self.backup_vaporeon_ready

    def _should_retreat(self) -> bool:
        if self.active is None:
            return False
        if self.active_sylveon_wall:
            return False
        if self.backup_sylveon_wall and not self.active_glaceon_ready and self.euclase_plan.target < 0:
            return True
        if self.active.id == C.GLACEON_EX and self._frost_ready(self.active):
            return False
        if self.active.id == C.VAPOREON_EX and self._vaporeon_ready(self.active) and self.euclase_plan.target < 0:
            return False
        return self.backup_glaceon_ready or self.backup_vaporeon_ready


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return list(my_deck)

    global pre_turn
    if pre_turn != obs.current.turn:
        pre_turn = obs.current.turn
        last_attack_plan.update({"turn": -1, "mode": "", "target": -1})

    return GlaceonPolicy(obs).choose()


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
