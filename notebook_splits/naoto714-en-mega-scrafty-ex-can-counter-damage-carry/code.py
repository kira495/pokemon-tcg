# Extracted from naoto714__en-mega-scrafty-ex-can-counter-damage-carry.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile deck.csv
610
610
610
610
896
896
896
896
112
112
112
688
688
140
141
305
305
66
66
7
7
7
7
7
7
7
7
7
7
7
14
14
14
1086
1086
1086
1086
1145
1145
1145
1145
1121
1121
1121
1102
1102
1097
1097
1167
1176
1176
1182
1182
1195
1195
1197
1197
1186
1225
1225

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
    BASIC_PSYCHIC_ENERGY = 5
    BASIC_DARK_ENERGY = 7
    SPIKY_ENERGY = 14

    DUNSPARCE = 305
    DUDUNSPARCE = 66
    MUNKIDORI = 112
    FEZANDIPITI_EX = 140
    PECHARUNT_EX = 141
    LILLIES_CLEFAIRY_EX = 272
    SCRAGGY = 610
    SPIRITOMB = 688
    MEGA_SCRAFTY_EX = 896

    UNFAIR_STAMP = 1080
    BUDDY_BUDDY_POFFIN = 1086
    HAND_TRIMMER = 1087
    NIGHT_STRETCHER = 1097
    DUSK_BALL = 1102
    ULTRA_BALL = 1121
    SWITCH = 1123
    POKEMON_CATCHER = 1124
    MEGA_SIGNAL = 1145
    SURVIVAL_BRACE = 1155
    HERO_CAPE = 1159
    DELUXE_BOMB = 1167
    PUNK_HELMET = 1176
    BOSS_ORDERS = 1182
    ERI = 1186
    JANINES_SECRET_ART = 1195
    XEROSICS_MACHINATIONS = 1197
    HILDA = 1225
    LILLIES_DETERMINATION = 1227
    WALLYS_COMPASSION = 1229
    GRAVITY_MOUNTAIN = 1252


ATTACK_MUNKIDORI_MIND_BEND = 141
ATTACK_PECHARUNT_IRRITATED_OUTBURST = 184
ATTACK_LILLIES_CLEFAIRY_FULL_MOON_RONDO = 371
ATTACK_SPIRITOMB_MOUNTAIN_BREAKER = 996
ATTACK_SCRAFTY_OUTLAW_LEG = 1293

MAIN_LINE = {C.SCRAGGY, C.MEGA_SCRAFTY_EX}
SETUP_BASICS = {C.SCRAGGY, C.DUNSPARCE, C.SPIRITOMB}
DRAW_SUPPORTERS = {C.HILDA, C.LILLIES_DETERMINATION}
DISRUPTION_SUPPORTERS = {C.BOSS_ORDERS, C.ERI, C.XEROSICS_MACHINATIONS}
SEARCH_ITEMS = {C.BUDDY_BUDDY_POFFIN, C.DUSK_BALL, C.ULTRA_BALL, C.MEGA_SIGNAL}
TOOLS = {C.PUNK_HELMET, C.DELUXE_BOMB, C.SURVIVAL_BRACE, C.HERO_CAPE}

PRIORITY_TARGETS = {
    677: 2400,  # Riolu
    673: 2300,  # Makuhita
    678: 3600,  # Mega Lucario ex
    741: 2300,  # Abra
    742: 1800,  # Kadabra
    119: 2200,  # Dreepy
    120: 2100,  # Drakloak
    1030: 2100,  # Staryu
    360: 2100,  # Misty's Staryu
    169: 1900,  # Duraludon
    665: 1800,  # Scorbunny
    666: 1800,  # Cinderace
    305: 1300,  # Dunsparce
    344: 1700,  # Dwebble
    858: 1200,  # Psyduck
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


def energy_ids(pokemon: Pokemon | None) -> list[int]:
    if pokemon is None:
        return []
    cards = getattr(pokemon, "energyCards", None)
    if cards is not None:
        return [int(card.id) for card in cards]
    return [int(energy) for energy in (getattr(pokemon, "energies", []) or [])]


def energy_count(pokemon: Pokemon | None) -> int:
    return len(energy_ids(pokemon))


def dark_energy_count(pokemon: Pokemon | None) -> int:
    return sum(1 for eid in energy_ids(pokemon) if eid == C.BASIC_DARK_ENERGY)


def has_tool(pokemon: Pokemon | None, tool_id: int) -> bool:
    return pokemon is not None and any(card.id == tool_id for card in (getattr(pokemon, "tools", []) or []))


def has_any_tool(pokemon: Pokemon | None) -> bool:
    return pokemon is not None and bool(getattr(pokemon, "tools", []) or [])


def is_energy(card: Card | Pokemon | None) -> bool:
    data = data_for(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


def max_hp(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    data = data_for(pokemon)
    return int(getattr(data, "hp", pokemon.hp) or pokemon.hp)


def damage_on(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return max(0, max_hp(pokemon) - int(getattr(pokemon, "hp", 0) or 0))


def prize_count(pokemon: Pokemon | None) -> int:
    data = data_for(pokemon)
    if not data:
        return 1
    return 3 if data.megaEx else 2 if data.ex else 1


def is_dark_pokemon(pokemon: Pokemon | Card | None) -> bool:
    return card_id(pokemon) in {C.SCRAGGY, C.MEGA_SCRAFTY_EX, C.SPIRITOMB, C.PECHARUNT_EX}


class ScraftyPolicy:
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
        self.hand_dark = 0
        self.hand_psychic = 0
        self.hand_spiky = 0
        self.variant = self._variant_from_deck()
        self._count_cards()

        self.active_scrafty_ready = self._scrafty_ready(self.active)
        self.backup_scrafty_ready = any(
            self._scrafty_ready(pokemon)
            for area, _, pokemon in field_pokemon(self.me)
            if area != AreaType.ACTIVE
        )
        self.has_scrafty_in_play = any(p.id == C.MEGA_SCRAFTY_EX for _, _, p in field_pokemon(self.me))
        self.can_outlaw_leg = any(
            option.type == OptionType.ATTACK and option.attackId == ATTACK_SCRAFTY_OUTLAW_LEG
            for option in self.select.option or []
        )
        self.damaged_own = [p for _, _, p in field_pokemon(self.me) if damage_on(p) >= 10]
        self.active_clefairy_ready = self._clefairy_ready(self.active)
        self.backup_clefairy_ready = any(
            self._clefairy_ready(pokemon)
            for area, _, pokemon in field_pokemon(self.me)
            if area != AreaType.ACTIVE
        )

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

    def _variant_from_deck(self) -> str:
        if C.DELUXE_BOMB in my_deck:
            return "bomb"
        if C.SURVIVAL_BRACE in my_deck:
            return "survival"
        if C.HERO_CAPE in my_deck:
            return "cape"
        return "stamp"

    def _count_cards(self) -> None:
        for _, _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in getattr(self.me, "hand", []) or []:
            self.hand_counts[card.id] += 1
            if card.id == C.BASIC_PSYCHIC_ENERGY:
                self.hand_psychic += 1
            elif card.id == C.BASIC_DARK_ENERGY:
                self.hand_dark += 1
            elif card.id == C.SPIKY_ENERGY:
                self.hand_spiky += 1
        for card in getattr(self.me, "discard", []) or []:
            self.discard_counts[card.id] += 1

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number)
        if option.type == OptionType.YES:
            return 100 if self.context == SelectContext.IS_FIRST else 1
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
            return 13200 if self._should_retreat() else -1
        if option.type == OptionType.ATTACK:
            return self._score_attack(option)
        if option.type == OptionType.END:
            return 1
        return 100

    def _score_card(self, option) -> float:
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        if card is None:
            return 0

        if owner == self.op_index and isinstance(card, Pokemon):
            return self._opponent_target_score(card)

        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if isinstance(card, Pokemon):
                return self._active_choice_score(card)
            return 0
        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return self._setup_active_score(card)
        if self.context in (SelectContext.SETUP_BENCH_POKEMON, SelectContext.TO_BENCH):
            return self._bench_score(card)
        if self.context in (SelectContext.TO_HAND, SelectContext.LOOK):
            return self._to_hand_score(card)
        if self.context in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            return self._to_hand_score(card)
        if self.context == SelectContext.ATTACH_FROM and isinstance(card, Pokemon):
            return self._attach_target_score(card, card.id)
        if self.context in (SelectContext.DISCARD, SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
            return self._discard_score(card)
        if self.context in (SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return 700 if card.id in MAIN_LINE or card.id == C.MUNKIDORI or is_energy(card) else 90

        if isinstance(card, Pokemon):
            return self._own_pokemon_score(card)
        return self._to_hand_score(card) * 0.1

    def _setup_active_score(self, card: Card | Pokemon) -> float:
        if card.id == C.SCRAGGY:
            return 1400
        if card.id == C.DUNSPARCE:
            return 800
        if card.id == C.SPIRITOMB:
            return 620
        if card.id == C.MUNKIDORI:
            return 300
        return 10

    def _bench_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.SCRAGGY:
            line = self.field_counts[C.SCRAGGY] + self.field_counts[C.MEGA_SCRAFTY_EX]
            return 1550 if line < 2 else 980 if line < 3 else 140
        if cid == C.MUNKIDORI:
            return 1180 if self.field_counts[C.MUNKIDORI] < 1 else 760 if self.field_counts[C.MUNKIDORI] < 2 else 80
        if cid == C.SPIRITOMB:
            return 980 if self.field_counts[C.SPIRITOMB] < 1 else 530 if self.field_counts[C.SPIRITOMB] < 2 else 60
        if cid == C.DUNSPARCE:
            return 780 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 90
        if cid == C.FEZANDIPITI_EX:
            return 520 if self.field_counts[C.FEZANDIPITI_EX] == 0 else -20
        if cid == C.PECHARUNT_EX:
            return 620 if self.field_counts[C.PECHARUNT_EX] == 0 else -20
        if cid == C.LILLIES_CLEFAIRY_EX:
            if self.field_counts[C.LILLIES_CLEFAIRY_EX] < 1:
                return 1280 if self._opponent_has_fighting_line() else 760
            return 620 if self._opponent_has_fighting_line() and self.field_counts[C.LILLIES_CLEFAIRY_EX] < 2 else 70
        return 40

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        base = 120 - self.hand_counts[cid] * 20
        line_count = self.field_counts[C.SCRAGGY] + self.field_counts[C.MEGA_SCRAFTY_EX]
        if cid == C.MEGA_SCRAFTY_EX:
            need = self.field_counts[C.SCRAGGY] > self.field_counts[C.MEGA_SCRAFTY_EX]
            return base + (1900 if need else 520)
        if cid == C.SCRAGGY:
            return base + (1500 if line_count < 2 else 420 if line_count < 3 else 80)
        if cid == C.MUNKIDORI:
            return base + (1060 if self.field_counts[C.MUNKIDORI] < 1 else 620 if self.field_counts[C.MUNKIDORI] < 2 else 80)
        if cid == C.SPIRITOMB:
            return base + (880 if self.field_counts[C.SPIRITOMB] < 1 else 360)
        if cid == C.DUDUNSPARCE:
            return base + (650 if self.field_counts[C.DUNSPARCE] > self.field_counts[C.DUDUNSPARCE] and self.me.deckCount > 10 else 80)
        if cid == C.DUNSPARCE:
            return base + (560 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 60)
        if cid == C.FEZANDIPITI_EX:
            return base + (420 if self.field_counts[C.FEZANDIPITI_EX] == 0 else 40)
        if cid == C.PECHARUNT_EX:
            return base + (520 if self.field_counts[C.PECHARUNT_EX] == 0 else 50)
        if cid == C.LILLIES_CLEFAIRY_EX:
            if self.field_counts[C.LILLIES_CLEFAIRY_EX] < 1:
                return base + (1280 if self._opponent_has_fighting_line() else 520)
            return base + (680 if self._opponent_has_fighting_line() and self.field_counts[C.LILLIES_CLEFAIRY_EX] < 2 else 80)
        if cid == C.BASIC_PSYCHIC_ENERGY:
            return base + (1120 if self._clefairy_needs_psychic() else 80)
        if cid == C.BASIC_DARK_ENERGY:
            if self._munkidori_needs_dark():
                return base + 1350
            return base + (1180 if self.hand_dark == 0 else 620)
        if cid == C.SPIKY_ENERGY:
            return base + (900 if self.has_scrafty_in_play or self.hand_counts[C.MEGA_SCRAFTY_EX] else 260)
        if cid in SEARCH_ITEMS:
            return base + 760
        if cid in TOOLS:
            return base + (980 if self.has_scrafty_in_play or self.hand_counts[C.MEGA_SCRAFTY_EX] else 240)
        if cid == C.UNFAIR_STAMP:
            return base + (760 if self.variant == "stamp" else 180)
        if cid == C.NIGHT_STRETCHER:
            return base + (820 if self._has_useful_discard() else 120)
        if cid in DISRUPTION_SUPPORTERS:
            return base + 620
        if cid == C.WALLYS_COMPASSION:
            return base + (900 if self._wally_is_useful() else 100)
        if cid in DRAW_SUPPORTERS or cid == C.JANINES_SECRET_ART:
            return base + 560
        if cid == C.GRAVITY_MOUNTAIN:
            return base + 380
        return base

    def _discard_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.BASIC_PSYCHIC_ENERGY:
            return 220 if self.hand_psychic > 1 and not self._clefairy_needs_psychic() else -560
        if cid == C.BASIC_DARK_ENERGY:
            return 260 if self.hand_dark > 2 else -650
        if cid == C.SPIKY_ENERGY:
            return 120 if self.hand_spiky > 1 else -520
        if cid in MAIN_LINE or cid in TOOLS or cid in (C.MUNKIDORI, C.LILLIES_CLEFAIRY_EX):
            return -900
        if cid in (C.FEZANDIPITI_EX, C.PECHARUNT_EX) and self.field_counts[cid] == 0:
            return -500
        if cid in DRAW_SUPPORTERS and self.hand_counts[cid] > 1:
            return 420
        if cid == C.WALLYS_COMPASSION:
            return -420 if self._wally_is_useful() else 180
        if cid in SEARCH_ITEMS and self.field_counts[C.SCRAGGY] >= 2 and self.field_counts[C.MEGA_SCRAFTY_EX] >= 1:
            return 300
        return 100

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
        cid = card.id
        if cid == C.SCRAGGY:
            line = self.field_counts[C.SCRAGGY] + self.field_counts[C.MEGA_SCRAFTY_EX]
            return 22000 - line * 1400
        if cid == C.MUNKIDORI:
            return 17400 if self.field_counts[C.MUNKIDORI] < 1 else 8800 if self.field_counts[C.MUNKIDORI] < 2 else -1
        if cid == C.SPIRITOMB:
            return 16600 if self.field_counts[C.SPIRITOMB] < 1 else 7600 if self.field_counts[C.SPIRITOMB] < 2 else -1
        if cid == C.DUNSPARCE:
            return 14000 if self.field_counts[C.DUNSPARCE] + self.field_counts[C.DUDUNSPARCE] < 2 else 800
        if cid == C.FEZANDIPITI_EX:
            return 13200 if self.field_counts[C.FEZANDIPITI_EX] == 0 else -1
        if cid == C.PECHARUNT_EX:
            return 13600 if self.field_counts[C.PECHARUNT_EX] == 0 else -1
        if cid == C.LILLIES_CLEFAIRY_EX:
            if self.field_counts[C.LILLIES_CLEFAIRY_EX] < 1:
                return 17800 if self._opponent_has_fighting_line() else 9800
            return 10800 if self._opponent_has_fighting_line() and self.field_counts[C.LILLIES_CLEFAIRY_EX] < 2 else -1
        return 300

    def _score_play_trainer(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.BUDDY_BUDDY_POFFIN:
            need = self.field_counts[C.SCRAGGY] < 2 or self.field_counts[C.DUNSPARCE] < 1
            return 20800 if need else -1
        if cid == C.MEGA_SIGNAL:
            return 20600 if self.field_counts[C.MEGA_SCRAFTY_EX] < min(2, self.field_counts[C.SCRAGGY]) else 5200
        if cid in (C.ULTRA_BALL, C.DUSK_BALL):
            if self.field_counts[C.SCRAGGY] < 2 or self.field_counts[C.MEGA_SCRAFTY_EX] < min(2, self.field_counts[C.SCRAGGY]):
                return 19800
            if self.field_counts[C.MUNKIDORI] < 1:
                return 15400
            if self.field_counts[C.SPIRITOMB] < 1:
                return 11200
            return 3800
        if cid == C.NIGHT_STRETCHER:
            return 13800 if self._has_useful_discard() else -1
        if cid == C.UNFAIR_STAMP:
            if self.variant == "stamp" and self._behind_or_ko_happened():
                return 22000
            return -1
        if cid == C.HAND_TRIMMER:
            return 8200 if self._opponent_hand_large() else -1
        if cid == C.GRAVITY_MOUNTAIN:
            return 11400 if self._opponent_has_stage2() else 900
        if cid == C.SWITCH:
            return 12800 if self._should_switch_item() else -1
        if cid == C.POKEMON_CATCHER:
            if self.active_scrafty_ready or self.can_outlaw_leg:
                return 24200 if self._has_soft_boss_target() else 11800
            return -1
        if cid == C.BOSS_ORDERS:
            if self.state.supporterPlayed:
                return -1
            if self.active_scrafty_ready or self.can_outlaw_leg:
                return 24800 if self._has_soft_boss_target() else 17500
            return -1
        if cid == C.JANINES_SECRET_ART:
            if self.state.supporterPlayed:
                return -1
            return 16800 if self._janine_has_targets() else 1800
        if cid == C.WALLYS_COMPASSION:
            if self.state.supporterPlayed:
                return -1
            return 18800 if self._wally_is_useful() else -1
        if cid == C.XEROSICS_MACHINATIONS:
            if self.state.supporterPlayed:
                return -1
            return 13600 if self.active_scrafty_ready or self._opponent_hand_large() else 2600
        if cid == C.ERI:
            if self.state.supporterPlayed:
                return -1
            return 9600 if self.active_scrafty_ready or self.state.turn <= 4 else 2200
        if cid == C.HILDA:
            if self.state.supporterPlayed:
                return -1
            need = self.field_counts[C.MEGA_SCRAFTY_EX] < min(2, self.field_counts[C.SCRAGGY]) or self.hand_dark == 0
            return 16200 if need else 3600
        if cid == C.LILLIES_DETERMINATION:
            if self.state.supporterPlayed or self.me.deckCount <= 8:
                return -1
            return 14200 if not self.active_scrafty_ready else 2400
        return 900

    def _score_attach(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id in TOOLS:
            return self._tool_attach_score(card.id, pokemon, option.inPlayArea)
        if card.id in (C.BASIC_PSYCHIC_ENERGY, C.BASIC_DARK_ENERGY, C.SPIKY_ENERGY):
            return 9000 + self._energy_attach_score(card.id, pokemon, option.inPlayArea)
        return 100

    def _tool_attach_score(self, tool_id: int, pokemon: Pokemon, area) -> float:
        if has_any_tool(pokemon):
            return -50000
        active_bonus = 900 if AreaType(area) == AreaType.ACTIVE else 0
        if pokemon.id == C.MEGA_SCRAFTY_EX:
            if tool_id == C.DELUXE_BOMB:
                return (23000 if self.variant == "bomb" else 12000) + active_bonus
            if tool_id == C.SURVIVAL_BRACE:
                return (22000 if self.variant == "survival" else 9000) + active_bonus
            if tool_id == C.HERO_CAPE:
                return (20500 if self.variant == "cape" else 8500) + active_bonus
            if tool_id == C.PUNK_HELMET:
                if self.variant in ("bomb", "survival", "cape"):
                    return 2800 + active_bonus
                return 19800 + active_bonus
        if pokemon.id == C.SCRAGGY and tool_id == C.PUNK_HELMET:
            return (3200 if self.variant in ("bomb", "survival", "cape") else 7600) + active_bonus
        if pokemon.id == C.SPIRITOMB and tool_id == C.PUNK_HELMET:
            return 1100 + active_bonus
        return -50000

    def _energy_attach_score(self, energy_id: int, pokemon: Pokemon, area) -> float:
        active = AreaType(area) == AreaType.ACTIVE
        score = -120
        if energy_id == C.BASIC_DARK_ENERGY and pokemon.id == C.MUNKIDORI:
            score = 4800 if dark_energy_count(pokemon) == 0 else -100
            if self.damaged_own:
                score += 1400
        elif pokemon.id == C.MEGA_SCRAFTY_EX:
            if energy_id == C.BASIC_DARK_ENERGY:
                missing_dark = max(0, 2 - dark_energy_count(pokemon))
                score = 4200 + missing_dark * 900 if missing_dark else 700
            elif energy_id == C.SPIKY_ENERGY:
                score = 4300 if dark_energy_count(pokemon) >= 2 and C.SPIKY_ENERGY not in energy_ids(pokemon) else 900
            if self._scrafty_ready(pokemon):
                score -= 500
        elif pokemon.id == C.SCRAGGY:
            if energy_id == C.BASIC_DARK_ENERGY:
                score = 3500 + max(0, 2 - dark_energy_count(pokemon)) * 700
            elif energy_id == C.SPIKY_ENERGY and dark_energy_count(pokemon) >= 2:
                score = 2500
        elif pokemon.id in (C.SPIRITOMB, C.PECHARUNT_EX):
            score = 1300 if energy_id == C.BASIC_DARK_ENERGY and dark_energy_count(pokemon) == 0 else -100
        elif pokemon.id == C.FEZANDIPITI_EX:
            score = 1000 if energy_count(pokemon) < 3 else -100
        elif pokemon.id == C.LILLIES_CLEFAIRY_EX:
            has_psychic = C.BASIC_PSYCHIC_ENERGY in energy_ids(pokemon)
            if energy_id == C.BASIC_PSYCHIC_ENERGY and not has_psychic:
                score = 5400
            elif has_psychic and energy_count(pokemon) < 2:
                score = 3600 if self._opponent_has_fighting_line() else 1200
            elif energy_id == C.BASIC_PSYCHIC_ENERGY and energy_count(pokemon) < 2:
                score = 2400
            else:
                score = -120
        if active:
            score += 320
        return score

    def _score_evolve(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        pokemon = get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)
        if card is None or pokemon is None:
            return 0
        if card.id == C.MEGA_SCRAFTY_EX and pokemon.id == C.SCRAGGY:
            score = 21000 + energy_count(pokemon) * 1200 + pokemon.hp
            if option.inPlayArea == AreaType.ACTIVE:
                score += 1600
            return score
        if card.id == C.DUDUNSPARCE and pokemon.id == C.DUNSPARCE:
            return 8200 if self.me.deckCount > 10 else -1
        return 500

    def _score_ability(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card is None:
            return 0
        if card.id == C.MUNKIDORI:
            return 26000 if self._munkidori_can_move_damage() else -1
        if card.id == C.DUDUNSPARCE:
            return 15600 if self.me.deckCount > 10 and not self.active_scrafty_ready else 4200
        if card.id == C.FEZANDIPITI_EX:
            return 15000 if self.me.deckCount > 8 and not self.active_scrafty_ready else 4600
        if card.id == C.PECHARUNT_EX:
            return 15400 if self._pecharunt_should_switch() else -1
        return 5000

    def _score_attack(self, option) -> float:
        if option.attackId == ATTACK_SCRAFTY_OUTLAW_LEG:
            score = 18000 + self._active_attack_value(160)
            if self.variant == "stamp":
                score += 900
            return score
        if option.attackId == ATTACK_PECHARUNT_IRRITATED_OUTBURST:
            return 7800 + self._active_attack_value(60 * max(1, self._opponent_prizes_taken()))
        if option.attackId == ATTACK_LILLIES_CLEFAIRY_FULL_MOON_RONDO:
            return 17600 + self._active_attack_value(self._full_moon_rondo_damage_for_score())
        if option.attackId == ATTACK_MUNKIDORI_MIND_BEND:
            return 5200 + self._active_attack_value(60)
        if option.attackId == ATTACK_SPIRITOMB_MOUNTAIN_BREAKER:
            return 4600
        return 1000

    def _active_attack_value(self, damage: int) -> float:
        if self.op_active is None:
            return 0
        hp = int(getattr(self.op_active, "hp", 0) or 0)
        score = min(damage, hp) * 14 + prize_count(self.op_active) * 700
        if damage >= hp:
            score += 6000 + prize_count(self.op_active) * 1500
        if self.op_active.id in PRIORITY_TARGETS:
            score += PRIORITY_TARGETS[self.op_active.id]
        return score

    def _opponent_target_score(self, pokemon: Pokemon) -> float:
        score = 900 + prize_count(pokemon) * 1200 + energy_count(pokemon) * 260
        hp = int(getattr(pokemon, "hp", 0) or 0)
        if hp <= 160:
            score += 2600
        elif hp <= 300:
            score += 1700
        else:
            score += 1100
        score += PRIORITY_TARGETS.get(pokemon.id, 0)
        if damage_on(pokemon) >= max(0, hp - 160):
            score += 2500
        data = data_for(pokemon)
        if data and (data.ex or data.megaEx):
            score += 900
        return score

    def _own_pokemon_score(self, pokemon: Pokemon) -> float:
        if pokemon.id == C.MEGA_SCRAFTY_EX:
            score = 8200 + energy_count(pokemon) * 450 + damage_on(pokemon) * 10
            if self._scrafty_ready(pokemon):
                score += 2600
            return score
        if pokemon.id == C.SCRAGGY:
            return 5200 + energy_count(pokemon) * 500
        if pokemon.id == C.MUNKIDORI:
            return 4200 + dark_energy_count(pokemon) * 1200
        if pokemon.id == C.LILLIES_CLEFAIRY_EX:
            score = 3900 + energy_count(pokemon) * 900
            if self._clefairy_ready(pokemon):
                score += 3600
            if self._opponent_has_fighting_line():
                score += 1600
            return score
        if pokemon.id == C.PECHARUNT_EX:
            return 3400
        if pokemon.id == C.SPIRITOMB:
            return 3000
        if pokemon.id == C.FEZANDIPITI_EX:
            return 2400
        return 100

    def _active_choice_score(self, pokemon: Pokemon) -> float:
        score = self._own_pokemon_score(pokemon) + pokemon.hp
        if pokemon.id == C.MEGA_SCRAFTY_EX:
            score += 6000
            if self._scrafty_ready(pokemon):
                score += 5000
            if has_tool(pokemon, C.PUNK_HELMET) or has_tool(pokemon, C.DELUXE_BOMB):
                score += 1800
        elif pokemon.id == C.SCRAGGY:
            score += 800
        elif pokemon.id == C.LILLIES_CLEFAIRY_EX:
            if self._clefairy_ready(pokemon):
                score += 7200
            if self.op_active is not None and data_for(self.op_active) and data_for(self.op_active).weakness == C.BASIC_PSYCHIC_ENERGY:
                score += 4200
        return score

    def _scrafty_ready(self, pokemon: Pokemon | None) -> bool:
        if pokemon is None or pokemon.id != C.MEGA_SCRAFTY_EX:
            return False
        return dark_energy_count(pokemon) >= 2 and energy_count(pokemon) >= 3

    def _clefairy_ready(self, pokemon: Pokemon | None) -> bool:
        if pokemon is None or pokemon.id != C.LILLIES_CLEFAIRY_EX:
            return False
        return C.BASIC_PSYCHIC_ENERGY in energy_ids(pokemon) and energy_count(pokemon) >= 2

    def _clefairy_needs_psychic(self) -> bool:
        return any(
            p.id == C.LILLIES_CLEFAIRY_EX and C.BASIC_PSYCHIC_ENERGY not in energy_ids(p)
            for _, _, p in field_pokemon(self.me)
        ) or (
            self.hand_counts[C.LILLIES_CLEFAIRY_EX] > 0
            and self.hand_psychic == 0
            and self._opponent_has_fighting_line()
        )

    def _full_moon_rondo_damage_for_score(self) -> int:
        base = 20 + 20 * (len(getattr(self.me, "bench", []) or []) + len(getattr(self.opponent, "bench", []) or []))
        data = data_for(self.op_active)
        if data and data.weakness == C.BASIC_PSYCHIC_ENERGY:
            return base * 2
        return base

    def _active_can_take_prize_now(self) -> bool:
        if self.op_active is None or not self.active_scrafty_ready:
            return False
        return int(getattr(self.op_active, "hp", 0) or 0) <= 160

    def _has_soft_boss_target(self) -> bool:
        for _, _, pokemon in field_pokemon(self.opponent):
            if pokemon is self.op_active:
                continue
            hp = int(getattr(pokemon, "hp", 0) or 0)
            if hp <= 160 or pokemon.id in PRIORITY_TARGETS:
                return True
        return False

    def _opponent_has_fighting_line(self) -> bool:
        if self.op_active is not None and self.op_active.id in {673, 674, 677, 678}:
            return True
        return any(p.id in {673, 674, 677, 678} for _, _, p in field_pokemon(self.opponent))

    def _wally_is_useful(self) -> bool:
        return (
            self.active is not None
            and self.active.id == C.MEGA_SCRAFTY_EX
            and damage_on(self.active) >= 170
            and not self._active_can_take_prize_now()
        )

    def _munkidori_needs_dark(self) -> bool:
        return any(p.id == C.MUNKIDORI and dark_energy_count(p) == 0 for _, _, p in field_pokemon(self.me))

    def _munkidori_can_move_damage(self) -> bool:
        has_fueled_munkidori = any(p.id == C.MUNKIDORI and dark_energy_count(p) > 0 for _, _, p in field_pokemon(self.me))
        return has_fueled_munkidori and bool(self.damaged_own) and self.op_active is not None

    def _pecharunt_should_switch(self) -> bool:
        if self.active is None or self.active.id == C.MEGA_SCRAFTY_EX:
            return False
        return self.backup_scrafty_ready or any(
            p.id == C.MEGA_SCRAFTY_EX for area, _, p in field_pokemon(self.me) if area != AreaType.ACTIVE
        )

    def _should_retreat(self) -> bool:
        if self.active is None:
            return False
        if self.active.id == C.LILLIES_CLEFAIRY_EX and self._clefairy_ready(self.active):
            return False
        if self.backup_clefairy_ready:
            if self.active.id != C.MEGA_SCRAFTY_EX or self._opponent_has_fighting_line():
                return True
        if self.active.id == C.MEGA_SCRAFTY_EX and self._scrafty_ready(self.active):
            return False
        return self.backup_scrafty_ready

    def _should_switch_item(self) -> bool:
        return self._should_retreat() or self._pecharunt_should_switch()

    def _janine_has_targets(self) -> bool:
        targets = [
            p for _, _, p in field_pokemon(self.me)
            if is_dark_pokemon(p) and dark_energy_count(p) < (2 if p.id in MAIN_LINE else 1)
        ]
        return bool(targets)

    def _attach_target_score(self, pokemon: Pokemon, _card_id: int | None = None) -> float:
        score = self._own_pokemon_score(pokemon)
        if pokemon.id == C.MUNKIDORI and dark_energy_count(pokemon) == 0 and self.damaged_own:
            score += 2200
        if pokemon.id == C.MEGA_SCRAFTY_EX and dark_energy_count(pokemon) < 2:
            score += 1800
        if pokemon.id == C.LILLIES_CLEFAIRY_EX and self._opponent_has_fighting_line():
            score += 1600
        return score

    def _has_useful_discard(self) -> bool:
        return any(self.discard_counts[cid] for cid in (C.SCRAGGY, C.MEGA_SCRAFTY_EX, C.MUNKIDORI, C.BASIC_DARK_ENERGY))

    def _behind_or_ko_happened(self) -> bool:
        try:
            return self.me.prizeCount > self.opponent.prizeCount
        except Exception:
            return True

    def _opponent_hand_large(self) -> bool:
        return len(getattr(self.opponent, "hand", []) or []) >= 5

    def _opponent_has_stage2(self) -> bool:
        for _, _, pokemon in field_pokemon(self.opponent):
            data = data_for(pokemon)
            if data and getattr(data, "stage", "") == "Stage 2 Pokémon":
                return True
            if pokemon.id in {121, 743}:
                return True
        return False

    def _opponent_prizes_taken(self) -> int:
        try:
            return max(0, 6 - int(self.opponent.prizeCount))
        except Exception:
            return 1


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return list(my_deck)
    policy = ScraftyPolicy(obs)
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
