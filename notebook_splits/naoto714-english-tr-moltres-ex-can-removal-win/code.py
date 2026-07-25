# Extracted from naoto714__english-tr-moltres-ex-can-removal-win.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 12]
# [IPython cell magic] %%writefile deck.csv
407
407
407
407
24
24
431
431
414
414
463
463
426
426
1163
15
15
15
15
2
2
2
2
5
5
2
2
2
2
1132
1132
1132
1132
1134
1134
1134
1097
1097
1118
1118
1123
1155
1216
1216
1216
1216
1218
1218
1218
1220
1220
1220
1220
1194
1194
1194
1198
1198
1257
1257

# %% [notebook cell 13]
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
    BASIC_FIRE_ENERGY = 2
    BASIC_PSYCHIC_ENERGY = 5
    TEAM_ROCKET_ENERGY = 15

    TEAM_ROCKET_KANGASKHAN_EX = 24
    TEAM_ROCKET_MOLTRES_EX = 407
    TEAM_ROCKET_HOUNDOUR = 408
    TEAM_ROCKET_HOUNDOOM = 409
    TEAM_ROCKET_ARTICUNO = 414
    TEAM_ROCKET_ZAPDOS = 425
    TEAM_ROCKET_MAREEP = 426
    TEAM_ROCKET_MEWTWO_EX = 431
    TEAM_ROCKET_WOBBUFFET = 432
    TEAM_ROCKET_MURKROW = 463

    PRIME_CATCHER = 1088
    NIGHT_STRETCHER = 1097
    ENERGY_RETRIEVAL = 1118
    SWITCH = 1123
    TEAM_ROCKET_GREAT_BALL = 1132
    TEAM_ROCKET_TRANSCEIVER = 1134
    SURVIVAL_BRACE = 1155
    POWERGLASS = 1163

    COLRESS_TENACITY = 1194
    CRISPIN = 1198
    TEAM_ROCKET_ARIANA = 1216
    TEAM_ROCKET_ARCHER = 1217
    TEAM_ROCKET_GIOVANNI = 1218
    TEAM_ROCKET_PETREL = 1219
    TEAM_ROCKET_PROTON = 1220
    FIREBREATHER = 1232
    TEAM_ROCKET_FACTORY = 1257


ATTACK_KANGASKHAN_COMET_PUNCH = 6
ATTACK_KANGASKHAN_WICKED_IMPACT = 7
ATTACK_MOLTRES_FLAME_SCREEN = 570
ATTACK_MOLTRES_EVIL_INCINERATION = 571
ATTACK_HOUNDOUR_STEADY_FIREBREATHING = 572
ATTACK_HOUNDOOM_CRUEL_COAL = 573
ATTACK_HOUNDOOM_SCORCHING_FIRE = 574
ATTACK_ARTICUNO_DARK_FROST = 583
ATTACK_ZAPDOS_JAMMING_WING = 599
ATTACK_ZAPDOS_WICKED_THUNDER = 600
ATTACK_MAREEP_PROCUREMENT = 601
ATTACK_MEWTWO_ERASURE_BALL = 608
ATTACK_WOBBUFFET_ROCKET_MIRROR = 609
ATTACK_MURKROW_DECEIT = 652
ATTACK_MURKROW_TORMENT = 653

TEAM_ROCKET_POKEMON = {
    C.TEAM_ROCKET_KANGASKHAN_EX,
    C.TEAM_ROCKET_MOLTRES_EX,
    C.TEAM_ROCKET_HOUNDOUR,
    C.TEAM_ROCKET_HOUNDOOM,
    C.TEAM_ROCKET_ARTICUNO,
    C.TEAM_ROCKET_ZAPDOS,
    C.TEAM_ROCKET_MAREEP,
    C.TEAM_ROCKET_MEWTWO_EX,
    C.TEAM_ROCKET_WOBBUFFET,
    C.TEAM_ROCKET_MURKROW,
}

TEAM_ROCKET_SUPPORTERS = {
    C.TEAM_ROCKET_ARIANA,
    C.TEAM_ROCKET_ARCHER,
    C.TEAM_ROCKET_GIOVANNI,
    C.TEAM_ROCKET_PETREL,
    C.TEAM_ROCKET_PROTON,
}

SUPPORTERS = TEAM_ROCKET_SUPPORTERS | {
    C.COLRESS_TENACITY,
    C.CRISPIN,
    C.FIREBREATHER,
}

SEARCH_TRAINERS = {
    C.TEAM_ROCKET_GREAT_BALL,
    C.TEAM_ROCKET_TRANSCEIVER,
    C.COLRESS_TENACITY,
    C.CRISPIN,
    C.TEAM_ROCKET_PROTON,
    C.TEAM_ROCKET_ARIANA,
    C.TEAM_ROCKET_GIOVANNI,
    C.TEAM_ROCKET_PETREL,
}

POKEMON_RECOVERY_IDS = {
    C.TEAM_ROCKET_MOLTRES_EX,
    C.TEAM_ROCKET_KANGASKHAN_EX,
    C.TEAM_ROCKET_MEWTWO_EX,
    C.TEAM_ROCKET_ARTICUNO,
    C.TEAM_ROCKET_MAREEP,
    C.TEAM_ROCKET_MURKROW,
}

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}

_DIAG = {"calls": 0, "fallback": 0}
_LAST_EVIL = {"turn": -1, "serial": -1}


def get_card(obs: Observation, area: AreaType | int | None, index: int | None, player_index: int | None) -> Pokemon | Card | None:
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


def card_data(card: Card | Pokemon | None):
    return card_table.get(card_id(card))


def attached_energy_cards(pokemon: Pokemon | None) -> list[Card]:
    if pokemon is None:
        return []
    return list(getattr(pokemon, "energyCards", None) or [])


def attached_energy_types(pokemon: Pokemon | None) -> list[int]:
    if pokemon is None:
        return []
    return [int(e) for e in (getattr(pokemon, "energies", None) or [])]


def energy_count(pokemon: Pokemon | None) -> int:
    return len(attached_energy_types(pokemon))


def has_energy_card(pokemon: Pokemon | None, energy_id: int) -> bool:
    return any(card.id == energy_id for card in attached_energy_cards(pokemon))


def has_energy_type(pokemon: Pokemon | None, energy_type: EnergyType) -> bool:
    return int(energy_type) in attached_energy_types(pokemon)


def has_fire_energy(pokemon: Pokemon | None) -> bool:
    return has_energy_card(pokemon, C.BASIC_FIRE_ENERGY) or has_energy_type(pokemon, EnergyType.FIRE)


def has_team_rocket_energy(pokemon: Pokemon | None) -> bool:
    return has_energy_card(pokemon, C.TEAM_ROCKET_ENERGY) or has_energy_type(pokemon, EnergyType.TEAM_ROCKET)


def is_energy_card(card: Card | Pokemon | None) -> bool:
    data = card_data(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


def is_pokemon(card: Card | Pokemon | None) -> bool:
    data = card_data(card)
    return bool(data and data.cardType == CardType.POKEMON)


def is_team_rocket_pokemon(card: Card | Pokemon | None) -> bool:
    return card_id(card) in TEAM_ROCKET_POKEMON


def damage_on(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return max(0, int(getattr(pokemon, "maxHp", 0) or 0) - int(getattr(pokemon, "hp", 0) or 0))


class MoltresPolicy:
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
        self.hand_energy_count = 0
        self.hand_fire_count = 0
        self.hand_team_rocket_energy_count = 0
        self.can_attack = False
        self.can_use_evil = False
        self.can_use_flame_screen = False
        self.can_retreat_or_switch = False

        self._count_cards()
        self._scan_main_options()

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        if self._is_evil_discard_context():
            return self._choose_evil_discards()

        scores = [self._score_option(option) for option in self.select.option]
        ranked = [i for i, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        self._remember_evil_attack(ranked)
        return ranked[: self.select.maxCount]

    def _count_cards(self) -> None:
        for _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in self.me.hand or []:
            self.hand_counts[card.id] += 1
            if is_energy_card(card):
                self.hand_energy_count += 1
            if card.id == C.BASIC_FIRE_ENERGY:
                self.hand_fire_count += 1
            elif card.id == C.TEAM_ROCKET_ENERGY:
                self.hand_team_rocket_energy_count += 1
        for card in self.me.discard:
            self.discard_counts[card.id] += 1

    def _scan_main_options(self) -> None:
        if self.context != SelectContext.MAIN:
            return
        for option in self.select.option:
            if option.type == OptionType.ATTACK:
                self.can_attack = True
                self.can_use_evil = self.can_use_evil or option.attackId == ATTACK_MOLTRES_EVIL_INCINERATION
                self.can_use_flame_screen = self.can_use_flame_screen or option.attackId == ATTACK_MOLTRES_FLAME_SCREEN
            elif option.type == OptionType.RETREAT:
                self.can_retreat_or_switch = True
            elif option.type == OptionType.PLAY:
                card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
                if card and card.id in (C.SWITCH, C.PRIME_CATCHER, C.TEAM_ROCKET_GIOVANNI):
                    self.can_retreat_or_switch = True

    def _my_board(self) -> list[Pokemon | None]:
        return list(self.me.active or []) + list(self.me.bench or [])

    def _opponent_board(self) -> list[Pokemon | None]:
        return list(self.opponent.active or []) + list(self.opponent.bench or [])

    def _active(self) -> Pokemon | None:
        return self.me.active[0] if self.me.active else None

    def _opponent_active(self) -> Pokemon | None:
        return self.opponent.active[0] if self.opponent.active else None

    def _bench_count(self) -> int:
        return len([p for p in self.me.bench if p is not None])

    def _team_rocket_count(self) -> int:
        return sum(1 for pokemon in self._my_board() if pokemon is not None and pokemon.id in TEAM_ROCKET_POKEMON)

    def _ready_moltres_score(self, pokemon: Pokemon | None) -> float:
        if pokemon is None or pokemon.id != C.TEAM_ROCKET_MOLTRES_EX:
            return 0.0
        score = 100.0
        if has_fire_energy(pokemon):
            score += 300
        if has_team_rocket_energy(pokemon):
            score += 350
        score += min(4, energy_count(pokemon)) * 90
        if energy_count(pokemon) >= 4 and has_fire_energy(pokemon) and has_team_rocket_energy(pokemon):
            score += 700
        elif energy_count(pokemon) >= 3 and has_fire_energy(pokemon):
            score += 350
        score += max(0, getattr(pokemon, "hp", 0)) / 8
        return score

    def _best_ready_moltres(self) -> Pokemon | None:
        candidates = [pokemon for pokemon in self._my_board() if pokemon is not None and pokemon.id == C.TEAM_ROCKET_MOLTRES_EX]
        if not candidates:
            return None
        return max(candidates, key=self._ready_moltres_score)

    def _has_bench_ready_moltres(self) -> bool:
        return any(self._ready_moltres_score(pokemon) >= 900 for pokemon in self.me.bench)

    def _total_team_rocket_energy_visible(self) -> int:
        total = self.hand_counts[C.TEAM_ROCKET_ENERGY] + self.discard_counts[C.TEAM_ROCKET_ENERGY]
        for pokemon in self._my_board():
            if pokemon is not None and has_team_rocket_energy(pokemon):
                total += 1
        return total

    def _opponent_active_value(self) -> float:
        active = self._opponent_active()
        if active is None:
            return 0
        if not self.opponent.bench:
            return 1400
        return self._target_value(active, active=True)

    def _target_value(self, pokemon: Pokemon | None, active: bool = False) -> float:
        if pokemon is None:
            return 0
        data = card_data(pokemon)
        score = 100.0
        score += min(350, max(0, getattr(pokemon, "hp", 0)) * 1.2)
        score += energy_count(pokemon) * 130
        score += damage_on(pokemon) * -0.25
        if data:
            if data.megaEx:
                score += 550
            elif data.ex:
                score += 380
            if data.stage2:
                score += 320
            elif data.stage1:
                score += 180
            if data.hp >= 220:
                score += 130
        if active:
            score += 150
        return score

    def _is_evil_discard_context(self) -> bool:
        if self.state.turn != _LAST_EVIL["turn"]:
            return False
        return self.context in (
            SelectContext.DISCARD,
            SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
            SelectContext.DISCARD_ENERGY_CARD,
            SelectContext.DISCARD_ENERGY,
        )

    def _choose_evil_discards(self) -> list[int]:
        scores = []
        for option in self.select.option:
            score = 0.0
            card = self._attached_card_from_option(option)
            if card is not None and card.id == C.TEAM_ROCKET_ENERGY:
                score += 5000
            elif option.type == OptionType.ENERGY:
                pokemon = self._attached_pokemon_from_option(option)
                if pokemon is not None:
                    energies = attached_energy_types(pokemon)
                    idx = option.energyIndex if option.energyIndex is not None else -1
                    if 0 <= idx < len(energies) and energies[idx] == int(EnergyType.TEAM_ROCKET):
                        score += 4500
            if card is not None and card.id == C.BASIC_FIRE_ENERGY:
                score += 200
            scores.append(score)
        ranked = [i for i, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        return ranked[: self.select.maxCount]

    def _remember_evil_attack(self, ranked: list[int]) -> None:
        if self.context != SelectContext.MAIN or not ranked:
            return
        option = self.select.option[ranked[0]]
        if option.type == OptionType.ATTACK and option.attackId == ATTACK_MOLTRES_EVIL_INCINERATION:
            active = self._active()
            _LAST_EVIL["turn"] = self.state.turn
            _LAST_EVIL["serial"] = getattr(active, "serial", -1)

    def _score_option(self, option) -> float:
        if option.type == OptionType.NUMBER:
            return float(option.number or 0)
        if option.type == OptionType.YES:
            return 100 if self.context == SelectContext.IS_FIRST else 25
        if option.type == OptionType.NO:
            return 100 if self.context == SelectContext.MULLIGAN else 5
        if option.type == OptionType.CARD:
            return self._score_card_option(option)
        if option.type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
            return self._score_energy_option(option)
        if option.type == OptionType.PLAY:
            return self._score_play_option(option)
        if option.type == OptionType.ATTACH:
            return self._score_attach_option(option)
        if option.type == OptionType.EVOLVE:
            return self._score_evolve_option(option)
        if option.type == OptionType.ABILITY:
            return 650
        if option.type == OptionType.RETREAT:
            return 780 if self._has_bench_ready_moltres() else 45
        if option.type == OptionType.ATTACK:
            return self._score_attack_option(option)
        if option.type == OptionType.END:
            return 10
        return 1

    def _score_card_option(self, option) -> float:
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        if card is None:
            return 1
        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if owner == self.my_index:
                return self._to_active_score(card)
            return self._target_value(card, active=True)
        if self.context == SelectContext.SETUP_ACTIVE_POKEMON:
            return self._setup_active_score(card)
        if self.context in (SelectContext.SETUP_BENCH_POKEMON, SelectContext.TO_BENCH, SelectContext.TO_FIELD):
            return self._bench_score(card)
        if self.context == SelectContext.TO_HAND:
            return self._to_hand_score(card)
        if self.context in (SelectContext.EVOLVES_TO, SelectContext.EVOLVE):
            return self._evolution_card_score(card)
        if self.context == SelectContext.ATTACH_FROM and isinstance(card, Pokemon):
            return self._attach_target_score(card, None)
        if self.context in (SelectContext.HEAL, SelectContext.REMOVE_DAMAGE_COUNTER):
            return damage_on(card) + self._attacker_base_score(card)
        if self.context in (SelectContext.DAMAGE, SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY):
            return self._target_value(card, active=owner != self.my_index)
        if self.context in (SelectContext.DISCARD, SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
            return self._discard_score(card)
        if self.context in (SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
            return self._to_deck_score(card)
        if self.context in (SelectContext.TO_PRIZE, SelectContext.NOT_MOVE, SelectContext.LOOK, SelectContext.EFFECT_TARGET):
            return self._to_hand_score(card)
        return self._generic_card_score(card)

    def _score_energy_option(self, option) -> float:
        card = self._attached_card_from_option(option)
        pokemon = self._attached_pokemon_from_option(option)
        if self.context in (SelectContext.DISCARD_ENERGY_CARD, SelectContext.DISCARD_ENERGY):
            if card and card.id == C.TEAM_ROCKET_ENERGY:
                return 40
            if pokemon and pokemon.id == C.TEAM_ROCKET_MOLTRES_EX:
                return 80 if card and card.id == C.BASIC_FIRE_ENERGY else 100
            return 450
        if self.context in (SelectContext.TO_HAND_ENERGY, SelectContext.TO_DECK_ENERGY):
            if card and card.id == C.TEAM_ROCKET_ENERGY:
                return 900
            if card and card.id == C.BASIC_FIRE_ENERGY:
                return 650
            return 350
        if self.context in (SelectContext.SWITCH_ENERGY_CARD, SelectContext.SWITCH_ENERGY):
            return 700 if pokemon and pokemon.id != C.TEAM_ROCKET_MOLTRES_EX else 100
        return 100

    def _score_play_option(self, option) -> float:
        card = get_card(self.obs, AreaType.HAND, option.index, self.my_index)
        if card is None:
            return 1
        cid = card.id
        data = card_data(card)
        if data and data.cardType == CardType.POKEMON:
            return self._play_pokemon_score(card)
        if cid in SUPPORTERS:
            return self._play_supporter_score(cid)
        if cid in (C.TEAM_ROCKET_GREAT_BALL, C.TEAM_ROCKET_TRANSCEIVER):
            return 980 if self.state.turn <= 4 or self.field_counts[C.TEAM_ROCKET_MOLTRES_EX] < 2 else 620
        if cid == C.NIGHT_STRETCHER:
            return 760 if self._discard_has_recovery_target() else 80
        if cid == C.ENERGY_RETRIEVAL:
            return 710 if self.discard_counts[C.BASIC_FIRE_ENERGY] >= 1 and self.hand_fire_count <= 1 else 60
        if cid == C.SWITCH:
            return 820 if self._has_bench_ready_moltres() else 80
        if cid == C.POWERGLASS:
            active = self._active()
            if active and active.id == C.TEAM_ROCKET_MOLTRES_EX and not active.tools:
                return 860 if self.discard_counts[C.BASIC_FIRE_ENERGY] else 520
            return 120
        if cid == C.SURVIVAL_BRACE:
            active = self._active()
            return 780 if active and active.id == C.TEAM_ROCKET_MOLTRES_EX and not active.tools else 160
        if cid == C.TEAM_ROCKET_FACTORY:
            return 740 if not self.state.stadium else 160
        return 100

    def _score_attach_option(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        target = self._target_from_attach_option(option)
        if card is None or target is None:
            return 1
        return self._attach_target_score(target, card)

    def _score_evolve_option(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        target = self._target_from_evolve_option(option)
        if card is None:
            return 1
        if card.id == C.TEAM_ROCKET_HOUNDOOM and target and target.id == C.TEAM_ROCKET_HOUNDOUR:
            return 620
        return self._evolution_card_score(card)

    def _score_attack_option(self, option) -> float:
        active = self._active()
        active_id = card_id(active)
        if option.attackId == ATTACK_MOLTRES_EVIL_INCINERATION:
            value = self._opponent_active_value()
            scarce = self._total_team_rocket_energy_visible() <= 1 and not self._has_another_moltres_line()
            if value < 650 and scarce:
                return 980
            if value < 500:
                return 1030
            return 1500 + value
        if option.attackId == ATTACK_MOLTRES_FLAME_SCREEN:
            return 1260 if active_id == C.TEAM_ROCKET_MOLTRES_EX else 900
        if option.attackId == ATTACK_MURKROW_DECEIT:
            return 1180 if self.state.turn <= 6 else 620
        if option.attackId == ATTACK_MAREEP_PROCUREMENT:
            return 1160 if self.state.turn <= 6 else 590
        if option.attackId == ATTACK_KANGASKHAN_WICKED_IMPACT:
            return 1320 if self.state.supporterPlayed else 820
        if option.attackId == ATTACK_MEWTWO_ERASURE_BALL:
            return 1220 if self._team_rocket_count() >= 4 else 200
        if option.attackId == ATTACK_HOUNDOOM_CRUEL_COAL:
            return 930
        if option.attackId == ATTACK_HOUNDOOM_SCORCHING_FIRE:
            return 960
        if option.attackId in (ATTACK_ARTICUNO_DARK_FROST, ATTACK_ZAPDOS_WICKED_THUNDER):
            return 850
        if option.attackId == ATTACK_ZAPDOS_JAMMING_WING:
            return 760
        if option.attackId == ATTACK_WOBBUFFET_ROCKET_MIRROR:
            return 900 if any(p and p.id == C.TEAM_ROCKET_MOLTRES_EX and damage_on(p) >= 80 for p in self.me.bench) else 450
        return 500

    def _play_pokemon_score(self, card: Card | Pokemon) -> float:
        if self._bench_count() >= getattr(self.me, "benchMax", 5):
            return 1
        cid = card.id
        if cid == C.TEAM_ROCKET_MOLTRES_EX:
            return 1250 if self.field_counts[cid] < 2 else 520
        if cid == C.TEAM_ROCKET_MURKROW:
            return 940 if self.field_counts[cid] < 1 else 360
        if cid == C.TEAM_ROCKET_MAREEP:
            return 900 if self.field_counts[cid] < 1 else 330
        if cid == C.TEAM_ROCKET_HOUNDOUR:
            return 600 if self.field_counts[cid] < 1 else 180
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 680 if self.field_counts[cid] < 1 else 220
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 620 if self.field_counts[cid] < 1 else 140
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 580 if self._team_rocket_count() >= 3 and self.field_counts[cid] < 1 else 120
        if cid in TEAM_ROCKET_POKEMON:
            return 350
        return 30

    def _play_supporter_score(self, cid: int) -> float:
        if self.state.supporterPlayed:
            return 0
        if cid == C.TEAM_ROCKET_PROTON:
            if self.state.turn <= 2:
                return 1320
            return 1080 if self.field_counts[C.TEAM_ROCKET_MOLTRES_EX] < 2 or self._team_rocket_count() < 4 else 520
        if cid == C.TEAM_ROCKET_ARIANA:
            hand_count = len(self.me.hand or [])
            if self._all_pokemon_team_rocket():
                return 1200 if hand_count <= 6 else 540
            return 760 if hand_count <= 4 else 260
        if cid == C.COLRESS_TENACITY:
            need_energy = self.hand_team_rocket_energy_count == 0 and not any(
                p is not None and has_team_rocket_energy(p) for p in self._my_board()
            )
            return 1190 if need_energy else 820
        if cid == C.CRISPIN:
            best = self._best_ready_moltres()
            needs_fire = best is None or not has_fire_energy(best)
            return 1130 if needs_fire or self.hand_fire_count == 0 else 720
        if cid == C.TEAM_ROCKET_GIOVANNI:
            if self._has_bench_ready_moltres() or self._opponent_active_value() >= 800:
                return 1120
            return 430
        if cid == C.TEAM_ROCKET_PETREL:
            return 880
        if cid == C.FIREBREATHER:
            return 860 if self.hand_fire_count <= 1 else 240
        if cid == C.TEAM_ROCKET_ARCHER:
            return 580
        return 250

    def _setup_active_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.TEAM_ROCKET_MURKROW:
            return 1000
        if cid == C.TEAM_ROCKET_MAREEP:
            return 960
        if cid == C.TEAM_ROCKET_MOLTRES_EX:
            return 900
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 720
        if cid == C.TEAM_ROCKET_HOUNDOUR:
            return 650
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 600
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 540
        return self._generic_card_score(card)

    def _bench_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if not is_pokemon(card):
            return self._to_hand_score(card)
        if cid == C.TEAM_ROCKET_MOLTRES_EX:
            return 1300 if self.field_counts[cid] < 2 else 480
        if cid == C.TEAM_ROCKET_MURKROW:
            return 940 if self.field_counts[cid] < 1 else 280
        if cid == C.TEAM_ROCKET_MAREEP:
            return 900 if self.field_counts[cid] < 1 else 260
        if cid == C.TEAM_ROCKET_HOUNDOUR:
            return 600 if self.field_counts[cid] < 1 else 160
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 560 if self.field_counts[cid] < 1 else 150
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 520 if self.field_counts[cid] < 1 else 120
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 500 if self.field_counts[cid] < 1 else 90
        if cid in TEAM_ROCKET_POKEMON:
            return 330
        return 10

    def _to_active_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if isinstance(card, Pokemon):
            if cid == C.TEAM_ROCKET_MOLTRES_EX:
                return 900 + self._ready_moltres_score(card)
            if cid == C.TEAM_ROCKET_KANGASKHAN_EX and energy_count(card) >= 3:
                return 1030
            if cid == C.TEAM_ROCKET_MEWTWO_EX and energy_count(card) >= 3 and self._team_rocket_count() >= 4:
                return 990
            if cid in (C.TEAM_ROCKET_MURKROW, C.TEAM_ROCKET_MAREEP) and self.state.turn <= 4:
                return 760
        return self._attacker_base_score(card)

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.TEAM_ROCKET_ENERGY:
            return 1600
        if cid == C.BASIC_FIRE_ENERGY:
            return 1320 if self.hand_fire_count == 0 else 820
        if cid == C.TEAM_ROCKET_MOLTRES_EX:
            return 1300 if self.field_counts[cid] < 2 else 600
        if cid == C.TEAM_ROCKET_PROTON:
            return 1220 if self._team_rocket_count() < 4 else 620
        if cid == C.COLRESS_TENACITY:
            return 1180
        if cid == C.TEAM_ROCKET_ARIANA:
            return 1120 if len(self.me.hand or []) <= 6 else 680
        if cid == C.CRISPIN:
            return 1080
        if cid == C.TEAM_ROCKET_GIOVANNI:
            return 1030 if self._has_bench_ready_moltres() or self._opponent_active_value() >= 800 else 610
        if cid == C.TEAM_ROCKET_TRANSCEIVER:
            return 990
        if cid == C.TEAM_ROCKET_GREAT_BALL:
            return 960
        if cid == C.TEAM_ROCKET_PETREL:
            return 900
        if cid == C.FIREBREATHER:
            return 840 if self.hand_fire_count <= 1 else 420
        if cid == C.TEAM_ROCKET_FACTORY:
            return 780
        if cid == C.SURVIVAL_BRACE:
            return 740
        if cid == C.POWERGLASS:
            return 720 if self.discard_counts[C.BASIC_FIRE_ENERGY] else 360
        if cid == C.NIGHT_STRETCHER:
            return 690 if self._discard_has_recovery_target() else 380
        if cid == C.ENERGY_RETRIEVAL:
            return 660 if self.discard_counts[C.BASIC_FIRE_ENERGY] else 300
        if cid == C.SWITCH:
            return 620
        if cid == C.BASIC_PSYCHIC_ENERGY:
            return 420
        if cid in TEAM_ROCKET_POKEMON:
            return self._bench_score(card)
        if cid in SEARCH_TRAINERS:
            return 600
        if is_energy_card(card):
            return 350
        return 100

    def _discard_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.BASIC_PSYCHIC_ENERGY:
            return 820
        if cid == C.BASIC_FIRE_ENERGY and self.hand_fire_count + self.discard_counts[C.BASIC_FIRE_ENERGY] >= 2:
            return 560
        if cid == C.TEAM_ROCKET_FACTORY and self.state.stadium:
            return 520
        if cid == C.TEAM_ROCKET_PROTON and self._team_rocket_count() >= 4:
            return 500
        if cid == C.TEAM_ROCKET_GREAT_BALL and self.hand_counts[cid] > 1:
            return 480
        if cid == C.TEAM_ROCKET_TRANSCEIVER and self.hand_counts[cid] > 1:
            return 460
        if cid == C.TEAM_ROCKET_ENERGY:
            return 5
        if cid == C.TEAM_ROCKET_MOLTRES_EX:
            return 10
        if cid in POKEMON_RECOVERY_IDS and self.field_counts[cid] == 0:
            return 40
        if cid in SUPPORTERS and self.hand_counts[cid] > 1:
            return 430
        if cid in TEAM_ROCKET_POKEMON:
            return 120
        if is_energy_card(card):
            return 250
        return 300

    def _to_deck_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid in (C.TEAM_ROCKET_ENERGY, C.TEAM_ROCKET_MOLTRES_EX, C.BASIC_FIRE_ENERGY):
            return 850
        if cid in TEAM_ROCKET_POKEMON:
            return 600
        return 200

    def _generic_card_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.TEAM_ROCKET_MOLTRES_EX:
            return 900
        if cid == C.TEAM_ROCKET_ENERGY:
            return 880
        if cid == C.BASIC_FIRE_ENERGY:
            return 720
        if cid in TEAM_ROCKET_POKEMON:
            return 500
        if cid in SEARCH_TRAINERS:
            return 460
        return 100

    def _evolution_card_score(self, card: Card | Pokemon) -> float:
        return 650 if card.id == C.TEAM_ROCKET_HOUNDOOM else self._generic_card_score(card)

    def _attacker_base_score(self, card: Card | Pokemon | None) -> float:
        if card is None:
            return 0
        cid = card.id
        if cid == C.TEAM_ROCKET_MOLTRES_EX:
            return 900
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 680
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 640
        if cid == C.TEAM_ROCKET_HOUNDOOM:
            return 550
        if cid in (C.TEAM_ROCKET_MURKROW, C.TEAM_ROCKET_MAREEP):
            return 420
        return 120

    def _attach_target_score(self, target: Pokemon, energy: Card | Pokemon | None) -> float:
        eid = card_id(energy)
        if target.id == C.TEAM_ROCKET_MOLTRES_EX:
            score = 900 + self._ready_moltres_score(target)
            if eid == C.BASIC_FIRE_ENERGY:
                score += 700 if not has_fire_energy(target) else 240
            elif eid == C.TEAM_ROCKET_ENERGY:
                score += 640 if not has_team_rocket_energy(target) else 180
                if has_fire_energy(target):
                    score += 180
            elif eid == C.BASIC_PSYCHIC_ENERGY:
                score += 260 if energy_count(target) < 4 else 40
            elif eid == 0:
                score += 420
            return score
        if target.id == C.TEAM_ROCKET_MEWTWO_EX:
            if eid in (C.TEAM_ROCKET_ENERGY, C.BASIC_PSYCHIC_ENERGY):
                return 760 + energy_count(target) * 100
            return 360
        if target.id == C.TEAM_ROCKET_KANGASKHAN_EX:
            if eid == C.TEAM_ROCKET_ENERGY:
                return 600
            return 450 + energy_count(target) * 80
        if target.id == C.TEAM_ROCKET_HOUNDOOM:
            return 520 if eid == C.BASIC_FIRE_ENERGY else 260
        if target.id in (C.TEAM_ROCKET_MURKROW, C.TEAM_ROCKET_MAREEP) and self.state.turn <= 3:
            return 500 if eid == C.TEAM_ROCKET_ENERGY else 360
        return 120

    def _target_from_attach_option(self, option) -> Pokemon | None:
        return get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)

    def _target_from_evolve_option(self, option) -> Pokemon | None:
        return get_card(self.obs, option.inPlayArea, option.inPlayIndex, self.my_index)

    def _attached_pokemon_from_option(self, option) -> Pokemon | None:
        owner = self.my_index if option.playerIndex is None else option.playerIndex
        card = get_card(self.obs, option.area, option.index, owner)
        return card if isinstance(card, Pokemon) else None

    def _attached_card_from_option(self, option) -> Card | None:
        pokemon = self._attached_pokemon_from_option(option)
        if pokemon is None:
            return None
        if option.type == OptionType.ENERGY_CARD and option.energyIndex is not None:
            cards = attached_energy_cards(pokemon)
            if 0 <= option.energyIndex < len(cards):
                return cards[option.energyIndex]
        if option.type == OptionType.TOOL_CARD and option.toolIndex is not None:
            tools = getattr(pokemon, "tools", []) or []
            if 0 <= option.toolIndex < len(tools):
                return tools[option.toolIndex]
        return None

    def _discard_has_recovery_target(self) -> bool:
        return any(self.discard_counts[cid] > 0 for cid in POKEMON_RECOVERY_IDS)

    def _all_pokemon_team_rocket(self) -> bool:
        board = [pokemon for pokemon in self._my_board() if pokemon is not None]
        return bool(board) and all(pokemon.id in TEAM_ROCKET_POKEMON for pokemon in board)

    def _has_another_moltres_line(self) -> bool:
        active = self._active()
        for pokemon in self._my_board():
            if pokemon is not None and pokemon is not active and pokemon.id == C.TEAM_ROCKET_MOLTRES_EX:
                return True
        return self.hand_counts[C.TEAM_ROCKET_MOLTRES_EX] > 0 or self.discard_counts[C.TEAM_ROCKET_MOLTRES_EX] > 0


def _fallback_selection(obs_dict) -> list[int]:
    sel = obs_dict.get("select") if isinstance(obs_dict, dict) else None
    if not sel:
        return list(my_deck)
    options = sel.get("option") or []
    n = len(options)
    if n == 0:
        return []
    max_count = int(sel.get("maxCount") or 0)
    if max_count <= 0:
        return []
    type_order = {
        int(OptionType.ATTACK): 100,
        int(OptionType.PLAY): 90,
        int(OptionType.ATTACH): 80,
        int(OptionType.EVOLVE): 70,
        int(OptionType.ABILITY): 60,
        int(OptionType.CARD): 50,
        int(OptionType.ENERGY_CARD): 45,
        int(OptionType.ENERGY): 45,
        int(OptionType.YES): 40,
        int(OptionType.NUMBER): 35,
        int(OptionType.RETREAT): 25,
        int(OptionType.NO): 15,
        int(OptionType.END): 1,
    }
    ranked = sorted(
        range(n),
        key=lambda i: (
            type_order.get(int(options[i].get("type", -1)) if isinstance(options[i], dict) else -1, 0),
            options[i].get("number", 0) if isinstance(options[i], dict) and options[i].get("number") is not None else 0,
            -i,
        ),
        reverse=True,
    )
    return ranked[:max_count]


def _normalize_selection(selection, obs_dict) -> list[int]:
    sel = obs_dict.get("select") if isinstance(obs_dict, dict) else None
    if not sel:
        return list(my_deck)
    options = sel.get("option") or []
    n = len(options)
    max_count = min(int(sel.get("maxCount") or 0), n)
    min_count = min(int(sel.get("minCount") or 0), max_count)
    if max_count <= 0 or n == 0:
        return []
    out: list[int] = []
    for idx in selection or []:
        if isinstance(idx, int) and 0 <= idx < n and idx not in out:
            out.append(idx)
        if len(out) >= max_count:
            break
    if len(out) < min_count:
        for idx in range(n):
            if idx not in out:
                out.append(idx)
            if len(out) >= min_count:
                break
    return out[:max_count]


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
        selection = MoltresPolicy(obs).choose()
    except Exception:
        _DIAG["fallback"] += 1
        return _normalize_selection(_fallback_selection(obs_dict), obs_dict)
    normalized = _normalize_selection(selection, obs_dict)
    if len(normalized) < min(int(obs_dict.get("select", {}).get("minCount") or 0), len(obs_dict.get("select", {}).get("option") or [])):
        _DIAG["fallback"] += 1
        return _normalize_selection(_fallback_selection(obs_dict), obs_dict)
    return normalized
