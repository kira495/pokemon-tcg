# Extracted from naoto714__en-team-rocket-s-kangaskhan-ex-220-pressure.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
# [IPython cell magic] %%writefile deck.csv
24
24
24
24
473
473
473
474
475
475
463
414
15
15
15
15
7
7
7
7
7
7
7
7
7
1079
1079
1097
1121
1121
1121
1121
1123
1132
1132
1134
1134
1134
1134
1155
1163
1257
1257
1216
1216
1216
1216
1217
1218
1218
1218
1218
1219
1219
1219
1219
1220
1220
1220
1220

# %% [notebook cell 4]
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
    BASIC_PSYCHIC_ENERGY = 5
    BASIC_DARK_ENERGY = 7
    TEAM_ROCKET_ENERGY = 15

    TEAM_ROCKET_KANGASKHAN_EX = 24
    TEAM_ROCKET_ARTICUNO = 414
    TEAM_ROCKET_MEWTWO_EX = 431
    TEAM_ROCKET_MAREEP = 426
    TEAM_ROCKET_MURKROW = 463
    TEAM_ROCKET_PORYGON = 473
    TEAM_ROCKET_PORYGON2 = 474
    TEAM_ROCKET_PORYGON_Z = 475
    TEAM_ROCKET_HONCHKROW = 891

    RARE_CANDY = 1079
    BUDDY_BUDDY_POFFIN = 1086
    NIGHT_STRETCHER = 1097
    ULTRA_BALL = 1121
    SWITCH = 1123
    TEAM_ROCKET_GREAT_BALL = 1132
    TEAM_ROCKET_TRANSCEIVER = 1134
    SURVIVAL_BRACE = 1155
    POWERGLASS = 1163
    COLRESS_TENACITY = 1194

    TEAM_ROCKET_ARIANA = 1216
    TEAM_ROCKET_ARCHER = 1217
    TEAM_ROCKET_GIOVANNI = 1218
    TEAM_ROCKET_PETREL = 1219
    TEAM_ROCKET_PROTON = 1220

    GRAND_TREE = 1249
    TEAM_ROCKET_FACTORY = 1257


ATTACK_KANGASKHAN_COMET_PUNCH = 6
ATTACK_KANGASKHAN_WICKED_IMPACT = 7
ATTACK_ARTICUNO_DARK_FROST = 583
ATTACK_MEWTWO_ERASURE_BALL = 608
ATTACK_MAREEP_PROCUREMENT = 601
ATTACK_MURKROW_DECEIT = 652
ATTACK_MURKROW_TORMENT = 653
ATTACK_PORYGON_HACKING = 669
ATTACK_PORYGON2_R_COMMAND = 670
ATTACK_PORYGON_Z_R_COMMAND = 671
ATTACK_HONCHKROW_ROCKET_FEATHERS = 1285
ATTACK_HONCHKROW_HAMMER_IN = 1286

TEAM_ROCKET_POKEMON = {
    C.TEAM_ROCKET_KANGASKHAN_EX,
    C.TEAM_ROCKET_ARTICUNO,
    C.TEAM_ROCKET_MEWTWO_EX,
    C.TEAM_ROCKET_MAREEP,
    C.TEAM_ROCKET_MURKROW,
    C.TEAM_ROCKET_PORYGON,
    C.TEAM_ROCKET_PORYGON2,
    C.TEAM_ROCKET_PORYGON_Z,
    C.TEAM_ROCKET_HONCHKROW,
}

TEAM_ROCKET_SUPPORTERS = {
    C.TEAM_ROCKET_ARIANA,
    C.TEAM_ROCKET_ARCHER,
    C.TEAM_ROCKET_GIOVANNI,
    C.TEAM_ROCKET_PETREL,
    C.TEAM_ROCKET_PROTON,
}

SUPPORTERS = TEAM_ROCKET_SUPPORTERS | {C.COLRESS_TENACITY}

POKEMON_RECOVERY_IDS = {
    C.TEAM_ROCKET_KANGASKHAN_EX,
    C.TEAM_ROCKET_ARTICUNO,
    C.TEAM_ROCKET_MEWTWO_EX,
    C.TEAM_ROCKET_PORYGON,
    C.TEAM_ROCKET_PORYGON2,
    C.TEAM_ROCKET_PORYGON_Z,
    C.TEAM_ROCKET_MURKROW,
    C.TEAM_ROCKET_HONCHKROW,
}

SEARCH_TRAINERS = {
    C.RARE_CANDY,
    C.BUDDY_BUDDY_POFFIN,
    C.ULTRA_BALL,
    C.TEAM_ROCKET_GREAT_BALL,
    C.TEAM_ROCKET_TRANSCEIVER,
    C.TEAM_ROCKET_PETREL,
    C.TEAM_ROCKET_PROTON,
    C.TEAM_ROCKET_ARIANA,
    C.TEAM_ROCKET_GIOVANNI,
    C.SURVIVAL_BRACE,
    C.POWERGLASS,
    C.COLRESS_TENACITY,
    C.GRAND_TREE,
    C.TEAM_ROCKET_FACTORY,
}

DECK_PATH = "deck.csv"
if not os.path.exists(DECK_PATH):
    DECK_PATH = "/kaggle_simulations/agent/deck.csv"
with open(DECK_PATH, "r", encoding="utf-8") as f:
    my_deck = [int(line) for line in f.read().splitlines() if line.strip()]

all_card = all_card_data()
card_table = {card.cardId: card for card in all_card}

_DIAG = {"calls": 0, "fallback": 0}
_LAST_ROCKET_FEATHERS = {"turn": -1}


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


def has_team_rocket_energy(pokemon: Pokemon | None) -> bool:
    return has_energy_card(pokemon, C.TEAM_ROCKET_ENERGY) or int(EnergyType.TEAM_ROCKET) in attached_energy_types(pokemon)


def is_energy_card(card: Card | Pokemon | None) -> bool:
    data = card_data(card)
    return bool(data and data.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY))


def is_pokemon(card: Card | Pokemon | None) -> bool:
    data = card_data(card)
    return bool(data and data.cardType == CardType.POKEMON)


def damage_on(pokemon: Pokemon | None) -> int:
    if pokemon is None:
        return 0
    return max(0, int(getattr(pokemon, "maxHp", 0) or 0) - int(getattr(pokemon, "hp", 0) or 0))


class PorygonZPolicy:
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
        self.hand_team_rocket_supporters = 0
        self.discard_team_rocket_supporters = 0
        self.hand_energy_count = 0
        self.hand_team_rocket_energy_count = 0
        self.deck_count = int(getattr(self.me, "deckCount", 0) or 0)

        self._count_cards()

    def choose(self) -> list[int]:
        if not self.select.option or self.select.maxCount == 0:
            return []
        if self._is_rocket_feathers_discard_context():
            return self._choose_rocket_feathers_discards()
        scores = [self._score_option(option) for option in self.select.option]
        ranked = [i for i, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        self._remember_rocket_feathers(ranked)
        return ranked[: self.select.maxCount]

    def _count_cards(self) -> None:
        for _, pokemon in field_pokemon(self.me):
            self.field_counts[pokemon.id] += 1
        for card in self.me.hand or []:
            self.hand_counts[card.id] += 1
            if card.id in TEAM_ROCKET_SUPPORTERS:
                self.hand_team_rocket_supporters += 1
            if is_energy_card(card):
                self.hand_energy_count += 1
            if card.id == C.TEAM_ROCKET_ENERGY:
                self.hand_team_rocket_energy_count += 1
        for card in self.me.discard:
            self.discard_counts[card.id] += 1
            if card.id in TEAM_ROCKET_SUPPORTERS:
                self.discard_team_rocket_supporters += 1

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

    def _r_command_damage(self) -> int:
        return 20 * self.discard_team_rocket_supporters

    def _active_kangaskhan_ready(self) -> bool:
        active = self._active()
        return bool(active and active.id == C.TEAM_ROCKET_KANGASKHAN_EX and energy_count(active) >= 3)

    def _kangaskhan_ready_count(self) -> int:
        return sum(
            1
            for pokemon in self._my_board()
            if pokemon is not None and pokemon.id == C.TEAM_ROCKET_KANGASKHAN_EX and energy_count(pokemon) >= 3
        )

    def _has_ready_kangaskhan(self) -> bool:
        return self._kangaskhan_ready_count() > 0

    def _mewtwo_ready(self, pokemon: Pokemon | None) -> bool:
        return bool(
            pokemon
            and pokemon.id == C.TEAM_ROCKET_MEWTWO_EX
            and energy_count(pokemon) >= 3
            and self._team_rocket_count() >= 4
        )

    def _ready_porygon_score(self, pokemon: Pokemon | None) -> float:
        if pokemon is None:
            return 0
        if pokemon.id == C.TEAM_ROCKET_PORYGON_Z:
            score = 1000 + self._r_command_damage() * 6
        elif pokemon.id == C.TEAM_ROCKET_PORYGON2:
            score = 520 + self._r_command_damage() * 3
        elif pokemon.id == C.TEAM_ROCKET_PORYGON:
            score = 320
        else:
            return 0
        score += min(3, energy_count(pokemon)) * 140
        if has_team_rocket_energy(pokemon):
            score += 280
        score += max(0, getattr(pokemon, "hp", 0)) / 8
        return score

    def _best_ready_porygon(self) -> Pokemon | None:
        candidates = [
            pokemon
            for pokemon in self._my_board()
            if pokemon is not None and pokemon.id in (C.TEAM_ROCKET_PORYGON_Z, C.TEAM_ROCKET_PORYGON2)
        ]
        if not candidates:
            return None
        return max(candidates, key=self._ready_porygon_score)

    def _has_bench_ready_attacker(self) -> bool:
        for pokemon in self.me.bench or []:
            if pokemon is None:
                continue
            if pokemon.id == C.TEAM_ROCKET_PORYGON_Z and energy_count(pokemon) >= 2:
                return True
            if pokemon.id == C.TEAM_ROCKET_HONCHKROW and energy_count(pokemon) >= 2:
                return True
            if pokemon.id == C.TEAM_ROCKET_KANGASKHAN_EX and energy_count(pokemon) >= 2:
                return True
            if self._mewtwo_ready(pokemon):
                return True
        return False

    def _target_value(self, pokemon: Pokemon | None, active: bool = False) -> float:
        if pokemon is None:
            return 0
        data = card_data(pokemon)
        score = 100.0
        hp = max(0, getattr(pokemon, "hp", 0) or 0)
        score += min(360, hp * 1.25)
        score += energy_count(pokemon) * 110
        score -= damage_on(pokemon) * 0.2
        if data:
            if data.megaEx:
                score += 520
            elif data.ex:
                score += 360
            if data.stage2:
                score += 280
            elif data.stage1:
                score += 150
            if data.hp <= 90:
                score += 160
        if active:
            score += 140
        return score

    def _opponent_active_value(self) -> float:
        active = self._opponent_active()
        if active is None:
            return 0
        if not self.opponent.bench:
            return 1350
        return self._target_value(active, active=True)

    def _is_rocket_feathers_discard_context(self) -> bool:
        if self.state.turn != _LAST_ROCKET_FEATHERS["turn"]:
            return False
        return self.context in (
            SelectContext.DISCARD,
            SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
        )

    def _choose_rocket_feathers_discards(self) -> list[int]:
        scores = []
        supporter_options = []
        for i, option in enumerate(self.select.option):
            card = get_card(self.obs, option.area, option.index, self.my_index)
            score = self._discard_score(card)
            if card is not None and card.id in TEAM_ROCKET_SUPPORTERS:
                score += 4000
                supporter_options.append(i)
            scores.append(score)
        ranked = [i for i, _ in sorted(enumerate(scores), key=lambda item: item[1], reverse=True)]
        if not supporter_options:
            return ranked[: self.select.maxCount]
        active_hp = max(0, getattr(self._opponent_active(), "hp", 0) or 0)
        needed = 2 if active_hp <= 0 else max(1, (active_hp + 59) // 60)
        if self.discard_team_rocket_supporters < 8:
            needed += 1
        target_count = min(self.select.maxCount, max(self.select.minCount, needed), len(supporter_options))
        chosen = [i for i in ranked if i in supporter_options][:target_count]
        if len(chosen) < self.select.minCount:
            chosen += [i for i in ranked if i not in chosen][: self.select.minCount - len(chosen)]
        return chosen[: self.select.maxCount]

    def _remember_rocket_feathers(self, ranked: list[int]) -> None:
        if self.context != SelectContext.MAIN or not ranked:
            return
        option = self.select.option[ranked[0]]
        if option.type == OptionType.ATTACK and option.attackId == ATTACK_HONCHKROW_ROCKET_FEATHERS:
            _LAST_ROCKET_FEATHERS["turn"] = self.state.turn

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
            return self._score_ability_option(option)
        if option.type == OptionType.RETREAT:
            return 820 if self._has_bench_ready_attacker() else 45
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
        if owner != self.my_index and self.context in (
            SelectContext.DAMAGE,
            SelectContext.DAMAGE_COUNTER,
            SelectContext.DAMAGE_COUNTER_ANY,
            SelectContext.DISCARD,
            SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
            SelectContext.EFFECT_TARGET,
            SelectContext.TO_ACTIVE,
            SelectContext.SWITCH,
        ):
            return self._target_value(card, active=True)
        if self.context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            return self._to_active_score(card)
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
            return self._target_value(card, active=False)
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
            if pokemon and pokemon.id in (C.TEAM_ROCKET_PORYGON_Z, C.TEAM_ROCKET_HONCHKROW):
                return 20
            return 420
        if self.context in (SelectContext.TO_HAND_ENERGY, SelectContext.TO_DECK_ENERGY):
            if card and card.id == C.TEAM_ROCKET_ENERGY:
                return 950
            if card and card.id == C.BASIC_DARK_ENERGY:
                return 650
            return 300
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
        if cid == C.ULTRA_BALL:
            if self.deck_count <= 10 and self._has_ready_kangaskhan():
                return 160
            return 1180 if self.field_counts[C.TEAM_ROCKET_KANGASKHAN_EX] < 2 or self.hand_team_rocket_supporters >= 2 else 760
        if cid == C.RARE_CANDY:
            return 760 if self._has_basic_porygon() and self.hand_counts[C.TEAM_ROCKET_PORYGON_Z] and self._has_ready_kangaskhan() else 220
        if cid == C.BUDDY_BUDDY_POFFIN:
            if self.deck_count <= 12:
                return 120
            return 1060 if self.field_counts[C.TEAM_ROCKET_PORYGON] < 2 else 380
        if cid == C.TEAM_ROCKET_GREAT_BALL:
            if self.deck_count <= 12 and self._has_ready_kangaskhan():
                return 140
            return 1040 if self.state.turn <= 6 or not self._active_kangaskhan_ready() else 680
        if cid == C.TEAM_ROCKET_TRANSCEIVER:
            if self.deck_count <= 12 and self.hand_team_rocket_supporters >= 1:
                return 140
            return 1000 if self.hand_team_rocket_supporters <= 1 or self.state.turn <= 4 else 700
        if cid == C.NIGHT_STRETCHER:
            return 820 if self._discard_has_recovery_target() else 120
        if cid == C.SWITCH:
            return 780 if self._has_bench_ready_attacker() else 80
        if cid == C.GRAND_TREE:
            return 1160 if not self.state.stadium and self._needs_porygon_evolution() else 520
        if cid == C.TEAM_ROCKET_FACTORY:
            return 780 if not self.state.stadium else 220
        if cid == C.SURVIVAL_BRACE:
            active = self._active()
            return 980 if active and active.id in (C.TEAM_ROCKET_KANGASKHAN_EX, C.TEAM_ROCKET_MEWTWO_EX) and not getattr(active, "tools", []) else 160
        if cid == C.POWERGLASS:
            active = self._active()
            return 760 if active and active.id == C.TEAM_ROCKET_KANGASKHAN_EX and not getattr(active, "tools", []) else 120
        return 100

    def _score_attach_option(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        target = self._target_from_attach_option(option)
        if card is None or target is None:
            return 1
        return self._attach_target_score(target, card)

    def _score_evolve_option(self, option) -> float:
        card = get_card(self.obs, option.area, option.index, self.my_index)
        if card is None:
            return 1
        return self._evolution_card_score(card)

    def _score_ability_option(self, option) -> float:
        if self.context != SelectContext.MAIN:
            return 680
        cid = option.cardId
        if cid is None:
            source = get_card(self.obs, option.area, option.index, self.my_index)
            cid = card_id(source)
        if cid == C.GRAND_TREE:
            return 1500 if self._needs_porygon_evolution() else 180
        if cid == C.TEAM_ROCKET_FACTORY:
            return 760 if self.state.supporterPlayed and self.deck_count > 16 else 140
        if cid != C.TEAM_ROCKET_PORYGON_Z:
            return 300
        if self.deck_count <= 24:
            return 40
        if self._active_kangaskhan_ready() and not self.state.supporterPlayed:
            return 60
        if len(self.me.hand or []) <= 4:
            return 80
        if self.discard_team_rocket_supporters >= 8 and len(self.me.hand or []) >= 3:
            return 120
        if self._has_discard_fodder(2):
            if self.discard_team_rocket_supporters < 6:
                return 880
            return 640 if len(self.me.hand or []) <= 3 and self.deck_count > 24 else 180
        return 120

    def _score_attack_option(self, option) -> float:
        active = self._active()
        active_id = card_id(active)
        target_hp = max(0, getattr(self._opponent_active(), "hp", 0) or 0)
        r_damage = self._r_command_damage()
        if option.attackId == ATTACK_PORYGON_Z_R_COMMAND:
            score = 520 + r_damage * 4
            if target_hp and r_damage >= target_hp:
                score += 850
            if self.discard_team_rocket_supporters >= 8:
                score += 420
            if self._active_kangaskhan_ready():
                score -= 420
            if r_damage < 140 and not (target_hp and r_damage >= target_hp):
                score -= 360
            return score
        if option.attackId == ATTACK_PORYGON2_R_COMMAND:
            score = 420 + r_damage * 2
            if target_hp and r_damage >= target_hp:
                score += 420
            return score
        if option.attackId == ATTACK_HONCHKROW_ROCKET_FEATHERS:
            max_damage = 60 * self.hand_team_rocket_supporters
            score = 900 + max_damage * 3
            if target_hp and max_damage >= target_hp:
                score += 620
            if self.hand_team_rocket_supporters == 0:
                score -= 450
            return score
        if option.attackId == ATTACK_MURKROW_DECEIT:
            return 1180 if self.state.turn <= 6 and active_id == C.TEAM_ROCKET_MURKROW else 560
        if option.attackId == ATTACK_PORYGON_HACKING:
            return 760 if self.hand_team_rocket_supporters >= 1 or self.state.turn <= 4 else 420
        if option.attackId == ATTACK_KANGASKHAN_WICKED_IMPACT:
            damage = 220 if self.state.supporterPlayed else 120
            score = 1580 if self.state.supporterPlayed else 760
            if target_hp and damage >= target_hp:
                score += 720
            return score
        if option.attackId == ATTACK_KANGASKHAN_COMET_PUNCH:
            return 620
        if option.attackId == ATTACK_ARTICUNO_DARK_FROST:
            return 780 if has_team_rocket_energy(active) else 420
        if option.attackId == ATTACK_MEWTWO_ERASURE_BALL:
            damage = 280 if any(energy_count(p) > 0 for p in self.me.bench or [] if p is not None) else 160
            score = 1280 if self._team_rocket_count() >= 4 else 260
            if target_hp and damage >= target_hp:
                score += 760
            if self._active_kangaskhan_ready() and self.state.supporterPlayed:
                score -= 240
            return score
        if option.attackId == ATTACK_MAREEP_PROCUREMENT:
            return 980 if self.state.turn <= 5 else 440
        if option.attackId == ATTACK_HONCHKROW_HAMMER_IN:
            return 620
        return 500

    def _play_pokemon_score(self, card: Card | Pokemon) -> float:
        if self._bench_count() >= getattr(self.me, "benchMax", 5):
            return 1
        cid = card.id
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 1380 if self.field_counts[cid] < 2 else 420
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 900 if self._team_rocket_count() >= 3 and self.field_counts[cid] < 1 else 300
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 820 if self.field_counts[cid] < 1 else 180
        if cid == C.TEAM_ROCKET_PORYGON:
            return 980 if self.field_counts[cid] < 1 else 360
        if cid == C.TEAM_ROCKET_MURKROW:
            return 760 if self.field_counts[cid] < 1 else 260
        if cid in TEAM_ROCKET_POKEMON:
            return 320
        return 20

    def _play_supporter_score(self, cid: int) -> float:
        if self.state.supporterPlayed:
            return 0
        kang_bonus = 520 if self._active_kangaskhan_ready() else 0
        if cid == C.TEAM_ROCKET_PROTON:
            if self.deck_count <= 12 and self.field_counts[C.TEAM_ROCKET_KANGASKHAN_EX] >= 2:
                return 160
            if self.state.turn <= 2:
                return 1380
            return 1220 + kang_bonus if self.field_counts[C.TEAM_ROCKET_KANGASKHAN_EX] < 2 or self._team_rocket_count() < 4 else 420 + kang_bonus
        if cid == C.TEAM_ROCKET_ARIANA:
            if self.deck_count <= 16:
                return 80
            hand_count = len(self.me.hand or [])
            if self._all_pokemon_team_rocket():
                return (1260 if hand_count <= 4 else 420) + kang_bonus
            return (760 if hand_count <= 3 else 220) + kang_bonus
        if cid == C.COLRESS_TENACITY:
            if self._active_kangaskhan_ready():
                return 260
            needs_rocket_energy = self.hand_team_rocket_energy_count == 0 and not any(
                p is not None and has_team_rocket_energy(p) for p in self._my_board()
            )
            needs_stadium = not self.state.stadium
            if needs_rocket_energy:
                return 1180
            return 820 if needs_stadium and self.deck_count > 12 else 260
        if cid == C.TEAM_ROCKET_PETREL:
            if self.deck_count <= 12 and not self._needs_porygon_evolution():
                return 180
            return (960 if self.hand_counts[C.TEAM_ROCKET_TRANSCEIVER] == 0 else 520) + kang_bonus
        if cid == C.TEAM_ROCKET_GIOVANNI:
            active_ready = self._active() and self._active().id in (
                C.TEAM_ROCKET_PORYGON_Z,
                C.TEAM_ROCKET_HONCHKROW,
                C.TEAM_ROCKET_KANGASKHAN_EX,
                C.TEAM_ROCKET_MEWTWO_EX,
            )
            if active_ready and self._opponent_active_value() < 900:
                return 1160 + kang_bonus
            return 430 + kang_bonus
        if cid == C.TEAM_ROCKET_ARCHER:
            return (820 if self.state.turn >= 6 else 260) + kang_bonus
        return 250

    def _setup_active_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 1320
        if cid == C.TEAM_ROCKET_MURKROW:
            return 960
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 780
        if cid == C.TEAM_ROCKET_PORYGON:
            return 820
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 760
        return self._generic_card_score(card)

    def _bench_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if not is_pokemon(card):
            return self._to_hand_score(card)
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 1400 if self.field_counts[cid] < 2 else 220
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 920 if self.field_counts[cid] < 1 and self._team_rocket_count() >= 3 else 260
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 780 if self.field_counts[cid] < 1 else 160
        if cid == C.TEAM_ROCKET_PORYGON:
            return 1020 if self.field_counts[cid] < 1 else 360
        if cid == C.TEAM_ROCKET_MURKROW:
            return 760 if self.field_counts[cid] < 1 else 260
        if cid in TEAM_ROCKET_POKEMON:
            return 300
        return 10

    def _to_active_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if isinstance(card, Pokemon):
            if cid == C.TEAM_ROCKET_KANGASKHAN_EX and energy_count(card) >= 3:
                return 1500 + int(self.state.supporterPlayed) * 360
            if cid == C.TEAM_ROCKET_MEWTWO_EX and self._mewtwo_ready(card):
                return 1320
            if cid == C.TEAM_ROCKET_ARTICUNO and energy_count(card) >= 2 and self.state.turn <= 4:
                return 760
            if cid == C.TEAM_ROCKET_PORYGON_Z:
                if self._r_command_damage() >= 160 or not self._has_ready_kangaskhan():
                    return 800 + self._ready_porygon_score(card)
                return 420
            if cid == C.TEAM_ROCKET_HONCHKROW and energy_count(card) >= 2:
                return 1180 + self.hand_team_rocket_supporters * 140
            if cid == C.TEAM_ROCKET_KANGASKHAN_EX and energy_count(card) >= 2:
                return 1040
            if cid == C.TEAM_ROCKET_MURKROW and self.state.turn <= 4:
                return 850
            if cid == C.TEAM_ROCKET_PORYGON2 and energy_count(card) >= 3:
                return 780
        return self._attacker_base_score(card)

    def _to_hand_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.TEAM_ROCKET_ENERGY:
            return 1500 if self.hand_team_rocket_energy_count == 0 else 980
        if cid == C.BASIC_PSYCHIC_ENERGY:
            return 760 if self.field_counts[C.TEAM_ROCKET_MEWTWO_EX] and self.hand_counts[cid] == 0 else 320
        if cid == C.BASIC_DARK_ENERGY:
            return 980 if self.hand_energy_count == 0 else 420
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 1500 if self.field_counts[cid] < 2 else 520
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 1040 if self.field_counts[cid] < 1 and self._team_rocket_count() >= 3 else 420
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 920 if self.field_counts[cid] < 1 else 260
        if cid == C.TEAM_ROCKET_PORYGON:
            return 960 if self.field_counts[cid] < 1 else 360
        if cid == C.TEAM_ROCKET_PORYGON_Z:
            return 860 if self._has_basic_porygon() and self._has_ready_kangaskhan() else 460
        if cid == C.TEAM_ROCKET_PORYGON2:
            return 620 if self._has_basic_porygon() else 360
        if cid == C.TEAM_ROCKET_MURKROW:
            return 740 if self.field_counts[cid] < 1 else 260
        if cid == C.TEAM_ROCKET_HONCHKROW:
            return 900 if self.field_counts[C.TEAM_ROCKET_MURKROW] else 420
        if cid == C.RARE_CANDY:
            return 820 if self._has_basic_porygon() and self.hand_counts[C.TEAM_ROCKET_PORYGON_Z] and self._has_ready_kangaskhan() else 360
        if cid == C.GRAND_TREE:
            return 1180 if self._needs_porygon_evolution() else 420
        if cid == C.TEAM_ROCKET_PROTON:
            return 1240 if self.field_counts[C.TEAM_ROCKET_KANGASKHAN_EX] < 2 or self._team_rocket_count() < 4 else 680
        if cid == C.TEAM_ROCKET_ARIANA:
            return 1120 if len(self.me.hand or []) <= 5 else 720
        if cid == C.TEAM_ROCKET_PETREL:
            return 1080
        if cid == C.COLRESS_TENACITY:
            return 1180 if self.hand_team_rocket_energy_count == 0 else 680
        if cid == C.TEAM_ROCKET_TRANSCEIVER:
            return 1040
        if cid == C.ULTRA_BALL:
            return 1020
        if cid == C.TEAM_ROCKET_GREAT_BALL:
            return 990
        if cid == C.TEAM_ROCKET_GIOVANNI:
            return 1080 if self._active_kangaskhan_ready() else 840
        if cid == C.TEAM_ROCKET_FACTORY:
            return 760
        if cid == C.SURVIVAL_BRACE:
            active = self._active()
            return 1120 if active and active.id in (C.TEAM_ROCKET_KANGASKHAN_EX, C.TEAM_ROCKET_MEWTWO_EX) and not getattr(active, "tools", []) else 520
        if cid == C.POWERGLASS:
            active = self._active()
            return 900 if active and active.id == C.TEAM_ROCKET_KANGASKHAN_EX and not getattr(active, "tools", []) else 260
        if cid == C.BUDDY_BUDDY_POFFIN:
            return 740 if self.field_counts[C.TEAM_ROCKET_PORYGON] < 2 else 260
        if cid == C.NIGHT_STRETCHER:
            return 720 if self._discard_has_recovery_target() else 280
        if cid == C.SWITCH:
            return 520
        if cid == C.TEAM_ROCKET_ARCHER:
            return 500
        if cid in TEAM_ROCKET_POKEMON:
            return self._bench_score(card)
        if cid in SEARCH_TRAINERS:
            return 620
        if is_energy_card(card):
            return 300
        return 100

    def _discard_score(self, card: Card | Pokemon | None) -> float:
        if card is None:
            return 1
        cid = card.id
        if cid in TEAM_ROCKET_SUPPORTERS:
            score = 820 + self.discard_team_rocket_supporters * 15
            if cid == C.TEAM_ROCKET_PROTON and self.field_counts[C.TEAM_ROCKET_KANGASKHAN_EX] >= 2 and self._team_rocket_count() >= 4:
                score += 260
            if cid == C.TEAM_ROCKET_ARCHER:
                score += 220
            if cid == C.TEAM_ROCKET_ARIANA and len(self.me.hand or []) <= 4:
                score -= 350
            return score
        if cid == C.TEAM_ROCKET_FACTORY and self.state.stadium:
            return 700
        if cid in (C.TEAM_ROCKET_GREAT_BALL, C.TEAM_ROCKET_TRANSCEIVER) and self.hand_counts[cid] > 1:
            return 620
        if cid == C.ULTRA_BALL and self.hand_counts[cid] > 1:
            return 560
        if cid == C.BASIC_DARK_ENERGY and self.hand_energy_count >= 2:
            return 520
        if cid == C.BASIC_PSYCHIC_ENERGY and self.hand_energy_count >= 2:
            return 480
        if cid == C.TEAM_ROCKET_ENERGY:
            return 5
        if cid in (C.TEAM_ROCKET_KANGASKHAN_EX, C.TEAM_ROCKET_MEWTWO_EX, C.TEAM_ROCKET_ARTICUNO):
            return 10
        if cid in (C.SURVIVAL_BRACE, C.POWERGLASS):
            return 80
        if cid in (C.TEAM_ROCKET_PORYGON_Z, C.TEAM_ROCKET_PORYGON2, C.RARE_CANDY, C.GRAND_TREE):
            return 40 if self._has_basic_porygon() and not self._has_ready_kangaskhan() else 260
        if cid == C.TEAM_ROCKET_PORYGON:
            return 30 if self.field_counts[C.TEAM_ROCKET_PORYGON] < 2 else 300
        if cid in POKEMON_RECOVERY_IDS:
            return 90 if self.field_counts[cid] == 0 else 300
        if is_energy_card(card):
            return 260
        return 320

    def _to_deck_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid in (C.TEAM_ROCKET_ENERGY, C.TEAM_ROCKET_KANGASKHAN_EX, C.TEAM_ROCKET_MEWTWO_EX):
            return 900
        if cid in (C.TEAM_ROCKET_PORYGON_Z, C.TEAM_ROCKET_PORYGON):
            return 620
        if cid in TEAM_ROCKET_SUPPORTERS:
            return 300
        if cid in TEAM_ROCKET_POKEMON:
            return 620
        return 200

    def _generic_card_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 980
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 760
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 680
        if cid == C.TEAM_ROCKET_ENERGY:
            return 840
        if cid == C.TEAM_ROCKET_PORYGON_Z:
            return 620
        if cid == C.TEAM_ROCKET_PORYGON:
            return 560
        if cid in TEAM_ROCKET_SUPPORTERS:
            return 650
        if cid in TEAM_ROCKET_POKEMON:
            return 520
        if cid in SEARCH_TRAINERS:
            return 460
        return 100

    def _evolution_card_score(self, card: Card | Pokemon) -> float:
        cid = card.id
        if cid == C.TEAM_ROCKET_PORYGON_Z:
            return 900 if self._has_ready_kangaskhan() or self.discard_team_rocket_supporters >= 6 else 420
        if cid == C.TEAM_ROCKET_PORYGON2:
            return 620 if self._has_ready_kangaskhan() else 320
        if cid == C.TEAM_ROCKET_HONCHKROW:
            return 900 if self.hand_team_rocket_supporters >= 2 or self.field_counts[C.TEAM_ROCKET_PORYGON_Z] else 520
        return self._generic_card_score(card)

    def _attacker_base_score(self, card: Card | Pokemon | None) -> float:
        if card is None:
            return 0
        cid = card.id
        if cid == C.TEAM_ROCKET_KANGASKHAN_EX:
            return 980 + energy_count(card) * 120
        if cid == C.TEAM_ROCKET_MEWTWO_EX:
            return 820 + energy_count(card) * 100
        if cid == C.TEAM_ROCKET_ARTICUNO:
            return 620 + energy_count(card) * 80
        if cid == C.TEAM_ROCKET_PORYGON_Z:
            return 520 + self._r_command_damage() * 3
        if cid == C.TEAM_ROCKET_HONCHKROW:
            return 850 + self.hand_team_rocket_supporters * 120
        if cid == C.TEAM_ROCKET_PORYGON2:
            return 560
        if cid == C.TEAM_ROCKET_MURKROW:
            return 480
        return 120

    def _attach_target_score(self, target: Pokemon, energy: Card | Pokemon | None) -> float:
        eid = card_id(energy)
        if target.id == C.TEAM_ROCKET_KANGASKHAN_EX:
            if energy_count(target) >= 3:
                return 160
            score = 1200 + energy_count(target) * 220
            if eid == C.TEAM_ROCKET_ENERGY:
                score += 720 if not has_team_rocket_energy(target) else 180
            elif eid in (C.BASIC_DARK_ENERGY, C.BASIC_PSYCHIC_ENERGY):
                score += 360
            elif eid == 0:
                score += 420
            return score
        if target.id == C.TEAM_ROCKET_MEWTWO_EX:
            if energy_count(target) >= 3:
                return 120
            score = 840 + energy_count(target) * 160
            if eid == C.TEAM_ROCKET_ENERGY:
                score += 780 if not has_team_rocket_energy(target) else 220
            elif eid == C.BASIC_PSYCHIC_ENERGY:
                score += 460
            elif eid == C.BASIC_DARK_ENERGY:
                score += 260
            return score
        if target.id == C.TEAM_ROCKET_ARTICUNO:
            if energy_count(target) >= 2:
                return 100
            score = 480 + energy_count(target) * 80
            if eid == C.TEAM_ROCKET_ENERGY:
                score += 360
            elif eid == C.BASIC_DARK_ENERGY:
                score += 220
            return score
        if target.id in (C.TEAM_ROCKET_PORYGON_Z, C.TEAM_ROCKET_PORYGON2, C.TEAM_ROCKET_PORYGON):
            if not self._has_ready_kangaskhan() and energy_count(target) >= 1:
                return 120
            if target.id == C.TEAM_ROCKET_PORYGON_Z and energy_count(target) >= 2:
                return 180
            score = 480 + self._ready_porygon_score(target) * 0.45
            if eid == C.TEAM_ROCKET_ENERGY:
                score += 360 if not has_team_rocket_energy(target) else 100
            elif eid in (C.BASIC_DARK_ENERGY, C.BASIC_PSYCHIC_ENERGY):
                score += 180
            elif eid == 0:
                score += 420
            if target.id == C.TEAM_ROCKET_PORYGON_Z and energy_count(target) >= 2:
                score -= 260
            return score
        if target.id in (C.TEAM_ROCKET_MURKROW, C.TEAM_ROCKET_HONCHKROW):
            score = 760 + energy_count(target) * 120
            if eid == C.TEAM_ROCKET_ENERGY:
                score += 520
            return score
        return 120

    def _target_from_attach_option(self, option) -> Pokemon | None:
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

    def _has_basic_porygon(self) -> bool:
        return self.field_counts[C.TEAM_ROCKET_PORYGON] > 0

    def _needs_porygon_evolution(self) -> bool:
        return self.field_counts[C.TEAM_ROCKET_PORYGON_Z] == 0 and (
            self.field_counts[C.TEAM_ROCKET_PORYGON] > 0 or self.field_counts[C.TEAM_ROCKET_PORYGON2] > 0
        )

    def _has_discard_fodder(self, count: int) -> bool:
        scored = [self._discard_score(card) for card in (self.me.hand or [])]
        return len([score for score in scored if score >= 300]) >= count

    def _discard_has_recovery_target(self) -> bool:
        return any(self.discard_counts[cid] > 0 for cid in POKEMON_RECOVERY_IDS)

    def _all_pokemon_team_rocket(self) -> bool:
        board = [pokemon for pokemon in self._my_board() if pokemon is not None]
        return bool(board) and all(pokemon.id in TEAM_ROCKET_POKEMON for pokemon in board)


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
        selection = PorygonZPolicy(obs).choose()
    except Exception:
        _DIAG["fallback"] += 1
        return _normalize_selection(_fallback_selection(obs_dict), obs_dict)
    normalized = _normalize_selection(selection, obs_dict)
    if len(normalized) < min(int(obs_dict.get("select", {}).get("minCount") or 0), len(obs_dict.get("select", {}).get("option") or [])):
        _DIAG["fallback"] += 1
        return _normalize_selection(_fallback_selection(obs_dict), obs_dict)
    return normalized
