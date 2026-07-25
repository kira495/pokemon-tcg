# Extracted from naoto714__scizor-metang-water-pivot-failed-en.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
# [IPython cell magic] %%writefile deck.csv
916
916
916
916
84
84
84
84
85
85
85
85
86
86
86
86
169
169
190
190
547
547
1086
1086
1152
1152
1152
1152
1225
1225
1225
1225
1231
1231
1097
1097
1123
1244
1244
1244
1140
1140
1147
1147
1159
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

# %% [notebook cell 4]
# [IPython cell magic] %%writefile main.py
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

"""Scizor/Metang metal aggro prototype.

This tests the useful part of real-world Mega Excadrill ex decks in the local
Kaggle card pool: flood the board with Metal Energy via Metang, then convert it
into repeated big attacks. Mega Excadrill ex itself is not available locally, so
Scizor ex is the cleaner translation target than Mega Skarmory ex: it is only
two prizes, attacks for two Metal Energy, and naturally wants more Metal Energy
after discarding for Cross Breaker.
"""


file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().splitlines()
my_deck = [int(line) for line in csv if line.strip()]

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

Scizor_ex = 84
Beldum = 85
Metang = 86
Duraludon = 169
Archaludon_ex = 190
Zamazenta = 467
Genesect_ex = 547
Steven_Beldum = 639
Steven_Metang = 640
Steven_Metagross_ex = 641
Mega_Skarmory_ex = 1064
Dudunsparce = 66
Dunsparce = 305
Scyther = 916
Mawile = 987

Buddy_Buddy_Poffin = 1086
Scramble_Switch = 1107
Energy_Switch = 1116
Night_Stretcher = 1097
Pokemon_Switch = 1123
Iron_Defender = 1140
Jumbo_Ice = 1147
Mega_Signal = 1145
Hero_Cape = 1159
Poke_Pad = 1152
Boss_Orders = 1182
Hilda = 1225
Dawn = 1231
Waitress = 1235
Full_Metal_Lab = 1244
Basic_Metal_Energy = 8

ATTACK_STEEL_WING = 100
ATTACK_CROSS_BREAKER = 101
ATTACK_BEAM = 104
ATTACK_DURALUDON_BUMP = 223
ATTACK_DURALUDON_RAGING_HAMMER = 224
ATTACK_ARCHALUDON_METAL_DEFENDER = 253
ATTACK_ZAMAZENTA_STRONG_BASH = 660
ATTACK_GENESECT_PROTECT_CHARGE = 780
ATTACK_STEVEN_METAGROSS_METAL_STAMP = 928
ATTACK_SONIC_RIPPER = 1537
ATTACK_MAWILE_CALL_FOR_FAMILY = 1423
ATTACK_MAWILE_BITE = 1424

ATTACKERS = {Scizor_ex, Scyther, Duraludon, Archaludon_ex, Zamazenta, Genesect_ex, Steven_Metagross_ex, Mega_Skarmory_ex, Mawile}
SETUP_POKEMON = {Scyther, Beldum, Metang, Duraludon, Archaludon_ex, Zamazenta, Genesect_ex, Steven_Beldum, Steven_Metang, Steven_Metagross_ex, Mega_Skarmory_ex, Mawile}
EVOLUTION_PIECES = {Scizor_ex, Metang, Archaludon_ex, Steven_Metang, Steven_Metagross_ex, Dudunsparce}
SEARCH_ITEMS = {Buddy_Buddy_Poffin, Poke_Pad, Mega_Signal, Hilda, Dawn}

pre_turn = -1
used_metang = set()
used_dudunsparce = False
used_genesect = False


def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    ps = obs.current.players[player_index]
    match area:
        case AreaType.DECK:
            return obs.select.deck[index]
        case AreaType.HAND:
            return ps.hand[index]
        case AreaType.DISCARD:
            return ps.discard[index]
        case AreaType.ACTIVE:
            return ps.active[index]
        case AreaType.BENCH:
            return ps.bench[index]
        case AreaType.PRIZE:
            return ps.prize[index]
        case AreaType.STADIUM:
            return obs.current.stadium[index]
        case AreaType.LOOKING:
            return obs.current.looking[index]
        case _:
            return None


def energy_count(pokemon) -> int:
    if pokemon is None:
        return 0
    cards = getattr(pokemon, "energyCards", None)
    if cards is None:
        cards = getattr(pokemon, "energies", [])
    return len(cards or [])


def metal_energy_count(pokemon) -> int:
    if pokemon is None:
        return 0
    cards = getattr(pokemon, "energyCards", None)
    if cards is None:
        cards = getattr(pokemon, "energies", [])
    return sum(1 for c in (cards or []) if getattr(c, "id", None) == Basic_Metal_Energy)


def prize_count(pokemon: Pokemon) -> int:
    data = card_table[pokemon.id]
    count = 3 if data.megaEx else 2 if data.ex else 1
    for card in getattr(pokemon, "energyCards", []) or []:
        if card.id == 12:
            count -= 1
    return max(0, count)


def wounded(pokemon: Pokemon | None) -> bool:
    if pokemon is None:
        return False
    data = card_table.get(pokemon.id)
    max_hp = getattr(data, "hp", 0) or 0
    return pokemon.hp < max_hp


def field_pokemon(player_state):
    out = []
    for card in player_state.active:
        if card is not None:
            out.append((AreaType.ACTIVE, 0, card))
    for idx, card in enumerate(player_state.bench):
        if card is not None:
            out.append((AreaType.BENCH, idx, card))
    return out


def best_active_attacker(my_state):
    candidates = []
    for area, idx, p in field_pokemon(my_state):
        if p.id == Archaludon_ex:
            ready = metal_energy_count(p) >= 3
            candidates.append((ready, metal_energy_count(p), p.hp + 60, area == AreaType.BENCH, area, idx, p))
        elif p.id == Steven_Metagross_ex:
            ready = metal_energy_count(p) >= 1 and energy_count(p) >= 3
            candidates.append((ready, metal_energy_count(p), p.hp + 100, area == AreaType.BENCH, area, idx, p))
        elif p.id == Mega_Skarmory_ex:
            ready = metal_energy_count(p) >= 2 and energy_count(p) >= 3
            candidates.append((ready, metal_energy_count(p), p.hp + 40, area == AreaType.BENCH, area, idx, p))
        elif p.id == Scizor_ex:
            ready = metal_energy_count(p) >= 2
            candidates.append((ready, metal_energy_count(p), p.hp, area == AreaType.BENCH, area, idx, p))
        elif p.id == Genesect_ex:
            ready = metal_energy_count(p) >= 2 and energy_count(p) >= 3
            candidates.append((ready, metal_energy_count(p), p.hp - 80, area == AreaType.BENCH, area, idx, p))
        elif p.id == Zamazenta:
            ready = metal_energy_count(p) >= 2 and energy_count(p) >= 3
            candidates.append((ready, metal_energy_count(p), p.hp + 120, area == AreaType.BENCH, area, idx, p))
        elif p.id == Duraludon:
            ready = metal_energy_count(p) >= 2 and energy_count(p) >= 3
            candidates.append((ready, metal_energy_count(p), p.hp - 250, area == AreaType.BENCH, area, idx, p))
        elif p.id == Scyther:
            candidates.append((False, metal_energy_count(p), p.hp - 1000, area == AreaType.BENCH, area, idx, p))
    if not candidates:
        return None
    return max(candidates)


def best_boss_target(op_state, damage: int):
    targets = []
    for area, idx, p in field_pokemon(op_state):
        if area != AreaType.BENCH:
            continue
        pz = prize_count(p)
        can_ko = p.hp <= damage
        targets.append((can_ko, pz, -p.hp, p.id, idx, p))
    if not targets:
        return None
    return max(targets)


def own_attach_target_score(pokemon: Pokemon, area: AreaType) -> int:
    if pokemon.id == Archaludon_ex:
        need = max(0, 3 - metal_energy_count(pokemon))
        return 2800 + need * 520 + (200 if area == AreaType.ACTIVE else 0)
    if pokemon.id == Steven_Metagross_ex:
        need = max(0, 3 - energy_count(pokemon))
        return 3100 + need * 560 + (260 if area == AreaType.ACTIVE else 0)
    if pokemon.id == Mega_Skarmory_ex:
        need = max(0, 3 - energy_count(pokemon))
        return 2850 + need * 520 + (220 if area == AreaType.ACTIVE else 0)
    if pokemon.id == Scizor_ex:
        need = max(0, 2 - metal_energy_count(pokemon))
        ready_bonus = 450 if metal_energy_count(pokemon) < 2 else 120
        return 2500 + need * 500 + ready_bonus + (150 if area == AreaType.ACTIVE else 0)
    if pokemon.id == Scyther:
        return 1700 + max(0, 2 - metal_energy_count(pokemon)) * 250
    if pokemon.id == Duraludon:
        return 1650 + max(0, 3 - metal_energy_count(pokemon)) * 230
    if pokemon.id == Genesect_ex:
        return 1150 + max(0, 3 - metal_energy_count(pokemon)) * 180
    if pokemon.id == Zamazenta:
        return 2450 + max(0, 3 - energy_count(pokemon)) * 470 + (200 if area == AreaType.ACTIVE else 0)
    if pokemon.id == Steven_Metang:
        return 650
    if pokemon.id == Steven_Beldum:
        return 540
    if pokemon.id == Metang:
        return 220
    if pokemon.id == Beldum:
        return 180
    if pokemon.id == Mawile:
        return 120
    if pokemon.id == Dunsparce:
        return 80
    return 40


def _policy_agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    global pre_turn, used_metang, used_dudunsparce, used_genesect
    if pre_turn != state.turn:
        pre_turn = state.turn
        used_metang = set()
        used_dudunsparce = False
        used_genesect = False

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    discard_counts = defaultdict(int)
    for _, _, p in field_pokemon(my_state):
        field_counts[p.id] += 1
    for c in my_state.hand:
        hand_counts[c.id] += 1
    for c in my_state.discard:
        discard_counts[c.id] += 1

    active = my_state.active[0] if my_state.active else None
    active_id = active.id if active else -1
    op_active = op_state.active[0] if op_state.active else None
    stadium_id = state.stadium[0].id if getattr(state, "stadium", None) and state.stadium else 0
    active_is_metal_attacker = active_id in (Scizor_ex, Archaludon_ex, Zamazenta, Genesect_ex, Steven_Metagross_ex, Duraludon, Mega_Skarmory_ex)
    active_scizor_ready = active_id == Scizor_ex and metal_energy_count(active) >= 2
    active_archaludon_ready = active_id == Archaludon_ex and metal_energy_count(active) >= 3
    active_metagross_ready = active_id == Steven_Metagross_ex and energy_count(active) >= 3
    active_skarmory_ready = active_id == Mega_Skarmory_ex and metal_energy_count(active) >= 2 and energy_count(active) >= 3
    active_zamazenta_ready = active_id == Zamazenta and metal_energy_count(active) >= 2 and energy_count(active) >= 3
    has_ready_scizor = active_scizor_ready or any(
        p.id == Scizor_ex and metal_energy_count(p) >= 2 for _, _, p in field_pokemon(my_state)
    )
    has_ready_archaludon = active_archaludon_ready or any(
        p.id == Archaludon_ex and metal_energy_count(p) >= 3 for _, _, p in field_pokemon(my_state)
    )
    has_ready_metagross = active_metagross_ready or any(
        p.id == Steven_Metagross_ex and energy_count(p) >= 3 for _, _, p in field_pokemon(my_state)
    )
    has_ready_skarmory = active_skarmory_ready or any(
        p.id == Mega_Skarmory_ex and metal_energy_count(p) >= 2 and energy_count(p) >= 3
        for _, _, p in field_pokemon(my_state)
    )
    has_ready_attacker = has_ready_scizor or has_ready_archaludon or has_ready_metagross or any(
        p.id in (Genesect_ex, Zamazenta) and metal_energy_count(p) >= 2 and energy_count(p) >= 3
        for _, _, p in field_pokemon(my_state)
    ) or has_ready_skarmory
    has_any_scizor = field_counts[Scizor_ex] > 0 or hand_counts[Scizor_ex] > 0
    has_any_scyther = field_counts[Scyther] > 0 or hand_counts[Scyther] > 0
    has_any_archaludon = field_counts[Archaludon_ex] > 0 or hand_counts[Archaludon_ex] > 0
    has_any_duraludon = field_counts[Duraludon] > 0 or hand_counts[Duraludon] > 0
    has_any_steven_line = (
        field_counts[Steven_Beldum] > 0
        or hand_counts[Steven_Beldum] > 0
        or field_counts[Steven_Metagross_ex] > 0
        or hand_counts[Steven_Metagross_ex] > 0
    )
    has_any_skarmory = field_counts[Mega_Skarmory_ex] > 0 or hand_counts[Mega_Skarmory_ex] > 0
    has_any_genesect = field_counts[Genesect_ex] > 0 or hand_counts[Genesect_ex] > 0
    has_any_zamazenta = field_counts[Zamazenta] > 0 or hand_counts[Zamazenta] > 0
    has_any_mawile = field_counts[Mawile] > 0 or hand_counts[Mawile] > 0
    has_metang_engine = field_counts[Metang] > 0 or (field_counts[Beldum] > 0 and hand_counts[Metang] > 0)
    bench_free = my_state.benchMax - len(my_state.bench)
    best_attacker = best_active_attacker(my_state)
    boss_target = best_boss_target(op_state, 240)
    cross_breaker_can_ko_active = op_active is not None and op_active.hp <= 240
    cross_breaker_can_ko_any = cross_breaker_can_ko_active or bool(boss_target and boss_target[0])
    needs_basic_setup = field_counts[Scyther] < 2 or field_counts[Beldum] < 2 or (field_counts[Duraludon] + field_counts[Mega_Skarmory_ex] + field_counts[Steven_Beldum]) < 1
    opponent_big_active = op_active is not None and op_active.hp >= 260
    should_tank_with_steel_wing = (
        active_id == Scizor_ex
        and op_active is not None
        and op_active.hp > 240
        and active is not None
        and active.hp >= 220
    )

    scores = []
    for o in select.option:
        score = 0

        if o.type == OptionType.NUMBER:
            score = o.number

        elif o.type == OptionType.YES:
            score = 1

        elif o.type == OptionType.NO:
            score = 0

        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card is None:
                scores.append(score)
                continue

            if o.playerIndex != my_index and isinstance(card, Pokemon):
                target_damage = 220 if active_id == Mega_Skarmory_ex else 240
                score = 3000
                if card.hp <= target_damage:
                    score += 3000 + prize_count(card) * 1000
                score += max(0, 330 - card.hp)
                if card.id in (678, 741, 742, 743, 861, 1031):
                    score += 500

            elif context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
                if o.playerIndex == my_index and isinstance(card, Pokemon):
                    if card.id == Steven_Metagross_ex:
                        score = 5200 + energy_count(card) * 1050 + card.hp
                    elif card.id == Mega_Skarmory_ex:
                        score = 4900 + energy_count(card) * 1000 + card.hp
                    elif card.id == Archaludon_ex:
                        score = 4700 + metal_energy_count(card) * 950 + card.hp
                    elif card.id == Scizor_ex:
                        score = 4000 + metal_energy_count(card) * 900 + card.hp
                    elif card.id == Genesect_ex:
                        score = 2600 + metal_energy_count(card) * 500 + card.hp
                    elif card.id == Zamazenta:
                        score = (4300 if opponent_big_active else 2100) + energy_count(card) * 850
                    elif card.id == Duraludon:
                        score = 1900 + metal_energy_count(card) * 350
                    elif card.id == Scyther:
                        score = 1500 + metal_energy_count(card) * 300
                    elif card.id == Mawile:
                        score = 1200 if needs_basic_setup else 250
                    elif card.id == Metang:
                        score = 250
                    elif card.id == Beldum:
                        score = 120
                    else:
                        score = 50

            elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                if card.id == Mawile:
                    score = 650
                elif card.id == Scyther:
                    score = 500
                elif card.id == Genesect_ex:
                    score = 440
                elif card.id == Zamazenta:
                    score = 435
                elif card.id == Mega_Skarmory_ex:
                    score = 430
                elif card.id == Duraludon:
                    score = 420
                elif card.id == Steven_Beldum:
                    score = 410
                elif card.id == Beldum:
                    score = 350
                elif card.id == Dunsparce:
                    score = 200

            elif context == SelectContext.SETUP_BENCH_POKEMON:
                if card.id == Beldum:
                    score = 560 - field_counts[Beldum] * 60
                elif card.id == Scyther:
                    score = 540 - field_counts[Scyther] * 60
                elif card.id == Duraludon:
                    score = 430 if field_counts[Duraludon] < 1 else 160
                elif card.id == Steven_Beldum:
                    score = 425 if field_counts[Steven_Beldum] < 2 else 130
                elif card.id == Genesect_ex:
                    score = 400 if field_counts[Genesect_ex] == 0 else 80
                elif card.id == Zamazenta:
                    score = 405 if field_counts[Zamazenta] < 1 else 130
                elif card.id == Mega_Skarmory_ex:
                    score = 390 if field_counts[Mega_Skarmory_ex] < 1 else 100
                elif card.id == Mawile:
                    score = 340 if field_counts[Mawile] == 0 and needs_basic_setup else 60
                elif card.id == Dunsparce:
                    score = 280 if field_counts[Dunsparce] == 0 else 120

            elif context == SelectContext.TO_BENCH:
                if card.id == Beldum:
                    score = 560 if field_counts[Beldum] < 3 else 180
                elif card.id == Scyther:
                    score = 540 if field_counts[Scyther] < 3 else 160
                elif card.id == Duraludon:
                    score = 440 if field_counts[Duraludon] < 2 else 130
                elif card.id == Steven_Beldum:
                    score = 435 if field_counts[Steven_Beldum] < 2 else 130
                elif card.id == Genesect_ex:
                    score = 420 if field_counts[Genesect_ex] == 0 else 90
                elif card.id == Zamazenta:
                    score = 425 if field_counts[Zamazenta] < 2 else 130
                elif card.id == Mega_Skarmory_ex:
                    score = 415 if field_counts[Mega_Skarmory_ex] < 2 else 110
                elif card.id == Mawile:
                    score = 330 if field_counts[Mawile] == 0 and needs_basic_setup else 70
                elif card.id == Dunsparce:
                    score = 290 if field_counts[Dunsparce] == 0 else 100

            elif context == SelectContext.TO_HAND:
                if card.id == Basic_Metal_Energy:
                    score = 980
                elif card.id == Steven_Metagross_ex:
                    score = 990 if field_counts[Steven_Metang] > field_counts[Steven_Metagross_ex] else 520
                elif card.id == Steven_Metang:
                    score = 955 if field_counts[Steven_Beldum] > field_counts[Steven_Metang] else 390
                elif card.id == Archaludon_ex:
                    score = 960 if field_counts[Duraludon] > field_counts[Archaludon_ex] else 430
                elif card.id == Scizor_ex:
                    score = 940 if field_counts[Scyther] > field_counts[Scizor_ex] else 420
                elif card.id == Metang:
                    score = 920 if field_counts[Beldum] > field_counts[Metang] else 360
                elif card.id == Genesect_ex:
                    score = 880 if field_counts[Genesect_ex] == 0 else 140
                elif card.id == Zamazenta:
                    score = 890 if field_counts[Zamazenta] < 2 else 170
                elif card.id == Mega_Skarmory_ex:
                    score = 875 if field_counts[Mega_Skarmory_ex] < 2 else 170
                elif card.id == Duraludon:
                    score = 870 if field_counts[Duraludon] < 2 else 160
                elif card.id == Scyther:
                    score = 860 if field_counts[Scyther] < 3 else 160
                elif card.id == Beldum:
                    score = 840 if field_counts[Beldum] < 3 else 150
                elif card.id == Steven_Beldum:
                    score = 790 if field_counts[Steven_Beldum] < 2 else 120
                elif card.id == Mawile:
                    score = 700 if field_counts[Mawile] == 0 and needs_basic_setup else 90
                elif card.id == Dudunsparce:
                    score = 620 if field_counts[Dunsparce] > 0 else 80
                elif card.id == Dunsparce:
                    score = 520 if field_counts[Dunsparce] == 0 else 100
                elif card.id in SEARCH_ITEMS:
                    score = 320
                elif card.id in (
                    Boss_Orders,
                    Waitress,
                    Pokemon_Switch,
                    Night_Stretcher,
                    Energy_Switch,
                    Scramble_Switch,
                    Full_Metal_Lab,
                    Iron_Defender,
                    Jumbo_Ice,
                    Hero_Cape,
                ):
                    score = 220

            elif context == SelectContext.ATTACH_FROM:
                if isinstance(card, Pokemon):
                    score = own_attach_target_score(card, o.area)

            elif context in (SelectContext.HEAL, SelectContext.REMOVE_DAMAGE_COUNTER):
                if o.playerIndex == my_index and isinstance(card, Pokemon):
                    score = 2000 if wounded(card) else 10
                    if card.id == Archaludon_ex:
                        score += 800 + energy_count(card) * 80
                    elif card.id == Steven_Metagross_ex:
                        score += 900 + energy_count(card) * 90
                    elif card.id == Scizor_ex:
                        score += 700 + energy_count(card) * 80
                    elif card.id == Genesect_ex:
                        score += 350

            elif context in (SelectContext.DISCARD, SelectContext.TO_DECK, SelectContext.TO_DECK_BOTTOM):
                if card.id == Basic_Metal_Energy:
                    score = 450 if context != SelectContext.DISCARD else 80
                elif card.id in EVOLUTION_PIECES:
                    score = 360 if context != SelectContext.DISCARD else 20
                elif card.id in (Scyther, Beldum, Steven_Beldum):
                    score = 280 if context != SelectContext.DISCARD else 25
                else:
                    score = 40

        elif o.type == OptionType.ENERGY_CARD:
            if context == SelectContext.DISCARD_ENERGY_CARD:
                score = 3000
            elif context in (SelectContext.SWITCH_ENERGY_CARD, SelectContext.SWITCH_ENERGY):
                score = 2600
            elif context in (SelectContext.TO_HAND_ENERGY, SelectContext.TO_DECK_ENERGY):
                score = 600
            else:
                score = 100

        elif o.type == OptionType.ENERGY:
            if context == SelectContext.DISCARD_ENERGY:
                score = 3000
            elif context == SelectContext.SWITCH_ENERGY:
                score = 2600
            else:
                score = 100

        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            data = card_table[card.id]

            if data.cardType == CardType.POKEMON:
                score = 20000
                if bench_free <= 0:
                    score = -1
                elif card.id == Scyther:
                    score += 900 - field_counts[Scyther] * 110
                elif card.id == Beldum:
                    score += 880 - field_counts[Beldum] * 110
                elif card.id == Steven_Beldum:
                    score += 820 - field_counts[Steven_Beldum] * 130
                elif card.id == Genesect_ex:
                    score += 760 if field_counts[Genesect_ex] == 0 else 120
                elif card.id == Zamazenta:
                    score += 830 - field_counts[Zamazenta] * 140
                elif card.id == Mega_Skarmory_ex:
                    score += 760 - field_counts[Mega_Skarmory_ex] * 120
                elif card.id == Duraludon:
                    score += 740 - field_counts[Duraludon] * 130
                elif card.id == Mawile:
                    score += 620 if needs_basic_setup and field_counts[Mawile] == 0 else 80
                elif card.id == Dunsparce:
                    score += 380 if field_counts[Dunsparce] == 0 else 80
                else:
                    score += 80

            else:
                score = 10000
                if card.id == Buddy_Buddy_Poffin:
                    score = 18800 if field_counts[Beldum] < 3 else 5000
                elif card.id == Poke_Pad:
                    score = 17600 if field_counts[Scyther] < 3 or field_counts[Beldum] < 3 or (field_counts[Duraludon] + field_counts[Mega_Skarmory_ex] + field_counts[Steven_Beldum]) < 1 or not has_metang_engine else 7000
                elif card.id == Mega_Signal:
                    score = 17400 if field_counts[Mega_Skarmory_ex] < 2 and hand_counts[Mega_Skarmory_ex] == 0 else 5000
                elif card.id == Hilda:
                    if not state.supporterPlayed and (
                        field_counts[Scyther] > field_counts[Scizor_ex]
                        or field_counts[Beldum] > field_counts[Metang]
                        or field_counts[Duraludon] > field_counts[Archaludon_ex]
                        or field_counts[Steven_Metang] > field_counts[Steven_Metagross_ex]
                    ):
                        score = 15000
                    elif not state.supporterPlayed and not has_ready_attacker:
                        score = 9000
                    else:
                        score = -1
                elif card.id == Dawn:
                    if not state.supporterPlayed and (
                        not has_any_scyther
                        or not has_any_scizor
                        or not has_metang_engine
                        or (not has_any_duraludon and not has_any_archaludon and not has_any_skarmory and not has_any_steven_line)
                    ):
                        score = 14800
                    elif not state.supporterPlayed and state.turn <= 3:
                        score = 9000
                    else:
                        score = -1
                elif card.id == Waitress:
                    score = 12400 if not state.supporterPlayed and not has_ready_attacker else -1
                elif card.id == Boss_Orders:
                    score = 11000 if not state.supporterPlayed and active_scizor_ready and boss_target and boss_target[0] else -1
                elif card.id == Pokemon_Switch:
                    score = 9000 if active_id not in (Scizor_ex, Archaludon_ex, Zamazenta, Steven_Metagross_ex, Mega_Skarmory_ex) and has_ready_attacker else -1
                elif card.id == Scramble_Switch:
                    score = 9200 if active_id not in (Scizor_ex, Archaludon_ex, Zamazenta, Steven_Metagross_ex, Mega_Skarmory_ex) and has_ready_attacker else -1
                elif card.id == Energy_Switch:
                    score = 8300 if not has_ready_attacker and (has_any_scizor or has_any_archaludon or has_any_steven_line) else 4500
                elif card.id == Full_Metal_Lab:
                    if active_id == Zamazenta and opponent_big_active:
                        score = -1
                    else:
                        score = 10500 if stadium_id != Full_Metal_Lab and active_is_metal_attacker else 7600
                elif card.id == Iron_Defender:
                    score = 9800 if active_is_metal_attacker and op_active is not None else -1
                elif card.id == Jumbo_Ice:
                    if active_is_metal_attacker and active is not None and wounded(active) and energy_count(active) >= 3:
                        score = 9700
                    else:
                        score = -1
                elif card.id == Night_Stretcher:
                    lost_attackers = discard_counts[Scyther] + discard_counts[Scizor_ex] + discard_counts[Duraludon] + discard_counts[Archaludon_ex] + discard_counts[Steven_Beldum] + discard_counts[Steven_Metang] + discard_counts[Steven_Metagross_ex]
                    lost_engine = discard_counts[Beldum] + discard_counts[Metang] + discard_counts[Genesect_ex]
                    lost_energy = discard_counts[Basic_Metal_Energy]
                    if lost_attackers or lost_engine:
                        score = 8500
                    elif lost_energy >= 1:
                        score = 6500
                    else:
                        score = -1

        elif o.type == OptionType.ATTACH:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if card is not None and pokemon is not None:
                if card.id == Basic_Metal_Energy:
                    score = 9000 + own_attach_target_score(pokemon, o.inPlayArea)
                elif card.id == Hero_Cape:
                    if pokemon.id == Steven_Metagross_ex:
                        score = 11200 + energy_count(pokemon) * 220
                    elif pokemon.id == Mega_Skarmory_ex:
                        score = 11000 + energy_count(pokemon) * 200
                    elif pokemon.id == Archaludon_ex:
                        score = 10800 + energy_count(pokemon) * 200
                    elif pokemon.id == Scizor_ex:
                        score = 10400 + energy_count(pokemon) * 200
                    elif pokemon.id == Genesect_ex:
                        score = 7800
                    else:
                        score = 100
                else:
                    score = 100

        elif o.type == OptionType.EVOLVE:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = 9000
            if card.id == Steven_Metagross_ex and pokemon.id == Steven_Metang:
                score += 2800
                if o.inPlayArea == AreaType.ACTIVE:
                    score += 400
            elif card.id == Steven_Metang and pokemon.id == Steven_Beldum:
                score += 2300
                if o.inPlayArea == AreaType.ACTIVE:
                    score -= 100
            elif card.id == Archaludon_ex and pokemon.id == Duraludon:
                score += 2500
                if o.inPlayArea == AreaType.ACTIVE:
                    score += 300
            elif card.id == Scizor_ex and pokemon.id == Scyther:
                score += 2200
                if o.inPlayArea == AreaType.ACTIVE:
                    score += 300
            elif card.id == Metang and pokemon.id == Beldum:
                score += 2000
                if o.inPlayArea == AreaType.ACTIVE:
                    score -= 100
            elif card.id == Dudunsparce and pokemon.id == Dunsparce:
                score += 800

        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if card is None:
                scores.append(score)
                continue
            if card.id == Metang and o.index not in used_metang:
                score = 32000
            elif card.id == Genesect_ex and not used_genesect:
                if (
                    field_counts[Metang] < field_counts[Beldum]
                    or field_counts[Scizor_ex] < field_counts[Scyther]
                    or field_counts[Archaludon_ex] < field_counts[Duraludon]
                    or field_counts[Steven_Metagross_ex] < field_counts[Steven_Metang]
                ):
                    score = 31500
                else:
                    score = 9000
            elif card.id == Archaludon_ex:
                score = 30000
            elif card.id == Steven_Metagross_ex:
                score = 30000
            elif card.id == Dudunsparce and not used_dudunsparce:
                score = 28000 if not has_ready_attacker or state.turn <= 3 else -1
            else:
                score = 1000

        elif o.type == OptionType.RETREAT:
            if active_id in (Scizor_ex, Archaludon_ex, Zamazenta, Steven_Metagross_ex, Mega_Skarmory_ex):
                score = -1
            elif has_ready_attacker:
                score = 7500
            else:
                score = -1

        elif o.type == OptionType.ATTACK:
            score = 1000
            if o.attackId == ATTACK_CROSS_BREAKER:
                score += 7600 if cross_breaker_can_ko_any else 3600
                if should_tank_with_steel_wing:
                    score -= 2600
            elif o.attackId == ATTACK_STEEL_WING:
                score += 6200 if should_tank_with_steel_wing else 2500
                if wounded(active):
                    score += 800
            elif o.attackId == ATTACK_ARCHALUDON_METAL_DEFENDER:
                score += 6900
            elif o.attackId == ATTACK_STEVEN_METAGROSS_METAL_STAMP:
                score += 7100
            elif o.attackId == ATTACK_ZAMAZENTA_STRONG_BASH:
                score += 7600 if opponent_big_active else 3000
            elif o.attackId == ATTACK_SONIC_RIPPER:
                score += 7200
                if boss_target and boss_target[0]:
                    score += 1200
            elif o.attackId == ATTACK_MAWILE_CALL_FOR_FAMILY:
                score += 7800 if needs_basic_setup and bench_free > 0 else 1200
            elif o.attackId == ATTACK_GENESECT_PROTECT_CHARGE:
                score += 3600
            elif o.attackId == ATTACK_DURALUDON_RAGING_HAMMER:
                score += 2500
            elif o.attackId == ATTACK_MAWILE_BITE:
                score += 1300
            elif o.attackId == ATTACK_BEAM:
                score += 500

        elif o.type == OptionType.END:
            score = 1

        scores.append(score)

    order = [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]

    if context == SelectContext.MAIN and order:
        o = select.option[order[0]]
        if o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if card is not None:
                if card.id == Metang:
                    used_metang.add(o.index)
                elif card.id == Genesect_ex:
                    used_genesect = True
                elif card.id == Dudunsparce:
                    used_dudunsparce = True

    max_count = int(select.maxCount or 0)
    min_count = int(select.minCount or 0)
    positives = [i for i in order if scores[i] > 0]
    chosen = positives[:max_count]
    if len(chosen) < min_count:
        for i in order:
            if i not in chosen:
                chosen.append(i)
            if len(chosen) >= min_count:
                break
    return chosen[:max_count]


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
