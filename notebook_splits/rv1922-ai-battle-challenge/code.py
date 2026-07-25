# Extracted from rv1922__ai-battle-challenge.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
import os, sys, glob, json, tarfile, subprocess, importlib

WORKDIR = "/kaggle/working"
os.makedirs(WORKDIR, exist_ok=True)
os.chdir(WORKDIR)

MAX_SUBMISSION_BYTES = int(197.7 * 1024 * 1024)  # 197.7 MiB hard limit
REQUIRED_DECK_SIZE = 60
MAX_COPIES = 4
BASIC_ENERGY_IDS = {2, 5}  # Basic Fire Energy, Basic Psychic Energy - exempt from the 4-copy cap

print("Working directory:", os.getcwd())

# %% [notebook cell 2]
CG_LIB_SEARCH = "/kaggle/input/**/sample_submission/sample_submission/cg"
DECK_REF_SEARCH = "/kaggle/input/**/sample_submission/sample_submission/deck.csv"

cg_lib_matches = glob.glob(CG_LIB_SEARCH, recursive=True)
deck_ref_matches = glob.glob(DECK_REF_SEARCH, recursive=True)

if cg_lib_matches:
    cg_src = cg_lib_matches[0]
    print(f"Found cg engine library at: {cg_src}")
else:
    cg_src = None
    print("cg-lib not found under /kaggle/input - expected if running locally without the "
          "Kaggle dataset attached. You'll need cg/ present before Step 6's import check "
          "and Step 8's packaging will work.")

if deck_ref_matches:
    print(f"Found sample deck.csv reference at: {deck_ref_matches[0]} (informational only - "
          "Step 3 builds our own deck.csv from an explicit, auditable card-count table).")
else:
    print("Sample deck.csv reference not found - not required, Step 3 builds our own.")

# %% [notebook cell 3]
# Explicit, auditable decklist: card_id -> copy count
DECKLIST = {
    119: 4,   # Dreepy
    120: 4,   # Drakloak
    121: 3,   # Dragapult ex
    140: 1,   # Fezandipiti ex
    184: 1,   # Latias ex
    235: 2,   # Budew
    1071: 1,  # Meowth ex
    1079: 2,  # Rare Candy
    1080: 1,  # Unfair Stamp
    1086: 4,  # Buddy Buddy Poffin
    1097: 2,  # Night Stretcher
    1120: 4,  # Crushing Hammer
    1121: 4,  # Ultra Ball
    1152: 3,  # Poke Pad
    1156: 1,  # Lucky Helmet
    1182: 3,  # Boss's Orders
    1198: 4,  # Crispin
    1210: 2,  # Brock's Scouting
    1227: 4,  # Lillie's Determination
    1256: 2,  # Team Rocket's Watchtower
    2: 4,     # Basic Fire Energy
    5: 4,     # Basic Psychic Energy
}

# %% [notebook cell 4]
def build_and_validate_deck(decklist: dict) -> list:
    deck = []
    for card_id, n in decklist.items():
        deck += [card_id] * n

    errors = []
    if len(deck) != REQUIRED_DECK_SIZE:
        errors.append(f"Deck has {len(deck)} cards, must be exactly {REQUIRED_DECK_SIZE}.")
    for card_id, n in decklist.items():
        if card_id not in BASIC_ENERGY_IDS and n > MAX_COPIES:
            errors.append(f"Card {card_id} has {n} copies, exceeds max of {MAX_COPIES}.")
    if any(not isinstance(c, int) for c in deck):
        errors.append("All card IDs must be integers.")

    if errors:
        raise ValueError("deck.csv validation FAILED:\n" + "\n".join(errors))
    return deck


deck = build_and_validate_deck(DECKLIST)
print(f"Deck validated: {len(deck)} cards, {len(DECKLIST)} unique card IDs.")

with open("deck.csv", "w") as f:
    f.write("\n".join(str(c) for c in deck))

# Re-read exactly the way main.py will read it, as a final end-to-end check
with open("deck.csv", "r") as f:
    reparsed = [int(x) for x in f.read().split("\n")[:REQUIRED_DECK_SIZE]]

assert reparsed == deck, "Round-trip mismatch between written and re-parsed deck.csv"
assert len(reparsed) == REQUIRED_DECK_SIZE
print("deck.csv written and round-trip verified.")

# %% [notebook cell 5]
# [IPython cell magic] %%writefile main.py
import os
import sys
from collections import defaultdict

from cg.api import (
    AreaType, CardType, Log, LogType, Observation, SelectContext,
    OptionType, Card, Pokemon, State, all_card_data, to_observation_class,
)

"""
Dragapult ex Deck - Advanced Level
Focuses on setting up multiple knockouts to take at least three Prize
cards in a single turn with its Phantom Dive attack.
"""

# ---------------------------------------------------------------------------
# Load deck.csv (works both locally and inside /kaggle_simulations/agent/)
# ---------------------------------------------------------------------------
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path

with open(file_path, "r") as file:
    csv = file.read().split("\n")

my_deck = []
for i in range(60):
    my_deck.append(int(csv[i]))

# Load all card metadata from the API's helper function
all_card = all_card_data()
# Lookup table: cardId -> card data
card_table = {c.cardId: c for c in all_card}

# ---------------------------------------------------------------------------
# Decklist (card IDs, quantities are informational / enforced by deck.csv)
# ---------------------------------------------------------------------------
Dreepy = 119
Drakloak = 120
Dragapult_ex = 121
Fezandipiti_ex = 140
Latias_ex = 184
Budew = 235
Meowth_ex = 1071
Rare_Candy = 1079
Unfair_Stamp = 1080
Buddy_Buddy_Poffin = 1086
Night_Stretcher = 1097
Crushing_Hammer = 1120
Ultra_Ball = 1121
Poke_Pad = 1152
Lucky_Helmet = 1156
Boss_Orders = 1182
Crispin = 1198
Brock_Scouting = 1210
Lillie_Determination = 1227
Team_Rocket_Watchtower = 1256
Basic_Fire_Energy = 2
Basic_Psychic_Energy = 5

UNNECESSARY = -10000000


class AttackPlan:
    attack: int = 0
    counter: list = []


bench_attacker = False
can_switch = False
can_attack = False
can_main_attack = False
can_energy_attach = False
use_support = 0

pre_turn_log = []
current_turn_log = []
prize = []
card_counts = defaultdict(int)
serial_set = set()

plan_a = AttackPlan()
plan_b = AttackPlan()


def no_damage_dex(cid: int) -> bool:
    """Checks if the defending Pokemon has innate immunity to Phantom Dive."""
    # Drednaw, Milotic ex, Sylveon, Crustle
    return cid in (158, 207, 330, 345)


def no_damage_counter(pokemon) -> bool:
    """Checks if a target blocks placement of Phantom Dive's bench damage counters."""
    # Poltchageist, Empoleon ex, Skeledirge, Milotic ex, Misty's Magikarp, Antique Cover Fossil
    if pokemon.id in (28, 199, 203, 207, 362, 1136):
        return True
    for card in pokemon.energyCards:
        # Mist Energy, Rock Fighting Energy
        if card.id in (11, 20):
            return True
    return False


def prize_count(pokemon, is_attack_damage: bool) -> int:
    """How many Prize cards a Pokemon yields on KO, factoring in modifiers."""
    data = card_table[pokemon.id]
    count = 3 if getattr(data, "megaEx", False) else 2 if getattr(data, "ex", False) else 1
    if is_attack_damage:
        for card in pokemon.energyCards:
            if card.id == 12:  # Legacy Energy
                count -= 1
        for card in pokemon.tools:
            if card.id == 1172 and "Lillie" in data.name:  # Lillie's Pearl
                count -= 1
    return max(0, count)


def pokemon_score(pokemon, is_attack_damage: bool) -> int:
    """Heuristic value of targeting a specific opposing Pokemon."""
    data = card_table[pokemon.id]
    score = prize_count(pokemon, is_attack_damage) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if getattr(data, "stage2", False):
        score += 250
    elif getattr(data, "stage1", False):
        score += 130

    cid = pokemon.id
    # Noctowl, Fan Rotom, Archaludon ex, Meowth ex
    if cid in (173, 174, 190, 1071):
        score -= 200
    if cid == 112 and len(pokemon.energies) >= 1:  # Munkidori
        score += 300

    score += pokemon.hp
    return score


def add_card_count(card, my_index: int):
    if card is None:
        return
    if isinstance(card, Pokemon) or card.playerIndex == my_index:
        if card.serial not in serial_set:
            card_counts[card.id] -= 1
            serial_set.add(card.serial)
    if isinstance(card, Pokemon):
        for c in card.energyCards:
            add_card_count(c, my_index)
        for c in card.tools:
            add_card_count(c, my_index)
        for c in card.preEvolution:
            add_card_count(c, my_index)


def set_card_counts(obs, my_index: int):
    card_counts.clear()
    serial_set.clear()
    for cid in my_deck:
        card_counts[cid] += 1

    state = obs.current
    my_state = state.players[my_index]
    for card in my_state.hand:
        add_card_count(card, my_index)
    for card in my_state.discard:
        add_card_count(card, my_index)
    for card in my_state.bench:
        add_card_count(card, my_index)
    for card in my_state.active:
        add_card_count(card, my_index)
    for card in state.stadium:
        add_card_count(card, my_index)
    if state.looking is not None:
        for card in state.looking:
            add_card_count(card, my_index)
    add_card_count(obs.select.effect, my_index)


def get_card(obs, area, index: int, player_index: int):
    """Safely extract a Card or Pokemon object from a given zone."""
    ps = obs.current.players[player_index]
    if area == AreaType.DECK:
        return obs.select.deck[index]
    if area == AreaType.HAND:
        return ps.hand[index]
    if area == AreaType.DISCARD:
        return ps.discard[index]
    if area == AreaType.ACTIVE:
        return ps.active[index]
    if area == AreaType.BENCH:
        return ps.bench[index]
    if area == AreaType.PRIZE:
        return ps.prize[index]
    if area == AreaType.STADIUM:
        return obs.current.stadium[index]
    if area == AreaType.LOOKING:
        return obs.current.looking[index]
    return None


def main_option_proc(obs, damage: int):
    """Precompute the best attack / bench-damage-counter distribution for this turn."""
    state = obs.current
    select = obs.select
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    global can_switch, can_attack, can_main_attack, can_energy_attach

    can_switch = False
    can_attack = False
    can_main_attack = False
    can_energy_attach = False

    for o in select.option:
        if o.type == OptionType.RETREAT:
            can_switch = True
        elif o.type == OptionType.ATTACK:
            can_attack = True
            if o.attackId == 154:  # Phantom Dive
                can_main_attack = True

    plan_a.attack = -1
    plan_b.attack = -1
    if not can_main_attack and not (bench_attacker and can_switch):
        return

    cards = [op_state.active[0]]
    for pokemon in op_state.bench:
        cards.append(pokemon)

    # Small combinatorial search: which subset of bench targets can we hit
    # with the fixed 60-damage counter pool from Phantom Dive?
    counter_indices = []
    ci = [0]
    remain_damage = 60
    while ci:
        index = ci[-1]
        hp = cards[index].hp
        if remain_damage >= hp:
            counter_indices.append(ci.copy())
            if index < len(cards) - 1:
                remain_damage -= hp
                ci.append(index + 1)
                continue
        if index == len(cards) - 1:
            ci.pop()
            if ci:
                remain_damage += cards[ci[-1]].hp
        if ci:
            ci[-1] += 1
    counter_indices.append([])

    remain_prize = len(my_state.prize)
    plan_score = 0
    for i, pokemon in enumerate(cards):
        base_prize_count = 0
        base_score = pokemon_score(pokemon, True)
        active_damage = 0 if no_damage_dex(pokemon.id) else damage
        if pokemon.hp <= active_damage:
            base_prize_count += prize_count(pokemon, True)
        else:
            base_score *= active_damage / pokemon.hp

        max_score = base_score
        best_ci = []
        if remain_prize <= base_prize_count:
            max_score = 50000
        else:
            for indices in counter_indices:
                if i in indices:
                    continue
                prz = base_prize_count
                score = base_score
                for index in indices:
                    prz += prize_count(cards[index], False)
                    score += pokemon_score(cards[index], False)
                if remain_prize <= prz:
                    score = 50000
                else:
                    if prz >= 2:
                        if remain_prize <= 4:
                            score -= 1200
                    elif prz == 1:
                        score -= 300
                    else:
                        score += 1200
                if max_score < score:
                    max_score = score
                    best_ci = indices

        if plan_score < max_score:
            plan_score = max_score
            plan_a.attack = i
            plan_a.counter = best_ci

        if i == 0:
            plan_b.attack = plan_a.attack
            plan_b.counter = plan_a.counter


def agent(obs_dict: dict) -> list:
    """Main entry point required by the competition.

    Returns a list of option indices, 0 <= index < len(obs.select.option),
    length within [obs.select.minCount, obs.select.maxCount], no duplicates.
    """
    obs = to_observation_class(obs_dict)

    # --- Mandatory: initial deck selection ---
    if obs.select is None:
        return my_deck

    global pre_turn_log, current_turn_log, bench_attacker, use_support

    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]

    if state.turn == 0:
        prize.clear()
        pre_turn_log.clear()
        current_turn_log.clear()
    else:
        for log in obs.logs:
            current_turn_log.append(log)
            if log.type == LogType.TURN_END:
                pre_turn_log = current_turn_log
                current_turn_log = []

    pre_ko = False
    no_item = False
    for log in pre_turn_log:
        if log.type == LogType.ATTACK:
            if log.attackId == 323:  # Itchy Pollen
                no_item = True
        elif log.type == LogType.MOVE_CARD:
            if (log.playerIndex == my_index
                    and log.fromArea in (AreaType.BENCH, AreaType.ACTIVE)
                    and log.toArea == AreaType.DISCARD):
                pre_ko = True

    if select.deck is not None:
        set_card_counts(obs, my_index)
        for card in select.deck:
            card_counts[card.id] -= 1
        prize.clear()
        for cid, cnt in card_counts.items():
            for _ in range(cnt):
                prize.append(cid)

    set_card_counts(obs, my_index)
    for cid in prize:
        card_counts[cid] -= 1
    deck_counts = card_counts

    prize_diff = len(my_state.prize) - len(op_state.prize)

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    discard_counts = defaultdict(int)

    active_id = 0
    bench_attacker = False
    can_evolve_dreepy = False
    evolve_dreepy_count = 0
    can_evolve_drakloak = False
    damage = 200

    for card in my_state.active:
        if card is None:
            continue
        active_id = card.id
        field_counts[card.id] += 1
        if not card.appearThisTurn:
            if card.id == Dreepy:
                can_evolve_dreepy = True
                evolve_dreepy_count += 1
            elif card.id == Drakloak:
                can_evolve_drakloak = True

    for card in my_state.bench:
        field_counts[card.id] += 1
        if not card.appearThisTurn:
            if card.id == Dreepy:
                can_evolve_dreepy = True
                evolve_dreepy_count += 1
            elif card.id == Drakloak:
                can_evolve_drakloak = True
        if card.id == Dragapult_ex and len(card.energies) >= 2:
            bench_attacker = True

    main_pokemon_count = field_counts[Dreepy] + field_counts[Drakloak] + field_counts[Dragapult_ex]
    no_more_dex = field_counts[Dragapult_ex] * 2 >= len(op_state.prize)

    stadium_id = 0
    for card in state.stadium:
        stadium_id = card.id

    support_count = 0
    for card in my_state.discard:
        discard_counts[card.id] += 1

    def attach_score(attach_id, pokemon, active):
        energy_count = len(pokemon.energies)
        if card_table[attach_id].cardType == CardType.TOOL:
            score = 60000
            if active:
                score += 1000
            return score

        if pokemon.id == Budew:
            return -1
        if pokemon.id in (Meowth_ex, Fezandipiti_ex, Latias_ex):
            if active and not can_switch and not my_state.asleep and not my_state.paralyzed:
                return 22000 if (bench_attacker or field_counts[Budew] >= 1) else 18000
            return -1

        if active and can_main_attack:
            return -1

        score = 20000
        if energy_count >= 2:
            if active and not can_switch and not my_state.asleep and not my_state.paralyzed:
                score += 200
            else:
                return -1
        elif energy_count == 1:
            if attach_id == pokemon.energyCards[0].id:
                return -1
            if pokemon.id == Dragapult_ex:
                score += 250
            elif pokemon.id == Dreepy:
                score -= 150
            else:
                score -= 200
            if active:
                score += 200
        else:
            if active:
                if bench_attacker:
                    score += 400
            else:
                if pokemon.id == Dragapult_ex:
                    score += 150
                elif pokemon.id == Dreepy:
                    score += 100
                else:
                    score += 50
                if bench_attacker:
                    score -= 200

        if no_more_dex and pokemon.id in (Dreepy, Drakloak):
            score -= 500
        return score

    def hand_score(cid, ignore_count):
        score = 0
        if cid == Dreepy:
            score = 1000 if main_pokemon_count >= 3 else 18000
        elif cid == Drakloak:
            score = 20000 if can_evolve_dreepy else 3000
        elif cid == Dragapult_ex:
            if no_more_dex:
                score = UNNECESSARY
            elif can_evolve_dreepy and hand_counts[Rare_Candy] >= 1 and not no_item:
                score = 40000
            elif can_evolve_drakloak:
                if field_counts[cid] == 0:
                    score = 30000
                elif field_counts[cid] == 1:
                    score = 10000
                else:
                    score = 50
            else:
                score = 50 if field_counts[cid] >= 2 else 2000
        elif cid == Fezandipiti_ex:
            if pre_ko:
                score = 50000
            elif prize_diff <= -2:
                score = 5
            elif len(op_state.prize) == 1:
                score = UNNECESSARY
        elif cid == Latias_ex:
            if active_id in (Fezandipiti_ex, Meowth_ex, Dreepy):
                score = 28000 if (field_counts[Drakloak] + field_counts[Dragapult_ex] == 0) else 15000
            else:
                score = 10
        elif cid == Budew:
            if field_counts[cid] + field_counts[Drakloak] + field_counts[Dragapult_ex] >= 1:
                score = UNNECESSARY
            elif state.turn >= 2:
                score = 30000
        elif cid == Meowth_ex:
            if support_count > hand_counts[Boss_Orders] or stadium_id == Team_Rocket_Watchtower:
                score = 5
            elif state.supporterPlayed:
                score = 40
            else:
                score = 35000
        elif cid == Rare_Candy:
            if no_more_dex:
                score = UNNECESSARY
            elif can_evolve_dreepy and hand_counts[Dragapult_ex] >= 1:
                score = 40000
        elif cid == Unfair_Stamp:
            if pre_ko:
                score = 80000
            elif len(op_state.prize) == 1:
                score = UNNECESSARY
            else:
                score = 80
        elif cid == Buddy_Buddy_Poffin:
            count = deck_counts[Dreepy]
            if count == 0:
                score = UNNECESSARY
            else:
                if state.turn <= 2 and field_counts[Budew] == 0 and deck_counts[Budew] >= 1:
                    count += 1
                if count >= 2:
                    score = 35000
        elif cid == Night_Stretcher:
            for i in discard_counts:
                if discard_counts[i] >= 1:
                    ctype = card_table[i].cardType
                    if ctype == CardType.POKEMON or ctype == CardType.BASIC_ENERGY:
                        score = max(score, hand_score(i, ignore_count))
        elif cid == Crushing_Hammer:
            score = 20
        elif cid == Ultra_Ball:
            score = 70 if (main_pokemon_count <= 2 or field_counts[Dreepy] >= 1) else 5
        elif cid == Poke_Pad:
            score = max(hand_score(Dreepy, ignore_count), hand_score(Drakloak, ignore_count))
        elif cid == Lucky_Helmet:
            score = 15
        elif cid == Boss_Orders:
            if plan_a.attack > 0:
                score = 60000
        elif cid == Crispin:
            if not ignore_count or support_count == 0:
                if deck_counts[Basic_Fire_Energy] == 0 or deck_counts[Basic_Psychic_Energy] == 0:
                    score = 10
                if not can_main_attack and not bench_attacker and field_counts[Dragapult_ex] >= 1:
                    score = 55000
                else:
                    score = 25000
        elif cid == Brock_Scouting:
            if not ignore_count or support_count == 0:
                if state.turn == 2 and field_counts[Budew] + field_counts[Latias_ex] == 0:
                    score = 50000
                else:
                    score = 30000
        elif cid == Lillie_Determination:
            if not ignore_count or support_count == 0:
                score = 45000
        elif cid == Team_Rocket_Watchtower:
            if stadium_id != 0 and stadium_id != Team_Rocket_Watchtower:
                score = 4000
        elif cid in (Basic_Fire_Energy, Basic_Psychic_Energy):
            if can_main_attack and (len(op_state.prize) <= 2 or (bench_attacker and len(op_state.prize) <= 4)):
                score = UNNECESSARY
            else:
                max_score = -10000
                for pokemon in my_state.active:
                    if pokemon is None:
                        continue
                    max_score = max(max_score, attach_score(cid, pokemon, True))
                for pokemon in my_state.bench:
                    max_score = max(max_score, attach_score(cid, pokemon, False))
                score = max_score - 5000
                if can_main_attack or bench_attacker:
                    score /= 10

        if not ignore_count and hand_counts[cid] > 0:
            if cid == Drakloak and hand_counts[cid] < evolve_dreepy_count:
                score -= 10
            elif cid == Dreepy:
                score -= 100
            else:
                score -= 100000

        return score

    if context == SelectContext.MAIN:
        main_option_proc(obs, damage)
        use_support = 0
        if not state.supporterPlayed:
            support_score = 0
            for o in select.option:
                if o.type == OptionType.PLAY:
                    card = get_card(obs, AreaType.HAND, o.index, state.yourIndex)
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        score = hand_score(card.id, True)
                        if support_score < score:
                            support_score = score
                            use_support = card.id

    hand_scores = []
    negative_hand_count = 0
    for card in my_state.hand:
        score = hand_score(card.id, False)
        hand_scores.append(score)
        if score < 0:
            negative_hand_count += 1
        hand_counts[card.id] += 1
        if card_table[card.id].cardType == CardType.SUPPORTER and card.id != Boss_Orders:
            support_count += 1

    no_draw = my_state.deckCount <= 8
    do_switch = not can_main_attack and (
        bench_attacker or (active_id != Budew and field_counts[Budew] >= 1 and state.turn >= 2)
    )
    effect_card_id = 0 if select.effect is None else select.effect.id
    context_card_id = 0 if select.contextCard is None else select.contextCard.id

    scores = []
    for o in select.option:
        score = 0
        if o.type == OptionType.NUMBER:
            score = o.number
        elif o.type == OptionType.YES:
            score = -1 if context == SelectContext.IS_FIRST else 1
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card is not None:
                energy_count = len(card.energies) if isinstance(card, Pokemon) else 0
                hp = card.hp if isinstance(card, Pokemon) else 0

                if context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE, SelectContext.SETUP_ACTIVE_POKEMON):
                    if o.playerIndex == my_index:
                        if card.id == Dreepy:
                            score += 10000
                        elif card.id == Drakloak:
                            score += 20000 if energy_count >= 1 else -10000
                        elif card.id == Dragapult_ex:
                            score += 50000
                        elif card.id == Budew:
                            if context != SelectContext.SWITCH:
                                score += 100000
                            elif not bench_attacker:
                                score += 30000
                        elif card.id == Fezandipiti_ex:
                            score -= 1000
                        elif card.id == Meowth_ex:
                            score -= 2000
                    else:
                        if plan_a.attack == o.index + 1:
                            score += 100000
                    score += energy_count * 1000
                    score += hp
                elif context == SelectContext.SETUP_BENCH_POKEMON:
                    if my_index == state.firstPlayer or card.id != Dreepy:
                        score = -1
                elif context in (SelectContext.TO_BENCH, SelectContext.TO_HAND):
                    score = hand_score(card.id, False)
                    hand_counts[card.id] += 1
                    if effect_card_id == Crispin:
                        score = 100000 - hand_score(card.id, True)
                elif context == SelectContext.DISCARD:
                    hand_counts[card.id] -= 1
                    if card_table[card.id].cardType == CardType.SUPPORTER:
                        support_count -= 1
                    score = -hand_score(card.id, False)
                elif context in (SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY):
                    if hp > 0:
                        score = 100000 - 10 * hp + pokemon_score(card, False)
                        if context == SelectContext.DAMAGE_COUNTER:
                            if 210 <= hp <= 230:
                                score += 20000 + hp * 20
                                if o.area == AreaType.ACTIVE:
                                    score += 10000
                            elif 40 <= hp <= 90:
                                score += 10000 + hp * 20
                            elif hp <= 30:
                                score += -10000 + hp * 20
                            if card.id in (133, 351):
                                score += 30000
                        else:
                            index = o.index + 1
                            if index in plan_b.counter:
                                score += 100000
                            else:
                                remain_damage = select.remainDamageCounter * 10
                                if 210 <= hp <= 200 + remain_damage:
                                    score += 30000
                                elif 20 <= hp <= 60 + remain_damage:
                                    score += 10000
                                elif hp == 10:
                                    score -= 100000
                        if no_damage_counter(card):
                            score = -1
                elif context == SelectContext.ATTACH_FROM:
                    score = attach_score(context_card_id, card, o.area == AreaType.ACTIVE)
                    if card.id == Dragapult_ex:
                        score += 200
        elif o.type in (OptionType.ENERGY_CARD, OptionType.ENERGY):
            if o.playerIndex != state.yourIndex:
                score = 20 if o.area == AreaType.BENCH else 10
                card = get_card(obs, o.area, o.index, o.playerIndex)
                if card_table[card.id].cardType == CardType.SPECIAL_ENERGY:
                    score += 1
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            card_score = hand_scores[o.index]
            if card.id == Dreepy:
                score = 51000
            elif card.id == Fezandipiti_ex:
                score = 53000 if card_score > 0 else -1
            elif card.id == Latias_ex:
                score = 51000 if active_id not in (Drakloak, Dragapult_ex) else -1
            elif card.id == Budew:
                score = 52000 if (field_counts[Budew] == 0 and field_counts[Dragapult_ex] == 0) else -1
            elif card.id == Meowth_ex:
                if state.supporterPlayed or stadium_id == Team_Rocket_Watchtower:
                    score = -1
                elif support_count == 0:
                    score = 50000
                elif support_count == hand_counts[Boss_Orders] and not plan_a.attack <= 0:
                    score = 50000
                else:
                    score = -1
            elif card.id == Rare_Candy:
                score = -1 if no_more_dex else 75000
            elif card.id == Unfair_Stamp:
                score = 15000
            elif card.id == Night_Stretcher:
                score = 42000 if card_score >= 18000 else -1
            elif card.id == Crushing_Hammer:
                score = 40000
            elif card.id == Boss_Orders:
                score = 35000 if card.id == use_support else -1
            elif card.id == Lillie_Determination:
                score = 14000 if card.id == use_support else -1
            elif card.id == Team_Rocket_Watchtower:
                score = 80000 if (stadium_id > 0 or state.turn == 1) else -1
            elif no_draw:
                score = -1
            elif card.id == Buddy_Buddy_Poffin:
                score = 46000 if deck_counts[Dreepy] > 0 else -1
            elif card.id == Ultra_Ball:
                score = 44000 if negative_hand_count >= 2 else -1
            elif card.id == Poke_Pad:
                score = 45000 if (deck_counts[Dreepy] + deck_counts[Drakloak] > 0) else -1
            elif card.id in (Crispin, Brock_Scouting):
                score = 35000 if card.id == use_support else -1
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, o.area, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score = attach_score(card.id, pokemon, o.inPlayArea == AreaType.ACTIVE)
        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            score += len(pokemon.energies)
            if pokemon.id == Dreepy:
                score += 30000
            elif field_counts[Dragapult_ex] >= 2 or (field_counts[Dragapult_ex] == 1 and len(op_state.prize) <= 2):
                score = -1
            else:
                score += 70000
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if no_draw:
                score = -1
            elif card.id == 1267:  # Lumiose City
                score = 1
            else:
                score = 40000
        elif o.type == OptionType.RETREAT:
            score = 10000 if do_switch else -1
        elif o.type == OptionType.ATTACK:
            score = o.attackId

        scores.append(score)

    # --- Select in descending order of score, respecting min/maxCount ---
    output = []
    if scores:
        sorted_scores = sorted(enumerate(scores), key=lambda x: x[1], reverse=True)
        for i in range(select.maxCount):
            idx, sc = sorted_scores[i]
            if (sc >= 0
                    or select.minCount > i
                    or context not in (SelectContext.TO_BENCH, SelectContext.SETUP_BENCH_POKEMON)):
                output.append(idx)

    # --- Strict guideline: never return an invalid action list ---
    if len(output) < select.minCount:
        legal_all = list(range(len(select.option)))
        for idx in legal_all:
            if idx not in output:
                output.append(idx)
            if len(output) >= select.minCount:
                break
    output = output[: select.maxCount]

    return output

# %% [notebook cell 6]
# [IPython cell magic] %%writefile requirements.txt
# No third-party Python packages are required by the agent.

# %% [notebook cell 7]
import py_compile

py_compile.compile("main.py", doraise=True)
print("main.py: syntax OK")

if cg_src is not None and not os.path.exists("cg"):
    import shutil
    shutil.copytree(cg_src, "cg")
    print(f"Copied cg engine library from {cg_src} -> ./cg")

if not os.path.isdir("cg"):
    print("WARNING: cg package not staged in the working directory. "
          "The import check and any local episode run below will fail until it's present. "
          "This does NOT block packaging in Step 8, but you should resolve it before trusting "
          "any local test results.")
else:
    sys.path.insert(0, os.getcwd())
    if "main" in sys.modules:
        importlib.reload(sys.modules["main"])
    import main as agent_module

    assert hasattr(agent_module, "agent"), "main.py must define a top-level agent function"
    assert callable(agent_module.agent), "agent must be callable"
    print("main.py imported and exposes a callable agent(obs_dict).")

    # Build a genuine initial observation from the real engine instead of a
    # hand-fabricated dict, since Observation requires 'logs' and 'current'
    # in addition to 'select'.
    deck_selection_response = None
    try:
        from kaggle_environments import make

        _probe_env = make("pokemon-tcg", configuration={"seed": 0}, debug=False)
        _initial_obs = _probe_env.state[0].observation
        deck_selection_response = agent_module.agent(dict(_initial_obs))
    except ImportError:
        print("kaggle_environments is not installed - cannot construct a fully valid "
              "Observation locally. Skipping the deck-selection call check here; it will "
              "still be exercised by Step 7 below (if kaggle_environments is installed there) "
              "and by the platform's own Validation Episode on upload.")
    except Exception as e:
        print(f"Could not obtain a real initial observation to test with: {e!r}")
        print("Skipping the deck-selection call check here; it will still be exercised by "
              "Step 7 below and by the platform's Validation Episode on upload.")

    if deck_selection_response is not None:
        assert isinstance(deck_selection_response, list), "agent() must return a list"
        assert len(deck_selection_response) == REQUIRED_DECK_SIZE, (
            f"Deck-selection response has {len(deck_selection_response)} cards, expected "
            f"{REQUIRED_DECK_SIZE}"
        )
        assert all(isinstance(c, int) for c in deck_selection_response), "All deck entries must be int"
        print("agent(initial_observation) correctly returns the 60-card deck.")

    print("Static sanity checks passed.")

# %% [notebook cell 8]
try:
    from kaggle_environments import make

    env = make("pokemon-tcg", configuration={"seed": 42}, debug=True)
    steps = env.run([agent_module.agent, agent_module.agent])

    errored = False
    for step in steps:
        for player_state in step:
            status = player_state.get("status", "ACTIVE")
            if status not in ("ACTIVE", "DONE"):
                errored = True
                print(f"Non-terminal error status encountered: {player_state}")

    if not errored:
        print(f"Local self-play episode completed without errors ({len(steps)} steps).")
        with open("replay.json", "w") as f:
            json.dump(env.toJSON(), f)
        print("Replay saved to replay.json for inspection in the Kaggle Replay Viewer.")
    else:
        print("Local self-play episode reported an error status above - inspect before "
              "submitting. Do not proceed to Step 8 until this is resolved.")
except ImportError:
    print("kaggle_environments is not installed in this environment - skipping the local "
          "episode run. This is fine: the platform will run an equivalent Validation Episode "
          "automatically on upload. Install with pip install kaggle-environments to enable "
          "this check locally.")
except Exception as e:
    print(f"Local episode run failed with: {e!r}")
    print("Resolve this before submitting - a failure here will very likely also fail the "
          "platform's Validation Episode and mark the submission as Error.")

# %% [notebook cell 9]
SUBMISSION_PATH = "submission.tar.gz"

if os.path.exists(SUBMISSION_PATH):
    os.remove(SUBMISSION_PATH)

with tarfile.open(SUBMISSION_PATH, "w:gz") as tar:
    tar.add("main.py", arcname="main.py")
    tar.add("deck.csv", arcname="deck.csv")
    if os.path.isdir("cg"):
        tar.add("cg", arcname="cg")
    else:
        print("WARNING: cg/ not found - packaging without it. The submission will fail its "
              "Validation Episode on import. Resolve Step 6's warning before uploading.")

print(f"Wrote {SUBMISSION_PATH}")
