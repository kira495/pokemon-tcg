# Extracted from rauffauzanrambe__mega-pokemon-reinforcement-ai-battle.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
# [IPython cell magic] %%writefile main.py
import os
import sys
from collections import defaultdict

from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

"""
Mega Lucario ex Deck - Upgraded Edition
Optimized decision logic, hand-size dynamic scoring, and safety guards.
"""

# Load deck.csv in the dataset
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().split("\n")
my_deck = []
for i in range(60):
    my_deck.append(int(csv[i]))

# Fetch card metadata database and create an ID-to-Card lookup table
all_card = all_card_data()
card_table = {c.cardId:c for c in all_card}

# Decklist constants
Makuhita = 673  
Hariyama = 674  
Lunatone = 675  
Solrock = 676  
Riolu = 677  
Mega_Lucario_ex = 678  
Dusk_Ball = 1102  
Switch = 1123  
Premium_Power_Pro = 1141  
Fighting_Gong = 1142  
Poke_Pad = 1152  
Hero_Cape = 1159  
Boss_Orders = 1182  
Carmine = 1192  
Lillie_Determination = 1227  
Gravity_Mountain = 1252  
Basic_Fighting_Energy = 6  


class AttackPlan:
    attacker = -1
    target = -1
    attack_index = -1
    remain_hp = -1
    energy = False


plan = AttackPlan()
pre_turn = 0
ability_used = False


def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    """Helper function to safely extract a Card or Pokemon object from specific zones with boundary checks."""
    ps = obs.current.players[player_index]
    try:
        match area:
            case AreaType.DECK:
                return obs.select.deck[index] if obs.select and obs.select.deck else None
            case AreaType.HAND:
                return ps.hand[index] if index < len(ps.hand) else None
            case AreaType.DISCARD:
                return ps.discard[index] if index < len(ps.discard) else None
            case AreaType.ACTIVE:
                return ps.active[index] if index < len(ps.active) else None
            case AreaType.BENCH:
                return ps.bench[index] if index < len(ps.bench) else None
            case AreaType.PRIZE:
                return ps.prize[index] if index < len(ps.prize) else None
            case AreaType.STADIUM:
                return obs.current.stadium[index] if index < len(obs.current.stadium) else None
            case AreaType.LOOKING:
                return obs.current.looking[index] if index < len(obs.current.looking) else None
            case _:
                return None
    except IndexError:
        return None


def prize_count(pokemon: Pokemon) -> int:
    """Calculates how many Prize cards a Pokémon yields upon being Knocked Out."""
    data = card_table.get(pokemon.id)
    if not data:
        return 1
    count = 3 if data.megaEx else 2 if data.ex else 1
    for card in pokemon.energyCards:
        if card.id == 12:  # Legacy Energy
            count -= 1
    for card in pokemon.tools:
        if card.id == 1172 and "Lillie" in data.name:  
            count -= 1
    return max(0, count)


def pokemon_score(pokemon: Pokemon) -> int:
    """Heuristically evaluates the tactical worth of targeting an opponent's Pokémon."""
    data = card_table.get(pokemon.id)
    if not data:
        return pokemon.hp
    
    score = prize_count(pokemon) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130
        
    id = pokemon.id
    if id in [173, 174, 190, 1071]: # Utility support targets
        score -= 200
    if id == 112 and len(pokemon.energies) >= 1:  # Munkidori priority
        score += 300
    score += pokemon.hp
    return score


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck
        
    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]
    my_prize = len(my_state.prize)

    global plan, pre_turn, ability_used
    if pre_turn != state.turn:
        pre_turn = state.turn
        plan = AttackPlan()
        ability_used = False
            
    field_counts = defaultdict(int)  
    hand_counts = defaultdict(int)  
    discard_counts = defaultdict(int)  

    attacker1 = False
    attacker2 = False
    
    # Active & Bench Analysis
    my_cards = [p for p in my_state.active if p is not None]
    bench_cards = [p for p in my_state.bench if p is not None]
    total_bench_count = len(bench_cards)
    my_cards.extend(bench_cards)

    for card in my_cards:
        field_counts[card.id] += 1
        if card.id in [Makuhita, Hariyama] and len(card.energies) >= 3:
            attacker2 = True
        elif card.id in [Riolu, Mega_Lucario_ex] and len(card.energies) >= 2:
            interactive = True

    for card in my_state.hand:
        hand_counts[card.id] += 1
    for card in my_state.discard:
        discard_counts[card.id] += 1

    stadium_id = state.stadium[0].id if state.stadium else 0
            
    can_attack = False
    if context == SelectContext.MAIN:
        can_switch = False
        can_op_switch = False
        can_use_mega_brave = False
        for o in select.option:
            if o.type == OptionType.PLAY:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card and card.id == Switch:
                    can_switch = True
                elif card and card.id == Boss_Orders:
                    can_op_switch = True
            elif o.type == OptionType.EVOLVE:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card and card.id == Hariyama:
                    can_op_switch = True
            elif o.type == OptionType.RETREAT:
                can_switch = True
            elif o.type == OptionType.ATTACK:
                can_attack = True
                if o.attackId == 983:  
                    can_use_mega_brave = True
        
        op_cards = [p for p in op_state.active if p is not None]
        op_cards.extend([p for p in op_state.bench if p is not None])

        if state.turn >= 2:
            best_score = -1
            for i, my_pokemon in enumerate(my_cards):
                if i != 0 and not can_switch:
                    break
                for a in range(2):
                    energy_required = 0
                    base_damage = 0
                    base_score = 0
                    if my_pokemon.id == Mega_Lucario_ex:
                        if a == 0:
                            energy_required = 1
                            base_damage = 130
                            base_score += 60 * min(3, discard_counts[Basic_Fighting_Energy])
                        else:
                            energy_required = 2
                            base_damage = 270
                        if my_prize in [2, 3]:
                            base_score -= 500
                    elif a == 1:
                        break
                    elif my_pokemon.id == Hariyama:
                        energy_required = 3
                        base_damage = 210
                    elif my_pokemon.id == Makuhita:
                        has_evolve_option = any(o.type == OptionType.EVOLVE and (o.inPlayIndex + (1 if o.inPlayArea == AreaType.BENCH else 0)) == i for o in select.option)
                        if not has_evolve_option:
                            break
                        base_score -= 100
                        energy_required = 3
                        base_damage = 210
                    elif my_pokemon.id == Solrock and field_counts[Lunatone] >= 1:
                        energy_required = 1
                        base_damage = 70
                    
                    if base_damage <= 0:
                        continue
                    
                    more_energy = False
                    energy_count = len(my_pokemon.energies)
                    if a == 1 and i == 0 and energy_count >= 2 and not can_use_mega_brave:
                        break
                    if energy_count < energy_required:
                        if hand_counts[Basic_Fighting_Energy] >= 1 and not state.energyAttached:
                            energy_count += 1
                            if energy_count < energy_required:
                                continue
                            else:
                                more_energy = True
                        else:
                            continue

                    for j, op_pokemon in enumerate(op_cards):
                        if j != 0 and not can_op_switch:
                            break
                        damage = base_damage
                        data = card_table.get(op_pokemon.id)
                        if data:
                            if data.weakness == EnergyType.FIGHTING:
                                damage *= 2
                            elif data.resistance == EnergyType.FIGHTING:
                                damage -= 30
                        
                        prize = 0
                        score = pokemon_score(op_pokemon)
                        if op_pokemon.hp <= damage:
                            prize = prize_count(op_pokemon)
                        else:
                            score *= damage / op_pokemon.hp
                        score += base_score
                            
                        if len(op_state.prize) <= prize:
                            score = 50000
                        
                        if i == 0: score += 220
                        if j == 0: score += 300
                        score += energy_count
                        if best_score < score:
                            best_score = score
                            plan.attacker = i
                            plan.target = j
                            plan.attack_index = a
                            plan.remain_hp = op_pokemon.hp - damage
                            plan.energy = more_energy
    
    def energy_score(pokemon: Pokemon, active: bool) -> int:
        energy_count = len(pokemon.energies)
        score = 8000
        if active: score += 10
        if pokemon.id in [Makuhita, Hariyama]:
            if pokemon.id == Hariyama: score += 1
            if energy_count < 3: score += 100
            if attacker2: score -= 50
        elif pokemon.id == Lunatone:
            score -= 100
        elif pokemon.id == Solrock:
            score += 20 if energy_count < 1 else -100
        elif pokemon.id in [Riolu, Mega_Lucario_ex]:
            if pokemon.id == Mega_Lucario_ex: score += 1
            if energy_count < 2: score += 100
            if attacker1: score -= 50
        return score

    scores = []  
    for o in select.option:
        score = 0  
        if o.type == OptionType.NUMBER:
            score = o.number  
        elif o.type == OptionType.YES:
            score = 1  
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card is not None:
                energy_count = len(card.energies) if isinstance(card, Pokemon) else 0
                if context in [SelectContext.SWITCH, SelectContext.TO_ACTIVE]:
                    if o.playerIndex == my_index:
                        score += energy_count * 2
                        if o.index == plan.attacker - 1: score += 100
                        if card.id == Mega_Lucario_ex:
                            score += 8 if my_prize in [2, 3] else 20
                        elif card.id == Hariyama and energy_count >= 2: score += 15
                        elif card.id == Makuhita and energy_count >= 2: score += 10
                        elif card.id == Solrock: score += 5
                        elif card.id == Riolu: score += 4
                    else:
                        if o.index == plan.target - 1: score += 100
                elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                    if card.id == Solrock:
                        score = 2 if state.firstPlayer == my_index else 4
                    elif card.id == Riolu: score = 3
                    elif card.id == Makuhita: score = 1
                elif context == SelectContext.TO_HAND:
                    score = 200 - hand_counts[card.id] * 100
                    if card.id == Makuhita:
                        score += 10 if field_counts[card.id] == 0 else -10
                    elif card.id == Hariyama:
                        score += 20 if field_counts[Makuhita] >= 1 else -20
                    elif card.id in [Lunatone, Solrock]:
                        score += 50 if field_counts[card.id] == 0 else -250
                    elif card.id == Riolu:
                        score += 40 if (field_counts[Riolu] + field_counts[Mega_Lucario_ex]) == 0 else -150
                    elif card.id == Mega_Lucario_ex:
                        score += 40 if field_counts[Riolu] >= 1 else -15
                    elif card.id == Basic_Fighting_Energy:
                        score += 30 if not ability_used or not state.energyAttached else -1
                elif context == SelectContext.ATTACH_FROM:
                    score = energy_score(card, o.area == AreaType.ACTIVE)
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            if card:
                data = card_table.get(card.id)
                if data and data.cardType == CardType.POKEMON:
                    score = 20000
                    if total_bench_count >= 5: # Bench Guard Optimization
                        score = -100
                    elif card.id in [Lunatone, Solrock] and field_counts[card.id] >= 1:
                        score = -1
                    elif card.id == Riolu and (field_counts[Riolu] + field_counts[Mega_Lucario_ex]) >= 2:
                        score = -1
                else:
                    score = 10000
                    if card.id == Switch:
                        score = 6000 if plan.attacker > 0 else -1
                    elif card.id == Premium_Power_Pro:
                        if state.supporterPlayed and plan.remain_hp <= 0: score = -1
                        elif not can_attack:
                            score = 3050 if (not state.supporterPlayed and hand_counts[Carmine] > 0 and hand_counts[Lillie_Determination] == 0) else -1
                        else: score = 5000
                    elif card.id == Boss_Orders:
                        score = 3200 if plan.target >= 1 else -1
                    elif card.id == Carmine:
                        score = 3000 + (6 - len(my_state.hand)) * 50  # Dynamic hand size benefit
                    elif card.id == Lillie_Determination:
                        score = 3100 + (6 - len(my_state.hand)) * 50
                    elif card.id == Gravity_Mountain:
                        if stadium_id == 0: score = -1
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if card and pokemon:
                if card.id == Hero_Cape:
                    score = 7000 + (200 if pokemon.id == Mega_Lucario_ex else 100 if pokemon.id == Riolu else 0)
                else:
                    score = energy_score(pokemon, o.inPlayArea == AreaType.ACTIVE)
                    if o.inPlayArea == AreaType.ACTIVE and plan.attacker == 0 and plan.energy: score += 200
                    elif o.inPlayArea == AreaType.BENCH and plan.attacker == (1 + o.inPlayIndex) and plan.energy: score += 200
        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if pokemon:
                score = 9000 + len(pokemon.energies)
                if pokemon.id == Makuhita and plan.target == 0: score = -1
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            score = 1 if (card and card.id == 1267) else 30000
        elif o.type == OptionType.RETREAT:
            score = 2000 if plan.attacker >= 1 else -1
        elif o.type == OptionType.ATTACK:
            score = 1100 if (plan.attack_index == 1 and o.attackId == 983) or (plan.attack_index != 1 and o.attackId != 983) else 1000

        scores.append(score)

    desc_indices = [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]
    if context == SelectContext.MAIN and desc_indices:
        o = select.option[desc_indices[0]]
        if o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if card and card.id == Lunatone:
                ability_used = True
                
    return desc_indices[:select.maxCount]

# %% [notebook cell 4]
import glob
import os
import tarfile

# ==========================================
# 1. MAIN FILE CREATION (main.py)
# ==========================================

main_code = """import os
import sys
from collections import defaultdict

from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

\"\"\"
Mega Lucario ex Deck - Upgraded Edition
Optimized decision logic, hand-size dynamic scoring, and safety guards.
\"\"\"

# Load deck.csv in the dataset
file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path
with open(file_path, "r") as file:
    csv = file.read().split("\\n")
my_deck = []
for i in range(60):
    my_deck.append(int(csv[i]))

# Fetch card metadata database and create an ID-to-Card lookup table
all_card = all_card_data()
card_table = {c.cardId:c for c in all_card}

# Decklist constants
Makuhita = 673  
Hariyama = 674  
Lunatone = 675  
Solrock = 676  
Riolu = 677  
Mega_Lucario_ex = 678  
Dusk_Ball = 1102  
Switch = 1123  
Premium_Power_Pro = 1141  
Fighting_Gong = 1142  
Poke_Pad = 1152  
Hero_Cape = 1159  
Boss_Orders = 1182  
Carmine = 1192  
Lillie_Determination = 1227  
Gravity_Mountain = 1252  
Basic_Fighting_Energy = 6  


class AttackPlan:
    attacker = -1
    target = -1
    attack_index = -1
    remain_hp = -1
    energy = False


plan = AttackPlan()
pre_turn = 0
ability_used = False


def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    \"\"\"Helper function to safely extract a Card or Pokemon object from specific zones with boundary checks.\"\"\"
    ps = obs.current.players[player_index]
    try:
        match area:
            case AreaType.DECK:
                return obs.select.deck[index] if obs.select and obs.select.deck else None
            case AreaType.HAND:
                return ps.hand[index] if index < len(ps.hand) else None
            case AreaType.DISCARD:
                return ps.discard[index] if index < len(ps.discard) else None
            case AreaType.ACTIVE:
                return ps.active[index] if index < len(ps.active) else None
            case AreaType.BENCH:
                return ps.bench[index] if index < len(ps.bench) else None
            case AreaType.PRIZE:
                return ps.prize[index] if index < len(ps.prize) else None
            case AreaType.STADIUM:
                return obs.current.stadium[index] if index < len(obs.current.stadium) else None
            case AreaType.LOOKING:
                return obs.current.looking[index] if index < len(obs.current.looking) else None
            case _:
                return None
    except IndexError:
        return None


def prize_count(pokemon: Pokemon) -> int:
    \"\"\"Calculates how many Prize cards a Pokémon yields upon being Knocked Out.\"\"\"
    data = card_table.get(pokemon.id)
    if not data:
        return 1
    count = 3 if data.megaEx else 2 if data.ex else 1
    for card in pokemon.energyCards:
        if card.id == 12:  # Legacy Energy
            count -= 1
    for card in pokemon.tools:
        if card.id == 1172 and "Lillie" in data.name:  
            count -= 1
    return max(0, count)


def pokemon_score(pokemon: Pokemon) -> int:
    \"\"\"Heuristically evaluates the tactical worth of targeting an opponent's Pokémon.\"\"\"
    data = card_table.get(pokemon.id)
    if not data:
        return pokemon.hp
    
    score = prize_count(pokemon) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    if data.stage2:
        score += 250
    elif data.stage1:
        score += 130
        
    id = pokemon.id
    if id in [173, 174, 190, 1071]: 
        score -= 200
    if id == 112 and len(pokemon.energies) >= 1:  
        score += 300
    score += pokemon.hp
    return score


def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    if obs.select is None:
        return my_deck
        
    state = obs.current
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    my_state = state.players[my_index]
    op_state = state.players[1 - my_index]
    my_prize = len(my_state.prize)

    global plan, pre_turn, ability_used
    if pre_turn != state.turn:
        pre_turn = state.turn
        plan = AttackPlan()
        ability_used = False
            
    field_counts = defaultdict(int)  
    hand_counts = defaultdict(int)  
    discard_counts = defaultdict(int)  

    attacker1 = False
    attacker2 = False
    
    my_cards = [p for p in my_state.active if p is not None]
    bench_cards = [p for p in my_state.bench if p is not None]
    total_bench_count = len(bench_cards)
    my_cards.extend(bench_cards)

    for card in my_cards:
        field_counts[card.id] += 1
        if card.id in [Makuhita, Hariyama] and len(card.energies) >= 3:
            attacker2 = True
        elif card.id in [Riolu, Mega_Lucario_ex] and len(card.energies) >= 2:
            attacker1 = True

    for card in my_state.hand:
        hand_counts[card.id] += 1
    for card in my_state.discard:
        discard_counts[card.id] += 1

    stadium_id = state.stadium[0].id if state.stadium else 0
            
    can_attack = False
    if context == SelectContext.MAIN:
        can_switch = False
        can_op_switch = False
        can_use_mega_brave = False
        for o in select.option:
            if o.type == OptionType.PLAY:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card and card.id == Switch:
                    can_switch = True
                elif card and card.id == Boss_Orders:
                    can_op_switch = True
            elif o.type == OptionType.EVOLVE:
                card = get_card(obs, AreaType.HAND, o.index, my_index)
                if card and card.id == Hariyama:
                    can_op_switch = True
            elif o.type == OptionType.RETREAT:
                can_switch = True
            elif o.type == OptionType.ATTACK:
                can_attack = True
                if o.attackId == 983:  
                    can_use_mega_brave = True
        
        op_cards = [p for p in op_state.active if p is not None]
        op_cards.extend([p for p in op_state.bench if p is not None])

        if state.turn >= 2:
            best_score = -1
            for i, my_pokemon in enumerate(my_cards):
                if i != 0 and not can_switch:
                    break
                for a in range(2):
                    energy_required = 0
                    base_damage = 0
                    base_score = 0
                    if my_pokemon.id == Mega_Lucario_ex:
                        if a == 0:
                            energy_required = 1
                            base_damage = 130
                            base_score += 60 * min(3, discard_counts[Basic_Fighting_Energy])
                        else:
                            energy_required = 2
                            base_damage = 270
                        if my_prize in [2, 3]:
                            base_score -= 500
                    elif a == 1:
                        break
                    elif my_pokemon.id == Hariyama:
                        energy_required = 3
                        base_damage = 210
                    elif my_pokemon.id == Makuhita:
                        has_evolve_option = any(o.type == OptionType.EVOLVE and (o.inPlayIndex + (1 if o.inPlayArea == AreaType.BENCH else 0)) == i for o in select.option)
                        if not has_evolve_option:
                            break
                        base_score -= 100
                        energy_required = 3
                        base_damage = 210
                    elif my_pokemon.id == Solrock and field_counts[Lunatone] >= 1:
                        energy_required = 1
                        base_damage = 70
                    
                    if base_damage <= 0:
                        continue
                    
                    more_energy = False
                    energy_count = len(my_pokemon.energies)
                    if a == 1 and i == 0 and energy_count >= 2 and not can_use_mega_brave:
                        break
                    if energy_count < energy_required:
                        if hand_counts[Basic_Fighting_Energy] >= 1 and not state.energyAttached:
                            energy_count += 1
                            if energy_count < energy_required:
                                continue
                            else:
                                more_energy = True
                        else:
                            continue

                    for j, op_pokemon in enumerate(op_cards):
                        if j != 0 and not can_op_switch:
                            break
                        damage = base_damage
                        data = card_table.get(op_pokemon.id)
                        if data:
                            if data.weakness == EnergyType.FIGHTING:
                                damage *= 2
                            elif data.resistance == EnergyType.FIGHTING:
                                damage -= 30
                        
                        prize = 0
                        score = pokemon_score(op_pokemon)
                        if op_pokemon.hp <= damage:
                            prize = prize_count(op_pokemon)
                        else:
                            score *= damage / op_pokemon.hp
                        score += base_score
                            
                        if len(op_state.prize) <= prize:
                            score = 50000
                        
                        if i == 0: score += 220
                        if j == 0: score += 300
                        score += energy_count
                        if best_score < score:
                            best_score = score
                            plan.attacker = i
                            plan.target = j
                            plan.attack_index = a
                            plan.remain_hp = op_pokemon.hp - damage
                            plan.energy = more_energy
    
    def energy_score(pokemon: Pokemon, active: bool) -> int:
        energy_count = len(pokemon.energies)
        score = 8000
        if active: score += 10
        if pokemon.id in [Makuhita, Hariyama]:
            if pokemon.id == Hariyama: score += 1
            if energy_count < 3: score += 100
            if attacker2: score -= 50
        elif pokemon.id == Lunatone:
            score -= 100
        elif pokemon.id == Solrock:
            score += 20 if energy_count < 1 else -100
        elif pokemon.id in [Riolu, Mega_Lucario_ex]:
            if pokemon.id == Mega_Lucario_ex: score += 1
            if energy_count < 2: score += 100
            if attacker1: score -= 50
        return score

    scores = []  
    for o in select.option:
        score = 0  
        if o.type == OptionType.NUMBER:
            score = o.number  
        elif o.type == OptionType.YES:
            score = 1  
        elif o.type == OptionType.CARD:
            card = get_card(obs, o.area, o.index, o.playerIndex)
            if card is not None:
                energy_count = len(card.energies) if isinstance(card, Pokemon) else 0
                if context in [SelectContext.SWITCH, SelectContext.TO_ACTIVE]:
                    if o.playerIndex == my_index:
                        score += energy_count * 2
                        if o.index == plan.attacker - 1: score += 100
                        if card.id == Mega_Lucario_ex:
                            score += 8 if my_prize in [2, 3] else 20
                        elif card.id == Hariyama and energy_count >= 2: score += 15
                        elif card.id == Makuhita and energy_count >= 2: score += 10
                        elif card.id == Solrock: score += 5
                        elif card.id == Riolu: score += 4
                    else:
                        if o.index == plan.target - 1: score += 100
                elif context == SelectContext.SETUP_ACTIVE_POKEMON:
                    if card.id == Solrock:
                        score = 2 if state.firstPlayer == my_index else 4
                    elif card.id == Riolu: score = 3
                    elif card.id == Makuhita: score = 1
                elif context == SelectContext.TO_HAND:
                    score = 200 - hand_counts[card.id] * 100
                    if card.id == Makuhita:
                        score += 10 if field_counts[card.id] == 0 else -10
                    elif card.id == Hariyama:
                        score += 20 if field_counts[Makuhita] >= 1 else -20
                    elif card.id in [Lunatone, Solrock]:
                        score += 50 if field_counts[card.id] == 0 else -250
                    elif card.id == Riolu:
                        score += 40 if (field_counts[Riolu] + field_counts[Mega_Lucario_ex]) == 0 else -150
                    elif card.id == Mega_Lucario_ex:
                        score += 40 if field_counts[Riolu] >= 1 else -15
                    elif card.id == Basic_Fighting_Energy:
                        score += 30 if not ability_used or not state.energyAttached else -1
                elif context == SelectContext.ATTACH_FROM:
                    score = energy_score(card, o.area == AreaType.ACTIVE)
        elif o.type == OptionType.PLAY:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            if card:
                data = card_table.get(card.id)
                if data and data.cardType == CardType.POKEMON:
                    score = 20000
                    if total_bench_count >= 5: 
                        score = -100
                    elif card.id in [Lunatone, Solrock] and field_counts[card.id] >= 1:
                        score = -1
                    elif card.id == Riolu and (field_counts[Riolu] + field_counts[Mega_Lucario_ex]) >= 2:
                        score = -1
                else:
                    score = 10000
                    if card.id == Switch:
                        score = 6000 if plan.attacker > 0 else -1
                    elif card.id == Premium_Power_Pro:
                        if state.supporterPlayed and plan.remain_hp <= 0: score = -1
                        elif not can_attack:
                            score = 3050 if (not state.supporterPlayed and hand_counts[Carmine] > 0 and hand_counts[Lillie_Determination] == 0) else -1
                        else: score = 5000
                    elif card.id == Boss_Orders:
                        score = 3200 if plan.target >= 1 else -1
                    elif card.id == Carmine:
                        score = 3000 + (6 - len(my_state.hand)) * 50  
                    elif card.id == Lillie_Determination:
                        score = 3100 + (6 - len(my_state.hand)) * 50
                    elif card.id == Gravity_Mountain:
                        if stadium_id == 0: score = -1
        elif o.type == OptionType.ATTACH:
            card = get_card(obs, AreaType.HAND, o.index, my_index)
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if card and pokemon:
                if card.id == Hero_Cape:
                    score = 7000 + (200 if pokemon.id == Mega_Lucario_ex else 100 if pokemon.id == Riolu else 0)
                else:
                    score = energy_score(pokemon, o.inPlayArea == AreaType.ACTIVE)
                    if o.inPlayArea == AreaType.ACTIVE and plan.attacker == 0 and plan.energy: score += 200
                    elif o.inPlayArea == AreaType.BENCH and plan.attacker == (1 + o.inPlayIndex) and plan.energy: score += 200
        elif o.type == OptionType.EVOLVE:
            pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
            if pokemon:
                score = 9000 + len(pokemon.energies)
                if pokemon.id == Makuhita and plan.target == 0: score = -1
        elif o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            score = 1 if (card and card.id == 1267) else 30000
        elif o.type == OptionType.RETREAT:
            score = 2000 if plan.attacker >= 1 else -1
        elif o.type == OptionType.ATTACK:
            score = 1100 if (plan.attack_index == 1 and o.attackId == 983) or (plan.attack_index != 1 and o.attackId != 983) else 1000

        scores.append(score)

    desc_indices = [i for i, _ in sorted(enumerate(scores), key=lambda x: x[1], reverse=True)]
    if context == SelectContext.MAIN and desc_indices:
        o = select.option[desc_indices[0]]
        if o.type == OptionType.ABILITY:
            card = get_card(obs, o.area, o.index, my_index)
            if card and card.id == Lunatone:
                ability_used = True
                
    return desc_indices[:select.maxCount]
"""

# Writing the code into main.py temporarily
with open("main.py", "w") as f:
    f.write(main_code)

print("[-] main.py successfully created.")

# ==========================================
# 2. TARFILE PACKAGING & GLOB SOLVER HANDLER
# ==========================================

try:
    # Safe dynamic search implementation
    cg_paths = glob.glob('/kaggle/input/**/cg-lib/cg', recursive=True)
    deck_paths = glob.glob('/kaggle/input/**/deck.csv', recursive=True) or glob.glob('/kaggle/input/datasets/**/deck.csv', recursive=True)

    if not cg_paths:
        raise FileNotFoundError("'cg' module not found inside /kaggle/input/ directory.")
    if not deck_paths:
        raise FileNotFoundError("'deck.csv' file not found inside /kaggle/input/ directory.")

    cg_src = cg_paths[0]
    deck_src = deck_paths[0]

    print(f"[-] Binding library dependency from: {cg_src}")
    print(f"[-] Binding dataset from: {deck_src}")

    # Packing submission compression archive
    with tarfile.open("submission.tar.gz", "w:gz") as tar:
        tar.add("main.py", arcname="main.py")
        tar.add(cg_src, arcname="cg")
        tar.add(deck_src, arcname="deck.csv")
        
    print("[+] submission.tar.gz file successfully created.")

except Exception as e:
    print(f"[!] Compression workflow failed: {str(e)}")

# ==========================================
# 3. TEMPORARY FILE CLEANUP
# ==========================================

if os.path.exists('main.py'):
    os.remove('main.py')
    print("[-] Temporary file main.py has been deleted from the workspace.")
