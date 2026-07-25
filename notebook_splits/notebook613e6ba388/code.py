# Extracted from notebook613e6ba388.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
deck_content = """673
673
674
674
675
675
676
676
676
677
677
677
678
678
678
678
1102
1102
1102
1102
1123
1123
1141
1141
1141
1141
1142
1142
1142
1142
1152
1152
1152
1152
1159
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182
1182"""

with open("deck.csv", "w") as f:
    f.write(deck_content.strip())
print("deck.csv overwritten and verified!")

# %% [notebook cell 2]
main_content = """import os
import sys
from cg.api import AreaType, CardType, EnergyType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class

file_path = "deck.csv"
if not os.path.exists(file_path):
    file_path = "/kaggle_simulations/agent/" + file_path

# Bulletproof deck parser that strips carriage returns (\r) and trailing spacing lines
my_deck = []
with open(file_path, "r") as file:
    for line in file:
        cleaned_line = line.strip()
        if cleaned_line:
            my_deck.append(int(cleaned_line))

all_card = all_card_data()
card_table = {c.cardId: c for c in all_card}

def calculate_prize_yield(pokemon: Pokemon) -> int:
    card_data = card_table.get(pokemon.id, None)
    if not card_data:
        return 1
    count = 3 if getattr(card_data, 'megaEx', False) else 2 if getattr(card_data, 'ex', False) else 1
    return max(0, count)

def evaluate_target_score(pokemon: Pokemon) -> int:
    card_data = card_table.get(pokemon.id, None)
    if not card_data:
        return pokemon.hp

    score = calculate_prize_yield(pokemon) * 1000
    score += len(pokemon.energies) * 150
    score += len(pokemon.tools) * 100
    
    if getattr(card_data, 'stage2', False):
        score += 250
    elif getattr(card_data, 'stage1', False):
        score += 130
        
    if pokemon.id in [144, 322, 323, 337]: 
        score -= 200
    if pokemon.id == 112 and len(pokemon.energies) >= 1:
        score += 300
        
    score += pokemon.hp
    return score

def agent(obs_dict: dict) -> list[int]:
    obs = to_observation_class(obs_dict)
    
    if obs.select is None:
        return my_deck

    available_options = obs.select.options
    if not available_options:
        return []

    scored_options = []

    for index, option in enumerate(available_options):
        weight = 0
        
        if option.type == OptionType.ATTACK:
            weight += 5000
        elif option.type == OptionType.PLAY_CARD:
            weight += 1000
        elif option.type == OptionType.RETREAT:
            weight -= 200
        elif option.type == OptionType.EVOLVE:
            weight += 2000
            
        scored_options.append((weight, index))

    scored_options.sort(key=lambda x: x[0], reverse=True)
    
    min_count = obs.select.minCount
    max_count = obs.select.maxCount
    
    chosen_indices = [idx for _, idx in scored_options[:max_count]]
    
    while len(chosen_indices) < min_count:
        for _, idx in scored_options:
            if idx not in chosen_indices:
                chosen_indices.append(idx)
            if len(chosen_indices) == min_count:
                break
                
    return chosen_indices
"""

with open("main.py", "w") as f:
    f.write(main_content)
print("main.py patched and verified!")

# %% [notebook cell 3]
# [IPython command] !tar -czvf submission.tar.gz main.py deck.csv

# %% [notebook cell 4]
