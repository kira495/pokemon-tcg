# Extracted from hbchao__fork-of-ceruledge-time.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# [IPython cell magic] %%writefile deck.csv
320
320
320
320
319
319
319
319
676
676
675
675
81
1185
1185
1185
1185
1192
1192
1192
1192
1121
1121
1121
1121
1097
1097
1097
1142
1142
1142
1142
1152
1152
1152
1152
1128
6
6
6
6
6
6
6
6
6
6
6
6
6
6
6
6
2
2
2
2
2
2
2

# %% [notebook cell 2]


# %% [notebook cell 3]
#%%writefile main.py
import os
import sys
from collections import defaultdict
sys.path.insert(0, '/kaggle/input/datasets/kiyotah/cg-lib')
from cg.api import AreaType, CardType, Observation, SelectContext, OptionType, Card, Pokemon, all_card_data, to_observation_class
import random
from kaggle_environments import make

"""
Rule based Ceruledge Agent
"""

with open('/kaggle/working/deck.csv', 'r') as file:
    csv = file.read().split('\n')
my_deck = []
for i in range(60):
    my_deck.append(int(csv[i]))

# Fetch card metadata database and create an ID-to-Card lookup table
all_card = all_card_data()
card_table = {c.cardId:c for c in all_card}

# Decklist
ceruledge = 320
charcadet = 319
solrock = 676
lunatone = 675
drilbur = 81
explorers = 1185
carmine = 1192
ub = 1121
gong = 1142
pad = 1152
stretcher = 1097
blender = 1128
fighting = 6
fire = 2

print(my_deck)

# %% [notebook cell 4]
import random
from kaggle_environments import make

captured_obs = None

def random_agent(obs_dict):
    global captured_obs
    obs = to_observation_class(obs_dict)
    
    # Only capture MAIN phase decisions, and only once
    if captured_obs is None and obs.select and obs.select.context == SelectContext.MAIN:
        captured_obs = obs_dict
    
    # Still play randomly
    if obs.select is None:
        return my_deck
    if not obs.select.option:
        return []
    count = obs.select.maxCount
    indices = list(range(len(obs.select.option)))
    return random.sample(indices, min(count, len(indices)))

results = {1: 0, -1: 0, 0: 0}
games = 10

for _ in range(games):
    env = make("cabt", configuration={"decks": [my_deck, my_deck]})
    env.run([random_agent, random_agent])
    reward = env.steps[-1][0]['reward']
    results[reward] += 1

print(f"Wins:   {results[1]} ({results[1]/games:.1%})")
print(f"Losses: {results[-1]} ({results[-1]/games:.1%})")
print(f"Draws:  {results[0]} ({results[0]/games:.1%})")
