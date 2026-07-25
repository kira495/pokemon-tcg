# Extracted from biohack44__beating-the-day-1-1-crustle-bot-780c4c.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 5]
# [IPython cell magic] %%writefile main.py

import os
from cg.api import Observation, to_observation_class, OptionType, SelectContext, AreaType, Pokemon, Card

def read_deck_csv() -> list[int]:
    """Read deck.csv.
    
    Returns:
        list[int]: A list of card IDs in the deck.
    """
    file_path = "deck.csv"
    if not os.path.exists(file_path):
        file_path = "/kaggle_simulations/agent/" + file_path
    with open(file_path, "r") as file:
        csv = file.read().split("\n")
    deck = []
    for i in range(60):
        deck.append(int(csv[i]))
    return deck

def get_card(obs: Observation, area: AreaType, index: int, player_index: int) -> Pokemon | Card | None:
    """Helper function to safely extract a Card or Pokemon object from specific zones."""
    ps = obs.current.players[player_index]
    if area == AreaType.DECK:
        return obs.select.deck[index]
    elif area == AreaType.HAND:
        return ps.hand[index]
    elif area == AreaType.DISCARD:
        return ps.discard[index]
    elif area == AreaType.ACTIVE:
        return ps.active[index]
    elif area == AreaType.BENCH:
        return ps.bench[index]
    elif area == AreaType.PRIZE:
        return ps.prize[index]
    elif area == AreaType.STADIUM:
        return obs.current.stadium[index]
    elif area == AreaType.LOOKING:
        return obs.current.looking[index]
    else:
        return None

def agent(obs_dict: dict) -> list[int]:
    """Pokémon Trading Card Game Agent.
    
    Rule: 
    1. Perform preparation (Attach, Evolve, Play)
    2. Attack at the end
    3. Handle sub-selections (e.g., evolving via 'Kakusei' attack)
    """
    obs: Observation = to_observation_class(obs_dict)
    if obs.select == None:
        return read_deck_csv()
    
    select = obs.select
    options = select.option
    context = select.context
    
    scores = []
    for o in options:
        score = 0
        
        # 1. Main Turn Actions
        if context == SelectContext.MAIN:
            if o.type == OptionType.ATTACH:
                score = 1000
                # Attach "Hero's Cape" (ID: 1159) to Active Pokemon
                card = get_card(obs, o.area, o.index, obs.current.yourIndex)
                if card is not None and card.id == 1159:
                    if o.inPlayArea == AreaType.ACTIVE:
                        score = 2100
                    else:
                        # Do not attach to bench
                        score = 0
            elif o.type == OptionType.EVOLVE:
                score = 800
            elif o.type == OptionType.PLAY:
                score = 600
                card = get_card(obs, AreaType.HAND, o.index, obs.current.yourIndex)
                if card is not None:
                    # Use "Jumbo Ice" (ID: 1147) if Active Pokemon is damaged
                    if card.id == 1147:
                        active = obs.current.players[obs.current.yourIndex].active
                        if len(active) > 0 and active[0] is not None:
                            pokemon = active[0]
                            # Score highly if damaged and has 3+ energies
                            if pokemon.hp < pokemon.maxHp and len(pokemon.energies) >= 3:
                                score = 2000
                            else:
                                # Do not use if no damage or not enough energy
                                score = 0
                    # Use "Cook" (ID: 1212) if damaged
                    elif card.id == 1212:
                        active = obs.current.players[obs.current.yourIndex].active
                        if len(active) > 0 and active[0] is not None:
                            pokemon = active[0]
                            if pokemon.hp < pokemon.maxHp:
                                score = 1500
                            else:
                                score = 0
                    # Use "Cheren" (ID: 1224) to draw cards
                    elif card.id == 1224:
                        score = 1400
                    # Use "Battle Colosseum" (ID: 1264)
                    elif card.id == 1264:
                        score = 1300
            elif o.type == OptionType.ABILITY:
                score = 400
            elif o.type == OptionType.ATTACK:
                score = 100
            elif o.type == OptionType.RETREAT:
                score = -1
        
        # 2. Sub-selections (Context)
        else:
            # Base score for mandatory or context-specific choices
            score = 2000
            
            if o.type == OptionType.CARD:
                card = get_card(obs, o.area, o.index, o.playerIndex)
                if card != None:
                    # Logic for evolving via attack like 'Kakusei'
                    if context == SelectContext.EVOLVE or context == SelectContext.TO_BENCH:
                        # Higher score for Pokemon in deck/hand during search
                        score += 500
                    
                    if isinstance(card, Pokemon):
                        # Targeted selection
                        if o.playerIndex != obs.current.yourIndex:
                            score += 500 if o.area == AreaType.ACTIVE else 100
                            score += len(card.energies) * 50
                        else:
                            score += card.hp
            
            elif o.type == OptionType.YES:
                score += 100
            elif o.type == OptionType.NUMBER:
                score += o.number

        scores.append(score)
    
    # Sort options by score descending
    sorted_options = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
    
    output = []
    for i in range(min(len(sorted_options), select.maxCount)):
        idx = sorted_options[i]
        # Only include negative scores if we must meet minCount
        if scores[idx] >= 0 or len(output) < select.minCount:
            output.append(idx)
            
    return output

# %% [notebook cell 7]
# [IPython cell magic] %%writefile deck.csv
344
344
344
344
345
345
345
345
1147
1147
1147
1147
1159
1264
1264
1264
1264
1212
1212
1212
1212
1224
1224
1224
1224
18
18
18
18
11
11
11
11
1086
1086
1086
1086
14
14
14
14
1
1
1
1
1
1
1
1
1
1
1
1
1
1
1
1
1
1
1

# %% [notebook cell 8]
import glob
import os
import tarfile

with tarfile.open("submission.tar.gz", "w:gz") as tar:
    tar.add("main.py", arcname="main.py")
    tar.add("deck.csv", arcname="deck.csv")
    tar.add(glob.glob('/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg', recursive=True)[0], arcname="cg")

print('created submission.tar.gz')
