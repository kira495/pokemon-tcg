
import random

def agent(obs_dict, config):
    # Deck Selection Phase (Step 0)
    if obs_dict['step'] == 0:
        # Return the 60 Card IDs you defined in deck.csv logic
        # Hardcoding the list here is common for simplicity
        return [YOUR_60_CARD_IDS_HERE] 

    # Game Play Phase
    legal_moves = obs_dict['legalMoves']
    
    # Simple Fallback: Pick a random legal move to ensure no crash
    if legal_moves:
        return [random.choice(legal_moves)]
    
    # Emergency Fallback (Must never happen if logic is correct)
    return [0]   