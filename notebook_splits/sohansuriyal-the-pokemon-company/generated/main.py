import os
import sys
import pickle
import pandas as pd

# Add the local workspace directory to systemic path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Official engine API wrapper with fallback simulator capabilities
try:
    from cg.api import to_observation_class
except ImportError:
    def to_observation_class(obs_dict):
        class MockObs:
            def __init__(self, d):
                self.current = d.get("current")
                sel = d.get("select")
                if sel is not None:
                    class MockSelect:
                        def __init__(self, s):
                            self.context = s.get("context")
                            self.option = s.get("option", [])
                            self.minCount = s.get("minCount", 1)
                            self.maxCount = s.get("maxCount", 1)
                    self.select = MockSelect(sel)
                else:
                    self.select = None
        return MockObs(obs_dict)

# ==========================================================
# GLOBAL AGENT VARIABLES & RESOURCE CACHING
# ==========================================================
MODEL = None
CARD_TABLE = None
MY_DECK = None

# Infinite Loop Protection state registers
LAST_TURN_NUMBER = -1
STATE_SNAPSHOTS = {}

DECK_PATHS = ["deck.csv", "/kaggle_simulations/agent/deck.csv"]
CARD_DATA_PATHS = ["input_file_0.csv", "EN_Card_Data.csv", "/content/input_file_0.csv", "/content/content/EN_Card_Data.csv"]

def lazy_load_resources():
    global MODEL, CARD_TABLE, MY_DECK

    # 1. Parse and cache 60-card setup
    if MY_DECK is None:
        deck_path = next((p for p in DECK_PATHS if os.path.exists(p)), None)
        if deck_path:
            with open(deck_path, "r") as f:
                MY_DECK = [int(line.strip()) for line in f if line.strip()]
        else:
            MY_DECK = [673, 673, 674, 674, 675, 675, 676, 676, 677, 678] * 6

    # 2. Parse card dataset values
    if CARD_TABLE is None:
        CARD_TABLE = {}
        card_path = next((p for p in CARD_DATA_PATHS if os.path.exists(p)), None)
        if card_path:
            df = pd.read_csv(card_path)
            for _, row in df.iterrows():
                try:
                    cid = int(row["Card ID"])
                    hp_str = str(row.get("HP", "0")).strip()
                    hp = int(float(hp_str)) if hp_str.replace('.', '', 1).isdigit() else 0
                except:
                    hp = 0
                CARD_TABLE[cid] = {"hp": hp}

    # 3. Load Trained Ensemble
    if MODEL is None:
        model_path = "pokemon_model.pkl"
        if os.path.exists(model_path):
            with open(model_path, "rb") as f:
                MODEL = pickle.load(f)

def safe_get(obj, key, default=None):
    if obj is None: return default
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

def get_option_features(obs, option, card_table):
    current = safe_get(obs, "current")
    if current is None: return [1]*24

    players = safe_get(current, "players")
    my_idx = safe_get(current, "yourIndex", 0)

    me = players[my_idx] if players and len(players) > my_idx else None
    opp = players[1 - my_idx] if players and len(players) > (1 - my_idx) else None

    # Real-Time Context
    turn = safe_get(current, "turn", 1)
    my_prizes_taken = 6 - len(safe_get(me, "prize", [])) if me else 0
    opp_prizes_taken = 6 - len(safe_get(opp, "prize", [])) if opp else 0

    my_hand_count = safe_get(me, "handCount", len(safe_get(me, "hand", []))) if me else 0
    opp_hand_count = safe_get(opp, "handCount", len(safe_get(opp, "hand", []))) if opp else 0

    # Active Spots
    my_active = safe_get(me, "active", [{}])[0] if me else None
    my_active_id = safe_get(my_active, "id", 0)
    my_active_dmg = safe_get(my_active, "damage", 0)

    opp_active = safe_get(opp, "active", [{}])[0] if opp else None
    opp_active_id = safe_get(opp_active, "id", 0)
    opp_active_dmg = safe_get(opp_active, "damage", 0)

    my_max_hp = card_table.get(my_active_id, {}).get("hp", 100)
    opp_max_hp = card_table.get(opp_active_id, {}).get("hp", 100)

    my_current_hp = max(0, my_max_hp - my_active_dmg)
    opp_current_hp = max(0, opp_max_hp - opp_active_dmg)

    my_active_hp_ratio = my_current_hp / my_max_hp if my_max_hp > 0 else 1.0
    opp_active_hp_ratio = opp_current_hp / opp_max_hp if opp_max_hp > 0 else 1.0

    # Spatial Bench Matchups
    my_bench = safe_get(me, "bench", []) if me else []
    my_bench_count = sum(1 for p in my_bench if p is not None)
    opp_bench = safe_get(opp, "bench", []) if opp else []
    opp_bench_count = sum(1 for p in opp_bench if p is not None)

    # Option features
    opt_type = safe_get(option, "type", "UNKNOWN")
    opt_index = safe_get(option, "index", 0)

    opt_type_PLAY = 1 if opt_type == "PLAY" else 0
    opt_type_ATTACH = 1 if opt_type == "ATTACH" else 0
    opt_type_EVOLVE = 1 if opt_type == "EVOLVE" else 0
    opt_type_ATTACK = 1 if opt_type == "ATTACK" else 0
    opt_type_ABILITY = 1 if opt_type == "ABILITY" else 0
    opt_type_RETREAT = 1 if opt_type == "RETREAT" else 0
    opt_type_END = 1 if opt_type == "END" else 0

    select = safe_get(obs, "select")
    context = safe_get(select, "context", "MAIN")
    ctx_MAIN = 1 if context == "MAIN" else 0

    # Heuristics Prioritizer
    base_priority = 0
    if opt_type == "ATTACH": base_priority = 5
    elif opt_type == "EVOLVE": base_priority = 4
    elif opt_type == "PLAY": base_priority = 3
    elif opt_type == "ABILITY": base_priority = 2
    elif opt_type == "ATTACK": base_priority = 1

    # Synergistic Calculations
    my_moves = card_table.get(my_active_id, {}).get("moves", [])
    max_my_attack_dmg = max([m["damage"] for m in my_moves], default=0)
    is_opponent_in_lethal_range = 1 if max_my_attack_dmg >= opp_current_hp else 0

    opp_moves = card_table.get(opp_active_id, {}).get("moves", [])
    max_opp_attack_dmg = max([m["damage"] for m in opp_moves], default=0)
    is_my_active_threatened = 1 if max_opp_attack_dmg >= my_current_hp else 0

    is_evolution_available_on_bench = 0
    if opt_type == "EVOLVE":
        parent_info = card_table.get(opt_index, {})
        prev_stage = parent_info.get("prev_stage", "n/a")
        for b in my_bench:
            if b is not None:
                b_id = safe_get(b, "id", 0)
                b_name = card_table.get(b_id, {}).get("name", "")
                if b_name == prev_stage:
                    is_evolution_available_on_bench = 1
                    break

    is_playable_supporter = 0
    if opt_type == "PLAY":
        card_info = card_table.get(opt_index, {})
        if card_info.get("category") == "Trainer" and "Supporter" in card_info.get("stage", ""):
            if not safe_get(current, "supporterPlayed", False):
                is_playable_supporter = 1

    active_energy_count = len(safe_get(my_active, "attachedEnergy", [])) if my_active else 0
    highest_energy_requirement = len(my_moves[0].get("cost", [])) if my_moves else 0
    energy_deficit_of_active = max(0, highest_energy_requirement - active_energy_count)

    option_damage_output = 0
    if opt_type == "ATTACK":
        if opt_index < len(my_moves):
            option_damage_output = my_moves[opt_index]["damage"]

    return [
        turn, my_prizes_taken, opp_prizes_taken, my_active_hp_ratio, opp_active_hp_ratio,
        my_bench_count, opp_bench_count, is_opponent_in_lethal_range, is_my_active_threatened,
        my_hand_count, opp_hand_count, opt_type_PLAY, opt_type_ATTACH, opt_type_EVOLVE,
        opt_type_ATTACK, opt_type_ABILITY, opt_type_RETREAT, opt_type_END, ctx_MAIN,
        base_priority, is_evolution_available_on_bench, is_playable_supporter,
        energy_deficit_of_active, option_damage_output
    ]

# ==========================================================
# ADVANCED SUBMISSION ENTRYPOINT WITH TIE-BREAKERS
# ==========================================================
def agent(obs_dict: dict, configuration=None) -> list[int]:
    global LAST_TURN_NUMBER, STATE_SNAPSHOTS
    lazy_load_resources()

    # Standard Setup Verification
    try:
        select_is_none = (obs_dict.get("select") is None)
    except AttributeError:
        select_is_none = (getattr(obs_dict, "select", None) is None)

    if select_is_none:
        return MY_DECK

    obs = to_observation_class(obs_dict)
    select = obs.select
    options = getattr(select, "option", [])
    n_options = len(options)

    if n_options == 0:
        return []

    min_count = getattr(select, "minCount", 1)
    max_count = getattr(select, "maxCount", 1)

    # ------------------------------------------------------
    # SYSTEM UPGRADE A: ONE-STEP LETHAL SOLVER (LOOKAHEAD)
    # ------------------------------------------------------
    current = safe_get(obs, "current")
    players = safe_get(current, "players")
    my_idx = safe_get(current, "yourIndex", 0)
    me = players[my_idx] if players and len(players) > my_idx else None
    opp = players[1 - my_idx] if players and len(players) > (1 - my_idx) else None

    # Resolve enemy survival margin
    opp_active = safe_get(opp, "active", [{}])[0] if opp else None
    opp_active_id = safe_get(opp_active, "id", 0)
    opp_active_dmg = safe_get(opp_active, "damage", 0)
    opp_max_hp = CARD_TABLE.get(opp_active_id, {}).get("hp", 100)
    opp_current_hp = max(0, opp_max_hp - opp_active_dmg)

    # Scan options for an ATTACK that achieves an immediate knockout
    for i, opt in enumerate(options):
        opt_type = safe_get(opt, "type", "")
        opt_index = safe_get(opt, "index", 0)

        if opt_type == "ATTACK" and me:
            my_active = safe_get(me, "active", [{}])[0]
            my_active_id = safe_get(my_active, "id", 0)
            my_moves = CARD_TABLE.get(my_active_id, {}).get("moves", [])

            if opt_index < len(my_moves):
                damage_output = my_moves[opt_index]["damage"]
                if damage_output >= opp_current_hp:
                    print(f"Lethal attack opportunity identified: '{my_moves[opt_index]['name']}' ({damage_output} vs {opp_current_hp}). Executing instantly!")
                    return [i]

    # ------------------------------------------------------
    # SYSTEM UPGRADE B: REVERSIBLE STATE LOOP CONTROLLER
    # ------------------------------------------------------
    current_turn = safe_get(current, "turn", 1)
    if current_turn != LAST_TURN_NUMBER:
        LAST_TURN_NUMBER = current_turn
        STATE_SNAPSHOTS = {}

    # Compile a state snapshot hash
    active_energy_profile = []
    if me:
        my_active = safe_get(me, "active", [{}])[0]
        my_active_id = safe_get(my_active, "id", 0)
        my_active_dmg = safe_get(my_active, "damage", 0)
        active_energy_profile = safe_get(my_active, "attachedEnergy", [])

    snapshot_hash = f"{my_active_id}_{my_active_dmg}_{len(active_energy_profile)}"
    STATE_SNAPSHOTS[snapshot_hash] = STATE_SNAPSHOTS.get(snapshot_hash, 0) + 1

    # Loop Detection Triggered
    loop_detected = STATE_SNAPSHOTS[snapshot_hash] > 3

    # ------------------------------------------------------
    # SYSTEM UPGRADE C: ENSEMBLE FOREST SCORES & PRIORITY PHASING
    # ------------------------------------------------------
    if MODEL is not None:
        probs = []
        for idx, opt in enumerate(options):
            opt_type = safe_get(opt, "type", "")

            if loop_detected and (opt_type == "ABILITY" or opt_type == "RETREAT"):
                prob = -10.0
            else:
                feats = get_option_features(obs, opt, CARD_TABLE)
                prob = MODEL.predict_proba([feats])[0][1]

                # Heuristic Phased Phasing
                if opt_type == "PLAY" and not safe_get(current, "supporterPlayed", False):
                    prob += 0.15
                elif opt_type == "ATTACH" and not safe_get(current, "energyAttached", False):
                    prob += 0.10

                # Soft Probability Tie-Breaker (prevents stable sort defaulting to Index 0)
                base_priority = feats[-5]  # Index of base_priority in feature list
                prob += (base_priority * 1e-4)

            probs.append(prob)

        ranked_indices = sorted(range(n_options), key=lambda i: probs[i], reverse=True)
    else:
        # Heuristic Phasing fallback
        priorities = []
        for opt in options:
            opt_type = safe_get(opt, "type", "")
            p = 0
            if loop_detected and (opt_type == "ABILITY" or opt_type == "RETREAT"):
                p = -10
            else:
                if opt_type == "ATTACH": p = 5
                elif opt_type == "EVOLVE": p = 4
                elif opt_type == "PLAY": p = 3
                elif opt_type == "ABILITY": p = 2
                elif opt_type == "ATTACK": p = 1
            priorities.append(p)
        ranked_indices = sorted(range(n_options), key=lambda i: priorities[i], reverse=True)

    k = min(max_count, n_options)
    k = max(k, min(max(1, min_count), n_options))
    return ranked_indices[:k]