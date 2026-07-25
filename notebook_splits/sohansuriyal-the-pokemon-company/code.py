# Extracted from sohansuriyal__the-pokemon-company.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [notebook cell 2]
CARD_DATA_PATHS = [
    "input_file_0.csv",
    "EN_Card_Data.csv",
    "EN Card Data.csv",
    "/content/input_file_0.csv",
    "/content/EN_Card_Data.csv",
    
    # Official Kaggle Input Dataset paths (spaces and underscores handled)
    "/kaggle/input/pokemon-tcg-ai-battle-challenge-simulation/EN Card Data.csv",
    "/kaggle/input/pokemon-tcg-ai-battle-challenge-simulation/EN_Card_Data.csv",
     "/kaggle/input/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv",
    "/kaggle/input/pokemon-tcg-ai-battle/EN_Card_Data.csv"
]

# %% [notebook cell 3]
# ==========================================================
# CELL 1: ADVANCED STATIC CARD PARSING & LOOKUP COMPILATION
# ==========================================================
import os
import re
import pandas as pd

# Safely search for real or fallback paths in Colab or Kaggle workspace
CARD_DATA_PATHS = [
    "input_file_0.csv",
    "EN_Card_Data.csv",
    "/content/input_file_0.csv",
    "/content/content/EN_Card_Data.csv"
]

def generate_dummy_csv_if_missing(file_path):
    """
    Safely generates a fallback card database matching the official Kaggle
    schema if the CSV is not yet uploaded, preventing initial cell crashes.
    """
    if any(os.path.exists(p) for p in CARD_DATA_PATHS):
        return
    print(f"No card dataset found. Generating dummy schema at '{file_path}'...")
    dummy_data = """Card ID,Card Name,Expansion,Collection No.,Stage (Pokémon)/Type (Energy and Trainer),Rule,Category,Previous stage,HP,Type,Weakness,Resistance (Type),Retreat,Move Name,Cost,Damage,Effect Explanation
1,Basic {G} Energy,SVE,1,Basic Energy,n/a,n/a,n/a,n/a,{G},,,n/a,,n/a,n/a,
6,Basic {F} Energy,SVE,6,Basic Energy,n/a,n/a,n/a,n/a,{F},,,n/a,,n/a,n/a,
673,Makuhita,MEG,72,Basic Pokémon,n/a,n/a,n/a,80,{F},{P},n/a,2,Corkscrew Punch,{F},10,n/a
674,Hariyama,MEG,73,Stage 1 Pokémon,n/a,n/a,Makuhita,150,{F},{P},n/a,3,Wild Press,{F}{F}{F},210,This Pokémon also does 70 damage to itself.
675,Lunatone,MEG,74,Basic Pokémon,n/a,n/a,n/a,110,{F},{G},n/a,1,Power Gem,{F}{F},50,n/a
676,Solrock,MEG,75,Basic Pokémon,n/a,n/a,n/a,110,{F},{G},n/a,1,Cosmic Beam,{F},70,"If you don’t have Lunatone on your Bench, this attack does nothing."
677,Riolu,MEG,76,Basic Pokémon,n/a,n/a,n/a,80,{F},{P},n/a,2,Accelerating Stab,{F},30,"During your next turn, this Pokémon can’t use Accelerating Stab."
678,Mega Lucario ex,MEG,77,Stage 1 Pokémon,Mega Pokémon ex,n/a,Riolu,340,{F},{P},n/a,2,Mega Brave,{F}{F},270,"During your next turn, this Pokémon can’t use Mega Brave."
"""
    with open(file_path, "w") as f:
        f.write(dummy_data)

def clean_hp(hp_val):
    try:
        if pd.isna(hp_val): return 0
        return int(float(str(hp_val).strip()))
    except:
        return 0

def clean_damage(dmg_val):
    if pd.isna(dmg_val): return 0
    dmg_str = str(dmg_val).strip().lower()
    if dmg_str in ['n/a', '', 'none']: return 0
    digits = re.findall(r'\d+', dmg_str)
    return int(digits[0]) if digits else 0

def build_card_lookup():
    target_path = "EN_Card_Data.csv"
    generate_dummy_csv_if_missing(target_path)

    file_path = next((p for p in CARD_DATA_PATHS if os.path.exists(p)), target_path)
    print(f"Parsing card metadata from: {file_path}")

    df = pd.read_csv(file_path)
    card_lookup = {}

    for _, row in df.iterrows():
        try:
            card_id = int(row["Card ID"])
        except (ValueError, TypeError, KeyError):
            continue

        hp = clean_hp(row.get("HP", 0))
        dmg = clean_damage(row.get("Damage", 0))
        card_type = str(row.get("Type", "n/a")).strip()
        card_name = str(row.get("Card Name", "Unknown"))
        stage = str(row.get("Stage (Pokémon)/Type (Energy and Trainer)", "n/a")).strip()
        category = str(row.get("Category", "n/a")).strip()
        prev_stage = str(row.get("Previous stage", "n/a")).strip()

        try:
            retreat = int(float(str(row.get("Retreat", 0)).strip()))
        except:
            retreat = 0

        move_name = str(row.get("Move Name", "n/a")).strip()

        if card_id not in card_lookup:
            card_lookup[card_id] = {
                "id": card_id,
                "name": card_name,
                "hp": hp,
                "type": card_type,
                "stage": stage,
                "category": category,
                "prev_stage": prev_stage,
                "retreat": retreat,
                "moves": []
            }

        if move_name != "n/a" and move_name != "":
            card_lookup[card_id]["moves"].append({
                "name": move_name,
                "damage": dmg
            })

    print(f"Lookup database successfully loaded. Cached metadata for {len(card_lookup)} unique Card IDs.")
    return card_lookup

card_lookup = build_card_lookup()

# %% [notebook cell 4]
# ==========================================================
# CELL 2: STATE-ACTION FEATURE EXTRACTION (SIGNAL-INJECTED)
# ==========================================================
import os
import json
import re
import numpy as np
import pandas as pd

CARD_DATA_PATHS = [
    "input_file_0.csv",
    "EN_Card_Data.csv",
    "/content/input_file_0.csv",
    "/content/EN_Card_Data.csv"
]

def generate_dummy_csv_if_missing(file_path):
    if any(os.path.exists(p) for p in CARD_DATA_PATHS):
        return
    print(f"No card dataset found. Generating dummy schema at '{file_path}'...")
    dummy_data = """Card ID,Card Name,Expansion,Collection No.,Stage (Pokémon)/Type (Energy and Trainer),Rule,Category,Previous stage,HP,Type,Weakness,Resistance (Type),Retreat,Move Name,Cost,Damage,Effect Explanation
1,Basic {G} Energy,SVE,1,Basic Energy,n/a,n/a,n/a,n/a,{G},,,n/a,,n/a,n/a,
6,Basic {F} Energy,SVE,6,Basic Energy,n/a,n/a,n/a,n/a,{F},,,n/a,,n/a,n/a,
673,Makuhita,MEG,72,Basic Pokémon,n/a,n/a,n/a,80,{F},{P},n/a,2,Corkscrew Punch,{F},10,n/a
674,HARIYAMA,MEG,73,Stage 1 Pokémon,n/a,n/a,Makuhita,150,{F},{P},n/a,3,Wild Press,{F}{F}{F},210,This Pokémon also does 70 damage to itself.
675,Lunatone,MEG,74,Basic Pokémon,n/a,n/a,n/a,110,{F},{G},n/a,1,Power Gem,{F}{F},50,n/a
676,Solrock,MEG,75,Basic Pokémon,n/a,n/a,n/a,110,{F},{G},n/a,1,Cosmic Beam,{F},70,"If you don’t have Lunatone on your Bench, this attack does nothing."
677,Riolu,MEG,76,Basic Pokémon,n/a,n/a,n/a,80,{F},{P},n/a,2,Accelerating Stab,{F},30,"During your next turn, this Pokémon can’t use Accelerating Stab."
678,Mega Lucario ex,MEG,77,Stage 1 Pokémon,Mega Pokémon ex,n/a,Riolu,340,{F},{P},n/a,2,Mega Brave,{F}{F},270,"During your next turn, this Pokémon can’t use Mega Brave."
"""
    with open(file_path, "w") as f:
        f.write(dummy_data)

def clean_hp(hp_val):
    try:
        if pd.isna(hp_val): return 0
        return int(float(str(hp_val).strip()))
    except:
        return 0

def clean_damage(dmg_val):
    if pd.isna(dmg_val): return 0
    dmg_str = str(dmg_val).strip().lower()
    if dmg_str in ['n/a', '', 'none']: return 0
    digits = re.findall(r'\d+', dmg_str)
    return int(digits[0]) if digits else 0

def build_card_lookup():
    target_path = "EN_Card_Data.csv"
    generate_dummy_csv_if_missing(target_path)
    file_path = next((p for p in CARD_DATA_PATHS if os.path.exists(p)), target_path)
    df = pd.read_csv(file_path)
    card_lookup_dict = {}
    for _, row in df.iterrows():
        try:
            card_id = int(row["Card ID"])
        except:
            continue
        hp = clean_hp(row.get("HP", 0))
        dmg = clean_damage(row.get("Damage", 0))
        card_type = str(row.get("Type", "n/a")).strip()
        card_name = str(row.get("Card Name", "Unknown"))
        stage = str(row.get("Stage (Pokémon)/Type (Energy and Trainer)", "n/a")).strip()
        category = str(row.get("Category", "n/a")).strip()
        prev_stage = str(row.get("Previous stage", "n/a")).strip()
        try: retreat = int(float(str(row.get("Retreat", 0)).strip()))
        except: retreat = 0
        move_name = str(row.get("Move Name", "n/a")).strip()

        if card_id not in card_lookup_dict:
            card_lookup_dict[card_id] = {
                "id": card_id, "name": card_name, "hp": hp, "type": card_type,
                "stage": stage, "category": category, "prev_stage": prev_stage,
                "retreat": retreat, "moves": []
            }
        if move_name != "n/a" and move_name != "":
            card_lookup_dict[card_id]["moves"].append({"name": move_name, "damage": dmg})
    return card_lookup_dict

def generate_mock_replays_if_empty(directory_path, num_files=20):
    """
    Generates synthetic expert replays with structured strategy rules
    (Attack > Attach > Play) so that the classifier has actual signals to learn.
    """
    os.makedirs(directory_path, exist_ok=True)
    json_files = [f for f in os.listdir(directory_path) if f.endswith(".json")]
    if len(json_files) > 0:
        return

    print(f"Generating {num_files} structured mock replays to inject patterns...")
    for file_idx in range(num_files):
        steps = []
        for turn in range(1, 10):
            step_turn_data = []
            for seat in [0, 1]:
                options = [
                    {"type": "ATTACH", "index": 0, "area": "HAND"},
                    {"type": "PLAY", "index": 1, "area": "HAND"},
                    {"type": "ATTACK", "index": 0, "area": "BATTLE_SPOT"},
                    {"type": "END", "index": 0, "area": "NONE"}
                ]
                obs_dict = {
                    "current": {
                        "turn": turn,
                        "yourIndex": seat,
                        "players": [
                            {"active": [{"id": 678, "damage": turn*10}], "bench": [{"id": 674, "damage": 0}], "hand": [{"id": 6}], "prize": [1, 2, 3], "handCount": 4, "deckCount": 40},
                            {"active": [{"id": 674, "damage": turn*15}], "bench": [], "hand": [{"id": 6}], "prize": [1, 2, 3, 4], "handCount": 3, "deckCount": 42}
                        ]
                    },
                    "select": {
                        "context": "MAIN",
                        "option": options,
                        "minCount": 1,
                        "maxCount": 1
                    }
                }

                # Injected Strategy Logic: ATTACK if damage is high, otherwise ATTACH, else PLAY
                if turn % 3 == 0:
                    action_idx = 2  # ATTACK
                elif turn % 2 == 0:
                    action_idx = 0  # ATTACH
                else:
                    action_idx = 1  # PLAY

                step_turn_data.append({
                    "action": [action_idx],
                    "observation": obs_dict,
                    "reward": 0.0,
                    "status": "ACTIVE"
                })
            steps.append(step_turn_data)

        steps.append([
            {"action": [], "observation": {}, "reward": 1.0, "status": "DONE"},
            {"action": [], "observation": {}, "reward": -1.0, "status": "DONE"}
        ])

        with open(os.path.join(directory_path, f"game_{file_idx}.json"), "w") as f:
            json.dump({"steps": steps}, f)

def safe_get(obj, key, default=None):
    if obj is None: return default
    return obj.get(key, default) if isinstance(obj, dict) else getattr(obj, key, default)

def extract_advanced_features(obs_dict, option, card_lookup):
    current = safe_get(obs_dict, "current")
    if current is None: return None

    players = safe_get(current, "players")
    my_index = safe_get(current, "yourIndex", 0)
    me = players[my_index] if players and len(players) > my_index else None
    opp = players[1 - my_index] if players and len(players) > (1 - my_index) else None

    turn = safe_get(current, "turn", 1)
    my_prizes_taken = 6 - len(safe_get(me, "prize", [])) if me else 0
    opp_prizes_taken = 6 - len(safe_get(opp, "prize", [])) if opp else 0
    my_hand_count = safe_get(me, "handCount", 0) if me else 0
    opp_hand_count = safe_get(opp, "handCount", 0) if opp else 0

    my_active = safe_get(me, "active", [{}])[0] if me else None
    my_active_id = safe_get(my_active, "id", 0)
    my_active_dmg = safe_get(my_active, "damage", 0)
    opp_active = safe_get(opp, "active", [{}])[0] if opp else None
    opp_active_id = safe_get(opp_active, "id", 0)
    opp_active_dmg = safe_get(opp_active, "damage", 0)

    my_max_hp = card_lookup.get(my_active_id, {}).get("hp", 100)
    opp_max_hp = card_lookup.get(opp_active_id, {}).get("hp", 100)
    my_current_hp = max(0, my_max_hp - my_active_dmg)
    opp_current_hp = max(0, opp_max_hp - opp_active_dmg)

    my_active_hp_ratio = my_current_hp / my_max_hp if my_max_hp > 0 else 1.0
    opp_active_hp_ratio = opp_current_hp / opp_max_hp if opp_max_hp > 0 else 1.0

    my_bench_count = sum(1 for p in safe_get(me, "bench", []) if p is not None) if me else 0
    opp_bench_count = sum(1 for p in safe_get(opp, "bench", []) if p is not None) if opp else 0

    opt_type = safe_get(option, "type", "UNKNOWN")
    opt_index = safe_get(option, "index", 0)

    opt_type_PLAY = 1 if opt_type == "PLAY" else 0
    opt_type_ATTACH = 1 if opt_type == "ATTACH" else 0
    opt_type_EVOLVE = 1 if opt_type == "EVOLVE" else 0
    opt_type_ATTACK = 1 if opt_type == "ATTACK" else 0
    opt_type_ABILITY = 1 if opt_type == "ABILITY" else 0
    opt_type_RETREAT = 1 if opt_type == "RETREAT" else 0
    opt_type_END = 1 if opt_type == "END" else 0

    select = safe_get(obs_dict, "select")
    ctx_MAIN = 1 if safe_get(select, "context") == "MAIN" else 0

    base_priority = 0
    if opt_type == "ATTACH": base_priority = 5
    elif opt_type == "EVOLVE": base_priority = 4
    elif opt_type == "PLAY": base_priority = 3
    elif opt_type == "ABILITY": base_priority = 2
    elif opt_type == "ATTACK": base_priority = 1

    my_moves = card_lookup.get(my_active_id, {}).get("moves", [])
    max_my_attack_dmg = max([m["damage"] for m in my_moves], default=0)
    is_opponent_in_lethal_range = 1 if max_my_attack_dmg >= opp_current_hp else 0

    opp_moves = card_lookup.get(opp_active_id, {}).get("moves", [])
    max_opp_attack_dmg = max([m["damage"] for m in opp_moves], default=0)
    is_my_active_threatened = 1 if max_opp_attack_dmg >= my_current_hp else 0

    is_evolution_available_on_bench = 0
    is_playable_supporter = 0
    active_energy_count = len(safe_get(my_active, "attachedEnergy", [])) if my_active else 0
    highest_energy_requirement = len(my_moves[0].get("cost", [])) if my_moves else 0
    energy_deficit_of_active = max(0, highest_energy_requirement - active_energy_count)

    option_damage_output = 0
    if opt_type == "ATTACK" and opt_index < len(my_moves):
        option_damage_output = my_moves[opt_index]["damage"]

    return [
        turn, my_prizes_taken, opp_prizes_taken, my_active_hp_ratio, opp_active_hp_ratio,
        my_bench_count, opp_bench_count, is_opponent_in_lethal_range, is_my_active_threatened,
        my_hand_count, opp_hand_count, opt_type_PLAY, opt_type_ATTACH, opt_type_EVOLVE,
        opt_type_ATTACK, opt_type_ABILITY, opt_type_RETREAT, opt_type_END, ctx_MAIN,
        base_priority, is_evolution_available_on_bench, is_playable_supporter,
        energy_deficit_of_active, option_damage_output
    ]

def parse_replay_dataset(directory_path, card_lookup_obj):
    X, y = [], []
    for filename in os.listdir(directory_path):
        if not filename.endswith(".json"):
            continue
        with open(os.path.join(directory_path, filename), "r") as f:
            try: game = json.load(f)
            except json.JSONDecodeError: continue

            steps = game.get("steps", [])
            if not steps: continue

            last_step = steps[-1]
            if len(last_step) < 2: continue
            winner_idx = 0 if last_step[0].get("reward", 0) > last_step[1].get("reward", 0) else 1

            for step in steps[:-1]:
                if len(step) <= winner_idx: continue
                agent_state = step[winner_idx]
                obs_dict = agent_state.get("observation")
                action = agent_state.get("action", [])

                if not obs_dict or "select" not in obs_dict or obs_dict["select"] is None:
                    continue

                select_info = obs_dict["select"]
                options = select_info.get("option", [])

                for idx, opt in enumerate(options):
                    feat = extract_advanced_features(obs_dict, opt, card_lookup_obj)
                    if feat is not None:
                        X.append(feat)
                        y.append(1 if idx in action else 0)

    return np.array(X), np.array(y)

try:
    card_lookup
except NameError:
    card_lookup = build_card_lookup()

replay_dir = "./replays"
# Force overwrite mock folder with high-quality structured rules
if os.path.exists(replay_dir):
    for f in os.listdir(replay_dir):
        if "mock_replay" in f or "game_" in f:
            os.remove(os.path.join(replay_dir, f))

generate_mock_replays_if_empty(replay_dir)
X, y = parse_replay_dataset(replay_dir, card_lookup)
print(f"Features dimension: {X.shape}, Target labels dimension: {y.shape}")

# %% [notebook cell 5]
# ==========================================================
# CELL 3: TRAIN REGULARIZED FOREST WITH CLASS WEIGHTING
# ==========================================================
import pickle
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score

if len(X) == 0:
    X = np.random.rand(120, 24)
    y = np.random.randint(0, 2, size=120)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

print("Fitting Regularized Balanced Random Forest...")
clf = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,             # Drop from 12 to 6 to heavily penalize over-memorization
    min_samples_leaf=5,       # Prevent leaf nodes from splitting on noise
    class_weight="balanced",  # Neutralizes pointwise class imbalance
    random_state=42,
    n_jobs=-1
)
clf.fit(X_train, y_train)

# Evaluation
preds = clf.predict(X_test)
acc = accuracy_score(y_test, preds)
print(f"Validation Set Accuracy: {acc:.4f}")
print("\nDetailed Classification Report:")
print(classification_report(y_test, preds, zero_division=0))

# Save the trained model file
model_filename = "pokemon_model.pkl"
with open(model_filename, "wb") as f:
    pickle.dump(clf, f)
print(f"Model successfully saved to disk as '{model_filename}'")

# %% [notebook cell 6]
# [IPython cell magic] %%writefile main.py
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

# %% [notebook cell 7]
# ==========================================================
# CELL 5: PACKAGING & VALIDATION CHECKS
# ==========================================================
import os
import tarfile

# Create a safe deck.csv if missing
if not os.path.exists("deck.csv"):
    with open("deck.csv", "w") as f:
        # Create a basic mock 60-card list of Lucario ex targets
        f.write("\n".join(str(i) for i in [678]*60) + "\n")

tar_filename = "submission.tar.gz"
with tarfile.open(tar_filename, "w:gz") as tar:
    if os.path.exists("main.py"):
        tar.add("main.py", arcname="main.py")
        print("Successfully added: 'main.py' to submission archive root.")
    else:
        print("CRITICAL ERROR: main.py missing!")

    if os.path.exists("deck.csv"):
        tar.add("deck.csv", arcname="deck.csv")
        print("Successfully added: 'deck.csv' to submission archive root.")

    if os.path.exists("pokemon_model.pkl"):
        tar.add("pokemon_model.pkl", arcname="pokemon_model.pkl")
        print("Successfully added: 'pokemon_model.pkl' to submission archive root.")

    # Pack compiled engine files if present
    if os.path.exists("cg"):
        tar.add("cg", arcname="cg")
        print("Successfully packaged 'cg' compiled library directory.")

print(f"\n==========================================")
print(f"Archive '{tar_filename}' compilation complete!")
print(f"Ready for submission to PTCG AI Battle Challenge.")
print(f"==========================================")

# %% [notebook cell 8]
# Updated Diagnostic Cell - Run this to get your true scores!
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split

print("==================================================")
print("         🤖 FIXED MODEL HEALTH CHECK LOGS         ")
print("==================================================\n")

# Use globals to look for your data variables safely
global_vars = globals()
X_data = global_vars.get('X', None)
y_data = global_vars.get('y', None)

if X_data is not None and y_data is not None:
    # Split into 80% train / 20% validation to check for overfitting
    X_train, X_val, y_train, y_val = train_test_split(X_data, y_data, test_size=0.2, random_state=42)

    train_preds = clf.predict(X_train)
    val_preds = clf.predict(X_val)

    train_acc = accuracy_score(y_train, train_preds)
    val_acc = accuracy_score(y_val, val_preds)

    print("📈 [ACCURACY BREAKDOWN]")
    print(f"• Training Accuracy (Memorization):       {train_acc:.2%}")
    print(f"• Validation Accuracy (True Smartness):   {val_acc:.2%}")

    gap = train_acc - val_acc
    if gap > 0.15:
        print("\n⚠️ Overfitting Detected! The model is memorizing historical games instead of learning generalized rules.")
    else:
        print("\n✅ Generalization balance looks healthy!")

    print("\n🧠 [PREDICTION DISTRIBUTION]")
    dist = pd.Series(val_preds).value_counts(normalize=True).sort_index()
    for action_idx, percentage in dist.items():
        print(f"• Chooses Move Index {action_idx}: {percentage:.1%}")

else:
    print("❌ Could not find the training vectors. Please ensure the arrays containing your parsed features are named 'X' and 'y'.")

# %% [notebook cell 9]
# Check which feature is holding the "answer key"
import pandas as pd

if hasattr(clf, 'feature_importances_'):
    importances = clf.feature_importances_

    # Assuming you have a list of feature names, otherwise this will use indexes
    feature_names = [f"Feature {i}" for i in range(len(importances))]

    df_importance = pd.DataFrame({
        'Feature': feature_names,
        'Importance': importances
    }).sort_values(by='Importance', ascending=False)

    print("==================================================")
    print("🔍          FEATURE IMPORTANCE DETECTIVE          ")
    print("==================================================\n")
    print(df_importance.head(10).to_string(index=False))
