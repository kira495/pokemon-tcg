# Extracted from ptcg-metagraph-archived-tactical-research.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import base64
import json
import os
import glob
import io
import uuid
import random
import pandas as pd

try:
    from PIL import Image
    _HAS_PIL = True
except Exception:
    _HAS_PIL = False

from IPython.display import HTML, display

# Initialize user namespace safely at the top
_user_ns = globals()
try:
    _user_ns = get_ipython().user_ns
except Exception:
    pass

# === USER CONFIG ==============================================================
CSV_PATH = "/kaggle/input/datasets/lucifer19/pokemon-cards-v1/final_pokemon_cards_database.csv"

LOCAL_CARD_IMAGE_DIR = r"/kaggle/input/datasets/lucifer19/card-images-v1/content/card_images_en"
KAGGLE_CARD_IMAGE_DIR = "/kaggle/input/datasets/lucifer19/card-images-v1/content/card_images_en"

LOCAL_BOARD_IMAGE_PATH = r"/kaggle/input/datasets/lucifer19/card-images-v1/content/card_images_en"
KAGGLE_BOARD_IMAGE_PATH = "/kaggle/input/datasets/lucifer19/pokemon-table/table.png"

MAX_CARDS_TO_LOAD = 1200
ROSTER_SIZE = 16
THUMBNAIL_SIZE = (180, 250)
JPEG_QUALITY = 70
SEED = 42
# =============================================================================

# --- PARSING HELPERS ---
def first_non_null(series, default="Unknown"):
    for val in series:
        if val is not None and not pd.isna(val) and str(val).strip() != "":
            return str(val)
    return default

def safe_int(value, default=0):
    if pd.isna(value) or value is None:
        return default
    try:
        val_str = "".join(c for c in str(value) if c.isdigit() or c == '-')
        if not val_str:
            return default
        return int(val_str)
    except Exception:
        return default

def parse_damage(value):
    if pd.isna(value) or value is None or str(value).strip() == "":
        return 0
    val_str = str(value).strip()
    cleaned = "".join(c for c in val_str if c.isdigit())
    if not cleaned:
        return 0
    try:
        num = int(cleaned)
        if "x" in val_str.lower() or "×" in val_str:
            return num * 2  # Average representation for simulation
        return num
    except Exception:
        return 0

def parse_energy_cost(value):
    if pd.isna(value) or value is None or str(value).strip() == "":
        return 2
    val_str = str(value).strip()
    count = val_str.count("{")
    if count > 0:
        return count
    bullet_count = val_str.count("●")
    if bullet_count > 0:
        return bullet_count
    return 2

def parse_type(value):
    if pd.isna(value) or value is None or str(value).strip() == "":
        return "Colorless"
    val_str = str(value).strip().replace("{", "").replace("}", "").strip()
    type_map = {
        'G': 'Grass', 'R': 'Fire', 'W': 'Water', 'L': 'Lightning',
        'P': 'Psychic', 'F': 'Fighting', 'D': 'Darkness', 'M': 'Metal',
        'N': 'Dragon', 'C': 'Colorless'
    }
    return type_map.get(val_str, val_str)

def infer_prize(rule, name):
    rule_str = str(rule).lower() if not pd.isna(rule) else ""
    name_str = str(name).lower()
    if "ex" in name_str or "v" in name_str or "gx" in name_str or "star" in name_str or "tera" in name_str or "ace spec" in rule_str:
        return 2
    return 1

def infer_role(text, dmg, hp, cost):
    text_clean = str(text).lower()
    if dmg >= 80:
        return "Attacker"
    elif hp >= 150:
        return "Tank"
    elif "draw" in text_clean or "search" in text_clean or "attach" in text_clean:
        return "Support"
    return "Attacker"

# --- PATH RESOLUTION ---
def resolve_existing_path(paths):
    for p in paths:
        if p and os.path.exists(p):
            return p
    return None

def find_csv_path():
    candidates = [
        CSV_PATH,
        "/kaggle/input/datasets/lucifer19/pokemon-cards-v1/final_pokemon_cards_database.csv",
        "./final_pokemon_cards_database.csv"
    ]
    path = resolve_existing_path(candidates)
    if path:
        return path
    hits = glob.glob("/kaggle/input/**/final_pokemon_cards_database.csv", recursive=True)
    if hits:
        return hits[0]
    return None

def find_card_image_dir():
    candidates = [
        LOCAL_CARD_IMAGE_DIR,
        KAGGLE_CARD_IMAGE_DIR,
        "/kaggle/input/datasets/lucifer19/card-images-v1/content/card_images_en",
        "/kaggle/input/card_images_en"
    ]
    path = resolve_existing_path(candidates)
    if path:
        return path
    for pat in ["/kaggle/input/**/card_images_en", "/kaggle/input/**/card-images*/**"]:
        for h in glob.glob(pat, recursive=True):
            if os.path.isdir(h):
                return h
    for ext in ["*.jpeg", "*.jpg", "*.png", "*.webp"]:
        hits = glob.glob(f"/kaggle/input/**/{ext}", recursive=True)
        if hits:
            return os.path.dirname(hits[0])
    if os.path.exists("./card_images_en"):
        return "./card_images_en"
    return None

def find_board_image():
    candidates = [
        KAGGLE_BOARD_IMAGE_PATH,
        LOCAL_BOARD_IMAGE_PATH,
        "/kaggle/input/datasets/lucifer19/pokemon-table/table.png",
    ]
    for c in candidates:
        if not c:
            continue
        if os.path.isdir(c):
            t_path = os.path.join(c, "table.png")
            if os.path.exists(t_path):
                return t_path
        elif os.path.exists(c):
            return c
            
    hits = glob.glob("/kaggle/input/**/table.png", recursive=True)
    if hits:
        return hits[0]
    if os.path.exists("./table.png"):
        return "./table.png"
    return None

def discover_card_images(card_dir):
    if not card_dir or not os.path.exists(card_dir):
        return []
    extensions = [".png", ".jpg", ".jpeg", ".webp"]
    found = []
    for ext in extensions:
        found.extend(glob.glob(os.path.join(card_dir, "**", f"*{ext}"), recursive=True))
        found.extend(glob.glob(os.path.join(card_dir, f"*{ext}")))
        
    seen = set()
    dedup = []
    for f in found:
        abs_p = os.path.abspath(f)
        if abs_p not in seen and not f.endswith("table.png"):
            seen.add(abs_p)
            dedup.append(f)
    return dedup[:MAX_CARDS_TO_LOAD]

def compress_image_to_base64(path, size=THUMBNAIL_SIZE, quality=JPEG_QUALITY):
    if not path or not os.path.exists(path):
        return ""
    try:
        if _HAS_PIL:
            with Image.open(path) as im:
                im = im.convert("RGB")
                im.thumbnail(size)
                buf = io.BytesIO()
                im.save(buf, "JPEG", quality=quality, optimize=True)
                return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode("utf-8")
        else:
            with open(path, "rb") as f:
                data = f.read()
            ext = path.rsplit(".", 1)[-1].lower()
            mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(ext, "image/jpeg")
            return f"data:{mime};base64," + base64.b64encode(data).decode("utf-8")
    except Exception:
        return ""

def image_to_data_uri(path):
    if not path or not os.path.exists(path):
        return ""
    try:
        ext = path.rsplit(".", 1)[-1].lower()
        mime = {"png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg", "webp": "image/webp"}.get(ext, "image/jpeg")
        with open(path, "rb") as f:
            data = f.read()
        return f"data:{mime};base64," + base64.b64encode(data).decode("utf-8")
    except Exception:
        return ""

def build_image_base64_map(image_paths):
    base64_map = {}
    pil_count = 0
    limit = MAX_CARDS_TO_LOAD if _HAS_PIL else 40
    for path in image_paths[:limit]:
        b64 = compress_image_to_base64(path)
        if b64:
            basename = os.path.basename(path)
            base64_map[basename] = b64
            rel = os.path.relpath(path, start=os.path.dirname(path))
            base64_map[rel] = b64
            pil_count += 1
    return base64_map, pil_count

def aggregate_csv_cards(df):
    basename_to_card = {}
    stem_to_card = {}
    
    if 'image_path' in df.columns:
        grouped = df.groupby('image_path')
        for img_path, group in grouped:
            basename = os.path.basename(str(img_path))
            stem = os.path.splitext(basename)[0]
            
            card_name = first_non_null(group["Card Name"], default="Unknown")
            hp = safe_int(first_non_null(group.get("HP"), None), 100)
            
            max_dmg = 0
            if "Damage" in group.columns:
                max_dmg = max([parse_damage(x) for x in group["Damage"]], default=0)
            if max_dmg == 0:
                max_dmg = 50
                
            cost = 2
            if "Cost" in group.columns:
                idx_max = group["Damage"].apply(parse_damage).idxmax() if "Damage" in group.columns else None
                if idx_max is not None and idx_max in group.index:
                    cost = parse_energy_cost(group.loc[idx_max, "Cost"])
                else:
                    cost = parse_energy_cost(first_non_null(group["Cost"], None))
                    
            card_type = parse_type(first_non_null(group.get("Type"), "Colorless"))
            weak = parse_type(first_non_null(group.get("Weakness"), "None"))
            rule = first_non_null(group.get("Rule"), "")
            prize = infer_prize(rule, card_name)
            
            moves = []
            if "Move Name" in group.columns:
                for _, row in group.iterrows():
                    move_name = row.get("Move Name")
                    if pd.notna(move_name) and str(move_name).strip() != "":
                        moves.append({
                            "name": str(move_name),
                            "cost": str(row.get("Cost", "")),
                            "dmg": str(row.get("Damage", "")),
                            "effect": str(row.get("Effect Explanation", ""))
                        })
            
            role = "Attacker"
            if group["Effect Explanation"].notna().any():
                exp = first_non_null(group["Effect Explanation"], "")
                role = infer_role(exp, max_dmg, hp, cost)
            
            card_obj = {
                "name": card_name,
                "hp": hp,
                "dmg": max_dmg,
                "cost": cost,
                "prize": prize,
                "type": card_type,
                "weak": weak,
                "syn": round(random.uniform(0.3, 0.9), 2),
                "dpe": round(max_dmg / max(cost, 1), 1),
                "role": role,
                "moves": moves,
                "filename": basename,
                "image_path": str(img_path),
                "stage": first_non_null(group.get("Stage (Pokémon)/Type (Energy and Trainer)"), "Basic Pokémon"),
                "previousStage": first_non_null(group.get("Previous stage"), "")
            }
            
            basename_to_card[basename.lower()] = card_obj
            stem_to_card[stem.lower()] = card_obj
            
    return basename_to_card, stem_to_card

# --- MAIN EXECUTION PIPELINE ---
actual_csv = find_csv_path()
csv_loaded = "yes" if actual_csv else "no"

basename_to_card = {}
stem_to_card = {}
df_rows = 0

if actual_csv:
    try:
        df = pd.read_csv(actual_csv)
        df_rows = len(df)
        basename_to_card, stem_to_card = aggregate_csv_cards(df)
    except Exception as e:
        print(f"Warning: Failed to load CSV: {e}")

card_dir = find_card_image_dir()
board_img = find_board_image()
discovered = discover_card_images(card_dir)
b64_map, b64_count = build_image_base64_map(discovered)

resolved_cards = []
fallback_cards = []
example_resolved = []

for path in discovered[:MAX_CARDS_TO_LOAD]:
    basename = os.path.basename(path).lower()
    stem = os.path.splitext(basename)[0].lower()
    
    card_data = None
    if basename in basename_to_card:
        card_data = basename_to_card[basename]
    elif stem in stem_to_card:
        card_data = stem_to_card[stem]
        
    b64 = b64_map.get(os.path.basename(path), b64_map.get(os.path.relpath(path, os.path.dirname(path)), ""))
    
    if card_data:
        c_copy = dict(card_data)
        c_copy["img"] = b64
        c_copy["id"] = f"card_{len(resolved_cards) + len(fallback_cards)}"
        resolved_cards.append(c_copy)
        if len(example_resolved) < 5:
            example_resolved.append(f"  {os.path.basename(path)} -> {c_copy['name']}")
    else:
        name_clean = os.path.basename(path).rsplit(".", 1)[0].replace("_", " ").replace("-", " ").title()
        hp = 120
        dmg = 60
        if "ex" in name_clean.lower():
            hp = 220
            dmg = 120
        types_list = ["Fire", "Water", "Grass", "Electric", "Psychic", "Fighting", "Dark", "Metal", "Dragon", "Colorless"]
        card_type = random.choice(types_list)
        weakness = random.choice(types_list + ["None"])
        c_fallback = {
            "id": f"card_{len(resolved_cards) + len(fallback_cards)}",
            "name": name_clean,
            "filename": os.path.basename(path),
            "image_path": path,
            "img": b64,
            "hp": hp,
            "dmg": dmg,
            "cost": 2,
            "prize": 2 if hp >= 200 else 1,
            "type": card_type,
            "weak": weakness,
            "syn": round(random.uniform(0.3, 0.9), 2),
            "dpe": dmg / 2.0,
            "role": "Attacker",
            "moves": [],
            "stage": "Basic Pokémon",
            "previousStage": ""
        }
        fallback_cards.append(c_fallback)

final_index = resolved_cards + fallback_cards

# Diagnostics print
print(f"CSV loaded: {csv_loaded}")
print(f"CSV rows: {df_rows}")
print(f"Unique CSV image basenames: {len(basename_to_card)}")
print(f"Discovered image files: {len(discovered)}")
print(f"Resolved real card names: {len(resolved_cards)}")
print(f"Fallback filename names: {len(fallback_cards)}")
print("Example resolved cards:")
for ex in example_resolved:
    print(ex)

# Styling variables with _user_ns
INK = _user_ns.get("INK", "#0d1321")
PAPER = _user_ns.get("PAPER", "#1a2538")
FG = _user_ns.get("FG", "#e2e8f0")
MUTE = _user_ns.get("MUTE", "#94a3b8")
TEAL = _user_ns.get("TEAL", "#2dd4bf")
CYAN = _user_ns.get("CYAN", "#38bdf8")
AMBER = _user_ns.get("AMBER", "#fbbf24")
PINK = _user_ns.get("PINK", "#f43f5e")

board_data_uri = image_to_data_uri(board_img) if board_img else ""

uid = "poke_arena_" + uuid.uuid4().hex[:8]

_PAYLOAD = {
    "uid": uid,
    "bg": board_data_uri,
    "roster": final_index,
    "colors": {
        "INK": INK, "PAPER": PAPER, "FG": FG, "MUTE": MUTE, 
        "TEAL": TEAL, "CYAN": CYAN, "AMBER": AMBER, "PINK": PINK
    }
}

html_code = f"""
<div id="{uid}_app" style="font-family: 'Inter', system-ui, -apple-system, sans-serif; max-width: 1120px; margin: 0 auto; background-color: {INK}; color: {FG}; border-radius: 16px; overflow: hidden; box-shadow: 0 25px 50px -12px rgba(0, 0, 0, 0.5); border: 1px solid rgba(255,255,255,0.1);">
    
    <!-- HEADER -->
    <div style="background: linear-gradient(90deg, {PAPER}, {INK}); padding: 12px 20px; border-bottom: 1px solid rgba(255,255,255,0.05); display: flex; justify-content: space-between; align-items: center;">
        <div>
            <div style="margin: 0; font-size: 16px; font-weight: 800; letter-spacing: 0.5px; color: #fff;">
                <span style="color: {TEAL}">TCG BATTLE</span> TEST ARENA PRO
            </div>
        </div>
        <div style="display: flex; align-items: center; gap: 12px;">
            <button id="{uid}_sound_toggle" style="background: rgba(255,255,255,0.08); color: #fff; border: 1px solid rgba(255,255,255,0.1); border-radius: 6px; padding: 4px 8px; font-size: 11px; font-weight: 600; cursor: pointer; transition: 0.2s;">
                🔇 SOUND: OFF
            </button>
            <div id="{uid}_connection_status" style="display: flex; align-items: center; gap: 6px; font-size: 11px; font-weight: 600; color: {CYAN}; background: rgba(56, 189, 248, 0.1); padding: 4px 10px; border-radius: 999px; border: 1px solid rgba(56, 189, 248, 0.2);">
                <div style="width: 6px; height: 6px; background: {CYAN}; border-radius: 50%; box-shadow: 0 0 8px {CYAN};"></div>
                SYSTEM ACTIVE
            </div>
        </div>
    </div>

    <!-- MAIN TWO-COLUMN VIEW -->
    <div style="display: flex; flex-wrap: wrap; padding: 14px; gap: 16px;">
        
        <!-- LEFT: BATTLEFIELD -->
        <div style="flex: 2; min-width: 480px;">
            <div style="position: relative; border-radius: 12px; overflow: hidden; border: 1px solid rgba(255,255,255,0.1); box-shadow: 0 10px 30px rgba(0,0,0,0.5); background: #000;">
                <canvas id="{uid}_board" style="width: 100%; display: block;"></canvas>
                
                <!-- HUD Overlays -->
                <div id="{uid}_hud_top" style="position: absolute; top: 10px; left: 10px; right: 10px; display: flex; justify-content: space-between; pointer-events: none;">
                    <div style="background: rgba(0,0,0,0.7); backdrop-filter: blur(4px); padding: 5px 10px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.08);">
                        <div style="font-size: 8px; color: {MUTE}; font-weight: 700; letter-spacing: 1px;">AGENT PLAYER</div>
                        <div id="{uid}_agent_name" style="font-size: 12px; font-weight: 800; color: {TEAL}; text-transform: uppercase;">AWAITING ASSIGNMENT</div>
                    </div>
                    <div style="background: rgba(0,0,0,0.7); backdrop-filter: blur(4px); padding: 5px 10px; border-radius: 6px; border: 1px solid rgba(255,255,255,0.08); text-align: right;">
                        <div style="font-size: 8px; color: {MUTE}; font-weight: 700; letter-spacing: 1px;">OPPONENT PLAYER</div>
                        <div id="{uid}_opp_name" style="font-size: 12px; font-weight: 800; color: {PINK}; text-transform: uppercase;">AWAITING ASSIGNMENT</div>
                    </div>
                </div>

                <div id="{uid}_winner_banner" style="position: absolute; top: 50%; left: 0; right: 0; transform: translateY(-50%); text-align: center; background: rgba(0,0,0,0.9); padding: 16px; border-top: 1px solid {AMBER}; border-bottom: 1px solid {AMBER}; display: none; backdrop-filter: blur(8px);">
                    <div style="font-size: 11px; color: {AMBER}; font-weight: 700; letter-spacing: 3px; margin-bottom: 2px;">MATCH COMPLETE</div>
                    <div id="{uid}_winner_text" style="font-size: 22px; font-weight: 900; color: #fff; text-shadow: 0 0 15px rgba(255,255,255,0.5);"></div>
                </div>
            </div>

            <!-- CONTROLS -->
            <div style="display: flex; gap: 8px; margin-top: 10px;">
                <button id="{uid}_btn_play" style="flex: 1; background: {TEAL}; color: #000; border: none; border-radius: 6px; padding: 10px; font-weight: 800; font-size: 12px; cursor: pointer; display: flex; justify-content: center; align-items: center; gap: 6px; transition: all 0.2s;" disabled>
                    ▶ RUN TCG BATTLE SIMULATION
                </button>
                <button id="{uid}_btn_reset" style="background: {PAPER}; color: {FG}; border: 1px solid rgba(255,255,255,0.1); border-radius: 6px; padding: 10px 16px; font-weight: 600; font-size: 12px; cursor: pointer; transition: all 0.2s;">
                    ⟲ RESET
                </button>
            </div>
        </div>

        <!-- RIGHT: PANELS -->
        <div style="flex: 1; min-width: 300px; display: flex; flex-direction: column; gap: 10px; max-height: 480px;">
            
            <!-- MATCHUP ANALYSIS -->
            <div style="background: {PAPER}; border-radius: 10px; border: 1px solid rgba(255,255,255,0.05); padding: 12px; font-size: 12px;">
                <div style="font-size: 11px; font-weight: 800; color: {CYAN}; margin-bottom: 8px; letter-spacing: 0.5px; display: flex; align-items: center; gap: 4px;">
                    TACTICAL SUMMARY
                </div>
                <div id="{uid}_analysis_content" style="color: {MUTE}; line-height: 1.4; min-height: 40px;">
                    Select cards below to analyze expected matchup dynamics.
                </div>
                
                <div style="margin-top: 8px; display: flex; gap: 6px;">
                    <div style="flex: 1; background: rgba(0,0,0,0.3); border-radius: 6px; padding: 6px; border: 1px solid rgba(255,255,255,0.02); text-align: center;">
                        <div style="font-size: 9px; color: {MUTE}; margin-bottom: 2px;">DPE ADVANTAGE</div>
                        <div id="{uid}_stat_dpe" style="font-size: 13px; font-weight: 800; color: #fff;">-</div>
                    </div>
                    <div style="flex: 1; background: rgba(0,0,0,0.3); border-radius: 6px; padding: 6px; border: 1px solid rgba(255,255,255,0.02); text-align: center;">
                        <div style="font-size: 9px; color: {MUTE}; margin-bottom: 2px;">WEAKNESS MODIFIER</div>
                        <div id="{uid}_stat_type" style="font-size: 13px; font-weight: 800; color: #fff;">-</div>
                    </div>
                </div>
            </div>

            <!-- MONTE CARLO SIMULATOR -->
            <div style="background: {PAPER}; border-radius: 10px; border: 1px solid rgba(255,255,255,0.05); padding: 12px;">
                <div style="font-size: 11px; font-weight: 800; color: {AMBER}; margin-bottom: 8px; letter-spacing: 0.5px; display: flex; align-items: center; gap: 4px;">
                    MONTE CARLO TEMPO SIMULATOR
                </div>
                
                <div style="display: flex; gap: 6px; margin-bottom: 10px;">
                    <button class="{uid}_mc_btn" data-n="100" style="flex:1; background: rgba(255,255,255,0.05); color: {FG}; border: 1px solid rgba(255,255,255,0.1); border-radius: 4px; padding: 4px; font-size: 10px; font-weight: 700; cursor: pointer;">100 MATCHES</button>
                    <button class="{uid}_mc_btn" data-n="300" style="flex:1; background: rgba(255,255,255,0.05); color: {FG}; border: 1px solid rgba(255,255,255,0.1); border-radius: 4px; padding: 4px; font-size: 10px; font-weight: 700; cursor: pointer;">300 MATCHES</button>
                    <button class="{uid}_mc_btn" data-n="1000" style="flex:1; background: rgba(255,255,255,0.05); color: {FG}; border: 1px solid rgba(255,255,255,0.1); border-radius: 4px; padding: 4px; font-size: 10px; font-weight: 700; cursor: pointer;">1000 MATCHES</button>
                </div>

                <div style="position: relative; height: 20px; border-radius: 4px; overflow: hidden; background: rgba(0,0,0,0.5);">
                    <div id="{uid}_mc_bar_a" style="position: absolute; left: 0; top: 0; bottom: 0; width: 50%; background: {TEAL}; transition: width 0.5s ease;"></div>
                    <div id="{uid}_mc_bar_b" style="position: absolute; right: 0; top: 0; bottom: 0; width: 50%; background: {PINK}; transition: width 0.5s ease;"></div>
                    <div style="position: absolute; inset: 0; display: flex; justify-content: space-between; align-items: center; padding: 0 8px; font-size: 10px; font-weight: 800; color: #000; text-shadow: 0 0 2px rgba(255,255,255,0.8); pointer-events: none;">
                        <span id="{uid}_mc_val_a">50%</span>
                        <span id="{uid}_mc_val_b">50%</span>
                    </div>
                </div>
                <div id="{uid}_mc_status" style="font-size: 10px; color: {MUTE}; text-align: center; margin-top: 6px;">Ready to run Monte Carlo.</div>
            </div>

            <!-- BATTLE LOG -->
            <div style="background: {PAPER}; border-radius: 10px; border: 1px solid rgba(255,255,255,0.05); padding: 12px; flex: 1; display: flex; flex-direction: column; min-height: 120px; max-height: 180px;">
                <div style="font-size: 11px; font-weight: 800; color: {FG}; margin-bottom: 6px; letter-spacing: 0.5px;">BATTLE LOG</div>
                <div id="{uid}_log" style="flex: 1; overflow-y: auto; font-size: 11px; color: {MUTE}; font-family: monospace; line-height: 1.4; padding-right: 6px;">
                    <div style="opacity: 0.5;">Awaiting battle configuration...</div>
                </div>
            </div>
        </div>
    </div>

    <!-- SEARCH & SELECTION DRAWER -->
    <div style="background: rgba(0,0,0,0.2); border-top: 1px solid rgba(255,255,255,0.05); padding: 12px 16px;">
        <div style="display: flex; flex-wrap: wrap; gap: 8px; align-items: center; justify-content: space-between; margin-bottom: 10px;">
            <div style="font-size: 11px; font-weight: 700; color: {MUTE}; letter-spacing: 0.5px; display: flex; align-items: center; gap: 6px;">
                DATABASE SEARCH
                <span id="{uid}_warning_banner" style="display: none; background: rgba(251, 191, 36, 0.15); color: {AMBER}; padding: 2px 6px; border-radius: 4px; font-size: 9px; font-weight: 600; border: 1px solid rgba(251, 191, 36, 0.3);">
                    ⚠️ NO IMAGES LOADED (FALLBACK ACTIVE)
                </span>
            </div>
            
            <!-- SEARCH AND FILTER CONTROLS -->
            <div style="display: flex; gap: 6px; flex-wrap: wrap;">
                <input type="text" id="{uid}_search_input" placeholder="Search name or filename..." style="background: rgba(0,0,0,0.3); border: 1px solid rgba(255,255,255,0.1); border-radius: 4px; color: #fff; font-size: 11px; padding: 4px 8px; width: 160px; outline: none; transition: 0.2s;">
                
                <select id="{uid}_filter_type" style="background: {PAPER}; border: 1px solid rgba(255,255,255,0.1); border-radius: 4px; color: #fff; font-size: 11px; padding: 4px 6px; cursor: pointer; outline: none;">
                    <option value="">All Types</option>
                    <option value="Fire">Fire</option>
                    <option value="Water">Water</option>
                    <option value="Grass">Grass</option>
                    <option value="Electric">Electric</option>
                    <option value="Psychic">Psychic</option>
                    <option value="Fighting">Fighting</option>
                    <option value="Darkness">Darkness</option>
                    <option value="Metal">Metal</option>
                    <option value="Dragon">Dragon</option>
                    <option value="Colorless">Colorless</option>
                </select>

                <select id="{uid}_filter_role" style="background: {PAPER}; border: 1px solid rgba(255,255,255,0.1); border-radius: 4px; color: #fff; font-size: 11px; padding: 4px 6px; cursor: pointer; outline: none;">
                    <option value="">All Roles</option>
                    <option value="Attacker">Attacker</option>
                    <option value="Support">Support</option>
                    <option value="Tank">Tank</option>
                </select>

                <select id="{uid}_sort_by" style="background: {PAPER}; border: 1px solid rgba(255,255,255,0.1); border-radius: 4px; color: #fff; font-size: 11px; padding: 4px 6px; cursor: pointer; outline: none;">
                    <option value="name">Sort: Name</option>
                    <option value="hp">Sort: HP</option>
                    <option value="dmg">Sort: DMG</option>
                    <option value="syn">Sort: Synergy</option>
                    <option value="dpe">Sort: DPE</option>
                </select>
                
                <span id="{uid}_search_count" style="font-size: 11px; color: {MUTE}; align-self: center; margin-left: 4px;">Showing 0 of 0</span>
            </div>
        </div>
        
        <!-- CARDS GRID -->
        <div id="{uid}_cards_grid" style="display: grid; grid-template-columns: repeat(auto-fill, minmax(130px, 1fr)); gap: 10px; max-height: 240px; overflow-y: auto; padding-right: 6px; scrollbar-width: thin;">
            <!-- Rendered in JS -->
        </div>
    </div>

</div>

<style>
    #{uid}_cards_grid::-webkit-scrollbar {{ width: 6px; }}
    #{uid}_cards_grid::-webkit-scrollbar-track {{ background: transparent; }}
    #{uid}_cards_grid::-webkit-scrollbar-thumb {{ background-color: rgba(255,255,255,0.15); border-radius: 10px; }}
    #{uid}_log::-webkit-scrollbar {{ width: 4px; }}
    #{uid}_log::-webkit-scrollbar-track {{ background: transparent; }}
    #{uid}_log::-webkit-scrollbar-thumb {{ background-color: rgba(255,255,255,0.1); border-radius: 10px; }}
    
    .{uid}_roster_card {{
        background-color: {PAPER}; border-radius: 8px; border: 1px solid rgba(255,255,255,0.08);
        padding: 6px; display: flex; flex-direction: column; justify-content: space-between;
        transition: all 0.2s ease; position: relative;
    }}
    .{uid}_roster_card:hover {{ border-color: rgba(255,255,255,0.2); transform: translateY(-2px); }}
    
    .{uid}_roster_card.selected_agent {{ border-color: {TEAL}; box-shadow: 0 0 10px rgba(45, 212, 191, 0.25); }}
    .{uid}_roster_card.selected_opp {{ border-color: {PINK}; box-shadow: 0 0 10px rgba(244, 63, 94, 0.25); }}
    
    .{uid}_card_img_wrapper {{
        width: 100%; aspect-ratio: 2.2 / 3; border-radius: 6px; overflow: hidden;
        background: #000; position: relative; display: flex; align-items: center; justify-content: center;
    }}
    .{uid}_card_img_wrapper img {{ width: 100%; height: 100%; object-fit: cover; }}
    
    .{uid}_btn_pick {{
        flex: 1; border: none; border-radius: 4px; padding: 4px 0; font-size: 9px;
        font-weight: 800; cursor: pointer; transition: 0.15s; text-align: center;
    }}
    .{uid}_btn_pick_agent {{ background: rgba(45, 212, 191, 0.15); color: {TEAL}; border: 1px solid rgba(45, 212, 191, 0.2); }}
    .{uid}_btn_pick_agent:hover {{ background: {TEAL}; color: #000; }}
    .{uid}_btn_pick_opp {{ background: rgba(244, 63, 94, 0.15); color: {PINK}; border: 1px solid rgba(244, 63, 94, 0.2); }}
    .{uid}_btn_pick_opp:hover {{ background: {PINK}; color: #000; }}
</style>

<script>
(function() {{
    const P = {json.dumps(_PAYLOAD)};
    const uid = P.uid;
    const C = P.colors;
    
    const els = {{
        canvas: document.getElementById(uid + "_board"),
        cardsGrid: document.getElementById(uid + "_cards_grid"),
        btnPlay: document.getElementById(uid + "_btn_play"),
        btnReset: document.getElementById(uid + "_btn_reset"),
        agentName: document.getElementById(uid + "_agent_name"),
        oppName: document.getElementById(uid + "_opp_name"),
        analysis: document.getElementById(uid + "_analysis_content"),
        log: document.getElementById(uid + "_log"),
        banner: document.getElementById(uid + "_winner_banner"),
        winnerText: document.getElementById(uid + "_winner_text"),
        statDpe: document.getElementById(uid + "_stat_dpe"),
        statType: document.getElementById(uid + "_stat_type"),
        mcBarA: document.getElementById(uid + "_mc_bar_a"),
        mcBarB: document.getElementById(uid + "_mc_bar_b"),
        mcValA: document.getElementById(uid + "_mc_val_a"),
        mcValB: document.getElementById(uid + "_mc_val_b"),
        mcStatus: document.getElementById(uid + "_mc_status"),
        searchInput: document.getElementById(uid + "_search_input"),
        filterType: document.getElementById(uid + "_filter_type"),
        filterRole: document.getElementById(uid + "_filter_role"),
        sortBy: document.getElementById(uid + "_sort_by"),
        searchCount: document.getElementById(uid + "_search_count"),
        soundToggle: document.getElementById(uid + "_sound_toggle"),
        warningBanner: document.getElementById(uid + "_warning_banner")
    }};

    const ctx = els.canvas.getContext("2d");
    
    let w = els.canvas.parentElement.clientWidth;
    els.canvas.width = w;
    
    const bgImg = new Image();
    let bgReady = false;
    if(P.bg) {{
        bgImg.onload = () => {{
            bgReady = true;
            // Preserving original aspect ratio of background board
            let imgAR = bgImg.naturalHeight / bgImg.naturalWidth;
            els.canvas.height = els.canvas.width * imgAR;
            drawFrame();
        }};
        bgImg.src = P.bg;
    }} else {{
        els.canvas.height = w * 0.45; // default 21:10
    }}

    let state = {{
        agent: null,
        opp: null,
        animating: false,
        log: [],
        step: 0,
        particles: [],
        shake: 0,
        flash: 0
    }};
    
    let drawLoop = null;

    // Slots positions side-by-side
    const SLOT_A = {{ x: 0.33, y: 0.45 }};
    const SLOT_B = {{ x: 0.67, y: 0.45 }};
    const CW = 0.14, CH = 0.20; // Card base size coefficients

    // Sound logic
    let audioCtx = null;
    let soundEnabled = false;

    function initAudio() {{
        if (!audioCtx) {{
            audioCtx = new (window.AudioContext || window.webkitAudioContext)();
        }}
        if (audioCtx.state === 'suspended') {{
            audioCtx.resume();
        }}
    }}

    function playSound(type) {{
        if (!soundEnabled) return;
        try {{
            initAudio();
            const now = audioCtx.currentTime;
            
            if (type === 'select') {{
                let osc = audioCtx.createOscillator();
                let gain = audioCtx.createGain();
                osc.type = 'sine';
                osc.frequency.setValueAtTime(600, now);
                osc.frequency.exponentialRampToValueAtTime(1000, now + 0.08);
                gain.gain.setValueAtTime(0.1, now);
                gain.gain.exponentialRampToValueAtTime(0.01, now + 0.08);
                osc.connect(gain); gain.connect(audioCtx.destination);
                osc.start(); osc.stop(now + 0.08);
            }} 
            else if (type === 'energy') {{
                let osc = audioCtx.createOscillator();
                let gain = audioCtx.createGain();
                osc.type = 'triangle';
                osc.frequency.setValueAtTime(200, now);
                osc.frequency.linearRampToValueAtTime(600, now + 0.15);
                gain.gain.setValueAtTime(0.15, now);
                gain.gain.exponentialRampToValueAtTime(0.01, now + 0.15);
                osc.connect(gain); gain.connect(audioCtx.destination);
                osc.start(); osc.stop(now + 0.15);
            }}
            else if (type === 'hit') {{
                let osc = audioCtx.createOscillator();
                let gain = audioCtx.createGain();
                osc.type = 'sawtooth';
                osc.frequency.setValueAtTime(320, now);
                osc.frequency.linearRampToValueAtTime(60, now + 0.18);
                gain.gain.setValueAtTime(0.2, now);
                gain.gain.exponentialRampToValueAtTime(0.01, now + 0.18);
                osc.connect(gain); gain.connect(audioCtx.destination);
                osc.start(); osc.stop(now + 0.18);
            }}
            else if (type === 'ko') {{
                let osc = audioCtx.createOscillator();
                let gain = audioCtx.createGain();
                osc.type = 'sawtooth';
                osc.frequency.setValueAtTime(150, now);
                osc.frequency.linearRampToValueAtTime(30, now + 0.4);
                gain.gain.setValueAtTime(0.3, now);
                gain.gain.exponentialRampToValueAtTime(0.01, now + 0.4);
                osc.connect(gain); gain.connect(audioCtx.destination);
                osc.start(); osc.stop(now + 0.4);
            }}
            else if (type === 'victory') {{
                let notes = [523.25, 659.25, 783.99, 1046.50];
                notes.forEach((freq, idx) => {{
                    let osc = audioCtx.createOscillator();
                    let gain = audioCtx.createGain();
                    osc.type = 'sine';
                    osc.frequency.value = freq;
                    gain.gain.setValueAtTime(0, now + idx * 0.1);
                    gain.gain.linearRampToValueAtTime(0.15, now + idx * 0.1 + 0.02);
                    gain.gain.exponentialRampToValueAtTime(0.01, now + idx * 0.1 + 0.25);
                    osc.connect(gain); gain.connect(audioCtx.destination);
                    osc.start(now + idx * 0.1); osc.stop(now + idx * 0.1 + 0.25);
                }});
            }}
        }} catch(e) {{}}
    }}

    els.soundToggle.onclick = () => {{
        soundEnabled = !soundEnabled;
        els.soundToggle.textContent = soundEnabled ? "🔊 SOUND: ON" : "🔇 SOUND: OFF";
        els.soundToggle.style.background = soundEnabled ? C.TEAL : "rgba(255,255,255,0.08)";
        els.soundToggle.style.color = soundEnabled ? "#000" : "#fff";
        playSound('select');
    }};

    // PRNG
    function mulberry32(a) {{
        return function() {{
            a |= 0; a = a + 0x6D2B79F5 | 0;
            let t = Math.imul(a ^ a >>> 15, 1 | a);
            t = t + Math.imul(t ^ t >>> 7, 61 | t) ^ t;
            return ((t ^ t >>> 14) >>> 0) / 4294967296;
        }}
    }}

    // Check images status
    const hasImages = P.roster.some(c => c.img !== "");
    if (!hasImages) {{
        els.warningBanner.style.display = "inline-block";
    }}

    // Render cards list with search/filter
    function renderRoster() {{
        const searchVal = els.searchInput.value.toLowerCase();
        const typeVal = els.filterType.value;
        const roleVal = els.filterRole.value;
        const sortVal = els.sortBy.value;

        let filtered = P.roster.filter(c => {{
            const nameMatch = c.name.toLowerCase().includes(searchVal) || c.filename.toLowerCase().includes(searchVal);
            const typeMatch = !typeVal || c.type === typeVal || (typeVal === "Darkness" && c.type === "Dark");
            const roleMatch = !roleVal || c.role === roleVal;
            
            let moveMatch = false;
            if (c.moves) {{
                moveMatch = c.moves.some(m => 
                    m.name.toLowerCase().includes(searchVal) || 
                    (m.effect && m.effect.toLowerCase().includes(searchVal))
                );
            }}
            return (nameMatch || moveMatch) && typeMatch && roleMatch;
        }});

        filtered.sort((a, b) => {{
            if (sortVal === "hp") return b.hp - a.hp;
            if (sortVal === "dmg") return b.dmg - a.dmg;
            if (sortVal === "syn") return b.syn - a.syn;
            if (sortVal === "dpe") return b.dpe - a.dpe;
            return a.name.localeCompare(b.name);
        }});

        els.searchCount.textContent = `Showing ${{filtered.length}} of ${{P.roster.length}}`;
        els.cardsGrid.innerHTML = "";

        filtered.forEach(card => {{
            const div = document.createElement("div");
            div.className = uid + "_roster_card";
            if (state.agent && state.agent.base.id === card.id) div.classList.add("selected_agent");
            if (state.opp && state.opp.base.id === card.id) div.classList.add("selected_opp");

            const imgWrapper = document.createElement("div");
            imgWrapper.className = uid + "_card_img_wrapper";
            
            if (card.img) {{
                const img = document.createElement("img");
                img.src = card.img;
                imgWrapper.appendChild(img);
            }} else {{
                imgWrapper.style.background = "#1a2a44";
                imgWrapper.style.fontSize = "10px";
                imgWrapper.style.color = C.MUTE;
                imgWrapper.style.padding = "4px";
                imgWrapper.style.textAlign = "center";
                imgWrapper.innerHTML = card.name.substring(0, 15);
            }}

            const info = document.createElement("div");
            info.style.margin = "6px 0";
            info.style.fontSize = "10px";
            info.innerHTML = `
                <div style="font-weight:800;color:#fff;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;">${{card.name}}</div>
                <div style="color:${{C.MUTE}};display:flex;justify-content:space-between;margin-top:2px;">
                    <span>${{card.type}}</span>
                    <span style="color:${{C.AMBER}}">${{card.hp}}HP · ${{card.dmg}}D</span>
                </div>
            `;

            const btnRow = document.createElement("div");
            btnRow.style.display = "flex";
            btnRow.style.gap = "4px";

            const btnA = document.createElement("button");
            btnA.className = `${{uid}}_btn_pick ${{uid}}_btn_pick_agent`;
            btnA.textContent = "AGENT";
            btnA.onclick = (e) => {{ e.stopPropagation(); setAgent(card); }};

            const btnB = document.createElement("button");
            btnB.className = `${{uid}}_btn_pick ${{uid}}_btn_pick_opp`;
            btnB.textContent = "OPPONENT";
            btnB.onclick = (e) => {{ e.stopPropagation(); setOpponent(card); }};

            btnRow.appendChild(btnA);
            btnRow.appendChild(btnB);

            div.appendChild(imgWrapper);
            div.appendChild(info);
            div.appendChild(btnRow);

            els.cardsGrid.appendChild(div);
        }});
    }}

    function setAgent(card) {{
        if(state.animating) return;
        state.agent = {{ base: card, hp: card.hp, e: 0, prize: 6, maxHp: card.hp, status: null, bench: [] }};
        els.agentName.textContent = card.name;
        playSound('select');
        checkPlayState();
        renderRoster();
    }}

    function setOpponent(card) {{
        if(state.animating) return;
        state.opp = {{ base: card, hp: card.hp, e: 0, prize: 6, maxHp: card.hp, status: null, bench: [] }};
        els.oppName.textContent = card.name;
        playSound('select');
        checkPlayState();
        renderRoster();
    }}

    function checkPlayState() {{
        if(state.agent && state.opp) {{
            els.btnPlay.disabled = false;
            els.btnPlay.style.opacity = 1;
            updateAnalysis();
        }}
        if(!drawLoop) drawLoop = requestAnimationFrame(render);
    }}

    function updateAnalysis() {{
        const a = state.agent.base, b = state.opp.base;
        let weakA = (b.weak === a.type);
        let weakB = (a.weak === b.type);
        let advA = a.dpe / (b.dpe + 0.001);
        
        let txt = `<b>Tactical Assessment:</b><br>`;
        if(weakA && !weakB) txt += `<span style="color:${{C.TEAL}}">Agent exploits Opponent's weakness (${{a.type}} > ${{b.type}}).</span> `;
        else if(weakB && !weakA) txt += `<span style="color:${{C.PINK}}">Opponent exploits Agent's weakness (${{b.type}} > ${{a.type}}).</span> `;
        else txt += `Neutral type relationship. `;
        
        if(advA > 1.2) txt += `Agent holds higher damage efficiency. `;
        else if(advA < 0.8) txt += `Opponent holds higher damage efficiency. `;
        
        els.analysis.innerHTML = txt;
        
        els.statDpe.textContent = a.dpe > b.dpe ? `+${{(a.dpe - b.dpe).toFixed(1)}}` : `${{(a.dpe - b.dpe).toFixed(1)}}`;
        els.statDpe.style.color = a.dpe >= b.dpe ? C.TEAL : C.PINK;
        
        els.statType.textContent = weakA ? "2.0x Weakness" : "1.0x Normal";
        els.statType.style.color = weakA ? C.TEAL : C.FG;
    }}

    function resetGame() {{
        state = {{ agent: null, opp: null, animating: false, log: [], step: 0, particles: [], shake: 0, flash: 0 }};
        els.agentName.textContent = "AWAITING ASSIGNMENT";
        els.oppName.textContent = "AWAITING ASSIGNMENT";
        els.btnPlay.disabled = true;
        els.log.innerHTML = '<div style="opacity: 0.5;">Awaiting battle configuration...</div>';
        els.banner.style.display = "none";
        els.analysis.innerHTML = "Select cards below to analyze expected matchup dynamics.";
        els.statDpe.textContent = "-";
        els.statType.textContent = "-";
        els.mcValA.textContent = "50%"; els.mcValB.textContent = "50%";
        els.mcBarA.style.width = "50%"; els.mcBarB.style.width = "50%";
        els.mcStatus.textContent = "Ready to run Monte Carlo.";
        renderRoster();
        drawFrame();
    }}

    function drawRoundRect(x, y, w, h, r) {{
        ctx.beginPath();
        ctx.moveTo(x + r, y);
        ctx.lineTo(x + w - r, y); ctx.quadraticCurveTo(x + w, y, x + w, y + r);
        ctx.lineTo(x + w, y + h - r); ctx.quadraticCurveTo(x + w, y + h, x + w - r, y + h);
        ctx.lineTo(x + r, y + h); ctx.quadraticCurveTo(x, y + h, x, y + h - r);
        ctx.lineTo(x, y + r); ctx.quadraticCurveTo(x, y, x + r, y);
        ctx.closePath();
    }}

    function drawCard(c, sX, sY, color, hp, maxHp, e, prize, status, bench) {{
        const cw = els.canvas.width * CW;
        let ch = cw * 1.39; // Standard TCG aspect ratio fallback
        
        const img = new Image();
        let loaded = false;
        if (c && c.img) {{
            img.src = c.img;
            if (img.complete && img.naturalWidth > 0) {{
                loaded = true;
                // Preserving exact natural aspect ratio of card image
                let imgAR = img.naturalHeight / img.naturalWidth;
                ch = cw * imgAR;
            }}
        }}
        
        const x = sX * els.canvas.width - cw/2;
        const y = sY * els.canvas.height - ch/2;

        ctx.save();
        ctx.shadowColor = color;
        ctx.shadowBlur = 10;
        
        if(!c) {{
            ctx.setLineDash([4, 4]);
            ctx.strokeStyle = color;
            ctx.lineWidth = 2;
            drawRoundRect(x, y, cw, ch, 6);
            ctx.stroke();
            ctx.restore();
            return;
        }}
        
        ctx.shadowBlur = 0;
        
        drawRoundRect(x, y, cw, ch, 6);
        ctx.clip();
        
        if(loaded) {{
            ctx.drawImage(img, x, y, cw, ch);
        }} else {{
            ctx.fillStyle = C.PAPER;
            ctx.fillRect(x, y, cw, ch);
            ctx.fillStyle = C.FG;
            ctx.font = "bold 9px sans-serif";
            ctx.textAlign = "center";
            ctx.fillText(c.name.substring(0,12), x + cw/2, y + ch/2);
        }}
        
        ctx.restore();
        
        ctx.lineWidth = 2;
        ctx.strokeStyle = color;
        drawRoundRect(x, y, cw, ch, 6);
        ctx.stroke();

        // HP bar
        ctx.fillStyle = "#000";
        ctx.fillRect(x, y + ch + 4, cw, 4);
        ctx.fillStyle = hp > maxHp*0.5 ? C.TEAL : (hp > maxHp*0.25 ? C.AMBER : C.PINK);
        const hpPct = Math.max(0, hp / maxHp);
        ctx.fillRect(x, y + ch + 4, cw * hpPct, 4);

        // Energy Pips
        for(let i=0; i<Math.min(e, 5); i++) {{
            ctx.fillStyle = C.CYAN;
            ctx.beginPath();
            ctx.arc(x + 6 + i*8, y + ch + 13, 3, 0, Math.PI*2);
            ctx.fill();
        }}
        
        // Prize Pips
        for(let i=0; i<6; i++) {{
            ctx.fillStyle = i < prize ? color : "rgba(255,255,255,0.15)";
            ctx.beginPath();
            ctx.arc(x - 10, y + ch - 6 - i*8, 2.5, 0, Math.PI*2);
            ctx.fill();
        }}

        // Status indicator
        if (status) {{
            ctx.fillStyle = status === 'poisoned' ? '#10b981' : (status === 'burned' ? '#f43f5e' : '#fbbf24');
            ctx.font = "bold 8px sans-serif";
            ctx.fillText(status.toUpperCase(), x, y - 6);
        }}

        // Draw Bench list (5 small circles under the card)
        if (bench) {{
            for (let i=0; i<5; i++) {{
                ctx.fillStyle = i < bench.length ? color : "rgba(255,255,255,0.1)";
                ctx.beginPath();
                ctx.arc(x + 10 + i * 10, y + ch + 22, 3, 0, Math.PI * 2);
                ctx.fill();
            }}
        }}
    }}

    function drawFrame() {{
        const W = els.canvas.width;
        const H = els.canvas.height;
        
        ctx.clearRect(0, 0, W, H);
        
        ctx.save();
        if(state.shake > 0) {{
            ctx.translate((Math.random()-0.5)*state.shake, (Math.random()-0.5)*state.shake);
        }}
        
        if(bgReady) {{
            ctx.drawImage(bgImg, 0, 0, W, H);
            ctx.fillStyle = "rgba(0,10,25,0.65)";
            ctx.fillRect(0, 0, W, H);
        }} else {{
            ctx.fillStyle = C.INK;
            ctx.fillRect(0, 0, W, H);
            ctx.strokeStyle = "rgba(255,255,255,0.05)";
            ctx.lineWidth = 1;
            for(let i=0; i<W; i+=40) {{ ctx.beginPath(); ctx.moveTo(i,0); ctx.lineTo(i,H); ctx.stroke(); }}
            for(let i=0; i<H; i+=30) {{ ctx.beginPath(); ctx.moveTo(0,i); ctx.lineTo(W,i); ctx.stroke(); }}
        }}

        const aC = state.agent ? state.agent.base : null;
        const bC = state.opp ? state.opp.base : null;
        
        drawCard(aC, SLOT_A.x, SLOT_A.y, C.TEAL, state.agent ? state.agent.hp : 0, state.agent ? state.agent.maxHp : 1, state.agent ? state.agent.e : 0, state.agent ? state.agent.prize : 6, state.agent ? state.agent.status : null, state.agent ? state.agent.bench : null);
        drawCard(bC, SLOT_B.x, SLOT_B.y, C.PINK, state.opp ? state.opp.hp : 0, state.opp ? state.opp.maxHp : 1, state.opp ? state.opp.e : 0, state.opp ? state.opp.prize : 6, state.opp ? state.opp.status : null, state.opp ? state.opp.bench : null);

        // Particles update/render
        for(let i=state.particles.length-1; i>=0; i--) {{
            let p = state.particles[i];
            ctx.fillStyle = p.c;
            ctx.globalAlpha = p.life;
            ctx.beginPath();
            ctx.arc(p.x, p.y, p.r, 0, Math.PI*2);
            ctx.fill();
            p.x += p.vx; p.y += p.vy;
            p.life -= 0.04;
            if(p.life <= 0) state.particles.splice(i, 1);
        }}
        ctx.globalAlpha = 1;

        if(state.flash > 0) {{
            ctx.fillStyle = `rgba(255,255,255,${{state.flash}})`;
            ctx.fillRect(0,0,W,H);
        }}

        ctx.restore();
    }}

    function render() {{
        drawFrame();
        // Emit status particles
        if (state.agent && state.agent.status) {{
            let color = state.agent.status === 'poisoned' ? '#10b981' : (state.agent.status === 'burned' ? '#f43f5e' : '#fbbf24');
            state.particles.push({{
                x: SLOT_A.x * els.canvas.width + (Math.random() - 0.5) * 60,
                y: SLOT_A.y * els.canvas.height + (Math.random() - 0.5) * 60,
                vx: (Math.random() - 0.5) * 2,
                vy: -Math.random() * 2,
                r: Math.random() * 2 + 1,
                c: color,
                life: 0.8
            }});
        }}
        if (state.opp && state.opp.status) {{
            let color = state.opp.status === 'poisoned' ? '#10b981' : (state.opp.status === 'burned' ? '#f43f5e' : '#fbbf24');
            state.particles.push({{
                x: SLOT_B.x * els.canvas.width + (Math.random() - 0.5) * 60,
                y: SLOT_B.y * els.canvas.height + (Math.random() - 0.5) * 60,
                vx: (Math.random() - 0.5) * 2,
                vy: -Math.random() * 2,
                r: Math.random() * 2 + 1,
                c: color,
                life: 0.8
            }});
        }}

        if(state.shake > 0) state.shake -= 1;
        if(state.flash > 0) state.flash -= 0.05;
        if(state.animating || state.shake > 0 || state.flash > 0 || state.particles.length > 0) {{
            drawLoop = requestAnimationFrame(render);
        }} else {{
            drawLoop = null;
        }}
    }}

    function pushLog(txt, color) {{
        const div = document.createElement("div");
        div.style.color = color;
        div.innerHTML = `> ${{txt}}`;
        els.log.appendChild(div);
        els.log.scrollTop = els.log.scrollHeight;
    }}

    function spawnHit(x, y, color) {{
        for(let i=0; i<15; i++) {{
            state.particles.push({{
                x: x, y: y,
                vx: (Math.random()-0.5)*8, vy: (Math.random()-0.5)*8,
                r: Math.random()*3 + 1.5,
                c: color,
                life: 1
            }});
        }}
        state.shake = 8;
        state.flash = 0.25;
        if(!drawLoop) drawLoop = requestAnimationFrame(render);
    }}

    // Construct deck from roster
    function buildDeck(mainCard, roster, rng) {{
        let deck = [];
        for (let i=0; i<15; i++) deck.push({{ type: 'energy' }});
        for (let i=0; i<3; i++) deck.push({{ type: 'trainer', name: 'Potion', effect: 'heal' }});
        for (let i=0; i<4; i++) deck.push({{ type: 'trainer', name: "Draw Supporter", effect: 'draw' }});
        for (let i=0; i<3; i++) deck.push({{ type: 'trainer', name: 'Switch', effect: 'switch' }});
        for (let i=0; i<5; i++) deck.push({{ type: 'pokemon', card: mainCard }});
        for (let i=0; i<10; i++) {{
            let randCard = roster[Math.floor(rng() * roster.length)];
            deck.push({{ type: 'pokemon', card: randCard }});
        }}
        return deck;
    }}

    // Rules validator layer before any play action
    function validate_action(action, st) {{
        if (action.type === 'bench') {{
            let card = action.card;
            // Only Basic Pokémon or fossil cards can be benched directly
            let isBasic = (card.stage && card.stage.toLowerCase().includes("basic pokemon")) || 
                          (card.name.toLowerCase().includes("fossil"));
            if (!isBasic) return {{ valid: false, reason: "Only Basic Pokémon can be placed directly onto the Bench." }};
            if (card.stage && (card.stage.toLowerCase().includes("trainer") || card.stage.toLowerCase().includes("energy") || card.stage.toLowerCase().includes("stadium"))) {{
                return {{ valid: false, reason: "Trainer, Supporter, or Energy cards cannot be benched." }};
            }}
            return {{ valid: true }};
        }}
        
        if (action.type === 'evolve') {{
            let card = action.card;
            let target = action.target;
            if (!target) return {{ valid: false, reason: "No target Pokémon selected." }};
            
            let isStage1 = card.stage && card.stage.toLowerCase().includes("stage 1");
            let isStage2 = card.stage && card.stage.toLowerCase().includes("stage 2");
            if (!isStage1 && !isStage2) return {{ valid: false, reason: "Only Stage 1 or Stage 2 Pokémon can evolve." }};
            
            let reqPrev = card.previousStage || "";
            if (reqPrev && target.base.name.toLowerCase() !== reqPrev.toLowerCase()) {{
                return {{ valid: false, reason: `Evolves from ${{reqPrev}}, but target is ${{target.base.name}}.` }};
            }}
            return {{ valid: true }};
        }}
        
        if (action.type === 'energy') {{
            let target = action.target;
            if (!target) return {{ valid: false, reason: "No target Pokémon selected." }};
            return {{ valid: true }};
        }}
        
        if (action.type === 'attack') {{
            let active = action.active;
            if (active.e < active.base.cost) {{
                return {{ valid: false, reason: "Not enough Energy to attack." }};
            }}
            return {{ valid: true }};
        }}
        
        return {{ valid: true }};
    }}

    function runDuelLogic(A, B, seed, record) {{
        let rng = mulberry32(seed);
        
        function shuffle(arr) {{
            for (let i = arr.length - 1; i > 0; i--) {{
                const j = Math.floor(rng() * (i + 1));
                [arr[i], arr[j]] = [arr[j], arr[i]];
            }}
        }}

        let deckA = buildDeck(A, P.roster, rng);
        let deckB = buildDeck(B, P.roster, rng);
        shuffle(deckA);
        shuffle(deckB);

        let st = {{
            A: {{
                name: "Player A",
                active: {{ base: A, hp: A.hp, maxHp: A.hp, e: 0, status: null }},
                bench: [],
                hand: [],
                deck: deckA,
                prize: 6
            }},
            B: {{
                name: "Player B",
                active: {{ base: B, hp: B.hp, maxHp: B.hp, e: 0, status: null }},
                bench: [],
                hand: [],
                deck: deckB,
                prize: 6
            }}
        }};

        // Draw initial hand
        for (let i=0; i<7; i++) {{
            if (st.A.deck.length > 0) st.A.hand.push(st.A.deck.pop());
            if (st.B.deck.length > 0) st.B.hand.push(st.B.deck.pop());
        }}

        // Bench initial pokemon
        for (let i=st.A.hand.length-1; i>=0; i--) {{
            let card = st.A.hand[i].card;
            if (st.A.hand[i].type === 'pokemon' && st.A.bench.length < 5) {{
                let val = validate_action({{ type: 'bench', card: card }}, st.A);
                if (val.valid) {{
                    let pk = st.A.hand.splice(i, 1)[0];
                    st.A.bench.push({{ base: pk.card, hp: pk.card.hp, maxHp: pk.card.hp, e: 0, status: null }});
                }}
            }}
        }}
        for (let i=st.B.hand.length-1; i>=0; i--) {{
            let card = st.B.hand[i].card;
            if (st.B.hand[i].type === 'pokemon' && st.B.bench.length < 5) {{
                let val = validate_action({{ type: 'bench', card: card }}, st.B);
                if (val.valid) {{
                    let pk = st.B.hand.splice(i, 1)[0];
                    st.B.bench.push({{ base: pk.card, hp: pk.card.hp, maxHp: pk.card.hp, e: 0, status: null }});
                }}
            }}
        }}

        let turn = "A";
        let lg = [];
        let winner = null;

        for (let t=1; t<=60; t++) {{
            let o = turn === "A" ? "B" : "A";
            let s = st[turn];
            let opp = st[o];
            
            // Draw phase deck-out check
            if (s.deck.length === 0) {{
                if (record) lg.push({{ who: turn, type: 'ko', txt: `${{s.name}} has no cards left in deck at start of turn!` }});
                winner = o;
                break;
            }}

            // Draw card
            let drawn = s.deck.pop();
            s.hand.push(drawn);

            // Process hand cards
            let attachedEnergy = false;
            for (let i = s.hand.length - 1; i >= 0; i--) {{
                let item = s.hand[i];
                if (item.type === 'pokemon') {{
                    // Try evolve first, then bench
                    let evolved = false;
                    // Check active target
                    let valActive = validate_action({{ type: 'evolve', card: item.card, target: s.active }}, s);
                    if (valActive.valid) {{
                        s.hand.splice(i, 1);
                        s.active.base = item.card;
                        s.active.hp = item.card.hp;
                        s.active.maxHp = item.card.hp;
                        evolved = true;
                        if (record) lg.push({{ who: turn, type: 'switch', txt: `${{s.name}} evolves Active into ${{item.card.name}}.` }});
                    }} else {{
                        // Check bench targets
                        for (let bIdx=0; bIdx<s.bench.length; bIdx++) {{
                            let valBench = validate_action({{ type: 'evolve', card: item.card, target: s.bench[bIdx] }}, s);
                            if (valBench.valid) {{
                                s.hand.splice(i, 1);
                                s.bench[bIdx].base = item.card;
                                s.bench[bIdx].hp = item.card.hp;
                                s.bench[bIdx].maxHp = item.card.hp;
                                evolved = true;
                                if (record) lg.push({{ who: turn, type: 'switch', txt: `${{s.name}} evolves Bench into ${{item.card.name}}.` }});
                                break;
                            }}
                        }}
                    }}

                    if (!evolved && s.bench.length < 5) {{
                        let valBench = validate_action({{ type: 'bench', card: item.card }}, s);
                        if (valBench.valid) {{
                            s.hand.splice(i, 1);
                            s.bench.push({{ base: item.card, hp: item.card.hp, maxHp: item.card.hp, e: 0, status: null }});
                            if (record) lg.push({{ who: turn, type: 'bench', txt: `${{s.name}} benches ${{item.card.name}}.` }});
                        }}
                    }}
                }}
                else if (item.type === 'trainer') {{
                    s.hand.splice(i, 1);
                    if (item.name === 'Potion') {{
                        s.active.hp = Math.min(s.active.maxHp, s.active.hp + 30);
                        if (record) lg.push({{ who: turn, type: 'heal', txt: `${{s.name}} plays Potion. Heals active for 30 HP.` }});
                    }} else if (item.name === "Draw Supporter") {{
                        for (let k=0; k<3; k++) {{
                            if (s.deck.length > 0) s.hand.push(s.deck.pop());
                        }}
                        if (record) lg.push({{ who: turn, type: 'draw', txt: `${{s.name}} plays Draw Supporter. Draws 3 cards.` }});
                    }} else if (item.name === 'Switch' && s.bench.length > 0) {{
                        let bestIdx = 0;
                        for (let k=1; k<s.bench.length; k++) {{
                            if (s.bench[k].hp > s.bench[bestIdx].hp) bestIdx = k;
                        }}
                        let temp = s.active;
                        s.active = s.bench[bestIdx];
                        s.bench[bestIdx] = temp;
                        if (record) lg.push({{ who: turn, type: 'switch', txt: `${{s.name}} plays Switch. Promotes ${{s.active.base.name}}.` }});
                    }}
                }}
                else if (item.type === 'energy' && !attachedEnergy) {{
                    let val = validate_action({{ type: 'energy', energyCard: item, target: s.active }}, s);
                    if (val.valid) {{
                        s.hand.splice(i, 1);
                        s.active.e += 1;
                        attachedEnergy = true;
                        if (record) lg.push({{ who: turn, type: 'e', val: 1, txt: `${{s.name}} attaches Energy to ${{s.active.base.name}}.` }});
                    }}
                }}
            }}

            // Status check & Attack
            if (s.active.status === 'paralyzed') {{
                if (record) lg.push({{ who: turn, type: 'pass', txt: `${{s.active.base.name}} is paralyzed and cannot attack.` }});
                s.active.status = null;
            }} else {{
                // Active attacking check
                let valAttack = validate_action({{ type: 'attack', active: s.active }}, s);
                if (valAttack.valid) {{
                    let crit = opp.active.base.weak === s.active.base.type;
                    let dmg = s.active.base.dmg * (crit ? 2 : 1);
                    opp.active.hp -= dmg;

                    let statusAdded = null;
                    if (rng() < 0.3) {{
                        if (s.active.base.type === 'Fire') {{ opp.active.status = 'burned'; statusAdded = 'burned'; }}
                        else if (s.active.base.type === 'Water') {{ opp.active.status = 'paralyzed'; statusAdded = 'paralyzed'; }}
                        else if (s.active.base.type === 'Grass') {{ opp.active.status = 'poisoned'; statusAdded = 'poisoned'; }}
                    }}

                    let txt = `${{s.active.base.name}} attacks for ${{dmg}} DMG!`;
                    if (crit) txt += " (WEAKNESS x2!)";
                    if (statusAdded) txt += ` Target is ${{statusAdded}}.`;
                    if (record) lg.push({{ who: turn, type: 'hit', dmg: dmg, txt: txt, crit: crit }});
                }} else {{
                    if (record) lg.push({{ who: turn, type: 'pass', txt: `${{s.active.base.name}} charges up.` }});
                }}
            }}

            // End Turn Status tick (Checkup phase)
            if (opp.active.status === 'poisoned') {{
                opp.active.hp -= 10;
                if (record) lg.push({{ who: o, type: 'poison', txt: `${{opp.active.base.name}} takes 10 Poison DMG.` }});
            }}
            if (opp.active.status === 'burned') {{
                if (rng() < 0.5) {{
                    opp.active.hp -= 20;
                    if (record) lg.push({{ who: o, type: 'burn', txt: `${{opp.active.base.name}} takes 20 Burn DMG.` }});
                }}
            }}

            // Check KO
            if (opp.active.hp <= 0) {{
                s.prize -= opp.active.base.prize;
                if (record) lg.push({{ who: turn, type: 'ko', txt: `${{opp.active.base.name}} is Knocked Out! ${{s.name}} takes ${{opp.active.base.prize}} Prize(s).` }});
                
                if (s.prize <= 0) {{
                    winner = turn;
                    break;
                }}

                if (opp.bench.length > 0) {{
                    opp.active = opp.bench.shift();
                    opp.active.status = null; // Clear status conditions after Knock Out
                    if (record) lg.push({{ who: o, type: 'switch', txt: `${{opp.active.base.name}} enters the Active Spot.` }});
                }} else {{
                    if (record) lg.push({{ who: turn, type: 'win', txt: `No bench Pokemon left. ${{s.name}} wins!` }});
                    winner = turn;
                    break;
                }}
            }}

            turn = o;
        }}

        if (!winner) {{
            winner = st.A.prize < st.B.prize ? "A" : "B";
        }}

        return {{ winner: winner, log: lg, finalState: st }};
    }}

    async function playReplay() {{
        state.animating = true;
        els.btnPlay.disabled = true;
        els.btnReset.disabled = true;
        els.banner.style.display = "none";
        els.log.innerHTML = "";
        
        let res = runDuelLogic(state.agent.base, state.opp.base, Date.now(), true);
        
        state.agent = {{ 
            base: state.agent.base, 
            hp: state.agent.maxHp, 
            maxHp: state.agent.maxHp, 
            e: 0, 
            prize: 6, 
            status: null, 
            bench: [] 
        }};
        state.opp = {{ 
            base: state.opp.base, 
            hp: state.opp.maxHp, 
            maxHp: state.opp.maxHp, 
            e: 0, 
            prize: 6, 
            status: null, 
            bench: [] 
        }};

        for(let ev of res.log) {{
            let col = ev.who === "A" ? C.TEAL : C.PINK;
            let targetX = ev.who === "A" ? SLOT_B.x * els.canvas.width : SLOT_A.x * els.canvas.width;
            let targetY = ev.who === "A" ? SLOT_B.y * els.canvas.height : SLOT_A.y * els.canvas.height;
            
            pushLog(ev.txt, col);
            
            // Actions
            if (ev.txt.includes("attaches Energy")) {{
                playSound('energy');
                if (ev.who === "A") state.agent.e += 1; else state.opp.e += 1;
            }} else if (ev.txt.includes("benches")) {{
                playSound('select');
                let name = ev.txt.match(/benches (.*)\\./)[1];
                let pk = P.roster.find(c => c.name === name);
                if (ev.who === "A") state.agent.bench.push(pk); else state.opp.bench.push(pk);
            }} else if (ev.txt.includes("plays Potion")) {{
                playSound('energy');
                if (ev.who === "A") state.agent.hp = Math.min(state.agent.maxHp, state.agent.hp + 30);
                else state.opp.hp = Math.min(state.opp.maxHp, state.opp.hp + 30);
            }} else if (ev.txt.includes("evolves Active")) {{
                playSound('select');
                let name = ev.txt.match(/Active into (.*)\\./)[1];
                let pk = P.roster.find(c => c.name === name);
                if (ev.who === "A") {{
                    state.agent.base = pk;
                    state.agent.hp = pk.hp;
                    state.agent.maxHp = pk.hp;
                }} else {{
                    state.opp.base = pk;
                    state.opp.hp = pk.hp;
                    state.opp.maxHp = pk.hp;
                }}
            }} else if (ev.txt.includes("evolves Bench")) {{
                playSound('select');
                let name = ev.txt.match(/Bench into (.*)\\./)[1];
                let pk = P.roster.find(c => c.name === name);
                if (ev.who === "A") {{
                    if (state.agent.bench.length > 0) state.agent.bench[0] = pk;
                }} else {{
                    if (state.opp.bench.length > 0) state.opp.bench[0] = pk;
                }}
            }} else if (ev.txt.includes("plays Switch")) {{
                playSound('select');
                let target = ev.who === "A" ? state.agent : state.opp;
                if (target.bench.length > 0) {{
                    let temp = target.base;
                    target.base = target.bench.shift();
                    target.hp = target.base.hp;
                    target.maxHp = target.base.hp;
                    target.bench.push(temp);
                }}
            }} else if (ev.txt.includes("attacks for")) {{
                playSound('hit');
                let dmg = parseInt(ev.txt.match(/attacks for (\\d+)/)[1]);
                if (ev.who === "A") state.opp.hp -= dmg; else state.agent.hp -= dmg;
                spawnHit(targetX, targetY, ev.txt.includes("WEAKNESS") ? C.AMBER : "#fff");
                
                if (ev.txt.includes("Target is burned")) {{
                    if (ev.who === "A") state.opp.status = 'burned'; else state.agent.status = 'burned';
                }} else if (ev.txt.includes("Target is paralyzed")) {{
                    if (ev.who === "A") state.opp.status = 'paralyzed'; else state.agent.status = 'paralyzed';
                }} else if (ev.txt.includes("Target is poisoned")) {{
                    if (ev.who === "A") state.opp.status = 'poisoned'; else state.agent.status = 'poisoned';
                }}
            }} else if (ev.txt.includes("takes 10 Poison DMG")) {{
                playSound('hit');
                if (ev.who === "A") state.agent.hp -= 10; else state.opp.hp -= 10;
            }} else if (ev.txt.includes("takes 20 Burn DMG")) {{
                playSound('hit');
                if (ev.who === "A") state.agent.hp -= 20; else state.opp.hp -= 20;
            }} else if (ev.txt.includes("Knocked Out")) {{
                playSound('ko');
                let prizes = parseInt(ev.txt.match(/takes (\\d+) Prize/)[1]);
                if (ev.who === "A") {{
                    state.agent.prize -= prizes;
                    state.opp.hp = 0;
                    state.opp.status = null;
                }} else {{
                    state.opp.prize -= prizes;
                    state.agent.hp = 0;
                    state.agent.status = null;
                }}
                state.shake = 16;
                state.flash = 0.5;
            }} else if (ev.txt.includes("enters the Active Spot")) {{
                if (ev.who === "A") {{
                    if (state.agent.bench.length > 0) {{
                        state.agent.base = state.agent.bench.shift();
                        state.agent.hp = state.agent.base.hp;
                        state.agent.maxHp = state.agent.base.hp;
                    }}
                }} else {{
                    if (state.opp.bench.length > 0) {{
                        state.opp.base = state.opp.bench.shift();
                        state.opp.hp = state.opp.base.hp;
                        state.opp.maxHp = state.opp.base.hp;
                    }}
                }}
            }} else if (ev.txt.includes("wins")) {{
                playSound('victory');
                state.flash = 1.0;
            }}
            
            drawFrame();
            await new Promise(r => setTimeout(r, 600));
        }}
        
        els.banner.style.display = "block";
        els.winnerText.textContent = (res.winner === "A" ? state.agent.base.name : state.opp.base.name) + " WINS!";
        els.winnerText.style.color = res.winner === "A" ? C.TEAL : C.PINK;
        
        state.animating = false;
        els.btnPlay.disabled = false;
        els.btnReset.disabled = false;
        if(!drawLoop) drawLoop = requestAnimationFrame(render);
    }}

    els.btnPlay.onclick = () => {{
        if(state.agent && state.opp && !state.animating) playReplay();
    }};
    
    els.btnReset.onclick = resetGame;

    // Search and sort triggers
    els.searchInput.oninput = renderRoster;
    els.filterType.onchange = renderRoster;
    els.filterRole.onchange = renderRoster;
    els.sortBy.onchange = renderRoster;

    // MC button binds
    document.querySelectorAll(`.${{uid}}_mc_btn`).forEach(btn => {{
        btn.onclick = () => {{
            if(!state.agent || !state.opp || state.animating) return;
            const N = parseInt(btn.getAttribute("data-n"));
            let winsA = 0;
            for(let i=0; i<N; i++) {{
                let r = runDuelLogic(state.agent.base, state.opp.base, 1000 + i, false);
                if(r.winner === "A") winsA++;
            }}
            let pctA = (winsA / N) * 100;
            let pctB = 100 - pctA;
            
            els.mcBarA.style.width = pctA + "%";
            els.mcBarB.style.width = pctB + "%";
            els.mcValA.textContent = pctA.toFixed(1) + "%";
            els.mcValB.textContent = pctB.toFixed(1) + "%";
            els.mcStatus.textContent = `Completed ${{N}} simulated matchups.`;
            playSound('select');
        }};
    }});

    // Initialize
    renderRoster();
    drawFrame();
    
    window.addEventListener('resize', () => {{
        let newW = els.canvas.parentElement.clientWidth;
        if(newW !== els.canvas.width) {{
            els.canvas.width = newW;
            if(bgReady) {{
                let imgAR = bgImg.naturalHeight / bgImg.naturalWidth;
                els.canvas.height = els.canvas.width * imgAR;
            }}
            if(!drawLoop) drawFrame();
        }}
    }});

}})();
</script>
"""

display(HTML(html_code))

# %% [notebook cell 3]
# ===== Pipeline overview — the seven analytical layers as one figure (inline SVG) =====
INK="#0b1220"; PAPER="#0e1726"; FG="#e8eef9"; MUTE="#8aa0c0"
TEAL="#2fe6c8"; CYAN="#36c5ff"; AMBER="#ffb454"; PINK="#ff6b9d"; VIOLET="#a78bfa"; LIME="#9ad34b"
from IPython.display import HTML, display
_LYR = [
 ("1","Data","What cards exist, in any schema?","Schema-adaptive canonicalization",TEAL),
 ("2","Ontology","What role does each card play?","Bilingual JP/EN role + niche extraction",CYAN),
 ("3","Console","Which cards fit a strategy?","Interactive role / type search",VIOLET),
 ("4","Synergy graph","How do roles couple into archetypes?","Communities · centrality · bridges",AMBER),
 ("5","Signals","What should the agent value?","Strategy-score decision signals",LIME),
 ("6","Simulator","Do the signals win games?","Monte-Carlo duels · official JP rules",PINK),
 ("7","Falsification","Is structure better than raw stats?","H_stat vs H_graph",TEAL),
]
_cardw, _gap, _padx, _top = 250, 34, 26, 70
_W = _padx*2 + len(_LYR)*_cardw + (len(_LYR)-1)*_gap
_H = _top + 200
def _esc(s): return s.replace("&","&amp;").replace("<","&lt;").replace(">","&gt;")
_svg = [f'<svg viewBox="0 0 {_W} {_H}" width="100%" xmlns="http://www.w3.org/2000/svg" font-family="ui-sans-serif,system-ui">']
_svg.append(f'<rect x="0" y="0" width="{_W}" height="{_H}" rx="16" fill="{INK}"/>')
_svg.append(f'<text x="{_padx}" y="38" fill="{FG}" font-size="20" font-weight="800">From card metadata to agent decision signals</text>')
_svg.append(f'<text x="{_padx}" y="58" fill="{MUTE}" font-size="13">Each layer answers one falsifiable question · observed signals carry forward, assumptions stay tagged</text>')
for i,(num,title,q,method,col) in enumerate(_LYR):
    x = _padx + i*(_cardw+_gap); y=_top; h=180
    if i < len(_LYR)-1:
        ax0 = x+_cardw; ay=y+h/2
        _svg.append(f'<path d="M{ax0} {ay} L{ax0+_gap} {ay}" stroke="{MUTE}" stroke-width="2"/>')
        _svg.append(f'<path d="M{ax0+_gap-7} {ay-5} L{ax0+_gap} {ay} L{ax0+_gap-7} {ay+5}" fill="none" stroke="{MUTE}" stroke-width="2"/>')
    _svg.append(f'<rect x="{x}" y="{y}" width="{_cardw}" height="{h}" rx="13" fill="{PAPER}" stroke="#24314a"/>')
    _svg.append(f'<rect x="{x}" y="{y}" width="{_cardw}" height="6" rx="3" fill="{col}"/>')
    _svg.append(f'<circle cx="{x+30}" cy="{y+42}" r="17" fill="{col}"/>')
    _svg.append(f'<text x="{x+30}" y="{y+48}" fill="{INK}" font-size="17" font-weight="800" text-anchor="middle">{num}</text>')
    _svg.append(f'<text x="{x+58}" y="{y+48}" fill="{FG}" font-size="16" font-weight="700">{_esc(title)}</text>')
    # wrap question
    _words=q.split(); _line=""; _ly=y+86
    for w in _words:
        if len(_line+" "+w) > 30:
            _svg.append(f'<text x="{x+18}" y="{_ly}" fill="{FG}" font-size="12.5">{_esc(_line.strip())}</text>'); _ly+=18; _line=w
        else: _line+=" "+w
    _svg.append(f'<text x="{x+18}" y="{_ly}" fill="{FG}" font-size="12.5">{_esc(_line.strip())}</text>')
    _svg.append(f'<line x1="{x+18}" y1="{y+h-54}" x2="{x+_cardw-18}" y2="{y+h-54}" stroke="#24314a"/>')
    _mw=method.split(); _ml=""; _my=y+h-34
    for w in _mw:
        if len(_ml+" "+w) > 30:
            _svg.append(f'<text x="{x+18}" y="{_my}" fill="{MUTE}" font-size="11" font-style="italic">{_esc(_ml.strip())}</text>'); _my+=15; _ml=w
        else: _ml+=" "+w
    _svg.append(f'<text x="{x+18}" y="{_my}" fill="{MUTE}" font-size="11" font-style="italic">{_esc(_ml.strip())}</text>')
_svg.append('</svg>')
display(HTML('<div style="max-width:1080px;overflow-x:auto">'+"".join(_svg)+'</div>'))

# %% [notebook cell 5]
import os, re, json, math, glob, base64, itertools, warnings
from collections import defaultdict, Counter
import numpy as np
import pandas as pd
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
import networkx as nx
from IPython.display import HTML, display
warnings.filterwarnings("ignore")
np.random.seed(42); rng = np.random.default_rng(42)
PLOTLY_AVAILABLE = False  # forced: Plotly blank-div renders break committed HTML exports

# ---- design tokens (cinema palette) ----
INK="#0b1220"; PAPER="#0e1726"; FG="#e8eef9"; MUTE="#8aa0c0"
TEAL="#2fe6c8"; CYAN="#36c5ff"; AMBER="#ffb454"; PINK="#ff6b9d"; SLATE="#5b6b86"
VIOLET="#a78bfa"; LIME="#9ad34b"
GUILD=[TEAL,CYAN,AMBER,PINK,VIOLET,LIME,"#ff8c66","#6ee7ff"]
mpl.rcParams.update({
    "figure.facecolor":INK,"axes.facecolor":PAPER,"savefig.facecolor":INK,
    "text.color":FG,"axes.labelcolor":FG,"xtick.color":MUTE,"ytick.color":MUTE,
    "axes.edgecolor":"#24314a","grid.color":"#1a2435","font.size":11,
    "axes.titlecolor":FG,"axes.titleweight":"bold","figure.dpi":110})

# %% [notebook cell 7]
CANON = ["Card Name","Expansion","HP","Type","Stage (Pokémon)/Type (Energy and Trainer)",
         "Rule","Effect Explanation","Move Name","Cost","Damage","Retreat","Weakness"]

def _score(path):
    try: cols = pd.read_csv(path, nrows=0).columns.str.strip()
    except Exception: return -1, None
    return sum(c in set(cols) for c in CANON), cols

def discover_csv():
    roots = glob.glob("/kaggle/input/**/*.csv", recursive=True) + glob.glob("*.csv") \
            + glob.glob("/mnt/project/*.csv")
    best, bs = None, -1
    for p in roots:
        s,_ = _score(p)
        if s > bs: best, bs = p, s
    return best, bs

def discover_asset():
    pats = ["table.avif","table.jpeg","table.jpg","table.png","*.avif","*playmat*","*table*"]
    for pat in pats:
        for root in ["/kaggle/input/**/","*","/mnt/project/"]:
            hits=[h for h in glob.glob(root+pat, recursive=True)
                  if h.lower().endswith((".avif",".jpeg",".jpg",".png"))]
            if hits: return hits[0]
    return None

CSV_PATH, sc = discover_csv()
ASSET_PATH  = discover_asset()
raw = pd.read_csv(CSV_PATH)
raw.columns = raw.columns.str.strip()
for c in raw.columns:
    if raw[c].dtype == object:
        raw[c] = raw[c].astype(str).str.strip().replace({"nan":np.nan,"None":np.nan,"":np.nan})

# %% [notebook cell 8]
# ---- canonical feature engineering (bilingual-safe) ----
STAGE = "Stage (Pokémon)/Type (Energy and Trainer)"
cards = raw.copy()
cards["eff"] = cards["Effect Explanation"].fillna("").astype(str)

def card_kind(s):
    s=str(s)
    if "Pokémon" in s: return "Pokémon"
    if s in ("Item","Supporter","Stadium","Pokémon Tool"): return "Trainer"
    if "Energy" in s: return "Energy"
    return "Other"
cards["kind"] = cards[STAGE].apply(card_kind)

# energy cost: {X} braces + ● colorless tokens  (handles JP 竜 / multi-glyph)
def cost_count(c):
    if pd.isna(c): return 0
    c=str(c); return len(re.findall(r"\{[^}]+\}",c)) + c.count("●")
cards["energy_cost"] = cards["Cost"].apply(cost_count)

def dmg_num(d):
    if pd.isna(d): return np.nan
    m=re.findall(r"\d+",str(d)); return float(m[0]) if m else np.nan
cards["damage"] = cards["Damage"].apply(dmg_num)
cards["HP"] = pd.to_numeric(cards["HP"], errors="coerce")
cards["retreat"] = pd.to_numeric(cards["Retreat"], errors="coerce")
cards["dpe"] = np.where((cards["energy_cost"]>0)&cards["damage"].notna(),
                        cards["damage"]/cards["energy_cost"].replace(0,np.nan), np.nan)
cards["prize_value"] = np.where(cards["Rule"].fillna("").str.contains("ex|Mega",case=False),2,1)
cards["is_ex"] = cards["Rule"].fillna("").str.contains("ex|Mega|ACE",case=False)
# primary type glyph (strip multiplicity); JP 竜 → Dragon
TMAP={"竜":"Dragon"}
def prim_type(t):
    if pd.isna(t): return "—"
    t=str(t)
    if t in TMAP: return TMAP[t]
    m=re.findall(r"\{([^}]+)\}",t); return m[0] if m else t[:6]
cards["type1"] = cards["Type"].apply(prim_type)

# %% [notebook cell 10]
ROLE_PATTERNS = {  # English idioms | Japanese rule vocabulary
 "Search":     r"search your deck|put (it|them) into your hand|デッキから",
 "Draw":       r"draw \d|draw cards|look at the top \d|引く",
 "EnergyAccel":r"attach .*?energy.*?to (1|one|a|your)|エネルギー.*?つける|accelerat",
 "EvoAccel":   r"evolves from|stage 2 card.*hand|rare candy|進化",
 "Disrupt":    r"opponent.s hand|discard .*?from .*?opponent|shuffle.*?opponent.s|相手の",
 "Pivot":      r"switch out your opponent|switch your active|scoop up|入れ替え",
 "Recovery":   r"heal \d|remove \d+ damage counter|from your discard pile.*?hand|回復",
 "Status":     r"asleep|paralyzed|confused|poisoned|burned|どく|ねむり|まひ",
 "Spread":     r"damage to each|each of your opponent.s benched|ベンチ.*?ダメージ",
}
ROLE_W = {"Search":3,"Draw":2.5,"EnergyAccel":3,"EvoAccel":2,"Disrupt":2.5,
          "Pivot":1.5,"Recovery":2,"Status":1.5,"Spread":1.5}
for r,p in ROLE_PATTERNS.items():
    cards[r] = cards["eff"].str.contains(p, case=False, regex=True, na=False)

# ecological niche
pk = cards[cards["kind"]=="Pokémon"]
HP_HI, DMG_HI, HP_LO = pk["HP"].quantile(.75), pk["damage"].quantile(.70), pk["HP"].quantile(.35)
def niche(r):
    if r["kind"]=="Trainer": return "Engine" if any(r[k] for k in ROLE_PATTERNS) else "Tech"
    if r["kind"]=="Energy":  return "Resource"
    if r["kind"]!="Pokémon": return "—"
    hp,dm = (r["HP"] or 0), (r["damage"] or 0)
    if r["is_ex"] and dm>=DMG_HI:                       return "Apex Predator"
    if dm>=DMG_HI and hp<=HP_LO:                         return "Glass Cannon"
    if hp>=HP_HI and dm< DMG_HI:                         return "Tank/Wall"
    if any(r[k] for k in ["Search","Draw","EnergyAccel","EvoAccel"]): return "Engine"
    if any(r[k] for k in ["Disrupt","Pivot","Status","Spread"]):      return "Disruptor"
    return "Striker"
cards["niche"] = cards.apply(niche, axis=1)

# ---- strategy score (feeds §3 console, §4 graph, §5 signals) ----
cards["func_score"] = sum(cards[r].astype(int)*w for r,w in ROLE_W.items())
cards["atk_score"]  = (cards["dpe"].fillna(0)/max(cards["dpe"].max(),1))*5 + cards["is_ex"].astype(int)*2
cards["strategy_score"] = (cards["func_score"]+cards["atk_score"]).round(2)

cov = cards[list(ROLE_PATTERNS)].sum().sort_values(ascending=False)

# %% [notebook cell 11]
fig, ax = plt.subplots(1,2, figsize=(13,4.4))
# A: role coverage bars
roles = cov.index.tolist(); vals=cov.values
ax[0].barh(roles[::-1], vals[::-1], color=[GUILD[i%len(GUILD)] for i in range(len(roles))][::-1])
ax[0].set_title("A · Functional-role coverage  (bilingual extraction)", loc="left")
for i,v in enumerate(vals[::-1]): ax[0].text(v+2,i,str(v),va="center",color=MUTE,fontsize=9)
ax[0].set_xlabel("cards matched"); ax[0].spines[["top","right"]].set_visible(False)
# B: niche census donut
nc = cards[cards["kind"]=="Pokémon"]["niche"].value_counts()
cols=[ {"Apex Predator":PINK,"Glass Cannon":AMBER,"Tank/Wall":CYAN,"Engine":TEAL,
        "Disruptor":VIOLET,"Striker":SLATE}.get(k,MUTE) for k in nc.index]
w,_=ax[1].pie(nc.values, colors=cols, startangle=90, counterclock=False,
              wedgeprops=dict(width=0.42,edgecolor=INK,linewidth=2))
ax[1].legend(w,[f"{k}  ({v})" for k,v in nc.items()],loc="center left",
             bbox_to_anchor=(0.92,0.5),frameon=False,fontsize=9)
ax[1].set_title("B · Ecological-niche distribution  (Pokémon)", loc="left")
ax[1].text(0,0,f"{nc.sum()}\nPokémon",ha="center",va="center",color=FG,fontsize=12,fontweight="bold")
plt.tight_layout(); plt.show()

# %% [notebook cell 13]
# ===== Card Intelligence Console — inline HTML/JS (no CDN; survives Kaggle iframe) =====
import json as _json
_roles=list(ROLE_PATTERNS)
def _payload(r):
    return dict(n=r["Card Name"], k=r["kind"], niche=r["niche"], t=str(r["type1"]),
               hp=None if pd.isna(r["HP"]) else int(r["HP"]),
               dmg=None if pd.isna(r["damage"]) else int(r["damage"]),
               dpe=None if pd.isna(r["dpe"]) else round(float(r["dpe"]),1),
               cost=int(r["energy_cost"]), ex=bool(r["is_ex"]),
               ss=round(float(r["strategy_score"]),1),
               roles=[x for x in _roles if r[x]],
               eff=(str(r["Effect Explanation"])[:240] if pd.notna(r["Effect Explanation"]) else ""))
_pool=cards.sort_values("strategy_score",ascending=False).head(280)
_DATA=[_payload(r) for _,r in _pool.iterrows()]
_TYPES=sorted({d["t"] for d in _DATA if d["t"] not in ("—","")})
_NICHES=["Apex Predator","Glass Cannon","Tank/Wall","Engine","Disruptor","Striker","Tech","Resource"]
_NCOL={"Apex Predator":PINK,"Glass Cannon":AMBER,"Tank/Wall":CYAN,"Engine":TEAL,
       "Disruptor":VIOLET,"Striker":SLATE,"Tech":"#6ee7ff","Resource":LIME}
_HTML="""
<div id="cic" style="font-family:ui-sans-serif,system-ui,Segoe UI,Roboto;background:%(PAPER)s;
 border:1px solid #24314a;border-radius:14px;padding:16px 18px;color:%(FG)s;max-width:960px">
 <div style="display:flex;justify-content:space-between;align-items:baseline;flex-wrap:wrap;gap:8px">
   <div style="font-size:17px;font-weight:700">🃏 Card Intelligence Console
     <span style="color:%(MUTE)s;font-weight:400;font-size:12px">カードデータ照会 · %(N)d high-signal cards</span></div>
   <input id="cic_q" placeholder="search name / effect…" style="background:%(INK)s;border:1px solid #2a3a56;
     color:%(FG)s;border-radius:8px;padding:7px 11px;font-size:13px;width:230px;outline:none">
 </div>
 <div id="cic_roles" style="display:flex;gap:6px;flex-wrap:wrap;margin:12px 0 6px"></div>
 <div style="display:flex;gap:10px;align-items:center;margin:8px 0 4px;flex-wrap:wrap">
   <select id="cic_niche" style="background:%(INK)s;color:%(FG)s;border:1px solid #2a3a56;border-radius:8px;padding:6px 9px;font-size:12px"></select>
   <select id="cic_type"  style="background:%(INK)s;color:%(FG)s;border:1px solid #2a3a56;border-radius:8px;padding:6px 9px;font-size:12px"></select>
   <select id="cic_sort"  style="background:%(INK)s;color:%(FG)s;border:1px solid #2a3a56;border-radius:8px;padding:6px 9px;font-size:12px">
     <option value="ss">sort: strategy score</option><option value="dpe">sort: damage/energy</option>
     <option value="hp">sort: HP</option><option value="dmg">sort: damage</option></select>
   <span id="cic_count" style="color:%(MUTE)s;font-size:12px;margin-left:auto"></span>
 </div>
 <div id="cic_list" style="margin-top:8px;max-height:430px;overflow:auto"></div>
</div>
<script>
(function(){
 var D=%(DATA)s, ROLES=%(ROLES)s, NCOL=%(NCOL)s, NICHES=%(NICHES)s, TYPES=%(TYPES)s;
 var FG="%(FG)s",MUTE="%(MUTE)s",INK="%(INK)s",TEAL="%(TEAL)s";
 var sel={roles:new Set(),niche:"",type:"",q:"",sort:"ss"};
 var rb=document.getElementById("cic_roles");
 ROLES.forEach(function(r){var c=document.createElement("span");c.textContent=r;
   c.style.cssText="cursor:pointer;font-size:11px;padding:4px 9px;border-radius:20px;border:1px solid #2a3a56;color:"+MUTE;
   c.onclick=function(){if(sel.roles.has(r)){sel.roles.delete(r);c.style.background="";c.style.color=MUTE;c.style.borderColor="#2a3a56";}
     else{sel.roles.add(r);c.style.background=TEAL;c.style.color=INK;c.style.borderColor=TEAL;}render();};rb.appendChild(c);});
 var ns=document.getElementById("cic_niche");ns.innerHTML='<option value="">niche: all</option>'+NICHES.map(function(n){return '<option>'+n+'</option>'}).join("");
 var ts=document.getElementById("cic_type");ts.innerHTML='<option value="">type: all</option>'+TYPES.map(function(t){return '<option>'+t+'</option>'}).join("");
 ns.onchange=function(){sel.niche=ns.value;render()};ts.onchange=function(){sel.type=ts.value;render()};
 document.getElementById("cic_sort").onchange=function(e){sel.sort=e.target.value;render()};
 document.getElementById("cic_q").oninput=function(e){sel.q=e.target.value.toLowerCase();render()};
 var maxss=Math.max.apply(null,D.map(function(d){return d.ss}));
 function render(){
   var L=document.getElementById("cic_list");L.innerHTML="";
   var f=D.filter(function(d){
     if(sel.niche&&d.niche!==sel.niche)return false;
     if(sel.type&&d.t!==sel.type)return false;
     if(sel.roles.size){for(var r of sel.roles)if(d.roles.indexOf(r)<0)return false;}
     if(sel.q&&(d.n.toLowerCase().indexOf(sel.q)<0&&d.eff.toLowerCase().indexOf(sel.q)<0))return false;
     return true;});
   f.sort(function(a,b){return (b[sel.sort]||0)-(a[sel.sort]||0)});
   document.getElementById("cic_count").textContent=f.length+" cards";
   f.slice(0,120).forEach(function(d){
     var col=NCOL[d.niche]||MUTE;
     var row=document.createElement("div");
     row.style.cssText="border:1px solid #1d2840;border-bottom:1px solid #1d2840;padding:9px 6px;cursor:pointer";
     row.style.borderColor="#1d2840";
     var bar=Math.round((d.ss/maxss)*100);
     row.innerHTML='<div style="display:flex;align-items:center;gap:10px">'
       +'<span style="width:9px;height:9px;border-radius:50%%;background:'+col+';flex:none"></span>'
       +'<b style="font-size:13px">'+d.n+(d.ex?' <span style="color:'+col+'">★</span>':'')+'</b>'
       +'<span style="color:'+MUTE+';font-size:11px">'+d.niche+' · '+d.t+'</span>'
       +'<span style="margin-left:auto;font-size:11px;color:'+MUTE+'">SS '+d.ss+'</span>'
       +'<span style="width:90px;height:6px;background:#1a2435;border-radius:4px;overflow:hidden;flex:none">'
       +'<span style="display:block;height:6px;width:'+bar+'%%;background:'+col+'"></span></span></div>'
       +'<div class="cic_det" style="display:none;margin:8px 0 2px 19px;font-size:12px;color:'+FG+'">'
       +'<span style="color:'+MUTE+'">HP</span> '+(d.hp||'—')+'  '
       +'<span style="color:'+MUTE+'">DMG</span> '+(d.dmg||'—')+'  '
       +'<span style="color:'+MUTE+'">cost</span> '+d.cost+'  '
       +'<span style="color:'+MUTE+'">DPE</span> '+(d.dpe||'—')+'  '
       +'<span style="color:'+MUTE+'">roles</span> '+(d.roles.join(", ")||'—')
       +(d.eff?'<div style="color:'+MUTE+';margin-top:5px;line-height:1.4">'+d.eff+'</div>':'')+'</div>';
     row.onclick=function(){var e=row.querySelector(".cic_det");e.style.display=e.style.display==="none"?"block":"none";};
     L.appendChild(row);});
 }
 render();
})();
</script>
""" % dict(PAPER=PAPER,FG=FG,MUTE=MUTE,INK=INK,TEAL=TEAL,N=len(_DATA),
           DATA=_json.dumps(_DATA),ROLES=_json.dumps(_roles),NCOL=_json.dumps(_NCOL),
           NICHES=_json.dumps(_NICHES),TYPES=_json.dumps(_TYPES))
display(HTML(_HTML))

# %% [notebook cell 15]
# ---- strategic core = top engines + top attackers + top tech (heterogeneous on purpose) ----
eng = cards[cards["niche"].isin(["Engine","Disruptor"]) | (cards["kind"]=="Trainer")]\
        .nlargest(22,"func_score")
atk = cards[cards["niche"].isin(["Apex Predator","Glass Cannon","Striker","Tank/Wall"])]\
        .nlargest(22,"atk_score")
core = pd.concat([eng,atk]).drop_duplicates("Card Name").reset_index(drop=True)
core["nid"]=core.index

def primary_role(r):
    for k in ["Search","EnergyAccel","EvoAccel","Draw","Disrupt","Recovery","Pivot","Status","Spread"]:
        if r[k]: return k
    return {"Apex Predator":"Apex","Glass Cannon":"GlassCannon","Tank/Wall":"Tank"}.get(r["niche"],"Striker")
core["prole"]=core.apply(primary_role,axis=1)

ENGINE={"Search","Draw","EnergyAccel","EvoAccel"}; ATTACK={"Apex","GlassCannon","Striker"}
G=nx.Graph()
for _,r in core.iterrows():
    G.add_node(int(r["nid"]), name=r["Card Name"], role=r["prole"],
               score=float(r["strategy_score"]), type1=r["type1"], kind=r["kind"])
for i in range(len(core)):
    for j in range(i+1,len(core)):
        a,b=core.iloc[i],core.iloc[j]; ra,rb=a["prole"],b["prole"]; w=0.0
        if (ra in ENGINE and rb in ATTACK) or (rb in ENGINE and ra in ATTACK): w+=2.0
        if ({"EnergyAccel"}&{ra,rb}) and max(a["energy_cost"],b["energy_cost"])>=3: w+=1.5
        if a["type1"]==b["type1"] and a["type1"] not in ("—",""): w+=1.2
        if ({"Recovery"}&{ra,rb}) and ({"Apex"}&{ra,rb}): w+=1.5
        if ({"Pivot"}&{ra,rb}) and ({"Tank"}&{ra,rb}): w+=1.5
        if w>0: G.add_edge(int(a["nid"]),int(b["nid"]),weight=round(w,2))

comm=list(nx.community.greedy_modularity_communities(G,weight="weight"))
node_comm={n:ci for ci,c in enumerate(comm) for n in c}
btw=nx.betweenness_centrality(G,weight="weight")
wdeg=dict(G.degree(weight="weight"))
for n in G.nodes:
    G.nodes[n]["comm"]=node_comm.get(n,0); G.nodes[n]["btw"]=round(btw[n],3); G.nodes[n]["wdeg"]=round(wdeg[n],1)

# %% [notebook cell 16]
# ===== Ontology Role Synergy Graph — cinema-grade 3D (inline Canvas; no CDN, internet-off safe) =====
# Nodes = functional niches · edges = observed role co-occurrence (PMI) blended with falsifiable
# domain priors · node size = degree · ring = betweenness bridge · particle flow = synergy weight
# · teal = data-driven (observed ≥ prior) · amber = prior-driven assumption.
import os, re, json, html, itertools, math
import pandas as pd
import numpy as np
df = raw   # use the already-canonicalised in-memory table (schema-adaptive upstream)

def _resolve_df():
    g = globals()
    for name in ("df", "cards_df", "card_df", "data"):
        obj = g.get(name)
        if isinstance(obj, pd.DataFrame) and len(obj):
            return obj.copy()
    candidates = [
        "/kaggle/input/pokemon-tcg/final_pokemon_cards_database.csv",
        "final_pokemon_cards_database.csv",
        "/mnt/project/final_pokemon_cards_database.csv",
    ]
    for p in candidates:
        if os.path.exists(p):
            return pd.read_csv(p)
    for root, _, files in os.walk("/kaggle/input"):
        for f in files:
            if f.lower().endswith(".csv"):
                return pd.read_csv(os.path.join(root, f))
    raise FileNotFoundError("No card database found.")

def _col(df, *aliases):
    norm = {re.sub(r'[^a-z]', '', c.lower()): c for c in df.columns}
    for a in aliases:
        k = re.sub(r'[^a-z]', '', a.lower())
        if k in norm:
            return norm[k]
        for nk, orig in norm.items():
            if k and k in nk:
                return orig
    return None

ROLE_ORDER = [
    "Draw Engine", "Search / Tutor", "Energy Accelerator", "Evolution Engine",
    "Damage Engine", "Defense / Healing", "Status / Control", "Disruption",
    "Mobility / Switch", "Tool / Stadium / Supporter Utility", "Apex Threat",
]
ROLE_NICHE = {
    "Draw Engine":        "Resource metabolism — converts turns into card velocity",
    "Search / Tutor":     "Foraging — pulls specific prey (cards) from the deck",
    "Energy Accelerator": "Energy uptake — accelerates the metabolic budget",
    "Evolution Engine":   "Ontogeny — drives developmental progression to higher stages",
    "Damage Engine":      "Predation — primary kill output of the organism",
    "Defense / Healing":  "Homeostasis — damage mitigation & self-repair",
    "Status / Control":   "Venom / paralysis — degrades opponent capacity",
    "Disruption":         "Competitive exclusion — denies opponent resources",
    "Mobility / Switch":  "Dispersal — repositions the active organism",
    "Tool / Stadium / Supporter Utility": "Niche construction — reshapes the shared environment",
    "Apex Threat":        "Apex predator — ex / Mega / ACE SPEC high-leverage finishers",
}
ROLE_PATTERNS = {
    "Draw Engine": [r"draw \d+ card", r"draw a card", r"draw cards", r"draw until",
        r"カードを\d*枚?引", r"手札に加え.*山札"],
    "Search / Tutor": [r"search your deck", r"put .* from your deck into your hand",
        r"look at the top .* of your deck", r"山札.*探し", r"山札を見"],
    "Energy Accelerator": [r"attach .* energy .* from", r"attach an? .* energy", r"accelerat",
        r"energy .* from your discard pile", r"エネルギー.*つけ", r"エネルギーを.*加速"],
    "Evolution Engine": [r"evolve", r"into a stage \d", r"rare candy", r"進化"],
    "Damage Engine": [r"\bdoes? \d+ (more )?damage", r"deals? \d+ damage", r"\d+ damage to",
        r"damage counter", r"ダメージ", r"\d+ ?damage"],
    "Defense / Healing": [r"prevent all damage", r"\d+ less damage", r"heal \d+",
        r"remove .* damage counter", r"can't be (knocked|damaged)", r"ダメージを.*受けない",
        r"回復", r"HPを回復"],
    "Status / Control": [r"asleep|paralyzed|confused|burned|poisoned",
        r"can't (attack|retreat|use)", r"special condition",
        r"ねむり|マヒ|こんらん|やけど|どく", r"特殊状態"],
    "Disruption": [r"discard .* from your opponent", r"opponent.*discard", r"shuffle .* opponent",
        r"put .* opponent.*into.*deck", r"opponent.*can't", r"相手.*トラッシュ", r"相手の手札"],
    "Mobility / Switch": [r"switch", r"retreat cost", r"to the bench", r"to the active",
        r"gust", r"入れ替え", r"ベンチ.*バトル"],
    "Tool / Stadium / Supporter Utility": [r"\bstadium\b", r"pokémon tool", r"attach .* tool",
        r"as long as this stadium", r"スタジアム", r"どうぐ"],
}
def _tag_roles(text, stype, rule):
    roles = set()
    t = "" if pd.isna(text) else str(text).lower()
    for role, pats in ROLE_PATTERNS.items():
        if any(re.search(p, t) for p in pats):
            roles.add(role)
    s = "" if pd.isna(stype) else str(stype).lower()
    if "stadium" in s or "tool" in s or "supporter" in s or "item" in s:
        roles.add("Tool / Stadium / Supporter Utility")
    if "stage 1" in s or "stage 2" in s:
        roles.add("Evolution Engine")
    if "energy" in s:
        roles.add("Energy Accelerator")
    r = "" if pd.isna(rule) else str(rule).lower()
    if any(k in r for k in ("ex", "mega", "ace spec")):
        roles.add("Apex Threat")
    return roles

PRIOR = {
    ("Energy Accelerator", "Damage Engine"): 0.95,
    ("Energy Accelerator", "Apex Threat"):   0.90,
    ("Evolution Engine",  "Search / Tutor"): 0.92,
    ("Evolution Engine",  "Apex Threat"):    0.85,
    ("Search / Tutor",    "Draw Engine"):    0.80,
    ("Search / Tutor",    "Energy Accelerator"): 0.70,
    ("Damage Engine",     "Apex Threat"):    0.88,
    ("Mobility / Switch", "Damage Engine"):  0.78,
    ("Mobility / Switch", "Status / Control"): 0.65,
    ("Disruption",        "Status / Control"): 0.82,
    ("Disruption",        "Draw Engine"):     0.60,
    ("Defense / Healing", "Apex Threat"):     0.72,
    ("Defense / Healing", "Tool / Stadium / Supporter Utility"): 0.66,
    ("Draw Engine",       "Energy Accelerator"): 0.62,
    ("Tool / Stadium / Supporter Utility", "Damage Engine"): 0.55,
    ("Tool / Stadium / Supporter Utility", "Defense / Healing"): 0.58,
}
def _prior(a, b):
    return PRIOR.get((a, b), PRIOR.get((b, a), 0.0))

def build_graph(df, alpha=0.6):
    c_eff  = _col(df, "Effect Explanation", "effect")
    c_styp = _col(df, "Stage (Pokémon)/Type (Energy and Trainer)", "stage", "type energy trainer")
    c_rule = _col(df, "Rule")
    card_roles, role_count = [], {r: 0 for r in ROLE_ORDER}
    for _, row in df.iterrows():
        roles = _tag_roles(row.get(c_eff), row.get(c_styp), row.get(c_rule))
        if roles:
            card_roles.append(roles)
            for r in roles:
                role_count[r] += 1
    N = max(len(card_roles), 1)
    co = {}
    for roles in card_roles:
        for a, b in itertools.combinations(sorted(roles), 2):
            co[(a, b)] = co.get((a, b), 0) + 1
    edges = []
    for (a, b), n_ab in co.items():
        p_ab = n_ab / N
        p_a, p_b = role_count[a] / N, role_count[b] / N
        pmi = math.log((p_ab + 1e-9) / (p_a * p_b + 1e-9))
        observed = 1 / (1 + math.exp(-pmi))
        pr = _prior(a, b)
        weight = alpha * observed + (1 - alpha) * pr
        if weight < 0.18 and n_ab < 4:
            continue
        edges.append(dict(source=a, target=b, observed_cooccurrence=round(observed, 3),
                          prior_weight=round(pr, 3), cooccur_n=n_ab, weight=round(weight, 3)))
    edges.sort(key=lambda e: e["weight"], reverse=True)
    return role_count, edges

def graph_metrics(role_count, edges):
    import networkx as nx
    G = nx.Graph()
    for r, n in role_count.items():
        if n > 0:
            G.add_node(r, count=n)
    for e in edges:
        G.add_edge(e["source"], e["target"], weight=e["weight"])
    if G.number_of_nodes() == 0:
        return {}, {}, {}
    deg  = nx.degree_centrality(G)
    btw  = nx.betweenness_centrality(G, weight="weight") if G.number_of_edges() else {n: 0 for n in G}
    try:
        comms = list(nx.community.greedy_modularity_communities(G, weight="weight"))
    except Exception:
        comms = [set(G.nodes())]
    comm_of = {n: ci for ci, cs in enumerate(comms) for n in cs}
    return deg, btw, comm_of

def compute_layout(role_count, edges, seed=7):
    import networkx as nx
    G = nx.Graph()
    for r, n in role_count.items():
        if n > 0: G.add_node(r)
    for e in edges:
        G.add_edge(e["source"], e["target"], weight=e["weight"])
    if G.number_of_nodes() == 0: return {}
    try:
        pos = nx.spring_layout(G, dim=3, seed=seed, weight="weight", k=1.4, iterations=220)
    except Exception:
        pos = nx.spring_layout(G, dim=3, seed=seed)
    P = np.array(list(pos.values()), float)
    P -= P.mean(0)
    P /= (np.abs(P).max() + 1e-9)
    return {n: P[i].tolist() for i, n in enumerate(pos)}

PALETTE = ["#5ad1c4", "#7c5cff", "#ff5d8f", "#ffb347", "#62b6ff", "#9be15d", "#ff7a59"]

def render_html(role_count, edges, deg, btw, comm_of, pos=None, height=720):
    if pos is None: pos = compute_layout(role_count, edges)
    nodes = []
    for r, n in role_count.items():
        if n == 0: continue
        p = pos.get(r, [0, 0, 0])
        nodes.append(dict(id=r, count=int(n), niche=ROLE_NICHE.get(r, ""),
            deg=round(deg.get(r, 0), 3), btw=round(btw.get(r, 0), 3),
            comm=int(comm_of.get(r, 0)), color=PALETTE[comm_of.get(r, 0) % len(PALETTE)],
            x=round(p[0], 4), y=round(p[1], 4), z=round(p[2], 4)))
    data = json.dumps(dict(nodes=nodes, links=edges))
    uid = "syn_" + str(abs(hash(data)) % 10**8)
    return f"""
<div id="{uid}_wrap" style="position:relative;width:100%;height:{height}px;border-radius:16px;
     overflow:hidden;font-family:'Inter',system-ui,sans-serif;cursor:grab;
     background:radial-gradient(circle at 32% 22%,#0f1a33 0%,#070b16 68%,#04060d 100%);">
  <canvas id="{uid}_cv" style="width:100%;height:100%;display:block;"></canvas>
  <div style="position:absolute;top:14px;left:18px;color:#e6ecff;pointer-events:none;
       text-shadow:0 2px 8px #000;max-width:580px;">
    <div style="font-size:17px;font-weight:800;">Ontology Role Synergy Graph &nbsp;&middot;&nbsp; 3D</div>
    <div style="font-size:11.5px;opacity:.72;margin-top:2px;">
      node size = degree centrality &middot; ring = betweenness (bridge) &middot; color = community
      &middot; link width &amp; particle flow = synergy weight</div>
    <div style="font-size:11px;margin-top:5px;">
      <span style="color:#5ad1c4;font-weight:700;">&#9679;</span> data-driven (observed &ge; prior)
      &nbsp;&middot;&nbsp; <span style="color:#ffb347;font-weight:700;">&#9679;</span> prior-driven</div>
  </div>
  <div id="{uid}_info" style="position:absolute;bottom:14px;left:18px;color:#cfe0ff;font-size:12px;
       background:rgba(8,12,24,.74);backdrop-filter:blur(6px);padding:10px 13px;border-radius:11px;
       max-width:360px;line-height:1.5;border:1px solid rgba(120,150,255,.18);min-height:18px;
       box-shadow:0 8px 30px rgba(0,0,0,.5);pointer-events:none;">
       Drag to rotate &middot; hover a node or link to inspect the signal.</div>
  <button id="{uid}_rot" style="position:absolute;top:14px;right:18px;cursor:pointer;border:none;
       color:#dfe7ff;background:rgba(120,140,255,.18);padding:7px 12px;border-radius:9px;
       font-size:12px;font-weight:600;">&#9208; rotation</button>
</div>
<script>
(function(){{
  var D={data}, W=document.getElementById("{uid}_wrap"),
      cv=document.getElementById("{uid}_cv"), ctx=cv.getContext("2d"),
      info=document.getElementById("{uid}_info");
  var byId={{}}; D.nodes.forEach(function(n){{byId[n.id]=n;}});
  D.links.forEach(function(l){{l.s=byId[l.source];l.t=byId[l.target];
     l.data=l.observed_cooccurrence>=l.prior_weight; l.col=l.data?"#5ad1c4":"#ffb347";}});
  var maxW=Math.max.apply(null,D.links.map(l=>l.weight).concat([1]));
  var maxDeg=Math.max.apply(null,D.nodes.map(n=>n.deg).concat([.001]));
  var maxBtw=Math.max.apply(null,D.nodes.map(n=>n.btw).concat([.001]));
  var DPR=Math.min(window.devicePixelRatio||1,2), Wd=0,Hd=0;
  function resize(){{Wd=W.clientWidth;Hd=W.clientHeight;cv.width=Wd*DPR;cv.height=Hd*DPR;
     ctx.setTransform(DPR,0,0,DPR,0,0);}}
  resize(); window.addEventListener("resize",resize);
  var ay=0.5, ax=-0.35, autoRot=true, dragging=false, lx=0, ly=0, hlNode=null, hlLink=null;
  var SCALE=Math.min(Wd,Hd)*0.32, CAM=3.0;
  function rot(p){{
    var cy=Math.cos(ay),sy=Math.sin(ay),cx=Math.cos(ax),sx=Math.sin(ax);
    var x=p.x*cy - p.z*sy, z=p.x*sy + p.z*cy, y=p.y;
    var y2=y*cx - z*sx, z2=y*sx + z*cx;
    return {{x:x, y:y2, z:z2}};
  }}
  function proj(r){{ var f=CAM/(CAM - r.z*1.15);
    return {{X:Wd/2 + r.x*SCALE*f, Y:Hd/2 + r.y*SCALE*f, f:f, z:r.z}}; }}
  function frame(){{
    if(autoRot && !dragging) ay+=0.0042;
    SCALE=Math.min(Wd,Hd)*0.32;
    ctx.clearRect(0,0,Wd,Hd);
    D.nodes.forEach(function(n){{ var p=proj(rot(n)); n._X=p.X;n._Y=p.Y;n._f=p.f;n._z=p.z; }});
    var le=D.links.slice().sort((a,b)=>((a.s._z+a.t._z)-(b.s._z+b.t._z)));
    ctx.lineCap="round";
    le.forEach(function(l){{
      var hot=(hlLink===l)||(hlNode&&(l.source===hlNode.id||l.target===hlNode.id));
      var dim=(hlNode||hlLink)&&!hot;
      ctx.beginPath(); ctx.moveTo(l.s._X,l.s._Y); ctx.lineTo(l.t._X,l.t._Y);
      ctx.lineWidth=(hot?2.4:0.7)*(0.5+1.6*(l.weight/maxW));
      ctx.strokeStyle = dim?"rgba(120,140,200,0.05)":(hot?"rgba(190,211,255,0.85)":"rgba(150,170,230,0.26)");
      ctx.stroke();
    }});
    ctx.globalCompositeOperation="lighter";
    var now=performance.now()/1000;
    le.forEach(function(l){{
      if((hlNode||hlLink) && !((hlLink===l)||(hlNode&&(l.source===hlNode.id||l.target===hlNode.id)))) return;
      var cnt=Math.round(2+7*(l.weight/maxW)), spd=0.10+0.55*(l.weight/maxW);
      for(var i=0;i<cnt;i++){{
        var t=((now*spd + i/cnt)%1);
        var X=l.s._X+(l.t._X-l.s._X)*t, Y=l.s._Y+(l.t._Y-l.s._Y)*t;
        var f=(l.s._f+l.t._f)/2, rr=(1.4+2.4*(l.weight/maxW))*f;
        var g=ctx.createRadialGradient(X,Y,0,X,Y,rr*3);
        g.addColorStop(0,l.col); g.addColorStop(1,"rgba(0,0,0,0)");
        ctx.fillStyle=g; ctx.beginPath(); ctx.arc(X,Y,rr*3,0,6.283); ctx.fill();
      }}
    }});
    var ns=D.nodes.slice().sort((a,b)=>a._z-b._z);
    ns.forEach(function(n){{
      var dim=(hlNode&&hlNode!==n&&!(D.links.some(function(l){{return (l.source===hlNode.id&&l.target===n.id)||(l.target===hlNode.id&&l.source===n.id);}})))||(hlLink&&l_end(hlLink,n)===false);
      var r=(3.2+5.0*(n.deg/maxDeg))*n._f, X=n._X, Y=n._Y;
      var g=ctx.createRadialGradient(X,Y,0,X,Y,r*2.6);
      g.addColorStop(0,n.color); g.addColorStop(0.4,n.color); g.addColorStop(1,"rgba(0,0,0,0)");
      ctx.globalAlpha=dim?0.18:0.55; ctx.fillStyle=g;
      ctx.beginPath(); ctx.arc(X,Y,r*2.6,0,6.283); ctx.fill();
      ctx.globalAlpha=1; n._r=r; n._dim=dim;
    }});
    ctx.globalCompositeOperation="source-over";
    ns.forEach(function(n){{
      var r=n._r, X=n._X, Y=n._Y;
      ctx.globalAlpha=n._dim?0.35:1;
      ctx.beginPath(); ctx.arc(X,Y,r,0,6.283);
      ctx.fillStyle=n.color; ctx.fill();
      ctx.lineWidth=1.2; ctx.strokeStyle="rgba(255,255,255,0.85)"; ctx.stroke();
      if(n.btw>0.001){{ ctx.beginPath(); ctx.arc(X,Y,r*1.7,0,6.283);
        ctx.lineWidth=0.8+2.2*(n.btw/maxBtw); ctx.strokeStyle="rgba(255,255,255,0.7)"; ctx.stroke(); }}
      ctx.globalAlpha=1;
    }});
    ctx.textAlign="center"; ctx.textBaseline="middle";
    le.forEach(function(l){{
      var hot=(hlLink===l)||(hlNode&&(l.source===hlNode.id||l.target===hlNode.id));
      if((hlNode||hlLink)&&!hot) return;
      var X=(l.s._X+l.t._X)/2, Y=(l.s._Y+l.t._Y)/2;
      ctx.font=(hot?"700 11px":"700 9px")+" Inter,sans-serif";
      var tx=l.weight.toFixed(2), w=ctx.measureText(tx).width+6;
      ctx.fillStyle="rgba(6,10,20,0.7)"; rrect(X-w/2,Y-7,w,14,3); ctx.fill();
      ctx.fillStyle=l.col; ctx.fillText(tx,X,Y);
    }});
    ns.forEach(function(n){{
      if(n._dim) return;
      var X=n._X, Y=n._Y - n._r - 9;
      ctx.font="700 11.5px Inter,sans-serif";
      var w=ctx.measureText(n.id).width+10;
      ctx.fillStyle="rgba(8,12,24,0.82)"; rrect(X-w/2,Y-8.5,w,17,4); ctx.fill();
      ctx.fillStyle="#fff"; ctx.fillText(n.id,X,Y);
    }});
    requestAnimationFrame(frame);
  }}
  function l_end(l,n){{ return l.source===n.id||l.target===n.id; }}
  function rrect(x,y,w,h,r){{ ctx.beginPath(); ctx.moveTo(x+r,y);
    ctx.arcTo(x+w,y,x+w,y+h,r); ctx.arcTo(x+w,y+h,x,y+h,r);
    ctx.arcTo(x,y+h,x,y,r); ctx.arcTo(x,y,x+w,y,r); ctx.closePath(); }}
  function pick(mx,my){{
    var best=null,bd=18;
    D.nodes.forEach(function(n){{var d=Math.hypot(n._X-mx,n._Y-my); if(d<Math.max(bd,n._r+6)&&d<bd+n._r){{bd=d;best=n;}}}});
    return best;
  }}
  function pickLink(mx,my){{
    var best=null,bd=7;
    D.links.forEach(function(l){{
      var x1=l.s._X,y1=l.s._Y,x2=l.t._X,y2=l.t._Y, dx=x2-x1,dy=y2-y1, L=dx*dx+dy*dy||1;
      var tt=Math.max(0,Math.min(1,((mx-x1)*dx+(my-y1)*dy)/L));
      var px=x1+tt*dx, py=y1+tt*dy, d=Math.hypot(mx-px,my-py);
      if(d<bd){{bd=d;best=l;}}
    }}); return best;
  }}
  cv.addEventListener("mousedown",function(e){{dragging=true;lx=e.clientX;ly=e.clientY;W.style.cursor="grabbing";}});
  window.addEventListener("mouseup",function(){{dragging=false;W.style.cursor="grab";}});
  cv.addEventListener("mousemove",function(e){{
    var rb=cv.getBoundingClientRect(), mx=e.clientX-rb.left, my=e.clientY-rb.top;
    if(dragging){{ ay+=(e.clientX-lx)*0.008; ax+=(e.clientY-ly)*0.008;
       ax=Math.max(-1.4,Math.min(1.4,ax)); lx=e.clientX; ly=e.clientY; return; }}
    var n=pick(mx,my); hlNode=n; hlLink=n?null:pickLink(mx,my);
    if(n) info.innerHTML="<b style='color:"+n.color+";font-size:13px'>"+n.id+"</b><br>"
        +"<span style='opacity:.8'>"+n.niche+"</span><br>cards: <b>"+n.count
        +"</b> &middot; degree: <b>"+n.deg.toFixed(2)+"</b> &middot; bridge: <b>"+n.btw.toFixed(2)+"</b>";
    else if(hlLink){{var l=hlLink;
      info.innerHTML="<b>"+l.source+" &#8594; "+l.target+"</b><br>blended weight: <b>"+l.weight.toFixed(2)
        +"</b><br>observed PMI: <b style='color:#5ad1c4'>"+l.observed_cooccurrence.toFixed(2)
        +"</b> &middot; prior: <b style='color:#ffb347'>"+l.prior_weight.toFixed(2)
        +"</b><br>co-occurring cards: <b>"+l.cooccur_n+"</b><br>flow encodes: <b style='color:"
        +l.col+"'>"+(l.data?"measured co-occurrence":"domain prior")+"</b>";}}
    else info.innerHTML="Drag to rotate &middot; hover a node or link to inspect the signal.";
  }});
  cv.addEventListener("wheel",function(e){{e.preventDefault();CAM=Math.max(1.6,Math.min(6,CAM+(e.deltaY>0?0.2:-0.2)));}},{{passive:false}});
  document.getElementById("{uid}_rot").onclick=function(){{autoRot=!autoRot;
     this.innerHTML=(autoRot?"&#9208;":"&#9654;")+" rotation";}};
  requestAnimationFrame(frame);
}})();
</script>
"""

from IPython.display import HTML, display

def _from_existing():
    g = globals(); edf, Gx = g.get("synergy_edges_df"), g.get("role_graph")
    if edf is None or not hasattr(edf, "columns"): return None
    cols = {c.lower(): c for c in edf.columns}
    def pick(*ks):
        for k in ks:
            for lc, oc in cols.items():
                if k in lc: return oc
        return None
    cs, ct, cw = pick("source","from"), pick("target","to"), pick("weight")
    if not (cs and ct and cw): return None
    co, cp, cn = pick("observed","cooccur"), pick("prior"), pick("cooccur_n","_n","count")
    edges = []
    for _, r in edf.iterrows():
        edges.append(dict(source=str(r[cs]), target=str(r[ct]), weight=round(float(r[cw]),3),
            observed_cooccurrence=round(float(r[co]),3) if co else 0.0,
            prior_weight=round(float(r[cp]),3) if cp else 0.0,
            cooccur_n=int(r[cn]) if cn else 0))
    rc = {}
    for e in edges: rc[e["source"]]=rc.get(e["source"],1); rc[e["target"]]=rc.get(e["target"],1)
    return rc, edges

role_count, edges = build_graph(_resolve_df())
deg, btw, comm = graph_metrics(role_count, edges)
pos = compute_layout(role_count, edges)
synergy_edges_df = pd.DataFrame(edges).sort_values("weight", ascending=False).reset_index(drop=True)
role_signal_df = pd.DataFrame([
    dict(role=r, cards=role_count[r], degree_centrality=round(deg.get(r,0),3),
         betweenness=round(btw.get(r,0),3), community=comm.get(r,0))
    for r in role_count if role_count[r]]).sort_values("degree_centrality", ascending=False).reset_index(drop=True)
display(HTML(render_html(role_count, edges, deg, btw, comm, pos, height=720)))

# %% [notebook cell 18]
sig = []
for n in G.nodes:
    nd = G.nodes[n]
    sig.append(dict(card=nd["name"], role=nd["role"], comm=nd["comm"],
                    archetype=f"A{nd['comm']+1}", strategy_score=nd["score"],
                    graph_centrality=nd["wdeg"], bridge_score=nd["btw"]))
signals = pd.DataFrame(sig).sort_values("graph_centrality", ascending=False).reset_index(drop=True)
signals["signal_gap"] = (signals["graph_centrality"].rank(pct=True)
                         - signals["strategy_score"].rank(pct=True)).round(3)
signals.to_csv("agent_decision_signals.csv", index=False)   # offline artifact

# ---- Decision Signal Map: where does graph value diverge from raw score? ----
_cc = [TEAL, PINK, CYAN, AMBER, VIOLET, LIME, "#ff8c66"]
fig, ax = plt.subplots(figsize=(13.2, 7.6)); ax.set_facecolor(PAPER)
mx, my = signals["strategy_score"].median(), signals["graph_centrality"].median()
ax.axvline(mx, color="#2a3a56", lw=1, ls="--", zorder=1)
ax.axhline(my, color="#2a3a56", lw=1, ls="--", zorder=1)
# quadrant glosses
ax.text(0.985, 0.97, "HUB ENABLERS\nhigh centrality · modest score", transform=ax.transAxes,
        ha="right", va="top", color=CYAN, fontsize=10, fontweight="bold", linespacing=1.4)
ax.text(0.015, 0.97, "GLUE / TECH\ncoupling without raw power", transform=ax.transAxes,
        ha="left", va="top", color=VIOLET, fontsize=10, fontweight="bold", linespacing=1.4)
ax.text(0.985, 0.03, "FINISHERS\nhigh score · peripheral", transform=ax.transAxes,
        ha="right", va="bottom", color=PINK, fontsize=10, fontweight="bold", linespacing=1.4)
ax.text(0.015, 0.03, "ROLE PLAYERS", transform=ax.transAxes,
        ha="left", va="bottom", color=MUTE, fontsize=10, fontweight="bold")
for _, r in signals.iterrows():
    col = _cc[int(r["comm"]) % len(_cc)]
    s = 90 + r["graph_centrality"] * 7
    ring = r["bridge_score"] > 0.04
    ax.scatter(r["strategy_score"], r["graph_centrality"], s=s, color=col,
               edgecolor=(FG if ring else INK), linewidth=(2.0 if ring else 1.0),
               alpha=0.92, zorder=3)
# label the standouts: top centrality, top score, all bridges
_lab = set(signals.nlargest(6, "graph_centrality")["card"]) \
     | set(signals.nlargest(4, "strategy_score")["card"]) \
     | set(signals[signals["bridge_score"] > 0.04]["card"])
for _, r in signals[signals["card"].isin(_lab)].iterrows():
    ax.annotate(r["card"], (r["strategy_score"], r["graph_centrality"]),
                xytext=(6, 6), textcoords="offset points", color=FG, fontsize=8.6,
                fontweight="bold", zorder=4)
ax.set_xlabel("strategy_score   (raw role + attack value)")
ax.set_ylabel("graph_centrality   (weighted degree in synergy net)")
ax.set_title("Agent Decision Signal Map · the gap between RAW value and STRUCTURAL value",
             loc="left", fontsize=13.5)
ax.spines[["top", "right"]].set_visible(False)
# bridge legend marker
ax.scatter([], [], s=140, facecolor="none", edgecolor=FG, linewidth=2, label="bridge (splashable tech)")
ax.legend(loc="upper center", frameon=False, labelcolor=FG, fontsize=9.5,
          bbox_to_anchor=(0.5, -0.085))
plt.tight_layout(); plt.show()

# %% [notebook cell 20]
WEAK = 2.0
def duel(A,B,rng,max_turns=60):
    """One duel. Returns winner 'A'/'B'/'draw'. Faithful to core JP loop, abstracted to the attacker."""
    prize={"A":6,"B":6}; energy={"A":0,"B":0}
    hp={"A":A["hp"],"B":B["hp"]}; P={"A":A,"B":B}; deck={"A":40,"B":40}
    turn="A"
    for _ in range(max_turns):
        o="B" if turn=="A" else "A"; s=P[turn]
        deck[turn]-=1
        if deck[turn]<0: return o                      # deck-out loss
        # one manual energy + synergy-driven acceleration (consistency from the engine network)
        energy[turn]+=1+(1 if rng.random()<s["syn"]*0.5 else 0)
        if energy[turn]>=s["cost"]:
            dmg=s["dmg"]*(WEAK if P[o]["weak"]==s["type"] else 1.0)
            if hp[o]<=dmg:
                prize[turn]-=P[o]["prize"]
                if prize[turn]<=0: return turn
                hp[o]=P[o]["hp"]; energy[o]=max(0,energy[o]-2)   # KO → tempo reset
            else:
                hp[o]-=dmg
        turn=o
    return "A" if prize["A"]<prize["B"] else ("B" if prize["B"]<prize["A"] else "draw")

# build duelist profiles from the strategic-core attackers, synergy = graph centrality (normalised)
atkcore = core[core["prole"].isin(["Apex","GlassCannon","Striker","Tank"])].copy()
atkcore = atkcore[atkcore["damage"].notna() & atkcore["HP"].notna()]
cmax = max(c for c in [G.nodes[n]["wdeg"] for n in G.nodes]) or 1
def profile(r):
    n=int(r["nid"])
    return dict(name=r["Card Name"], hp=float(r["HP"]), dmg=float(r["damage"]),
                cost=max(1,int(r["energy_cost"])), prize=int(r["prize_value"]),
                type=r["type1"], weak=str(r["Weakness"]),
                syn=G.nodes[n]["wdeg"]/cmax, dpe=float(r["dpe"]) if pd.notna(r["dpe"]) else 0.0)
profiles=[profile(r) for _,r in atkcore.iterrows()]
names=[p["name"] for p in profiles]

# round-robin Monte Carlo
NS=50
wins=np.zeros(len(profiles)); games=np.zeros(len(profiles)); duel_log=None
for i,j in itertools.combinations(range(len(profiles)),2):
    for _ in range(NS):
        w=duel(profiles[i],profiles[j],rng); games[i]+=1; games[j]+=1
        if w=="A": wins[i]+=1
        elif w=="B": wins[j]+=1
winrate=wins/np.maximum(games,1)
sim=pd.DataFrame({"deck":names,"winrate":winrate,
                  "dpe":[p["dpe"] for p in profiles],
                  "centrality":[p["syn"] for p in profiles],
                  "prize":[p["prize"] for p in profiles]}).sort_values("winrate",ascending=False)

# %% [notebook cell 22]
# ===== §6 · Interactive Decision Duel — you decide, the Agent advises, the board scores both =====
# Offline-first (no CDN): authentic-look PTCG cards rendered in HTML/CSS, faithful rule core,
# and an end-of-game Decision Scorecard that grades every player choice against the agent's optimal line.
import json as _json, re as _re
from string import Template as _Tpl
from IPython.display import HTML as _HTML, display as _display

# ---- palette (reuse notebook tokens if present) ----
_g = globals()
INK   = _g.get("INK","#0b1220");  PAPER = _g.get("PAPER","#0e1726")
FG    = _g.get("FG","#e8eef9");   MUTE  = _g.get("MUTE","#8aa0c0")
TEAL  = _g.get("TEAL","#2fe6c8"); CYAN  = _g.get("CYAN","#36c5ff")
AMBER = _g.get("AMBER","#ffb454");PINK  = _g.get("PINK","#ff6b9d")
VIOLET= _g.get("VIOLET","#a78bfa");LIME = _g.get("LIME","#9ad34b")

# ---- authentic PTCG energy-type identity (code -> name, color, glyph) ----
TYPE = {
 "G":("Grass","#41b86a","🌿"),"R":("Fire","#ff6a3d","🔥"),"W":("Water","#37a9e6","💧"),
 "L":("Lightning","#f6c945","⚡"),"P":("Psychic","#b562c6","🌀"),"F":("Fighting","#c87a3e","✊"),
 "D":("Darkness","#5a6175","🌑"),"M":("Metal","#9aa7b4","⚙"),"N":("Dragon","#c9a227","🐉"),
 "Y":("Fairy","#f072b6","✦"),"C":("Colorless","#d6cfc2","◇"),"竜":("Dragon","#c9a227","🐉"),
}
def _tcode(t):
    if t is None: return "C"
    t=str(t)
    if t in TYPE: return t
    m=_re.findall(r"\{([^}]+)\}",t)
    return m[0] if m and m[0] in TYPE else (t[:1] if t[:1] in TYPE else "C")

def _cost_list(c):
    if c is None or (isinstance(c,float)): return []
    c=str(c); out=_re.findall(r"\{([^}]+)\}",c); out=[x for x in out if x in TYPE]
    out += ["C"]*c.count("●")
    return out
def _dmg(d):
    if d is None: return 0
    m=_re.findall(r"\d+",str(d)); return int(m[0]) if m else 0

# ---- assemble playable roster from the multi-row source (each Card ID may hold up to 3 moves) ----
_src = raw if "raw" in _g else cards   # notebook provides `raw`; fall back to `cards`
_STAGE = "Stage (Pokémon)/Type (Energy and Trainer)"
_df = _src.copy(); _df.columns=_df.columns.str.strip()
_pk = _df[_df[_STAGE].astype(str).str.contains("Pokémon",na=False)].copy()

def _build_card(rows):
    r0 = rows.iloc[0]
    moves=[]
    for _,m in rows.iterrows():
        if isinstance(m.get("Move Name"),str) and str(m.get("Move Name")).strip():
            dm=_dmg(m.get("Damage")); cl=_cost_list(m.get("Cost"))
            if dm<=0: continue                       # engine models single-target damage
            txt=str(m.get("Effect Explanation")) if isinstance(m.get("Effect Explanation"),str) else ""
            moves.append(dict(name=str(m["Move Name"])[:24], cost=cl or ["C"], dmg=dm, text=txt[:90]))
    if not moves: return None
    try: hp=int(float(r0["HP"]))
    except Exception: return None
    rule=str(r0.get("Rule") or "")
    ex = bool(_re.search(r"ex|Mega|ACE",rule,_re.I))
    try: rt=int(float(r0.get("Retreat"))) if str(r0.get("Retreat"))!="nan" else 1
    except Exception: rt=1
    return dict(name=str(r0["Card Name"])[:22], type=_tcode(r0.get("Type")),
                hp=hp, prize=2 if ex else 1, ex=ex,
                img_path=(str(r0.get("image_path")) if isinstance(r0.get("image_path"),str) else None),
                weak=_tcode(r0.get("Weakness")) if isinstance(r0.get("Weakness"),str) else None,
                resist=_tcode(r0.get("Resistance (Type)")) if isinstance(r0.get("Resistance (Type)"),str) else None,
                retreat=max(0,min(rt,4)), moves=moves[:3])

_cards=[]
for _cid,_rows in _pk.groupby("Card ID"):
    c=_build_card(_rows)
    if c and 60<=c["hp"]<=340 and any(mv["dmg"]>0 for mv in c["moves"]): _cards.append(c)

# curate a vivid, type-diverse, prize-balanced roster
import random as _random
_random.seed(7)
def _peak(c): return max(m["dmg"] for m in c["moves"])
_ex   = sorted([c for c in _cards if c["ex"]  and c["weak"]], key=lambda x:(-_peak(x),-x["hp"]))
_base = sorted([c for c in _cards if not c["ex"] and c["weak"]], key=lambda x:(-_peak(x),-x["hp"]))
def _spread(lst, per_type, cap):
    seen={}; out=[]
    for c in lst:
        if seen.get(c["type"],0)<per_type: out.append(c); seen[c["type"]]=seen.get(c["type"],0)+1
        if len(out)>=cap: break
    return out
_ROSTER = _spread(_base,2,9) + _spread(_ex,1,7)      # ~9 one-prize + ~7 two-prize, type-diverse
if len(_ROSTER)<8:
    _ROSTER=[c for c in _cards if c["weak"]][:16]
_random.shuffle(_ROSTER); _ROSTER=_ROSTER[:16]

# ---- embed real card art as compressed Base64 data-URIs (offline-first; survives Kaggle iframe) ----
import os as _os, glob as _glob, io as _io, base64 as _b64
try:
    from PIL import Image as _PILImage; _HAVE_PIL=True
except Exception:
    _HAVE_PIL=False

def _img_index_build():
    idx={}
    for _root in ["/kaggle/input","/content","/mnt/project","."]:
        if not _os.path.isdir(_root): continue
        for _ext in ("jpg","jpeg","png","webp"):
            for _p in _glob.glob(_root+"/**/*."+_ext, recursive=True):
                idx.setdefault(_os.path.basename(_p), _p)
    return idx
_IMG_INDEX = _img_index_build() if _HAVE_PIL else {}

def _encode_card_img(path, w=180, q=72):
    im=_PILImage.open(path).convert("RGB")
    if im.width>w:
        im=im.resize((w, max(1,int(im.height*(w/im.width)))), _PILImage.LANCZOS)
    buf=_io.BytesIO(); im.save(buf, format="JPEG", quality=q, optimize=True)
    return "data:image/jpeg;base64,"+_b64.b64encode(buf.getvalue()).decode("ascii")

_embedded=0
for _c in _ROSTER:
    _c["img"]=None
    _bn=_os.path.basename(_c.get("img_path") or "") if _c.get("img_path") else ""
    _fp=_IMG_INDEX.get(_bn)
    if _fp:
        try: _c["img"]=_encode_card_img(_fp); _embedded+=1
        except Exception: _c["img"]=None
    _c.pop("img_path", None)

_PAL=dict(INK=INK,PAPER=PAPER,FG=FG,MUTE=MUTE,TEAL=TEAL,CYAN=CYAN,AMBER=AMBER,PINK=PINK,VIOLET=VIOLET,LIME=LIME)

_TPL = _Tpl(r"""
<div id="dd_root" style="font-family:ui-sans-serif,system-ui,'Segoe UI',Roboto,Arial;background:
  radial-gradient(1200px 500px at 50% -10%, #16243c 0%, $INK 60%);border:1px solid #24314a;
  border-radius:16px;padding:14px 16px 18px;color:$FG;max-width:980px;position:relative;overflow:hidden">

  <div style="display:flex;justify-content:space-between;align-items:center;gap:10px;flex-wrap:wrap">
    <div style="font-size:17px;font-weight:800;letter-spacing:.2px">⚔️ Decision Duel
      <span style="color:$MUTE;font-weight:500;font-size:12px"> · you decide · the agent advises · the board grades both</span></div>
    <div style="display:flex;gap:8px;align-items:center">
      <label style="font-size:11px;color:$MUTE;cursor:pointer;user-select:none">
        <input type="checkbox" id="dd_hint" checked style="vertical-align:middle"> show agent advice</label>
      <button id="dd_new" style="background:$TEAL;color:$INK;border:0;border-radius:9px;padding:7px 13px;
        font-weight:700;font-size:12px;cursor:pointer">New duel</button>
    </div>
  </div>

  <!-- opponent zone -->
  <div id="dd_opp_wrap" style="margin-top:12px"></div>

  <!-- action dock -->
  <div id="dd_dock" style="margin:12px 0;padding:11px 12px;background:#0a1322;border:1px solid #1f2c45;
    border-radius:12px;min-height:58px">
    <div id="dd_prompt" style="font-size:12px;color:$MUTE;margin-bottom:8px"></div>
    <div id="dd_actions" style="display:flex;gap:9px;flex-wrap:wrap"></div>
  </div>

  <!-- player zone -->
  <div id="dd_you_wrap"></div>

  <!-- log -->
  <div style="margin-top:11px;display:flex;gap:12px;flex-wrap:wrap">
    <div style="flex:1;min-width:240px">
      <div style="font-size:11px;color:$MUTE;text-transform:uppercase;letter-spacing:1px;margin-bottom:5px">Turn log</div>
      <div id="dd_log" style="font-size:12px;line-height:1.55;max-height:150px;overflow:auto;color:#c4d2ea"></div>
    </div>
    <div style="width:188px;flex:none">
      <div style="font-size:11px;color:$MUTE;text-transform:uppercase;letter-spacing:1px;margin-bottom:5px">Your decision quality</div>
      <div id="dd_meter"></div>
    </div>
  </div>

  <div id="dd_over"></div>
</div>

<script>
(function(){
 var ROSTER=$ROSTER, TYPE=$TYPE, PAL=$PAL;
 var FG=PAL.FG,MUTE=PAL.MUTE,INK=PAL.INK,TEAL=PAL.TEAL,CYAN=PAL.CYAN,AMBER=PAL.AMBER,
     PINK=PAL.PINK,VIOLET=PAL.VIOLET,LIME=PAL.LIME;
 var root=document.getElementById("dd_root");
 function el(id){return document.getElementById(id);}
 function tcol(t){return (TYPE[t]||TYPE.C)[1];}
 function tname(t){return (TYPE[t]||TYPE.C)[0];}
 function tglyph(t){return (TYPE[t]||TYPE.C)[2];}
 function clone(o){return JSON.parse(JSON.stringify(o));}
 function rint(n){return Math.floor(Math.random()*n);}

 // ---------- rules engine ----------
 function effDamage(att, mv, def){
   var d=mv.dmg;
   if(d<=0) return 0;
   if(def.weak===att.type) d*=2;
   if(def.resist===att.type) d=Math.max(0,d-30);
   return d;
 }
 function affordable(p, mv){            // energy is a multiset of color codes
   var pool=p.energy.slice(), need=mv.cost.slice(), specific=need.filter(function(c){return c!=="C";});
   for(var i=0;i<specific.length;i++){var k=pool.indexOf(specific[i]); if(k<0) return false; pool.splice(k,1);}
   return pool.length >= need.length-specific.length;   // remaining (colorless) covered by anything
 }
 function neededColor(p){               // pick an energy color that best advances p's cheapest attack
   var act=p.active, want={};
   act.moves.forEach(function(mv){ mv.cost.forEach(function(c){ if(c!=="C") want[c]=(want[c]||0)+1; }); });
   var have={}; p.energy.forEach(function(c){have[c]=(have[c]||0)+1;});
   var best=act.type, gap=-1;
   for(var c in want){ var g=want[c]-(have[c]||0); if(g>gap){gap=g;best=c;} }
   return best;
 }

 // ---------- agent: score every legal action, return ranked list ----------
 function legalActions(side, foe){
   var p=side, A=[];
   p.active.moves.forEach(function(mv,i){
     if(affordable(p,mv)) A.push({kind:"attack",mv:mv,mi:i,label:mv.name});
   });
   p.bench.forEach(function(b,bi){
     if(p.energy.length>=p.active.retreat)
       A.push({kind:"retreat",bi:bi,label:"Retreat → "+b.name});
   });
   A.push({kind:"pass",label:"Build (pass)"});
   return A;
 }
 function evaluate(act, p, foe){
   if(act.kind==="attack"){
     var d=effDamage(p.active,act.mv,foe.active);
     var ev=d;
     if(d>=foe.active.hp){ ev += 120 + foe.active.prize*90; }       // KO, weighted by prizes taken
     else { ev += (d/Math.max(1,foe.active.hp))*22; }
     if(foe.active.weak===p.active.type) ev+=14;                    // exploiting weakness is good policy
     return ev;
   }
   if(act.kind==="retreat"){
     var cur=bestDmg(p.active,foe.active), alt=bestDmg(p.bench[act.bi],foe.active);
     var threatened = foe.active.hp>0 && bestDmg(foe.active,p.active)>=p.active.hp;   // will likely be KO'd
     return (alt-cur)*0.7 + (threatened?28:-12) - p.active.retreat*3;
   }
   return 2; // pass: only attractive when nothing lands
 }
 function bestDmg(att, def){
   var best=0; att.moves.forEach(function(mv){var d=effDamage(att,mv,def); if(d>best)best=d;}); return best;
 }
 function rankActions(p, foe){
   var acts=legalActions(p,foe).map(function(a){a.ev=evaluate(a,p,foe);return a;});
   acts.sort(function(a,b){return b.ev-a.ev;});
   return acts;
 }

 // ---------- card rendering (authentic PTCG look) ----------
 function energyRow(list){
   var counts={}; list.forEach(function(c){counts[c]=(counts[c]||0)+1;});
   var h=""; for(var c in counts){ for(var i=0;i<counts[c];i++){
     h+='<span title="'+tname(c)+'" style="display:inline-flex;align-items:center;justify-content:center;'
       +'width:16px;height:16px;border-radius:50%;font-size:9px;margin-right:2px;'
       +'background:'+tcol(c)+';color:#10131c;border:1px solid rgba(255,255,255,.35)">'+tglyph(c)+'</span>';
   }} return h||'<span style="color:'+MUTE+';font-size:11px">no energy</span>';
 }
 function costPips(cost){
   return cost.map(function(c){return '<span style="display:inline-flex;align-items:center;justify-content:center;'
     +'width:15px;height:15px;border-radius:50%;font-size:8px;background:'+tcol(c)+';color:#10131c;'
     +'border:1px solid rgba(255,255,255,.3)">'+tglyph(c)+'</span>';}).join("");
 }
 function cardHTML(p, who, attackable){
   var c=p.active, col=tcol(c.type), hpPct=Math.max(0,Math.round(c.hp/c.maxhp*100));
   var moves=c.moves.map(function(mv,i){
     var aff = who==="you" && attackable && affordable(p,mv);
     var dd = effDamage(c,mv,(who==="you"?STATE.opp:STATE.you).active);
     return '<div style="display:flex;align-items:center;gap:8px;padding:5px 7px;border-radius:8px;'
       +'margin-top:5px;background:rgba(255,255,255,.03);'+(aff?'outline:1px solid '+col+';':'opacity:.62;')+'">'
       +'<span style="display:flex;gap:2px;min-width:46px">'+costPips(mv.cost)+'</span>'
       +'<b style="font-size:12.5px;flex:1">'+mv.name+'</b>'
       +'<span style="font-weight:800;font-size:14px;color:'+col+'">'+(mv.dmg>0?mv.dmg:'—')+'</span>'
       +(dd!==mv.dmg&&dd>0?'<span style="font-size:10px;color:'+AMBER+'">→'+dd+'</span>':'')+'</div>';
   }).join("");
   var benchHtml = p.bench.map(function(b){return '<span style="display:inline-flex;align-items:center;gap:4px;'
     +'font-size:10px;color:'+MUTE+';border:1px solid #243049;border-radius:7px;padding:2px 6px;margin-right:5px">'
     +'<span style="width:8px;height:8px;border-radius:50%;background:'+tcol(b.type)+'"></span>'+b.name+' '+b.hp+'</span>';}).join("");
   return ''
   +'<div style="display:flex;gap:13px;align-items:stretch">'
   +'  <div class="dd_card" style="flex:none;width:208px;border-radius:14px;padding:9px 10px;'
   +'    background:linear-gradient(160deg,'+col+'33,#0c1626 55%);border:2px solid '+col+';box-shadow:0 6px 22px '+col+'22">'
   +'    <div style="display:flex;justify-content:space-between;align-items:center">'
   +'      <b style="font-size:14px;letter-spacing:.2px">'+c.name+(c.ex?' <span style="color:'+col+'">ex</span>':'')+'</b>'
   +'      <span style="font-weight:800;font-size:13px"><span style="font-size:9px;color:'+MUTE+'">HP</span> '+c.hp+'</span>'
   +'    </div>'
   +'    <div style="height:78px;margin:7px 0;border-radius:9px;overflow:hidden;display:flex;align-items:center;'
   +'      justify-content:center;background:radial-gradient(circle at 50% 35%, '+col+'55, #0a1322);font-size:38px">'
   +     (c.img?'<img src="'+c.img+'" alt="" style="width:100%;height:100%;object-fit:cover">':tglyph(c.type))
   +'    </div>'
   +'    <div style="height:6px;border-radius:4px;background:#10131c;overflow:hidden">'
   +'      <div style="height:6px;width:'+hpPct+'%;background:'+(hpPct>50?LIME:hpPct>25?AMBER:PINK)+';transition:width .4s"></div></div>'
   +'    <div style="display:flex;justify-content:space-between;margin-top:6px;font-size:10px;color:'+MUTE+'">'
   +'      <span>'+tname(c.type)+'</span>'
   +'      <span>'+(c.weak?('weak '+tglyph(c.weak)):'')+(c.resist?(' · res '+tglyph(c.resist)):'')+' · ↩'+c.retreat+'</span></div>'
   +'    <div style="margin-top:6px">'+energyRow(p.energy)+'</div>'
   +'  </div>'
   +'  <div style="flex:1">'
   +'    <div style="font-size:11px;color:'+MUTE+';text-transform:uppercase;letter-spacing:1px">'
   +       (who==="you"?'Your active':'Opponent active')+' · prizes left '
   +'      <b style="color:'+FG+'">'+p.prizes+'</b> · deck '+p.deck+'</div>'
   +'    '+moves
   +'    <div style="margin-top:7px">'+(benchHtml||'<span style="font-size:10px;color:'+MUTE+'">bench empty</span>')+'</div>'
   +'  </div>'
   +'</div>';
 }

 // ---------- state ----------
 var STATE=null, DECISIONS=[];
 function freshSide(team){
   team=team.map(function(c){c=clone(c);c.maxhp=c.hp;return c;});
   return {active:team[0], bench:team.slice(1), energy:[], prizes:6, deck:18};
 }
 function dealTeam(){
   var pool=ROSTER.slice(); var t=[];
   for(var i=0;i<3 && pool.length;i++){ t.push(pool.splice(rint(pool.length),1)[0]); }
   return t;
 }
 function newDuel(){
   STATE={you:freshSide(dealTeam()), opp:freshSide(dealTeam()), turn:"you", n:0, over:false};
   DECISIONS=[]; el("dd_log").innerHTML=""; el("dd_over").innerHTML="";
   log("Duel start — "+STATE.you.active.name+" vs "+STATE.opp.active.name+". You move first.");
   render();
 }
 function log(s,col){ var d=el("dd_log"); d.innerHTML='<div style="color:'+(col||"#c4d2ea")+'">'+s+'</div>'+d.innerHTML; }

 function attach(side){ var c=neededColor(side); side.energy.push(c); }
 function applyAttack(side, foe, act){
   var d=effDamage(side.active, act.mv, foe.active);
   foe.active.hp-=d;
   var ko=foe.active.hp<=0, msg=side===STATE.you?"You":"Opponent";
   var line=msg+" used "+act.mv.name+" — "+d+" dmg"+(foe.active.weak===side.active.type?" (weakness ×2!)":"");
   if(ko){
     side.prizes-=foe.active.prize;
     line+=" · KO! took "+foe.active.prize+" prize"+(foe.active.prize>1?"s":"");
     if(foe.bench.length){ foe.active=foe.bench.shift(); foe.energy=foe.energy.slice(0,Math.max(0,foe.energy.length-2));
       line+=" · "+foe.active.name+" promoted"; }
     else { foe.active.hp=0; }
   }
   log(line, ko?AMBER:FG);
 }
 function applyRetreat(side, act){
   side.energy=side.energy.slice(0, Math.max(0, side.energy.length-side.active.retreat));
   var old=side.active; side.active=side.bench[act.bi]; side.bench[act.bi]=old;
   log((side===STATE.you?"You":"Opponent")+" retreated to "+side.active.name, MUTE);
 }
 function sideDead(s){ return s.active.hp<=0 && s.bench.length===0; }
 function checkEnd(){
   if(STATE.you.prizes<=0){ return finish("win","You took all 6 prizes."); }
   if(STATE.opp.prizes<=0){ return finish("lose","Opponent took all 6 prizes."); }
   if(sideDead(STATE.opp)){ return finish("win","Opponent has no Pokémon left."); }
   if(sideDead(STATE.you)){ return finish("lose","You have no Pokémon left."); }
   if(STATE.you.deck<=0){ return finish("lose","You decked out."); }
   if(STATE.opp.deck<=0){ return finish("win","Opponent decked out."); }
   if(STATE.n>=44){ return finish(STATE.you.prizes<STATE.opp.prizes?"win":STATE.you.prizes>STATE.opp.prizes?"lose":"draw","Turn cap — fewest prizes remaining wins."); }
   return false;
 }

 // ---------- turn flow ----------
 function doAction(side, foe, act){
   if(act.kind==="attack") applyAttack(side,foe,act);
   else if(act.kind==="retreat") applyRetreat(side,act);
   else log((side===STATE.you?"You":"Opponent")+" built up (passed).", MUTE);
 }
 function startTurn(side){ side.deck-=1; if(side.deck>=0) attach(side); }

 function playerChoose(act){
   if(STATE.over) return;
   // grade against agent BEFORE applying
   var ranked=rankActions(STATE.you,STATE.opp), best=ranked[0];
   var picked=ranked.find(function(a){return a.label===act.label;})||act;
   var gap=best.ev-picked.ev, grade= gap<1?"match":gap<40?"sub":"blunder";
   DECISIONS.push({grade:grade, you:picked.label, best:best.label, gap:gap, turn:STATE.n});
   if(grade!=="match")
     log("↳ agent preferred: <b style='color:"+CYAN+"'>"+best.label+"</b>"+(grade==="blunder"?" (your line was a blunder)":" (slightly better)"),
         grade==="blunder"?PINK:MUTE);
   doAction(STATE.you, STATE.opp, picked);
   updateMeter();
   if(checkEnd()){render();return;}
   // opponent turn (agent plays optimally)
   STATE.turn="opp"; STATE.n++; startTurn(STATE.opp);
   if(checkEnd()){render();return;}
   var oppBest=rankActions(STATE.opp,STATE.you)[0];
   doAction(STATE.opp, STATE.you, oppBest);
   if(checkEnd()){render();return;}
   STATE.turn="you"; STATE.n++; startTurn(STATE.you);
   if(checkEnd()){render();return;}
   render();
 }

 // ---------- meters & end ----------
 function updateMeter(){
   var m=DECISIONS.filter(function(d){return d.grade==="match";}).length;
   var s=DECISIONS.filter(function(d){return d.grade==="sub";}).length;
   var b=DECISIONS.filter(function(d){return d.grade==="blunder";}).length;
   var n=DECISIONS.length||1, q=Math.round(m/n*100);
   el("dd_meter").innerHTML=''
     +'<div style="font-size:30px;font-weight:800;color:'+(q>=70?LIME:q>=45?AMBER:PINK)+'">'+q+'<span style="font-size:14px;color:'+MUTE+'">%</span></div>'
     +'<div style="height:7px;border-radius:5px;background:#10131c;overflow:hidden;margin:4px 0 7px">'
     +'<div style="height:7px;width:'+q+'%;background:'+(q>=70?LIME:q>=45?AMBER:PINK)+'"></div></div>'
     +'<div style="font-size:11px;color:'+MUTE+'">'
     +'<span style="color:'+LIME+'">●</span> '+m+' optimal · '
     +'<span style="color:'+AMBER+'">●</span> '+s+' minor · '
     +'<span style="color:'+PINK+'">●</span> '+b+' blunder</div>';
 }
 function finish(outcome, why){
   STATE.over=true;
   var m=DECISIONS.filter(function(d){return d.grade==="match";}).length, n=DECISIONS.length||1;
   var q=Math.round(m/n*100);
   var head = outcome==="win"?{t:"VICTORY",c:LIME}:outcome==="lose"?{t:"DEFEAT",c:PINK}:{t:"DRAW",c:AMBER};
   var verdict = q>=75?"You read the board like the agent — elite decision discipline."
              : q>=50?"Solid lines, but the agent found sharper plays you missed."
              : "The agent would have played this very differently — study the blunders below.";
   var bl=DECISIONS.filter(function(d){return d.grade==="blunder";})
            .map(function(d){return '<div style="font-size:11px;color:'+MUTE+'">turn '+d.turn+': you chose <b style="color:'+FG+'">'+d.you+'</b> · agent: <b style="color:'+CYAN+'">'+d.best+'</b></div>';})
            .slice(0,5).join("") || '<div style="font-size:11px;color:'+LIME+'">No blunders — clean line.</div>';
   el("dd_over").innerHTML=''
   +'<div style="margin-top:13px;padding:15px 16px;border-radius:13px;background:#0a1322;border:1px solid '+head.c+'55">'
   +'  <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:8px">'
   +'    <div style="font-size:24px;font-weight:900;letter-spacing:1px;color:'+head.c+'">'+head.t+'</div>'
   +'    <div style="font-size:12px;color:'+MUTE+'">'+why+'</div></div>'
   +'  <div style="display:flex;gap:22px;margin-top:12px;flex-wrap:wrap">'
   +'    <div><div style="font-size:11px;color:'+MUTE+';text-transform:uppercase;letter-spacing:1px">Your decision quality</div>'
   +'      <div style="font-size:34px;font-weight:800;color:'+(q>=70?LIME:q>=45?AMBER:PINK)+'">'+q+'%</div></div>'
   +'    <div><div style="font-size:11px;color:'+MUTE+';text-transform:uppercase;letter-spacing:1px">Agent baseline</div>'
   +'      <div style="font-size:34px;font-weight:800;color:'+CYAN+'">100%</div>'
   +'      <div style="font-size:10px;color:'+MUTE+'">optimal-policy reference</div></div>'
   +'    <div style="flex:1;min-width:200px"><div style="font-size:11px;color:'+MUTE+';text-transform:uppercase;letter-spacing:1px;margin-bottom:4px">Where you diverged</div>'+bl+'</div>'
   +'  </div>'
   +'  <div style="margin-top:11px;font-size:12.5px;color:'+FG+';font-style:italic">'+verdict+'</div>'
   +'</div>';
   render();
 }

 // ---------- main render ----------
 function render(){
   el("dd_opp_wrap").innerHTML=cardHTML(STATE.opp,"opp",false);
   el("dd_you_wrap").innerHTML=cardHTML(STATE.you,"you",!STATE.over);
   var dock=el("dd_actions"), prompt=el("dd_prompt"); dock.innerHTML="";
   if(STATE.over){ prompt.textContent="Duel complete — press New duel to play again."; updateMeter(); return; }
   var ranked=rankActions(STATE.you,STATE.opp), best=ranked[0], hint=el("dd_hint").checked;
   prompt.innerHTML='Your move (turn '+STATE.n+'). Pick an action — '
     +(hint?'the <span style="color:'+CYAN+'">glowing</span> one is the agent\u2019s pick.':'agent advice hidden.');
   ranked.forEach(function(a){
     var isBest=a.label===best.label, rec=hint&&isBest;
     var b=document.createElement("button");
     b.innerHTML=a.label+(rec?' <span style="font-size:10px">🤖</span>':"");
     b.style.cssText="border:0;border-radius:9px;padding:8px 13px;font-size:12.5px;font-weight:700;cursor:pointer;"
       +(rec?("background:"+CYAN+";color:"+INK+";box-shadow:0 0 0 2px "+CYAN+"66, 0 0 16px "+CYAN+"55;")
            :("background:#16203400;color:"+FG+";border:1px solid #2a3a56;"));
     b.onmouseenter=function(){ if(!rec){b.style.borderColor=TEAL;} };
     b.onmouseleave=function(){ if(!rec){b.style.borderColor="#2a3a56";} };
     b.onclick=function(){ playerChoose(a); };
     dock.appendChild(b);
   });
   updateMeter();
 }

 el("dd_new").onclick=newDuel;
 el("dd_hint").onchange=render;
 newDuel();
})();
</script>
""")

_html=_TPL.substitute(
    ROSTER=_json.dumps(_ROSTER), TYPE=_json.dumps(TYPE), PAL=_json.dumps(_PAL),
    INK=INK, FG=FG, MUTE=MUTE, TEAL=TEAL)
_display(_HTML(_html))
print("Decision Duel ready · roster:", len(_ROSTER), "Pokémon ·",
      _embedded, "card images embedded as Base64" if _embedded else "(no images found — type-glyph fallback)",
      "· rules: weakness×2, resistance −30, retreat, bench promote, 6 prizes (ex=2), deck-out")
if _HAVE_PIL and _embedded==0:
    print("  ↳ tip: attach the 'card-images-v1' dataset (Add Input) and Run All to embed real card art.")
elif not _HAVE_PIL:
    print("  ↳ tip: install Pillow (pip install pillow) to embed real card art; using glyph fallback for now.")

# %% [notebook cell 24]
def pearson(x,y):
    x,y=np.asarray(x,float),np.asarray(y,float); m=np.isfinite(x)&np.isfinite(y)
    return np.corrcoef(x[m],y[m])[0,1] if m.sum()>2 else np.nan
def partial(x,y,z):  # corr(x,y | z)
    rxy,rxz,ryz=pearson(x,y),pearson(x,z),pearson(y,z)
    d=np.sqrt((1-rxz**2)*(1-ryz**2))
    return (rxy-rxz*ryz)/d if d>1e-9 else np.nan
H_stat  = pearson(sim["dpe"], sim["winrate"])
H_graph = pearson(sim["centrality"], sim["winrate"])
H_graph_partial = partial(sim["centrality"], sim["winrate"], sim["dpe"])
if abs(H_graph_partial)<0.15:
    verdict="H_graph NOT SUPPORTED — centrality collapses once DPE is controlled"
elif H_graph_partial<0:
    verdict=("H_graph SUPPORTED (reversed sign): centrality carries\n"
             "independent NEGATIVE signal — hub cards are ENABLERS,\n"
             "not finishers. Complementary to DPE, not redundant.")
else:
    verdict="H_graph SUPPORTED — centrality adds positive signal beyond DPE"

fig,ax=plt.subplots(1,3,figsize=(15,4.4))
# 1 DPE vs winrate
ax[0].scatter(sim["dpe"],sim["winrate"],s=60,color=AMBER,edgecolor=INK,zorder=3)
ax[0].set_title(f"H_stat · DPE → winrate\nr = {H_stat:+.3f}",loc="left")
ax[0].set_xlabel("damage per energy"); ax[0].set_ylabel("win-rate")
# 2 centrality vs winrate
ax[1].scatter(sim["centrality"],sim["winrate"],s=60,color=TEAL,edgecolor=INK,zorder=3)
ax[1].set_title(f"H_graph · centrality → winrate\nr = {H_graph:+.3f}  ·  partial r|DPE = {H_graph_partial:+.3f}",loc="left")
ax[1].set_xlabel("graph centrality (norm.)")
# 3 verdict panel
ax[2].axis("off")
col = (PINK if "NOT SUPPORTED" in verdict else (AMBER if "reversed" in verdict else LIME))
ax[2].text(0.0,0.92,"FALSIFICATION VERDICT",color=MUTE,fontsize=11,fontweight="bold")
ax[2].text(0.0,0.74,verdict,color=col,fontsize=12.5,fontweight="bold",wrap=True,va="top")
for k,(lab,val) in enumerate({"H_stat  r":H_stat,"H_graph r":H_graph,
                              "partial r | DPE":H_graph_partial}.items()):
    ax[2].text(0.0,0.5-0.13*k,f"{lab:>16s} = {val:+.3f}",color=FG,fontsize=11,family="monospace")
ax[2].text(0.0,0.05,"Honest report: the claim must survive controlling for raw stats.",
           color=MUTE,fontsize=8.5,style="italic")
for a in ax[:2]: a.grid(alpha=.15); a.spines[["top","right"]].set_visible(False)
plt.tight_layout(); plt.show()
