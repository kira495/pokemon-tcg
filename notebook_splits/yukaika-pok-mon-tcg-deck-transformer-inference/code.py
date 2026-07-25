# Extracted from yukaika__pok-mon-tcg-deck-transformer-inference.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# =========================
# 0. Config
# =========================
import os, re, json, math, random, shutil, unicodedata, zipfile
from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("DEVICE:", DEVICE)

# Display language for inference tables.
# "JP"なら日本語名優先、"EN"なら英語名優先。
CARD_DISPLAY_LANG = "JP"
SHOW_BILINGUAL_NAMES = True

# Basic Energy handling for suggestions.
# None = official rule style: basic energy can be unlimited.
# 5 or 6 = hard cap per basic-energy name during suggestion/completion.
# Soft cap only affects rule_score/rerank; it does not hide candidates.
MAX_BASIC_ENERGY_PER_TYPE = None
SOFT_MAX_BASIC_ENERGY_PER_TYPE = 5

# =========================
# Artifact loading
# =========================
# 学習notebookが保存した deck_transformer_artifacts/ を読む。
# Kaggleなら、学習notebookの output を Dataset 化して、この推論notebookの input に追加するのが一番安定です。
#
# この版では、次の形を自動で拾います。
#   /kaggle/input/<dataset>/deck_transformer_artifacts/config.json
#   /kaggle/input/<dataset>/<folder>/deck_transformer_artifacts/config.json
#   /kaggle/input/<dataset>/deck_transformer_artifacts.zip
#   /kaggle/input/<dataset>/<folder>/deck_transformer_artifacts.zip
#
# Colabなどで毎回input追加が面倒な場合は、下の設定で kagglehub からartifact datasetを取得できます。
# 例: ARTIFACT_DATASET_SLUG = "your-kaggle-username/deck-transformer-artifacts"
ENABLE_KAGGLEHUB_ARTIFACT_DOWNLOAD = False
ARTIFACT_DATASET_SLUG = ""  # 例: "yuuka17forever/deck-transformer-artifacts"

# 直接パスを知っている場合はここに入れる。空なら自動探索。
# 例:
# ARTIFACT_DIR_OVERRIDE = "/kaggle/input/deck-learning/deck_transformer_artifacts"
# ARTIFACT_DIR_OVERRIDE = "/kaggle/input/deck-learning/deck_learning/deck_transformer_artifacts"
ARTIFACT_DIR_OVERRIDE = ""

# zipだけinputに入っている場合は、/kaggle/working に展開して読む。
EXTRACT_ARTIFACT_ZIP = True
ARTIFACT_EXTRACT_ROOT = Path("/kaggle/working/extracted_deck_transformer_artifacts")

SEARCH_ROOTS = [
    Path("/kaggle/input"),
    Path("/kaggle/working"),
    Path("/content"),
    Path("/content/drive/MyDrive"),
    Path("."),
]

REQUIRED_ARTIFACT_FILES = [
    "config.json",
    "next_card_model.pt",
    "card_features.npy",
]

def is_artifact_dir(p: Path) -> bool:
    p = Path(p)
    return p.is_dir() and all((p / name).exists() for name in REQUIRED_ARTIFACT_FILES)


def find_artifact_dirs_under(root: Path, max_hits=50):
    """root配下からartifact directory候補を探す。"""
    root = Path(root)
    hits = []
    if not root.exists():
        return hits

    # よくある名前を先に浅く探索
    common = []
    try:
        common += list(root.glob("deck_transformer_artifacts"))
        common += list(root.glob("*/deck_transformer_artifacts"))
        common += list(root.glob("*/*/deck_transformer_artifacts"))
    except Exception:
        pass
    for p in common:
        if is_artifact_dir(p):
            hits.append(p)

    # config.jsonから探索
    try:
        for cfg in root.rglob("config.json"):
            parent = cfg.parent
            if is_artifact_dir(parent):
                hits.append(parent)
                if len(hits) >= max_hits:
                    break
    except Exception:
        pass

    # 重複除去
    out = []
    seen = set()
    for h in hits:
        key = str(h.resolve()) if h.exists() else str(h)
        if key not in seen:
            seen.add(key)
            out.append(h)
    return out


def extract_artifact_zip(zip_path: Path):
    """deck_transformer_artifacts.zipを展開し、artifact dir候補を返す。"""
    zip_path = Path(zip_path)
    if not zip_path.exists():
        return []
    ARTIFACT_EXTRACT_ROOT.mkdir(parents=True, exist_ok=True)
    dest = ARTIFACT_EXTRACT_ROOT / zip_path.stem
    if not dest.exists():
        dest.mkdir(parents=True, exist_ok=True)
        print(f"[zip] extracting: {zip_path} -> {dest}")
        with zipfile.ZipFile(zip_path, "r") as z:
            z.extractall(dest)
    else:
        print(f"[zip] already extracted: {dest}")
    return find_artifact_dirs_under(dest)


def find_artifact_zips_under(root: Path, max_hits=20):
    root = Path(root)
    if not root.exists():
        return []
    zips = []
    try:
        # まず名前ぴったり
        zips += list(root.glob("deck_transformer_artifacts.zip"))
        zips += list(root.glob("*/deck_transformer_artifacts.zip"))
        zips += list(root.glob("*/*/deck_transformer_artifacts.zip"))
        # 念のため再帰
        zips += [p for p in root.rglob("*.zip") if "deck_transformer_artifacts" in p.name]
    except Exception:
        pass
    out, seen = [], set()
    for z in zips:
        if not z.is_file():
            continue
        key = str(z.resolve()) if z.exists() else str(z)
        if key not in seen:
            seen.add(key)
            out.append(z)
        if len(out) >= max_hits:
            break
    return out


def find_artifact_dir():
    checked = []

    # 1) override
    if ARTIFACT_DIR_OVERRIDE:
        p = Path(ARTIFACT_DIR_OVERRIDE)
        checked.append(str(p))
        if is_artifact_dir(p):
            return p, checked
        if p.is_file() and p.suffix.lower() == ".zip" and EXTRACT_ARTIFACT_ZIP:
            for h in extract_artifact_zip(p):
                if is_artifact_dir(h):
                    return h, checked + [str(h)]

    # 2) common explicit paths
    explicit_candidates = [
        Path("/kaggle/input/deck-transformer-artifacts/deck_transformer_artifacts"),
        Path("/kaggle/input/deck-transformer-artifacts"),
        Path("/kaggle/input/deck-learning/deck_transformer_artifacts"),
        Path("/kaggle/input/deck-learning/deck_learning/deck_transformer_artifacts"),
        Path("/kaggle/input/deck_learning/deck_transformer_artifacts"),
        Path("/kaggle/working/deck_transformer_artifacts"),
        Path("/content/deck_transformer_artifacts"),
        Path("/content/drive/MyDrive/deck_transformer_artifacts"),
        Path("./deck_transformer_artifacts"),
    ]
    for p in explicit_candidates:
        checked.append(str(p))
        if is_artifact_dir(p):
            return p, checked

    # 3) directory search
    print("[artifact search] scanning directories...")
    for root in SEARCH_ROOTS:
        if not root.exists():
            continue
        hits = find_artifact_dirs_under(root)
        for h in hits:
            print("  [artifact dir found]", h)
            return h, checked + [str(h)]

    # 4) zip search and extract
    if EXTRACT_ARTIFACT_ZIP:
        print("[artifact search] scanning zip files...")
        for root in SEARCH_ROOTS:
            if not root.exists():
                continue
            for z in find_artifact_zips_under(root):
                checked.append(str(z))
                print("  [artifact zip found]", z)
                for h in extract_artifact_zip(z):
                    if is_artifact_dir(h):
                        return h, checked + [str(h)]

    return None, checked


ARTIFACT_DIR, checked_artifact_paths = find_artifact_dir()

# 5) kagglehub fallback
if ARTIFACT_DIR is None and ENABLE_KAGGLEHUB_ARTIFACT_DOWNLOAD:
    if not ARTIFACT_DATASET_SLUG:
        raise ValueError(
            "ENABLE_KAGGLEHUB_ARTIFACT_DOWNLOAD=True の場合、"
            "ARTIFACT_DATASET_SLUG を 'owner/dataset-slug' 形式で指定してください。"
        )
    try:
        import kagglehub
    except Exception:
        print("kagglehub が無いのでinstallします...")
        import sys, subprocess
        subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "kagglehub"])
        import kagglehub

    print("Downloading artifact dataset via kagglehub:", ARTIFACT_DATASET_SLUG)
    downloaded_path = Path(kagglehub.dataset_download(ARTIFACT_DATASET_SLUG))
    print("downloaded_path:", downloaded_path)

    hits = find_artifact_dirs_under(downloaded_path)
    if not hits and EXTRACT_ARTIFACT_ZIP:
        for z in find_artifact_zips_under(downloaded_path):
            hits += extract_artifact_zip(z)
    if hits:
        ARTIFACT_DIR = hits[0]
        checked_artifact_paths.append(str(ARTIFACT_DIR))

if ARTIFACT_DIR is None:
    print("Checked artifact paths / zips:")
    for p in checked_artifact_paths[:80]:
        print("  -", p)

    print("\nTop-level /kaggle/input contents:")
    root = Path("/kaggle/input")
    if root.exists():
        for p in sorted(root.iterdir())[:80]:
            print("  -", p)

    raise FileNotFoundError(
        "deck_transformer_artifacts が見つかりませんでした。"
        " Kaggle inputにartifact datasetを追加するか、"
        "ARTIFACT_DIR_OVERRIDEで deck_transformer_artifacts のパス、"
        "または deck_transformer_artifacts.zip のパスを指定してください。"
    )

ARTIFACT_DIR = Path(ARTIFACT_DIR)
print("ARTIFACT_DIR:", ARTIFACT_DIR)
print("artifact files:")
for p in sorted(ARTIFACT_DIR.iterdir()):
    print("  -", p.name)

# %% [notebook cell 3]
# =========================
# 1. Load config / metadata + optional JP/EN display dictionaries
# =========================
with open(ARTIFACT_DIR / "config.json", "r", encoding="utf-8") as f:
    config = json.load(f)

PAD_TOKEN = int(config["pad_token"])
NUM_TOKENS = int(config["num_tokens"])
D_MODEL = int(config["d_model"])
N_HEAD = int(config["n_head"])
N_LAYERS = int(config["n_layers"])
DROPOUT = float(config["dropout"])
MAX_PREFIX_LEN = int(config["max_prefix_len"])
EMBEDDING_MODE = config.get("embedding_mode", "hybrid")

# If user did not override, use training config.
CARD_DISPLAY_LANG = str(globals().get("CARD_DISPLAY_LANG", config.get("display_card_lang", "JP"))).upper()
SHOW_BILINGUAL_NAMES = bool(globals().get("SHOW_BILINGUAL_NAMES", config.get("show_bilingual_names", True)))

card_id_to_token = {int(k): int(v) for k, v in config["card_id_to_token"].items()}
token_to_card_id = {int(k): int(v) for k, v in config["token_to_card_id"].items()}
basic_energy_ids = set(map(int, config.get("basic_energy_ids", [])))
ace_spec_ids = set(map(int, config.get("ace_spec_ids", [])))

card_feature_tensor = torch.tensor(np.load(ARTIFACT_DIR / "card_features.npy"), dtype=torch.float32)
card_meta = pd.read_csv(ARTIFACT_DIR / "card_meta.csv") if (ARTIFACT_DIR / "card_meta.csv").exists() else pd.DataFrame()
if len(card_meta):
    card_meta["Card ID"] = card_meta["Card ID"].astype(int)

STANDARD_CARD_COLUMNS = [
    "Card ID", "Card Name", "Expansion", "Collection No.",
    "Stage (Pokémon)/Type (Energy and Trainer)", "Rule", "Category",
    "Previous stage", "HP", "Type", "Weakness", "Resistance (Type)",
    "Retreat", "Move Name", "Cost", "Damage", "Effect Explanation",
]
JP_TO_STANDARD_COLUMNS = {
    "カード ID": "Card ID",
    "カード名": "Card Name",
    "エキスパンションマーク": "Expansion",
    "コレクション番号": "Collection No.",
    "ポケモンの進化の段階/エネルギー・トレーナーズの種類": "Stage (Pokémon)/Type (Energy and Trainer)",
    "ルール": "Rule",
    "カテゴリ": "Category",
    "進化前": "Previous stage",
    "HP": "HP",
    "タイプ": "Type",
    "弱点": "Weakness",
    "抵抗力": "Resistance (Type)",
    "にげる": "Retreat",
    "ワザ名": "Move Name",
    "コスト": "Cost",
    "ダメージ": "Damage",
    "効果の説明": "Effect Explanation",
}

def find_card_data_path(lang="EN"):
    lang = str(lang).upper()
    patterns = ["EN_Card_Data.csv"] if lang == "EN" else ["JP_Card_Data.csv", "JP_Card_Data*.csv"]
    roots = [
        Path("/kaggle/input"), Path("/kaggle/working"), Path("/mnt/data"),
        Path("/content"), Path("/content/drive/MyDrive"), Path("."),
    ]
    candidates = []
    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            candidates += list(root.rglob(pat))
    candidates = [p for p in candidates if p.is_file() and ".ipynb_checkpoints" not in str(p)]
    if not candidates:
        return None
    def score(p):
        s = 0
        txt = str(p)
        if "competitions" in txt:
            s -= 20
        if p.name == ("EN_Card_Data.csv" if lang == "EN" else "JP_Card_Data.csv"):
            s -= 10
        s += len(txt) / 1000
        return s
    return sorted(candidates, key=score)[0]


def canonicalize_card_df(path, lang="EN"):
    if path is None:
        return pd.DataFrame(columns=STANDARD_CARD_COLUMNS)
    df = pd.read_csv(path)
    if str(lang).upper() == "JP":
        df = df.rename(columns=JP_TO_STANDARD_COLUMNS)
    for col in STANDARD_CARD_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    df = df[STANDARD_CARD_COLUMNS].copy()
    df["Card ID"] = pd.to_numeric(df["Card ID"], errors="coerce")
    df = df[df["Card ID"].notna()].copy()
    df["Card ID"] = df["Card ID"].astype(int)
    return df


def safe_str(x):
    if pd.isna(x):
        return ""
    return str(x).strip()

def infer_supertype_from_text(stage="", name="", category="", rule=""):
    """Repair broad card class.

    修正ポイント:
    - Pokémon Tool / ポケモンのどうぐ は Trainer。
    - Trainer's Pokémon / トレーナーのポケモン は Pokémon。
    - Energy Search Pro のように、名前に Energy が入るグッズを Energy 扱いしない。
      基本は stage/type 列と category 列を優先して判定する。
    """
    s = safe_str(stage)
    n = safe_str(name)
    c = safe_str(category)
    r = safe_str(rule)
    sl = s.lower().replace("pokémon", "pokemon").replace("é", "e")
    nl = n.lower().replace("pokémon", "pokemon").replace("é", "e")
    cl = c.lower().replace("pokémon", "pokemon").replace("é", "e")
    rl = r.lower().replace("pokémon", "pokemon").replace("é", "e")

    trainer_stage_markers = [
        "item", "supporter", "stadium", "pokemon tool", "tool",
        "グッズ", "サポート", "サポーター", "スタジアム", "ポケモンのどうぐ", "どうぐ",
    ]
    if any(m in sl for m in trainer_stage_markers):
        return "Trainer"

    if (
        "basic energy" in sl or "special energy" in sl
        or s in ["基本エネルギー", "特殊エネルギー"]
        or cl == "energy"
    ):
        return "Energy"

    if "trainer's pokemon" in cl or "トレーナーのポケモン" in c:
        return "Pokémon"

    if "pokemon" in sl or "ポケモン" in s:
        return "Pokémon"

    if cl in ["pokemon", "pokémon"]:
        return "Pokémon"
    if cl == "energy":
        return "Energy"
    if cl == "trainer" or "trainer" in cl or "トレーナー" in c:
        return "Trainer"

    if "ace spec" in rl:
        return "Trainer"

    if (
        nl.startswith("basic ") and "energy" in nl
        or nl.startswith("special ") and "energy" in nl
        or n.startswith("基本") and "エネルギー" in n
        or n.startswith("特殊") and "エネルギー" in n
    ):
        return "Energy"

    return "Trainer"


def infer_subcategory_from_text(stage="", category="", supertype=""):
    s = safe_str(stage)
    c = safe_str(category)
    cl = c.lower().replace("pokémon", "pokemon").replace("é", "e")
    if supertype == "Pokémon" and ("trainer's pokemon" in cl or "トレーナーのポケモン" in c):
        return c
    if c and c.lower() != "nan" and c not in ["Pokémon", "Pokemon", "Trainer", "Energy"]:
        return c
    if supertype in ["Trainer", "Energy"] and s:
        return s
    return c


def repair_card_meta_categories(meta):
    """Repair old artifacts where Pokémon Tool was classified as Pokémon."""
    if meta is None or len(meta) == 0:
        return meta
    meta = meta.copy()
    for col in ["Stage", "Rule", "Subcategory", "Category", "Supertype", "Card Name", "Display Name", "Card Name EN", "Card Name JP"]:
        if col not in meta.columns:
            meta[col] = ""
    fixed_super = []
    fixed_sub = []
    for _, row in meta.iterrows():
        name = " ".join([safe_str(row.get("Card Name", "")), safe_str(row.get("Display Name", "")), safe_str(row.get("Card Name EN", "")), safe_str(row.get("Card Name JP", ""))])
        stage = row.get("Stage", "")
        rule = row.get("Rule", "")
        raw_sub = row.get("Subcategory", "")
        raw_cat = row.get("Category", "")
        supertype = infer_supertype_from_text(stage=stage, name=name, category=raw_sub or raw_cat, rule=rule)
        subcategory = infer_subcategory_from_text(stage=stage, category=raw_sub, supertype=supertype)
        fixed_super.append(supertype)
        fixed_sub.append(subcategory)
    meta["Supertype"] = fixed_super
    meta["Category"] = fixed_super      # backward-compatible broad category
    meta["Subcategory"] = fixed_sub
    return meta

EN_CARD_DATA_PATH = find_card_data_path("EN")
JP_CARD_DATA_PATH = find_card_data_path("JP")
card_en_df = canonicalize_card_df(EN_CARD_DATA_PATH, "EN")
card_jp_df = canonicalize_card_df(JP_CARD_DATA_PATH, "JP")

print("EN_CARD_DATA_PATH:", EN_CARD_DATA_PATH)
print("JP_CARD_DATA_PATH:", JP_CARD_DATA_PATH)

def make_name_map_from_df(df):
    if df is None or len(df) == 0:
        return {}
    return (df.drop_duplicates("Card ID")
              .set_index("Card ID")["Card Name"]
              .fillna("")
              .astype(str)
              .to_dict())

# Names from artifact first, then enrich from CSVs.
card_name_en = {}
card_name_jp = {}
if len(card_meta):
    if "Card Name EN" in card_meta.columns:
        card_name_en.update(card_meta.drop_duplicates("Card ID").set_index("Card ID")["Card Name EN"].fillna("").astype(str).to_dict())
    if "Card Name JP" in card_meta.columns:
        card_name_jp.update(card_meta.drop_duplicates("Card ID").set_index("Card ID")["Card Name JP"].fillna("").astype(str).to_dict())

card_name_en.update({k: v for k, v in make_name_map_from_df(card_en_df).items() if v})
card_name_jp.update({k: v for k, v in make_name_map_from_df(card_jp_df).items() if v})

# Ensure card_meta has multilingual columns if possible.
if len(card_meta):
    if "Card Name EN" not in card_meta.columns:
        card_meta["Card Name EN"] = card_meta["Card ID"].map(card_name_en).fillna("")
    if "Card Name JP" not in card_meta.columns:
        card_meta["Card Name JP"] = card_meta["Card ID"].map(card_name_jp).fillna("")
    if "Supertype" not in card_meta.columns:
        card_meta["Supertype"] = card_meta.get("Category", "")
else:
    # fallback metadata from available card data
    base_df = card_jp_df if CARD_DISPLAY_LANG == "JP" and len(card_jp_df) else card_en_df
    card_meta = base_df.drop_duplicates("Card ID").copy()
    card_meta["Card Name EN"] = card_meta["Card ID"].map(card_name_en).fillna("")
    card_meta["Card Name JP"] = card_meta["Card ID"].map(card_name_jp).fillna("")
    card_meta["Supertype"] = ""

# Repair old or fallback metadata so Pokémon Tool / ポケモンのどうぐ is treated as Trainer.
card_meta = repair_card_meta_categories(card_meta)

def card_display_name(cid, bilingual=SHOW_BILINGUAL_NAMES):
    cid = int(cid)
    jp = card_name_jp.get(cid, "")
    en = card_name_en.get(cid, "")
    fallback = ""
    if len(card_meta):
        row = card_meta[card_meta["Card ID"] == cid]
        if len(row):
            fallback = str(row.iloc[0].get("Card Name", ""))

    if not bilingual:
        if CARD_DISPLAY_LANG == "JP":
            return jp or en or fallback or str(cid)
        return en or jp or fallback or str(cid)

    if CARD_DISPLAY_LANG == "JP":
        if jp and en and jp != en:
            return f"{jp} / {en}"
        return jp or en or fallback or str(cid)
    else:
        if en and jp and en != jp:
            return f"{en} / {jp}"
        return en or jp or fallback or str(cid)

# Backward-compatible display map used by older utility code.
card_name = {int(cid): card_display_name(int(cid), bilingual=False) for cid in card_id_to_token.keys()}

reference_opponent_decks = []
ref_path = ARTIFACT_DIR / "reference_opponent_decks.json"
if ref_path.exists():
    with open(ref_path, "r", encoding="utf-8") as f:
        reference_opponent_decks = json.load(f)

print("NUM_TOKENS:", NUM_TOKENS)
print("metadata cards:", len(card_name))
print("reference_opponent_decks:", len(reference_opponent_decks))
print("CARD_DISPLAY_LANG:", CARD_DISPLAY_LANG)
print("sample names:", [card_display_name(cid) for cid in list(card_id_to_token.keys())[:5]])
if len(card_meta):
    _tool_check = card_meta[card_meta["Stage"].astype(str).str.contains("Tool|どうぐ", case=False, na=False)]
    if len(_tool_check):
        print("tool category check:")
        display(_tool_check[["Card ID", "Display Name", "Category", "Supertype", "Subcategory", "Rule", "Stage"]].head(10))

# %% [notebook cell 4]
# =========================
# 2. Model definitions
# =========================
class CardInputEmbedding(nn.Module):
    def __init__(self, num_tokens, d_model, feature_tensor=None, embedding_mode="hybrid"):
        super().__init__()
        self.embedding_mode = embedding_mode
        self.id_emb = nn.Embedding(num_tokens, d_model, padding_idx=PAD_TOKEN)
        self.feature_emb = None
        self.feature_proj = None
        if feature_tensor is not None:
            self.feature_emb = nn.Embedding.from_pretrained(feature_tensor.float(), freeze=True, padding_idx=PAD_TOKEN)
            self.feature_proj = nn.Sequential(nn.Linear(feature_tensor.shape[1], d_model), nn.LayerNorm(d_model))
    def forward(self, x):
        if self.embedding_mode == "random" or self.feature_emb is None:
            return self.id_emb(x)
        f = self.feature_proj(self.feature_emb(x))
        if self.embedding_mode == "features":
            return f
        if self.embedding_mode == "hybrid":
            return self.id_emb(x) + f
        raise ValueError(self.embedding_mode)

class DeckEncoder(nn.Module):
    def __init__(self, num_tokens, d_model, nhead, num_layers, dropout, feature_tensor=None, embedding_mode="hybrid"):
        super().__init__()
        self.embed = CardInputEmbedding(num_tokens, d_model, feature_tensor, embedding_mode)
        enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=d_model*4, dropout=dropout, batch_first=True, norm_first=True)
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        self.norm = nn.LayerNorm(d_model)
    def forward(self, x):
        pad_mask = x.eq(PAD_TOKEN)
        h = self.embed(x)
        h = self.encoder(h, src_key_padding_mask=pad_mask)
        valid = (~pad_mask).float().unsqueeze(-1)
        pooled = (h * valid).sum(dim=1) / valid.sum(dim=1).clamp_min(1.0)
        return self.norm(pooled)

class PrefixNextCardModel(nn.Module):
    def __init__(self, num_tokens, d_model, nhead, num_layers, dropout, feature_tensor=None, embedding_mode="hybrid"):
        super().__init__()
        self.deck_encoder = DeckEncoder(num_tokens, d_model, nhead, num_layers, dropout, feature_tensor, embedding_mode)
        self.head = nn.Linear(d_model, num_tokens)
    def forward(self, x):
        return self.head(self.deck_encoder(x))

class MatchupWinRateModel(nn.Module):
    def __init__(self, num_tokens, d_model, nhead, num_layers, dropout, feature_tensor=None, embedding_mode="hybrid"):
        super().__init__()
        self.deck_encoder = DeckEncoder(num_tokens, d_model, nhead, num_layers, dropout, feature_tensor, embedding_mode)
        self.head = nn.Sequential(nn.Linear(d_model*4, d_model*2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model*2, 1))
    def forward(self, my_deck, opp_deck):
        my = self.deck_encoder(my_deck)
        opp = self.deck_encoder(opp_deck)
        z = torch.cat([my, opp, my - opp, my * opp], dim=-1)
        return self.head(z).squeeze(-1)

feature_tensor_for_model = card_feature_tensor if EMBEDDING_MODE in ["features", "hybrid"] else None
next_model = PrefixNextCardModel(NUM_TOKENS, D_MODEL, N_HEAD, N_LAYERS, DROPOUT, feature_tensor_for_model, EMBEDDING_MODE).to(DEVICE)
next_model.load_state_dict(torch.load(ARTIFACT_DIR / "next_card_model.pt", map_location=DEVICE))
next_model.eval()

win_model = None
if (ARTIFACT_DIR / "winrate_model.pt").exists():
    win_model = MatchupWinRateModel(NUM_TOKENS, D_MODEL, N_HEAD, N_LAYERS, DROPOUT, feature_tensor_for_model, EMBEDDING_MODE).to(DEVICE)
    win_model.load_state_dict(torch.load(ARTIFACT_DIR / "winrate_model.pt", map_location=DEVICE))
    win_model.eval()
    print("winrate model loaded")
else:
    print("winrate model not found; rerank will use generator + rule score only")

# %% [notebook cell 6]
# =========================
# 3. Resolver utilities
# =========================
def norm_text(s):
    """Normalize both JP and EN card names for fuzzy matching."""
    s = unicodedata.normalize("NFKC", str(s)).lower().strip()
    s = s.replace("’", "'").replace("é", "e")
    # Keep Japanese/English letters and numbers; remove spaces and punctuation.
    s = re.sub(r"[\s\-_・/／'’\"“”\(\)（）\[\]【】{}<>:：,，.。]+", "", s)
    return s

# Fallback aliases. JP_Card_Data.csv があれば基本的には不要。
JP_ALIAS = {
    "ポケパッド": "Poké Pad",
    "ボスの指令": "Boss's Orders",
    "基本草エネルギー": "基本【草】エネルギー",
    "基本炎エネルギー": "基本【炎】エネルギー",
    "基本水エネルギー": "基本【水】エネルギー",
    "基本雷エネルギー": "基本【雷】エネルギー",
    "基本超エネルギー": "基本【超】エネルギー",
    "基本闘エネルギー": "基本【闘】エネルギー",
    "基本悪エネルギー": "基本【悪】エネルギー",
    "基本鋼エネルギー": "基本【鋼】エネルギー",
}

def meta_row_for_cid(cid):
    if len(card_meta) == 0:
        return {}
    row = card_meta[card_meta["Card ID"] == int(cid)]
    return row.iloc[0].to_dict() if len(row) else {}

def search_card(query, top_k=20):
    q0 = str(query).strip()
    q_candidates = [q0]
    if q0 in JP_ALIAS:
        q_candidates.append(JP_ALIAS[q0])

    q_norms = [norm_text(q) for q in q_candidates if str(q).strip()]
    rows = []

    for cid in sorted(card_id_to_token.keys()):
        cid = int(cid)
        meta = meta_row_for_cid(cid)
        names = [
            meta.get("Card Name", ""),
            meta.get("Display Name", ""),
            meta.get("Card Name JP", ""),
            meta.get("Card Name EN", ""),
            card_name_jp.get(cid, ""),
            card_name_en.get(cid, ""),
            card_display_name(cid, bilingual=False),
        ]
        names = [str(n) for n in names if str(n) and str(n) != "nan"]
        name_norms = [norm_text(n) for n in names]

        best_score = 0
        best_name = card_display_name(cid)
        for qn in q_norms:
            if not qn:
                continue
            for raw_name, nn in zip(names, name_norms):
                if not nn:
                    continue
                score = 0
                if nn == qn:
                    score = 100
                elif qn in nn:
                    score = 70 + len(qn) / max(1, len(nn))
                elif nn in qn:
                    score = 60 + len(nn) / max(1, len(qn))
                if score > best_score:
                    best_score = score
                    best_name = raw_name

        if best_score > 0:
            rows.append({
                "Card ID": cid,
                "Card Name": card_display_name(cid),
                "Card Name JP": card_name_jp.get(cid, meta.get("Card Name JP", "")),
                "Card Name EN": card_name_en.get(cid, meta.get("Card Name EN", "")),
                "matched_name": best_name,
                "score": best_score,
                "Expansion": meta.get("Expansion", ""),
                "Collection No.": meta.get("Collection No.", ""),
                "Expansion JP": meta.get("Expansion JP", ""),
                "Collection No. JP": meta.get("Collection No. JP", ""),
                "Expansion EN": meta.get("Expansion EN", ""),
                "Collection No. EN": meta.get("Collection No. EN", ""),
                "Category": meta.get("Category", ""),
                "Supertype": meta.get("Supertype", meta.get("Category", "")),
                "Rule": meta.get("Rule", ""),
            })

    if not rows:
        return pd.DataFrame(columns=["Card ID", "Card Name", "score"])

    return (
        pd.DataFrame(rows)
          .sort_values(["score", "Card ID"], ascending=[False, True])
          .head(top_k)
          .reset_index(drop=True)
    )


def _filter_by_expansion_and_collection(df, expansion=None, collection_no=None):
    out = df.copy()

    if expansion:
        exp_norm = norm_text(expansion)
        exp_cols = [c for c in ["Expansion", "Expansion JP", "Expansion EN"] if c in out.columns]
        mask = pd.Series(False, index=out.index)
        for c in exp_cols:
            mask |= out[c].fillna("").astype(str).map(norm_text).eq(exp_norm)
        if mask.any():
            out = out[mask]

    if collection_no:
        col_norm = norm_text(collection_no)
        col_cols = [c for c in ["Collection No.", "Collection No. JP", "Collection No. EN"] if c in out.columns]
        mask = pd.Series(False, index=out.index)
        for c in col_cols:
            mask |= out[c].fillna("").astype(str).map(norm_text).eq(col_norm)
        if mask.any():
            out = out[mask]

    return out


def resolve_card(query, expansion=None, collection_no=None, verbose=False):
    if isinstance(query, (int, np.integer)) or str(query).isdigit():
        cid = int(query)
        return cid if cid in card_id_to_token else None

    df = search_card(query, top_k=100)
    if len(df) == 0:
        if verbose:
            print("unresolved:", query)
        return None

    df2 = _filter_by_expansion_and_collection(df, expansion=expansion, collection_no=collection_no)
    if len(df2):
        df = df2

    cid = int(df.iloc[0]["Card ID"])
    if verbose:
        print(f"{query} -> {cid}: {card_display_name(cid)}")
    return cid


def expand_deck_items(items, verbose=True):
    """items: [(name_or_id, count), (name_or_id, count, expansion, collection_no), ...]"""
    deck = []
    unresolved = []
    for item in items:
        if len(item) == 2:
            q, n = item
            exp = col = None
        else:
            q, n, exp, col = item[:4]
        cid = resolve_card(q, expansion=exp, collection_no=col, verbose=verbose)
        if cid is None:
            unresolved.append(item)
            continue
        deck += [cid] * int(n)
    return deck, unresolved


def deck_counter_df(card_ids):
    cnt = Counter(map(int, card_ids))
    rows = []
    for cid, n in cnt.most_common():
        meta = meta_row_for_cid(cid)
        rows.append({
            "Card ID": cid,
            "Card Name": card_display_name(cid),
            "Card Name JP": card_name_jp.get(cid, meta.get("Card Name JP", "")),
            "Card Name EN": card_name_en.get(cid, meta.get("Card Name EN", "")),
            "count": n,
            "Category": meta.get("Supertype", meta.get("Category", "")),
            "Subcategory": meta.get("Subcategory", meta.get("Stage", "")),
            "Rule": meta.get("Rule", ""),
            "Expansion": meta.get("Expansion", ""),
            "Collection No.": meta.get("Collection No.", ""),
        })
    return pd.DataFrame(rows)

# %% [notebook cell 8]
# =========================
# 4. Inference utilities: legal mask / category candidates / completion / rerank
# =========================
# 目的:
# - legal mask: 同名4枚制限、ACE SPEC 1枚制限、基本エネルギー例外を考慮
# - allowed_categories: Pokémon / Trainer / Item / Supporter / Stadium / Tool / Energy / ACE SPEC などを指定
# - 59枚→1枚: top候補を1枚ずつ足して rule_score + win_score で比較
# - 40枚→60枚: autoregressiveに補完して複数候補をrerank


def card_copy_key(cid):
    """4枚制限用の同名キー。基本は英語名、なければ日本語名、最後にID。"""
    cid = int(cid)
    meta = meta_row_for_cid(cid)
    name = (
        str(meta.get("Card Name EN", "") or "").strip()
        or str(meta.get("Card Name JP", "") or "").strip()
        or str(meta.get("Card Name", "") or "").strip()
        or str(cid)
    )
    return norm_text(name)


def card_groups(cid):
    """Return category groups such as pokemon/trainer/item/tool/ace_spec."""
    cid = int(cid)
    meta = meta_row_for_cid(cid)
    supertype = str(meta.get("Supertype", meta.get("Category", "")) or "")
    subcat = str(meta.get("Subcategory", meta.get("Stage", "")) or "")
    rule = str(meta.get("Rule", "") or "")
    name_en = str(meta.get("Card Name EN", card_name_en.get(cid, "")) or "")
    name_jp = str(meta.get("Card Name JP", card_name_jp.get(cid, "")) or "")
    text = " ".join([supertype, subcat, rule, name_en, name_jp]).lower().replace("pokémon", "pokemon").replace("é", "e")

    groups = set()
    if supertype == "Pokémon":
        groups.add("pokemon")
    if supertype == "Trainer":
        groups.add("trainer")
    if supertype == "Energy":
        groups.add("energy")
    if cid in ace_spec_ids or "ace spec" in text:
        groups.add("ace_spec")
    if "item" in text or "グッズ" in text:
        groups.add("item")
    if "supporter" in text or "サポート" in text or "サポーター" in text:
        groups.add("supporter")
    if "stadium" in text or "スタジアム" in text:
        groups.add("stadium")
    if "tool" in text or "どうぐ" in text or "ポケモンのどうぐ" in text:
        groups.add("tool")
    if not groups:
        groups.add("unknown")
    return groups


def normalize_allowed_categories(allowed_categories):
    if allowed_categories is None:
        return None
    if isinstance(allowed_categories, str):
        allowed_categories = [allowed_categories]
    alias = {
        "pokemon": "pokemon", "pokémon": "pokemon", "ポケモン": "pokemon",
        "trainer": "trainer", "トレーナー": "trainer", "トレーナーズ": "trainer",
        "energy": "energy", "エネルギー": "energy",
        "ace": "ace_spec", "ace spec": "ace_spec", "acespec": "ace_spec", "エーススペック": "ace_spec",
        "item": "item", "goods": "item", "グッズ": "item",
        "supporter": "supporter", "support": "supporter", "サポート": "supporter", "サポーター": "supporter",
        "stadium": "stadium", "スタジアム": "stadium",
        "tool": "tool", "pokemon tool": "tool", "pokémon tool": "tool", "どうぐ": "tool", "ポケモンのどうぐ": "tool",
    }
    out = []
    for c in allowed_categories:
        key = str(c).strip().lower().replace("_", " ")
        out.append(alias.get(key, key.replace(" ", "_")))
    return set(out)


def card_matches_allowed_categories(cid, allowed_categories):
    cats = normalize_allowed_categories(allowed_categories)
    if cats is None:
        return True
    return bool(card_groups(int(cid)) & cats)


def card_ids_for_categories(allowed_categories):
    cats = normalize_allowed_categories(allowed_categories)
    if cats is None:
        return sorted(map(int, card_id_to_token.keys()))
    return sorted([int(cid) for cid in card_id_to_token.keys() if card_matches_allowed_categories(cid, cats)])


def make_legal_mask_for_partial(
    partial_card_ids,
    allow_basic_energy_unlimited=True,
    max_copies=4,
    name_copy_limit=True,
    enforce_ace_spec=True,
    banned_card_ids=None,
    allowed_card_ids=None,
    allowed_categories=None,
    max_basic_energy_per_type=None,
):
    """Trueなら選べる。

    - Card ID 4枚制限
    - 同名4枚制限
    - 基本エネルギーは公式ルール上は無制限
    - ただし max_basic_energy_per_type を指定したときは、提案上の上限として使う
    - ACE SPEC 1枚制限
    - カテゴリ指定 / 禁止カード指定
    """
    banned_card_ids = set(map(int, banned_card_ids or []))
    allowed_card_ids = set(map(int, allowed_card_ids)) if allowed_card_ids is not None else None
    allowed_categories = normalize_allowed_categories(allowed_categories)
    if max_basic_energy_per_type is None:
        max_basic_energy_per_type = globals().get("MAX_BASIC_ENERGY_PER_TYPE", None)

    mask = torch.ones(NUM_TOKENS, dtype=torch.bool)
    mask[PAD_TOKEN] = False

    ids = [int(c) for c in partial_card_ids]
    counts_by_id = Counter(ids)
    counts_by_name = Counter(card_copy_key(cid) for cid in ids if cid not in basic_energy_ids)
    counts_basic_energy_by_name = Counter(card_copy_key(cid) for cid in ids if cid in basic_energy_ids)
    has_ace = any(cid in ace_spec_ids for cid in ids)

    for cid, tok in card_id_to_token.items():
        cid = int(cid)
        tok = int(tok)

        if cid in banned_card_ids:
            mask[tok] = False
            continue

        if allowed_card_ids is not None and cid not in allowed_card_ids:
            mask[tok] = False
            continue

        if allowed_categories is not None and not card_matches_allowed_categories(cid, allowed_categories):
            mask[tok] = False
            continue

        if allow_basic_energy_unlimited and cid in basic_energy_ids:
            # Officially unlimited, but this optional cap is useful for deck-tuning suggestions.
            if max_basic_energy_per_type is not None:
                if counts_basic_energy_by_name.get(card_copy_key(cid), 0) >= int(max_basic_energy_per_type):
                    mask[tok] = False
                    continue
        else:
            if counts_by_id.get(cid, 0) >= max_copies:
                mask[tok] = False
                continue
            if name_copy_limit and counts_by_name.get(card_copy_key(cid), 0) >= max_copies:
                mask[tok] = False
                continue

        # すでにACE SPECがあるなら、別ACE SPECは足せない
        if enforce_ace_spec and has_ace and cid in ace_spec_ids:
            mask[tok] = False
            continue

    return mask


@torch.no_grad()
def next_logits(
    partial_card_ids,
    banned_card_ids=None,
    allowed_card_ids=None,
    allowed_categories=None,
    legal_mask=True,
    max_basic_energy_per_type=None,
):
    toks = [card_id_to_token[int(cid)] for cid in partial_card_ids if int(cid) in card_id_to_token]
    x = np.zeros(MAX_PREFIX_LEN, dtype=np.int64)
    toks = toks[:MAX_PREFIX_LEN]
    x[:len(toks)] = toks
    x = torch.tensor(x[None, :], dtype=torch.long).to(DEVICE)
    next_model.eval()
    logits = next_model(x)[0].detach().cpu()
    logits[PAD_TOKEN] = -1e9

    if legal_mask:
        mask = make_legal_mask_for_partial(
            partial_card_ids,
            banned_card_ids=banned_card_ids,
            allowed_card_ids=allowed_card_ids,
            allowed_categories=allowed_categories,
            max_basic_energy_per_type=max_basic_energy_per_type,
        )
        logits[~mask] = -1e9
    else:
        if banned_card_ids is not None:
            for cid in banned_card_ids:
                if int(cid) in card_id_to_token:
                    logits[card_id_to_token[int(cid)]] = -1e9
        if allowed_card_ids is not None:
            allow = torch.zeros(NUM_TOKENS, dtype=torch.bool)
            for cid in allowed_card_ids:
                if int(cid) in card_id_to_token:
                    allow[card_id_to_token[int(cid)]] = True
            logits[~allow] = -1e9
        if allowed_categories is not None:
            allow_ids = set(card_ids_for_categories(allowed_categories))
            allow = torch.zeros(NUM_TOKENS, dtype=torch.bool)
            for cid in allow_ids:
                if int(cid) in card_id_to_token:
                    allow[card_id_to_token[int(cid)]] = True
            logits[~allow] = -1e9

    return logits


def suggest_next_cards(
    partial_card_ids,
    top_k=30,
    banned_card_ids=None,
    allowed_card_ids=None,
    allowed_categories=None,
    legal_mask=True,
    max_basic_energy_per_type=None,
    min_prob=0.0,
):
    logits = next_logits(
        partial_card_ids,
        banned_card_ids=banned_card_ids,
        allowed_card_ids=allowed_card_ids,
        allowed_categories=allowed_categories,
        legal_mask=legal_mask,
        max_basic_energy_per_type=max_basic_energy_per_type,
    )
    valid = torch.isfinite(logits) & (logits > -1e8)
    valid_count = int(valid.sum().item())
    if valid_count <= 0:
        return pd.DataFrame(columns=["rank", "Card ID", "Card Name", "prob"])

    k = min(int(top_k), valid_count)
    probs = torch.softmax(logits, dim=0)
    vals, toks = torch.topk(probs, k=k)
    cnt = Counter(map(int, partial_card_ids))
    rows = []
    for prob, tok in zip(vals.tolist(), toks.tolist()):
        tok = int(tok)
        prob = float(prob)
        if tok == PAD_TOKEN or (not bool(valid[tok])) or prob <= float(min_prob):
            continue
        cid = int(token_to_card_id[tok])
        groups = sorted(card_groups(cid))
        meta = meta_row_for_cid(cid)
        rows.append({
            "rank": len(rows) + 1,
            "Card ID": cid,
            "Card Name": card_display_name(cid),
            "Card Name JP": card_name_jp.get(cid, meta.get("Card Name JP", "")),
            "Card Name EN": card_name_en.get(cid, meta.get("Card Name EN", "")),
            "prob": prob,
            "already_in_partial": cnt.get(cid, 0),
            "is_ace_spec": cid in ace_spec_ids,
            "groups": ",".join(groups),
            "Category": meta.get("Supertype", meta.get("Category", "")),
            "Subcategory": meta.get("Subcategory", ""),
        })
    return pd.DataFrame(rows)


def sample_token_from_logits(logits, temperature=0.9, top_k=30, rng=None):
    rng = rng or np.random.default_rng(SEED)
    logits = logits.clone() / max(float(temperature), 1e-6)
    probs = torch.softmax(logits, dim=0)
    if top_k is not None:
        vals, idx = torch.topk(probs, k=min(int(top_k), probs.numel()))
        filt = torch.zeros_like(probs)
        filt[idx] = vals
        probs = filt
    total = probs.sum().item()
    if total <= 0:
        return int(torch.argmax(logits).item()), 0.0
    probs = (probs / probs.sum()).numpy()
    tok = int(rng.choice(np.arange(len(probs)), p=probs))
    return tok, float(probs[tok])


def complete_deck(
    partial_card_ids,
    target_size=60,
    seed=SEED,
    mode="sample",
    temperature=0.9,
    top_k=30,
    banned_card_ids=None,
    allowed_card_ids=None,
    allowed_categories=None,
    max_basic_energy_per_type=None,
):
    rng = np.random.default_rng(seed)
    deck = list(map(int, partial_card_ids))
    history = []
    gen_logprob = 0.0
    while len(deck) < target_size:
        logits = next_logits(
            deck,
            banned_card_ids=banned_card_ids,
            allowed_card_ids=allowed_card_ids,
            allowed_categories=allowed_categories,
            max_basic_energy_per_type=max_basic_energy_per_type,
        )
        probs_full = torch.softmax(logits, dim=0)
        if mode == "greedy":
            tok = int(torch.argmax(logits).item())
            prob = float(probs_full[tok].item())
        else:
            tok, _ = sample_token_from_logits(logits, temperature=temperature, top_k=top_k, rng=rng)
            prob = float(probs_full[tok].item())
        if tok == PAD_TOKEN or prob <= 0:
            print("[WARN] no valid token sampled; stopping completion")
            break
        cid = int(token_to_card_id[tok])
        deck.append(cid)
        gen_logprob += math.log(max(prob, 1e-12))
        history.append({"step": len(deck), "added_card_id": cid, "added_card_name": card_display_name(cid), "prob": prob, "count_after_add": Counter(deck)[cid]})
        if len(history) > 100:
            break
    return deck, pd.DataFrame(history), gen_logprob


def rule_score_deck(card_ids):
    ids = list(map(int, card_ids))
    score = 1.0
    n = len(ids)
    score -= abs(n - 60) / 60.0

    cnt_id = Counter(ids)
    cnt_name = Counter(card_copy_key(cid) for cid in ids if cid not in basic_energy_ids)
    score -= 0.08 * sum(max(0, c-4) for cid, c in cnt_id.items() if cid not in basic_energy_ids)
    score -= 0.06 * sum(max(0, c-4) for _, c in cnt_name.items())

    ace_count = sum(1 for cid in ids if cid in ace_spec_ids)
    if ace_count > 1:
        score -= 0.30 * (ace_count - 1)

    # Basic energy is legal above 4, but too many of one type is often undesirable in suggestions.
    soft_max_basic = globals().get("SOFT_MAX_BASIC_ENERGY_PER_TYPE", None)
    if soft_max_basic is not None:
        cnt_basic = Counter(card_copy_key(cid) for cid in ids if cid in basic_energy_ids)
        score -= 0.04 * sum(max(0, c - int(soft_max_basic)) for c in cnt_basic.values())

    cat_counts = Counter()
    stage_texts = []
    for cid in ids:
        meta = meta_row_for_cid(cid)
        cat_counts[str(meta.get("Supertype", meta.get("Category", "")))] += 1
        stage_texts.append(str(meta.get("Stage", "")))

    pokemon_n = cat_counts.get("Pokémon", 0)
    energy_n = cat_counts.get("Energy", 0)
    if pokemon_n < 8:
        score -= (8 - pokemon_n) * 0.03
    if pokemon_n > 30:
        score -= (pokemon_n - 30) * 0.02
    if energy_n < 3:
        score -= (3 - energy_n) * 0.04
    if energy_n > 20:
        score -= (energy_n - 20) * 0.02
    if not any(("Basic Pokémon" in s or "ポケモン/たね" in s or "たね" in s) for s in stage_texts):
        score -= 0.25
    return float(max(0.0, min(1.0, score)))



def deck_to_fixed_tokens(deck, length=60):
    """Win-rate model 用: Card ID のリストを固定長 token 配列に変換する。"""
    toks = []
    for c in deck:
        try:
            cid = int(c)
        except Exception:
            continue
        if cid in card_id_to_token:
            toks.append(int(card_id_to_token[cid]))
    x = np.zeros(int(length), dtype=np.int64)
    toks = toks[:int(length)]
    if len(toks):
        x[:len(toks)] = np.asarray(toks, dtype=np.int64)
    return x


@torch.no_grad()
def predict_win_vs_refs(card_ids, reference_decks, max_refs=16):
    """代表相手デッキに対する平均勝率を返す。失敗時は落とさず NaN にする。"""
    if win_model is None or not reference_decks:
        return np.nan
    try:
        win_model.eval()
        my = torch.tensor(deck_to_fixed_tokens(card_ids)[None, :], dtype=torch.long).to(DEVICE)
        probs = []
        for opp_ids in reference_decks[:max_refs]:
            opp = torch.tensor(deck_to_fixed_tokens(opp_ids)[None, :], dtype=torch.long).to(DEVICE)
            probs.append(torch.sigmoid(win_model(my, opp)).item())
        return float(np.mean(probs)) if probs else np.nan
    except Exception as e:
        print(f"[WARN] predict_win_vs_refs failed: {type(e).__name__}: {e}")
        return np.nan


def _score_candidate_decks(rows):
    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    df["gen_score"] = (df["gen_logprob"] - df["gen_logprob"].mean()) / (df["gen_logprob"].std() + 1e-6)
    if df["win_score"].notna().any():
        df["final_score"] = 0.45*df["gen_score"] + 0.25*df["rule_score"] + 0.30*df["win_score"].fillna(0.5)
    else:
        df["final_score"] = 0.70*df["gen_score"] + 0.30*df["rule_score"]
    return df.sort_values("final_score", ascending=False).reset_index(drop=True)


def rerank_one_slot_candidates(
    partial_card_ids,
    top_k_candidates=100,
    banned_card_ids=None,
    allowed_card_ids=None,
    allowed_categories=None,
    max_basic_energy_per_type=None,
):
    """59枚→1枚など、1枠だけ埋めるときはサンプリングではなく候補を列挙して比較する。"""
    cand = suggest_next_cards(
        partial_card_ids,
        top_k=top_k_candidates,
        banned_card_ids=banned_card_ids,
        allowed_card_ids=allowed_card_ids,
        allowed_categories=allowed_categories,
        max_basic_energy_per_type=max_basic_energy_per_type,
    )
    rows, decks = [], []
    for i, r in cand.iterrows():
        cid = int(r["Card ID"])
        prob = float(r["prob"])
        deck_i = list(map(int, partial_card_ids)) + [cid]
        decks.append(deck_i)
        rows.append({
            "candidate": i,
            "added_card_id": cid,
            "added_card_name": card_display_name(cid),
            "prob": prob,
            "gen_logprob": math.log(max(prob, 1e-12)),
            "rule_score": rule_score_deck(deck_i),
            "win_score": predict_win_vs_refs(deck_i, reference_opponent_decks),
            "is_ace_spec": cid in ace_spec_ids,
            "groups": ",".join(sorted(card_groups(cid))),
        })
    return _score_candidate_decks(rows), decks


def generate_and_rerank(
    partial_card_ids,
    n_candidates=30,
    banned_card_ids=None,
    target_size=60,
    temperature=0.9,
    top_k=30,
    allowed_card_ids=None,
    allowed_categories=None,
    max_basic_energy_per_type=None,
):
    rows = []
    decks = []
    histories = []
    for i in range(n_candidates):
        deck_i, hist_i, logp_i = complete_deck(
            partial_card_ids,
            target_size=target_size,
            seed=SEED+i,
            mode="sample",
            temperature=temperature,
            top_k=top_k,
            banned_card_ids=banned_card_ids,
            allowed_card_ids=allowed_card_ids,
            allowed_categories=allowed_categories,
            max_basic_energy_per_type=max_basic_energy_per_type,
        )
        decks.append(deck_i)
        histories.append(hist_i)
        rows.append({"candidate": i, "gen_logprob": logp_i, "rule_score": rule_score_deck(deck_i), "win_score": predict_win_vs_refs(deck_i, reference_opponent_decks)})
    df = _score_candidate_decks(rows)
    return df, decks, histories


# Useful lists for filtering.
ACE_SPEC_CARD_IDS = card_ids_for_categories("ace_spec")
POKEMON_CARD_IDS = card_ids_for_categories("pokemon")
TRAINER_CARD_IDS = card_ids_for_categories("trainer")
ENERGY_CARD_IDS = card_ids_for_categories("energy")
print("candidate pools:", {"ACE_SPEC": len(ACE_SPEC_CARD_IDS), "Pokemon": len(POKEMON_CARD_IDS), "Trainer": len(TRAINER_CARD_IDS), "Energy": len(ENERGY_CARD_IDS)})

# %% [notebook cell 10]
# =========================
# 5. Example deck: hide Unfair Stamp
# =========================
DECK_ITEMS = [
    ("カジッチュ", 4, "MC", "062/742"),
    ("カミッチュ", 4, "SV8a", "009/187"),
    ("サルノリ", 4, "SV8a", "006/187"),
    ("バチンキー", 4, "SV8a", "007/187"),
    ("ゴリランダー", 1, "SV6", "010/101"),
    ("トサキント", 1, "SV8a", "028/187"),
    ("アズマオウ", 1, "SV8a", "029/187"),
    ("コダック", 1, "SV-P", "262/SV-P"),
    ("シェイミ", 1, "SV9a", "006/063"),
    ("シガロコ", 1, "SV5M", "014/071"),
    ("ベラカス", 1, "SV5M", "015/071"),
    ("なかよしポフィン", 4),
    ("ポケパッド", 4),
    ("むしとりセット", 4),
    ("せいなるはい", 1),
    ("アンフェアスタンプ", 1),
    ("ふうせん", 1),
    ("ブレイブバングル", 2),
    ("リーリエの決心", 4),
    ("ヒカリ", 2),
    ("スグリ", 1),
    ("ボスの指令", 2),
    ("からておうの稽古", 1),
    ("スイレンのお世話", 1),
    ("お祭り会場", 4),
    ("基本草エネルギー", 5),
]

full_deck, unresolved = expand_deck_items(DECK_ITEMS, verbose=False)
print("resolved deck size:", len(full_deck))
print("unresolved:", unresolved)
display(deck_counter_df(full_deck))

HIDE_CARD = "アンフェアスタンプ"
hide_cid = resolve_card(HIDE_CARD, verbose=True)
print("hide_cid:", hide_cid, card_display_name(hide_cid) if hide_cid else None)

partial = list(full_deck)
if hide_cid is not None and hide_cid in partial:
    partial.remove(hide_cid)
else:
    print("[WARN] hidden card not in resolved deck. partial=full_deck")

print("partial size:", len(partial))

# %% [notebook cell 11]
# Reconstruction: 隠したカードも候補に含めて、ちゃんと戻せるかを見る
# 全カード候補だと、1枚採用の汎用ACE SPECは順位が低めになりやすい。
reconstruct_df = suggest_next_cards(partial, top_k=50, banned_card_ids=None)
display(reconstruct_df.head(50))

if hide_cid is not None:
    hit = reconstruct_df[reconstruct_df["Card ID"] == hide_cid]
    if len(hit):
        print("Hidden card rank:", int(hit.iloc[0]["rank"]), "prob:", float(hit.iloc[0]["prob"]))
    else:
        print("Hidden card was not in top 50")

# ACE SPEC限定でも見る: 「ACE SPEC枠として」隠したカードがどの順位か
ace_only_df = suggest_next_cards(
    partial,
    top_k=50,
    banned_card_ids=None,
    allowed_categories="ace_spec",
)
print("ACE SPEC only candidates:")
display(ace_only_df.head(50))
if hide_cid is not None:
    hit = ace_only_df[ace_only_df["Card ID"] == hide_cid]
    if len(hit):
        print("Hidden card ACE-only rank:", int(hit.iloc[0]["rank"]), "prob:", float(hit.iloc[0]["prob"]))
    else:
        print("Hidden card was not in ACE-only top candidates")

# %% [notebook cell 12]
# Replacement: 隠したカードを禁止して、代替候補を見る
banned = [hide_cid] if hide_cid is not None else []

print("自由補完候補 / Any-category replacement")
replacement_df = suggest_next_cards(partial, top_k=50, banned_card_ids=banned)
display(replacement_df.head(50))

print("ACE SPEC代替候補 / ACE SPEC replacement")
ace_replacement_df = suggest_next_cards(
    partial,
    top_k=50,
    banned_card_ids=banned,
    allowed_categories="ace_spec",
)
display(ace_replacement_df.head(50))

print("Trainer候補 / Trainer replacement")
trainer_replacement_df = suggest_next_cards(
    partial,
    top_k=50,
    banned_card_ids=banned,
    allowed_categories="trainer",
)
display(trainer_replacement_df.head(50))

# %% [notebook cell 13]
# 59枚→1枚なら、サンプリング生成より「候補列挙rerank」が向いている。
# 各候補を1枚ずつ足して、rule_score + win_score + generator_scoreで比較する。
print("One-slot rerank: any category")
one_slot_df, one_slot_decks = rerank_one_slot_candidates(
    partial,
    top_k_candidates=100,
    banned_card_ids=banned,
    allowed_categories=None,
    max_basic_energy_per_type=MAX_BASIC_ENERGY_PER_TYPE,
)
display(one_slot_df.head(20))

print("One-slot rerank: ACE SPEC only")
one_slot_ace_df, one_slot_ace_decks = rerank_one_slot_candidates(
    partial,
    top_k_candidates=100,
    banned_card_ids=banned,
    allowed_categories="ace_spec",
    max_basic_energy_per_type=MAX_BASIC_ENERGY_PER_TYPE,
)
display(one_slot_ace_df.head(20))

# 40枚→60枚など、複数枚を補完したいときはこちら。
# ここではpartialが59枚なので1枚だけ追加になり、候補が同じになりやすい点に注意。
print("Autoregressive completion to 60")
rerank_df, candidate_decks, histories = generate_and_rerank(
    partial,
    n_candidates=30,
    banned_card_ids=banned,
    target_size=60,
    temperature=0.9,
    top_k=30,
    max_basic_energy_per_type=MAX_BASIC_ENERGY_PER_TYPE,
)
display(rerank_df.head(10))

best_idx = int(rerank_df.iloc[0]["candidate"])
print("Best candidate:", best_idx)
display(deck_counter_df(candidate_decks[best_idx]))
print("Added cards:")
display(histories[best_idx])

# %% [notebook cell 14]
# =========================
# Optional: 40枚などの未完成デッキから60枚まで補完する例
# =========================
# 例: full_deckから先頭40枚だけを使うデモ。実際には自分でpartial_40を指定してOK。
# partial_40 = full_deck[:40]
# rerank40_df, decks40, histories40 = generate_and_rerank(
#     partial_40,
#     n_candidates=20,
#     target_size=60,
#     temperature=0.95,
#     top_k=40,
#     banned_card_ids=None,
# )
# display(rerank40_df.head(10))
# best40 = int(rerank40_df.iloc[0]["candidate"])
# display(deck_counter_df(decks40[best40]))
# display(histories40[best40])

# %% [notebook cell 16]
# =========================
# 6. Additional deck cases
# =========================
# ここを増やせば、他のデッキも同じ形式で一括比較できます。

DISPLAY_TOP_N = 30
RUN_AUTOREGRESSIVE_DEMO = True

# もともとのデッキ: アンフェアスタンプを入れるか考えていたFestival/Applin系
DECK_ITEMS_FESTIVAL_APPLIN = [
    # Pokémon / ポケモン
    ("カジッチュ", 4, "MC", "062/742"),
    ("カミッチュ", 4, "SV8a", "009/187"),
    ("サルノリ", 4, "SV8a", "006/187"),
    ("バチンキー", 4, "SV8a", "007/187"),
    ("ゴリランダー", 1, "SV6", "010/101"),
    ("トサキント", 1, "SV8a", "028/187"),
    ("アズマオウ", 1, "SV8a", "029/187"),
    ("コダック", 1, "M2a", "032/193"),
    ("シェイミ", 1, "MC", "039/742"),
    ("シガロコ", 1, "SV8a", "013/187"),
    ("ベラカス", 1, "SV8a", "014/187"),

    # Goods / グッズ
    ("なかよしポフィン", 4, "MC", "648/742"),
    ("ポケパッド", 4, "M3", "070/080"),
    ("むしとりセット", 4, "MC", "667/742"),
    ("せいなるはい", 1, "M2a", "150/193"),
    ("アンフェアスタンプ", 1, "MC", "633/742"),  # hide target

    # Pokémon Tool / ポケモンのどうぐ
    ("ふうせん", 1, "MC", "688/742"),
    ("ブレイブバングル", 2, "MC", "689/742"),

    # Supporter / サポート
    ("リーリエの決心", 4, "MC", "729/742"),
    ("ヒカリ", 2, "M2", "077/080"),
    ("スグリ", 1, "MC", "713/742"),
    ("ボスの指令", 2, "MC", "724/742"),
    ("からておうの稽古", 1, "MC", "704/742"),
    ("スイレンのお世話", 1, "MC", "712/742"),

    # Stadium / スタジアム
    ("お祭り会場", 4, "SV8a", "180/187"),

    # Energy / エネルギー
    ("基本草エネルギー", 5),
]

# 今回のデッキ: フーディン/超デッキ。既存ACE SPECとしてリッチエネルギーを隠す。
DECK_ITEMS_ALAKAZAM_PSYCHIC = [
    # Pokémon / ポケモン
    ("ケーシィ", 1, "SV8a", "057/187"),
    ("ケーシィ", 3, "M1S", "036/063"),
    ("ユンゲラー", 3, "M1S", "037/063"),
    ("フーディン", 3, "M1S", "071/063"),
    ("ノコッチ", 4, "SV9", "078/100"),
    ("ノココッチ", 3, "M-P", "048/M-P"),
    ("スピンロトム", 1, "M2a", "139/193"),
    ("シェイミ", 1, "SV9a", "006/063"),
    ("コダック", 1, "M2a", "032/193"),
    ("キチキギスex", 1, "MA", "003/043"),

    # Goods / グッズ
    ("なかよしポフィン", 4),
    ("ポケパッド", 4),
    ("ふしぎなアメ", 3),
    ("夜のタンカ", 1),
    ("ワンダーパッチ", 2),
    ("せいなるはい", 1),
    ("改造ハンマー", 2),
    ("スペシャルレッドカード", 1),

    # Pokémon Tool / ポケモンのどうぐ: 0

    # Supporter / サポート
    ("トウコ", 4),
    ("ヒカリ", 4),
    ("ボスの指令", 3),
    ("スイレンのお世話", 1),
    ("スグリ", 1),

    # Stadium / スタジアム
    ("バトルコロシアム", 4),

    # Energy / エネルギー
    ("基本超エネルギー", 2),
    ("テレパス超エネルギー", 1),
    ("リッチエネルギー", 1),  # hide target
]

DECK_CASES = [
    {
        "case_id": "festival_applin",
        "title": "Festival / Applin / Rillaboom deck",
        "deck_items": DECK_ITEMS_FESTIVAL_APPLIN,
        "hide_card": "アンフェアスタンプ",
    },
    {
        "case_id": "alakazam_psychic",
        "title": "Alakazam / Psychic deck",
        "deck_items": DECK_ITEMS_ALAKAZAM_PSYCHIC,
        "hide_card": "リッチエネルギー",
    },
]

print("deck cases:", [c["case_id"] for c in DECK_CASES])

# %% [notebook cell 17]
# =========================
# 7. Run one additional case
# =========================
from IPython.display import display, Markdown


def _rank_prob(df, cid):
    if cid is None or df is None or len(df) == 0 or "Card ID" not in df.columns:
        return None, None
    hit = df[df["Card ID"].astype(int) == int(cid)]
    if len(hit) == 0:
        return None, None
    return int(hit.iloc[0]["rank"]), float(hit.iloc[0]["prob"])


def _top_card(df):
    if df is None or len(df) == 0:
        return None, None, None
    r = df.iloc[0]
    return int(r.get("Card ID")), str(r.get("Card Name")), float(r.get("prob", np.nan))


def run_ace_replacement_case(case, display_top_n=30, run_autoregressive=True):
    case_id = case["case_id"]
    title = case["title"]
    deck_items = case["deck_items"]
    hide_card = case["hide_card"]

    display(Markdown(f"# {title}\n\ncase_id: `{case_id}`  \n隠すACE SPEC: **{hide_card}**"))

    full_deck, unresolved = expand_deck_items(deck_items, verbose=False)
    print("resolved deck size:", len(full_deck))
    print("unresolved:", unresolved)

    if unresolved:
        print("\n[WARN] 未解決カードがあります。候補検索を表示します。必要ならDECK_ITEMSを修正してください。")
        for item in unresolved:
            q = item[0]
            print("\nsearch suggestions for:", q)
            display(search_card(q, top_k=10))

    print("\nResolved deck counter:")
    display(deck_counter_df(full_deck))

    ace_cards_in_deck = [cid for cid in full_deck if "ace_spec" in card_groups(cid)]
    print("\nACE SPEC cards in resolved deck:")
    display(deck_counter_df(ace_cards_in_deck) if ace_cards_in_deck else pd.DataFrame())

    hide_cid = resolve_card(hide_card, verbose=True)
    print("hide_cid:", hide_cid, card_display_name(hide_cid) if hide_cid else None)

    partial = list(full_deck)
    if hide_cid is not None and hide_cid in partial:
        partial.remove(hide_cid)
    else:
        print("[WARN] hidden ACE SPEC card is not in resolved deck. partial=full_deck")

    print("partial size:", len(partial))
    if len(full_deck) != 60:
        print(f"[WARN] resolved deck size is {len(full_deck)}, not 60. Inference still runs, but results are based on the resolved subset.")
    if len(partial) != 59:
        print(f"[WARN] partial size is {len(partial)}, not 59. This is expected if there are unresolved cards.")

    # Reconstruction
    display(Markdown("## Reconstruction: hidden card included"))
    reconstruct_df = suggest_next_cards(partial, top_k=50, banned_card_ids=None)
    display(reconstruct_df.head(display_top_n))
    hidden_rank, hidden_prob = _rank_prob(reconstruct_df, hide_cid)
    print("Hidden card rank:", hidden_rank, "prob:", hidden_prob)

    # ACE-only reconstruction
    display(Markdown("## ACE SPEC only reconstruction"))
    ace_only_df = suggest_next_cards(
        partial,
        top_k=50,
        banned_card_ids=None,
        allowed_categories="ace_spec",
    )
    display(ace_only_df.head(display_top_n))
    hidden_ace_rank, hidden_ace_prob = _rank_prob(ace_only_df, hide_cid)
    print("Hidden card ACE-only rank:", hidden_ace_rank, "prob:", hidden_ace_prob)

    # Replacement suggestions
    banned = [hide_cid] if hide_cid is not None else []

    display(Markdown("## Replacement candidates: any category"))
    replacement_df = suggest_next_cards(partial, top_k=50, banned_card_ids=banned)
    display(replacement_df.head(display_top_n))

    display(Markdown("## Replacement candidates: ACE SPEC only"))
    ace_replacement_df = suggest_next_cards(
        partial,
        top_k=50,
        banned_card_ids=banned,
        allowed_categories="ace_spec",
    )
    display(ace_replacement_df.head(display_top_n))

    display(Markdown("## Replacement candidates: Trainer only"))
    trainer_replacement_df = suggest_next_cards(
        partial,
        top_k=50,
        banned_card_ids=banned,
        allowed_categories="trainer",
    )
    display(trainer_replacement_df.head(display_top_n))

    # One-slot rerank
    display(Markdown("## One-slot rerank: any category"))
    one_slot_df, one_slot_decks = rerank_one_slot_candidates(
        partial,
        top_k_candidates=100,
        banned_card_ids=banned,
        allowed_categories=None,
        max_basic_energy_per_type=MAX_BASIC_ENERGY_PER_TYPE,
    )
    display(one_slot_df.head(20))

    display(Markdown("## One-slot rerank: ACE SPEC only"))
    one_slot_ace_df, one_slot_ace_decks = rerank_one_slot_candidates(
        partial,
        top_k_candidates=100,
        banned_card_ids=banned,
        allowed_categories="ace_spec",
        max_basic_energy_per_type=MAX_BASIC_ENERGY_PER_TYPE,
    )
    display(one_slot_ace_df.head(20))

    rerank_df = pd.DataFrame()
    candidate_decks = []
    histories = []
    if run_autoregressive:
        display(Markdown("## Autoregressive completion to 60"))
        rerank_df, candidate_decks, histories = generate_and_rerank(
            partial,
            n_candidates=30,
            banned_card_ids=banned,
            target_size=60,
            temperature=0.9,
            top_k=30,
            max_basic_energy_per_type=MAX_BASIC_ENERGY_PER_TYPE,
        )
        display(rerank_df.head(10))
        if len(rerank_df):
            best_idx = int(rerank_df.iloc[0]["candidate"])
            print("Best candidate:", best_idx)
            display(deck_counter_df(candidate_decks[best_idx]))
            print("Added cards:")
            display(histories[best_idx])

    top_any_id, top_any_name, top_any_prob = _top_card(replacement_df)
    top_ace_id, top_ace_name, top_ace_prob = _top_card(ace_replacement_df)

    summary = {
        "case_id": case_id,
        "title": title,
        "resolved_size": len(full_deck),
        "partial_size": len(partial),
        "unresolved_count": len(unresolved),
        "hide_card": hide_card,
        "hide_card_id": hide_cid,
        "hidden_rank_all": hidden_rank,
        "hidden_prob_all": hidden_prob,
        "hidden_rank_ace_only": hidden_ace_rank,
        "hidden_prob_ace_only": hidden_ace_prob,
        "top_replacement_any": top_any_name,
        "top_replacement_any_prob": top_any_prob,
        "top_replacement_ace": top_ace_name,
        "top_replacement_ace_prob": top_ace_prob,
        "top_one_slot_any": str(one_slot_df.iloc[0]["added_card_name"]) if len(one_slot_df) else None,
        "top_one_slot_any_final_score": float(one_slot_df.iloc[0]["final_score"]) if len(one_slot_df) else None,
        "top_one_slot_ace": str(one_slot_ace_df.iloc[0]["added_card_name"]) if len(one_slot_ace_df) else None,
        "top_one_slot_ace_final_score": float(one_slot_ace_df.iloc[0]["final_score"]) if len(one_slot_ace_df) else None,
    }

    return {
        "summary": summary,
        "full_deck": full_deck,
        "partial": partial,
        "unresolved": unresolved,
        "reconstruct_df": reconstruct_df,
        "ace_only_df": ace_only_df,
        "replacement_df": replacement_df,
        "ace_replacement_df": ace_replacement_df,
        "trainer_replacement_df": trainer_replacement_df,
        "one_slot_df": one_slot_df,
        "one_slot_ace_df": one_slot_ace_df,
        "rerank_df": rerank_df,
        "candidate_decks": candidate_decks,
        "histories": histories,
    }

# %% [notebook cell 18]
# =========================
# 8. Run all additional cases and summarize
# =========================
case_results = {}
summary_rows = []

for case in DECK_CASES:
    result = run_ace_replacement_case(
        case,
        display_top_n=DISPLAY_TOP_N,
        run_autoregressive=RUN_AUTOREGRESSIVE_DEMO,
    )
    case_results[case["case_id"]] = result
    summary_rows.append(result["summary"])

summary_df = pd.DataFrame(summary_rows)
display(Markdown("# Summary / 追加2デッキ比較"))
display(summary_df)

# %% [notebook cell 19]
# =========================
# Optional: 40枚などの未完成デッキから60枚まで補完する例
# =========================
# 任意のcaseからpartial_40を作って試せます。
# 例: Festival/Applin deckの先頭40枚だけを使うデモ。
#
# full_deck = case_results["festival_applin"]["full_deck"]
# partial_40 = full_deck[:40]
# rerank40_df, decks40, histories40 = generate_and_rerank(
#     partial_40,
#     n_candidates=20,
#     target_size=60,
#     temperature=0.95,
#     top_k=40,
#     banned_card_ids=None,
#     max_basic_energy_per_type=MAX_BASIC_ENERGY_PER_TYPE,
# )
# display(rerank40_df.head(10))
# best40 = int(rerank40_df.iloc[0]["candidate"])
# display(deck_counter_df(decks40[best40]))
# display(histories40[best40])
