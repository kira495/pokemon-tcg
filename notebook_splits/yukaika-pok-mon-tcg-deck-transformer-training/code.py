# Extracted from yukaika__pok-mon-tcg-deck-transformer-training.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
# =========================
# 0. Config
# =========================
import os, re, json, math, random, zipfile, gzip, shutil, time
from pathlib import Path
from collections import Counter, defaultdict

import numpy as np
import pandas as pd

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader

SEED = 42
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

# Colab/Kaggleで今見えている日だけでOK。全部入れているなら 2026-06-16〜2026-06-22 にしてOK。
START_DATE = "2026-06-16"
END_DATE   = "2026-06-24"

# Kaggle inputに日別datasetが無い場合、kagglehubで取得を試す。
# Kaggle/ColabでネットワークとKaggle認証が有効なときだけ True にしてください。
ENABLE_KAGGLEHUB_DOWNLOAD = True
KAGGLEHUB_OWNER = "kaggle"
KAGGLEHUB_DOWNLOAD_DIR = Path("/kaggle/working/kagglehub_downloads") if Path("/kaggle/working").exists() else Path("./kagglehub_downloads")

# 読み込み制限。全件で重いときは小さくする。
MAX_JSON_FILES_PER_DATASET = None   # Noneで全件　previous 2000
MAX_DECK_SIDES_TOTAL = None        # Noneで全件 previous 30000

# Next-card model
NEXT_CARD_DECK_POOL_MODE = "winning_sides"  # "all_unique", "winning_sides", "high_winrate_unique"

# Next-card training task mix
# random_prefix: 10〜58枚程度から次カードを予測。40枚→60枚補完に効く。
# leave_one_out: 59枚から隠した1枚を復元。アンフェアスタンプのような1枚採用カード復元に効く。
# category_mask: ACE SPEC / Pokémon / Trainer / Energy / Tool など、カテゴリを選んで1枚隠す。
# short_prefix: 10〜30枚程度の短い部分デッキから補完。未完成デッキ補完に効く。
NEXT_CARD_TASK_MIX = {
    "random_prefix": 0.35,
    "leave_one_out": 0.30,
    "category_mask": 0.25,
    "short_prefix": 0.10,
}
SHORT_PREFIX_MIN = 10
SHORT_PREFIX_MAX = 30
CATEGORY_MASK_TARGETS = ["ace_spec", "pokemon", "trainer", "energy", "item", "supporter", "stadium", "tool"]

MIN_DECK_GAMES = 2
MIN_DECK_WINRATE = 0.55

# Card data language settings
# 特徴量は英語テキストの方が keyword feature と相性がよいので、通常は False 推奨。
USE_JP_CARD_DATA_FOR_FEATURES = False

# 予測結果・デッキ表の表示名は日本語にしたいなら True。
USE_JP_CARD_NAMES_FOR_DISPLAY = True

# Trueなら「日本語名 / 英語名」のように両方表示。
SHOW_BILINGUAL_NAMES = True

EMBEDDING_MODE = "hybrid"  # "random", "features", "hybrid" 
D_MODEL = 128
N_HEAD = 4
N_LAYERS = 2
DROPOUT = 0.1
MAX_PREFIX_LEN = 59
MIN_PREFIX_LEN = 3

TRAIN_SAMPLES_PER_EPOCH = 80000 #previous 40000
VALID_SAMPLES_PER_EPOCH = 12000 #previous 8000
BATCH_SIZE = 256
EPOCHS_NEXT = 8 # previous 6
LR_NEXT = 1.5e-3 #previous 2e-3

# Win-rate model
TRAIN_WINRATE_MODEL = True
EPOCHS_WIN = 8 #epoch_win 5
LR_WIN = 2e-3
WIN_BATCH_SIZE = 256

# Rerank用の代表相手デッキを保存する数
N_REFERENCE_OPPONENT_DECKS = 24

# Output
OUTPUT_DIR = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path("./outputs")
ARTIFACT_DIR = OUTPUT_DIR / "deck_transformer_artifacts"
ARTIFACT_DIR.mkdir(parents=True, exist_ok=True)

# Device
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
TRAIN_USE_AMP = (DEVICE.type == "cuda")
NUM_WORKERS = 2 if DEVICE.type == "cuda" else 0
PIN_MEMORY = (DEVICE.type == "cuda")

print("DEVICE:", DEVICE)
print("OUTPUT_DIR:", OUTPUT_DIR)
print("ARTIFACT_DIR:", ARTIFACT_DIR)

# %% [notebook cell 5]
# =========================
# 1. manifest.csv / daily dataset dirs を読む
# =========================
INPUT_ROOTS = [
    Path("/kaggle/input"),
    Path("/kaggle/input/datasets"),
    Path("/kaggle/input/datasets/organizations"),
    Path("/content"),
    Path("/content/drive/MyDrive"),
    Path("."),
]
INPUT_ROOTS = [p for p in INPUT_ROOTS if p.exists()]

DAILY_DIR_PATTERN = re.compile(r"pokemon-tcg-ai-battle-episodes-(\d{4}-\d{2}-\d{2})$")
DATE_PATTERN = re.compile(r"(\d{4}-\d{2}-\d{2})")

print("INPUT_ROOTS:")
for r in INPUT_ROOTS:
    print(" ", r)
print("ENABLE_KAGGLEHUB_DOWNLOAD:", ENABLE_KAGGLEHUB_DOWNLOAD)


def read_csv_safe(path: Path):
    try:
        return pd.read_csv(path)
    except Exception:
        return None


def daily_slug_from_date(date_str: str) -> str:
    return f"pokemon-tcg-ai-battle-episodes-{date_str}"


def expected_daily_manifest_from_date_range(start_date=START_DATE, end_date=END_DATE):
    if start_date is None or end_date is None:
        return pd.DataFrame(columns=["date", "daily_dataset_slug", "daily_dataset_url", "source_path"])
    dates = pd.date_range(start_date, end_date).strftime("%Y-%m-%d").tolist()
    rows = []
    for d in dates:
        slug = daily_slug_from_date(d)
        rows.append({
            "date": d,
            "daily_dataset_slug": slug,
            "daily_dataset_url": f"https://www.kaggle.com/datasets/{KAGGLEHUB_OWNER}/{slug}",
            "source_path": "",
        })
    return pd.DataFrame(rows)


def find_master_manifest():
    candidates = []
    for root in INPUT_ROOTS:
        if not root.exists():
            continue
        for p in root.rglob("manifest.csv"):
            df = read_csv_safe(p)
            if df is None:
                continue
            cols = set(df.columns)
            score = 0
            if "daily_dataset_slug" in cols:
                score += 10
            if "daily_dataset_url" in cols:
                score += 10
            if "date" in cols:
                score += 5
            candidates.append((score, p, df))

    print("\nManifest candidates checked:")
    for score, p, df in sorted(candidates, key=lambda x: -x[0])[:20]:
        print(f"  score={score:2d} rows={len(df):5d} path={p}")
        print(f"    cols={list(df.columns)}")

    valid = [(score, p, df) for score, p, df in candidates if score >= 10]
    if not valid:
        return None, None

    valid.sort(key=lambda x: (-x[0], len(x[2])))
    return valid[0][1], valid[0][2]


def infer_date_from_path_or_df(path: Path, df: pd.DataFrame | None = None):
    text = str(path)
    m = DATE_PATTERN.search(text)
    if m:
        return m.group(1)
    if df is not None and "create_time" in df.columns:
        try:
            s = str(df["create_time"].dropna().iloc[0])
            m = DATE_PATTERN.search(s)
            if m:
                return m.group(1)
        except Exception:
            pass
    return None


def find_daily_dataset_dirs():
    """
    /kaggle/input 等から日別datasetディレクトリを探す。
    通常名だけでなく、日別dataset内の episode manifest.csv からも親ディレクトリを拾う。
    """
    rows = []
    seen_paths = set()

    def add_dir(d: Path, date: str | None = None):
        if d is None or not d.exists() or not d.is_dir():
            return
        d = d.resolve()
        if str(d) in seen_paths:
            return
        name = d.name
        m = DAILY_DIR_PATTERN.search(name)
        date2 = date or (m.group(1) if m else None)
        if date2 is None:
            date2 = infer_date_from_path_or_df(d)
        if date2 is None:
            return
        slug = daily_slug_from_date(date2)
        rows.append({
            "date": date2,
            "daily_dataset_slug": slug,
            "daily_dataset_url": f"https://www.kaggle.com/datasets/{KAGGLEHUB_OWNER}/{slug}",
            "source_path": str(d),
        })
        seen_paths.add(str(d))

    for root in INPUT_ROOTS:
        if not root.exists():
            continue

        # 1) ディレクトリ名がslugそのもの
        for d in root.rglob("pokemon-tcg-ai-battle-episodes-*"):
            if d.is_dir():
                add_dir(d)

        # 2) 日別dataset内のmanifest.csv。episode_id/create_time列なら、その親がデータ本体。
        for p in root.rglob("manifest.csv"):
            df = read_csv_safe(p)
            if df is None:
                continue
            cols = set(df.columns)
            if {"episode_id", "create_time", "size_bytes"}.issubset(cols):
                add_dir(p.parent, infer_date_from_path_or_df(p, df))

    df = pd.DataFrame(rows)
    if len(df) == 0:
        return df
    return (df.drop_duplicates(subset=["date", "daily_dataset_slug", "source_path"])
              .sort_values(["date", "source_path"])
              .reset_index(drop=True))


def attach_local_source_paths(manifest_df: pd.DataFrame, local_dirs_df: pd.DataFrame):
    manifest_df = manifest_df.copy()
    if "source_path" not in manifest_df.columns:
        manifest_df["source_path"] = ""
    if local_dirs_df is None or len(local_dirs_df) == 0:
        return manifest_df

    by_slug = (local_dirs_df.drop_duplicates("daily_dataset_slug")
                            .set_index("daily_dataset_slug")["source_path"].to_dict())
    by_date = (local_dirs_df.drop_duplicates("date")
                            .set_index("date")["source_path"].to_dict())

    new_paths = []
    for _, row in manifest_df.iterrows():
        current = str(row.get("source_path", "") or "")
        if current and Path(current).exists():
            new_paths.append(current)
            continue
        slug = str(row.get("daily_dataset_slug", "") or "")
        date = str(row.get("date", "") or "")
        new_paths.append(by_slug.get(slug, by_date.get(date, "")))
    manifest_df["source_path"] = new_paths
    return manifest_df


local_dirs = find_daily_dataset_dirs()
print("\nLocal daily dataset dirs found:", len(local_dirs))
if len(local_dirs):
    display(local_dirs[["date", "daily_dataset_slug", "source_path"]].head(30))

manifest_path, manifest = find_master_manifest()

if manifest is not None:
    print("\n[OK] master manifest found:", manifest_path)
    if "date" not in manifest.columns:
        def infer_date(row):
            text = " ".join(str(row.get(c, "")) for c in manifest.columns)
            m = DATE_PATTERN.search(text)
            return m.group(1) if m else None
        manifest["date"] = manifest.apply(infer_date, axis=1)
    if "daily_dataset_slug" not in manifest.columns:
        def infer_slug(row):
            text = " ".join(str(row.get(c, "")) for c in manifest.columns)
            m = re.search(r"pokemon-tcg-ai-battle-episodes-\d{4}-\d{2}-\d{2}", text)
            return m.group(0) if m else daily_slug_from_date(str(row.get("date")))
        manifest["daily_dataset_slug"] = manifest.apply(infer_slug, axis=1)
    if "daily_dataset_url" not in manifest.columns:
        manifest["daily_dataset_url"] = manifest["daily_dataset_slug"].map(lambda s: f"https://www.kaggle.com/datasets/{KAGGLEHUB_OWNER}/{s}")
    manifest = attach_local_source_paths(manifest, local_dirs)

else:
    print("\n[WARN] master manifest not found.")
    print("[INFO] Fallback: expected date range is used; local dirs are attached when found.")
    manifest = expected_daily_manifest_from_date_range(START_DATE, END_DATE)
    manifest = attach_local_source_paths(manifest, local_dirs)

manifest["date"] = manifest["date"].astype(str)
manifest = manifest[manifest["date"].notna()].copy()

if START_DATE is not None:
    manifest = manifest[manifest["date"] >= START_DATE]
if END_DATE is not None:
    manifest = manifest[manifest["date"] <= END_DATE]

manifest = manifest.sort_values("date").reset_index(drop=True)

print("\nSelected daily datasets:")
display_cols = [c for c in ["date", "daily_dataset_slug", "daily_dataset_url", "source_path"] if c in manifest.columns]
display(manifest[display_cols].head(30))
print("rows:", len(manifest))

if START_DATE is not None and END_DATE is not None:
    found_local_dates = set(local_dirs["date"]) if len(local_dirs) else set()
    wanted_dates = pd.date_range(START_DATE, END_DATE).strftime("%Y-%m-%d").tolist()
    missing_local_dates = [d for d in wanted_dates if d not in found_local_dates]
    if missing_local_dates:
        print("\n[WARN] Dates not found locally:")
        print(missing_local_dates)
        if ENABLE_KAGGLEHUB_DOWNLOAD:
            print("ENABLE_KAGGLEHUB_DOWNLOAD=True なので、次セルでkagglehub取得を試します。")
        else:
            print("ローカルに無い日も読みたい場合は、inputに追加するか ENABLE_KAGGLEHUB_DOWNLOAD=True にしてください。")

# %% [notebook cell 6]
# =========================
# 2. daily dataset の実体パスを解決する
# =========================

def kaggle_dataset_handle_from_row(row):
    """daily_dataset_urlまたはslugから kagglehub 用の owner/dataset handle を作る。"""
    url = str(row.get("daily_dataset_url", "") or "").strip()
    slug = str(row.get("daily_dataset_slug", "") or "").strip()

    m = re.search(r"kaggle\.com/datasets/([^/]+/[^/?#]+)", url)
    if m:
        return m.group(1)

    if slug:
        return f"{KAGGLEHUB_OWNER}/{slug}"
    return ""


def try_kagglehub_download(row):
    if not ENABLE_KAGGLEHUB_DOWNLOAD:
        return None

    handle = kaggle_dataset_handle_from_row(row)
    if not handle:
        return None

    KAGGLEHUB_DOWNLOAD_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[kagglehub] downloading: {handle}")

    try:
        import kagglehub
    except Exception as e:
        print("[kagglehub] import failed:", repr(e))
        print("Colabなら `!pip install -q kagglehub` と Kaggle認証を確認してください。")
        return None

    try:
        path = Path(kagglehub.dataset_download(handle))
        if path.exists():
            print(f"[kagglehub] downloaded to: {path}")
            return path
    except Exception as e:
        print(f"[kagglehub] download failed for {handle}: {repr(e)}")
        print("Kaggle/Colabのネットワーク、Kaggle認証、datasetの公開状態を確認してください。")
    return None


def find_dataset_dir_for_slug_or_date(slug: str, date: str):
    """パス名・manifest.csvの親ディレクトリから、日別datasetをかなり強めに探す。"""
    slug = str(slug or "")
    date = str(date or "")

    candidate_paths = []
    for root in INPUT_ROOTS:
        candidate_paths += [
            root / slug,
            root / "datasets" / "organizations" / KAGGLEHUB_OWNER / slug,
            root / KAGGLEHUB_OWNER / slug,
        ]
    for p in candidate_paths:
        if p.exists() and p.is_dir():
            return p

    for root in INPUT_ROOTS:
        if not root.exists():
            continue

        if slug:
            hits = [h for h in root.rglob(slug) if h.is_dir()]
            if hits:
                return hits[0]

        if date:
            # ディレクトリ名に日付を含むもの
            hits = [h for h in root.rglob(f"*{date}*") if h.is_dir()]
            if hits:
                # manifest.csvを持つディレクトリを優先
                hits_sorted = sorted(hits, key=lambda h: (not (h / "manifest.csv").exists(), len(str(h))))
                return hits_sorted[0]

            # episode manifest.csvから親dirを拾う
            for p in root.rglob("manifest.csv"):
                if date not in str(p):
                    continue
                df = read_csv_safe(p)
                if df is not None and {"episode_id", "create_time", "size_bytes"}.issubset(set(df.columns)):
                    return p.parent

    return None


def resolve_daily_dataset_path(row):
    source_path = str(row.get("source_path", "") or "")
    if source_path:
        p = Path(source_path)
        if p.exists() and p.is_dir():
            return p

    slug = str(row.get("daily_dataset_slug", "") or "").strip()
    date = str(row.get("date", "") or "").strip()

    p = find_dataset_dir_for_slug_or_date(slug, date)
    if p is not None:
        return p

    return try_kagglehub_download(row)


print("ENABLE_KAGGLEHUB_DOWNLOAD:", ENABLE_KAGGLEHUB_DOWNLOAD)
resolved = []
for _, row in manifest.iterrows():
    p = resolve_daily_dataset_path(row)
    date = row["date"]
    slug = str(row.get("daily_dataset_slug", "") or "")
    if p is None:
        print(f"[MISS] date={date} slug={slug}")
        continue
    print(f"[OK] date={date} slug={slug} path={p}")
    resolved.append({"date": date, "slug": slug, "path": p})

if not resolved:
    print("\n[DEBUG] /kaggle/input に見える上位ディレクトリ:")
    root = Path("/kaggle/input")
    if root.exists():
        for p in sorted([x for x in root.iterdir() if x.is_dir()])[:50]:
            print(" ", p)
    raise RuntimeError(
        "読むデータがありません。日別datasetディレクトリを追加するか、"
        "ENABLE_KAGGLEHUB_DOWNLOAD=True を試してください。"
    )
print("resolved datasets:", len(resolved))

# %% [notebook cell 8]
# =========================
# 3. JSON / ZIP reader and deck extraction
# =========================
def is_60_card_deck(x):
    return isinstance(x, list) and len(x) == 60 and all(str(c).isdigit() for c in x)


def extract_initial_decks_from_battle(battle):
    """Return two rows: player0 perspective and player1 perspective."""
    steps = battle.get("steps", [])
    deck0 = deck1 = None

    # Most logs have decks in steps[1][p]['action'].
    for step in steps[:8]:
        if not isinstance(step, list) or len(step) < 2:
            continue
        actions = []
        ok = True
        for p in [0, 1]:
            obj = step[p]
            act = obj.get("action") if isinstance(obj, dict) else None
            if is_60_card_deck(act):
                actions.append([int(c) for c in act])
            else:
                ok = False
                break
        if ok:
            deck0, deck1 = actions
            break

    if deck0 is None or deck1 is None:
        return []

    rewards = battle.get("rewards", battle.get("reward", None))
    rows = []
    for p, (my_deck, opp_deck) in enumerate([(deck0, deck1), (deck1, deck0)]):
        my_reward = opp_reward = None
        win = None
        if isinstance(rewards, list) and len(rewards) >= 2:
            my_reward = rewards[p]
            opp_reward = rewards[1 - p]
            try:
                if my_reward is not None and opp_reward is not None:
                    win = int(float(my_reward) > float(opp_reward))
            except Exception:
                win = None
        rows.append({
            "player": p,
            "deck": my_deck,
            "opp_deck": opp_deck,
            "win": win,
            "my_reward": my_reward,
            "opp_reward": opp_reward,
        })
    return rows


def iter_battles_from_path(root: Path, max_json_files=None):
    """Yield (filename, battle_json) from .json or .zip under root."""
    seen = 0
    # Direct json/gz json
    for p in root.rglob("*"):
        if max_json_files is not None and seen >= max_json_files:
            return
        if not p.is_file():
            continue
        suffix = p.suffix.lower()
        try:
            if suffix == ".json":
                with open(p, "r", encoding="utf-8") as f:
                    yield str(p), json.load(f)
                seen += 1
            elif suffix == ".gz" and p.name.endswith(".json.gz"):
                with gzip.open(p, "rt", encoding="utf-8") as f:
                    yield str(p), json.load(f)
                seen += 1
            elif suffix == ".zip":
                with zipfile.ZipFile(p) as z:
                    for name in z.namelist():
                        if max_json_files is not None and seen >= max_json_files:
                            return
                        if not name.endswith(".json"):
                            continue
                        with z.open(name) as f:
                            yield f"{p}!{name}", json.loads(f.read().decode("utf-8"))
                        seen += 1
        except Exception as e:
            # broken json/zip is skipped
            continue

rows = []
json_seen_total = 0
for src in resolved:
    date, slug, path = src["date"], src["slug"], src["path"]
    local_json = 0
    local_deck_sides = 0
    print(f"[source] date={date} slug={slug} path={path}")
    for fname, battle in iter_battles_from_path(path, max_json_files=MAX_JSON_FILES_PER_DATASET):
        json_seen_total += 1
        local_json += 1
        deck_rows = extract_initial_decks_from_battle(battle)
        for r in deck_rows:
            r.update({"date": date, "slug": slug, "battle_file": fname})
            rows.append(r)
            local_deck_sides += 1
        if MAX_DECK_SIDES_TOTAL is not None and len(rows) >= MAX_DECK_SIDES_TOTAL:
            break
    print(f"  json={local_json}, deck_sides={local_deck_sides}")
    if MAX_DECK_SIDES_TOTAL is not None and len(rows) >= MAX_DECK_SIDES_TOTAL:
        print("[limit] MAX_DECK_SIDES_TOTAL reached")
        break

deck_df = pd.DataFrame(rows)
if len(deck_df) == 0:
    raise RuntimeError("No decks extracted. JSON structure may be different.")

deck_df["deck_key"] = deck_df["deck"].apply(lambda x: tuple(sorted(map(int, x))))
deck_df["opp_deck_key"] = deck_df["opp_deck"].apply(lambda x: tuple(sorted(map(int, x))))
print("deck_df:", deck_df.shape)
print("json_seen_total:", json_seen_total)
print("unique decks:", deck_df["deck_key"].nunique())
print("win value counts:")
print(deck_df["win"].value_counts(dropna=False))
display(deck_df.head())

# %% [notebook cell 10]
# =========================
# 4. Card metadata / features with JP/EN switch
# =========================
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
    """Find EN_Card_Data.csv or JP_Card_Data*.csv from Kaggle/Colab/local paths."""
    lang = str(lang).upper()
    patterns = ["EN_Card_Data.csv"] if lang == "EN" else ["JP_Card_Data.csv", "JP_Card_Data*.csv"]
    candidates = []
    roots = INPUT_ROOTS + [Path("/mnt/data"), Path("/content"), Path("/content/drive/MyDrive")]
    for root in roots:
        if not root.exists():
            continue
        for pat in patterns:
            candidates += list(root.rglob(pat))

    # Exclude checkpoint/hidden files
    candidates = [p for p in candidates if p.is_file() and ".ipynb_checkpoints" not in str(p)]
    if not candidates:
        return None

    # Prefer competition files, then shorter paths. For JP, exact JP_Card_Data.csv is preferred.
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
    """Return a DataFrame with standard English column names, regardless of JP/EN source."""
    if path is None:
        return pd.DataFrame(columns=STANDARD_CARD_COLUMNS)

    df = pd.read_csv(path)
    lang = str(lang).upper()

    if lang == "JP":
        df = df.rename(columns=JP_TO_STANDARD_COLUMNS)

    for col in STANDARD_CARD_COLUMNS:
        if col not in df.columns:
            df[col] = ""

    df = df[STANDARD_CARD_COLUMNS].copy()
    df["Card ID"] = pd.to_numeric(df["Card ID"], errors="coerce")
    df = df[df["Card ID"].notna()].copy()
    df["Card ID"] = df["Card ID"].astype(int)

    # Keep raw language label for debugging.
    df["__source_lang"] = lang
    df["__source_path"] = str(path)
    return df


FEATURE_CARD_LANG = "JP" if USE_JP_CARD_DATA_FOR_FEATURES else "EN"
DISPLAY_CARD_LANG = "JP" if USE_JP_CARD_NAMES_FOR_DISPLAY else "EN"

FEATURE_CARD_DATA_PATH = find_card_data_path(FEATURE_CARD_LANG)
DISPLAY_CARD_DATA_PATH = find_card_data_path(DISPLAY_CARD_LANG)
EN_CARD_DATA_PATH = find_card_data_path("EN")
JP_CARD_DATA_PATH = find_card_data_path("JP")

print("FEATURE_CARD_LANG:", FEATURE_CARD_LANG, "path:", FEATURE_CARD_DATA_PATH)
print("DISPLAY_CARD_LANG:", DISPLAY_CARD_LANG, "path:", DISPLAY_CARD_DATA_PATH)
print("EN_CARD_DATA_PATH:", EN_CARD_DATA_PATH)
print("JP_CARD_DATA_PATH:", JP_CARD_DATA_PATH)

card_df = canonicalize_card_df(FEATURE_CARD_DATA_PATH, FEATURE_CARD_LANG)
card_display_df = canonicalize_card_df(DISPLAY_CARD_DATA_PATH, DISPLAY_CARD_LANG)
card_en_df = canonicalize_card_df(EN_CARD_DATA_PATH, "EN")
card_jp_df = canonicalize_card_df(JP_CARD_DATA_PATH, "JP")

if len(card_df) == 0 and len(card_en_df):
    print("[WARN] feature card data not found. Falling back to EN card data.")
    card_df = card_en_df.copy()

if len(card_display_df) == 0:
    print("[WARN] display card data not found. Falling back to feature card data.")
    card_display_df = card_df.copy()

def make_name_map(df):
    if df is None or len(df) == 0:
        return {}
    return (df.drop_duplicates("Card ID")
              .set_index("Card ID")["Card Name"]
              .fillna("")
              .astype(str)
              .to_dict())

card_name_feature = make_name_map(card_df)
card_name_display = make_name_map(card_display_df)
card_name_en = make_name_map(card_en_df)
card_name_jp = make_name_map(card_jp_df)

# Backward-compatible display map used by the rest of the notebook.
card_name = card_name_display if card_name_display else card_name_feature

def card_display_name(cid, bilingual=SHOW_BILINGUAL_NAMES):
    cid = int(cid)
    jp = card_name_jp.get(cid, "")
    en = card_name_en.get(cid, "")
    disp = card_name_display.get(cid, "") or card_name_feature.get(cid, "") or str(cid)

    if not bilingual:
        return disp

    if DISPLAY_CARD_LANG == "JP":
        if jp and en and jp != en:
            return f"{jp} / {en}"
        return jp or en or disp
    else:
        if en and jp and en != jp:
            return f"{en} / {jp}"
        return en or jp or disp

def display_card(cid):
    cid = int(cid)
    return f"{cid}: {card_display_name(cid)}"

print("feature card rows:", len(card_df), "unique:", card_df["Card ID"].nunique() if len(card_df) else 0)
print("display card rows:", len(card_display_df), "unique:", card_display_df["Card ID"].nunique() if len(card_display_df) else 0)
print("sample:", [display_card(cid) for cid in sorted(list(set(card_df["Card ID"].head(5))))] if len(card_df) else [])

# %% [notebook cell 11]
# =========================
# 5. Build vocab from observed decks + card data
# =========================
observed_ids = set()
for d in deck_df["deck"].tolist() + deck_df["opp_deck"].tolist():
    observed_ids.update(map(int, d))
if len(card_df):
    observed_ids.update(map(int, card_df["Card ID"].unique()))

PAD_TOKEN = 0
card_ids_sorted = sorted(observed_ids)
card_id_to_token = {cid: i + 1 for i, cid in enumerate(card_ids_sorted)}
token_to_card_id = {i + 1: cid for i, cid in enumerate(card_ids_sorted)}
NUM_TOKENS = len(card_id_to_token) + 1

print("NUM_TOKENS:", NUM_TOKENS, "cards:", len(card_id_to_token))

# %% [notebook cell 12]
# =========================
# 6. Card feature table
# =========================
def safe_str(x):
    if pd.isna(x):
        return ""
    return str(x).strip()


def parse_num(x, default=0.0):
    s = safe_str(x)
    m = re.search(r"\d+", s)
    return float(m.group()) if m else default


def parse_cost_total(x):
    """Rough energy cost count for EN like {G}● and JP like 草●."""
    s = safe_str(x)
    if not s or s.lower() == "n/a":
        return 0.0

    brace = len(re.findall(r"\{[^}]+\}", s))
    dots = s.count("●")

    # JP cost often looks like 草● / 草炎 / 無無無 / 竜 etc.
    jp_energy_chars = ["草", "炎", "水", "雷", "超", "闘", "悪", "鋼", "無", "竜", "妖", "虹"]
    jp_count = sum(s.count(ch) for ch in jp_energy_chars)

    # If EN braces exist, do not double count symbols inside braces.
    if brace > 0:
        return float(brace + dots)
    return float(jp_count + dots)


def one_hot(value, classes):
    value = safe_str(value)
    vec = [0.0] * (len(classes) + 1)
    if value in classes:
        vec[classes.index(value)] = 1.0
    else:
        vec[-1] = 1.0
    return vec


def infer_supertype(stage, name="", category="", rule=""):
    """Infer broad card class: Pokémon / Trainer / Energy.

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

    # 1) Stage/type column が明示する Trainer subtype を最優先。
    #    Pokémon Tool は名前に Pokémon を含むが、カード種別としては Trainer。
    trainer_stage_markers = [
        "item", "supporter", "stadium", "pokemon tool", "tool",
        "グッズ", "サポート", "サポーター", "スタジアム", "ポケモンのどうぐ", "どうぐ",
    ]
    if any(m in sl for m in trainer_stage_markers):
        return "Trainer"

    # 2) Stage/type column が Energy を示す場合のみ Energy。
    #    name に Energy が含まれるだけでは Energy にしない。
    if (
        "basic energy" in sl or "special energy" in sl
        or s in ["基本エネルギー", "特殊エネルギー"]
        or (cl == "energy")
    ):
        return "Energy"

    # 3) Trainer's Pokémon は Pokémon。
    if "trainer's pokemon" in cl or "トレーナーのポケモン" in c:
        return "Pokémon"

    # 4) Stage/type column が Pokémon を示すなら Pokémon。
    if "pokemon" in sl or "ポケモン" in s:
        return "Pokémon"

    # 5) Category の広義ラベル。
    if cl in ["pokemon", "pokémon"]:
        return "Pokémon"
    if cl == "energy":
        return "Energy"
    if cl == "trainer" or "trainer" in cl or "トレーナー" in c:
        return "Trainer"

    # 6) Rule だけ ACE SPEC で stage が空なら多くは Trainer。ただし通常はstageで判定済み。
    if "ace spec" in rl:
        return "Trainer"

    # 7) 最後の保険: 名前から基本/特殊エネルギーだけ拾う。
    if (
        nl.startswith("basic ") and "energy" in nl
        or nl.startswith("special ") and "energy" in nl
        or n.startswith("基本") and "エネルギー" in n
        or n.startswith("特殊") and "エネルギー" in n
    ):
        return "Energy"

    # If not Pokémon/Energy, most remaining rows in this CSV are Trainers.
    return "Trainer"


def infer_subcategory(stage, category="", supertype=""):
    """Keep the useful subtype label, e.g. Item / Supporter / Pokémon Tool.

    Trainer's Pokémon / トレーナーのポケモン は broad category としては Pokémon だが、
    Subcategory にはそのラベルを残す。
    """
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


def build_card_feature_table(card_df, card_id_to_token):
    if len(card_df) == 0:
        return torch.zeros((len(card_id_to_token) + 1, 1), dtype=torch.float32)

    df = card_df.copy()
    df["Card ID"] = df["Card ID"].astype(int)
    rows_by_id = {int(cid): g for cid, g in df.groupby("Card ID")}

    stages = sorted(df["Stage (Pokémon)/Type (Energy and Trainer)"].fillna("").astype(str).unique())
    rules = sorted(df["Rule"].fillna("").astype(str).unique())
    categories = sorted(df["Category"].fillna("").astype(str).unique())

    type_values = []
    for col in ["Type", "Weakness", "Resistance (Type)"]:
        if col in df.columns:
            type_values += df[col].dropna().astype(str).str.strip().tolist()

    # Include common EN and JP symbols so feature semantics are stable.
    type_values += [
        "{G}", "{R}", "{W}", "{L}", "{P}", "{F}", "{D}", "{M}", "{C}", "竜", "{N}", "{Y}",
        "草", "炎", "水", "雷", "超", "闘", "悪", "鋼", "無"
    ]
    pokemon_types = sorted(set([x for x in type_values if x and x.lower() != "nan"]))

    # EN + JP keyword tags. These are intentionally simple and lightweight.
    effect_keywords = [
        # EN
        "draw", "search", "deck", "discard", "attach", "energy", "bench", "evolve",
        "switch", "heal", "damage counter", "poison", "burn", "paralyzed", "asleep", "confused",
        "knock", "prize", "retreat", "supporter", "item", "stadium", "tool", "shuffle",
        "basic", "evolution", "ex", "tera", "active", "opponent", "during your next turn",
        "prevent", "can't attack", "more damage", "weakness", "resistance",
        # JP
        "引く", "山札", "選び", "手札", "トラッシュ", "つける", "エネルギー", "ベンチ", "進化",
        "入れ替える", "回復", "ダメカン", "どく", "やけど", "マヒ", "ねむり", "こんらん",
        "きぜつ", "サイド", "にげる", "サポート", "グッズ", "スタジアム", "どうぐ", "切る",
        "たね", "2進化", "ex", "テラスタル", "バトル場", "相手", "次の番", "受けない",
        "ワザが使えない", "ダメージ追加", "弱点", "抵抗力"
    ]

    def extract_one(cid):
        g = rows_by_id.get(int(cid))
        if g is None or len(g) == 0:
            return None
        first = g.iloc[0]
        feat = []
        feat += one_hot(first.get("Stage (Pokémon)/Type (Energy and Trainer)", ""), stages)
        feat += one_hot(first.get("Rule", ""), rules)
        feat += one_hot(first.get("Category", ""), categories)
        feat += one_hot(first.get("Type", ""), pokemon_types)
        feat += one_hot(first.get("Weakness", ""), pokemon_types)
        feat += one_hot(first.get("Resistance (Type)", ""), pokemon_types)
        feat += [
            np.clip(parse_num(first.get("HP", 0)) / 400.0, 0, 1),
            np.clip(parse_num(first.get("Retreat", 0)) / 5.0, 0, 1),
        ]
        damages = [parse_num(x, 0) for x in g.get("Damage", pd.Series([], dtype=str)).fillna("")]
        costs = [parse_cost_total(x) for x in g.get("Cost", pd.Series([], dtype=str)).fillna("")]
        feat += [
            np.clip((max(damages) if damages else 0) / 400.0, 0, 1),
            np.clip((max(costs) if costs else 0) / 5.0, 0, 1),
            np.clip((float(np.mean(costs)) if costs else 0) / 5.0, 0, 1),
            np.clip(len(g) / 4.0, 0, 1),
        ]
        text = " ".join(g.get("Effect Explanation", pd.Series([], dtype=str)).fillna("").astype(str)).lower()
        feat += [1.0 if kw.lower() in text else 0.0 for kw in effect_keywords]
        return np.asarray(feat, dtype=np.float32)

    sample = None
    for cid in rows_by_id.keys():
        sample = extract_one(cid)
        if sample is not None:
            break

    feature_dim = len(sample) if sample is not None else 1
    mat = np.zeros((len(card_id_to_token) + 1, feature_dim), dtype=np.float32)
    missing = 0
    for cid, tok in card_id_to_token.items():
        f = extract_one(cid)
        if f is None:
            missing += 1
            continue
        mat[tok] = f

    print("card feature matrix:", mat.shape, "missing:", missing)
    return torch.tensor(mat, dtype=torch.float32)


card_feature_tensor = build_card_feature_table(card_df, card_id_to_token)

# Basic energy / ACE SPEC metadata
basic_energy_ids = set()
ace_spec_ids = set()
card_meta_rows = []

# For metadata, use feature df for model-oriented columns and display df for names/collection labels.
feature_first = card_df.drop_duplicates("Card ID").set_index("Card ID") if len(card_df) else pd.DataFrame()
display_first = card_display_df.drop_duplicates("Card ID").set_index("Card ID") if len(card_display_df) else pd.DataFrame()

for cid in sorted(card_id_to_token.keys()):
    cid = int(cid)

    feat = feature_first.loc[cid] if len(feature_first) and cid in feature_first.index else pd.Series(dtype=object)
    disp = display_first.loc[cid] if len(display_first) and cid in display_first.index else pd.Series(dtype=object)

    name_feature = safe_str(feat.get("Card Name", ""))
    name_display = safe_str(disp.get("Card Name", "")) or card_display_name(cid, bilingual=False)
    name_en = card_name_en.get(cid, "")
    name_jp = card_name_jp.get(cid, "")

    stage = safe_str(feat.get("Stage (Pokémon)/Type (Energy and Trainer)", ""))
    rule = safe_str(feat.get("Rule", ""))
    raw_category = safe_str(feat.get("Category", ""))
    typ = safe_str(feat.get("Type", ""))
    supertype = infer_supertype(stage, name_feature or name_display, raw_category, rule)
    subcategory = infer_subcategory(stage, raw_category, supertype)

    exp = safe_str(disp.get("Expansion", "")) or safe_str(feat.get("Expansion", ""))
    colno = safe_str(disp.get("Collection No.", "")) or safe_str(feat.get("Collection No.", ""))

    # Multilingual expansion/collection if available.
    exp_en = safe_str(card_en_df.drop_duplicates("Card ID").set_index("Card ID").loc[cid].get("Expansion", "")) if len(card_en_df) and cid in set(card_en_df["Card ID"]) else ""
    col_en = safe_str(card_en_df.drop_duplicates("Card ID").set_index("Card ID").loc[cid].get("Collection No.", "")) if len(card_en_df) and cid in set(card_en_df["Card ID"]) else ""
    exp_jp = safe_str(card_jp_df.drop_duplicates("Card ID").set_index("Card ID").loc[cid].get("Expansion", "")) if len(card_jp_df) and cid in set(card_jp_df["Card ID"]) else ""
    col_jp = safe_str(card_jp_df.drop_duplicates("Card ID").set_index("Card ID").loc[cid].get("Collection No.", "")) if len(card_jp_df) and cid in set(card_jp_df["Card ID"]) else ""

    is_basic_energy = (
        supertype == "Energy"
        and (
            "basic" in name_feature.lower()
            or "basic" in stage.lower()
            or "基本" in name_display
            or "基本" in name_jp
            or "基本" in stage
        )
    )
    is_ace_spec = ("ace" in rule.lower()) or ("ACE SPEC" in name_feature.upper()) or ("ACE SPEC" in name_display.upper())

    if is_basic_energy:
        basic_energy_ids.add(cid)
    if is_ace_spec:
        ace_spec_ids.add(cid)

    card_meta_rows.append({
        "Card ID": cid,
        # Backward compatible display column:
        "Card Name": card_display_name(cid, bilingual=False),
        "Display Name": card_display_name(cid, bilingual=SHOW_BILINGUAL_NAMES),
        "Card Name EN": name_en,
        "Card Name JP": name_jp,
        "Feature Card Name": name_feature,
        "Category": supertype,        # backward compatible: Pokémon / Energy / Trainer
        "Supertype": supertype,
        "Subcategory": subcategory,
        "Rule": rule,
        "Stage": stage,
        "Type": typ,
        "Expansion": exp,
        "Collection No.": colno,
        "Expansion EN": exp_en,
        "Collection No. EN": col_en,
        "Expansion JP": exp_jp,
        "Collection No. JP": col_jp,
        "is_basic_energy": is_basic_energy,
        "is_ace_spec": is_ace_spec,
    })

card_meta = pd.DataFrame(card_meta_rows)
print("basic_energy_ids:", len(basic_energy_ids), "ace_spec_ids:", len(ace_spec_ids))

# Quick sanity check for Pokémon Tool cards: they should be Trainer, not Pokémon.
_check_names = ["Brave Bangle", "Air Balloon", "ブレイブバングル", "ふうせん", "Unfair Stamp", "アンフェアスタンプ"]
_check = card_meta[
    card_meta[["Display Name", "Card Name EN", "Card Name JP", "Feature Card Name"]]
    .astype(str)
    .apply(lambda row: any(name in " ".join(row.values) for name in _check_names), axis=1)
]
if len(_check):
    display(_check[["Card ID", "Display Name", "Category", "Supertype", "Subcategory", "Rule", "Stage"]].drop_duplicates())

display(card_meta.head())

# %% [notebook cell 14]
# =========================
# 7. Build deck pool for next-card training
# =========================
def choose_next_card_decks(deck_df):
    if NEXT_CARD_DECK_POOL_MODE == "all_unique":
        src = deck_df.drop_duplicates("deck_key")
    elif NEXT_CARD_DECK_POOL_MODE == "winning_sides":
        src = deck_df[deck_df["win"] == 1].copy()
        if len(src) < 10:
            print("[WARN] too few winning sides. fallback to all_unique")
            src = deck_df.drop_duplicates("deck_key")
    elif NEXT_CARD_DECK_POOL_MODE == "high_winrate_unique":
        tmp = deck_df[deck_df["win"].notna()].copy()
        agg = tmp.groupby("deck_key").agg(
            games=("win", "size"), wins=("win", "sum"), sample_deck=("deck", "first")
        ).reset_index()
        agg["win_rate"] = agg["wins"] / agg["games"].clip(lower=1)
        good_keys = set(agg[(agg["games"] >= MIN_DECK_GAMES) & (agg["win_rate"] >= MIN_DECK_WINRATE)]["deck_key"])
        src = deck_df[deck_df["deck_key"].isin(good_keys)].drop_duplicates("deck_key")
        if len(src) < 10:
            print("[WARN] too few high-winrate decks. fallback to winning_sides")
            src = deck_df[deck_df["win"] == 1].copy()
    else:
        raise ValueError(NEXT_CARD_DECK_POOL_MODE)
    return src

source_df = choose_next_card_decks(deck_df)
source_decks_card_ids = source_df["deck"].tolist()
print("NEXT_CARD_DECK_POOL_MODE:", NEXT_CARD_DECK_POOL_MODE)
print("source deck sides:", len(source_decks_card_ids))
print("source unique decks:", source_df["deck_key"].nunique())

# Tokenize and filter
source_decks = []
for d in source_decks_card_ids:
    toks = [card_id_to_token[int(c)] for c in d if int(c) in card_id_to_token]
    if len(toks) >= 2:
        source_decks.append(toks)

rng = np.random.default_rng(SEED)
perm = rng.permutation(len(source_decks))
n_valid = max(1, int(len(source_decks) * 0.1))
valid_idx = set(perm[:n_valid].tolist())
train_decks = [d for i, d in enumerate(source_decks) if i not in valid_idx]
valid_decks = [d for i, d in enumerate(source_decks) if i in valid_idx]
print("train_decks:", len(train_decks), "valid_decks:", len(valid_decks))

# %% [notebook cell 15]
# =========================
# 8. Dataset classes: mixed next-card / reconstruction training
# =========================
# 目的:
# - random_prefix: ふつうの「部分デッキ -> 次カード」。40枚 -> 60枚の補完に効く。
# - leave_one_out: 「59枚 -> 隠した1枚」。アンフェアスタンプのような1枚復元に効く。
# - category_mask: ACE SPEC / Pokémon / Trainer / Energy / Tool などを意図的に隠す。
# - short_prefix: まだ40枚も決まっていない段階の補完に効く。

card_meta_by_id = {
    int(r["Card ID"]): r.to_dict()
    for _, r in card_meta.iterrows()
} if len(card_meta) else {}


def _norm_cat_text(x):
    return str(x or "").lower().replace("é", "e").replace("pokémon", "pokemon")


def card_group_for_cid(cid):
    """Return coarse/specific groups used for category-aware masking."""
    cid = int(cid)
    meta = card_meta_by_id.get(cid, {})
    supertype = str(meta.get("Supertype", meta.get("Category", "")) or "")
    subcat = str(meta.get("Subcategory", meta.get("Stage", "")) or "")
    rule = str(meta.get("Rule", "") or "")
    txt = _norm_cat_text(" ".join([supertype, subcat, rule, meta.get("Card Name EN", ""), meta.get("Card Name JP", "")]))

    groups = set()
    if cid in ace_spec_ids or "ace spec" in txt:
        groups.add("ace_spec")
    if supertype == "Pokémon":
        groups.add("pokemon")
    if supertype == "Trainer":
        groups.add("trainer")
    if supertype == "Energy":
        groups.add("energy")

    if "item" in txt or "グッズ" in txt:
        groups.add("item")
    if "supporter" in txt or "サポート" in txt or "サポーター" in txt:
        groups.add("supporter")
    if "stadium" in txt or "スタジアム" in txt:
        groups.add("stadium")
    if "tool" in txt or "どうぐ" in txt or "ポケモンのどうぐ" in txt:
        groups.add("tool")
    return groups


def token_matches_category(tok, category):
    cid = int(token_to_card_id[int(tok)])
    return str(category) in card_group_for_cid(cid)


def _weighted_choice(rng, weights_dict):
    names = list(weights_dict.keys())
    probs = np.asarray([float(weights_dict[k]) for k in names], dtype=np.float64)
    probs = probs / probs.sum()
    return names[int(rng.choice(np.arange(len(names)), p=probs))]


class MixedPrefixNextCardDataset(Dataset):
    def __init__(self, decks, samples_per_epoch, seed=SEED, task_mix=None):
        self.decks = [list(d) for d in decks if len(d) >= 2]
        self.samples_per_epoch = int(samples_per_epoch)
        self.seed = int(seed)
        self.task_mix = dict(task_mix or {"random_prefix": 1.0})
        self.task_mix = {k: float(v) for k, v in self.task_mix.items() if float(v) > 0}
        if not self.task_mix:
            self.task_mix = {"random_prefix": 1.0}

    def __len__(self):
        return self.samples_per_epoch

    def _pack(self, prefix, target):
        prefix = list(prefix)[:MAX_PREFIX_LEN]
        x = np.zeros(MAX_PREFIX_LEN, dtype=np.int64)
        x[:len(prefix)] = prefix
        return torch.tensor(x, dtype=torch.long), torch.tensor(int(target), dtype=torch.long)

    def _random_prefix(self, deck, rng, min_k=MIN_PREFIX_LEN, max_k=None):
        deck = list(deck)
        rng.shuffle(deck)
        max_k = min(len(deck) - 1, MAX_PREFIX_LEN) if max_k is None else min(max_k, len(deck) - 1, MAX_PREFIX_LEN)
        min_k = min(int(min_k), max_k)
        if max_k <= 0:
            k = 1
        else:
            k = int(rng.integers(min_k, max_k + 1))
        return deck[:k], deck[k]

    def _leave_one_out(self, deck, rng, candidates=None):
        deck = list(deck)
        if candidates is None or len(candidates) == 0:
            idx = int(rng.integers(0, len(deck)))
        else:
            idx = int(rng.choice(candidates))
        target = deck[idx]
        prefix = deck[:idx] + deck[idx+1:]
        rng.shuffle(prefix)
        return prefix, target

    def _category_mask(self, deck, rng):
        deck = list(deck)
        # Try several categories, fallback to leave-one-out.
        cats = list(CATEGORY_MASK_TARGETS)
        rng.shuffle(cats)
        for cat in cats:
            idxs = [i for i, tok in enumerate(deck) if token_matches_category(tok, cat)]
            if idxs:
                return self._leave_one_out(deck, rng, candidates=idxs)
        return self._leave_one_out(deck, rng)

    def __getitem__(self, idx):
        # Use a slow-changing salt so each epoch/run can see different masks without making validation explode.
        salt = int(time.time() // 3600) * 100000
        rng = np.random.default_rng(self.seed + idx + salt)
        deck = list(self.decks[int(rng.integers(0, len(self.decks)))])
        task = _weighted_choice(rng, self.task_mix)

        if task == "leave_one_out":
            prefix, target = self._leave_one_out(deck, rng)
        elif task == "category_mask":
            prefix, target = self._category_mask(deck, rng)
        elif task == "short_prefix":
            prefix, target = self._random_prefix(deck, rng, min_k=SHORT_PREFIX_MIN, max_k=SHORT_PREFIX_MAX)
        else:
            prefix, target = self._random_prefix(deck, rng, min_k=MIN_PREFIX_LEN)

        return self._pack(prefix, target)


print("NEXT_CARD_TASK_MIX:", NEXT_CARD_TASK_MIX)
train_loader = DataLoader(
    MixedPrefixNextCardDataset(train_decks, TRAIN_SAMPLES_PER_EPOCH, SEED, task_mix=NEXT_CARD_TASK_MIX),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
)
valid_loader = DataLoader(
    MixedPrefixNextCardDataset(valid_decks, VALID_SAMPLES_PER_EPOCH, SEED+999, task_mix=NEXT_CARD_TASK_MIX),
    batch_size=BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY,
)

# %% [notebook cell 17]
# =========================
# 9. Model definitions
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
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model*4,
            dropout=dropout, batch_first=True, norm_first=True
        )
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
        z = self.deck_encoder(x)
        return self.head(z)

class MatchupWinRateModel(nn.Module):
    def __init__(self, num_tokens, d_model, nhead, num_layers, dropout, feature_tensor=None, embedding_mode="hybrid"):
        super().__init__()
        self.deck_encoder = DeckEncoder(num_tokens, d_model, nhead, num_layers, dropout, feature_tensor, embedding_mode)
        self.head = nn.Sequential(
            nn.Linear(d_model * 4, d_model * 2), nn.ReLU(), nn.Dropout(dropout), nn.Linear(d_model * 2, 1)
        )

    def forward(self, my_deck, opp_deck):
        my = self.deck_encoder(my_deck)
        opp = self.deck_encoder(opp_deck)
        z = torch.cat([my, opp, my - opp, my * opp], dim=-1)
        return self.head(z).squeeze(-1)

feature_tensor_for_model = card_feature_tensor if EMBEDDING_MODE in ["features", "hybrid"] else None
next_model = PrefixNextCardModel(NUM_TOKENS, D_MODEL, N_HEAD, N_LAYERS, DROPOUT, feature_tensor_for_model, EMBEDDING_MODE).to(DEVICE)
print(next_model)
print("params:", sum(p.numel() for p in next_model.parameters()))

# %% [notebook cell 19]
# =========================
# 10. Train next-card model
# =========================
@torch.no_grad()
def eval_next_model(model, loader):
    model.eval()
    total_loss = total = top1 = top5 = top10 = 0
    for x, y in loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        total_loss += loss.item() * y.size(0)
        total += y.size(0)
        pred = torch.topk(logits, k=min(10, logits.size(1)), dim=1).indices
        top1 += (pred[:, :1] == y[:, None]).any(dim=1).sum().item()
        top5 += (pred[:, :5] == y[:, None]).any(dim=1).sum().item()
        top10 += (pred[:, :10] == y[:, None]).any(dim=1).sum().item()
    return {"loss": total_loss/total, "top1": top1/total, "top5": top5/total, "top10": top10/total}

optimizer = torch.optim.AdamW(next_model.parameters(), lr=LR_NEXT, weight_decay=1e-4)
scaler = torch.cuda.amp.GradScaler(enabled=TRAIN_USE_AMP)

best_top5 = -1
best_next_path = ARTIFACT_DIR / "next_card_model.pt"
for epoch in range(1, EPOCHS_NEXT + 1):
    next_model.train()
    total_loss = total = 0
    t0 = time.time()
    for x, y in train_loader:
        x = x.to(DEVICE, non_blocking=True)
        y = y.to(DEVICE, non_blocking=True)
        optimizer.zero_grad(set_to_none=True)
        with torch.cuda.amp.autocast(enabled=TRAIN_USE_AMP):
            logits = next_model(x)
            loss = F.cross_entropy(logits, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(next_model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        total_loss += loss.item() * y.size(0)
        total += y.size(0)
    val = eval_next_model(next_model, valid_loader)
    print(f"epoch {epoch:02d} train_loss={total_loss/total:.4f} val={val} time={time.time()-t0:.1f}s")
    if val["top5"] > best_top5:
        best_top5 = val["top5"]
        torch.save(next_model.state_dict(), best_next_path)
        print("  saved", best_next_path)

# load best
next_model.load_state_dict(torch.load(best_next_path, map_location=DEVICE))
print("best_top5:", best_top5)

# %% [notebook cell 21]
# =========================
# 11. Train win-rate model
# =========================
def deck_to_fixed_tokens(deck, length=60):
    toks = [card_id_to_token[int(c)] for c in deck if int(c) in card_id_to_token]
    x = np.zeros(length, dtype=np.int64)
    toks = toks[:length]
    x[:len(toks)] = toks
    return x

class MatchupDataset(Dataset):
    def __init__(self, df):
        self.rows = df.reset_index(drop=True)
    def __len__(self):
        return len(self.rows)
    def __getitem__(self, idx):
        r = self.rows.iloc[idx]
        return (
            torch.tensor(deck_to_fixed_tokens(r["deck"]), dtype=torch.long),
            torch.tensor(deck_to_fixed_tokens(r["opp_deck"]), dtype=torch.long),
            torch.tensor(float(r["win"]), dtype=torch.float32),
        )

win_model = None
best_win_path = ARTIFACT_DIR / "winrate_model.pt"
if TRAIN_WINRATE_MODEL:
    win_df = deck_df[deck_df["win"].notna()].copy()
    if len(win_df) < 100:
        print("[WARN] too few win labels. win-rate model will not be trained.")
        TRAIN_WINRATE_MODEL = False
    else:
        rng = np.random.default_rng(SEED)
        idx = rng.permutation(len(win_df))
        n_val = max(1, int(0.15 * len(win_df)))
        valid_wdf = win_df.iloc[idx[:n_val]].reset_index(drop=True)
        train_wdf = win_df.iloc[idx[n_val:]].reset_index(drop=True)
        print("win train/valid:", len(train_wdf), len(valid_wdf))
        train_wloader = DataLoader(MatchupDataset(train_wdf), batch_size=WIN_BATCH_SIZE, shuffle=True, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)
        valid_wloader = DataLoader(MatchupDataset(valid_wdf), batch_size=WIN_BATCH_SIZE, shuffle=False, num_workers=NUM_WORKERS, pin_memory=PIN_MEMORY)

        win_model = MatchupWinRateModel(NUM_TOKENS, D_MODEL, N_HEAD, N_LAYERS, DROPOUT, feature_tensor_for_model, EMBEDDING_MODE).to(DEVICE)
        opt = torch.optim.AdamW(win_model.parameters(), lr=LR_WIN, weight_decay=1e-4)
        scaler_w = torch.cuda.amp.GradScaler(enabled=TRAIN_USE_AMP)

        @torch.no_grad()
        def eval_win_model(model, loader):
            model.eval()
            total_loss = total = correct = 0
            for my, opp, y in loader:
                my = my.to(DEVICE, non_blocking=True)
                opp = opp.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)
                logits = model(my, opp)
                loss = F.binary_cross_entropy_with_logits(logits, y)
                total_loss += loss.item() * y.size(0)
                total += y.size(0)
                pred = (torch.sigmoid(logits) >= 0.5).float()
                correct += (pred == y).sum().item()
            return {"loss": total_loss/total, "acc": correct/total}

        best_acc = -1
        for epoch in range(1, EPOCHS_WIN + 1):
            win_model.train()
            total_loss = total = 0
            for my, opp, y in train_wloader:
                my = my.to(DEVICE, non_blocking=True)
                opp = opp.to(DEVICE, non_blocking=True)
                y = y.to(DEVICE, non_blocking=True)
                opt.zero_grad(set_to_none=True)
                with torch.cuda.amp.autocast(enabled=TRAIN_USE_AMP):
                    logits = win_model(my, opp)
                    loss = F.binary_cross_entropy_with_logits(logits, y)
                scaler_w.scale(loss).backward()
                scaler_w.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(win_model.parameters(), 1.0)
                scaler_w.step(opt)
                scaler_w.update()
                total_loss += loss.item() * y.size(0)
                total += y.size(0)
            val = eval_win_model(win_model, valid_wloader)
            print(f"win epoch {epoch:02d} train_loss={total_loss/total:.4f} val={val}")
            if val["acc"] > best_acc:
                best_acc = val["acc"]
                torch.save(win_model.state_dict(), best_win_path)
                print("  saved", best_win_path)
        win_model.load_state_dict(torch.load(best_win_path, map_location=DEVICE))
        print("best win acc:", best_acc)

# %% [notebook cell 23]
# =========================
# 12. Completion and reranking utilities
# =========================
def make_legal_mask_for_partial(partial_card_ids, banned_card_ids=None, allow_basic_energy_unlimited=True, max_copies=4, enforce_ace_spec=True, name_copy_limit=True):
    mask = torch.ones(NUM_TOKENS, dtype=torch.bool)
    mask[PAD_TOKEN] = False
    banned_card_ids = set(map(int, banned_card_ids or []))
    counts_by_id = Counter(map(int, partial_card_ids))
    counts_by_name = Counter(card_display_name(int(cid), bilingual=False) for cid in partial_card_ids)
    has_ace = any(int(cid) in ace_spec_ids for cid in partial_card_ids)
    for cid, tok in card_id_to_token.items():
        if cid in banned_card_ids:
            mask[tok] = False
            continue
        if allow_basic_energy_unlimited and cid in basic_energy_ids:
            continue
        if counts_by_id.get(cid, 0) >= max_copies:
            mask[tok] = False
            continue
        if name_copy_limit:
            nm = card_display_name(cid, bilingual=False)
            if counts_by_name.get(nm, 0) >= max_copies:
                mask[tok] = False
                continue
        if enforce_ace_spec and has_ace and cid in ace_spec_ids:
            mask[tok] = False
    return mask

@torch.no_grad()
def next_logits(partial_card_ids, banned_card_ids=None):
    toks = [card_id_to_token[int(cid)] for cid in partial_card_ids if int(cid) in card_id_to_token]
    x = np.zeros(MAX_PREFIX_LEN, dtype=np.int64)
    toks = toks[:MAX_PREFIX_LEN]
    x[:len(toks)] = toks
    x = torch.tensor(x[None, :], dtype=torch.long).to(DEVICE)
    next_model.eval()
    logits = next_model(x)[0].detach().cpu()
    mask = make_legal_mask_for_partial(partial_card_ids, banned_card_ids=banned_card_ids)
    logits[~mask] = -1e9
    return logits

def suggest_next_cards(partial_card_ids, top_k=20, banned_card_ids=None):
    logits = next_logits(partial_card_ids, banned_card_ids=banned_card_ids)
    probs = torch.softmax(logits, dim=0)
    vals, toks = torch.topk(probs, k=min(top_k, NUM_TOKENS-1))
    cnt = Counter(map(int, partial_card_ids))
    rows = []
    for rank, (prob, tok) in enumerate(zip(vals.tolist(), toks.tolist()), start=1):
        cid = int(token_to_card_id[int(tok)])
        rows.append({"rank": rank, "Card ID": cid, "Card Name": card_display_name(cid, bilingual=SHOW_BILINGUAL_NAMES), "Card Name JP": card_name_jp.get(cid, ""), "Card Name EN": card_name_en.get(cid, ""), "prob": prob, "already_in_partial": cnt.get(cid, 0), "is_ace_spec": cid in ace_spec_ids})
    return pd.DataFrame(rows)

def sample_token_from_logits(logits, temperature=0.9, top_k=30, rng=None):
    rng = rng or np.random.default_rng(SEED)
    logits = logits.clone() / max(float(temperature), 1e-6)
    probs = torch.softmax(logits, dim=0)
    if top_k is not None:
        vals, idx = torch.topk(probs, k=min(int(top_k), probs.numel()))
        filt = torch.zeros_like(probs); filt[idx] = vals; probs = filt
    total = probs.sum().item()
    if total <= 0:
        return int(torch.argmax(logits).item()), 0.0
    probs = (probs / probs.sum()).numpy()
    tok = int(rng.choice(np.arange(len(probs)), p=probs))
    return tok, float(probs[tok])

def complete_deck(partial_card_ids, target_size=60, seed=SEED, mode="sample", temperature=0.9, top_k=30, banned_card_ids=None):
    rng = np.random.default_rng(seed)
    deck = list(map(int, partial_card_ids))
    history = []
    gen_logprob = 0.0
    while len(deck) < target_size:
        logits = next_logits(deck, banned_card_ids=banned_card_ids)
        probs_full = torch.softmax(logits, dim=0)
        if mode == "greedy":
            tok = int(torch.argmax(logits).item())
            prob = float(probs_full[tok].item())
        else:
            tok, _ = sample_token_from_logits(logits, temperature=temperature, top_k=top_k, rng=rng)
            prob = float(probs_full[tok].item())
        cid = int(token_to_card_id[tok])
        deck.append(cid)
        gen_logprob += math.log(max(prob, 1e-12))
        history.append({"step": len(deck), "added_card_id": cid, "added_card_name": card_display_name(cid, bilingual=SHOW_BILINGUAL_NAMES), "prob": prob, "count_after_add": Counter(deck)[cid]})
        if len(history) > 100:
            break
    return deck, pd.DataFrame(history), gen_logprob

def rule_score_deck(card_ids):
    # 1.0が良い。粗いルールベース。
    ids = list(map(int, card_ids))
    score = 1.0
    n = len(ids)
    score -= abs(n - 60) / 60.0
    cnt_id = Counter(ids)
    cnt_name = Counter(card_display_name(cid, bilingual=False) for cid in ids)
    over_id = sum(max(0, c-4) for cid, c in cnt_id.items() if cid not in basic_energy_ids)
    # Name-based 4-copy limit, but basic energies are exempt.
    name_has_basic_energy = defaultdict(bool)
    for cid in ids:
        name_has_basic_energy[card_display_name(cid, bilingual=False)] |= (cid in basic_energy_ids)
    over_name = sum(max(0, c-4) for nm, c in cnt_name.items() if not name_has_basic_energy.get(nm, False))
    score -= 0.08 * over_id
    score -= 0.05 * over_name
    ace_count = sum(1 for cid in ids if cid in ace_spec_ids)
    if ace_count > 1:
        score -= 0.25 * (ace_count - 1)
    # category balance
    cat_counts = Counter()
    stage_texts = []
    for cid in ids:
        if len(card_meta):
            row = card_meta[card_meta["Card ID"] == cid]
            if len(row):
                cat_counts[str(row.iloc[0].get("Supertype", row.iloc[0].get("Category", "")))] += 1
                stage_texts.append(str(row.iloc[0]["Stage"]))
    pokemon_n = cat_counts.get("Pokémon", 0)
    energy_n = cat_counts.get("Energy", 0)
    trainer_n = n - pokemon_n - energy_n
    # very soft ranges
    if pokemon_n < 8: score -= (8 - pokemon_n) * 0.03
    if pokemon_n > 30: score -= (pokemon_n - 30) * 0.02
    if energy_n < 3: score -= (3 - energy_n) * 0.04
    if energy_n > 20: score -= (energy_n - 20) * 0.02
    if "Basic Pokémon" not in set(stage_texts):
        score -= 0.25
    return float(max(0.0, min(1.0, score)))

@torch.no_grad()
def predict_win_vs_refs(card_ids, reference_decks, max_refs=16):
    if win_model is None or not reference_decks:
        return np.nan
    win_model.eval()
    my = torch.tensor(deck_to_fixed_tokens(card_ids)[None, :], dtype=torch.long).to(DEVICE)
    probs = []
    for opp_ids in reference_decks[:max_refs]:
        opp = torch.tensor(deck_to_fixed_tokens(opp_ids)[None, :], dtype=torch.long).to(DEVICE)
        prob = torch.sigmoid(win_model(my, opp)).item()
        probs.append(prob)
    return float(np.mean(probs)) if probs else np.nan

# Reference opponent decks: common decks from logs
ref_counts = Counter(deck_df["opp_deck_key"].tolist())
key_to_deck = deck_df.drop_duplicates("opp_deck_key").set_index("opp_deck_key")["opp_deck"].to_dict()
reference_opponent_decks = [key_to_deck[k] for k, _ in ref_counts.most_common(N_REFERENCE_OPPONENT_DECKS) if k in key_to_deck]
print("reference_opponent_decks:", len(reference_opponent_decks))

# %% [notebook cell 24]
# Quick demo: complete a validation partial deck and rerank candidates
if len(valid_decks):
    example_deck_tokens = valid_decks[0]
    example_card_ids = [token_to_card_id[int(t)] for t in example_deck_tokens]
    partial = list(np.random.default_rng(SEED).permutation(example_card_ids)[:20])
    print("partial:", [display_card(c) for c in partial[:15]])
    display(suggest_next_cards(partial, top_k=20))

    cand_rows = []
    candidate_decks = []
    for i in range(12):
        deck_i, hist_i, logp_i = complete_deck(partial, seed=SEED+i, mode="sample", temperature=0.9, top_k=30)
        candidate_decks.append(deck_i)
        rs = rule_score_deck(deck_i)
        ws = predict_win_vs_refs(deck_i, reference_opponent_decks)
        cand_rows.append({"candidate": i, "gen_logprob": logp_i, "rule_score": rs, "win_score": ws})
    cand_df = pd.DataFrame(cand_rows)
    cand_df["gen_score"] = (cand_df["gen_logprob"] - cand_df["gen_logprob"].mean()) / (cand_df["gen_logprob"].std() + 1e-6)
    if cand_df["win_score"].notna().any():
        cand_df["final_score"] = 0.45*cand_df["gen_score"] + 0.25*cand_df["rule_score"] + 0.30*cand_df["win_score"].fillna(0.5)
    else:
        cand_df["final_score"] = 0.70*cand_df["gen_score"] + 0.30*cand_df["rule_score"]
    display(cand_df.sort_values("final_score", ascending=False))

# %% [notebook cell 26]
# =========================
# 13. Save artifacts for inference notebook
# =========================
# Models already saved during training. Save final/best paths explicitly.
torch.save(next_model.state_dict(), ARTIFACT_DIR / "next_card_model.pt")
if win_model is not None:
    torch.save(win_model.state_dict(), ARTIFACT_DIR / "winrate_model.pt")

np.save(ARTIFACT_DIR / "card_features.npy", card_feature_tensor.cpu().numpy())
card_meta.to_csv(ARTIFACT_DIR / "card_meta.csv", index=False)

# deck stats for analysis
stats = deck_df[deck_df["win"].notna()].groupby("deck_key").agg(games=("win", "size"), wins=("win", "sum"), sample_deck=("deck", "first")).reset_index()
stats["win_rate"] = stats["wins"] / stats["games"].clip(lower=1)
# Store deck_key as string because CSV cannot store tuple nicely.
stats_out = stats.copy()
stats_out["deck_key"] = stats_out["deck_key"].apply(lambda x: " ".join(map(str, x)))
stats_out["sample_deck"] = stats_out["sample_deck"].apply(lambda x: " ".join(map(str, x)))
stats_out.to_csv(ARTIFACT_DIR / "deck_stats.csv", index=False)

with open(ARTIFACT_DIR / "reference_opponent_decks.json", "w", encoding="utf-8") as f:
    json.dump(reference_opponent_decks, f)

config = {
    "seed": SEED,
    "num_tokens": NUM_TOKENS,
    "pad_token": PAD_TOKEN,
    "d_model": D_MODEL,
    "n_head": N_HEAD,
    "n_layers": N_LAYERS,
    "dropout": DROPOUT,
    "max_prefix_len": MAX_PREFIX_LEN,
    "embedding_mode": EMBEDDING_MODE,
    "feature_card_lang": FEATURE_CARD_LANG,
    "display_card_lang": DISPLAY_CARD_LANG,
    "use_jp_card_data_for_features": bool(USE_JP_CARD_DATA_FOR_FEATURES),
    "use_jp_card_names_for_display": bool(USE_JP_CARD_NAMES_FOR_DISPLAY),
    "show_bilingual_names": bool(SHOW_BILINGUAL_NAMES),
    "card_id_to_token": {str(k): int(v) for k, v in card_id_to_token.items()},
    "token_to_card_id": {str(k): int(v) for k, v in token_to_card_id.items()},
    "basic_energy_ids": sorted(map(int, basic_energy_ids)),
    "ace_spec_ids": sorted(map(int, ace_spec_ids)),
    "next_card_pool_mode": NEXT_CARD_DECK_POOL_MODE,
    "next_card_task_mix": NEXT_CARD_TASK_MIX,
    "short_prefix_min": SHORT_PREFIX_MIN,
    "short_prefix_max": SHORT_PREFIX_MAX,
    "category_mask_targets": CATEGORY_MASK_TARGETS,
    "train_dates": [str(x) for x in sorted(set(deck_df["date"].astype(str)))],
}
with open(ARTIFACT_DIR / "config.json", "w", encoding="utf-8") as f:
    json.dump(config, f, ensure_ascii=False, indent=2)

zip_path = OUTPUT_DIR / "deck_transformer_artifacts.zip"
if zip_path.exists():
    zip_path.unlink()
shutil.make_archive(str(zip_path).replace(".zip", ""), "zip", ARTIFACT_DIR)

print("saved artifacts:", ARTIFACT_DIR)
print("zip:", zip_path)
print(list(ARTIFACT_DIR.iterdir()))
