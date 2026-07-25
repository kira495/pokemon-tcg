# Extracted from yu0307__16-real-city-league-top-cut-decks-deck-csv.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
import glob
import os

# On Kaggle: Add Data -> the dataset containing the *_deck.csv files (any
# dataset name works -- this just looks for a folder under /kaggle/input
# that actually contains them), plus the "pokemon-tcg-ai-battle" competition
# (for JP_Card_Data.csv, used to resolve card id -> name/kind/type).
#
# Uses a recursive glob (**) since Kaggle sometimes nests a dataset's files
# under a subfolder rather than directly under /kaggle/input/<dataset-name>/.
def _find_dir(glob_pattern, fallback):
    for hit in sorted(glob.glob(glob_pattern, recursive=True)):
        return os.path.dirname(hit)
    return fallback


def _find_file(glob_pattern, fallback):
    for hit in sorted(glob.glob(glob_pattern, recursive=True)):
        return hit
    return fallback


DECK_DIR = _find_dir("/kaggle/input/**/*_deck.csv", "data/deck")
JP_CSV_PATH = _find_file("/kaggle/input/**/JP_Card_Data.csv", "data/competition/JP_Card_Data.csv")
print("Deck CSVs from:", DECK_DIR)
print("Card data from:", JP_CSV_PATH)

if not os.path.isdir(DECK_DIR) or not os.path.isfile(JP_CSV_PATH):
    print("\n[!] Could not find the expected input files. Make sure you've added BOTH:")
    print("    1. The dataset containing the *_deck.csv files (Add Data)")
    print("    2. The pokemon-tcg-ai-battle competition (Add Data -> Competitions)")
    if os.path.isdir("/kaggle/input"):
        print("\nWhat's actually under /kaggle/input:")
        for root, _dirs, files in os.walk("/kaggle/input"):
            for fn in files:
                print(" ", os.path.join(root, fn))

# %% [notebook cell 5]
import csv
import glob
import os
from collections import Counter

cards = {}
with open(JP_CSV_PATH, encoding="utf-8") as f:
    for row in csv.DictReader(f):
        name = row["カード名"]
        if name == "n/a":
            continue
        cid = int(row["カード ID"])
        if cid not in cards:
            cards[cid] = {
                "name": name,
                "kind": row["ポケモンの進化の段階/エネルギー・トレーナーズの種類"],
                "rule": row["ルール"],
                "type": row["タイプ"],
            }

# Each file is named "<EnglishName>_deck.csv" -- English only, since Kaggle
# strips non-ASCII characters from dataset filenames on upload.
decks = {}
for path in sorted(glob.glob(os.path.join(DECK_DIR, "*_deck.csv"))):
    label = os.path.basename(path).replace("_deck.csv", "")
    with open(path, encoding="utf-8") as f:
        decks[label] = [int(line.strip()) for line in f if line.strip()]

print(f"Loaded {len(decks)} decks: {list(decks.keys())}")

# %% [notebook cell 7]
import pandas as pd

# The Japanese archetype name for each English filename (kept here, not in
# the filename, since Kaggle's dataset upload strips non-ASCII characters).
JP_NAME = {
    "FestivalLead": "おまつり",
    "Arboliva": "オリーヴァ",
    "Grafaiai": "オーロンゲ",
    "Garchomp": "ガブリアス",
    "Zoroark": "ゾロアーク",
    "RagingBolt": "タケルライコ",
    "DragapultBlaziken": "ドラパバシャーモ",
    "Dragapult": "ドラパルト",
    "Honchkrow": "ドンカラス",
    "ClefairyOgerpon": "ピッピオーガポン",
    "MegaSharpedo": "メガサメハダー",
    "MegaStarmie": "メガスターミー",
    "MegaVenusaur": "メガフシギバナ",
    "MegaLucario": "メガルカリオ",
    "Slowking": "ヤドキング",
    "TerastalBox": "宝石バレッド",
}

name_map_df = pd.DataFrame(
    [{"file": f"{label}_deck.csv", "archetype (EN)": label, "archetype (JP)": JP_NAME.get(label, "?")}
     for label in decks]
)
name_map_df

# %% [notebook cell 9]
IS_BASIC_ENERGY = lambda n: "基本" in n and "エネルギー" in n


def validate(ids):
    """Check the same deck-construction rules the competition's battle engine enforces."""
    problems = []
    if len(ids) != 60:
        problems.append(f"not 60 cards ({len(ids)})")
    name_counts = Counter()
    ace_spec_count = 0
    has_basic_pokemon = False
    for i in ids:
        c = cards.get(i)
        if c is None:
            problems.append(f"unknown card id {i}")
            continue
        name_counts[c["name"]] += 1
        if c["rule"] == "ACE SPEC":
            ace_spec_count += 1
        if c["kind"] == "ポケモン/たね":
            has_basic_pokemon = True
    over4 = [(n, cnt) for n, cnt in name_counts.items() if cnt > 4 and not IS_BASIC_ENERGY(n)]
    if over4:
        problems.append(f"more than 4 copies: {over4}")
    if ace_spec_count > 1:
        problems.append(f"{ace_spec_count} ACE SPEC cards")
    if not has_basic_pokemon:
        problems.append("no Basic Pokemon")
    return problems


import pandas as pd

validation_rows = []
for label, ids in decks.items():
    problems = validate(ids)
    validation_rows.append({
        "archetype": label, "cards": len(ids),
        "status": "OK" if not problems else "; ".join(problems),
    })
validation_df = pd.DataFrame(validation_rows)
validation_df

# %% [notebook cell 12]
KIND_LABELS_EN = {
    "ポケモン/たね": "Pokémon (Basic)",
    "ポケモン/1進化": "Pokémon (Stage 1)",
    "ポケモン/2進化": "Pokémon (Stage 2)",
    "グッズ": "Trainer - Item",
    "サポート": "Trainer - Supporter",
    "スタジアム": "Trainer - Stadium",
    "ポケモンのどうぐ": "Trainer - Pokémon Tool",
    "基本エネルギー": "Basic Energy",
    "特殊エネルギー": "Special Energy",
}
KIND_SORT_KEY = {
    "ポケモン/たね": 0, "ポケモン/1進化": 1, "ポケモン/2進化": 2,
    "グッズ": 3, "ポケモンのどうぐ": 3, "サポート": 4, "スタジアム": 5,
    "基本エネルギー": 6, "特殊エネルギー": 6,
}


def deck_contents_df(ids):
    """Resolve a deck's card ids to a readable name/kind/count table."""
    counts = Counter(ids)
    rows = []
    for cid, cnt in counts.items():
        c = cards[cid]
        rows.append({"card": c["name"], "kind": KIND_LABELS_EN.get(c["kind"], c["kind"]), "count": cnt,
                     "_sort": KIND_SORT_KEY.get(c["kind"], 9)})
    rows.sort(key=lambda r: (r["_sort"], -r["count"], r["card"]))
    for r in rows:
        del r["_sort"]
    return pd.DataFrame(rows)


deck_contents = {label: deck_contents_df(ids) for label, ids in decks.items()}

# %% [notebook cell 14]
deck_contents["Arboliva"]

# %% [notebook cell 16]
deck_contents["ClefairyOgerpon"]

# %% [notebook cell 18]
deck_contents["DragapultBlaziken"]

# %% [notebook cell 20]
deck_contents["Dragapult"]

# %% [notebook cell 22]
deck_contents["FestivalLead"]

# %% [notebook cell 24]
deck_contents["Garchomp"]

# %% [notebook cell 26]
deck_contents["Grafaiai"]

# %% [notebook cell 28]
deck_contents["Honchkrow"]

# %% [notebook cell 30]
deck_contents["MegaLucario"]

# %% [notebook cell 32]
deck_contents["MegaSharpedo"]

# %% [notebook cell 34]
deck_contents["MegaStarmie"]

# %% [notebook cell 36]
deck_contents["MegaVenusaur"]

# %% [notebook cell 38]
deck_contents["RagingBolt"]

# %% [notebook cell 40]
deck_contents["Slowking"]

# %% [notebook cell 42]
deck_contents["TerastalBox"]

# %% [notebook cell 44]
deck_contents["Zoroark"]

# %% [notebook cell 46]
KIND_LABELS_EN = {
    "ポケモン/たね": "Pokémon (Basic)",
    "ポケモン/1進化": "Pokémon (Stage 1)",
    "ポケモン/2進化": "Pokémon (Stage 2)",
    "グッズ": "Trainer - Item",
    "サポート": "Trainer - Supporter",
    "スタジアム": "Trainer - Stadium",
    "ポケモンのどうぐ": "Trainer - Pokémon Tool",
    "基本エネルギー": "Basic Energy",
    "特殊エネルギー": "Special Energy",
}
KIND_ORDER = list(KIND_LABELS_EN.values())

composition_rows = []
for label, ids in decks.items():
    kc = Counter(KIND_LABELS_EN.get(cards[i]["kind"], cards[i]["kind"]) for i in ids)
    row = {"archetype": label}
    row.update({k: kc.get(k, 0) for k in KIND_ORDER})
    composition_rows.append(row)
composition_df = pd.DataFrame(composition_rows).set_index("archetype")
composition_df

# %% [notebook cell 47]
import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(10, 7))
composition_df.plot(kind="barh", stacked=True, ax=ax, colormap="tab20")
ax.set_xlabel("Cards in the 60-card deck")
ax.set_title(f"Card-type composition of {len(decks)} City League top-cut decks")
ax.legend(bbox_to_anchor=(1.02, 1), loc="upper left", fontsize=8)
ax.invert_yaxis()
fig.tight_layout()
plt.show()

# %% [notebook cell 49]
deck_count = Counter()
copy_count = Counter()
for ids in decks.values():
    names_in_deck = set()
    for i in ids:
        name = cards[i]["name"]
        copy_count[name] += 1
        names_in_deck.add(name)
    for name in names_in_deck:
        deck_count[name] += 1

ranked = sorted(copy_count.keys(), key=lambda n: (-deck_count[n], -copy_count[n]))[:20]
usage_df = pd.DataFrame([
    {"card": n, "decks_using_it": deck_count[n], "total_copies": copy_count[n]}
    for n in ranked
])
usage_df

# %% [notebook cell 52]
type_counts = Counter()
for ids in decks.values():
    for i in ids:
        c = cards[i]
        if c["kind"].startswith("ポケモン") and c["type"] not in ("n/a", ""):
            type_counts[c["type"]] += 1

TYPE_LABELS_EN = {
    "草": "Grass", "炎": "Fire", "水": "Water", "雷": "Lightning", "闘": "Fighting",
    "超": "Psychic", "悪": "Darkness", "竜": "Dragon", "無": "Colorless", "鋼": "Metal",
}
fig, ax = plt.subplots(figsize=(6, 4))
types_sorted = sorted(type_counts.keys(), key=lambda t: -type_counts[t])
labels = [TYPE_LABELS_EN.get(t, t) for t in types_sorted]
vals = [type_counts[t] for t in types_sorted]
ax.bar(labels, vals, color="#2E86AB")
ax.set_ylabel("Pokémon card count across all decks")
ax.set_title("Pokémon type distribution across the meta")
for i, v in enumerate(vals):
    ax.text(i, v + 0.5, str(v), ha="center")
fig.tight_layout()
plt.show()
