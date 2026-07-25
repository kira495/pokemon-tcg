# Extracted from ptcg-strategy-card-pool-analysis.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import os
import re
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from IPython.display import display

warnings.filterwarnings("ignore")
pd.set_option("display.max_colwidth", 120)
pd.set_option("display.max_columns", 40)

sns.set_theme(style="whitegrid", context="notebook")
plt.rcParams["figure.figsize"] = (10, 4)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.labelsize"] = 11

TYPE_MAP = {
    "{G}": "Grass",
    "{R}": "Fire",
    "{W}": "Water",
    "{L}": "Lightning",
    "{P}": "Psychic",
    "{F}": "Fighting",
    "{D}": "Darkness",
    "{M}": "Metal",
    "{C}": "Colorless",
    "{Y}": "Fairy",
    "竜": "Dragon",
    "{N}": "Dragon",
}

print("Ready.")

# %% [notebook cell 5]
CANDIDATE_PATHS = [
    Path("/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv"),
    Path("/kaggle/input/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv"),
    Path("EN_Card_Data.csv"),
    Path("../EN_Card_Data.csv"),
]

csv_path = next((p for p in CANDIDATE_PATHS if p.exists()), None)
if csv_path is None:
    raise FileNotFoundError("EN_Card_Data.csv not found. Attach the competition dataset.")

raw = pd.read_csv(csv_path)
raw.columns = [c.strip() for c in raw.columns]
for col in raw.select_dtypes(include="object").columns:
    raw[col] = raw[col].astype(str).str.strip().replace({"nan": np.nan, "n/a": np.nan, "NaN": np.nan})

STAGE_COL = "Stage (Pokémon)/Type (Energy and Trainer)"
print(f"Loaded: {csv_path}")
print(f"Raw shape: {raw.shape}")
print(f"Unique Card IDs: {raw['Card ID'].nunique()}")
raw.head(3)

# %% [notebook cell 7]
cards = raw.drop_duplicates(subset=["Card ID"]).copy()
attacks = raw[raw["Move Name"].notna()].copy()

cards["kind"] = cards[STAGE_COL].fillna("Unknown")
cards["is_pokemon"] = cards["kind"].str.contains("Pokémon", na=False)
cards["is_trainer"] = cards["kind"].isin(["Item", "Supporter", "Pokémon Tool", "Stadium"])
cards["is_energy"] = cards["kind"].str.contains("Energy", na=False)
cards["is_ex"] = cards["Card Name"].str.contains(r"\bex\b", case=False, na=False)
cards["is_v"] = cards["Card Name"].str.contains(r"\bV(MAX|STAR)?\b", case=False, na=False)

pokemon = cards[cards["is_pokemon"]].copy()
pokemon["type_name"] = pokemon["Type"].map(TYPE_MAP).fillna(pokemon["Type"])
pokemon["weakness_name"] = pokemon["Weakness"].map(TYPE_MAP).fillna(pokemon["Weakness"])
pokemon["retreat"] = pokemon["Retreat"].fillna(0).astype(int)
pokemon["hp"] = pd.to_numeric(pokemon["HP"], errors="coerce")

summary = pd.Series({
    "raw_rows": len(raw),
    "unique_cards": len(cards),
    "pokemon": int(pokemon.shape[0]),
    "trainers": int(cards["is_trainer"].sum()),
    "energy": int(cards["is_energy"].sum()),
    "ex_pokemon": int(pokemon["is_ex"].sum()),
    "attack_rows": len(attacks),
})
print(summary.to_string())
cards["kind"].value_counts()

# %% [notebook cell 9]
fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

kind_order = cards["kind"].value_counts().index
sns.countplot(data=cards, y="kind", order=kind_order, ax=axes[0], color="#2a6f97")
axes[0].set_title("Unique cards by stage / type")
axes[0].set_xlabel("Count")
axes[0].set_ylabel("")

exp = cards["Expansion"].value_counts().head(12)
sns.barplot(x=exp.values, y=exp.index, ax=axes[1], color="#014f86")
axes[1].set_title("Top expansions in the card pool")
axes[1].set_xlabel("Unique cards")
axes[1].set_ylabel("")

plt.tight_layout()
plt.show()

print("Rule tags (non-null):")
print(cards["Rule"].fillna("(none)").value_counts().head(15).to_string())

# %% [notebook cell 10]
fig, axes = plt.subplots(1, 3, figsize=(14, 4))

sns.histplot(pokemon["hp"].dropna(), bins=20, ax=axes[0], color="#2a6f97")
axes[0].set_title("Pokémon HP distribution")
axes[0].set_xlabel("HP")

type_counts = pokemon["type_name"].value_counts()
sns.barplot(x=type_counts.values, y=type_counts.index, ax=axes[1], color="#468faf")
axes[1].set_title("Pokémon by type")
axes[1].set_xlabel("Count")
axes[1].set_ylabel("")

retreat_counts = pokemon["retreat"].value_counts().sort_index()
sns.barplot(x=retreat_counts.index.astype(str), y=retreat_counts.values, ax=axes[2], color="#61a5c2")
axes[2].set_title("Retreat cost")
axes[2].set_xlabel("Retreat")
axes[2].set_ylabel("Count")

plt.tight_layout()
plt.show()

print(pokemon.groupby("kind")["hp"].agg(["count", "mean", "median", "min", "max"]).round(1))

# %% [notebook cell 12]
ENERGY_TOKEN = re.compile(r"\{[A-Z]|●")


def parse_damage(val):
    if pd.isna(val):
        return np.nan, "none"
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return np.nan, "none"
    if "×" in s or "x" in s.lower():
        m = re.search(r"(\d+)", s)
        return (float(m.group(1)) if m else np.nan), "scaling"
    if "+" in s:
        m = re.search(r"(\d+)", s)
        return (float(m.group(1)) if m else np.nan), "plus"
    if "-" in s and not s.startswith("-"):
        m = re.search(r"(\d+)", s)
        return (float(m.group(1)) if m else np.nan), "minus"
    m = re.fullmatch(r"(\d+)", s)
    if m:
        return float(m.group(1)), "flat"
    m = re.search(r"(\d+)", s)
    return (float(m.group(1)) if m else np.nan), "other"


def energy_cost_count(cost):
    if pd.isna(cost):
        return 0
    s = str(cost)
    # Count typed energies {X} and colorless ●
    return len(re.findall(r"\{[A-Z]\}", s)) + s.count("●")


atk = attacks.copy()
parsed = atk["Damage"].apply(parse_damage)
atk["damage_base"] = [p[0] for p in parsed]
atk["damage_kind"] = [p[1] for p in parsed]
atk["energy_cost"] = atk["Cost"].apply(energy_cost_count)
atk["dmg_per_energy"] = atk["damage_base"] / atk["energy_cost"].replace(0, np.nan)
atk["type_name"] = atk["Type"].map(TYPE_MAP).fillna(atk["Type"])
atk["is_ex"] = atk["Card Name"].str.contains(r"\bex\b", case=False, na=False)

print("Damage kinds:")
print(atk["damage_kind"].value_counts().to_string())
print()
print(atk[["energy_cost", "damage_base", "dmg_per_energy"]].describe().round(2))

# %% [notebook cell 13]
fig, axes = plt.subplots(1, 2, figsize=(12, 4))

flat = atk[atk["damage_kind"] == "flat"]
sns.scatterplot(
    data=flat.sample(min(len(flat), 800), random_state=42),
    x="energy_cost",
    y="damage_base",
    hue="is_ex",
    alpha=0.45,
    ax=axes[0],
    palette={False: "#2a6f97", True: "#c1121f"},
)
axes[0].set_title("Flat damage vs energy cost")
axes[0].set_xlabel("Energy symbols in cost")
axes[0].set_ylabel("Damage")

eff = (
    atk[atk["dmg_per_energy"].notna()]
    .groupby("type_name")["dmg_per_energy"]
    .median()
    .sort_values(ascending=False)
)
sns.barplot(x=eff.values, y=eff.index, ax=axes[1], color="#2a6f97")
axes[1].set_title("Median damage / energy by type")
axes[1].set_xlabel("Median DPE")
axes[1].set_ylabel("")

plt.tight_layout()
plt.show()

# %% [notebook cell 15]
weak = (
    pokemon.dropna(subset=["type_name", "weakness_name"])
    .groupby(["type_name", "weakness_name"])
    .size()
    .unstack(fill_value=0)
)

# Normalize rows so each attacking type sees weakness frequency among defenders of that type
weak_pct = weak.div(weak.sum(axis=1), axis=0)

fig, ax = plt.subplots(figsize=(9, 7))
sns.heatmap(weak_pct, annot=True, fmt=".2f", cmap="YlOrRd", ax=ax, cbar_kws={"label": "share"})
ax.set_title("Weakness frequency by Pokémon type (row-normalized)")
ax.set_xlabel("Weakness")
ax.set_ylabel("Defender type")
plt.tight_layout()
plt.show()

print("Most common weaknesses overall:")
print(pokemon["weakness_name"].value_counts().head(8).to_string())

# %% [notebook cell 17]
evo = pokemon.copy()
evo["stage_rank"] = evo["kind"].map({
    "Basic Pokémon": 0,
    "Stage 1 Pokémon": 1,
    "Stage 2 Pokémon": 2,
})

# Cards that list a previous stage
has_prev = evo["Previous stage"].notna().sum()
print(f"Pokémon with Previous stage filled: {has_prev} / {len(evo)}")

stage_hp = evo.groupby("kind")["hp"].agg(["count", "mean", "median"]).reindex(
    ["Basic Pokémon", "Stage 1 Pokémon", "Stage 2 Pokémon"]
)
display(stage_hp.round(1))

# High-HP Basics (often ex) vs Stage 2 — proxy for "fast aggro" vs "setup"
basic_ex = evo[(evo["kind"] == "Basic Pokémon") & (evo["is_ex"])]
stage2 = evo[evo["kind"] == "Stage 2 Pokémon"]
print(f"Basic ex count: {len(basic_ex)} | median HP: {basic_ex['hp'].median()}")
print(f"Stage 2 count: {len(stage2)} | median HP: {stage2['hp'].median()}")

fig, ax = plt.subplots(figsize=(8, 4))
sns.boxplot(data=evo, x="kind", y="hp", order=["Basic Pokémon", "Stage 1 Pokémon", "Stage 2 Pokémon"], ax=ax, color="#89c2d9")
ax.set_title("HP by evolution stage")
ax.set_xlabel("")
plt.tight_layout()
plt.show()

# %% [notebook cell 19]
trainers = cards[cards["is_trainer"]].copy()
print(trainers["kind"].value_counts().to_string())
print()

# Effect text length as a crude complexity proxy
trainers["effect_len"] = trainers["Effect Explanation"].fillna("").str.len()
print("Mean effect text length by trainer kind:")
print(trainers.groupby("kind")["effect_len"].mean().round(1).to_string())

# Show supporter names (deck-building shortlist seed)
supporters = trainers[trainers["kind"] == "Supporter"][["Card ID", "Card Name", "Effect Explanation"]].copy()
supporters["Effect Explanation"] = supporters["Effect Explanation"].fillna("").str.slice(0, 140)
print(f"\nSupporters in pool: {len(supporters)}")
display(supporters.head(15))

# %% [notebook cell 21]
# Best flat attack per card
best_flat = (
    atk[atk["damage_kind"] == "flat"]
    .sort_values("damage_base", ascending=False)
    .drop_duplicates("Card ID")
    [["Card ID", "Move Name", "Cost", "damage_base", "energy_cost", "dmg_per_energy"]]
    .rename(columns={
        "Move Name": "best_move",
        "Cost": "best_cost",
        "damage_base": "best_damage",
        "energy_cost": "best_energy",
        "dmg_per_energy": "best_dpe",
    })
)

scored = pokemon.merge(best_flat, on="Card ID", how="left")
scored["best_damage"] = scored["best_damage"].fillna(0)
scored["best_dpe"] = scored["best_dpe"].fillna(0)
scored["best_energy"] = scored["best_energy"].fillna(99)

# Min-max helpers
def mm(s):
    s = s.astype(float)
    lo, hi = s.min(), s.max()
    if hi == lo:
        return pd.Series(0.0, index=s.index)
    return (s - lo) / (hi - lo)

scored["score"] = (
    0.35 * mm(scored["hp"].fillna(0))
    + 0.30 * mm(scored["best_damage"])
    + 0.25 * mm(scored["best_dpe"])
    + 0.10 * mm(4 - scored["retreat"].clip(0, 4))  # lower retreat better
)

# Small bonus for Basic ex (faster prize race potential) and Stage 1 efficiency
scored.loc[scored["is_ex"] & (scored["kind"] == "Basic Pokémon"), "score"] += 0.05
scored.loc[scored["kind"] == "Stage 1 Pokémon", "score"] += 0.02

top = scored.sort_values("score", ascending=False)[
    ["Card ID", "Card Name", "kind", "type_name", "hp", "retreat", "best_move", "best_cost", "best_damage", "best_dpe", "score"]
].head(25)

print("Top 25 heuristic Pokémon shortlist:")
display(top.style.format({"hp": "{:.0f}", "best_damage": "{:.0f}", "best_dpe": "{:.1f}", "score": "{:.3f}"}))

# %% [notebook cell 22]
# Type-level archetype snapshot from shortlist
shortlist = scored.sort_values("score", ascending=False).head(80)
arch = (
    shortlist.groupby("type_name")
    .agg(n=("Card ID", "count"), median_hp=("hp", "median"), median_dpe=("best_dpe", "median"), mean_score=("score", "mean"))
    .sort_values("mean_score", ascending=False)
)
print("Shortlist composition by type:")
display(arch.round(2))

fig, ax = plt.subplots(figsize=(9, 4))
sns.barplot(data=arch.reset_index(), x="type_name", y="mean_score", color="#2a6f97", ax=ax)
ax.set_title("Mean heuristic score by type (top-80 shortlist)")
ax.set_xlabel("Type")
ax.set_ylabel("Mean score")
plt.xticks(rotation=35, ha="right")
plt.tight_layout()
plt.show()

# %% [notebook cell 25]
out_dir = Path("/kaggle/working") if Path("/kaggle/working").exists() else Path(".")
out_dir.mkdir(parents=True, exist_ok=True)

cards_out = cards.copy()
pokemon_out = scored[
    ["Card ID", "Card Name", "Expansion", "kind", "type_name", "weakness_name", "hp", "retreat",
     "is_ex", "best_move", "best_cost", "best_damage", "best_energy", "best_dpe", "score", "Rule", "Category"]
].sort_values("score", ascending=False)

attacks_out = atk[
    ["Card ID", "Card Name", "Move Name", "Cost", "Damage", "damage_base", "damage_kind",
     "energy_cost", "dmg_per_energy", "Effect Explanation"]
]

cards_out.to_csv(out_dir / "unique_cards.csv", index=False)
pokemon_out.to_csv(out_dir / "pokemon_scored.csv", index=False)
attacks_out.to_csv(out_dir / "attacks_parsed.csv", index=False)
top.to_csv(out_dir / "top25_pokemon_shortlist.csv", index=False)

print("Wrote:")
for p in sorted(out_dir.glob("*.csv")):
    if p.name.startswith(("unique_", "pokemon_", "attacks_", "top25_")):
        print(f"  {p} ({p.stat().st_size:,} bytes)")

print("\nDone. Next steps:")
print("  1) Build / iterate the Simulation Category agent using the shortlist as a deck seed.")
print("  2) Log matchup & stability metrics from self-play.")
print("  3) Draft the Strategy Writeup (≤2000 words) with Model / Deck / Report sections.")
