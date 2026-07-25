# Extracted from busyaprime__pokemon-tcg-energy-economy.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import re
import glob
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

plt.rcParams["figure.dpi"] = 110
plt.rcParams["axes.spines.top"] = False
plt.rcParams["axes.spines.right"] = False
plt.rcParams["axes.grid"] = True
plt.rcParams["grid.alpha"] = 0.25
plt.rcParams["font.size"] = 11


def find_card_csv():
    candidates = [
        "/kaggle/input/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv",
        "data/ptcgstrat/EN_Card_Data.csv",
    ]
    for path in candidates:
        if Path(path).exists():
            return path
    roots = [
        "/kaggle/input/pokemon-tcg-ai-battle-challenge-strategy",
        "/kaggle/input",
        "data",
        ".",
    ]
    for root in roots:
        hits = glob.glob(f"{root}/**/EN_Card_Data.csv", recursive=True)
        if hits:
            return hits[0]
        hits = glob.glob(f"{root}/**/*Card_Data*.csv", recursive=True)
        if hits:
            return sorted(hits)[0]
    raise FileNotFoundError("Could not locate the card data CSV.")


cards_raw = pd.read_csv(find_card_csv())
print("Rows:", len(cards_raw), "| Unique cards:", cards_raw["Card ID"].nunique())
print("Columns:", list(cards_raw.columns))

# %% [notebook cell 4]
def energy_cost(cost):
    if pd.isna(cost):
        return np.nan
    text = str(cost)
    typed = len(re.findall(r"\{[^}]+\}", text))
    colorless = text.count("●")
    total = typed + colorless
    return total if total > 0 else np.nan


def base_damage(dmg):
    if pd.isna(dmg):
        return np.nan
    match = re.match(r"^(\d+)", str(dmg).strip())
    return float(match.group(1)) if match else np.nan


def is_conditional(dmg):
    return bool(re.search(r"[×x+]", str(dmg))) if pd.notna(dmg) else False


df = cards_raw.copy()
stage_col = "Stage (Pokémon)/Type (Energy and Trainer)"
df["energy"] = df["Cost"].apply(energy_cost)
df["dmg"] = df["Damage"].apply(base_damage)
df["conditional"] = df["Damage"].apply(is_conditional)

# One representative row per card for the stat-based sections.
cards = df.drop_duplicates("Card ID").copy()
is_pokemon = cards[stage_col].astype(str).str.contains("Pokémon")
poke = cards[is_pokemon].copy()

n_pokemon = len(poke)
n_trainer = int((cards[stage_col].isin(["Item", "Supporter", "Stadium"])).sum())
n_energy = int((cards[stage_col].isin(["Basic Energy", "Special Energy"])).sum())
print(f"Pokemon: {n_pokemon} | Trainers: {n_trainer} | Energy: {n_energy}")

# %% [notebook cell 6]
moves = df[(df["energy"].notna()) & (df["dmg"].notna()) & (df["dmg"] > 0)].copy()
moves["dpe"] = moves["dmg"] / moves["energy"]

dpe_table = (
    moves.groupby("energy")["dpe"]
    .agg(["count", "mean", "median"])
    .round(1)
)
dpe_table.index = dpe_table.index.astype(int)
print(dpe_table)

dmg_by_energy = (
    moves.groupby("energy")["dmg"]
    .agg(["mean", "median"])
    .round(1)
)
print()
print("Printed damage by Energy cost:")
print(dmg_by_energy)

med1 = dpe_table.loc[1, "median"]
med2 = dpe_table.loc[2, "median"]
med3 = dpe_table.loc[3, "median"]
jump = (med3 - med2) / med2 * 100

# %% [notebook cell 7]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 4.5))

groups = [moves.loc[moves["energy"] == e, "dmg"] for e in [1, 2, 3, 4]]
ax1.boxplot(groups, showfliers=False,
            medianprops=dict(color="#c0392b", linewidth=2))
ax1.set_xticks([1, 2, 3, 4])
ax1.set_xticklabels(["1", "2", "3", "4"])
ax1.set_xlabel("Energy cost of attack")
ax1.set_ylabel("Printed damage")
ax1.set_title("Damage scales with Energy, but the spread widens")

x = dpe_table.index.values
ax2.plot(x, dpe_table["median"].values, "o-", color="#c0392b", label="median DPE")
ax2.plot(x, dpe_table["mean"].values, "s--", color="#7f8c8d", label="mean DPE")
ax2.set_xlabel("Energy cost of attack")
ax2.set_ylabel("Damage per Energy")
ax2.set_title("The efficiency cliff at 3 Energy")
ax2.set_xticks(x)
ax2.legend(frameon=False)
plt.tight_layout()
plt.show()

# %% [notebook cell 10]
one_energy = moves[moves["energy"] == 1].copy()
top_snipers = (
    one_energy.sort_values("dmg", ascending=False)
    .head(8)[["Card Name", "Move Name", "Cost", "Damage", "conditional"]]
    .reset_index(drop=True)
)
print(top_snipers.to_string(index=False))

cond_share = one_energy["conditional"].mean() * 100
top_dmg = top_snipers["Damage"].iloc[0]
top_card = top_snipers["Card Name"].iloc[0]
print()
print(f"Conditional share among 1-Energy attacks: {cond_share:.0f}%")
print(f"Hardest single-Energy hit: {top_card} for {top_dmg}")

# %% [notebook cell 13]
wall = poke[poke["HP"].notna() & poke["Retreat"].notna()].copy()
wall_table = (
    wall.groupby("Retreat")["HP"]
    .agg(["count", "mean"])
    .round(0)
)
wall_table.index = wall_table.index.astype(int)
wall_table["mean"] = wall_table["mean"].astype(int)
print(wall_table)

hp_r1 = wall_table.loc[1, "mean"]
hp_r4 = wall_table.loc[4, "mean"]
mult = hp_r4 / hp_r1

fig, ax = plt.subplots(figsize=(7.5, 4.3))
bars = ax.bar(wall_table.index.astype(str), wall_table["mean"],
              color="#2c6fbb", width=0.6)
for b, n in zip(bars, wall_table["count"].astype(int)):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 3,
            f"n={n}", ha="center", fontsize=9, color="#555")
ax.set_xlabel("Retreat cost (Energy to switch out)")
ax.set_ylabel("Average HP")
ax.set_title("Heavier walls cost more to move")
plt.tight_layout()
plt.show()

# %% [notebook cell 16]
poke = poke.copy()
poke["rule_group"] = poke["Rule"].fillna("Regular")
order = ["Regular", "Pokémon ex", "Mega Pokémon ex"]
ex_table = (
    poke[poke["rule_group"].isin(order)]
    .groupby("rule_group")["HP"]
    .agg(["count", "mean", "max"])
    .reindex(order)
    .round(0)
)
ex_table[["mean", "max"]] = ex_table[["mean", "max"]].astype(int)
print(ex_table)

hp_reg = ex_table.loc["Regular", "mean"]
hp_ex = ex_table.loc["Pokémon ex", "mean"]
hp_mega = ex_table.loc["Mega Pokémon ex", "mean"]
prem_ex = (hp_ex / hp_reg - 1) * 100
prem_mega = (hp_mega / hp_reg - 1) * 100

fig, ax = plt.subplots(figsize=(7.5, 4.3))
colors = ["#7f8c8d", "#e0a82e", "#c0392b"]
bars = ax.bar(order, ex_table["mean"], color=colors, width=0.6)
for b, v in zip(bars, ex_table["mean"]):
    ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 4,
            str(int(v)), ha="center", fontsize=10)
ax.set_ylabel("Average HP")
ax.set_title("The ex tax: more HP, but two prizes on the line")
plt.tight_layout()
plt.show()

# %% [notebook cell 19]
type_names = {
    "G": "Grass", "R": "Fire", "W": "Water", "L": "Lightning", "P": "Psychic",
    "F": "Fighting", "D": "Darkness", "M": "Metal", "C": "Colorless", "N": "Dragon",
}
typed = poke[poke["Type"].notna()].copy()
typed["type_code"] = typed["Type"].str.extract(r"\{([^}]+)\}")
attacker_pop = typed["type_code"].value_counts()
weak_target = poke["Weakness"].dropna().str.extract(r"\{([^}]+)\}")[0].value_counts()

meta = pd.DataFrame({"attackers": attacker_pop, "targeted_by": weak_target}).fillna(0)
meta = meta[meta["attackers"] > 0].astype(int)
meta["leverage"] = (meta["targeted_by"] / meta["attackers"]).round(2)
meta.index = [type_names.get(i, i) for i in meta.index]
meta = meta.sort_values("leverage", ascending=False)
print(meta.to_string())

top_lev = meta.index[0]
top_lev_val = meta["leverage"].iloc[0]
top_lev_atk = int(meta["attackers"].iloc[0])

# %% [notebook cell 20]
plot_meta = meta[meta["leverage"] > 0]
fig, ax = plt.subplots(figsize=(8.5, 4.6))
colors = ["#c0392b" if v >= 1 else "#2c6fbb" for v in plot_meta["leverage"]]
ax.barh(plot_meta.index[::-1], plot_meta["leverage"][::-1], color=colors[::-1])
ax.axvline(1.0, color="#444", linestyle="--", linewidth=1)
ax.set_xlabel("Weakness-target leverage  (times targeted / number of attackers)")
ax.set_title("Fire and Lightning are scarce but heavily exploited as weaknesses")
plt.tight_layout()
plt.show()
