# Extracted from the-arena-ladder-compressed-in-18-days.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
import os, glob, json
import numpy as np, pandas as pd, matplotlib.pyplot as plt
plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "figure.dpi": 120,
                     "font.size": 10.5, "axes.grid": True, "grid.alpha": 0.25, "font.family": "DejaVu Sans"})
INK, PAPER, HL, GD, BL, ASH = "#0E1B24", "#F5F3EC", "#C24A38", "#C9A227", "#5B7A8C", "#8A8577"

def find(name, pats):
    for p in pats:
        h = glob.glob(p, recursive=True)
        if h: return sorted(h)[0]
    return None
man = find("manifest.csv", ["/kaggle/input/**/manifest.csv", "D:/kaggle/ptcg_data/manifest.csv"])
m = pd.read_csv(man).sort_values("date").reset_index(drop=True)
print("ladder manifest:", os.path.basename(man), "| rows:", len(m), "| dates", m.date.iloc[0], "to", m.date.iloc[-1])

med0, medpk = m.median_avg_score.iloc[0], m.median_avg_score.max()
medpk_date = m.loc[m.median_avg_score.idxmax(), "date"]
toppk, toppk_date = m.top_avg_score.max(), m.loc[m.top_avg_score.idxmax(), "date"]
top_last = m.top_avg_score.iloc[-1]
gap0 = m.top_avg_score.iloc[0] - m.median_avg_score.iloc[0]
gap_last = m.top_avg_score.iloc[-1] - m.median_avg_score.iloc[-1]
rise = (medpk - med0) / med0 * 100
print(f"median agent score: {med0:.0f} -> peak {medpk:.0f} on {medpk_date}  (+{rise:.0f} percent)")
print(f"top agent score: peaked {toppk:.0f} on {toppk_date}, then slipped to {top_last:.0f}")
print(f"top minus median gap: {gap0:.0f} on day one -> {gap_last:.0f} on {m.date.iloc[-1]}")

fig, ax = plt.subplots(figsize=(9.0, 4.6))
x = pd.to_datetime(m.date)
ax.plot(x, m.top_avg_score, color=HL, lw=2, marker="o", ms=3, label="top agents")
ax.plot(x, m.median_avg_score, color=BL, lw=2, marker="o", ms=3, label="median agent")
ax.fill_between(x, m.median_avg_score, m.top_avg_score, color=ASH, alpha=0.12)
ax.set_ylabel("average ladder score"); ax.set_title("The top plateaus while the median climbs, the gap compresses")
ax.legend(loc="lower right", framealpha=0.9); fig.autofmt_xdate(); plt.tight_layout(); plt.show()

# %% [notebook cell 7]
tot = int(m.episode_count.sum()); pk = int(m.episode_count.max()); pkd = m.loc[m.episode_count.idxmax(), "date"]
print(f"episodes over the window: total {tot}, peak {pk} on {pkd}, mean {m.episode_count.mean():.0f} per day")
fig, ax = plt.subplots(figsize=(9.0, 3.6))
ax.bar(pd.to_datetime(m.date), m.episode_count, color=BL, width=0.7)
ax.set_ylabel("episodes per day"); ax.set_title(f"Arena volume, {tot} games over the window")
fig.autofmt_xdate(); plt.tight_layout(); plt.show()

# %% [notebook cell 11]
cardf = find("EN_Card_Data.csv", ["/kaggle/input/**/EN_Card_Data.csv", "D:/kaggle/data/ptcgstrat/EN_Card_Data.csv"])
c = pd.read_csv(cardf)
idcol = "Card ID"; catcol = [k for k in c.columns if k.strip().lower().startswith("category")]
print("card table:", os.path.basename(cardf), "| rows", len(c), "| columns", len(c.columns))
print("unique card ids:", c[idcol].nunique(), "(rows exceed cards because each attack is its own row)")
if catcol:
    top = c.drop_duplicates(idcol)[catcol[0]].value_counts().head(6)
    print("a few card categories:", {k: int(v) for k, v in top.items()})

def deck_is_legal(card_names, size=60, copy_limit=4):
    from collections import Counter
    n = len(card_names); counts = Counter(card_names)
    def is_basic_energy(name): return name.strip().lower().endswith("energy") and "basic" in name.strip().lower()
    over = {k: v for k, v in counts.items() if v > copy_limit and not is_basic_energy(k)}
    ok = (n == size) and not over
    return ok, {"size": n, "needs": size, "over_limit_cards": over}
demo = ["Pikachu ex"]*4 + ["Professor's Research"]*4 + ["Basic Lightning Energy"]*20 + ["Iono"]*4 + ["Boss's Orders"]*4 + ["Pokeball"]*4 + ["Dragapult ex"]*4 + ["Rare Candy"]*4 + ["Ultra Ball"]*4 + ["Switch"]*4 + ["Nest Ball"]*4
ok, why = deck_is_legal(demo)
print("demo deck legal:", ok, "|", why)
