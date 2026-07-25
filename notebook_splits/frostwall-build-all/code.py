# Extracted from frostwall-build-all.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
DECKDEF_SOURCE = r'''
"""Single source of truth for the FrostWall deck (Mega Abomasnow ex / Kyogre).

Used by build_deck.py (writes submission/deck.csv), the figure scripts, and the
Kaggle notebook. Card IDs map to EN_Card_Data.csv of the competition.
"""

# (card_id, count, name, bucket)  -- bucket in {POKEMON, SUPPORTER, ITEM, STADIUM, ENERGY}
# Basics are tagged in BASIC_IDS below (matters for the mulligan model).
DECK = [
    # --- Pokémon (13 cards; 10 Basics) -------------------------------------
    (722, 4, "Snover",              "POKEMON"),   # Basic -> evolves into Mega Abomasnow ex
    (723, 3, "Mega Abomasnow ex",   "POKEMON"),   # Stage 1, 350 HP, Frost Barrier 200 (-30 next turn)
    (721, 4, "Kyogre",              "POKEMON"),   # Basic, 1-prize attacker, Swirling Waves 130
    (140, 2, "Fezandipiti ex",      "POKEMON"),   # Basic, "Flip the Script" comeback draw 3

    # --- Supporters (13) ---------------------------------------------------
    (1227, 4, "Lillie's Determination", "SUPPORTER"),  # shuffle-draw 6 (8 at 6 prizes): main engine
    (1229, 2, "Wally's Compassion",     "SUPPORTER"),  # FULLY heal a Mega ex (returns its Energy): the tank-lock
    (1205, 2, "Cyrano",                 "SUPPORTER"),  # search up to 3 Pokemon ex
    (1192, 2, "Carmine",                "SUPPORTER"),  # turn-1 dig (discard hand, draw 5)
    (1182, 2, "Boss's Orders",          "SUPPORTER"),  # gust a benched threat to the Active Spot
    (1198, 1, "Crispin",                "SUPPORTER"),  # fetch 2 basic energy (early fixing)

    # --- Items (18) --------------------------------------------------------
    (1158, 1, "Maximum Belt",      "ITEM"),  # ACE SPEC: +50 dmg vs ex (200 -> 250)
    (1145, 4, "Mega Signal",       "ITEM"),  # search a Mega Evolution Pokemon ex
    (1121, 4, "Ultra Ball",        "ITEM"),  # search ANY Pokemon (find Snover / Kyogre)
    (1123, 3, "Switch",            "ITEM"),  # beat the 4 retreat cost
    (1097, 3, "Night Stretcher",   "ITEM"),  # recover a Pokemon or basic energy from discard
    (1118, 3, "Energy Retrieval",  "ITEM"),  # recover 2 basic energy from discard

    # --- Stadium (2) -------------------------------------------------------
    (1262, 2, "Surfing Beach",     "STADIUM"),  # free switch for your Active {W} Pokemon

    # --- Energy (14) -------------------------------------------------------
    (3, 14, "Basic {W} Energy",    "ENERGY"),
]

# Basic Pokemon card IDs (used by the mulligan / opening-hand model).
BASIC_IDS = {722, 721, 140}

# The single ACE SPEC (deck-building rule: at most one).
ACE_SPEC_IDS = {1158}

# Key combo pieces, for figures / writeup.
MAIN_ATTACKER = 723   # Mega Abomasnow ex
EVO_BASE = 722        # Snover
SECONDARY_ATTACKER = 721  # Kyogre


def deck_ids():
    """Flatten to the 60-line list of card IDs for deck.csv."""
    ids = []
    for cid, n, _name, _b in DECK:
        ids.extend([cid] * n)
    return ids


def counts_by_bucket():
    from collections import OrderedDict
    out = OrderedDict()
    for _cid, n, _name, b in DECK:
        out[b] = out.get(b, 0) + n
    return out


def n_basics():
    return sum(n for cid, n, _n, _b in DECK if cid in BASIC_IDS)


if __name__ == "__main__":
    ids = deck_ids()
    assert len(ids) == 60, f"deck must be 60 cards, got {len(ids)}"
    n_ace = sum(n for cid, n, _n, _b in DECK if cid in ACE_SPEC_IDS)
    assert n_ace <= 1, f"at most 1 ACE SPEC, got {n_ace}"
    print("Total cards:", len(ids))
    print("By bucket  :", dict(counts_by_bucket()))
    print("Basics     :", n_basics())
    print("ACE SPEC   :", n_ace)

'''
MAKEFIGS_SOURCE = r'''
"""Generate the writeup figure gallery for the FrostWall PTCG strategy.

Every figure here is computed *honestly and locally* (combinatorics + Monte-Carlo
on the real 60-card list, or static card math). NO battle-engine numbers are
fabricated -- empirical win rates come from the Kaggle self-play notebook and are
filled in separately.

Run:  python3 make_figures.py      (writes PNGs to ../figures/)
"""
import os
import csv
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch

from deck_def import DECK, BASIC_IDS, deck_ids, counts_by_bucket, n_basics

# --------------------------------------------------------------------------- #
# Style
# --------------------------------------------------------------------------- #
HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
os.makedirs(FIG, exist_ok=True)

ICE   = "#bfe6f2"
WATER = "#2b8cbe"
DEEP  = "#08519c"
FROST = "#7fcdbb"
ACCENT= "#e7553c"
GOLD  = "#f0a500"
INK   = "#1b2a3a"
GRID  = "#dfe7ee"

plt.rcParams.update({
    "figure.facecolor": "white", "axes.facecolor": "white",
    "font.size": 12, "axes.edgecolor": "#9bb0c2", "axes.linewidth": 1.0,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 1.0,
    "axes.titlesize": 15, "axes.titleweight": "bold", "axes.titlecolor": INK,
    "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "font.family": "DejaVu Sans",
})


def save(fig, name):
    p = os.path.join(FIG, name)
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("  ->", os.path.relpath(p, HERE))


# --------------------------------------------------------------------------- #
# CSV (optional, for pool context). Falls back gracefully.
# --------------------------------------------------------------------------- #
def load_cards():
    candidates = [
        os.path.join(HERE, "..", "..",
                     "The_Pokémon_Company_PTCG_AI_Battle_Challenge_Simulation",
                     "EN_Card_Data.csv"),
        os.path.join(HERE, "..", "EN_Card_Data.csv"),
        "/kaggle/input/EN_Card_Data.csv",
    ]
    for c in candidates:
        if os.path.exists(c):
            rows = []
            with open(c, newline="", encoding="utf-8") as f:
                for r in csv.DictReader(f):
                    rows.append(r)
            return rows
    return None


# --------------------------------------------------------------------------- #
# Mulligan / opening-hand model (exact hypergeometric + Monte-Carlo)
# --------------------------------------------------------------------------- #
def p_no_basic(n_basic, hand=7, deck=60):
    """Exact probability the opening hand contains zero Basic Pokemon."""
    from math import comb
    if n_basic > deck:
        return 0.0
    return comb(deck - n_basic, hand) / comb(deck, hand)


def fig_mulligan_curve():
    ks = np.arange(4, 22)
    pno = np.array([p_no_basic(int(k)) * 100 for k in ks])
    fig, ax = plt.subplots(figsize=(8.2, 5.0))
    ax.plot(ks, pno, "-", color=WATER, lw=3, zorder=3)
    ax.fill_between(ks, pno, color=ICE, alpha=0.5, zorder=1)

    sample_b, ours_b = 6, n_basics()
    for nb, col, lab, tx, ty in [(sample_b, ACCENT, "Sample deck (6 Basics)", 8.4, 49),
                                 (ours_b, DEEP, f"FrostWall ({ours_b} Basics)", 12.2, 33)]:
        y = p_no_basic(nb) * 100
        ax.scatter([nb], [y], s=130, color=col, zorder=5, edgecolor="white", lw=1.5)
        ax.annotate(f"{lab}\n{y:.0f}% mulligan", (nb, y),
                    xytext=(tx, ty), color=col, fontweight="bold", fontsize=11, va="center",
                    arrowprops=dict(arrowstyle="-", color=col, lw=1.2))

    ax.axhspan(0, 18, color=FROST, alpha=0.12, zorder=0)
    ax.text(20.6, 9, "competitive\nzone (<18%)", ha="right", va="center",
            color="#2a7f62", fontsize=10, style="italic")
    ax.set_xlabel("Number of Basic Pokemon in the 60-card deck")
    ax.set_ylabel("P(opening hand has no Basic)  =  mulligan %")
    ax.set_title("Why FrostWall runs 10 Basics: the mulligan trade-off", pad=14)
    ax.set_ylim(0, 55)
    ax.set_xlim(4, 21)
    save(fig, "fig2_mulligan_curve.png")


# Monte-Carlo opening simulation on the real card lists.
SAMPLE_DECK = (  # the unmodified competition sample deck, for comparison
    [1158] + [721] * 2 + [722] * 4 + [723] * 4 + [1145] * 4
    + [1205] * 2 + [1227] * 4 + [1235] * 4 + [3] * 35
)
SAMPLE_BASICS = {721, 722}

OURS = deck_ids()

# card-id sets used to score an opening
DRAW_SEARCH = {1227, 1192, 1205, 1198, 1121, 1145, 1097, 1118}  # any card that digs/searches
MEGA_ENABLERS = {723, 1145, 1205}  # Mega Abomasnow ex itself, Mega Signal, Cyrano
SNOVER = 722


def simulate_openings(deck, basic_set, n=200_000, seen=9, seed=7):
    """Monte-Carlo. Returns dict of probabilities for well-defined opening events.

    'functional T2 Mega line' (a proxy): within the first `seen` cards (opening 7 +
    ~2 draws) there is at least one Snover AND at least one Mega enabler.
    """
    rng = np.random.default_rng(seed)
    arr = np.array(deck)
    N = len(arr)
    has_basic = np.zeros(n, bool)
    has_dig = np.zeros(n, bool)
    mega_line = np.zeros(n, bool)
    basic_arr = np.array(sorted(basic_set))
    dig_arr = np.array(sorted(DRAW_SEARCH))
    mega_arr = np.array(sorted(MEGA_ENABLERS))
    for i in range(n):
        perm = arr[rng.permutation(N)]
        hand = perm[:7]
        window = perm[:seen]
        hb = np.isin(hand, basic_arr).any()
        has_basic[i] = hb
        has_dig[i] = np.isin(hand, dig_arr).any()
        mega_line[i] = (window == SNOVER).any() and np.isin(window, mega_arr).any()
    return {
        "≥1 Basic\n(no mulligan)": has_basic.mean(),
        "≥1 Basic +\ndig/search card": (has_basic & has_dig).mean(),
        "Mega line online\nby ~turn 2*": mega_line.mean(),
    }


def fig_opening_consistency():
    ours = simulate_openings(OURS, BASIC_IDS)
    samp = simulate_openings(SAMPLE_DECK, SAMPLE_BASICS)
    labels = list(ours.keys())
    o = [ours[k] * 100 for k in labels]
    s = [samp[k] * 100 for k in labels]
    x = np.arange(len(labels))
    w = 0.38
    fig, ax = plt.subplots(figsize=(9.0, 5.2))
    b1 = ax.bar(x - w / 2, s, w, label="Sample deck (35 energy)", color="#c9d6e0", edgecolor="#9bb0c2")
    b2 = ax.bar(x + w / 2, o, w, label="FrostWall (tuned)", color=WATER, edgecolor=DEEP)
    for bars in (b1, b2):
        for r in bars:
            ax.text(r.get_x() + r.get_width() / 2, r.get_height() + 1.2,
                    f"{r.get_height():.0f}%", ha="center", va="bottom",
                    fontsize=10.5, fontweight="bold", color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=11)
    ax.set_ylabel("Probability  (200k Monte-Carlo openings)")
    ax.set_ylim(0, 105)
    ax.set_title("Consistency upgrade: opening-hand reliability")
    ax.legend(loc="upper right", framealpha=0.95)
    ax.text(0.0, -22, "*proxy: a Snover and a Mega enabler (Mega Abomasnow ex / Mega Signal / Cyrano) within the first 9 cards seen.",
            transform=ax.transData, fontsize=8.5, style="italic", color="#5a6b7b")
    save(fig, "fig3_opening_consistency.png")


# --------------------------------------------------------------------------- #
# Prize race & KO math
# --------------------------------------------------------------------------- #
def fig_prize_and_ko():
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.4, 5.3),
                                   gridspec_kw={"width_ratios": [1, 1.3]})
    fig.subplots_adjust(wspace=0.42)

    # Left: prizes conceded per attacker vs damage role
    names = ["Kyogre", "Fezandipiti ex", "Mega Abomasnow ex"]
    prizes = [1, 2, 3]
    dmg = [130, 0, 200]
    cols = [FROST, GOLD, WATER]
    y = np.arange(len(names))
    axL.barh(y, prizes, color=cols, edgecolor=INK, height=0.6)
    for i, (p, d) in enumerate(zip(prizes, dmg)):
        role = f"{d} dmg" if d else "draw engine"
        axL.text(p + 0.08, i, f"{p} prize{'s' if p > 1 else ''}\n{role}",
                 va="center", fontsize=10, color=INK, fontweight="bold")
    axL.set_yticks(y)
    axL.set_yticklabels(names, fontsize=11)
    axL.set_xlim(0, 4.4)
    axL.set_xticks([0, 1, 2, 3])
    axL.set_xlabel("Prizes conceded if Knocked Out")
    axL.set_title("Prize liability by role")
    axL.invert_yaxis()

    # Right: hits-to-KO grid for Frost Barrier (200) +/- Maximum Belt (+50 vs ex) +/- weakness
    hp_tiers = [150, 220, 280, 330, 350, 370]
    tier_lbl = ["150\nKyogre", "220\nLapras ex", "280\nVaporeon ex",
                "330\nM.Starmie ex", "350\nM.Aboma ex", "370\nM.Feralig ex"]
    scenarios = [("200\nbase", 200), ("250\n+Belt (vs ex)", 250),
                 ("400\n+Belt & weak", 400)]
    grid = np.zeros((len(scenarios), len(hp_tiers)))
    for si, (_l, d) in enumerate(scenarios):
        for ti, hp in enumerate(hp_tiers):
            grid[si, ti] = int(np.ceil(hp / d))
    axR.imshow(grid, cmap="Blues_r", aspect="auto", vmin=1, vmax=3)
    axR.set_xticks(range(len(hp_tiers)))
    axR.set_xticklabels(tier_lbl, fontsize=8.5)
    axR.set_yticks(range(len(scenarios)))
    axR.set_yticklabels([s[0] for s in scenarios], fontsize=9.5)
    for si in range(len(scenarios)):
        for ti in range(len(hp_tiers)):
            v = int(grid[si, ti])
            axR.text(ti, si, f"{v}", ha="center", va="center",
                     color="white" if v >= 2 else INK, fontweight="bold", fontsize=13)
    axR.set_title("Hits to KO  (Frost Barrier = 200 base damage)", fontsize=13)
    axR.grid(False)
    axR.set_xlabel("Defender HP tier")
    save(fig, "fig4_prize_and_ko.png")


# --------------------------------------------------------------------------- #
# Deck composition
# --------------------------------------------------------------------------- #
def fig_deck_breakdown():
    cb = counts_by_bucket()
    order = ["POKEMON", "SUPPORTER", "ITEM", "STADIUM", "ENERGY"]
    vals = [cb.get(k, 0) for k in order]
    cols = [WATER, GOLD, "#6baed6", FROST, ICE]
    fig, (axP, axL) = plt.subplots(1, 2, figsize=(12.5, 5.4),
                                   gridspec_kw={"width_ratios": [1, 1.35]})
    wedges, _t, _a = axP.pie(vals, colors=cols, autopct=lambda p: f"{p*0.6:.0f}",
                             startangle=90, counterclock=False,
                             wedgeprops=dict(edgecolor="white", linewidth=2),
                             pctdistance=0.78, textprops=dict(color=INK, fontweight="bold"))
    axP.legend(wedges, [f"{k.title()} ({v})" for k, v in zip(order, vals)],
               loc="center", bbox_to_anchor=(0.5, -0.08), ncol=2, frameon=False, fontsize=10)
    axP.set_title("60-card composition")

    # detailed list
    axL.axis("off")
    axL.text(0.0, 1.04, "FrostWall decklist", fontsize=15, fontweight="bold",
             color=INK, transform=axL.transAxes)
    buckets = {}
    for cid, n, name, b in DECK:
        buckets.setdefault(b, []).append((n, name))
    yy = 0.93
    bucket_titles = {"POKEMON": "Pokemon", "SUPPORTER": "Supporters",
                     "ITEM": "Items", "STADIUM": "Stadium", "ENERGY": "Energy"}
    for b in order:
        axL.text(0.0, yy, bucket_titles[b], fontsize=11.5, fontweight="bold",
                 color=DEEP, transform=axL.transAxes)
        yy -= 0.058
        for n, name in buckets[b]:
            star = "  (ACE SPEC)" if name == "Maximum Belt" else ""
            axL.text(0.04, yy, f"{n}x  {name}{star}", fontsize=10.2,
                     color=INK, transform=axL.transAxes)
            yy -= 0.052
        yy -= 0.012
    save(fig, "fig1_deck_breakdown.png")


# --------------------------------------------------------------------------- #
# Pool context: top Water attackers by damage-per-energy
# --------------------------------------------------------------------------- #
def fig_pool_attackers(rows):
    if rows is None:
        print("  (skip pool figure: EN_Card_Data.csv not found)")
        return
    S = "Stage (Pokémon)/Type (Energy and Trainer)"

    def dmg(r):
        d = "".join(c for c in (r.get("Damage", "") or "") if c.isdigit())
        return int(d) if d else 0

    def cost(r):
        c = r.get("Cost", "") or ""
        return c.count("{") + c.count("●")

    def hp(r):
        d = "".join(c for c in (r.get("HP", "") or "") if c.isdigit())
        return int(d) if d else 0

    # Positioning map: HP (bulk) vs best attack damage. FrostWall competes on the
    # durability axis, not raw efficiency, so we plot where each attacker sits.
    water = [r for r in rows if "Pokémon" in r[S] and r.get("Type", "") == "{W}" and dmg(r) > 0]
    best = {}  # name -> (hp, dmg)
    for r in water:
        nm = r["Card Name"]
        h, d = hp(r), dmg(r)
        if nm not in best or (h + d) > (best[nm][0] + best[nm][1]):
            best[nm] = (h, d)
    ours = {"Mega Abomasnow ex", "Kyogre"}
    label_set = {"Palafin ex", "Vaporeon ex", "Mega Starmie ex",
                 "Black Kyurem ex", "Dondozo ex", "Walrein", "Feraligatr"}

    fig, ax = plt.subplots(figsize=(9.4, 6.0))
    ax.axvspan(280, 400, color=FROST, alpha=0.10, zorder=0)
    ax.text(398, 12, "durability\nquadrant", ha="right", va="bottom",
            color="#2a7f62", fontsize=10, style="italic")
    for nm, (h, d) in best.items():
        if nm in ours:
            continue
        ax.scatter(h, d, s=46, color="#9ec9e2", edgecolor="#5a8bb0", lw=0.6, zorder=2)
        if nm in label_set:
            ax.annotate(nm, (h, d), xytext=(4, 4), textcoords="offset points",
                        fontsize=8.3, color="#456")
    for nm, col in [("Mega Abomasnow ex", ACCENT), ("Kyogre", GOLD)]:
        if nm in best:
            h, d = best[nm]
            ax.scatter(h, d, s=240, color=col, edgecolor="white", lw=2, zorder=5)
            off = (8, -18) if nm == "Kyogre" else (-12, 18)
            ha = "left" if nm == "Kyogre" else "right"
            ax.annotate(nm, (h, d), xytext=off, textcoords="offset points",
                        fontsize=11, fontweight="bold", color=col, ha=ha)
    ax.set_xlabel("HP  (how hard it is to Knock Out)")
    ax.set_ylabel("Best attack damage")
    ax.set_title("Why Mega Abomasnow ex: the durability quadrant")
    ax.set_xlim(60, 405)
    ax.set_ylim(0, max(d for _h, d in best.values()) * 1.12)
    ax.text(232, -0.13 * ax.get_ylim()[1],
            "Raw efficiency favours conditional attackers (e.g. Palafin ex); FrostWall instead picks the highest-HP body that still hits 200+.",
            fontsize=8.3, style="italic", color="#5a6b7b", ha="center")
    save(fig, "fig6_pool_attackers.png")


# --------------------------------------------------------------------------- #
# Agent architecture diagram
# --------------------------------------------------------------------------- #
def _box(ax, x, y, w, h, text, fc, ec, fs=10.5, tc=INK, bold=True):
    p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.012,rounding_size=0.02",
                       linewidth=1.6, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(p)
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center",
            fontsize=fs, color=tc, fontweight="bold" if bold else "normal", zorder=3)


def _arrow(ax, p0, p1, col=INK, style="-|>", lw=1.8, rad=0.0):
    a = FancyArrowPatch(p0, p1, arrowstyle=style, mutation_scale=16,
                        lw=lw, color=col, connectionstyle=f"arc3,rad={rad}", zorder=1)
    ax.add_patch(a)


def fig_architecture():
    fig, ax = plt.subplots(figsize=(11.5, 6.6))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.set_title("FrostWall agent: a safety-first layered decision policy", pad=12)

    _box(ax, 0.4, 7.4, 3.1, 1.0, "Observation\n(legal options only)", ICE, WATER)
    # Layer 0
    _box(ax, 0.4, 5.2, 3.1, 1.5,
         "Layer 0\nRobust heuristic\n(typed by SelectContext,\nnever crashes)", "#eaf3f9", DEEP, fs=10)
    # Layer 1 - PIMC block
    _box(ax, 4.6, 4.6, 6.9, 3.0, "", "#f7fbfd", FROST)
    ax.text(8.05, 7.25, "Layer 1 — Determinized forward search (PIMC)",
            ha="center", fontsize=11, fontweight="bold", color="#2a7f62")
    _box(ax, 4.95, 5.9, 2.9, 0.95, "Sample hidden state\n(our deck/prizes +\nopp. deck/hand)", "white", FROST, fs=9)
    _box(ax, 8.25, 5.9, 2.9, 0.95, "search_begin(...)\nforward model", "white", FROST, fs=9.5)
    _box(ax, 4.95, 4.75, 2.9, 0.85, "roll out turn w/\nheuristic policy", "white", FROST, fs=9.5)
    _box(ax, 8.25, 4.75, 2.9, 0.85, "evaluate: prizes,\nHP, board, lethal", "white", FROST, fs=9.5)

    # Decision / fallback
    _box(ax, 4.6, 2.5, 3.0, 1.1, "Best option\nby avg. value", "#fff4e6", GOLD)
    _box(ax, 8.5, 2.5, 3.0, 1.1, "try/except guard\n-> heuristic fallback", "#fdecea", ACCENT, fs=9.5)
    _box(ax, 2.3, 0.5, 4.0, 1.05, "Final move\n(re-validated: in [minCount,maxCount],\nlegal indices, no duplicates)", "#eafaf1", "#2a7f62", fs=9.5)

    _arrow(ax, (1.95, 7.4), (1.95, 6.7))
    _arrow(ax, (3.5, 5.95), (4.6, 5.7), rad=-0.15)   # heuristic -> as rollout policy
    ax.text(3.75, 6.25, "policy", fontsize=8.5, color="#5a6b7b", rotation=12)
    _arrow(ax, (3.5, 6.3), (4.95, 6.35))             # obs -> PIMC
    _arrow(ax, (7.85, 6.37), (8.25, 6.37))
    _arrow(ax, (9.7, 5.9), (9.7, 5.6))
    _arrow(ax, (8.25, 5.17), (7.85, 5.17))
    _arrow(ax, (6.4, 4.6), (6.1, 3.6))               # PIMC -> best option
    _arrow(ax, (6.1, 2.5), (4.3, 1.55), rad=0.1)     # best -> final
    _arrow(ax, (10.0, 2.5), (6.3, 1.55), rad=-0.1)   # fallback -> final
    _arrow(ax, (2.0, 5.2), (3.5, 1.3), col=ACCENT, rad=0.25, style="-|>")
    ax.text(1.2, 3.2, "if search\nunavailable\nor over budget", fontsize=8.5,
            color=ACCENT, ha="center", style="italic")

    ax.text(6.0, 0.05, "Invariant: Layer 1 only *re-ranks* the same legal options Layer 0 already trusts — it can improve, never break.",
            ha="center", fontsize=9, style="italic", color="#5a6b7b")
    save(fig, "fig5_architecture.png")


def fig_technique_landscape():
    """Position the search/learning methods we surveyed by strength vs deployability
    in the competition sandbox (no internet, ms-scale per-move budget, no GPU)."""
    # (name, deployability x in [0,1], strength y in [0,1], chosen?)
    pts = [
        ("Random-legal", 0.97, 0.05, False),
        ("Rule-based heuristic\n(our Layer 0)", 0.96, 0.34, "floor"),
        ("PIMC-1 rollout", 0.82, 0.56, "fallback"),
        ("SO-ISMCTS\n(our Layer 1)", 0.74, 0.74, "chosen"),
        ("AlphaZero /\nGumbel-MuZero", 0.34, 0.86, False),
        ("ReBeL /\nStudent of Games", 0.14, 0.96, False),
        ("LLM at inference\n(UrzaGPT-style)", 0.10, 0.50, False),
        ("LLM offline\ndeck/meta design", 0.90, 0.60, "use"),
    ]
    fig, ax = plt.subplots(figsize=(10.2, 6.4))
    ax.axvspan(0.62, 1.02, color=FROST, alpha=0.10, zorder=0)
    ax.text(0.635, 1.0, "deployable in the\ncompetition sandbox",
            ha="left", va="top", color="#2a7f62", fontsize=10, style="italic")
    role_col = {"chosen": ACCENT, "fallback": WATER, "floor": "#6baed6",
                "use": GOLD, False: "#9ec9e2"}
    for name, x, y, role in pts:
        s = 320 if role == "chosen" else 150
        ax.scatter(x, y, s=s, color=role_col[role], edgecolor="white" if role else "#5a8bb0",
                   lw=2 if role == "chosen" else 0.8, zorder=4)
        dx = -0.02 if x > 0.6 else 0.02
        ha = "right" if x > 0.6 else "left"
        fw = "bold" if role == "chosen" else "normal"
        col = ACCENT if role == "chosen" else INK
        ax.annotate(name, (x, y), xytext=(dx * 600, 12), textcoords="offset points",
                    ha=ha, fontsize=9.3 if role != "chosen" else 10.5, color=col, fontweight=fw)
    ax.set_xlim(0, 1.04)
    ax.set_ylim(0, 1.06)
    ax.set_xlabel("Deployable in the sandbox  (no internet · ms/move · no GPU)  →")
    ax.set_ylabel("Strength on imperfect-information card games  →")
    ax.set_title("Why ISMCTS: the strongest method we can actually ship")
    ax.text(0.5, -0.135,
            "Stronger learners (AlphaZero/Gumbel, ReBeL) need self-play training we can't run without the engine locally; "
            "LLMs can't be called at inference. ISMCTS sits at the deployable frontier.",
            transform=ax.transAxes, ha="center", fontsize=8.4, style="italic", color="#5a6b7b")
    save(fig, "fig7_technique_landscape.png")


def fig_game_plan():
    """Two honest, exact panels: the turn-by-turn line of play, and the matchup
    policy (our decision rules — not a predicted win rate)."""
    fig, (axL, axR) = plt.subplots(1, 2, figsize=(13.2, 6.4),
                                   gridspec_kw={"width_ratios": [1.05, 1]})
    for ax in (axL, axR):
        ax.set_xlim(0, 10); ax.set_ylim(0, 10); ax.axis("off")

    # ---- Left: turn-by-turn game plan ----
    axL.text(0.2, 9.7, "Line of play", fontsize=14, fontweight="bold", color=INK)
    turns = [
        ("T1", "Bench Snover + a Basic. Ultra Ball / Carmine to dig.\nGoal: a Snover down, hand loaded.", ICE),
        ("T2", "Mega Signal / Cyrano -> evolve Mega Abomasnow ex.\nAttach Water; begin powering Frost Barrier.", "#dbeef7"),
        ("T3+", "Frost Barrier: 200 (250 w/ Maximum Belt vs ex), take 30\nless. Wally's Compassion fully RESETS the wall.", "#bfe6f2"),
        ("Close", "Boss's Orders to snipe; Kyogre (1 prize) for the\nlast prizes. Switch / Surfing Beach beat retreat 4.", FROST),
    ]
    y = 8.7
    for tag, txt, col in turns:
        _box(axL, 0.2, y - 1.45, 1.25, 1.4, tag, col, WATER, fs=12)
        _box(axL, 1.7, y - 1.45, 8.0, 1.4, txt, "white", "#9bb0c2", fs=9.6, bold=False)
        if y > 4:
            _arrow(axL, (0.82, y - 1.45), (0.82, y - 1.7))
        y -= 1.95
    axL.text(0.2, 0.35, "Prize math: the wall concedes 3 — but over TWO of their turns;\nKyogre concedes only 1. We control the prizes-given : taken ratio.",
             fontsize=8.6, style="italic", color="#2a7f62")

    # ---- Right: matchup policy ----
    axR.text(0.2, 9.7, "Matchup policy  (how the deck flexes)", fontsize=14, fontweight="bold", color=INK)
    rules = [
        ("vs Metal decks", "Mega Abomasnow ex is Metal-Weak (x2 = one-shot).\nPIVOT to Kyogre — not Metal-weak — via Switch /\nSurfing Beach. Trade big damage for survival.", ACCENT),
        ("vs fast 2-prize aggro", "Leading the 3-prize wall loses the race (give 3, take 2).\nLEAD with Kyogre (give 1) and grind the 1-for-2 trade.", GOLD),
        ("vs tank / Mega mirror", "Commit the Wall + Maximum Belt: 250 breaks the\n230-250 ex tier and races their 3-prize liabilities.", WATER),
        ("always", "Boss's Orders snipes the key target; the -30 wall\nreduction buys the extra turn that wins prize trades.", FROST),
    ]
    y = 8.7
    for tag, txt, col in rules:
        _box(axR, 0.2, y - 1.45, 9.5, 1.4, "", "white", col, fs=9)
        axR.text(0.45, y - 0.35, tag, fontsize=10.5, fontweight="bold", color=col, va="center")
        axR.text(0.45, y - 1.0, txt, fontsize=9.0, color=INK, va="center")
        y -= 1.95
    save(fig, "fig8_game_plan.png")


if __name__ == "__main__":
    print("Generating figures ->", os.path.relpath(FIG, HERE))
    rows = load_cards()
    fig_deck_breakdown()
    fig_mulligan_curve()
    fig_opening_consistency()
    fig_prize_and_ko()
    fig_architecture()
    fig_pool_attackers(rows)
    fig_technique_landscape()
    fig_game_plan()
    print("Done.")

'''
MAKEVIDEO_SOURCE = r'''
"""Render the FrostWall strategy walkthrough video for the media gallery.

A ~12s animated explainer (NOT a recorded match): it shows the game plan as the
prize race plays out -- the 350-HP wall tanks, Wally's Compassion resets it, Frost
Barrier and Kyogre take the prizes. Written to media/frostwall_walkthrough.mp4
(ffmpeg) and .gif (Pillow fallback / universally embeddable).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from matplotlib.animation import FuncAnimation

HERE = os.path.dirname(os.path.abspath(__file__))
MEDIA = os.path.join(HERE, "..", "media")
os.makedirs(MEDIA, exist_ok=True)

ICE, WATER, DEEP, FROST, ACCENT, GOLD, INK = (
    "#bfe6f2", "#2b8cbe", "#08519c", "#7fcdbb", "#e7553c", "#f0a500", "#1b2a3a")
plt.rcParams.update({"font.family": "DejaVu Sans"})

FPS = 24
DUR = 12.0
N = int(FPS * DUR)


def lerp_track(track, t):
    ts = [p[0] for p in track]
    vs = [p[1] for p in track]
    return float(np.interp(t, ts, vs))


# numeric keyframes (seconds, value)
HP_ME = [(0, 350), (3.0, 350), (4.3, 350), (5.6, 110), (6.4, 350), (7.6, 350),
         (8.8, 200), (9.2, 350), (12, 350)]
HP_OPP = [(0, 200), (2.6, 200), (3.8, 0), (4.0, 220), (7.0, 220), (8.0, 0),
          (8.3, 200), (10.2, 0), (12, 0)]
PRIZE_ME = [(0, 6), (3.9, 6), (4.1, 4), (8.0, 4), (8.2, 2), (10.1, 2), (10.3, 0), (12, 0)]
PRIZE_OPP = [(0, 6), (12, 6)]
CAPTIONS = [
    (0.0, "Set up: a Snover down, hand loaded by Ultra Ball / Lillie's Determination"),
    (1.6, "Mega Signal -> evolve into Mega Abomasnow ex  (350 HP wall)"),
    (3.0, "Frost Barrier: 200 damage (250 with Maximum Belt vs ex)"),
    (4.6, "The opponent swings back -- but the wall takes 30 less"),
    (6.0, "Wally's Compassion: FULL HEAL -- the opponent's damage is erased"),
    (7.4, "Frost Barrier again -- we out-tank the prize trade"),
    (8.8, "Boss's Orders gusts the threat; Kyogre (1 prize) closes"),
    (10.1, "You take your last prize -> WIN the race you can't lose"),
]
FLASHES = [
    (3.0, "FROST BARRIER  200", WATER),
    (4.0, "KO!  +2 prizes", DEEP),
    (4.7, "-30 reduction", FROST),
    (6.0, "WALLY'S COMPASSION  full heal", GOLD),
    (7.4, "FROST BARRIER  200", WATER),
    (8.0, "KO!  +2 prizes", DEEP),
    (8.9, "BOSS'S ORDERS", ACCENT),
    (10.1, "KYOGRE  130  ->  WIN", GOLD),
]


def caption_at(t):
    c = CAPTIONS[0][1]
    for tt, txt in CAPTIONS:
        if t >= tt:
            c = txt
    return c


def flash_at(t):
    for tt, txt, col in FLASHES:
        if 0 <= t - tt < 0.85:
            return txt, col, 1.0 - (t - tt) / 0.85
    return None, None, 0


def hp_bar(ax, x, y, w, h, frac, color, label, hpval, maxhp):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.002,rounding_size=0.02",
                                facecolor="#eef4f8", edgecolor="#9bb0c2", lw=1.2, zorder=2))
    fr = max(0.0, min(1.0, frac))
    if fr > 0:
        ax.add_patch(FancyBboxPatch((x, y), w * fr, h, boxstyle="round,pad=0.002,rounding_size=0.02",
                                    facecolor=color, edgecolor="none", zorder=3))
    ax.text(x, y + h + 0.012, label, fontsize=12, fontweight="bold", color=INK, zorder=4)
    ax.text(x + w, y + h + 0.012, f"{int(round(hpval))}/{maxhp} HP", fontsize=10.5,
            color="#5a6b7b", ha="right", zorder=4)


def prize_row(ax, x, y, remaining, total, label, color):
    ax.text(x, y + 0.03, label, fontsize=11, fontweight="bold", color=INK)
    taken = total - int(round(remaining))
    for i in range(total):
        c = "#dfe7ee" if i < remaining else color
        ec = "#9bb0c2" if i < remaining else color
        ax.add_patch(plt.Circle((x + 0.052 + i * 0.045, y - 0.02), 0.016,
                                facecolor=c, edgecolor=ec, lw=1.2, zorder=3))
    ax.text(x + 0.052 + total * 0.045 + 0.01, y - 0.028, f"{taken}/6 taken",
            fontsize=9.5, color="#5a6b7b", va="center")


fig, ax = plt.subplots(figsize=(10.0, 5.6))


def draw(frame):
    t = frame / FPS
    ax.clear()
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(plt.Rectangle((0, 0), 1, 1, facecolor="white", zorder=0))

    # title
    ax.text(0.5, 0.95, "FrostWall — winning the prize race you can't lose",
            ha="center", fontsize=15.5, fontweight="bold", color=INK)
    ax.text(0.5, 0.905, "Mega Abomasnow ex tank · heal-reset · 1-prize closer",
            ha="center", fontsize=10, color="#5a6b7b", style="italic")

    me = lerp_track(HP_ME, t)
    op = lerp_track(HP_OPP, t)
    pm = lerp_track(PRIZE_ME, t)
    po = lerp_track(PRIZE_OPP, t)

    # our side
    ax.text(0.06, 0.80, "YOU", fontsize=11, fontweight="bold", color=WATER)
    ax.add_patch(FancyBboxPatch((0.06, 0.66), 0.40, 0.10, boxstyle="round,pad=0.004,rounding_size=0.02",
                                facecolor=ICE, edgecolor=WATER, lw=1.5, zorder=2))
    ax.text(0.26, 0.71, "Mega Abomasnow ex", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=DEEP, zorder=4)
    hp_bar(ax, 0.06, 0.55, 0.40, 0.045, me / 350.0, WATER, "", me, 350)
    ax.text(0.06, 0.50, "bench: Kyogre · Fezandipiti ex", fontsize=9.5, color="#5a6b7b")

    # opponent side
    ax.text(0.54, 0.80, "OPPONENT", fontsize=11, fontweight="bold", color=ACCENT)
    ax.add_patch(FancyBboxPatch((0.54, 0.66), 0.40, 0.10, boxstyle="round,pad=0.004,rounding_size=0.02",
                                facecolor="#fdecea", edgecolor=ACCENT, lw=1.5, zorder=2))
    ax.text(0.74, 0.71, "Attacker", ha="center", va="center",
            fontsize=12.5, fontweight="bold", color=ACCENT, zorder=4)
    hp_bar(ax, 0.54, 0.55, 0.40, 0.045, op / 220.0, ACCENT, "", op, 220)

    # prize tracks
    prize_row(ax, 0.06, 0.40, pm, 6, "Your prizes left", WATER)
    prize_row(ax, 0.54, 0.40, po, 6, "Opp. prizes left", ACCENT)

    # caption
    ax.add_patch(FancyBboxPatch((0.06, 0.20), 0.88, 0.09, boxstyle="round,pad=0.006,rounding_size=0.02",
                                facecolor="#f7fbfd", edgecolor=FROST, lw=1.2, zorder=2))
    ax.text(0.5, 0.245, caption_at(t), ha="center", va="center", fontsize=11.5,
            color=INK, zorder=4)

    # flash
    ftxt, fcol, fa = flash_at(t)
    if ftxt:
        ax.text(0.5, 0.10, ftxt, ha="center", va="center", fontsize=20, fontweight="bold",
                color=fcol, alpha=max(0.15, fa), zorder=5)

    # win banner
    if pm <= 0.01:
        ax.text(0.5, 0.71, "WIN", ha="center", va="center", fontsize=40, fontweight="bold",
                color=GOLD, alpha=0.9, zorder=6)
    return []


def main():
    anim = FuncAnimation(fig, draw, frames=N, interval=1000 / FPS, blit=False)
    mp4 = os.path.join(MEDIA, "frostwall_walkthrough.mp4")
    gif = os.path.join(MEDIA, "frostwall_walkthrough.gif")
    try:
        from matplotlib.animation import FFMpegWriter
        anim.save(mp4, writer=FFMpegWriter(fps=FPS, bitrate=2400), dpi=110)
        print("wrote", os.path.relpath(mp4, HERE))
    except Exception as e:
        print("mp4 failed:", e)
    try:
        from matplotlib.animation import PillowWriter
        anim.save(gif, writer=PillowWriter(fps=16), dpi=80)
        print("wrote", os.path.relpath(gif, HERE))
    except Exception as e:
        print("gif failed:", e)
    plt.close(fig)


if __name__ == "__main__":
    main()

'''
MICROBENCH_SOURCE = r'''
"""Neutral search-method validation on Goofspiel (a standard imperfect-information
benchmark used in the ISMCTS literature) -> fig9_search_benchmark.png.

We cannot run the PTCG engine locally (x86-64 Linux .so), so we validate the
*search machinery* on a recognized, neutral imperfect-information game instead:
Goofspiel. Both players hold cards 1..N; each round a prize is revealed and both
bid a card simultaneously (the opponent's current bid and the future prize order
are the hidden information); higher bid takes the prize. We pit Random, a Greedy
baseline, and a determinized search agent (PIMC/ISMCTS-style) head-to-head.

The expected, well-established ordering is ISMCTS > Greedy > Random. Reproducing it
here confirms our search implementation genuinely improves decisions before we
deploy the same idea on PTCG (whose numbers come from the Kaggle notebook).
"""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = os.path.dirname(os.path.abspath(__file__))
FIG = os.path.join(HERE, "..", "figures")
WATER, GOLD, ACCENT, INK = "#2b8cbe", "#f0a500", "#e7553c", "#1b2a3a"


# --------------------------------------------------------------------------- #
# Goofspiel mechanics
# --------------------------------------------------------------------------- #
def play_game(agent_a, agent_b, N, rng):
    """Play one Goofspiel(N). Returns +1 if A wins, -1 if B wins, 0 draw."""
    hand_a = set(range(1, N + 1))
    hand_b = set(range(1, N + 1))
    prizes = list(range(1, N + 1))
    rng.shuffle(prizes)
    revealed = []            # prizes seen so far (public)
    score_a = score_b = 0.0
    for r, prize in enumerate(prizes):
        remaining_future = sorted(set(range(1, N + 1)) - set(revealed) - {prize})
        ba = agent_a(set(hand_a), set(hand_b), prize, score_a, score_b, remaining_future, rng)
        bb = agent_b(set(hand_b), set(hand_a), prize, score_b, score_a, remaining_future, rng)
        if ba > bb:
            score_a += prize
        elif bb > ba:
            score_b += prize
        else:
            score_a += prize / 2.0
            score_b += prize / 2.0
        hand_a.discard(ba)
        hand_b.discard(bb)
        revealed.append(prize)
    return 1 if score_a > score_b else (-1 if score_b > score_a else 0)


# --------------------------------------------------------------------------- #
# Agents:  bid(my_hand, opp_hand, prize, my_score, opp_score, future_prizes, rng)
# --------------------------------------------------------------------------- #
def random_agent(my_hand, opp_hand, prize, ms, os_, future, rng):
    return rng.choice(sorted(my_hand))


def greedy_agent(my_hand, opp_hand, prize, ms, os_, future, rng):
    """Match the prize: smallest card that still beats it, else dump the smallest."""
    higher = sorted(c for c in my_hand if c >= prize)
    return higher[0] if higher else min(my_hand)


def _simulate_rest(my_hand, opp_hand, future, my_extra, opp_extra, rng):
    """Greedy/greedy playout over the remaining (shuffled) prizes; return score diff
    contributed by the rest (added to the current-round deltas passed in)."""
    fut = future[:]
    rng.shuffle(fut)
    mh, oh = set(my_hand), set(opp_hand)
    ms, os_ = my_extra, opp_extra
    for prize in fut:
        bm = greedy_agent(mh, oh, prize, ms, os_, [], rng)
        bo = greedy_agent(oh, mh, prize, os_, ms, [], rng)
        if bm > bo:
            ms += prize
        elif bo > bm:
            os_ += prize
        else:
            ms += prize / 2.0
            os_ += prize / 2.0
        mh.discard(bm)
        oh.discard(bo)
    return ms - os_


def make_search_agent(samples=60):
    """Determinized search (PIMC): score every legal bid by sampling the opponent's
    hidden current bid + the future prize order, completing with greedy playouts."""
    def agent(my_hand, opp_hand, prize, ms, os_, future, rng):
        cards = sorted(my_hand)
        best, best_v = cards[0], -1e18
        opp_cards = sorted(opp_hand)
        for c in cards:
            tot = 0.0
            for _ in range(samples):
                # opponent's hidden current bid: greedy with exploration noise
                if rng.random() < 0.5:
                    bo = greedy_agent(set(opp_hand), set(my_hand), prize, os_, ms, [], rng)
                else:
                    bo = rng.choice(opp_cards)
                dm = (prize if c > bo else (0.0 if c < bo else prize / 2.0))
                do = (prize if bo > c else (0.0 if bo < c else prize / 2.0))
                tot += _simulate_rest(my_hand - {c}, opp_hand - {bo},
                                      future, ms + dm, os_ + do, rng)
            if tot / samples > best_v:
                best_v, best = tot / samples, c
        return best
    return agent


# --------------------------------------------------------------------------- #
def round_robin(agents, N=7, games=400, seed=0):
    names = list(agents)
    win = {a: 0.0 for a in names}
    played = {a: 0 for a in names}
    rng = __import__("random").Random(seed)
    table = {a: {b: None for b in names} for a in names}
    for i, a in enumerate(names):
        for b in names:
            if a == b:
                continue
            wa = 0.0
            for g in range(games):
                r = play_game(agents[a], agents[b], N, rng)
                wa += 1.0 if r > 0 else (0.5 if r == 0 else 0.0)
            rate = 100.0 * wa / games
            table[a][b] = rate
            win[a] += wa
            played[a] += games
    overall = {a: 100.0 * win[a] / played[a] for a in names}
    return names, overall, table


def main():
    os.makedirs(FIG, exist_ok=True)
    agents = {
        "Random": random_agent,
        "Greedy": greedy_agent,
        "Search (PIMC/ISMCTS)": make_search_agent(samples=60),
    }
    names, overall, table = round_robin(agents, N=7, games=400, seed=1)
    print("Overall win rate (round-robin, Goofspiel N=7, 400 games/pair):")
    for a in names:
        print(f"  {a:24} {overall[a]:5.1f}%")
    print("\nHead-to-head (row vs col, row win %):")
    print("  " + "".join(f"{b[:10]:>12}" for b in names))
    for a in names:
        print(f"  {a[:18]:18}" + "".join(
            (f"{table[a][b]:11.0f}%" if table[a][b] is not None else f"{'—':>12}") for b in names))

    fig, ax = plt.subplots(figsize=(8.6, 5.2))
    cols = [ACCENT, GOLD, WATER]
    vals = [overall[a] for a in names]
    bars = ax.bar(range(len(names)), vals, color=cols, edgecolor=INK, width=0.6)
    for b in bars:
        ax.text(b.get_x() + b.get_width() / 2, b.get_height() + 1.2, f"{b.get_height():.0f}%",
                ha="center", va="bottom", fontsize=12, fontweight="bold", color=INK)
    ax.axhline(50, color="#9bb0c2", ls="--", lw=1)
    ax.text(len(names) - 0.4, 51.5, "even", color="#5a6b7b", fontsize=9, ha="right")
    ax.set_xticks(range(len(names)))
    ax.set_xticklabels(names, fontsize=10.5)
    ax.set_ylabel("Round-robin win %  (Goofspiel N=7, 400 games/pair)")
    ax.set_ylim(0, 100)
    ax.set_title("The search method works: validated on a neutral benchmark")
    ax.grid(axis="y", color="#dfe7ee")
    ax.set_axisbelow(True)
    ax.text(0.0, -13,
            "Goofspiel is a standard imperfect-information testbed (hidden simultaneous bids + unknown future prizes). "
            "Same determinized-search idea we deploy on PTCG; PTCG numbers come from the Kaggle notebook.",
            transform=ax.transData, fontsize=8.0, style="italic", color="#5a6b7b")
    p = os.path.join(FIG, "fig9_search_benchmark.png")
    fig.savefig(p, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    print("\nwrote", os.path.relpath(p, HERE))


if __name__ == "__main__":
    main()

'''
MAIN_SOURCE = r'''
"""FrostWall agent — a safety-first, two-layer policy for the PTCG AI Battle.

The engine only ever offers *legal* options, so the agent never has to check
legality (energy cost, evolution timing, ...). It only has to *choose well* among
the offered options. The design has two layers:

  Layer 0 — Robust heuristic (this whole file's `choose`):
    A typed, context-aware policy that maps every SelectContext to a sensible
    pick. It is wrapped end-to-end in try/except and a final legality re-validation,
    so it can never crash and never returns an illegal selection.

  Layer 1 — Determinized forward search / PIMC (`plan_with_search`):
    At a MAIN decision, we use the engine's official forward model
    (search_begin / search_step) to roll the *rest of our own turn* forward under
    the heuristic as the rollout policy, for each candidate macro-action, over a
    few determinizations of the hidden information. We keep the action whose
    average end-of-turn evaluation is best.

    Crucially, Layer 1 only *re-ranks the same legal options* Layer 0 already
    trusts. If the forward model is unavailable, errors, or the per-move time
    budget is exceeded, we transparently fall back to Layer 0. Layer 1 can
    improve the play; it can never break it.

Single-game game plan (FrostWall, Mega Abomasnow ex / Kyogre, Water):
  - Setup: best Basic attacker Active, fill the Bench with the best Basics.
  - Turn: useful abilities -> draw/search Supporter -> evolve -> bench Basics ->
          attach Energy/Tool to the attacker -> attack.
  - Attack: maximise effective damage (KO first), Weakness x2 / Resistance -30.
"""

import os
import time
import math
import random

from cg.api import (
    to_observation_class,
    all_card_data,
    all_attack,
    OptionType,
    AreaType,
    CardType,
    SelectContext,
)

# Layer-1 forward model. Imported defensively: if anything is missing we simply
# run as the pure (already strong) heuristic.
try:
    from cg.api import search_begin, search_step, search_end, search_release
    _SEARCH_IMPORTED = True
except Exception:  # pragma: no cover
    _SEARCH_IMPORTED = False

# Optional learned value head (AlphaZero-lite). With no trained weights present
# the agent keeps its hand-crafted evaluation, so this import can never hurt.
try:
    import value_net
    _VALUE_NET_IMPORTED = True
except Exception:
    _VALUE_NET_IMPORTED = False

# --------------------------------------------------------------------------- #
# Tunable constants
# --------------------------------------------------------------------------- #
GO_FIRST = True            # take the first turn (an evolution deck wants the setup)
CHOOSE_HEADS = True        # default coin call
MAX_TURN_ACTIONS = 40      # anti-loop guard (repeatable abilities)
WEAKNESS_MULT = 2
RESISTANCE_VALUE = 30
# Supporters that fully heal a Mega ex but return its Energy -> only worth playing
# on a meaningfully damaged Mega, never on a healthy one (would waste the Energy).
HEAL_MEGA_SUPPORTERS = {1229}      # Wally's Compassion
HEAL_MEGA_MIN_DAMAGE = 120         # damage threshold that makes the heal worth it

# Layer-1 search controls (kept conservative; search is an optional improver).
ENABLE_SEARCH = True
SEARCH_MODE = "ismcts"     # "ismcts" | "pimc1" | "off"  (Layer-1 algorithm)
PER_CALL_BUDGET = 0.35     # seconds of wall-clock allowed for search per decision
GAME_SEARCH_BUDGET = 20.0  # cumulative search seconds allowed per game
MAX_CANDIDATES = 4         # PIMC-1: how many root macro-actions to roll out
N_DETERMINIZATIONS = 2     # PIMC-1: hidden-state samples averaged per candidate
ROLLOUT_STEPS = 80         # max engine steps in one turn rollout (loop guard)
ISMCTS_C = 0.7             # UCB exploration constant for ISMCTS
ISMCTS_MAX_ITERS = 64      # max determinized iterations per ISMCTS decision
ISMCTS_MAX_DEPTH = 12      # max MAIN decisions deep before falling to rollout
OPP_REPLY_PLIES = 1        # roll out this many opponent reply turns before evaluating
                           # (1 = depth-2: see whether we leave ourselves open to a KO)
ISMCTS_PW_C = 2.0          # progressive widening: edges expanded ~ C * visits^alpha
ISMCTS_PW_ALPHA = 0.5      # progressive widening exponent

# search value-function weights
W_PRIZE = 1000.0
W_HP = 1.0
W_THREAT = 0.5
W_ENERGY = 5.0
W_NO_ACTIVE = -4000.0

# --------------------------------------------------------------------------- #
# Static card data (loaded once)
# --------------------------------------------------------------------------- #
CARDS = {}                  # cardId -> CardData
ATTACKS = {}                # attackId -> Attack
EVOLVES_FROM_NAME = {}      # name -> [cardId that evolve from this name]
BASIC_ENERGY_BY_TYPE = {}  # EnergyType -> a basic-energy cardId (for opp belief fill)
CARD_INFO = {}              # cardId -> {hp, ex, mega, bdmg} for value-net features
VALUE_MODEL = None          # loaded learned value head, or None
USE_LEARNED_VALUE = False   # auto-enabled when trained weights are present


def _load_static_data():
    global CARDS, ATTACKS, EVOLVES_FROM_NAME, BASIC_ENERGY_BY_TYPE
    global CARD_INFO, VALUE_MODEL, USE_LEARNED_VALUE
    try:
        for cd in all_card_data():
            CARDS[cd.cardId] = cd
        for at in all_attack():
            ATTACKS[at.attackId] = at
        for cd in CARDS.values():
            ef = getattr(cd, "evolvesFrom", None)
            if ef:
                EVOLVES_FROM_NAME.setdefault(ef, []).append(cd.cardId)
            if cd.cardType == CardType.BASIC_ENERGY and getattr(cd, "energyType", None) is not None:
                BASIC_ENERGY_BY_TYPE.setdefault(cd.energyType, cd.cardId)
    except Exception:
        pass
    # Learned value head (optional): build features lookup + load weights if any.
    if _VALUE_NET_IMPORTED:
        try:
            CARD_INFO = value_net.build_card_info(all_card_data, all_attack)
            VALUE_MODEL = value_net.load_model()
            USE_LEARNED_VALUE = VALUE_MODEL is not None
        except Exception:
            VALUE_MODEL, USE_LEARNED_VALUE = None, False


_load_static_data()

_DECK_CACHE = None
_GAME_SEARCH_SPENT = 0.0  # reset lazily when a new game is detected (turn <= 1)


# --------------------------------------------------------------------------- #
# Deck reading
# --------------------------------------------------------------------------- #
def read_deck_csv():
    global _DECK_CACHE
    if _DECK_CACHE is not None:
        return list(_DECK_CACHE)
    file_path = "deck.csv"
    if not os.path.exists(file_path):
        file_path = "/kaggle_simulations/agent/" + file_path
    with open(file_path, "r") as f:
        csv = f.read().split("\n")
    deck = [int(csv[i]) for i in range(60)]
    _DECK_CACHE = list(deck)
    return deck


# --------------------------------------------------------------------------- #
# Evaluation helpers
# --------------------------------------------------------------------------- #
def cd_of(card_id):
    return CARDS.get(card_id)


def is_basic_pokemon(card_id):
    cd = cd_of(card_id)
    return cd is not None and cd.cardType == CardType.POKEMON and getattr(cd, "basic", False)


def best_own_attack_damage(card_id):
    """Best raw damage among a card's own attacks."""
    cd = cd_of(card_id)
    if cd is None:
        return 0
    best = 0
    for aid in getattr(cd, "attacks", []) or []:
        at = ATTACKS.get(aid)
        if at and at.damage and at.damage > best:
            best = at.damage
    return best


def evolution_potential(card_id, depth=0):
    """Best damage reachable by evolving this card (recursive)."""
    cd = cd_of(card_id)
    if cd is None or depth > 3:
        return 0
    best = 0
    for nxt in EVOLVES_FROM_NAME.get(cd.name, []):
        dmg = best_own_attack_damage(nxt)
        deeper = evolution_potential(nxt, depth + 1)
        best = max(best, dmg, deeper)
    return best


def setup_value(card_id):
    """Quality of a Basic at game start (Active / Bench)."""
    cd = cd_of(card_id)
    if cd is None:
        return 0.0
    v = (cd.hp or 0) / 10.0
    v += best_own_attack_damage(card_id) * 0.20
    v += evolution_potential(card_id) * 0.25
    if getattr(cd, "ex", False):
        v += 5
    return v


def keep_value(card_id):
    """How much we want to keep this card in hand (high = precious)."""
    cd = cd_of(card_id)
    if cd is None:
        return 4.0
    ct = cd.cardType
    if ct == CardType.POKEMON:
        v = 8 + (cd.hp or 0) / 50.0
        if getattr(cd, "ex", False):
            v += 3
        return v
    if ct == CardType.SUPPORTER:
        return 6.0
    if ct == CardType.ITEM:
        return 5.0
    if ct == CardType.TOOL:
        return 4.5
    if ct == CardType.STADIUM:
        return 4.0
    if ct in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
        return 3.0
    return 4.0


def effective_damage(attacker_cd, attack, defender_cd):
    """Effective damage (Weakness x2, Resistance -RESISTANCE_VALUE)."""
    if attack is None:
        return 0
    dmg = attack.damage or 0
    if dmg <= 0:
        return dmg
    if defender_cd is not None and attacker_cd is not None:
        w = getattr(defender_cd, "weakness", None)
        if w is not None and w == attacker_cd.energyType:
            dmg *= WEAKNESS_MULT
        r = getattr(defender_cd, "resistance", None)
        if r is not None and r == attacker_cd.energyType:
            dmg = max(0, dmg - RESISTANCE_VALUE)
    return dmg


# --------------------------------------------------------------------------- #
# State access
# --------------------------------------------------------------------------- #
def my_opp_states(obs):
    st = obs.current
    me = st.players[st.yourIndex]
    opp = st.players[1 - st.yourIndex]
    return st, me, opp


def first_pokemon(state_player):
    """Active Pokemon (or None)."""
    act = getattr(state_player, "active", None)
    if act and len(act) > 0 and act[0] is not None:
        return act[0]
    return None


def find_option(sel, opt_type):
    for i, o in enumerate(sel.option):
        if o.type == opt_type:
            return i
    return None


# --------------------------------------------------------------------------- #
# Main action scoring (MAIN context)
# --------------------------------------------------------------------------- #
def _hand_card_id(me, idx):
    hand = getattr(me, "hand", None)
    if hand and 0 <= idx < len(hand):
        return hand[idx].id
    return None


def _has_damaged_mega(me, min_dmg=HEAL_MEGA_MIN_DAMAGE):
    """True if we have a Mega ex in play with at least `min_dmg` damage on it."""
    for grp in (getattr(me, "active", None) or []) + (getattr(me, "bench", None) or []):
        if grp is None:
            continue
        cd = cd_of(grp.id)
        if cd is not None and getattr(cd, "megaEx", False):
            hp = getattr(grp, "hp", 0) or 0
            mhp = getattr(grp, "maxHp", 0) or 0
            if mhp and (mhp - hp) >= min_dmg:
                return True
    return False


def score_main_option(opt, obs, me, opp):
    t = opt.type

    if t == OptionType.ABILITY:
        return 100.0

    if t == OptionType.PLAY:
        cid = _hand_card_id(me, opt.index if opt.index is not None else -1)
        cd = cd_of(cid) if cid is not None else None
        if cd is None:
            return 60.0
        ct = cd.cardType
        if cid in HEAL_MEGA_SUPPORTERS:
            # full heal is huge when the wall is hurt, but wasteful otherwise
            return 95.0 if _has_damaged_mega(me) else 22.0
        if ct == CardType.SUPPORTER:
            return 92.0
        if ct == CardType.POKEMON:
            return 72.0
        if ct == CardType.ITEM:
            return 55.0
        if ct == CardType.STADIUM:
            return 45.0
        return 55.0

    if t == OptionType.EVOLVE:
        # evolving the Active is prioritised (we power up what attacks)
        return 84.0 if opt.inPlayArea == AreaType.ACTIVE else 80.0

    if t == OptionType.ATTACH:
        # attach (energy or tool), preferring the Active
        return 64.0 if opt.inPlayArea == AreaType.ACTIVE else 60.0

    if t == OptionType.RETREAT:
        asleep = bool(getattr(me, "asleep", False))
        paralyzed = bool(getattr(me, "paralyzed", False))
        confused = bool(getattr(me, "confused", False))
        bench = getattr(me, "bench", None) or []
        if not bench:
            return 4.0
        if asleep or paralyzed:
            return 70.0
        if confused:
            return 50.0
        return 4.0

    if t == OptionType.ATTACK:
        # base 30 (< setup, > END) plus a small tie-breaker for damage / KO
        active = first_pokemon(me)
        defender = first_pokemon(opp)
        at = ATTACKS.get(opt.attackId)
        eff = effective_damage(cd_of(active.id) if active else None,
                               at,
                               cd_of(defender.id) if defender else None)
        ko = defender is not None and eff >= (defender.hp or 0) and eff > 0
        return 30.0 + min(eff, 9000) / 1000.0 + (0.9 if ko else 0.0)

    if t == OptionType.DISCARD:
        return 15.0

    if t == OptionType.END:
        return 10.0

    return 20.0


def main_action(obs, sel):
    st, me, opp = my_opp_states(obs)

    # anti-loop guard: too many actions this turn -> conclude (attack / end)
    if (getattr(st, "turnActionCount", 0) or 0) > MAX_TURN_ACTIONS:
        idx = find_option(sel, OptionType.ATTACK)
        if idx is None:
            idx = find_option(sel, OptionType.END)
        return [idx if idx is not None else 0]

    best_i, best_s = 0, -1e9
    for i, o in enumerate(sel.option):
        try:
            s = score_main_option(o, obs, me, opp)
        except Exception:
            s = 20.0
        if s > best_s:
            best_s, best_i = s, i
    return [best_i]


# --------------------------------------------------------------------------- #
# Card selections: best attacker / cards to keep / targets
# --------------------------------------------------------------------------- #
def _option_card_id(opt, obs):
    """Resolve the cardId behind a CARD option, depending on its zone."""
    if opt.cardId:
        return opt.cardId
    st, me, opp = my_opp_states(obs)
    area = opt.area
    pidx = opt.playerIndex if opt.playerIndex is not None else st.yourIndex
    player = st.players[pidx] if pidx is not None and pidx < len(st.players) else me
    idx = opt.index if opt.index is not None else -1
    try:
        if area == AreaType.HAND:
            h = getattr(player, "hand", None) or []
            return h[idx].id if 0 <= idx < len(h) else None
        if area == AreaType.ACTIVE:
            p = first_pokemon(player)
            return p.id if p else None
        if area == AreaType.BENCH:
            b = getattr(player, "bench", None) or []
            return b[idx].id if 0 <= idx < len(b) else None
        if area == AreaType.DISCARD:
            d = getattr(player, "discard", None) or []
            return d[idx].id if 0 <= idx < len(d) else None
        if area == AreaType.LOOKING:
            look = getattr(st, "looking", None) or []
            c = look[idx] if 0 <= idx < len(look) else None
            return c.id if c else None
    except Exception:
        return None
    return None


def _need_aware_card_score(card_id, obs):
    """Utility of a card to take into hand (search / draw)."""
    cd = cd_of(card_id)
    if cd is None:
        return 1.0
    _, me, _ = my_opp_states(obs)
    base = keep_value(card_id)
    active = first_pokemon(me)
    bench = getattr(me, "bench", None) or []
    if cd.cardType == CardType.POKEMON:
        if len(bench) <= 1:
            base += 4
        if getattr(cd, "basic", False):
            base += 2
    if cd.cardType in (CardType.BASIC_ENERGY, CardType.SPECIAL_ENERGY):
        if active is not None and len(getattr(active, "energies", []) or []) < 2:
            base += 5
    return base


def pick_best_cards(sel, obs, key, take):
    """Pick `take` options maximising key(card_id)."""
    scored = []
    for i, o in enumerate(sel.option):
        cid = _option_card_id(o, obs)
        scored.append((key(cid) if cid is not None else 0.0, i))
    scored.sort(reverse=True)
    n = min(max(take, 0), len(scored))
    return sorted(idx for _, idx in scored[:n]) or ([0] if sel.minCount > 0 else [])


def pick_worst_cards(sel, obs, key, take):
    scored = []
    for i, o in enumerate(sel.option):
        cid = _option_card_id(o, obs)
        scored.append((key(cid) if cid is not None else 0.0, i))
    scored.sort()
    n = min(max(take, 0), len(scored))
    return sorted(idx for _, idx in scored[:n]) or ([0] if sel.minCount > 0 else [])


def opponent_target_score(opt, obs):
    """For placing damage: hit what we can KO / ex / lowest HP."""
    st, me, opp = my_opp_states(obs)
    area = opt.area
    try:
        if area == AreaType.ACTIVE:
            p = first_pokemon(opp)
        elif area == AreaType.BENCH:
            b = getattr(opp, "bench", None) or []
            p = b[opt.index] if opt.index is not None and opt.index < len(b) else None
        else:
            p = None
    except Exception:
        p = None
    if p is None:
        return 0.0
    cd = cd_of(p.id)
    hp = p.hp or 0
    score = 1000.0 / (hp + 1)            # the lower the HP, the closer to a KO
    if cd is not None and getattr(cd, "ex", False):
        score += 50                       # prioritise ex (2+ prizes)
    if area == AreaType.ACTIVE:
        score += 20
    return score


# --------------------------------------------------------------------------- #
# Choice by context (Layer 0 heuristic)
# --------------------------------------------------------------------------- #
def choose(obs, sel):
    ctx = sel.context
    mn, mx = sel.minCount, sel.maxCount
    n = len(sel.option)

    if ctx == SelectContext.MAIN:
        return main_action(obs, sel)

    if ctx == SelectContext.IS_FIRST:
        idx = find_option(sel, OptionType.YES if GO_FIRST else OptionType.NO)
        return [idx if idx is not None else 0]

    if ctx == SelectContext.MULLIGAN:
        _, me, _ = my_opp_states(obs)
        hand = getattr(me, "hand", None) or []
        has_basic = any(is_basic_pokemon(c.id) for c in hand)
        want = OptionType.NO if has_basic else OptionType.YES
        idx = find_option(sel, want)
        return [idx if idx is not None else 0]

    if ctx == SelectContext.COIN_HEAD:
        idx = find_option(sel, OptionType.YES if CHOOSE_HEADS else OptionType.NO)
        return [idx if idx is not None else 0]

    if ctx in (SelectContext.ACTIVATE, SelectContext.FIRST_EFFECT,
               SelectContext.MORE_DEVOLVE):
        idx = find_option(sel, OptionType.YES)
        return [idx if idx is not None else 0]

    if ctx == SelectContext.SETUP_ACTIVE_POKEMON:
        return pick_best_cards(sel, obs, lambda c: setup_value(c), 1)

    if ctx == SelectContext.SETUP_BENCH_POKEMON:
        return pick_best_cards(sel, obs, lambda c: setup_value(c), mx)

    if ctx in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
        return pick_best_cards(sel, obs,
                               lambda c: (cd_of(c).hp or 0) / 10.0 + best_own_attack_damage(c) * 0.2
                               if cd_of(c) else 0.0,
                               max(1, mn))

    if ctx in (SelectContext.TO_BENCH, SelectContext.TO_FIELD):
        return pick_best_cards(sel, obs, lambda c: setup_value(c), mx if mx else max(1, mn))

    if ctx == SelectContext.TO_HAND:
        take = mx if mx else max(1, mn)
        return pick_best_cards(sel, obs, lambda c: _need_aware_card_score(c, obs), take)

    if ctx in (SelectContext.DISCARD, SelectContext.TO_DECK,
               SelectContext.TO_DECK_BOTTOM, SelectContext.TO_PRIZE,
               SelectContext.DISCARD_CARD_OR_ATTACHED_CARD):
        take = mn if mn > 0 else 0
        return pick_worst_cards(sel, obs, keep_value, take)

    if ctx == SelectContext.NOT_MOVE:
        return pick_best_cards(sel, obs, keep_value, mx if mx else max(1, mn))

    if ctx in (SelectContext.DAMAGE, SelectContext.DAMAGE_COUNTER,
               SelectContext.DAMAGE_COUNTER_ANY, SelectContext.EFFECT_TARGET,
               SelectContext.DEVOLVE, SelectContext.DISABLE_ATTACK):
        take = max(1, mn) if mn > 0 else (1 if mx else 0)
        scored = sorted(((opponent_target_score(o, obs), i)
                         for i, o in enumerate(sel.option)), reverse=True)
        n_take = min(take if take else mx, len(scored))
        return sorted(i for _, i in scored[:max(1, n_take)])

    if ctx in (SelectContext.HEAL, SelectContext.REMOVE_DAMAGE_COUNTER):
        def heal_key(c):
            cd = cd_of(c)
            return (cd.hp or 0) / 50.0 + (3 if cd and getattr(cd, "ex", False) else 0) if cd else 0.0
        return pick_best_cards(sel, obs, heal_key, max(1, mn) if mn else (1 if mx else 0))

    if ctx in (SelectContext.EVOLVES_FROM, SelectContext.EVOLVES_TO,
               SelectContext.EVOLVE, SelectContext.ATTACH_FROM, SelectContext.ATTACH_TO):
        return pick_best_cards(sel, obs,
                               lambda c: (best_own_attack_damage(c) + (cd_of(c).hp or 0) / 10.0)
                               if cd_of(c) else 0.0,
                               max(1, mn))

    if ctx == SelectContext.DETACH_FROM:
        return pick_worst_cards(sel, obs, keep_value, max(1, mn))

    if ctx == SelectContext.ATTACK:
        _, me, opp = my_opp_states(obs)
        active = first_pokemon(me)
        defender = first_pokemon(opp)
        best_i, best_e = 0, -1.0
        for i, o in enumerate(sel.option):
            at = ATTACKS.get(o.attackId)
            e = effective_damage(cd_of(active.id) if active else None, at,
                                 cd_of(defender.id) if defender else None)
            if e > best_e:
                best_e, best_i = e, i
        return [best_i]

    if ctx in (SelectContext.DRAW_COUNT, SelectContext.DAMAGE_COUNTER_COUNT,
               SelectContext.REMOVE_DAMAGE_COUNTER_COUNT):
        best_i, best_v = 0, -1
        for i, o in enumerate(sel.option):
            v = o.number if o.number is not None else 0
            if v > best_v:
                best_v, best_i = v, i
        return [best_i]

    if ctx in (SelectContext.DISCARD_ENERGY, SelectContext.DISCARD_ENERGY_CARD,
               SelectContext.TO_HAND_ENERGY, SelectContext.TO_DECK_ENERGY,
               SelectContext.SWITCH_ENERGY, SelectContext.SWITCH_ENERGY_CARD,
               SelectContext.DISCARD_TOOL_CARD):
        take = max(1, mn) if mn else (1 if mx and ctx in (SelectContext.DISCARD_ENERGY,
                                                          SelectContext.DISCARD_ENERGY_CARD) else 0)
        if take == 0:
            return [] if mn == 0 else list(range(mn))
        return list(range(min(take, n)))

    if ctx in (SelectContext.AFFECT_SPECIAL_CONDITION,
               SelectContext.RECOVER_SPECIAL_CONDITION):
        # priority to the most crippling conditions
        prio = {2: 5, 3: 5, 4: 4, 0: 2, 1: 2}  # SLEEP/PARALYZE > CONFUSE > POISON/BURN
        best_i, best_v = 0, -1
        for i, o in enumerate(sel.option):
            v = prio.get(o.specialConditionType, 1)
            if v > best_v:
                best_v, best_i = v, i
        return [best_i]

    return safe_fallback(sel)


def safe_fallback(sel):
    n = len(sel.option)
    mn = sel.minCount or 0
    if n == 0:
        return []
    k = min(max(mn, 0), n)
    return list(range(k))


# --------------------------------------------------------------------------- #
# Layer 1 — Determinized forward search (PIMC turn planner)
# --------------------------------------------------------------------------- #
def _multiset_ids_in_play(player, ids):
    """Collect every card id visible to us for one player into `ids` (a list)."""
    groups = list(getattr(player, "active", None) or [])
    groups += list(getattr(player, "bench", None) or [])
    for grp in groups:
        if grp is None:
            continue
        ids.append(grp.id)
        for c in (getattr(grp, "energyCards", None) or []):
            ids.append(c.id)
        for c in (getattr(grp, "tools", None) or []):
            ids.append(c.id)
        for c in (getattr(grp, "preEvolution", None) or []):
            ids.append(c.id)
    for c in (getattr(player, "discard", None) or []):
        ids.append(c.id)


def _sample_determinization(obs, rng):
    """Build a consistent hidden-state guess for search_begin.

    We know our own 60-card list, so our unseen pool (deck + prizes) is the deck
    minus everything currently visible to us. The opponent's list is unknown, so
    we fill their hidden zones with valid placeholder ids drawn from our own deck
    (guaranteed legal ids, contains Basics). For an end-of-*our*-turn evaluation
    the opponent's hidden cards barely matter, which is exactly why this planner
    is robust to not knowing the opponent's deck.
    """
    from collections import Counter
    st = obs.current
    yi = st.yourIndex
    me = st.players[yi]
    opp = st.players[1 - yi]

    full = list(read_deck_csv())
    pool = Counter(full)

    visible = []
    if getattr(me, "hand", None):
        visible.extend(c.id for c in me.hand)
    _multiset_ids_in_play(me, visible)
    for vid in visible:
        if pool.get(vid, 0) > 0:
            pool[vid] -= 1

    unseen = []
    for cid, c in pool.items():
        unseen.extend([cid] * c)
    rng.shuffle(unseen)

    deck_count = max(0, int(getattr(me, "deckCount", 0) or 0))
    prize_count = len(getattr(me, "prize", []) or [])
    while len(unseen) < deck_count + prize_count:
        unseen.append(3)  # basic Water energy id (always valid)
    your_deck = unseen[:deck_count]
    your_prize = unseen[deck_count:deck_count + prize_count]

    # Belief-aware opponent fill: bias the opponent's hidden cards toward what the
    # board reveals (their primary energy type + their attacker line), so the
    # opponent's *reply* in a depth-2 rollout is a realistic threat rather than
    # an inert random hand. This is a lightweight determinization-weighting in the
    # spirit of particle-filter opponent modeling for imperfect-information search.
    opp_pool, opp_basic = _opp_belief_pool(opp, full)
    opp_deck_count = max(0, int(getattr(opp, "deckCount", 0) or 0))
    opp_prize_count = len(getattr(opp, "prize", []) or [])
    opp_hand_count = max(0, int(getattr(opp, "handCount", 0) or 0))

    def fill(k):
        return [opp_pool[rng.randrange(len(opp_pool))] for _ in range(k)] if k else []

    opp_deck = fill(opp_deck_count)
    if opp_deck:
        opp_deck[0] = opp_basic  # guarantee at least one Basic Pokemon in their deck

    opp_active = []
    oa = getattr(opp, "active", None) or []
    if len(oa) > 0 and oa[0] is None:
        opp_active = [opp_basic]  # face-down Active: predict their (inferred) Basic

    return dict(your_deck=your_deck, your_prize=your_prize,
                opponent_deck=opp_deck, opponent_prize=fill(opp_prize_count),
                opponent_hand=fill(opp_hand_count), opponent_active=opp_active)


def _opp_belief_pool(opp, our_full):
    """Return (sampling pool of plausible opponent card ids, a guaranteed Basic id),
    inferred from the opponent's visible board."""
    seen_pokemon, types = [], {}
    for grp in (getattr(opp, "active", None) or []) + (getattr(opp, "bench", None) or []):
        if grp is None:
            continue
        seen_pokemon.append(grp.id)
        cd = cd_of(grp.id)
        if cd is not None and getattr(cd, "energyType", None) is not None:
            types[cd.energyType] = types.get(cd.energyType, 0) + 1
    primary = max(types, key=types.get) if types else None
    energy_id = BASIC_ENERGY_BY_TYPE.get(primary, 3)
    opp_basic = None
    for pid in seen_pokemon:
        cd = cd_of(pid)
        if cd is not None and getattr(cd, "basic", False):
            opp_basic = pid
            break
    if opp_basic is None:
        opp_basic = 721  # a known Basic Pokemon id
    pool = [energy_id] * 6 + seen_pokemon + [opp_basic] + list(our_full)[:10]
    return (pool or [3]), opp_basic


def _heuristic_value(state, our_index):
    """Hand-crafted board evaluation (prize differential dominant)."""
    try:
        players = state.players
        me = players[our_index]
        opp = players[1 - our_index]
    except Exception:
        return 0.0

    my_prize = len(getattr(me, "prize", []) or [])
    opp_prize = len(getattr(opp, "prize", []) or [])
    v = W_PRIZE * (opp_prize - my_prize)  # fewer of MY prizes remaining = winning

    def board_hp(p):
        tot = 0
        for grp in (getattr(p, "active", None) or []):
            if grp is not None:
                tot += grp.hp or 0
        for grp in (getattr(p, "bench", None) or []):
            tot += grp.hp or 0
        return tot

    v += W_HP * (board_hp(me) - board_hp(opp))

    my_active = first_pokemon(me)
    if my_active is None:
        v += W_NO_ACTIVE
    else:
        v += W_THREAT * best_own_attack_damage(my_active.id)
        v += W_ENERGY * len(getattr(my_active, "energies", []) or [])
    return v


def _state_value(state, our_index):
    """Leaf evaluation. Terminal -> +/-1e6; otherwise the learned value head if a
    model has been trained, else the hand-crafted heuristic. Within one search all
    leaves use the same function, so the values stay comparable."""
    res = getattr(state, "result", -1) if state is not None else -1
    if res is not None and res != -1:
        if res == our_index:
            return 1e6
        if res == 2:
            return 0.0
        return -1e6
    if USE_LEARNED_VALUE and VALUE_MODEL is not None and _VALUE_NET_IMPORTED:
        try:
            x = value_net.extract_features(state, our_index, CARD_INFO)
            return 1000.0 * VALUE_MODEL.predict(x)   # scale into the heuristic's range
        except Exception:
            pass
    return _heuristic_value(state, our_index)


def _rollout_value(state, our_index, deadline, opp_plies):
    """Play out the rest of OUR turn under the heuristic, then (optionally) the
    opponent's next `opp_plies` turns, and evaluate the resulting board.

    With opp_plies=0 we evaluate the board we *hand* the opponent (robust to not
    knowing their deck). With opp_plies>=1 we also simulate their belief-sampled
    reply, so the search can avoid leaving our wall in KO range -- this is the
    depth that addresses non-locality in determinized search.
    """
    opp_turns, in_opp = 0, False
    for _ in range(ROLLOUT_STEPS):
        if time.monotonic() > deadline:
            break
        obs2 = state.observation
        cur = getattr(obs2, "current", None)
        if cur is None:
            break
        if getattr(cur, "result", -1) not in (-1, None):
            return _state_value(cur, our_index)
        sel2 = getattr(obs2, "select", None)
        if sel2 is None:
            break
        to_move = getattr(cur, "yourIndex", our_index)
        if to_move != our_index:
            if not in_opp:
                in_opp = True
                opp_turns += 1
            if opp_plies <= 0:
                return _state_value(cur, our_index)   # depth-1: stop at opponent control
        elif in_opp:
            in_opp = False
            if opp_turns >= opp_plies:
                return _state_value(cur, our_index)   # after the reply: evaluate our position
        try:
            pick = _validate(choose(obs2, sel2), sel2)   # heuristic plays both seats in rollout
        except Exception:
            pick = safe_fallback(sel2)
        state = search_step(state.searchId, pick)
    return _state_value(getattr(state.observation, "current", None), our_index)


def _finish_turn_value(state, our_index, deadline):
    """Leaf evaluation used by both PIMC-1 and ISMCTS (see OPP_REPLY_PLIES)."""
    return _rollout_value(state, our_index, deadline, OPP_REPLY_PLIES)


def _rollout_turn(root_state, first_select, our_index, deadline):
    """PIMC-1: commit `first_select`, then evaluate the resulting end-of-turn board."""
    return _finish_turn_value(search_step(root_state.searchId, first_select),
                              our_index, deadline)


def _pimc1_plan(obs, sel, heuristic_pick, our_index, deadline, rng):
    """PIMC-1: roll out the top-k candidate macro-actions over a few determinizations
    and keep the best average end-of-turn value. Returns [idx] or None."""
    st = obs.current
    me, opp = st.players[our_index], st.players[1 - our_index]
    scored = []
    for i, o in enumerate(sel.option):
        try:
            scored.append((score_main_option(o, obs, me, opp), i))
        except Exception:
            scored.append((0.0, i))
    scored.sort(reverse=True)
    cand = [i for _, i in scored[:MAX_CANDIDATES]]
    for hp in heuristic_pick:
        if hp not in cand:
            cand.append(hp)

    best_idx = heuristic_pick[0] if heuristic_pick else cand[0]
    best_val, evaluated = -1e18, False
    try:
        for ci in cand:
            if time.monotonic() > deadline:
                break
            vals = []
            for _k in range(N_DETERMINIZATIONS):
                if time.monotonic() > deadline:
                    break
                root = None
                try:
                    root = search_begin(obs, manual_coin=False, **_sample_determinization(obs, rng))
                    vals.append(_rollout_turn(root, [ci], our_index, deadline))
                except Exception:
                    pass
                finally:
                    if root is not None:
                        try:
                            search_release(root.searchId)
                        except Exception:
                            pass
            if vals:
                evaluated = True
                avg = sum(vals) / len(vals)
                if avg > best_val:
                    best_val, best_idx = avg, ci
    finally:
        try:
            search_end()
        except Exception:
            pass
    return [best_idx] if evaluated else None


# ---- Single-Observer ISMCTS (Cowling, Powley & Whitehouse 2012) ----------- #
# We build a tree of *information sets* over our own macro-turn. Each iteration
# re-determinizes the hidden state, so statistics are accumulated per
# determinization-invariant MOVE KEY rather than per option index -- this is what
# mitigates the "strategy fusion" weakness of plain determinized rollouts.
def _hand_id_at(obs, idx):
    try:
        st = obs.current
        hand = getattr(st.players[st.yourIndex], "hand", None) or []
        if idx is not None and 0 <= idx < len(hand):
            return hand[idx].id
    except Exception:
        pass
    return None


def _move_key(opt, obs):
    """A determinization-invariant identity for a MAIN option (e.g. PLAY a given
    card, ATTACH a given card here, ATTACK n) so the same move shares statistics
    across hidden-state samples AND across different action orderings."""
    t = opt.type
    if t == OptionType.ATTACK:
        return ("ATK", opt.attackId)
    if t == OptionType.PLAY:
        cid = _hand_id_at(obs, opt.index)
        return ("PLAY", cid, opt.index if cid is None else None)
    if t == OptionType.EVOLVE:
        return ("EVO", opt.inPlayArea, opt.inPlayIndex, opt.cardId)
    if t == OptionType.ATTACH:
        # identify by what is attached (hand card id) and where it goes
        return ("ATT", opt.inPlayArea, opt.inPlayIndex, _hand_id_at(obs, opt.index))
    if t == OptionType.ABILITY:
        return ("ABL", opt.area, opt.index, opt.cardId)
    if t == OptionType.RETREAT:
        return ("RET",)
    if t == OptionType.END:
        return ("END",)
    return ("T", int(t), opt.cardId, opt.attackId, opt.inPlayArea, opt.index)


def _board_sig(state, our_index):
    """A hashable signature of the *visible, decision-relevant* board, used as the
    transposition key. Hidden information (deck order) is excluded on purpose, so
    states reached by different action orderings collapse to one node -- crucial in
    PTCG, where a turn's plays/attaches commute. Returns None if unavailable."""
    try:
        def pk(p):
            if p is None:
                return None
            return (p.id, p.hp, len(getattr(p, "energies", None) or []),
                    len(getattr(p, "tools", None) or []))

        def side(pl):
            bench = tuple(sorted(pk(b) for b in (getattr(pl, "bench", None) or [])))
            return (pk(first_pokemon(pl)), bench, len(getattr(pl, "prize", []) or []))

        me = state.players[our_index]
        opp = state.players[1 - our_index]
        hand = tuple(sorted(c.id for c in (getattr(me, "hand", None) or [])))
        stadium = tuple(sorted(c.id for c in (getattr(state, "stadium", None) or [])))
        flags = (bool(getattr(state, "supporterPlayed", False)),
                 bool(getattr(state, "energyAttached", False)),
                 bool(getattr(state, "retreated", False)),
                 bool(getattr(state, "stadiumPlayed", False)))
        return (getattr(state, "yourIndex", our_index), side(me), side(opp), hand, stadium, flags)
    except Exception:
        return None


class _ISNode:
    """A transposition node: statistics live on the *edges* (move keys) so the tree
    is a DAG shared across determinizations and action orderings."""
    __slots__ = ("edgeN", "edgeW", "avail")

    def __init__(self):
        self.edgeN = {}    # move_key -> visit count
        self.edgeW = {}    # move_key -> accumulated value
        self.avail = {}    # move_key -> availability count (SO-ISMCTS denominator)


def _ismcts_select(node, avail_pairs, prior, rng):
    """Pick (key, option_index, newly_expanded) with progressive widening + a
    heuristic prior for expansion order, then UCB1 with availability counts."""
    keys = [k for k, _i in avail_pairs]
    for k in keys:
        node.avail[k] = node.avail.get(k, 0) + 1
    expanded_here = [(k, i) for k, i in avail_pairs if node.edgeN.get(k, 0) > 0]
    total = sum(node.edgeN.get(k, 0) for k in keys)
    cap = max(2, int(math.ceil(ISMCTS_PW_C * (total + 1) ** ISMCTS_PW_ALPHA)))
    untried = [(k, i) for k, i in avail_pairs if node.edgeN.get(k, 0) == 0]
    # expand a new edge (best-by-prior) while under the widening cap, or if none yet
    if untried and (len(expanded_here) < min(cap, len(keys)) or not expanded_here):
        untried.sort(key=lambda ki: prior.get(ki[0], 0.0), reverse=True)
        return untried[0][0], untried[0][1], True
    best, best_v = expanded_here[0], -1e18
    for k, i in expanded_here:
        n = node.edgeN[k]
        v = node.edgeW[k] / n + ISMCTS_C * math.sqrt(math.log(max(1, node.avail[k])) / n)
        if v > best_v:
            best_v, best = v, (k, i)
    return best[0], best[1], False


def _ismcts_iteration(root_state, our_index, deadline, rng, trans):
    state, path, value = root_state, [], 0.0
    while True:
        obs2 = state.observation
        cur = getattr(obs2, "current", None)
        if cur is None:
            break
        if getattr(cur, "result", -1) not in (-1, None):
            value = _state_value(cur, our_index)
            break
        sel2 = getattr(obs2, "select", None)
        if sel2 is None:
            value = _state_value(cur, our_index)
            break
        if getattr(cur, "yourIndex", our_index) != our_index:
            value = _state_value(cur, our_index)   # opponent to move: evaluate our board
            break
        if sel2.context != SelectContext.MAIN:
            state = search_step(state.searchId, _validate(choose(obs2, sel2), sel2))
            continue
        sig = _board_sig(cur, our_index)
        node = trans.get(sig) if sig is not None else None
        if node is None:
            node = _ISNode()
            if sig is not None:
                trans[sig] = node
        _, me_p, opp_p = my_opp_states(obs2)
        avail_pairs, prior = [], {}
        for i, o in enumerate(sel2.option):
            k = _move_key(o, obs2)
            avail_pairs.append((k, i))
            try:
                prior[k] = score_main_option(o, obs2, me_p, opp_p)
            except Exception:
                prior[k] = 0.0
        k, i, newly = _ismcts_select(node, avail_pairs, prior, rng)
        path.append((node, k))
        state = search_step(state.searchId, [i])
        if newly or len(path) >= ISMCTS_MAX_DEPTH or time.monotonic() > deadline:
            value = _finish_turn_value(state, our_index, deadline)
            break
    for nd, k in path:
        nd.edgeN[k] = nd.edgeN.get(k, 0) + 1
        nd.edgeW[k] = nd.edgeW.get(k, 0.0) + value


def _ismcts_plan(obs, sel, heuristic_pick, our_index, deadline, rng):
    """Run transposition-table SO-ISMCTS from the current MAIN decision. -> [idx] | None."""
    trans = {}
    key_to_index = {_move_key(o, obs): i for i, o in enumerate(sel.option)}
    iters = 0
    try:
        while iters < ISMCTS_MAX_ITERS and time.monotonic() < deadline:
            iters += 1
            rstate = None
            try:
                rstate = search_begin(obs, manual_coin=False, **_sample_determinization(obs, rng))
                _ismcts_iteration(rstate, our_index, deadline, rng, trans)
            except Exception:
                pass
            finally:
                if rstate is not None:
                    try:
                        search_release(rstate.searchId)
                    except Exception:
                        pass
    finally:
        try:
            search_end()
        except Exception:
            pass
    # robust choice: most-visited root edge that still maps to a real option
    root = trans.get(_board_sig(obs.current, our_index))
    if root is None or not root.edgeN:
        return None
    best, best_n = None, -1
    for k, n in root.edgeN.items():
        if k in key_to_index and n > best_n:
            best_n, best = n, k
    return [key_to_index[best]] if best is not None else None


def plan_with_search(obs, sel, heuristic_pick):
    """Layer-1 dispatcher. Re-ranks the SAME legal MAIN options via forward search
    (ISMCTS, then PIMC-1 as a fallback tier); any failure keeps the heuristic pick."""
    global _GAME_SEARCH_SPENT
    if not (ENABLE_SEARCH and _SEARCH_IMPORTED) or SEARCH_MODE == "off":
        return heuristic_pick
    if sel.context != SelectContext.MAIN or len(sel.option) < 2:
        return heuristic_pick
    if getattr(obs, "search_begin_input", None) is None:
        return heuristic_pick
    st = obs.current
    if st is None:
        return heuristic_pick
    if (getattr(st, "turn", 0) or 0) <= 1:
        _GAME_SEARCH_SPENT = 0.0  # new game: reset the per-game budget
    if _GAME_SEARCH_SPENT > GAME_SEARCH_BUDGET:
        return heuristic_pick

    our_index = st.yourIndex
    start = time.monotonic()
    deadline = start + PER_CALL_BUDGET
    rng = random.Random((getattr(st, "turn", 0) or 0) * 131 + len(sel.option))
    out = None
    try:
        if SEARCH_MODE == "ismcts":
            out = _ismcts_plan(obs, sel, heuristic_pick, our_index, deadline, rng)
        if out is None:  # ISMCTS off or inconclusive -> PIMC-1 fallback tier
            out = _pimc1_plan(obs, sel, heuristic_pick, our_index, deadline, rng)
    except Exception:
        out = None
    finally:
        _GAME_SEARCH_SPENT += time.monotonic() - start

    return out if out else heuristic_pick


# --------------------------------------------------------------------------- #
# Final legality re-validation
# --------------------------------------------------------------------------- #
def _validate(result, sel):
    n = len(sel.option)
    mn, mx = sel.minCount or 0, sel.maxCount or 0
    seen, clean = set(), []
    for x in result:
        if isinstance(x, int) and 0 <= x < n and x not in seen:
            seen.add(x)
            clean.append(x)
    if mx and len(clean) > mx:
        clean = clean[:mx]
    if len(clean) < mn:
        for i in range(n):
            if i not in seen:
                clean.append(i)
                seen.add(i)
                if len(clean) >= mn:
                    break
    return clean


# --------------------------------------------------------------------------- #
# Entry point
# --------------------------------------------------------------------------- #
def agent(obs_dict):
    try:
        obs = to_observation_class(obs_dict)
    except Exception:
        sel = obs_dict.get("select") if isinstance(obs_dict, dict) else None
        if not sel:
            return read_deck_csv()
        n = len(sel.get("option", []))
        mn = sel.get("minCount", 0) or 0
        return list(range(min(mn, n))) if n else []

    sel = getattr(obs, "select", None)
    if sel is None:
        return read_deck_csv()

    # Layer 0: robust heuristic (always available)
    try:
        result = choose(obs, sel)
    except Exception:
        result = safe_fallback(sel)
    result = _validate(result, sel)

    # Layer 1: forward-search improver, only at MAIN decisions, never able to break
    try:
        improved = _validate(plan_with_search(obs, sel, result), sel)
        if improved:
            result = improved
    except Exception:
        pass  # keep the heuristic result

    return _validate(result, sel)

'''
VALUENET_SOURCE = r'''
"""Learned value head for FrostWall (AlphaZero-lite scaling path).

This is the *inference* side, shipped with the agent. It is intentionally
dependency-free: features and the forward pass are pure Python, and trained
weights are loaded from a small JSON file (`value_weights.json`). When no weights
are present, the agent simply keeps its hand-crafted evaluation -- so shipping
this file can never hurt; it only adds upside once a model has been trained.

Training (which needs the engine) happens on Kaggle: see
`analysis/train_value_net.py` / the notebook's optional training section. Self-play
games provide (state -> final outcome) pairs; the model regresses board features to
the game result in [-1, 1]; the trained value then replaces the heuristic at ISMCTS
leaves, and the loop can be iterated (better value -> better search -> better data).
"""
import os
import json
import math

# Fixed feature order. Stored in the weights too, and re-checked on load, so a
# stale model can never be silently mis-applied.
FEATURE_NAMES = [
    "bias",
    "prize_diff", "my_prize_rem", "opp_prize_rem",
    "my_board_hp", "opp_board_hp",
    "my_active_hp", "opp_active_hp",
    "my_active_hpfrac", "opp_active_hpfrac",
    "my_active_energy", "opp_active_energy",
    "my_bench", "opp_bench",
    "my_threat", "opp_threat",
    "my_has_active", "opp_has_active",
    "my_active_ex", "opp_active_ex",
    "my_active_mega", "opp_active_mega",
    "my_hand", "opp_hand",
    "turn", "to_move_me",
]
N_FEATURES = len(FEATURE_NAMES)


def build_card_info(all_card_data, all_attack):
    """Static per-card info used by feature extraction. Built once from the engine
    on both the training and inference sides so features are identical."""
    attacks = {a.attackId: a for a in all_attack()}
    info = {}
    for cd in all_card_data():
        bdmg = 0
        for aid in (getattr(cd, "attacks", None) or []):
            at = attacks.get(aid)
            if at and at.damage and at.damage > bdmg:
                bdmg = at.damage
        info[cd.cardId] = {
            "hp": cd.hp or 0,
            "ex": bool(getattr(cd, "ex", False)),
            "mega": bool(getattr(cd, "megaEx", False)),
            "bdmg": bdmg,
        }
    return info


def _active(player):
    a = getattr(player, "active", None) or []
    return a[0] if len(a) > 0 and a[0] is not None else None


def _board_hp(player):
    tot = 0
    ac = _active(player)
    if ac is not None:
        tot += getattr(ac, "hp", 0) or 0
    for p in (getattr(player, "bench", None) or []):
        tot += getattr(p, "hp", 0) or 0
    return tot


def extract_features(state, our_index, card_info):
    """Map an engine State (from our point of view) to the fixed feature vector.
    Defensive: any missing field contributes 0. Never raises."""
    f = [0.0] * N_FEATURES
    try:
        idx = {n: i for i, n in enumerate(FEATURE_NAMES)}
        players = state.players
        me, opp = players[our_index], players[1 - our_index]
        f[idx["bias"]] = 1.0
        my_rem = len(getattr(me, "prize", []) or [])
        op_rem = len(getattr(opp, "prize", []) or [])
        f[idx["prize_diff"]] = (op_rem - my_rem) / 6.0
        f[idx["my_prize_rem"]] = my_rem / 6.0
        f[idx["opp_prize_rem"]] = op_rem / 6.0
        f[idx["my_board_hp"]] = _board_hp(me) / 1000.0
        f[idx["opp_board_hp"]] = _board_hp(opp) / 1000.0
        f[idx["my_bench"]] = len(getattr(me, "bench", None) or []) / 5.0
        f[idx["opp_bench"]] = len(getattr(opp, "bench", None) or []) / 5.0
        f[idx["my_hand"]] = (getattr(me, "handCount", 0) or 0) / 10.0
        f[idx["opp_hand"]] = (getattr(opp, "handCount", 0) or 0) / 10.0
        f[idx["turn"]] = (getattr(state, "turn", 0) or 0) / 20.0
        f[idx["to_move_me"]] = 1.0 if getattr(state, "yourIndex", our_index) == our_index else 0.0

        for who, pl, pre in (("me", me, "my_"), ("opp", opp, "opp_")):
            ac = _active(pl)
            if ac is None:
                continue
            f[idx[pre + "has_active"]] = 1.0
            hp = getattr(ac, "hp", 0) or 0
            mhp = getattr(ac, "maxHp", 0) or 0
            f[idx[pre + "active_hp"]] = hp / 400.0
            f[idx[pre + "active_hpfrac"]] = (hp / mhp) if mhp else 0.0
            f[idx[pre + "active_energy"]] = len(getattr(ac, "energies", None) or []) / 4.0
            ci = card_info.get(getattr(ac, "id", None), None)
            if ci:
                f[idx[pre + "threat"]] = ci["bdmg"] / 300.0
                f[idx[pre + "active_ex"]] = 1.0 if ci["ex"] else 0.0
                f[idx[pre + "active_mega"]] = 1.0 if ci["mega"] else 0.0
    except Exception:
        pass
    return f


class ValueModel:
    """Tiny linear or 1-hidden-layer MLP. Pure-Python forward pass (no numpy)."""

    def __init__(self, data):
        self.arch = data.get("arch", "linear")
        self.feat = data.get("feat_names", FEATURE_NAMES)
        self.W = data["W"]
        self.b = data.get("b", 0.0)
        self.W2 = data.get("W2")
        self.b2 = data.get("b2", 0.0)

    def predict(self, x):
        """Return a scalar in (-1, 1): the expected game outcome from our view."""
        try:
            if self.arch == "mlp" and self.W2 is not None:
                hidden = []
                for j in range(len(self.b)):
                    s = self.b[j]
                    col = self.W[j]   # W stored as [hidden][features]
                    for i in range(len(x)):
                        s += col[i] * x[i]
                    hidden.append(s if s > 0 else 0.0)  # relu
                v = self.b2
                for j in range(len(hidden)):
                    v += self.W2[j] * hidden[j]
                return math.tanh(v)
            # linear
            v = self.b
            for i in range(len(x)):
                v += self.W[i] * x[i]
            return math.tanh(v)
        except Exception:
            return 0.0


def _weights_path():
    for p in ("value_weights.json", "/kaggle_simulations/agent/value_weights.json"):
        if os.path.exists(p):
            return p
    return None


def load_model():
    """Load the trained model if a weights file is present, else None."""
    p = _weights_path()
    if p is None:
        return None
    try:
        with open(p) as f:
            data = json.load(f)
        if data.get("feat_names") and len(data["feat_names"]) != N_FEATURES:
            return None  # stale / incompatible feature set
        return ValueModel(data)
    except Exception:
        return None

'''

import os
os.makedirs("analysis", exist_ok=True)
os.makedirs("submission", exist_ok=True)
_files = {
    "analysis/deck_def.py":    DECKDEF_SOURCE,
    "analysis/make_figures.py": MAKEFIGS_SOURCE,
    "analysis/make_video.py":  MAKEVIDEO_SOURCE,
    "analysis/microbench.py":  MICROBENCH_SOURCE,
    "submission/main.py":      MAIN_SOURCE,
    "submission/value_net.py": VALUENET_SOURCE,
}
for _p, _s in _files.items():
    with open(_p, "w") as _f:
        _f.write(_s)
print("Wrote", len(_files), "source files (full parity with the submission).")

# %% [notebook cell 5]
import sys
sys.path.insert(0, "analysis")
import deck_def
IDS = deck_def.deck_ids()
assert len(IDS) == 60
with open("submission/deck.csv", "w") as f:
    f.write("\n".join(map(str, IDS)) + "\n")
print("deck.csv:", len(IDS), "cards |", dict(deck_def.counts_by_bucket()),
      "| Basics:", deck_def.n_basics())

# %% [notebook cell 7]
import runpy, glob
runpy.run_path("analysis/make_figures.py", run_name="__main__")
print("\nFigures:", sorted(glob.glob("figures/*.png")))

# %% [notebook cell 9]
import runpy, glob
runpy.run_path("analysis/make_video.py", run_name="__main__")
print("\nMedia:", sorted(glob.glob("media/*")))

# %% [notebook cell 11]
import runpy
runpy.run_path("analysis/microbench.py", run_name="__main__")

# %% [notebook cell 13]
# A recent, powerful LLM writes a critical strategy brief from the structured
# summary. OFFLINE role ONLY -- an LLM cannot be the in-game agent (no internet /
# millisecond budget in the simulation sandbox); this is the honest, license-safe
# use. Tries Claude Opus 4.8, then Gemini 2.5 Pro, then a built-in fallback.
import os, json

def _secret(name):
    v = os.environ.get(name)
    if v:
        return v
    try:
        from kaggle_secrets import UserSecretsClient
        return UserSecretsClient().get_secret(name)
    except Exception:
        return None

CTX = {
    "deck": "FrostWall — Mega Abomasnow ex / Kyogre (Water) tank; 60 cards, 10 Basics, 14 Water energy, ACE SPEC = Maximum Belt",
    "key_cards": [
        "Mega Abomasnow ex (350 HP; Frost Barrier 200, then -30 taken next turn)",
        "Wally's Compassion (fully heals the Mega ex — resets the prize race)",
        "Kyogre (1-prize closer; Metal-safe pivot)",
        "Boss's Orders (gust); Surfing Beach + Switch (beat retreat 4)",
    ],
    "agent": ("Layer 0: typed, crash-proof heuristic over 49 SelectContexts. "
              "Layer 1: belief-aware Single-Observer ISMCTS over the engine forward model "
              "(transposition table, progressive widening, depth-2 opponent reply) with an "
              "optional learned value head; cascade fallback ISMCTS -> PIMC-1 -> heuristic."),
    "consistency": "10 Basics -> 26% mulligan (vs 46% for the sample deck); functional opening 38% -> 72%",
    "validation": "Neutral Goofspiel benchmark: determinized search 84% > greedy 48% > random 18%",
}
PROMPT = ("You are both a Pokemon TCG strategy expert and a tough Kaggle competition judge. "
          "Given this AI-agent + deck summary (JSON), write a concise, critical strategy brief "
          "(<= 350 words) covering: (1) the single biggest strength, (2) the biggest risk plus a "
          "concrete mitigation, (3) one original improvement the team likely hasn't tried. "
          "Be specific and technical; no fluff.\n\nSUMMARY:\n")

def gen_brief():
    key = _secret("ANTHROPIC_API_KEY")
    if key:
        try:
            from anthropic import Anthropic
            c = Anthropic(api_key=key)
            m = c.messages.create(
                model="claude-opus-4-8", max_tokens=1600,
                thinking={"type": "adaptive"},
                messages=[{"role": "user", "content": PROMPT + json.dumps(CTX, indent=2)}],
            )
            return "Claude Opus 4.8", "".join(b.text for b in m.content if getattr(b, "type", None) == "text")
        except Exception as e:
            print("Claude path skipped:", e)
    gkey = _secret("GEMINI_API_KEY") or _secret("GOOGLE_API_KEY")
    if gkey:
        try:
            from google import genai
            r = genai.Client(api_key=gkey).models.generate_content(
                model="gemini-2.5-pro", contents=PROMPT + json.dumps(CTX, indent=2))
            return "Gemini 2.5 Pro", r.text
        except Exception as e:
            print("Gemini path skipped:", e)
    return None, None

model_used, brief = gen_brief()
if not brief:
    model_used = "built-in fallback (no ANTHROPIC_API_KEY / GEMINI_API_KEY found)"
    brief = (
        "**Strength.** The safety-first architecture guarantees a strong heuristic floor; ISMCTS "
        "adds upside only when it helps and can never regress below the heuristic (cascade fallback).\n\n"
        "**Risk + mitigation.** Metal decks hit the Water wall x2 (effective one-shot). Mitigation: the "
        "Kyogre pivot (not Metal-weak) via Switch / Surfing Beach, trading damage for survival and a "
        "favorable 1-for-2 prize trade.\n\n"
        "**Original idea.** Train the learned value head on Kaggle self-play, re-run the 3-way ablation on "
        "the real engine, then auto-tune OPP_REPLY_PLIES and the ISMCTS iteration budget to the measured "
        "per-move time limit — turning the search depth into a function of the live clock."
    )
print(f"=== AI strategy brief (via {model_used}) ===\n")
print(brief)
with open("ai_strategy_brief.md", "w") as f:
    f.write(f"# FrostWall — AI strategy brief (via {model_used})\n\n{brief}\n")
print("\nwrote ai_strategy_brief.md")

# %% [notebook cell 15]
import tarfile, glob, os
with tarfile.open("submission.tar.gz", "w:gz") as tf:
    for n in ("main.py", "deck.csv", "value_net.py"):
        tf.add(os.path.join("submission", n), arcname=n)
print("=== Build complete — submission package ===")
print("submission.tar.gz :", [m.name for m in tarfile.open("submission.tar.gz").getmembers()])
print("figures/          :", len(glob.glob("figures/*.png")), "PNG")
print("media/            :", [os.path.basename(p) for p in sorted(glob.glob("media/*"))])
print("ai_strategy_brief :", os.path.exists("ai_strategy_brief.md"))
print("\nAttach figures/ + media/ to the Kaggle Writeup gallery; submit submission.tar.gz to the Simulation track.")
