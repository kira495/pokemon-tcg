# Extracted from stealthtechnologies__pokemon-tcg-ai-battle-episodes-2026-07-07-eda.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import json, glob, os, warnings, math
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

warnings.filterwarnings("ignore")
pd.set_option("display.max_columns", 60)
pd.set_option("display.width", 160)

try:
    import seaborn as sns
    sns.set_theme(style="whitegrid", palette="deep")
except Exception:
    plt.style.use("seaborn-v0_8-whitegrid" if "seaborn-v0_8-whitegrid" in plt.style.available else "default")

plt.rcParams["figure.figsize"] = (11, 5)
plt.rcParams["axes.titlesize"] = 13
plt.rcParams["axes.titleweight"] = "bold"


PROJECT = Path.cwd()
EPISODE_DIR = None 

# auto-detect any JSON folder in input
input_subdirs = glob.glob("/kaggle/input/datasets/organizations/kaggle/**/*", recursive=True) # Broadened path to catch it safely
for subdir in input_subdirs:
    if os.path.isdir(subdir) and list(Path(subdir).glob("*.json")):
        EPISODE_DIR = Path(subdir)
        break

CARD_CSV = Path("/kaggle/input/competitions/pokemon-tcg-ai-battle/EN_Card_Data.csv") 
if EPISODE_DIR is not None:
    files = sorted(glob.glob(str(EPISODE_DIR / "*.json")))
else:
    files = []
    print("Warning: No folder containing JSON files was found!")

print("Project root :", PROJECT)
print("Episode dir  :", EPISODE_DIR)
print("Card CSV     :", CARD_CSV, "| exists:", CARD_CSV.exists())
print(f"\nEpisode files found: {len(files)}")

# %% [notebook cell 5]
card_df = pd.read_csv(CARD_CSV, encoding="utf-8-sig")
card_df.columns = [c.strip() for c in card_df.columns]
def col(df, *needles):
    for c in df.columns:
        if all(n in c.lower() for n in needles):
            return c
    raise KeyError(needles)

C_ID   = col(card_df, "card id")
C_NAME = col(card_df, "card name")
C_TYPE = col(card_df, "stage")          # 'Stage (Pokémon)/Type (Energy and Trainer)'
C_HP   = col(card_df, "hp")
card_df[C_ID] = pd.to_numeric(card_df[C_ID], errors="coerce").astype("Int64")

NAME  = dict(zip(card_df[C_ID], card_df[C_NAME]))
CTYPE = dict(zip(card_df[C_ID], card_df[C_TYPE]))

def cname(cid):
    try: return NAME.get(int(cid), f"#{cid}")
    except Exception: return f"#{cid}"

def ctype(cid):
    try: return CTYPE.get(int(cid), "Unknown")
    except Exception: return "Unknown"

def category(cid):
    t = str(ctype(cid)).lower()
    if "pok" in t:       return "Pokémon"
    if "energy" in t:    return "Energy"
    if "item" in t:      return "Item"
    if "supporter" in t: return "Supporter"
    if "stadium" in t:   return "Stadium"
    if "tool" in t:      return "Tool"
    return "Other"

print(f"Loaded {len(card_df)} cards.")
display(card_df[[C_ID, C_NAME, C_TYPE, C_HP]].head(6))
print("\nCard-type distribution in the full pool:")
print(card_df[C_TYPE].value_counts())

# %% [notebook cell 7]
LOG_TYPE = {0:"phase", 1:"setup_basic_check", 2:"phase", 3:"phase", 4:"card_placed",
            5:"turn_marker", 6:"move_card", 7:"move_hidden", 8:"switch",
            10:"play_trainer", 11:"attach_energy", 12:"evolve", 15:"attack",
            16:"hp_change", 21:"ko_or_status"}

def agent_names(info):
    agents = info.get("Agents") or []
    names  = [ (a.get("Name") or "") for a in agents ]
    if not names:
        names = list(info.get("TeamNames", []))
    while len(names) < 2:
        names.append(f"player{len(names)}")
    return names[:2]

def _active_logs(step):
    # Return (logs, turn) from the 'live' player-observation this step,
    # de-duplicating the two-perspective event stream.
    best, best_turn, best_len = [], None, -1
    for pi in range(len(step)):
        obs = step[pi].get("observation", {}) or {}
        lg  = obs.get("logs") or []
        cur = obs.get("current") or {}
        score = len(lg) + (1000 if step[pi].get("status") == "ACTIVE" else 0)
        if score > best_len:
            best_len, best, best_turn = score, lg, cur.get("turn")
    return best, best_turn

def parse_episode(path):
    with open(path, "r", encoding="utf-8") as f:
        d = json.load(f)
    info    = d.get("info", {}) or {}
    epid    = info.get("EpisodeId", Path(path).stem)
    names   = agent_names(info)
    rewards = d.get("rewards", []) or []
    r0 = rewards[0] if len(rewards) > 0 else np.nan
    r1 = rewards[1] if len(rewards) > 1 else np.nan
    steps = d.get("steps", []) or []

    # ---- final board state -------------------------------------------------
    final_cur = None
    for step in reversed(steps):
        for pi in range(len(step)):
            cur = (step[pi].get("observation", {}) or {}).get("current")
            if cur and cur.get("players"):
                final_cur = cur; break
        if final_cur: break
    first_player = final_cur.get("firstPlayer") if final_cur else None
    final_turn   = final_cur.get("turn") if final_cur else None

    def prizes_remaining(pi):
        for step in reversed(steps):
            for a in range(len(step)):
                cur = (step[a].get("observation", {}) or {}).get("current")
                if cur and cur.get("players") and len(cur["players"]) > pi:
                    pr = cur["players"][pi].get("prize")
                    if isinstance(pr, list):
                        return len(pr)
        return None
    pr0, pr1 = prizes_remaining(0), prizes_remaining(1)

    # ---- de-duplicated event stream ---------------------------------------
    events = []
    for si, step in enumerate(steps):
        logs, turn = _active_logs(step)
        for e in logs:
            t = e.get("type")
            events.append({
                "episode": epid, "step": si, "turn": turn,
                "type": t, "type_name": LOG_TYPE.get(t, f"type_{t}"),
                "player": e.get("playerIndex"),
                "cardId": e.get("cardId"), "cardIdTarget": e.get("cardIdTarget"),
                "attackId": e.get("attackId"),
                "fromArea": e.get("fromArea"), "toArea": e.get("toArea"),
                "value": e.get("value"),
                "hasBasicPokemon": e.get("hasBasicPokemon"), "isRecover": e.get("isRecover"),
            })
    ev = pd.DataFrame(events)

    def cnt(t, pl):
        if not len(ev): return 0
        return int(((ev["type"] == t) & (ev["player"] == pl)).sum())
    def dmg_on(pl):
        # value<0 on a type-16 event = HP lost by the mon owned by `player`.
        if not len(ev): return 0
        m = (ev["type"] == 16) & (ev["player"] == pl) & (ev["value"] < 0)
        return int(-ev.loc[m, "value"].sum())
    def cards_of(pl):
        if not len(ev): return Counter()
        return Counter(int(c) for c in ev.loc[ev["player"] == pl, "cardId"].dropna())
    def attackers(pl):
        if not len(ev): return Counter()
        m = (ev["type"] == 15) & (ev["player"] == pl)
        return Counter(int(c) for c in ev.loc[m, "cardId"].dropna())

    def outcome(r):
        return "win" if r == 1 else ("loss" if r == -1 else ("draw" if r == 0 else "unknown"))

    summary = {
        "episode": epid, "file": os.path.basename(path),
        "p0_name": names[0], "p1_name": names[1],
        "reward_p0": r0, "reward_p1": r1,
        "result_p0": outcome(r0), "winner": (names[0] if r0 == 1 else (names[1] if r1 == 1 else "draw/none")),
        "n_steps": len(steps), "final_turn": final_turn,
        "first_player_seat": first_player,
        "prizes_taken_p0": (6 - pr0) if isinstance(pr0, int) else None,
        "prizes_taken_p1": (6 - pr1) if isinstance(pr1, int) else None,
        "dmg_dealt_p0": dmg_on(1), "dmg_dealt_p1": dmg_on(0),   # damage on the OTHER seat's mons
        "attacks_p0": cnt(15, 0), "attacks_p1": cnt(15, 1),
        "energy_att_p0": cnt(11, 0), "energy_att_p1": cnt(11, 1),
        "evolves_p0": cnt(12, 0), "evolves_p1": cnt(12, 1),
        "trainers_p0": cnt(10, 0), "trainers_p1": cnt(10, 1),
        "switches_p0": cnt(8, 0), "switches_p1": cnt(8, 1),
        "distinct_cards_p0": len(cards_of(0)), "distinct_cards_p1": len(cards_of(1)),
        "top_attacker_p0": (cname(attackers(0).most_common(1)[0][0]) if attackers(0) else None),
        "top_attacker_p1": (cname(attackers(1).most_common(1)[0][0]) if attackers(1) else None),
    }
    return summary, ev, cards_of(0), cards_of(1), attackers(0), attackers(1), names, (r0, r1)

# %% [notebook cell 9]
summaries, all_events = [], []
p0_cards, p1_cards = Counter(), Counter()
p0_atk,   p1_atk   = Counter(), Counter()
agent_record = defaultdict(lambda: Counter())   # name -> {games,win,loss,draw}
bad_files = []

for i, path in enumerate(files):
    try:
        s, ev, c0, c1, a0, a1, names, (r0, r1) = parse_episode(path)
        summaries.append(s)
        if len(ev): all_events.append(ev)
        p0_cards.update(c0); p1_cards.update(c1)
        p0_atk.update(a0);   p1_atk.update(a1)
        for name, r in [(names[0], r0), (names[1], r1)]:
            rec = agent_record[name]; rec["games"] += 1
            rec["win"]  += (r == 1); rec["loss"] += (r == -1); rec["draw"] += (r == 0)
    except Exception as e:
        bad_files.append((os.path.basename(path), repr(e)))
    if (i + 1) % 1250 == 0:
        print(f"  parsed {i+1}/{len(files)} …")

games  = pd.DataFrame(summaries)
events = pd.concat(all_events, ignore_index=True) if all_events else pd.DataFrame()
all_cards = p0_cards + p1_cards
all_atk   = p0_atk + p1_atk

print(f"Parsed {len(games)} games, {len(events):,} events, {len(agent_record)} distinct agents.")
if bad_files:
    print(f"\n⚠️  {len(bad_files)} file(s) failed to parse:")
    for fn, err in bad_files[:10]:
        print("   ", fn, "→", err)

# %% [notebook cell 11]
print("=== GAMES TABLE (head) ===")
display(games.head(10))
print("\n=== SHAPE ===", games.shape)

print("\n=== Missingness per column ===")
miss = games.isna().mean().sort_values(ascending=False)
display(miss[miss > 0].to_frame("frac_missing"))

sizes = pd.Series({os.path.basename(f): os.path.getsize(f)/1e6 for f in files}, name="MB")
print(f"Replay size (MB): mean={sizes.mean():.2f}  min={sizes.min():.2f}  max={sizes.max():.2f}  total={sizes.sum():.1f}")

# %% [notebook cell 13]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))

# outcome balance from Player 0's perspective (symmetric, so this is just a sanity view)
games["result_p0"].value_counts().reindex(["win","loss","draw","unknown"]).dropna()\
    .plot.bar(ax=ax[0], color="#2980b9")
ax[0].set(title="Outcome distribution (Player-0 view)", ylabel="games"); ax[0].tick_params(axis="x", rotation=0)

# first-player win rate: did the player who went first win?
if games["first_player_seat"].notna().any():
    def first_won(r):
        fp = r["first_player_seat"]
        if pd.isna(fp): return None
        return (r["reward_p0"] == 1) if fp == 0 else (r["reward_p1"] == 1)
    games["first_player_won"] = games.apply(first_won, axis=1)
    fw = games["first_player_won"].dropna()
    if len(fw):
        rate = fw.mean()
        ax[1].bar(["went first won", "went second won"], [rate, 1-rate], color=["#e67e22","#34495e"])
        ax[1].set(title=f"First-player win rate = {rate:.0%}", ylabel="fraction"); ax[1].set_ylim(0,1)
plt.tight_layout(); plt.show()

# Margin: prizes taken by the winner (how decisive are games?)
if {"prizes_taken_p0","prizes_taken_p1"} <= set(games.columns):
    winner_prizes = games.apply(
        lambda r: r["prizes_taken_p0"] if r["reward_p0"]==1 else (r["prizes_taken_p1"] if r["reward_p1"]==1 else np.nan),
        axis=1).dropna()
    if len(winner_prizes):
        print(f"Prizes taken by the WINNER: mean={winner_prizes.mean():.1f}/6")
        non_prizeout = (winner_prizes < 6).mean()
        print(f"⚑ {non_prizeout:.0%} of games are won WITHOUT taking all 6 prizes "
              f"(a KO with no Pokémon left in play, or a deck-out) — worth isolating.")

# %% [notebook cell 15]
rows = []
for name, rec in agent_record.items():
    g = rec["games"]
    rows.append({"agent": name, "games": g, "wins": rec["win"], "losses": rec["loss"],
                 "draws": rec["draw"], "win_rate": rec["win"]/g if g else np.nan})
lb = pd.DataFrame(rows).sort_values(["win_rate","games"], ascending=False)
display(lb.head(25).reset_index(drop=True))

top = lb[lb["games"] >= max(1, lb["games"].median())].sort_values("win_rate").tail(20)
if len(top):
    fig, ax = plt.subplots(figsize=(10, max(3, 0.4*len(top))))
    ax.barh(top["agent"].astype(str), top["win_rate"], color="#16a085")
    ax.set(title="Win rate by agent (≥ median games played)", xlabel="win rate"); ax.set_xlim(0,1)
    plt.tight_layout(); plt.show()

# %% [notebook cell 17]
fig, ax = plt.subplots(1, 2, figsize=(13, 4.5))
ax[0].hist(games["final_turn"].dropna(), bins=20, color="#16a085")
ax[0].set(title="Game length (final turn)", xlabel="turn game ended", ylabel="games")
ax[1].hist(games["n_steps"].dropna(), bins=20, color="#27ae60")
ax[1].set(title="Game length (engine steps)", xlabel="steps", ylabel="games")
plt.tight_layout(); plt.show()
display(games[["final_turn","n_steps"]].describe())

# %% [notebook cell 19]
all_named = pd.Series({cname(k): v for k, v in all_cards.items()}).sort_values(ascending=False)
cat_mix = Counter()
for cid, n in all_cards.items():
    cat_mix[category(cid)] += n

fig, ax = plt.subplots(1, 2, figsize=(14, 5))
all_named.head(25)[::-1].plot.barh(ax=ax[0], color="#2980b9")
ax[0].set(title="Most-played cards (all games, both players)", xlabel="times seen")
pd.Series(cat_mix).sort_values().plot.barh(ax=ax[1], color="#2471a3")
ax[1].set(title="Card plays by category", xlabel="times seen")
plt.tight_layout(); plt.show()
display(all_named.head(20).to_frame("times_seen"))

# %% [notebook cell 21]
# cards per agent name
agent_cards = defaultdict(Counter)
for path in files:
    try:
        s, ev, c0, c1, *_ , names, _ = parse_episode(path)
        agent_cards[names[0]].update(c0); agent_cards[names[1]].update(c1)
    except Exception:
        pass

top_agents = [a for a,_ in sorted(agent_record.items(), key=lambda kv: -kv[1]["games"])][:6]
for name in top_agents:
    cc = agent_cards[name]
    if not cc: continue
    s = pd.Series({cname(k): v for k, v in cc.items()}).sort_values(ascending=False).head(8)
    print(f"\n=== {name}  ({agent_record[name]['games']} games) — signature cards ===")
    print(s.to_string())

# %% [notebook cell 23]
def prize_timeline(path):
    with open(path) as f: d = json.load(f)
    rows = []
    for si, step in enumerate(d.get("steps", [])):
        for pi in range(len(step)):
            cur = (step[pi].get("observation", {}) or {}).get("current")
            if cur and cur.get("players"):
                turn = cur.get("turn")
                for who, pl in enumerate(cur["players"]):
                    pr = pl.get("prize")
                    if isinstance(pr, list):
                        rows.append((si, turn, who, 6-len(pr)))
                break
    return pd.DataFrame(rows, columns=["step","turn","player","prizes_taken"])

sample = files[:min(6, len(files))]
ncol = 3; nrow = math.ceil(len(sample)/ncol)
fig, axes = plt.subplots(nrow, ncol, figsize=(5*ncol, 3.4*nrow), squeeze=False)
for k, path in enumerate(sample):
    ax = axes[k//ncol][k%ncol]; tl = prize_timeline(path)
    for who, c in [(0,"#c0392b"),(1,"#2980b9")]:
        d2 = tl[tl["player"]==who].groupby("turn")["prizes_taken"].max()
        if len(d2): ax.plot(d2.index, d2.values, marker="o", ms=3, color=c, label=f"Player {who}")
    ax.set(title=os.path.basename(path), xlabel="turn", ylabel="prizes"); ax.set_ylim(-0.2,6.2); ax.legend(fontsize=8)
for k in range(len(sample), nrow*ncol): axes[k//ncol][k%ncol].axis("off")
plt.tight_layout(); plt.show()

# %% [notebook cell 25]
if len(events):
    dmg_ev = events[(events["type"]==16) & (events["value"]<0)].copy()
    dmg_ev["dmg"] = -dmg_ev["value"]
    per = dmg_ev.groupby("player")["dmg"].agg(["sum","count","mean"])
    per.index = [f"damage ON Player {i}'s mons" for i in per.index]
    print("Damage magnitude (type-16 HP reductions):"); display(per.round(1))

    fig, ax = plt.subplots(1, 2, figsize=(13,4.5))
    ax[0].hist(dmg_ev["dmg"], bins=30, color="#8e44ad")
    ax[0].set(title="Distribution of hit sizes", xlabel="damage per event", ylabel="events")
    gg = games.dropna(subset=["dmg_dealt_p0","dmg_dealt_p1"])
    ax[1].scatter(gg["dmg_dealt_p0"], gg["dmg_dealt_p1"], alpha=.6, s=45, color="#c0392b")
    lim = max(gg[["dmg_dealt_p0","dmg_dealt_p1"]].max().max(), 1)
    ax[1].plot([0,lim],[0,lim], "k--", lw=1)
    ax[1].set(title="Per-game damage dealt: Player 0 vs Player 1", xlabel="Player 0 dealt", ylabel="Player 1 dealt")
    plt.tight_layout(); plt.show()

# %% [notebook cell 27]
if len(events):
    hit = events[(events["type"]==16) & (events["value"]<0)].dropna(subset=["cardId"])
    counts = Counter(int(c) for c in hit["cardId"])
    top = pd.Series({cname(k): v for k,v in counts.items()}).sort_values(ascending=False).head(15)
    fig, ax = plt.subplots(figsize=(9, max(3,0.4*len(top))))
    top[::-1].plot.barh(ax=ax, color="#c0392b")
    ax.set(title="Pokémon taking the most damage events", xlabel="damage events received")
    plt.tight_layout(); plt.show()

# %% [notebook cell 29]
atk_named = pd.Series({cname(k): v for k, v in all_atk.items()}).sort_values(ascending=False)
fig, ax = plt.subplots(figsize=(10, max(3, 0.4*min(20,len(atk_named)))))
atk_named.head(20)[::-1].plot.barh(ax=ax, color="#27ae60")
ax.set(title="Most-used attackers (attacks declared)", xlabel="count")
plt.tight_layout(); plt.show()

# activity metrics vs winning (Player 0 perspective)
act = ["reward_p0","attacks_p0","energy_att_p0","evolves_p0","trainers_p0","dmg_dealt_p0","final_turn"]
if set(act) <= set(games.columns):
    print("How Player-0 activity metrics correlate with Player-0 reward (+1 win / −1 loss):")
    display(games[act].corr()["reward_p0"].sort_values(ascending=False).to_frame())

# %% [notebook cell 31]
if len(events):
    en = events[events["type"]==11]
    print("Total energy attachments — Player 0:", int((en['player']==0).sum()),
          "| Player 1:", int((en['player']==1).sum()))
    fig, ax = plt.subplots(figsize=(11,4.5))
    tmax = int(en["turn"].max()) if en["turn"].notna().any() else 1
    ax.hist(en["turn"].dropna(), bins=range(0, tmax+2), color="#27ae60")
    ax.set(title="Energy attachment timing (by turn)", xlabel="turn", ylabel="attachments")
    plt.tight_layout(); plt.show()
    en_named = Counter({cname(k): v for k,v in Counter(int(c) for c in en["cardId"].dropna()).items()})
    display(pd.Series(dict(en_named.most_common(12)), name="attaches").to_frame())

# %% [notebook cell 33]
if len(events):
    setup = events[events["type"]==1]
    if len(setup):
        print("Opening-hand had a basic Pokémon: "
              f"{setup['hasBasicPokemon'].mean():.1%} of setup checks ({len(setup)} checks).")
    dev = events[events["type"].isin([4,6])].dropna(subset=["turn"])
    if len(dev):
        piv = (dev.groupby(["turn","player"]).size()
                  .groupby(level=1).cumsum().reset_index(name="cum_plays"))
        fig, ax = plt.subplots(figsize=(11,4.5))
        for who, c in [(0,"#c0392b"),(1,"#2980b9")]:
            d2 = piv[piv["player"]==who]
            if len(d2): ax.plot(d2["turn"], d2["cum_plays"], marker="o", ms=3, color=c, label=f"Player {who}")
        ax.set(title="Cumulative card placements by turn (tempo)", xlabel="turn", ylabel="cumulative plays"); ax.legend()
        plt.tight_layout(); plt.show()

# %% [notebook cell 35]
cond_rows = []
STATUS = ["asleep","poisoned","burned","confused","paralyzed"]
for path in files:
    try:
        with open(path) as f: d = json.load(f)
        for step in d.get("steps", []):
            for pi in range(len(step)):
                cur=(step[pi].get("observation",{}) or {}).get("current")
                if cur and cur.get("players"):
                    for who,pl in enumerate(cur["players"]):
                        for s in STATUS:
                            if pl.get(s): cond_rows.append((f"Player {who}", s))
                    break
    except Exception:
        pass
cond = pd.DataFrame(cond_rows, columns=["side","status"])
if len(cond):
    ctab = cond.groupby(["side","status"]).size().unstack(fill_value=0)
    display(ctab)
    ctab.T.plot.bar(figsize=(9,4.5))
    plt.title("Special-condition snapshots"); plt.ylabel("snapshots"); plt.xticks(rotation=0)
    plt.tight_layout(); plt.show()
else:
    print("No special-condition flags recorded in snapshots.")

# %% [notebook cell 37]
if len(events):
    tr = events[events["type"]==10].dropna(subset=["cardId"])
    cc = Counter(int(x) for x in tr["cardId"])
    s = pd.Series({cname(k):v for k,v in cc.items()}).sort_values().tail(20)
    fig, ax = plt.subplots(figsize=(10, max(3,0.4*len(s))))
    s.plot.barh(ax=ax, color="#2980b9"); ax.set(title="Most-played Trainers/Items", xlabel="count")
    plt.tight_layout(); plt.show()

# %% [notebook cell 39]
traj_rows = []
for path in files:
    try:
        with open(path) as f: d = json.load(f)
        for step in d.get("steps", []):
            for pi in range(len(step)):
                cur=(step[pi].get("observation",{}) or {}).get("current")
                if cur and cur.get("players"):
                    turn=cur.get("turn")
                    for who,pl in enumerate(cur["players"]):
                        traj_rows.append((turn, who, pl.get("handCount"),
                                          len(pl.get("bench") or []), pl.get("deckCount")))
                    break
    except Exception:
        pass
traj = pd.DataFrame(traj_rows, columns=["turn","player","hand","bench","deck"]).dropna(subset=["turn"])
if len(traj):
    agg = traj.groupby(["turn","player"]).mean(numeric_only=True).reset_index()
    fig, ax = plt.subplots(1,3, figsize=(16,4.2))
    for j,(m,t) in enumerate([("hand","Hand size"),("bench","Bench size"),("deck","Deck remaining")]):
        for who,c in [(0,"#c0392b"),(1,"#2980b9")]:
            d2=agg[agg["player"]==who]
            if len(d2): ax[j].plot(d2["turn"], d2[m], marker="o", ms=3, color=c, label=f"Player {who}")
        ax[j].set(title=t, xlabel="turn"); ax[j].legend()
    plt.tight_layout(); plt.show()
    print("Snapshots with deck ≤3 cards (deck-out danger):", int((traj['deck']<=3).sum()))

# %% [notebook cell 41]
n = len(games)
lines = [f"Corpus: {n} games, {len(events):,} events, {len(agent_record)} distinct agents.\n"]

if games["final_turn"].notna().any():
    lines.append(f"• Median game length: turn {int(games['final_turn'].median())} "
                 f"(range {int(games['final_turn'].min())}–{int(games['final_turn'].max())}).")
if "first_player_won" in games and games["first_player_won"].notna().any():
    lines.append(f"• The player who goes first wins {games['first_player_won'].mean():.0%} of decided games.")
if all_atk:
    lines.append(f"• Most-used attacker in the format: '{cname(all_atk.most_common(1)[0][0])}'.")
if all_cards:
    lines.append(f"• Most-played card overall: '{cname(all_cards.most_common(1)[0][0])}'.")
if len(events):
    en = events[events['type']==11]
    if len(en): lines.append(f"• Energy attaches per game (avg): {len(en)/max(1,n):.1f}.")
    dmg_ev = events[(events['type']==16)&(events['value']<0)]
    if len(dmg_ev): lines.append(f"• Damage dealt per game (avg): {int(-dmg_ev['value'].sum()/max(1,n)):,}.")
lb2 = pd.DataFrame([{"agent":k,"games":v["games"],"wr":v["win"]/v["games"] if v["games"] else 0}
                    for k,v in agent_record.items()])
if len(lb2):
    best = lb2[lb2["games"]>=lb2["games"].median()].sort_values("wr").tail(1)
    if len(best): lines.append(f"• Strongest active agent: '{best.iloc[0]['agent']}' "
                               f"({best.iloc[0]['wr']:.0%} win rate over {int(best.iloc[0]['games'])} games).")
print("\n".join(lines))

# %% [notebook cell 43]
games.to_csv("games_summary.csv", index=False)
if len(events):
    events.to_csv( "events_all.csv", index=False)
pd.Series({cname(k):v for k,v in all_cards.items()}).sort_values(ascending=False)\
  .to_csv( "card_frequency.csv")
lb.to_csv( "agent_leaderboard.csv", index=False)

# %% [notebook cell 44]
