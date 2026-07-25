# Extracted from caramoe__ptcg-deck-design-tracking-the-meta.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import os, sys, glob, json, gzip, random
from collections import defaultdict, Counter

# --- find cg metadata ---
CARDS = {}
CardType = None
try:
    api = glob.glob("/kaggle/input/**/cg/api.py", recursive=True)
    if api:
        sys.path.insert(0, os.path.dirname(os.path.dirname(api[0])))
    from cg.api import all_card_data, CardType
    CARDS = {c.cardId: c for c in all_card_data()}
    print("card metadata:", len(CARDS))
except Exception as e:
    print("WARN no cg metadata:", repr(e))

# --- find every attached daily episodes dataset ---
day_dirs = {}
for p in glob.glob("/kaggle/input/**/", recursive=True):
    base = os.path.basename(p.rstrip("/"))
    if base.startswith("pokemon-tcg-ai-battle-episodes-2026-"):
        day = base.replace("pokemon-tcg-ai-battle-episodes-", "")
        if glob.glob(p + "*.json") or glob.glob(p + "*.json.gz"):  # has replays, not the index
            day_dirs[day] = p.rstrip("/")
day_dirs = dict(sorted(day_dirs.items()))
print("days found:", list(day_dirs.keys()))

def name(cid):
    c = CARDS.get(cid); return c.name if c else f"#{cid}"
def is_poke(cid):
    c = CARDS.get(cid); return bool(c) and CardType and c.cardType == CardType.POKEMON

def load(p):
    op = gzip.open if p.endswith(".gz") else open
    with op(p, "rt", encoding="utf-8") as f: return json.load(f)

def decks_winner(rep):
    decks = {}
    for step in rep["steps"]:
        for a, e in enumerate(step):
            act = e.get("action")
            if a not in decks and isinstance(act, list) and len(act) == 60:
                decks[a] = act
        if len(decks) == 2: break
    r = rep.get("rewards") or [0, 0]
    w = 0 if r[0] > r[1] else (1 if r[1] > r[0] else None)
    return decks, w, rep.get("statuses", [])

def archetype(deck):
    if not CARDS: return frozenset(sorted(set(deck))[:6])
    poke = [c for c in set(deck) if is_poke(c)]
    defn = [c for c in poke if getattr(CARDS[c], "megaEx", False) or getattr(CARDS[c], "ex", False)]
    if not defn: defn = [c for c in poke if getattr(CARDS[c], "stage2", False)]
    if not defn: defn = poke
    return frozenset(defn)

def label(sig):
    return " / ".join(sorted(name(c) for c in sig))

# --- scan each day ---
MAX_PER_DAY = 6000
appear = defaultdict(lambda: defaultdict(int))   # sig -> day -> games
wins   = defaultdict(lambda: defaultdict(int))   # sig -> day -> wins
totals = {}
for day, d in day_dirs.items():
    files = glob.glob(d + "/*.json") + glob.glob(d + "/*.json.gz")
    if len(files) > MAX_PER_DAY: files = random.sample(files, MAX_PER_DAY)
    clean = 0
    for fp in files:
        try:
            dk, w, st = decks_winner(load(fp))
            if w is None or len(dk) < 2 or any(s != "DONE" for s in st): continue
            clean += 1
            for a in (0, 1):
                appear[archetype(dk[a])][day] += 1
            wins[archetype(dk[w])][day] += 1
        except Exception:
            continue
    totals[day] = clean
    print(f"  {day}: {clean} clean games")

# --- trend table: top archetypes by total games, win% per day ---
days = list(day_dirs.keys())
overall = sorted(appear, key=lambda s: sum(appear[s].values()), reverse=True)

print("\n=== WIN% BY DAY (share of that day's games in parens) ===")
hdr = "archetype".ljust(34) + "".join(d[-5:].rjust(13) for d in days)
print(hdr); print("-"*len(hdr))
for sig in overall[:14]:
    row = label(sig)[:33].ljust(34)
    for d in days:
        g = appear[sig].get(d, 0); wn = wins[sig].get(d, 0)
        if g:
            share = g / (2*totals[d]) * 100         # appears once per deck, 2 decks/game
            row += f"{wn/g*100:3.0f}% ({share:2.0f}%)".rjust(13)
        else:
            row += "—".rjust(13)
    print(row)

print("\n(reading: '62% (21%)' = won 62% of its games that day, was 21% of the field)")
