# Extracted from jetthuang__reading-the-meta-from-replays.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import os, glob, json, collections
import pandas as pd
import matplotlib.pyplot as plt

REPLAY_GLOB = '/kaggle/input/**/*.json'
CARD_CSV    = '/kaggle/input/competitions/pokemon-tcg-ai-battle/EN_Card_Data.csv'
MAX_FILES   = 4000
MIN_GAMES   = 25    # drop archetypes with too few samples to mean anything

plt.rcParams['figure.figsize'] = (9, 5)
plt.rcParams['axes.grid'] = True
plt.rcParams['grid.alpha'] = 0.25

# %% [notebook cell 5]
CARD_NAME = {}
try:
    _cm = pd.read_csv(CARD_CSV)
    idcol = next(c for c in _cm.columns if c.lower() in ('cardid','id','card_id'))
    nmcol = next(c for c in _cm.columns if 'name' in c.lower())
    CARD_NAME = dict(zip(_cm[idcol].astype(int), _cm[nmcol].astype(str)))
    print(len(CARD_NAME), 'card names')
except Exception as e:
    print('no card csv, using #id labels —', e)

def cname(cid):
    return CARD_NAME.get(int(cid), f'#{cid}') if cid is not None else '?'

# %% [notebook cell 7]
def deck_from_steps(ep):
    # both decklists appear as a 60-length action in the first couple of steps
    out = {}
    for st in ep.get('steps', [])[:4]:
        for i in (0, 1):
            a = st[i].get('action')
            if isinstance(a, list) and len(a) >= 55:
                out[i] = list(a)
    return out

def outcome(ep):
    rw = ep.get('rewards')
    # some replays are draws or unfinished — rewards can hold None
    if not rw or len(rw) != 2 or rw[0] is None or rw[1] is None or rw[0] == rw[1]:
        return None
    return 0 if rw[0] > rw[1] else 1

files = glob.glob(REPLAY_GLOB, recursive=True)[:MAX_FILES]
print(len(files), 'files')
rows = []
for fp in files:
    try:
        ep = json.load(open(fp, encoding='utf-8'))
        if not isinstance(ep, dict) or 'steps' not in ep:
            continue
        dk = deck_from_steps(ep); win = outcome(ep)
        turns = 0
        for st in ep['steps']:
            for i in (0, 1):
                cur = (st[i].get('observation') or {}).get('current') or {}
                turns = max(turns, cur.get('turn') or 0)
        for i in (0, 1):
            if i in dk:
                rows.append({'deck': tuple(dk[i]), 'won': (win == i) if win is not None else None, 'turns': turns})
    except Exception:
        continue   # skip any malformed replay rather than kill the run
matches = pd.DataFrame(rows)
print(len(matches), 'deck appearances')

# %% [notebook cell 9]
# signature cards per archetype — add your own, these are the ones I bothered with
SIGNATURES = {
    'Archaludon Metal':      {169, 190},
    'Mega Lucario':          {677, 678},
    'Alakazam':              {741, 742, 743},
    'Marnie Grimmsnarl':     {646, 647, 648},
    'Mega Starmie':          {1030, 1031},
    'Great Tusk / Crustle':  {344, 345, 532},
    # TODO: Dragapult, Garchomp, Bellibolt, Kangaskhan — haven't done these yet
}

def tag(deck):
    ids = set(deck)
    best, best_hit = 'Other', 0
    for name, sig in SIGNATURES.items():
        h = len(ids & sig)
        if h > best_hit:
            best, best_hit = name, h
    return best

matches['archetype'] = matches['deck'].map(tag)
matches['archetype'].value_counts()

# %% [notebook cell 11]
share = matches['archetype'].value_counts()
share = share[share >= MIN_GAMES]
ax = share.plot(kind='barh', color='#3a6ea5')
ax.invert_yaxis(); ax.set_xlabel('deck appearances'); ax.set_title('Archetype share')
for i, v in enumerate(share.values):
    ax.text(v, i, f' {100*v/share.sum():.1f}%', va='center')
plt.tight_layout(); plt.show()

# %% [notebook cell 13]
g = matches[matches['archetype'].isin(share.index)]
order = g.groupby('archetype')['turns'].median().sort_values().index
data = [g[g['archetype'] == a]['turns'].values for a in order]
plt.boxplot(data, vert=False, labels=list(order), showfliers=False)
plt.xlabel('turns'); plt.title('Game length by archetype')
plt.tight_layout(); plt.show()

# %% [notebook cell 15]
atk = collections.defaultdict(collections.Counter)
for fp in files:
    try:
        ep = json.load(open(fp, encoding='utf-8'))
        dk = deck_from_steps(ep)
        arch = {i: tag(dk[i]) for i in dk}
        for st in ep.get('steps', []):
            for i in (0, 1):
                o = st[i].get('observation'); a = st[i].get('action')
                if not o or not o.get('select') or not isinstance(a, list):
                    continue
                opts = o['select'].get('option') or []
                for idx in a:
                    if isinstance(idx, int) and idx < len(opts):
                        opt = opts[idx]
                        if opt.get('type') == 13 and opt.get('attackId') is not None:
                            atk[arch.get(i, 'Other')][opt['attackId']] += 1
    except Exception:
        continue

for a in list(share.index)[:6]:
    top = atk[a].most_common(5)
    if top:
        print(a)
        for aid, c in top:
            print('  ', aid, 'x', c)
        print()
