# Extracted from jiku0730__first-player-advantage-in-pokemon-tcg.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import os, sys, glob, random, csv, collections

# --- locate the cg simulator package and deck.csv (Kaggle / local 両対応) ---
def find_dir_with(filename, roots):
    for root in roots:
        for p in glob.glob(os.path.join(root, '**', filename), recursive=True):
            return os.path.dirname(p)
    return None

roots = ['/kaggle/input', '.', '..', '/kaggle/working']
cg_dir = find_dir_with('libcg.so', roots) or find_dir_with('sim.py', roots)
assert cg_dir, 'cg package (libcg.so) が見つかりません / cg package not found'
pkg_parent = os.path.dirname(cg_dir)
sys.path.insert(0, pkg_parent)

deck_path = None
for p in glob.glob('/kaggle/input/**/deck.csv', recursive=True) + glob.glob('**/deck.csv', recursive=True):
    deck_path = p; break
assert deck_path, 'deck.csv が見つかりません / deck.csv not found'
print('cg dir  :', cg_dir)
print('deck    :', deck_path)

from cg.game import battle_start, battle_select, battle_finish
print('simulator loaded OK')

# %% [notebook cell 5]
def read_deck(path):
    with open(path) as f:
        rows = f.read().split('\n')
    return [int(rows[i]) for i in range(60)]

def random_choices(select, rng):
    n = len(select['option']); k = select['maxCount']
    if k <= 0 or n == 0:
        return []
    return rng.sample(range(n), min(k, n))

# 終了理由コード (cg/api.py の RESULT ログ): 1=プライズ完取, 2=山札切れ, 3=バトル場不在, 4=カード効果
# 図のラベルは英語のみ（Kaggle既定フォントに日本語が無く文字化けするため。日本語はMarkdown側に記載）
REASON = {1: 'Prize taken', 2: 'Deck out', 3: 'No active', 4: 'Card effect'}

def play_one_game(deck0, deck1, rng, max_steps=5000):
    obs, start = battle_start(deck0, deck1)
    if obs is None:
        return None
    first_player = result = -1
    reason = None; last_turn = 0
    try:
        for _ in range(max_steps):
            for log in obs.get('logs', []):
                if log.get('type') == 23 and log.get('reason') is not None:
                    reason = log['reason']
            cur = obs.get('current')
            if cur:
                last_turn = cur.get('turn', last_turn)
                if cur.get('firstPlayer', -1) != -1:
                    first_player = cur['firstPlayer']
                if cur.get('result', -1) != -1:
                    result = cur['result']; break
            sel = obs.get('select')
            if sel is None:
                break
            obs = battle_select(random_choices(sel, rng))
    finally:
        battle_finish()
    return {'first_player': first_player, 'result': result, 'reason': reason,
            'turns': last_turn,
            'first_won': int(result == first_player) if result in (0, 1) else None,
            'draw': int(result == 2)}

# %% [notebook cell 7]
N_GAMES = 2000
SEED = 0
deck = read_deck(deck_path)
rng = random.Random(SEED)

rows = []
for g in range(N_GAMES):
    r = play_one_game(deck, deck, rng)
    if r is not None:
        rows.append(r)
    if (g + 1) % 250 == 0:
        print(f'{g + 1}/{N_GAMES} games')

print('done:', len(rows), 'games')

# %% [notebook cell 9]
first_wins = sum(1 for r in rows if r['first_won'] == 1)
second_wins = sum(1 for r in rows if r['first_won'] == 0)
draws = sum(r['draw'] for r in rows)
decided = first_wins + second_wins

p = first_wins / decided
se = (p * (1 - p) / decided) ** 0.5  # 二項分布の標準誤差 / binomial SE
ci = 1.96 * se

# 先攻が決めた手番（コイントス）の偏り確認 / coin-toss balance check
coin = collections.Counter(r['first_player'] for r in rows)

print(f'games (decided): {decided}   draws: {draws}')
print(f'first-player wins : {first_wins}')
print(f'second-player wins: {second_wins}')
print(f'FIRST-PLAYER WIN RATE: {p*100:.1f}%  (95% CI +/- {ci*100:.1f} pt)')
print(f'coin-toss balance (firstPlayer index): {dict(coin)}')

# %% [notebook cell 11]
import matplotlib.pyplot as plt
plt.rcParams['figure.dpi'] = 120

fig, ax = plt.subplots(figsize=(5, 4.2))
labels = ['First player', 'Second player']
vals = [p * 100, (1 - p) * 100]
errs = [ci * 100, ci * 100]
bars = ax.bar(labels, vals, yerr=errs, capsize=8,
              color=['#d1495b', '#3b6ea5'], width=0.6)
ax.axhline(50, ls='--', c='gray', lw=1)
ax.text(1.45, 50.4, '50% (no edge)', color='gray', ha='right', fontsize=9)
ax.set_ylabel('Win rate (%)')
ax.set_ylim(40, 60)
for b, v in zip(bars, vals):
    ax.text(b.get_x() + b.get_width()/2, v + 0.4, f'{v:.1f}%', ha='center', fontweight='bold')
ax.set_title(f'First vs Second  (mirror match, random policy, n={decided})')
plt.tight_layout(); plt.show()

# %% [notebook cell 13]
# 終了理由の内訳（先攻勝ち / 後攻勝ち別）/ win-reason breakdown by who won
cats = [3, 1, 2, 4]  # 出現順 / by frequency
first_r = collections.Counter(r['reason'] for r in rows if r['first_won'] == 1)
second_r = collections.Counter(r['reason'] for r in rows if r['first_won'] == 0)
present = [c for c in cats if first_r.get(c, 0) + second_r.get(c, 0) > 0]
x = range(len(present)); w = 0.38
fig, ax = plt.subplots(figsize=(6.5, 4.2))
ax.bar([i - w/2 for i in x], [first_r.get(c, 0) for c in present], w, label='First won', color='#d1495b')
ax.bar([i + w/2 for i in x], [second_r.get(c, 0) for c in present], w, label='Second won', color='#3b6ea5')
ax.set_xticks(list(x)); ax.set_xticklabels([REASON.get(c, str(c)) for c in present], fontsize=9)
ax.set_ylabel('Games')
ax.set_title('How games end (by winner)')
ax.legend(); plt.tight_layout(); plt.show()

# %% [notebook cell 14]
# ゲーム長別の先攻勝率 / first-player win rate by game length
buckets = [(1, 8, 'short\n(<=8t)'), (9, 16, 'mid\n(9-16t)'), (17, 999, 'long\n(17t+)')]
xs, ys, es = [], [], []
for lo, hi, name in buckets:
    sub = [r for r in rows if lo <= r['turns'] <= hi and r['first_won'] is not None]
    if not sub:
        continue
    fw = sum(r['first_won'] for r in sub); n = len(sub)
    pr = fw / n
    xs.append(f'{name}\n(n={n})'); ys.append(pr * 100)
    es.append(1.96 * (pr * (1 - pr) / n) ** 0.5 * 100)
fig, ax = plt.subplots(figsize=(6, 4.2))
ax.bar(xs, ys, yerr=es, capsize=7, color='#e3a857')
ax.axhline(50, ls='--', c='gray', lw=1)
ax.set_ylabel('First-player win rate (%)'); ax.set_ylim(40, 65)
for i, v in enumerate(ys):
    ax.text(i, v + 0.5, f'{v:.1f}%', ha='center', fontweight='bold')
ax.set_title('First-player win rate by game length')
plt.tight_layout(); plt.show()
