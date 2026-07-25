# Extracted from sonika20000002__pokemon-tcg-analysis.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import os, re, random, warnings, glob
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.gridspec as gridspec
import seaborn as sns
from collections import Counter, defaultdict
warnings.filterwarnings('ignore')

sns.set_theme(style='whitegrid', context='notebook')
plt.rcParams.update({
    'figure.titlesize': 16, 'axes.titlesize': 14,
    'axes.labelsize': 12, 'font.size': 11, 'figure.dpi': 120,
})
P = {'blue':'#1f77b4','red':'#d62728','gold':'#ff7f0e',
     'green':'#2ca02c','purple':'#9467bd','teal':'#17becf','grey':'#7f7f7f'}

CSV_PATH = None
for _base in [
    '/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy',
    '/kaggle/input/competitions/pokemon-tcg-ai-battle',
    '/kaggle/input/pokemon-tcg-ai-battle-challenge-strategy',
    '/kaggle/input/pokemon-tcg-ai-battle',
]:
    for _name in ['EN_Card_Data.csv', 'EN Card Data.csv']:
        _p = os.path.join(_base, _name)
        if os.path.exists(_p):
            CSV_PATH = _p
            break
    if CSV_PATH:
        break

if CSV_PATH is None:
    raise FileNotFoundError(
        "EN_Card_Data.csv not found. Add competition data as notebook input."
    )

print(f"CSV: {CSV_PATH}")

raw = pd.read_csv(CSV_PATH)
raw.columns = raw.columns.str.strip()
for col in raw.select_dtypes('object').columns:
    raw[col] = raw[col].astype(str).str.strip().replace({'nan':np.nan,'None':np.nan,'n/a':np.nan})
raw['HP'] = pd.to_numeric(raw['HP'], errors='coerce')
raw['Retreat_n'] = pd.to_numeric(raw['Retreat'], errors='coerce').fillna(0)
raw['Type'] = raw['Type'].replace('竜', '{Dragon}')

def parse_damage(s):
    if pd.isna(s): return np.nan
    nums = re.findall(r'\d+', str(s))
    return float(nums[0]) if nums else np.nan

def parse_cost(s):
    if pd.isna(s) or str(s).strip() in ('No cost','nan'): return 0
    return str(s).count('●') + str(s).count('{')

raw['dmg_val']     = raw['Damage'].apply(parse_damage)
raw['energy_cost'] = raw['Cost'].apply(parse_cost)
raw['DPE']         = raw['dmg_val'] / raw['energy_cost'].replace(0, np.nan)

df  = raw.drop_duplicates(subset=['Card ID']).copy()
pok = df[df['Stage (Pokémon)/Type (Energy and Trainer)'].str.contains('Pokémon', na=False) &
         ~df['Stage (Pokémon)/Type (Energy and Trainer)'].str.contains('Tool', na=False)].copy()

print(f'Raw rows: {len(raw):,}  →  Unique cards: {len(df):,}')
print(f'Unique Pokémon cards: {len(pok):,}')

# %% [notebook cell 4]
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ── Left: Prize race heatmap ──────────────────────────────────────────
dmg_ax = np.arange(40, 290, 5)
hp_ax  = np.arange(60, 340, 5)
DM, HP = np.meshgrid(dmg_ax, hp_ax)
shots  = np.ceil(HP / DM)
atks_to_win = 3 * shots   # 3 KOs × shots/KO (all-ex opponent, 2 prizes each)

lvls = [3, 4, 5, 6, 8, 10, 15, 25]
cf = axes[0].contourf(DM, HP, atks_to_win, levels=lvls, cmap='RdYlGn_r', alpha=0.9)
axes[0].contour(DM, HP, atks_to_win, levels=lvls, colors='white', alpha=0.25, linewidths=0.5)
plt.colorbar(cf, ax=axes[0], label='Attacks to win (vs all-ex opponent)')

attackers = [
    ('Zacian ex\nSlashing Strike', 210, 220, P['blue']),
    ('Zacian ex\n+ Max Belt',      260, 220, P['teal']),
    ('Palafin ex\nGiga Impact',    250, 180, P['purple']),
    ('Pikachu ex\nCircle Circuit',  90, 200, P['gold']),
    ('Ceruledge\nInfernal Slash',  220, 170, P['red']),
]
for name, dmg, hp, col in attackers:
    axes[0].scatter(dmg, hp, s=180, c=col, zorder=5, edgecolors='white', linewidths=1.5)
    axes[0].annotate(name, (dmg, hp), xytext=(6, 4), textcoords='offset points',
                     fontsize=8, color=col, fontweight='bold')
axes[0].axvline(210, color=P['blue'], linestyle='--', alpha=0.4, lw=1.2)
axes[0].axvline(260, color=P['teal'], linestyle='--', alpha=0.4, lw=1.2)
axes[0].set_xlabel('Damage per Attack')
axes[0].set_ylabel('Opponent Active HP')
axes[0].set_title('Prize Race Heatmap\n(attacks to win, all-ex opponent, 2 prizes per KO)')

# ── Right: Opponent turns to respond (one-shot vs two-shot) ──────────
hp_vals  = np.arange(100, 310, 10)
opp_turns_1shot = np.ceil(hp_vals / 210) * np.ceil(6 / 2)   # Zacian one-shots → 3 attacks
opp_turns_2shot = np.ceil(hp_vals / 120) * np.ceil(6 / 2)   # 2-shot at 120 dmg

axes[1].plot(hp_vals, opp_turns_1shot, color=P['blue'],  lw=2.5, label='Zacian ex (210 dmg, one-shot)')
axes[1].plot(hp_vals, opp_turns_2shot, color=P['red'],   lw=2.5, label='Typical 2-shot (120 dmg)', linestyle='--')
axes[1].fill_between(hp_vals, opp_turns_1shot, opp_turns_2shot, alpha=0.12, color=P['red'],
                     label='Opponent\'s extra response turns')

axes[1].axvline(220, color=P['grey'], linestyle=':', lw=1.2, alpha=0.7)
axes[1].text(222, axes[1].get_ylim()[0] + 0.2 if axes[1].get_ylim()[0] > 0 else 0.5,
             'Most ex HP\n(220)', fontsize=8, color=P['grey'])
axes[1].set_xlabel('Opponent Active Pokémon HP')
axes[1].set_ylabel('Attacks you need to win')
axes[1].set_title('Attacks to Win vs. Opponent HP\n(one-shot vs two-shot strategy)')
axes[1].legend(fontsize=9)

fig.suptitle('Section 2: The Prize Race Framework', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_prize_race.png', dpi=150, bbox_inches='tight')
plt.show()
print('One-shot strategy vs 2-shot: opponent gets ~2× fewer turns to respond.')

# %% [notebook cell 6]

# Focus on Basic ex Pokémon — these are the cards you actually attack in competitive play.
# Stage 1/2 ex (Gardevoir ex, Charizard ex) sit on the bench or evolve in later turns;
# Basic ex are the primary targets in the active position each turn.
ex_pok = pok[
    pok['Rule'].isin(['Pokémon ex','Mega Pokémon ex']) &
    pok['Stage (Pokémon)/Type (Energy and Trainer)'].str.contains('Basic', na=False)
].dropna(subset=['HP']).copy()
mega   = ex_pok[ex_pok['Rule'] == 'Mega Pokémon ex']
reg_ex = ex_pok[ex_pok['Rule'] == 'Pokémon ex']

thresholds = [
    (210, P['blue'],   'Slashing Strike (210)'),
    (260, P['teal'],   'Slashing Strike + Max Belt (260)'),
    (120, P['gold'],   'Typical 2-shot dmg (120)'),
]

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ── Left: HP histogram ────────────────────────────────────────────────
axes[0].hist(reg_ex['HP'], bins=18, color=P['blue'],  alpha=0.7, label='Basic Pokémon ex',       edgecolor='white')
axes[0].hist(mega['HP'],   bins=8,  color=P['purple'],alpha=0.7, label='Basic Mega Pokémon ex',  edgecolor='white')

ymax = axes[0].get_ylim()[1] if axes[0].get_ylim()[1] > 0 else 14
for dmg, col, label in thresholds:
    axes[0].axvline(dmg, color=col, linestyle='--', lw=2.2)
    pct = (ex_pok['HP'] <= dmg).mean() * 100
    axes[0].text(dmg + 2, ymax * 0.78, f'{label}\n{pct:.0f}% one-shot',
                 color=col, fontsize=8, fontweight='bold')

axes[0].set_xlabel('HP')
axes[0].set_ylabel('Count')
axes[0].set_title(f'HP Distribution: Basic ex Pokémon (n={len(ex_pok)})\n(Stage 1/2 excluded — not primary targets)')
axes[0].legend()

# ── Right: Cumulative one-shot coverage ───────────────────────────────
hp_range = np.arange(50, 330, 5)
cdf = [(ex_pok['HP'] <= h).mean() * 100 for h in hp_range]
axes[1].plot(hp_range, cdf, color=P['blue'], lw=2.5)
axes[1].fill_between(hp_range, cdf, alpha=0.12, color=P['blue'])

for dmg, col, label in thresholds:
    pct = (ex_pok['HP'] <= dmg).mean() * 100
    axes[1].axvline(dmg, color=col, linestyle='--', lw=2)
    axes[1].axhline(pct, color=col, linestyle=':', alpha=0.4)
    axes[1].scatter([dmg], [pct], color=col, s=130, zorder=5)
    axes[1].annotate(f'{pct:.0f}%', (dmg, pct), xytext=(6, -14),
                     textcoords='offset points', color=col, fontsize=9, fontweight='bold')

axes[1].set_xlabel('Damage Threshold')
axes[1].set_ylabel('% of Basic ex Pokémon one-shot')
axes[1].set_title('Cumulative One-Shot Coverage\n(Basic ex Pokémon only — competitive targets)')
axes[1].set_ylim(0, 108)

fig.suptitle('Section 3: The One-Shot Economy', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_oneshot.png', dpi=150, bbox_inches='tight')
plt.show()

print(f'Basic ex Pokémon in pool: {len(ex_pok)}  (Pokémon ex: {len(reg_ex)}, Mega ex: {len(mega)})')
for dmg, _, label in thresholds:
    pct = (ex_pok['HP'] <= dmg).mean() * 100
    n   = (ex_pok['HP'] <= dmg).sum()
    print(f'  {label}: one-shots {n}/{len(ex_pok)} ({pct:.1f}%)')
print(f'\nKey: Max Belt (260 dmg) one-shots {(ex_pok["HP"]<=260).sum()}/{len(ex_pok)} ({(ex_pok["HP"]<=260).mean()*100:.0f}%) of competitive Basic ex.')

# %% [notebook cell 8]
nci_data = [
    ('Zacian ex',    'Slashing Strike', 210, 70.0, 14, 4, 0,
     'Steel Armament self-attaches energy — zero external acceleration needed'),
    ('Palafin ex',   'Giga Impact',     250, 250.0, 10, 6, 6,
     'Finizen pre-evolution required; needs Irida + Misty for acceleration'),
    ('Pikachu ex',   'Circle Circuit',   90,  30.0, 12, 4, 4,
     'Bench-dependent: needs 4 Electric Pokémon on bench for full damage'),
    ('Gardevoir ex', 'Psychic Embrace', 190,  63.3, 10, 6, 0,
     'Ability attaches from discard (fast), but requires Stage 2 chain (3 card line)'),
    ('Charizard ex', 'Burning Darkness',180,  60.0, 12, 6, 4,
     'Stage 2 evolution + Magma Basin; consistent but slow setup'),
]

nci_df = pd.DataFrame(nci_data,
    columns=['Attacker','Attack','Damage','Raw DPE',
             'Energy in Deck','Search Cards','Accel Supporters','Notes'])
nci_df['NCI'] = nci_df['Energy in Deck'] + nci_df['Search Cards'] + nci_df['Accel Supporters']
nci_df['DPE Rank'] = nci_df['Raw DPE'].rank(ascending=False).astype(int)
nci_df['NCI Rank'] = nci_df['NCI'].rank().astype(int)
nci_df = nci_df.sort_values('NCI')

fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# ── Left: Stacked NCI bar ─────────────────────────────────────────────
x = np.arange(len(nci_df))
w = 0.55
b1 = axes[0].bar(x, nci_df['Energy in Deck'],   w, label='Energy cards in deck',     color=P['blue'],   alpha=0.85)
b2 = axes[0].bar(x, nci_df['Search Cards'],     w, bottom=nci_df['Energy in Deck'],  label='Search cards',            color=P['gold'],   alpha=0.85)
b3 = axes[0].bar(x, nci_df['Accel Supporters'], w,
                 bottom=nci_df['Energy in Deck'] + nci_df['Search Cards'],
                 label='Accel supporters',       color=P['red'],    alpha=0.85)

for i, (_, row) in enumerate(nci_df.iterrows()):
    axes[0].text(i, row['NCI'] + 0.5, str(int(row['NCI'])), ha='center', fontsize=11, fontweight='bold')

# Highlight Zacian
zidx = list(nci_df['Attacker']).index('Zacian ex')
for collection in [b1, b2, b3]:
    bars_list = collection.get_children() if hasattr(collection, 'get_children') else []
try:
    b1.patches[zidx].set_edgecolor('gold')
    b1.patches[zidx].set_linewidth(3)
except: pass

axes[0].set_xticks(x)
axes[0].set_xticklabels(nci_df['Attacker'], fontsize=10)
axes[0].set_ylabel('Card Slots Consumed')
axes[0].set_title('Net Card Investment (NCI)\nTotal deck slots to fire one competitive attack')
axes[0].legend(loc='upper left', fontsize=9)

# ── Right: DPE rank vs NCI rank ───────────────────────────────────────
colors_s = [P['blue'] if a == 'Zacian ex' else P['grey'] for a in nci_df['Attacker']]
sizes_s  = [200 if a == 'Zacian ex' else 90 for a in nci_df['Attacker']]
axes[1].scatter(nci_df['DPE Rank'], nci_df['NCI Rank'], c=colors_s, s=sizes_s, zorder=5)
for _, row in nci_df.iterrows():
    col = P['blue'] if row['Attacker'] == 'Zacian ex' else '#444'
    axes[1].annotate(row['Attacker'], (row['DPE Rank'], row['NCI Rank']),
                     xytext=(6, 4), textcoords='offset points', fontsize=9, color=col)

axes[1].set_xlabel('DPE Rank  (1 = highest DPE)')
axes[1].set_ylabel('NCI Rank  (1 = lowest card investment)')
axes[1].set_title('DPE Rank vs NCI Rank\nHigh DPE ≠ Low Setup Cost')
axes[1].set_xticks([1,2,3,4,5]); axes[1].set_yticks([1,2,3,4,5])
axes[1].invert_xaxis(); axes[1].invert_yaxis()
axes[1].axvline(3, color='grey', linestyle=':', alpha=0.35)
axes[1].axhline(3, color='grey', linestyle=':', alpha=0.35)
axes[1].text(4.6, 1.3, 'High DPE\nLow Cost\n(ideal)', ha='center', fontsize=8,
             color='green', style='italic')
axes[1].text(1.4, 4.7, 'Low DPE\nHigh Cost\n(avoid)', ha='center', fontsize=8,
             color='red', style='italic')

fig.suptitle('Section 4: Net Card Investment — Why DPE Alone Misleads', fontsize=15, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_nci.png', dpi=150, bbox_inches='tight')
plt.show()
print(nci_df[['Attacker','Damage','Raw DPE','NCI','DPE Rank','NCI Rank']].to_string(index=False))

# %% [notebook cell 10]

DECK = (
    [336]*4  + [1205]*4 + [1227]*4 + [1235]*4 + [1182]*2 + [1198]*2 +
    [1121]*4 + [1123]*4 + [1122]*4 + [1158]*1 +
    [1097]*2 + [1118]*2 + [1140]*3 + [1116]*3 + [1139]*3 + [8]*14
)
assert len(DECK) == 60

ZACIAN=336; ENERGY=8; UBALL=1121; LILLIE=1227; CYRANO=1205; WAITRESS=1235; POKEGEAR=1122
# Cards that directly access Zacian: Zacian itself, Ultra Ball, Cyrano (searches up to 2 ex)
ZACIAN_ACCESS = {ZACIAN, UBALL, CYRANO}
N_SIM = 20_000

def simulate_opens(deck, n=N_SIM):
    deck = list(deck)
    results = defaultdict(int)
    energy_in_hand = []
    for _ in range(n):
        random.shuffle(deck)
        hand  = deck[:7]
        draw1 = deck[7]
        h8    = hand + [draw1]
        has_z    = any(c == ZACIAN for c in hand)
        has_e    = any(c == ENERGY for c in hand)
        has_uball= any(c == UBALL  for c in hand)
        has_cyr  = any(c == CYRANO for c in hand)
        has_draw = any(c in (LILLIE,CYRANO,WAITRESS,POKEGEAR) for c in hand)
        can_access = any(c in ZACIAN_ACCESS for c in hand)   # Zacian, Ball, or Cyrano
        t1_atk     = has_z and has_e
        t2_e_cnt   = sum(1 for c in h8 if c == ENERGY)
        t2_slash   = has_z and t2_e_cnt >= 2
        strict_brick = not has_z and not has_uball
        full_brick   = not can_access          # no Zacian, Ball, OR Cyrano
        results['has_zacian']     += has_z
        results['has_uball']      += has_uball
        results['has_cyrano']     += has_cyr
        results['can_access']     += can_access
        results['has_energy']     += has_e
        results['has_draw']       += has_draw
        results['t1_attack']      += t1_atk
        results['t2_slashing']    += t2_slash
        results['strict_brick']   += strict_brick
        results['full_brick']     += full_brick
        energy_in_hand.append(sum(1 for c in hand if c == ENERGY))
    return {k: v/n for k,v in results.items()}, energy_in_hand

probs, energy_counts = simulate_opens(DECK)

# Sensitivity: vary Zacian count
base_others = [c for c in DECK if c != ZACIAN]
sensitivity = {}
for n_z in [2,3,4]:
    d = [ZACIAN]*n_z + base_others[:60-n_z]
    p, _ = simulate_opens(d)
    sensitivity[n_z] = p

fig, axes = plt.subplots(1, 3, figsize=(18, 6))

# ── Left: Access hierarchy bars ───────────────────────────────────────
access_metrics = {
    'Zacian ex\ndirectly':         probs['has_zacian'],
    'Zacian OR\nUltra Ball':       probs['has_zacian'] + (1-probs['has_zacian'])*probs['has_uball'],
    'Any Zacian access\n(+Cyrano)':probs['can_access'],
    'T1 attack\n(Zacian + Energy)':probs['t1_attack'],
    'T2 Slashing Strike\n(210 dmg)':probs['t2_slashing'],
    'No access\n(full brick)':     probs['full_brick'],
}
bar_colors = [P['grey'],P['blue'],P['teal'],P['green'],P['gold'],P['red']]
bars = axes[0].barh(list(access_metrics.keys()), list(access_metrics.values()),
                    color=bar_colors, alpha=0.85, edgecolor='white')
for bar, val in zip(bars, access_metrics.values()):
    axes[0].text(bar.get_width()+0.01, bar.get_y()+bar.get_height()/2,
                 f'{val*100:.1f}%', va='center', fontsize=10, fontweight='bold')
axes[0].set_xlim(0, 1.18)
axes[0].set_xlabel('Probability')
axes[0].set_title(f'Opener Access to Zacian ex\n(n={N_SIM:,} simulations — 4× Zacian deck)')

# ── Middle: Energy in hand distribution ───────────────────────────────
ec = Counter(energy_counts)
xs = sorted(ec.keys())
axes[1].bar(xs, [ec[x]/N_SIM*100 for x in xs],
            color=P['blue'], alpha=0.85, edgecolor='white')
axes[1].set_xlabel('Metal Energy cards in opening 7')
axes[1].set_ylabel('Probability (%)')
axes[1].set_title('Metal Energy Count in Opening Hand\n(14 energy in 60-card deck)')
for x in xs:
    axes[1].text(x, ec[x]/N_SIM*100+0.4, f'{ec[x]/N_SIM*100:.0f}%', ha='center', fontsize=9)

# ── Right: Sensitivity ────────────────────────────────────────────────
x_pos = [2,3,4]
for metric, col, lbl in [
    ('can_access', P['teal'],  'Any Zacian access'),
    ('t1_attack',  P['green'], 'T1 attack rate'),
    ('full_brick', P['red'],   'Full brick rate'),
]:
    vals = [sensitivity[n][metric]*100 for n in x_pos]
    axes[2].plot(x_pos, vals, marker='o', lw=2.5, label=lbl, color=col)
    for n, v in zip(x_pos, vals):
        axes[2].annotate(f'{v:.0f}%', (n, v), xytext=(4,4), textcoords='offset points', fontsize=8)
axes[2].axvline(4, color='gold', linestyle='--', alpha=0.5, label='Our deck (4×)')
axes[2].set_xlabel('Zacian ex count in deck')
axes[2].set_ylabel('Probability (%)')
axes[2].set_title('Consistency Sensitivity\nEffect of Zacian count on key metrics')
axes[2].legend(fontsize=9); axes[2].set_xticks([2,3,4])

fig.suptitle('Section 5: Opening Hand Consistency — Monte Carlo (20,000 simulations)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_consistency.png', dpi=150, bbox_inches='tight')
plt.show()

print('Opener access breakdown:')
for label, val in access_metrics.items():
    print(f'  {label.replace(chr(10)," "):<40} {val*100:.1f}%')

# %% [notebook cell 12]
N_PRIZE = 50_000

def sim_prizes(deck, target, n=N_PRIZE):
    deck = list(deck)
    cnt = Counter()
    for _ in range(n):
        random.shuffle(deck)
        cnt[sum(1 for c in deck[:6] if c == target)] += 1
    return {k: v/n for k,v in sorted(cnt.items())}

def sim_t1_by_prized(deck, n=20_000):
    deck = list(deck); res = defaultdict(lambda: defaultdict(int))
    for _ in range(n):
        random.shuffle(deck)
        prizes = deck[:6]; hand = deck[6:13]
        n_prized = sum(1 for c in prizes if c == ZACIAN)
        has_z = any(c == ZACIAN for c in hand)
        has_e = any(c == ENERGY for c in hand)
        res[n_prized]['t1'] += has_z and has_e
        res[n_prized]['n']  += 1
    return {k: v['t1']/v['n'] for k,v in res.items() if v['n'] > 200}

zac_dist    = sim_prizes(DECK, ZACIAN)
energy_dist = sim_prizes(DECK, ENERGY)
t1_impact   = sim_t1_by_prized(DECK)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

# ── Left: Zacian prize distribution ──────────────────────────────────
xs = sorted(zac_dist.keys())
bars = axes[0].bar(xs, [zac_dist[x]*100 for x in xs],
                   color=P['blue'], alpha=0.85, edgecolor='white')
for bar, x in zip(bars, xs):
    axes[0].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.5,
                 f'{zac_dist[x]*100:.1f}%', ha='center', fontsize=10, fontweight='bold')
axes[0].set_xlabel('Zacian ex cards in prizes')
axes[0].set_ylabel('Probability (%)')
axes[0].set_title(f'Zacian ex Prize Distribution\n(4× in deck, n={N_PRIZE:,})')
axes[0].set_xticks(xs)

# ── Middle: Energy prize distribution ────────────────────────────────
xs2 = sorted(energy_dist.keys())
bars2 = axes[1].bar(xs2, [energy_dist[x]*100 for x in xs2],
                    color=P['teal'], alpha=0.85, edgecolor='white')
for bar, x in zip(bars2, xs2):
    if energy_dist[x] > 0.012:
        axes[1].text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.3,
                     f'{energy_dist[x]*100:.1f}%', ha='center', fontsize=9, fontweight='bold')
axes[1].set_xlabel('Metal Energy cards in prizes')
axes[1].set_ylabel('Probability (%)')
axes[1].set_title(f'Metal Energy Prize Distribution\n(14× in deck, n={N_PRIZE:,})')

# ── Right: T1 attack rate by Zacian prized ────────────────────────────
pkeys = sorted(t1_impact.keys())
cols_p = [P['green'] if k==0 else P['gold'] if k==1 else P['red'] for k in pkeys]
bars3 = axes[2].bar(pkeys, [t1_impact[k]*100 for k in pkeys],
                    color=cols_p, alpha=0.85, edgecolor='white')
for bar, k in zip(bars3, pkeys):
    axes[2].text(bar.get_x()+bar.get_width()/2, bar.get_height()+1,
                 f'{t1_impact[k]*100:.1f}%', ha='center', fontsize=11, fontweight='bold')
axes[2].set_xlabel('Zacian ex cards prized')
axes[2].set_ylabel('P(T1 attack) (%)')
axes[2].set_title('Impact of Prized Zacian on T1 Attack Rate')
axes[2].set_xticks(pkeys); axes[2].set_ylim(0, 100)

fig.suptitle('Section 6: Prize Card Variance Analysis (50,000 simulations)',
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('fig_prizes.png', dpi=150, bbox_inches='tight')
plt.show()

any_zac_prized = sum(v for k,v in zac_dist.items() if k >= 1)
print(f'P(≥1 Zacian prized) : {any_zac_prized*100:.1f}%')
print(f'P(≥3 energy prized) : {sum(v for k,v in energy_dist.items() if k>=3)*100:.1f}%')
for k in sorted(t1_impact.keys()):
    print(f'T1 attack rate ({k} Zacian prized): {t1_impact[k]*100:.1f}%')

# %% [notebook cell 14]
# Pre-computed from 300 engine-simulated games (heuristic vs heuristic, mirrored deck)
SIM = {
    'n_games': 300, 'avg_turns': 9.33, 'med_turns': 10,
    'avg_prizes': 1.82, 'avg_duration_ms': 55.8,
    'turn_dist':   {6:119, 7:4, 9:1, 10:107, 11:5, 12:1, 13:4, 14:43, 15:6, 16:5, 17:3, 18:2},
    'prize_dist':  {0:147, 2:62, 4:62, 6:29},
    'reason_dist': {3:244, 1:56},   # 3=no-active, 1=prizes
    'dec_types':   {'PLAY':13666,'ATTACH':5406,'END':4682,'ATTACK':2951,'RETREAT':408},
    'energy_by_turn':  {1:0.33,2:0.60,3:1.29,4:1.86,5:2.35,6:2.89,
                        7:1.83,8:2.28,9:2.79,10:3.48,11:2.25,12:2.62,
                        13:3.05,14:3.62,15:3.29,16:3.68,17:3.48,18:4.50},
    'prizes_by_turn':  {1:0,2:0,3:0,4:0,5:0,6:0.219,7:1.005,8:1.021,
                        9:1.013,10:1.159,11:1.441,12:1.974,13:2.179,
                        14:2.125,15:2.375,16:2.667,17:2.333},
    'attack_by_turn':  {2:282,3:281,4:297,5:296,6:300,7:167,8:174,
                        9:174,10:174,11:58,12:61,13:60,14:57,15:16,16:10,17:5,18:2},
}

# Live simulation (runs if engine is available — e.g. on Kaggle)
try:
    import sys, time as _time
    from cg.game import battle_start, battle_finish, battle_select
    from cg.api  import to_observation_class, OptionType, SelectType, SelectContext
    _OM={v.value:v.name for v in OptionType}; _SM={v.value:v.name for v in SelectType}
    _CM={v.value:v.name for v in SelectContext}
    def _on(v): return v.name if hasattr(v,'name') else _OM.get(v,str(v))
    def _sn(v): return v.name if hasattr(v,'name') else _SM.get(v,str(v))
    def _cn(v): return v.name if hasattr(v,'name') else _CM.get(v,str(v))
    def _agent(od):
        obs=to_observation_class(od)
        if obs.select is None: return list(DECK)
        sel,opts=obs.select,obs.select.option
        if _sn(sel.type)=='YES_NO': return [next((i for i,o in enumerate(opts) if _on(o.type)=='YES'),0)]
        if _cn(sel.context)=='SETUP_ACTIVE_POKEMON': return [0]
        if _cn(sel.context)=='SETUP_BENCH_POKEMON': return list(range(min(sel.maxCount,len(opts))))
        if _sn(sel.type)=='MAIN':
            atk=[i for i,o in enumerate(opts) if _on(o.type)=='ATTACK']
            att=[i for i,o in enumerate(opts) if _on(o.type)=='ATTACH']
            ply=[i for i,o in enumerate(opts) if _on(o.type)=='PLAY']
            end=next((i for i,o in enumerate(opts) if _on(o.type)=='END'),0)
            if atk: return [atk[-1]]
            if att and obs.current and not obs.current.energyAttached: return [att[0]]
            if ply: return [ply[0]]
            return [end]
        return list(range(min(max(sel.minCount,1),sel.maxCount,len(opts))))
    _e=defaultdict(list);_p=defaultdict(list);_a=defaultdict(int)
    _dt=Counter();_tl=[];_pl=[];_rl=[]
    for _g in range(300):
        _od,_st=battle_start(list(DECK),list(DECK))
        if _od is None:
            try: battle_finish()
            except: pass
            continue
        _our=_g%2;_logs=[]
        try:
            for _ in range(600):
                _obs=to_observation_class(_od);_s=_obs.current
                _logs.extend(_obs.logs or [])
                if _s and _s.result!=-1:
                    _tl.append(_s.turn);_pl.append(6-len(_s.players[_our].prize))
                    _rc=next((l.reason for l in reversed(_logs) if getattr(l,'reason',None)),1)
                    _rl.append(_rc); break
                if _obs.select is None: break
                if _s:
                    for _pi in range(2):
                        _ak=_s.players[_pi].active[0] if _s.players[_pi].active else None
                        if _ak: _e[_s.turn].append(len(_ak.energies or []))
                    _p[_s.turn].append(6-len(_s.players[_our].prize))
                    if _sn(_obs.select.type)=='MAIN':
                        for _o in _obs.select.option: _dt[_on(_o.type)]+=1
                        if any(_on(_o.type)=='ATTACK' for _o in _obs.select.option): _a[_s.turn]+=1
                _od=battle_select(_agent(_od))
        finally: battle_finish()
    import statistics as _st
    SIM.update({'n_games':len(_tl),'avg_turns':round(_st.mean(_tl),2) if _tl else 0,
                'avg_prizes':round(_st.mean(_pl),2) if _pl else 0,
                'turn_dist':dict(Counter(_tl)),'prize_dist':dict(Counter(_pl)),
                'reason_dist':dict(Counter(_rl)),'dec_types':dict(_dt),
                'energy_by_turn':{k:round(_st.mean(v),2) for k,v in _e.items()},
                'prizes_by_turn':{k:round(_st.mean(v),3) for k,v in _p.items()},
                'attack_by_turn':dict(_a)})
    print(f'Live engine: simulated {SIM["n_games"]} games, avg {SIM["avg_turns"]} turns.')
except ImportError:
    print('Engine not available — using pre-computed data (300 games).')

print(f"Games: {SIM['n_games']}  Avg turns: {SIM['avg_turns']}  Speed: {SIM['avg_duration_ms']:.1f}ms/game")

# %% [notebook cell 15]
fig = plt.figure(figsize=(18, 12))
gs  = gridspec.GridSpec(2, 3, figure=fig, hspace=0.42, wspace=0.35)

# ── 1: Game length distribution ───────────────────────────────────────
ax1 = fig.add_subplot(gs[0,0])
td  = SIM['turn_dist']
ts  = sorted(td.keys())
ax1.bar(ts, [td[t] for t in ts], color=P['blue'], alpha=0.85, edgecolor='white')
ax1.axvline(SIM['avg_turns'], color=P['red'],  linestyle='--', lw=2, label=f"Mean={SIM['avg_turns']}")
ax1.axvline(SIM['med_turns'], color=P['gold'], linestyle=':',  lw=2, label=f"Median={SIM['med_turns']}")
ax1.set_xlabel('Game Length (turns)'); ax1.set_ylabel('Games')
ax1.set_title('Game Length Distribution\n(bimodal: T6 sweeps vs T10 battles)')
ax1.legend(fontsize=8)

# ── 2: Energy accumulation curve ─────────────────────────────────────
ax2 = fig.add_subplot(gs[0,1])
et  = {int(k):v for k,v in SIM['energy_by_turn'].items()}
te  = sorted(et.keys())
ax2.plot(te, [et[t] for t in te], marker='o', color=P['teal'], lw=2.5)
ax2.fill_between(te, [et[t] for t in te], alpha=0.13, color=P['teal'])
ax2.axhline(1, color=P['gold'],  linestyle='--', alpha=0.6, label='Steel Armament (1 energy)')
ax2.axhline(3, color=P['green'], linestyle='--', alpha=0.6, label='Slashing Strike (3 energy)')
ax2.set_xlabel('Turn'); ax2.set_ylabel('Avg Energy on Active')
ax2.set_title('Energy Accumulation Curve\n(avg both players, 300 games)')
ax2.legend(fontsize=8); ax2.set_xlim(0.5, max(te)+0.5)

# ── 3: Prize accumulation curve ───────────────────────────────────────
ax3 = fig.add_subplot(gs[0,2])
pt  = {int(k):v for k,v in SIM['prizes_by_turn'].items()}
tp  = sorted(pt.keys())
ax3.plot(tp, [pt[t] for t in tp], marker='s', color=P['gold'], lw=2.5)
ax3.fill_between(tp, [pt[t] for t in tp], alpha=0.13, color=P['gold'])
for thr, lbl in [(2,'1st KO'), (4,'2nd KO'), (6,'Win')]:
    trn = next((t for t in tp if pt[t] >= thr), None)
    if trn:
        ax3.axvline(trn, linestyle=':', alpha=0.5)
        ax3.text(trn+0.1, thr-0.5, f'T{trn}\n{lbl}', fontsize=8)
ax3.set_xlabel('Turn'); ax3.set_ylabel('Avg Prizes Taken')
ax3.set_title('Prize Accumulation Timeline\n(when does the race start?)')
ax3.set_ylim(0, 6.5)

# ── 4: Decision type pie ──────────────────────────────────────────────
ax4 = fig.add_subplot(gs[1,0])
dec = SIM['dec_types']
tot = sum(dec.values())
dlabels = list(dec.keys()); dvals = [dec[k]/tot*100 for k in dlabels]
dcols = [P['blue'],P['teal'],P['purple'],P['red'],P['gold']][:len(dlabels)]
_, _, autos = ax4.pie(dvals, labels=dlabels, colors=dcols, autopct='%1.1f%%',
                      startangle=90, pctdistance=0.75)
for a in autos: a.set_fontsize(9)
ax4.set_title('Decision Type Distribution\n(all main-turn options, 300 games)')

# ── 5: Win reason bar ─────────────────────────────────────────────────
ax5 = fig.add_subplot(gs[1,1])
rmap = {1:'Prizes\n(6 taken)', 2:'Deck Out', 3:'No Active\n(last Pokémon KO)', 4:'Card Effect'}
rd   = SIM['reason_dist']; total_r = sum(rd.values())
rlbls = [rmap.get(k,str(k)) for k in sorted(rd.keys())]
rvals = [rd[k] for k in sorted(rd.keys())]
rcols = [P['gold'],P['red'],P['blue'],P['purple']][:len(rvals)]
bars5 = ax5.bar(rlbls, [v/total_r*100 for v in rvals], color=rcols, alpha=0.85, edgecolor='white')
for bar, v in zip(bars5, rvals):
    ax5.text(bar.get_x()+bar.get_width()/2, bar.get_height()+0.8,
             f'{v/total_r*100:.0f}%\n({v})', ha='center', fontsize=9, fontweight='bold')
ax5.set_ylabel('% of games'); ax5.set_title('Win Condition Breakdown\n(how games end)')
ax5.set_ylim(0, 110)

# ── 6: Attack frequency by turn ───────────────────────────────────────
ax6 = fig.add_subplot(gs[1,2])
at  = {int(k):v for k,v in SIM['attack_by_turn'].items()}
ta  = sorted(at.keys()); N = SIM['n_games']
rates = [at[t]/N*100 for t in ta]
ax6.bar(ta, rates, color=P['red'], alpha=0.85, edgecolor='white')
ax6.axhline(100, color='grey', linestyle=':', alpha=0.4)
ax6.set_xlabel('Turn'); ax6.set_ylabel('% of games with ≥1 attack')
ax6.set_title('Attack Frequency by Turn\n(100% from T4–T6: peak aggression)')
for t, r in zip(ta, rates):
    if r > 25:
        ax6.text(t, r+1.5, f'{r:.0f}%', ha='center', fontsize=8)

fig.suptitle(
    f'Section 7: Empirical Game Statistics — {SIM["n_games"]} Engine-Simulated Games  '
    f'({SIM["avg_turns"]} avg turns, {SIM["avg_duration_ms"]:.0f}ms/game)',
    fontsize=14, fontweight='bold'
)
plt.savefig('fig_empirical.png', dpi=150, bbox_inches='tight')
plt.show()

td2=SIM['turn_dist']; peak=max(td2,key=td2.get)
rd2=SIM['reason_dist']; tr2=sum(rd2.values())
print(f'Peak game length: Turn {peak} ({td2[peak]} games)')
print(f'No-active wins: {rd2.get(3,0)/tr2*100:.0f}%  |  Prize wins: {rd2.get(1,0)/tr2*100:.0f}%')
print(f'Energy reaches Slashing Strike threshold (~3) by turn 6 ({SIM["energy_by_turn"].get(6,"?")} avg)')
print(f'First prizes taken: turn 6-7')
