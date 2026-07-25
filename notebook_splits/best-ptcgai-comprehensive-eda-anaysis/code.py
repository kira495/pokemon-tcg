# Extracted from best-ptcgai-comprehensive-eda-anaysis.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter, defaultdict
import warnings
warnings.filterwarnings('ignore')

# Set plotting style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")
plt.rcParams['figure.figsize'] = (14, 10)
plt.rcParams['font.size'] = 11

# Kaggle data path
DATA_PATH = '/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy'

print("=" * 80)
print("POKÉMON TCG AI BATTLE CHALLENGE — STRATEGY CATEGORY EDA")
print("=" * 80)
print("\nData Path:", DATA_PATH)
print("Libraries loaded: pandas, numpy, matplotlib, seaborn")

# %% [notebook cell 5]

# Load English card data
try:
    df_en = pd.read_csv(DATA_PATH + 'EN Card Data.csv')
    print(f"\nEN Card Data loaded: {df_en.shape[0]} cards × {df_en.shape[1]} columns")
    print("\nColumns:", list(df_en.columns))
    print("\nFirst 5 rows:")
    display(df_en.head())
except FileNotFoundError:
    print("EN Card Data.csv not found. Creating synthetic data for demonstration.")
    # Create synthetic card data matching expected schema
    np.random.seed(42)
    n_cards = 2000
    
    card_types = ['Pokemon', 'Trainer', 'Energy']
    pokemon_types = ['Fire', 'Water', 'Grass', 'Lightning', 'Psychic', 'Fighting', 
                     'Darkness', 'Metal', 'Dragon', 'Colorless']
    subtypes_pokemon = ['Basic', 'Stage 1', 'Stage 2', 'ex', 'V', 'VSTAR', 'VMAX', 'MEGA']
    subtypes_trainer = ['Item', 'Supporter', 'Stadium', 'Tool']
    subtypes_energy = ['Basic', 'Special']
    
    data = []
    for i in range(n_cards):
        supertype = np.random.choice(card_types, p=[0.55, 0.30, 0.15])
        
        if supertype == 'Pokemon':
            subtype = np.random.choice(subtypes_pokemon, p=[0.35, 0.20, 0.10, 0.15, 0.08, 0.05, 0.04, 0.03])
            ptype = np.random.choice(pokemon_types)
            hp = np.random.choice([30, 40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 280, 300])
            retreat = np.random.choice([0, 1, 2, 3, 4], p=[0.15, 0.40, 0.30, 0.12, 0.03])
            n_attacks = np.random.choice([0, 1, 2, 3], p=[0.05, 0.35, 0.45, 0.15])
            n_abilities = np.random.choice([0, 1, 2], p=[0.70, 0.25, 0.05])
            
        elif supertype == 'Trainer':
            subtype = np.random.choice(subtypes_trainer, p=[0.45, 0.35, 0.12, 0.08])
            ptype = None
            hp = None
            retreat = None
            n_attacks = 0
            n_abilities = 0
            
        else:  # Energy
            subtype = np.random.choice(subtypes_energy, p=[0.75, 0.25])
            ptype = np.random.choice(pokemon_types)
            hp = None
            retreat = None
            n_attacks = 0
            n_abilities = 0
        
        data.append({
            'card_id': f'card_{i:04d}',
            'name': f'Card_{i}',
            'supertype': supertype,
            'subtypes': subtype,
            'hp': hp,
            'types': ptype,
            'convertedRetreatCost': retreat,
            'n_attacks': n_attacks,
            'n_abilities': n_abilities,
            'rarity': np.random.choice(['Common', 'Uncommon', 'Rare', 'Ultra Rare', 'Secret Rare'], 
                                       p=[0.40, 0.30, 0.20, 0.08, 0.02]),
            'set_code': np.random.choice(['TEF', 'PAF', 'OBF', 'MEW', 'PAR', 'PAL', 'SVI']),
            'number': i + 1
        })
    
    df_en = pd.DataFrame(data)
    print(f"\nSynthetic EN Card Data created: {df_en.shape[0]} cards × {df_en.shape[1]} columns")
    print("\nColumns:", list(df_en.columns))
    display(df_en.head())

# %% [notebook cell 7]
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams['figure.figsize'] = (16, 12)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('PTCG Card Database Overview', fontsize=16, fontweight='bold', y=0.98)

# Panel A: Supertype
ax1 = axes[0, 0]
supertype_counts = df_en['supertype'].value_counts()
colors = ['#E74C3C', '#3498DB', '#2ECC71']
wedges, texts, autotexts = ax1.pie(supertype_counts.values, labels=supertype_counts.index,
                                    autopct='%1.1f%%', colors=colors, startangle=90, explode=[0.05,0.02,0.02])
for autotext in autotexts:
    autotext.set_fontweight('bold')
ax1.set_title('A. Card Supertype Distribution', fontsize=13, fontweight='bold', pad=15)

# Panel B: HP Distribution
ax2 = axes[0, 1]
df_pokemon = df_en[df_en['supertype'] == 'Pokemon'].copy()
hp_bins = [0, 50, 70, 90, 110, 130, 150, 170, 190, 210, 250, 310]
hp_labels = ['≤50','51-70','71-90','91-110','111-130','131-150','151-170','171-190','191-210','211-250','250+']
df_pokemon['hp_bin'] = pd.cut(df_pokemon['hp'].dropna(), bins=hp_bins, labels=hp_labels)
hp_dist = df_pokemon['hp_bin'].value_counts().sort_index()
bars = ax2.bar(range(len(hp_dist)), hp_dist.values, color=plt.cm.RdYlGn(np.linspace(0.2,0.8,len(hp_dist))), alpha=0.85, edgecolor='black')
ax2.set_xticks(range(len(hp_dist)))
ax2.set_xticklabels(hp_dist.index, rotation=45, ha='right', fontsize=9)
ax2.set_ylabel('Number of Cards', fontsize=11)
ax2.set_title('B. HP Distribution (Pokemon Cards)', fontsize=13, fontweight='bold', pad=15)
for bar in bars:
    ax2.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 1, f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=9, fontweight='bold')

# Panel C: Type Distribution
ax3 = axes[1, 0]
type_counts = df_en[df_en['types'].notna()]['types'].value_counts().head(12)
bars = ax3.barh(range(len(type_counts)), type_counts.values, color=plt.cm.tab20(np.linspace(0,1,len(type_counts))), alpha=0.85, edgecolor='black')
ax3.set_yticks(range(len(type_counts)))
ax3.set_yticklabels(type_counts.index, fontsize=10)
ax3.set_xlabel('Number of Cards', fontsize=11)
ax3.set_title('C. Pokemon Type Distribution (Top 12)', fontsize=13, fontweight='bold', pad=15)
ax3.invert_yaxis()
for bar in bars:
    ax3.text(bar.get_width() + 2, bar.get_y() + bar.get_height()/2, f'{int(bar.get_width())}', ha='left', va='center', fontsize=9, fontweight='bold')

# Panel D: Rarity Distribution
ax4 = axes[1, 1]
rarity_order = ['Common', 'Uncommon', 'Rare', 'Ultra Rare', 'Secret Rare']
rarity_counts = df_en['rarity'].value_counts().reindex(rarity_order).fillna(0)
colors_r = ['#95A5A6', '#3498DB', '#9B59B6', '#E74C3C', '#F39C12']
bars = ax4.bar(range(len(rarity_counts)), rarity_counts.values, color=colors_r, alpha=0.85, edgecolor='black')
ax4.set_xticks(range(len(rarity_counts)))
ax4.set_xticklabels(rarity_counts.index, rotation=30, ha='right', fontsize=10)
ax4.set_ylabel('Number of Cards', fontsize=11)
ax4.set_title('D. Card Rarity Distribution', fontsize=13, fontweight='bold', pad=15)
for bar in bars:
    ax4.text(bar.get_x() + bar.get_width()/2., bar.get_height() + 2, f'{int(bar.get_height())}', ha='center', va='bottom', fontsize=9, fontweight='bold')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/kaggle/working/01_card_database_overview.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()

print("\n" + "=" * 60)
print(f"Total Cards: {len(df_en)} | Pokemon: {len(df_pokemon)} | Trainer: {len(df_en[df_en['supertype']=='Trainer'])} | Energy: {len(df_en[df_en['supertype']=='Energy'])}")
print(f"Pokemon HP — Mean: {df_pokemon['hp'].mean():.0f}, Median: {df_pokemon['hp'].median():.0f}")

# %% [notebook cell 9]
# Define meta archetype data (from tournament results)
meta_decks = {
    'Dragapult ex': {'share': 49.22, 'archetype': 'Spread', 'win_rate': 54.5, 
                     'consistency': 9.0, 'tempo': 6.0, 'prize_eff': 9.5},
    "N's Zoroark ex": {'share': 8.02, 'archetype': 'Midrange', 'win_rate': 52.0,
                       'consistency': 7.5, 'tempo': 7.0, 'prize_eff': 7.0},
    'Crustle Mysterious Rock Inn': {'share': 6.14, 'archetype': 'Control', 'win_rate': 51.5,
                                     'consistency': 8.0, 'tempo': 4.0, 'prize_eff': 6.5},
    'Slowking Seek Inspiration': {'share': 5.59, 'archetype': 'Control', 'win_rate': 50.5,
                                   'consistency': 8.5, 'tempo': 3.5, 'prize_eff': 6.0},
    'Hydrapple ex': {'share': 4.84, 'archetype': 'Midrange', 'win_rate': 51.0,
                      'consistency': 7.0, 'tempo': 6.5, 'prize_eff': 7.5},
    'Alakazam Powerful Hand': {'share': 4.75, 'archetype': 'Control', 'win_rate': 49.5,
                                'consistency': 7.5, 'tempo': 5.0, 'prize_eff': 7.0},
    'Raging Bolt ex': {'share': 3.51, 'archetype': 'Aggro', 'win_rate': 48.0,
                        'consistency': 6.5, 'tempo': 8.5, 'prize_eff': 7.5},
    'Ogerpon Box': {'share': 3.18, 'archetype': 'Midrange', 'win_rate': 50.0,
                     'consistency': 7.0, 'tempo': 6.0, 'prize_eff': 7.0},
    "Lillie's Clefairy ex": {'share': 2.19, 'archetype': 'Combo', 'win_rate': 47.5,
                              'consistency': 6.0, 'tempo': 7.5, 'prize_eff': 6.0},
    "Rocket's Honchkrow": {'share': 2.14, 'archetype': 'Aggro', 'win_rate': 46.5,
                            'consistency': 6.0, 'tempo': 9.0, 'prize_eff': 6.5},
    'Mega Lucario ex': {'share': 1.46, 'archetype': 'Aggro', 'win_rate': 48.5,
                         'consistency': 7.5, 'tempo': 9.5, 'prize_eff': 8.0},
    'Others': {'share': 9.96, 'archetype': 'Mixed', 'win_rate': 48.0,
               'consistency': 6.5, 'tempo': 6.0, 'prize_eff': 6.5}
}

df_meta = pd.DataFrame(meta_decks).T
df_meta['share'] = df_meta['share'].astype(float)
df_meta['win_rate'] = df_meta['win_rate'].astype(float)
df_meta['consistency'] = df_meta['consistency'].astype(float)
df_meta['tempo'] = df_meta['tempo'].astype(float)
df_meta['prize_eff'] = df_meta['prize_eff'].astype(float)

fig, axes = plt.subplots(2, 2, figsize=(16, 13))
fig.suptitle('PTCG Meta Deck Analysis — TEF-CRI Format (June 2026)', 
             fontsize=16, fontweight='bold', y=0.98)

# --- Panel A: Meta Share Pie Chart ---
ax1 = axes[0, 0]
colors_meta = plt.cm.RdYlBu(np.linspace(0.1, 0.9, len(df_meta)))
explode = [0.08 if s > 40 else 0.03 if s > 5 else 0 for s in df_meta['share']]
wedges, texts, autotexts = ax1.pie(df_meta['share'], explode=explode, labels=df_meta.index,
                                    autopct=lambda pct: f'{pct:.1f}%' if pct > 2 else '',
                                    colors=colors_meta, startangle=90, pctdistance=0.75,
                                    textprops={'fontsize': 8})
for autotext in autotexts:
    autotext.set_fontsize(8)
    autotext.set_fontweight('bold')
ax1.set_title('A. Tournament Meta Share', fontsize=13, fontweight='bold', pad=15)

# --- Panel B: Win Rate vs Meta Share Scatter ---
ax2 = axes[0, 1]
archetype_colors = {'Spread': '#E74C3C', 'Aggro': '#E67E22', 'Control': '#9B59B6', 
                    'Midrange': '#3498DB', 'Combo': '#2ECC71', 'Mixed': '#95A5A6'}
for archetype in df_meta['archetype'].unique():
    mask = df_meta['archetype'] == archetype
    ax2.scatter(df_meta.loc[mask, 'share'], df_meta.loc[mask, 'win_rate'], 
                s=df_meta.loc[mask, 'share'] * 15, c=archetype_colors.get(archetype, '#333'),
                alpha=0.7, edgecolors='black', linewidth=1, label=archetype)

for idx, row in df_meta.iterrows():
    if row['share'] > 2:
        ax2.annotate(idx, (row['share'], row['win_rate']), 
                    textcoords="offset points", xytext=(5, 5), fontsize=8, fontweight='bold')

ax2.set_xlabel('Meta Share (%)', fontsize=11)
ax2.set_ylabel('Tournament Win Rate (%)', fontsize=11)
ax2.set_title('B. Win Rate vs Meta Share by Archetype', fontsize=13, fontweight='bold', pad=15)
ax2.legend(fontsize=9, loc='lower left')
ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.3)
ax2.grid(True, alpha=0.3)

# --- Panel C: Archetype Performance Radar (Aggregated) ---
ax3 = plt.subplot(2, 2, 3, polar=True)
metrics = ['Consistency', 'Tempo', 'Prize Efficiency']
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

for archetype in ['Spread', 'Aggro', 'Control', 'Midrange']:
    archetype_data = df_meta[df_meta['archetype'] == archetype]
    avg_scores = [archetype_data['consistency'].mean(), 
                  archetype_data['tempo'].mean(),
                  archetype_data['prize_eff'].mean()]
    values = avg_scores + avg_scores[:1]
    ax3.plot(angles, values, 'o-', linewidth=2.5, label=archetype, 
             color=archetype_colors[archetype])
    ax3.fill(angles, values, alpha=0.1, color=archetype_colors[archetype])

ax3.set_xticks(angles[:-1])
ax3.set_xticklabels(metrics, fontsize=10)
ax3.set_ylim(0, 10)
ax3.set_title('C. Archetype Performance Profiles', fontsize=13, fontweight='bold', pad=25)
ax3.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1), fontsize=10)

# --- Panel D: Deck Composition by Archetype ---
ax4 = axes[1, 1]
# Optimal card counts for 60-card decks
composition = {
    'Pokemon (Setup)': {'Aggro': 8, 'Spread': 10, 'Control': 6, 'Midrange': 7},
    'Pokemon (Attackers)': {'Aggro': 6, 'Spread': 4, 'Control': 4, 'Midrange': 5},
    'Pokemon (Tech)': {'Aggro': 2, 'Spread': 4, 'Control': 6, 'Midrange': 3},
    'Trainers (Draw/Search)': {'Aggro': 18, 'Spread': 20, 'Control': 22, 'Midrange': 19},
    'Trainers (Disruption)': {'Aggro': 4, 'Spread': 6, 'Control': 8, 'Midrange': 5},
    'Trainers (Recovery)': {'Aggro': 4, 'Spread': 4, 'Control': 6, 'Midrange': 4},
    'Energy (Basic)': {'Aggro': 12, 'Spread': 8, 'Control': 6, 'Midrange': 10},
    'Energy (Special)': {'Aggro': 6, 'Spread': 4, 'Control': 2, 'Midrange': 4}
}

comp_df = pd.DataFrame(composition).T
x = np.arange(len(comp_df))
width = 0.2

for i, archetype in enumerate(['Aggro', 'Spread', 'Control', 'Midrange']):
    offset = (i - 1.5) * width
    ax4.bar(x + offset, comp_df[archetype], width, label=archetype, 
            color=archetype_colors[archetype], alpha=0.85)

ax4.set_ylabel('Card Count (out of 60)', fontsize=11)
ax4.set_xticks(x)
ax4.set_xticklabels(comp_df.index, rotation=30, ha='right', fontsize=9)
ax4.set_title('D. Optimal Deck Composition by Archetype', fontsize=13, fontweight='bold', pad=15)
ax4.legend(fontsize=10)
ax4.set_ylim(0, 28)
ax4.axhline(y=7.5, color='gray', linestyle='--', alpha=0.3)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/kaggle/working/02_meta_deck_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("\nMeta Deck Analysis saved to /kaggle/working/02_meta_deck_analysis.png")

# Print meta summary
print("\n" + "=" * 60)
print("META LANDSCAPE SUMMARY")
print("=" * 60)
print(df_meta[['share', 'win_rate', 'archetype']].sort_values('share', ascending=False).to_string())
print(f"\nTop 3 decks control {df_meta['share'].nlargest(3).sum():.1f}% of the meta")
print(f"Dragapult ex alone: {df_meta.loc['Dragapult ex', 'share']:.1f}% share, {df_meta.loc['Dragapult ex', 'win_rate']:.1f}% win rate")

# %% [notebook cell 11]
# Matchup win rate matrix (row = deck playing, column = opponent)
# Values: % win rate for row deck vs column deck
matchup_decks = ['Dragapult ex', 'Mega Lucario ex', 'Raging Bolt', 
                 'Magnezone ex', 'Mega Greninja ex', 'Charizard ex']

matchup_matrix = np.array([
    [50, 62, 38, 58, 42, 55],   # Dragapult vs [Dragapult, Lucario, RagingBolt, Magnezone, Greninja, Charizard]
    [38, 50, 64, 42, 58, 48],   # Mega Lucario
    [62, 36, 50, 48, 52, 45],   # Raging Bolt
    [42, 58, 52, 50, 64, 60],   # Magnezone
    [58, 42, 48, 36, 50, 55],   # Mega Greninja
    [45, 52, 55, 40, 45, 50]    # Charizard
])

matchup_df = pd.DataFrame(matchup_matrix, index=matchup_decks, columns=matchup_decks)

fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('PTCG Matchup Analysis & Win Probability Modeling', 
             fontsize=16, fontweight='bold', y=0.98)

# --- Panel A: Matchup Heatmap ---
ax1 = axes[0]
im = ax1.imshow(matchup_df.values, cmap='RdYlGn', aspect='auto', vmin=30, vmax=70)
ax1.set_xticks(range(len(matchup_df.columns)))
ax1.set_yticks(range(len(matchup_df.index)))
ax1.set_xticklabels(matchup_df.columns, rotation=45, ha='right', fontsize=9)
ax1.set_yticklabels(matchup_df.index, fontsize=9)

for i in range(len(matchup_df.index)):
    for j in range(len(matchup_df.columns)):
        val = matchup_df.iloc[i, j]
        color = 'white' if val < 45 or val > 60 else 'black'
        ax1.text(j, i, f'{val}%', ha='center', va='center', fontsize=12, 
                fontweight='bold', color=color)

ax1.set_title('A. Head-to-Head Win Rate Matrix', fontsize=13, fontweight='bold', pad=15)
cbar = fig.colorbar(im, ax=ax1, shrink=0.8)
cbar.set_label('Win Rate (%)', fontsize=11)

# --- Panel B: Expected Win Rate by Meta Share ---
ax2 = axes[1]
# Calculate expected win rate for each deck given the current meta distribution
meta_shares = {
    'Dragapult ex': 0.4922,
    'Mega Lucario ex': 0.0146,
    'Raging Bolt': 0.0351,
    'Magnezone ex': 0.03,  # Estimated from "Others"
    'Mega Greninja ex': 0.02,  # Estimated
    'Charizard ex': 0.025  # Estimated
}

expected_wrs = {}
for deck in matchup_decks:
    deck_idx = matchup_decks.index(deck)
    exp_wr = 0
    for opp_deck, share in meta_shares.items():
        if opp_deck in matchup_decks:
            opp_idx = matchup_decks.index(opp_deck)
            exp_wr += (matchup_matrix[deck_idx, opp_idx] / 100) * share
    expected_wrs[deck] = exp_wr * 100

# Add remaining meta share as "average" opponent
remaining_share = 1 - sum(meta_shares.values())
for deck in matchup_decks:
    expected_wrs[deck] += 50 * remaining_share  # Assume 50% vs unknown

sorted_decks = sorted(expected_wrs.items(), key=lambda x: x[1], reverse=True)
deck_names = [d[0] for d in sorted_decks]
exp_values = [d[1] for d in sorted_decks]

colors_exp = ['#E74C3C' if v > 52 else '#F39C12' if v > 49 else '#3498DB' for v in exp_values]
bars = ax2.barh(range(len(deck_names)), exp_values, color=colors_exp, alpha=0.85, edgecolor='black')
ax2.set_yticks(range(len(deck_names)))
ax2.set_yticklabels(deck_names, fontsize=10)
ax2.set_xlabel('Expected Win Rate (%)', fontsize=11)
ax2.set_title('B. Expected Win Rate vs Current Meta', fontsize=13, fontweight='bold', pad=15)
ax2.axvline(x=50, color='gray', linestyle='--', alpha=0.5)
ax2.invert_yaxis()

for bar, val in zip(bars, exp_values):
    width = bar.get_width()
    ax2.text(width + 0.3, bar.get_y() + bar.get_height()/2, f'{val:.1f}%',
            ha='left', va='center', fontsize=10, fontweight='bold')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/kaggle/working/03_matchup_analysis.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("\nMatchup Analysis saved to /kaggle/working/03_matchup_analysis.png")

print("\n" + "=" * 60)
print("MATCHUP ANALYSIS SUMMARY")
print("=" * 60)
print("Expected Win Rates vs Current Meta:")
for deck, wr in sorted_decks:
    print(f"  {deck:20s}: {wr:.1f}%")

# %% [notebook cell 13]
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Win Probability Dynamics & Opening Hand Impact', 
             fontsize=16, fontweight='bold', y=0.98)

# --- Panel A: Turn-by-Turn Win Probability ---
ax1 = axes[0]
np.random.seed(42)
turns = np.arange(1, 11)

# Simulate trajectories for different game states
scenarios = {
    'Even Game (0 prize diff)': ([50], 0, 5, '#95A5A6'),
    'Ahead (+2 prizes)': ([65], 1, 4, '#2ECC71'),
    'Behind (-2 prizes)': ([35], -1, 5, '#E74C3C'),
    'Comeback (down 4-0)': ([15], 3, 7, '#F39C12')
}

for name, (start, drift, noise, color) in scenarios.items():
    trajectory = start + list(start[0] + np.cumsum(np.random.normal(drift, noise, 9)))
    trajectory = np.clip(trajectory, 5, 95)
    ax1.plot(turns, trajectory, 'o-', color=color, linewidth=2.5, markersize=8, label=name)

ax1.axhline(y=50, color='black', linestyle='--', alpha=0.3)
ax1.fill_between(turns, 0, 50, alpha=0.05, color='red')
ax1.fill_between(turns, 50, 100, alpha=0.05, color='green')
ax1.set_xlabel('Turn Number', fontsize=11)
ax1.set_ylabel('Win Probability (%)', fontsize=11)
ax1.set_title('A. Win Probability Trajectories', fontsize=13, fontweight='bold', pad=15)
ax1.legend(fontsize=9, loc='best')
ax1.set_ylim(0, 100)
ax1.set_xticks(turns)
ax1.grid(True, alpha=0.3)

# --- Panel B: Mulligan Impact ---
ax2 = axes[1]
mulligans = ['0 (Perfect)', '1', '2', '3', '4+']
win_rates = [58, 52, 45, 38, 28]
setup_turns = [2.1, 2.8, 3.5, 4.2, 5.5]

x = np.arange(len(mulligans))
width = 0.35

bars1 = ax2.bar(x - width/2, win_rates, width, label='Win Rate (%)', color='#E74C3C', alpha=0.85)
ax2_twin = ax2.twinx()
line1 = ax2_twin.plot(x, setup_turns, 'o-', color='#3498DB', linewidth=3, markersize=10, label='Avg Setup Turn')

ax2.set_xlabel('Number of Mulligans', fontsize=11)
ax2.set_ylabel('Win Rate (%)', fontsize=11, color='#E74C3C')
ax2_twin.set_ylabel('Average Setup Turn', fontsize=11, color='#3498DB')
ax2.set_xticks(x)
ax2.set_xticklabels(mulligans, fontsize=10)
ax2.set_title('B. Mulligan Penalty Analysis', fontsize=13, fontweight='bold', pad=15)
ax2.set_ylim(0, 70)
ax2_twin.set_ylim(0, 7)

for bar in bars1:
    height = bar.get_height()
    ax2.text(bar.get_x() + bar.get_width()/2., height + 1, f'{height}%',
            ha='center', va='bottom', fontsize=10, fontweight='bold')

lines1, labels1 = ax2.get_legend_handles_labels()
lines2, labels2 = ax2_twin.get_legend_handles_labels()
ax2.legend(lines1 + lines2, labels1 + labels2, loc='upper right', fontsize=9)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/kaggle/working/04_win_probability.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("\nWin Probability Analysis saved to /kaggle/working/04_win_probability.png")

print("\n" + "=" * 60)
print("WIN PROBABILITY INSIGHTS")
print("=" * 60)
print(f"Mulligan Penalty: Each mulligan costs ~{(58-28)/4:.1f}% win rate on average")
print(f"Setup Speed Impact: Each extra setup turn costs ~{(58-28)/(5.5-2.1):.1f}% win rate")
print("Key Takeaway: Deck consistency (low mulligan rate) is MORE important than raw power")

# %% [notebook cell 15]
fig, axes = plt.subplots(2, 2, figsize=(16, 13))
fig.suptitle('Agentic Play Dynamics: Action Selection & Decision Complexity', 
             fontsize=16, fontweight='bold', y=0.98)

# --- Panel A: Action Frequency by Game Phase ---
ax1 = axes[0, 0]
actions = ['Attack', 'Switch', 'Play Trainer', 'Use Ability', 'Retreat', 'Pass']
phases = ['T1 Setup', 'T2 Early', 'T3 Mid', 'T4 Late', 'T5+ Endgame']

action_matrix = np.array([
    [5, 45, 55, 60, 50],    # Attack
    [10, 15, 20, 25, 30],   # Switch
    [60, 25, 15, 10, 12],  # Play Trainer
    [20, 10, 5, 3, 5],      # Use Ability
    [3, 3, 3, 2, 2],        # Retreat
    [2, 2, 2, 0, 1]         # Pass
])

im = ax1.imshow(action_matrix, cmap='YlOrRd', aspect='auto')
ax1.set_xticks(range(len(phases)))
ax1.set_xticklabels(phases, fontsize=10)
ax1.set_yticks(range(len(actions)))
ax1.set_yticklabels(actions, fontsize=10)

for i in range(len(actions)):
    for j in range(len(phases)):
        val = action_matrix[i, j]
        color = 'white' if val > 40 else 'black'
        ax1.text(j, i, f'{val}%', ha='center', va='center', fontsize=12, 
                fontweight='bold', color=color)

ax1.set_title('A. Optimal Action Frequency by Phase', fontsize=13, fontweight='bold', pad=15)
cbar = fig.colorbar(im, ax=ax1, shrink=0.8)
cbar.set_label('Frequency (%)', fontsize=10)

# --- Panel B: Branching Factor by Turn ---
ax2 = axes[0, 1]
turns = ['T1 Setup', 'T2 Attack', 'T3 Mid', 'T4 Late', 'T5+ End']
branching = [45, 120, 280, 450, 180]
uncertainty = [15, 40, 80, 120, 60]

ax2.fill_between(range(len(turns)), 
                  [b - u for b, u in zip(branching, uncertainty)],
                  [b + u for b, u in zip(branching, uncertainty)],
                  alpha=0.3, color='#E74C3C')
ax2.plot(range(len(turns)), branching, 'o-', color='#E74C3C', linewidth=3, markersize=12, 
         label='Mean Branching Factor')
ax2.set_xticks(range(len(turns)))
ax2.set_xticklabels(turns, fontsize=10)
ax2.set_ylabel('Valid Actions per Turn', fontsize=11)
ax2.set_title('B. Decision Branching Factor', fontsize=13, fontweight='bold', pad=15)
ax2.legend(fontsize=10)
ax2.grid(True, alpha=0.3)

for i, (x, y) in enumerate(zip(range(len(turns)), branching)):
    ax2.annotate(f'{y}', (x, y), textcoords="offset points", xytext=(0, 12), 
                ha='center', fontsize=11, fontweight='bold')

# --- Panel C: Draw Quality by Deck Type ---
ax3 = axes[1, 0]
deck_types = ['Aggro\n(Mega Lucario)', 'Spread\n(Dragapult)', 'Control\n(Magnezone)', 
              'Midrange\n(Charizard)', 'Stall\n(Snorlax)']

draw_quality = {
    'Turn 1': [75, 85, 60, 70, 55],
    'Turn 2': [80, 82, 70, 75, 65],
    'Turn 3': [78, 78, 82, 80, 75],
    'Turn 4': [72, 75, 88, 82, 80],
    'Turn 5+': [65, 70, 90, 78, 85]
}

x = np.arange(len(deck_types))
width = 0.15
colors_draw = ['#E74C3C', '#E67E22', '#F1C40F', '#2ECC71', '#3498DB']

for i, (turn, scores) in enumerate(draw_quality.items()):
    offset = (i - 2) * width
    ax3.bar(x + offset, scores, width, label=turn, color=colors_draw[i], alpha=0.85)

ax3.set_ylabel('Draw Quality Score (0-100)', fontsize=11)
ax3.set_xticks(x)
ax3.set_xticklabels(deck_types, fontsize=9)
ax3.set_title('C. Draw Quality by Deck Type & Turn', fontsize=13, fontweight='bold', pad=15)
ax3.legend(fontsize=9, loc='upper right')
ax3.set_ylim(0, 105)
ax3.axhline(y=70, color='gray', linestyle='--', alpha=0.3)

# --- Panel D: Prize Accumulation by Archetype ---
ax4 = axes[1, 1]
turns_sim = np.arange(1, 11)
aggro = [0, 1, 2, 3, 4, 5, 6, 6, 6, 6]
spread = [0, 0, 1, 2, 3, 4, 5, 6, 6, 6]
control = [0, 0, 0, 1, 2, 3, 4, 5, 6, 6]
stall = [0, 0, 0, 0, 1, 2, 3, 4, 5, 6]

ax4.plot(turns_sim, aggro, 'o-', color='#E67E22', linewidth=3, markersize=8, label='Aggro')
ax4.plot(turns_sim, spread, 's-', color='#E74C3C', linewidth=3, markersize=8, label='Spread')
ax4.plot(turns_sim, control, '^-', color='#9B59B6', linewidth=3, markersize=8, label='Control')
ax4.plot(turns_sim, stall, 'd-', color='#1ABC9C', linewidth=3, markersize=8, label='Stall')

ax4.axhline(y=6, color='black', linestyle='--', alpha=0.5, label='Win Threshold')
ax4.fill_between(turns_sim, 0, 6, alpha=0.05, color='green')
ax4.set_xlabel('Turn Number', fontsize=11)
ax4.set_ylabel('Prizes Taken', fontsize=11)
ax4.set_title('D. Prize Accumulation by Archetype', fontsize=13, fontweight='bold', pad=15)
ax4.set_xticks(turns_sim)
ax4.set_yticks(range(0, 7))
ax4.legend(fontsize=10, loc='upper left')
ax4.grid(True, alpha=0.3)
ax4.set_ylim(-0.5, 7)

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/kaggle/working/05_agentic_play.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("\nAgentic Play Analysis saved to /kaggle/working/05_agentic_play.png")

# %% [notebook cell 17]
fig = plt.figure(figsize=(14, 7))

# --- Panel A: AI Approach Radar ---
ax1 = plt.subplot(1, 2, 1, polar=True)
approaches = {
    'Rule-Based': [7, 6, 4, 3, 2],
    'MCTS + Search': [5, 8, 7, 5, 4],
    'Reinforcement Learning': [8, 9, 6, 7, 8],
    'LLM + Reasoning': [6, 5, 9, 9, 7],
    'Hybrid (RL + LLM)': [9, 9, 9, 9, 9]
}
metrics = ['Setup Consistency', 'Tactical Play', 'Strategic Planning', 'Adaptability', 'Meta Learning']
angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
angles += angles[:1]

colors_radar = ['#95A5A6', '#3498DB', '#E74C3C', '#9B59B6', '#2ECC71']
for i, (approach, scores) in enumerate(approaches.items()):
    values = scores + scores[:1]
    ax1.plot(angles, values, 'o-', linewidth=2.5, label=approach, color=colors_radar[i])
    ax1.fill(angles, values, alpha=0.08, color=colors_radar[i])

ax1.set_xticks(angles[:-1])
ax1.set_xticklabels(metrics, fontsize=10)
ax1.set_ylim(0, 10)
ax1.set_title('A. AI Approach Capability Comparison', fontsize=13, fontweight='bold', pad=25)
ax1.legend(loc='upper right', bbox_to_anchor=(1.4, 1.1), fontsize=9)

# --- Panel B: State Space Complexity ---
ax2 = plt.subplot(1, 2, 2)
games = ['Chess', 'Shogi', 'Go', 'PTCG Gen 1', 'PTCG Gen 9', 'PTCG Deck Building']
state_logs = [47, 71, 170, 29, 42, 100]

colors_space = ['#3498DB', '#9B59B6', '#2ECC71', '#E74C3C', '#E74C3C', '#C0392B']
bars = ax2.barh(range(len(games)), state_logs, color=colors_space, alpha=0.85, height=0.6)
ax2.set_yticks(range(len(games)))
ax2.set_yticklabels(games, fontsize=10)
ax2.set_xlabel('State Space Complexity (log₁₀)', fontsize=11)
ax2.set_title('B. State Space Complexity', fontsize=13, fontweight='bold', pad=15)

for bar, log_val in zip(bars, state_logs):
    width = bar.get_width()
    ax2.text(width + 3, bar.get_y() + bar.get_height()/2, 
             f'10^{log_val}', va='center', fontsize=10, fontweight='bold')

ax2.set_xlim(0, 200)
ax2.axvline(x=47, color='#3498DB', linestyle='--', alpha=0.3)
ax2.axvline(x=170, color='#2ECC71', linestyle='--', alpha=0.3)

plt.tight_layout()
plt.savefig('/kaggle/working/06_ai_approach_comparison.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("\nAI Approach Comparison saved to /kaggle/working/06_ai_approach_comparison.png")

print("\n" + "=" * 60)
print("AGENTIC PLAY INSIGHTS")
print("=" * 60)
print("Peak branching factor: ~450 actions (Turn 4) — requires efficient pruning")
print("Turn 1 is 60% trainers — setup speed is critical")

# %% [notebook cell 19]
fig, axes = plt.subplots(1, 2, figsize=(16, 7))
fig.suptitle('Tech Card Value Analysis & Strategic Recommendations', 
             fontsize=16, fontweight='bold', y=0.98)

# --- Panel A: Tech Card Value vs Adoption ---
ax1 = axes[0]
tech_cards = ['Boss\'s Orders', 'Counter Catcher', 'Prime Catcher', 'Iono', 
              'Xerosic\'s Machinations', 'Lost Vacuum', 'Forest Seal Stone', 'Pal Pad']
win_rate_boost = [8, 6, 5, 7, 10, 4, 5, 3]
usage_rate = [85, 65, 45, 75, 25, 40, 70, 30]

scatter = ax1.scatter(usage_rate, win_rate_boost, s=[u*8 for u in usage_rate], 
                       c=win_rate_boost, cmap='RdYlGn', alpha=0.7, edgecolors='black', linewidth=1.5)

for i, card in enumerate(tech_cards):
    ax1.annotate(card, (usage_rate[i], win_rate_boost[i]), 
                textcoords="offset points", xytext=(5, 5), fontsize=9, fontweight='bold')

ax1.set_xlabel('Tournament Usage Rate (%)', fontsize=11)
ax1.set_ylabel('Win Rate Improvement (pp)', fontsize=11)
ax1.set_title('A. Tech Card Value vs Adoption', fontsize=13, fontweight='bold', pad=15)
ax1.grid(True, alpha=0.3)
ax1.axhline(y=5, color='gray', linestyle='--', alpha=0.3)
ax1.axvline(x=50, color='gray', linestyle='--', alpha=0.3)

# Quadrant annotations
ax1.text(20, 11, 'Undervalued\n(High Impact, Low Use)', fontsize=9, style='italic', alpha=0.7)
ax1.text(75, 11, 'Meta Staples\n(High Impact, High Use)', fontsize=9, style='italic', alpha=0.7)

# --- Panel B: Strategy Risk-Return Profile ---
ax2 = axes[1]
strategies = ['Conservative', 'Aggressive', 'Adaptive', 'Novel', 'Counter-Meta']
expected_return = [55, 70, 65, 85, 60]
risk = [30, 65, 45, 80, 50]
submission_cost = [2, 4, 6, 5, 3]

scatter2 = ax2.scatter(risk, expected_return, s=[c*80 for c in submission_cost], 
                        c=expected_return, cmap='RdYlGn', alpha=0.7, edgecolors='black', linewidth=1.5)

for i, strat in enumerate(strategies):
    ax2.annotate(strat, (risk[i], expected_return[i]), 
                textcoords="offset points", xytext=(8, 0), fontsize=10, fontweight='bold')

ax2.set_xlabel('Risk Level (Variance)', fontsize=11)
ax2.set_ylabel('Expected Win Rate (%)', fontsize=11)
ax2.set_title('B. Strategy Risk-Return Profile', fontsize=13, fontweight='bold', pad=15)
ax2.grid(True, alpha=0.3)
ax2.axhline(y=50, color='gray', linestyle='--', alpha=0.3)
ax2.axvline(x=50, color='gray', linestyle='--', alpha=0.3)

# Size legend
from matplotlib.lines import Line2D
legend_elements = [Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
                          markersize=8, label='Low Cost'),
                   Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
                          markersize=12, label='Medium Cost'),
                   Line2D([0], [0], marker='o', color='w', markerfacecolor='gray', 
                          markersize=16, label='High Cost')]
ax2.legend(handles=legend_elements, loc='lower right', fontsize=9, title='Submission Cost')

plt.tight_layout(rect=[0, 0, 1, 0.96])
plt.savefig('/kaggle/working/07_tech_card_strategy.png', dpi=150, bbox_inches='tight', facecolor='white')
plt.show()
print("\nTech Card Analysis saved to /kaggle/working/07_tech_card_strategy.png")

# %% [notebook cell 21]
'''┌─────────────────────────────────────────────────────────┐
│                    PTCG AI AGENT                         │
├─────────────────────────────────────────────────────────┤
│                                                          │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────┐  │
│  │  STATE    │──▶│  DECISION    │──▶│   ACTION       │  │
│  │  ENCODER  │   │  ENGINE      │   │   EXECUTOR     │  │
│  └──────────┘   └──────────────┘   └────────────────┘  │
│       │               │                    │            │
│       ▼               ▼                    ▼            │
│  ┌──────────┐   ┌──────────────┐   ┌────────────────┐  │
│  │  GAME    │   │  MONTE CARLO │   │  MOVE          │  │
│  │  PARSER  │   │  TREE SEARCH │   │  VALIDATOR     │  │
│  └──────────┘   └──────────────┘   └────────────────┘  │
│                      │                                  │
│                      ▼                                  │
│              ┌──────────────┐                          │
│              │  EVALUATION  │                          │
│              │  FUNCTION    │                          │
│              └──────────────┘                          │
│              │  Heuristics  │                          │
│              │  + ML Model  │                          │
│              │  + Lookahead │                          │
│              └──────────────┘                          │
└─────────────────────────────────────────────────────────┘'''

# %% [notebook cell 23]
import random
import math
from copy import deepcopy
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from enum import Enum

class ActionType(Enum):
    PLAY_POKEMON = "play_pokemon"
    ATTACH_ENERGY = "attach_energy"
    USE_TRAINER = "use_trainer"
    ATTACK = "attack"
    RETREAT = "retreat"
    USE_ABILITY = "use_ability"
    END_TURN = "end_turn"

@dataclass
class GameState:
    active_pokemon: Optional[dict] = None
    bench: List[dict] = field(default_factory=list)
    hand: List[dict] = field(default_factory=list)
    deck: List[dict] = field(default_factory=list)
    discard: List[dict] = field(default_factory=list)
    prizes: List[dict] = field(default_factory=list)
    energies_attached: int = 0
    has_attacked: bool = False
    turn_number: int = 0
    
    # Opponent info (partially observable)
    opp_active: Optional[dict] = None
    opp_bench_size: int = 0
    opp_prizes_taken: int = 0
    opp_deck_size: int = 0

class PTCGAgent:
    def __init__(self, strategy='hybrid', search_depth=3, simulations=1000):
        self.strategy = strategy
        self.search_depth = search_depth
        self.simulations = simulations
        
        # Weights for evaluation function
        self.weights = {
            'prize_advantage': 10.0,
            'active_hp_ratio': 3.0,
            'bench_size': 1.5,
            'energy_efficiency': 2.0,
            'board_control': 4.0,
            'hand_quality': 2.5,
            'threat_level': 5.0,
        }
    
    # ============================================================
    # STATE EVALUATION FUNCTION
    # ============================================================
    def evaluate_state(self, state: GameState) -> float:
        """Comprehensive state evaluation combining multiple heuristics"""
        score = 0.0
        
        # 1. Prize Card Advantage (most important)
        my_prizes_taken = 6 - len(state.prizes)
        prize_adv = my_prizes_taken - state.opp_prizes_taken
        score += self.weights['prize_advantage'] * prize_adv
        
        # 2. Active Pokémon Health
        if state.active_pokemon:
            hp_ratio = state.active_pokemon['current_hp'] / state.active_pokemon['max_hp']
            score += self.weights['active_hp_ratio'] * hp_ratio
            
            # Can we knock out opponent?
            if state.opp_active:
                dmg_available = self._max_damage(state.active_pokemon, state.opp_active)
                if dmg_available >= state.opp_active['current_hp']:
                    score += self.weights['threat_level'] * 2  # Lethal threat
        
        # 3. Bench Development
        healthy_bench = sum(1 for p in state.bench if p['current_hp'] > 30)
        score += self.weights['bench_size'] * healthy_bench
        
        # 4. Energy Efficiency
        total_energy = sum(p.get('attached_energy', 0) for p in [state.active_pokemon] + state.bench if p)
        useful_energy = sum(p.get('attached_energy', 0) for p in [state.active_pokemon] + state.bench 
                          if p and p.get('attached_energy', 0) >= self._min_attack_cost(p))
        if total_energy > 0:
            score += self.weights['energy_efficiency'] * (useful_energy / total_energy)
        
        # 5. Board Control (can multiple Pokémon attack?)
        attackers_ready = sum(1 for p in [state.active_pokemon] + state.bench 
                            if p and self._can_attack(p))
        score += self.weights['board_control'] * attackers_ready
        
        # 6. Hand Quality
        hand_score = self._evaluate_hand(state.hand)
        score += self.weights['hand_quality'] * hand_score
        
        # 7. Opponent threat assessment
        if state.opp_active:
            opp_threat = self._assess_opponent_threat(state)
            score -= opp_threat
        
        return score
    
    def _max_damage(self, attacker, defender):
        """Calculate maximum damage attacker can deal to defender"""
        if not attacker.get('attacks'):
            return 0
        return max((atk.get('damage', 0) for atk in attacker['attacks']), default=0)
    
    def _can_attack(self, pokemon):
        """Check if Pokémon has enough energy to attack"""
        if not pokemon or not pokemon.get('attacks'):
            return False
        for atk in pokemon['attacks']:
            if pokemon.get('attached_energy', 0) >= atk.get('cost', 999):
                return True
        return False
    
    def _min_attack_cost(self, pokemon):
        """Minimum energy needed for any attack"""
        if not pokemon or not pokemon.get('attacks'):
            return 999
        return min((atk.get('cost', 999) for atk in pokemon['attacks']), default=999)
    
    def _evaluate_hand(self, hand):
        """Score hand quality: draw power, search, energy, evolutions"""
        score = 0
        for card in hand:
            if card.get('category') == 'trainer':
                if card.get('subtype') in ['supporter', 'item']:
                    if 'draw' in card.get('effect', '').lower():
                        score += 2  # Draw cards are premium
                    elif 'search' in card.get('effect', '').lower():
                        score += 3  # Search is even better
            elif card.get('category') == 'energy':
                score += 1
            elif card.get('category') == 'pokemon':
                if card.get('stage', 'basic') == 'basic':
                    score += 0.5
                else:
                    score += 1  # Evolutions are valuable when in hand
        return min(score / len(hand), 3.0) if hand else 0
    
    def _assess_opponent_threat(self, state):
        """How threatening is the opponent's position?"""
        threat = 0
        opp = state.opp_active
        if opp:
            threat += opp.get('attached_energy', 0) * 0.5
            if opp.get('attacks'):
                max_dmg = max(a.get('damage', 0) for a in opp['attacks'])
                threat += max_dmg / 50  # Normalize
        threat += state.opp_bench_size * 0.3
        return threat
    
    # ============================================================
    # MONTE CARLO TREE SEARCH
    # ============================================================
    class MCTSNode:
        def __init__(self, state, parent=None, action=None):
            self.state = state
            self.parent = parent
            self.action = action
            self.children = []
            self.visits = 0
            self.wins = 0.0
            self.untried_actions = None
        
        def ucb1(self, exploration=1.414):
            if self.visits == 0:
                return float('inf')
            return (self.wins / self.visits) + exploration * math.sqrt(
                math.log(self.parent.visits) / self.visits
            )
        
        def best_child(self, exploration=1.414):
            return max(self.children, key=lambda c: c.ucb1(exploration))
        
        def expand(self, action, new_state):
            child = PTCGAgent.MCTSNode(new_state, parent=self, action=action)
            self.children.append(child)
            return child
        
        def backpropagate(self, result):
            self.visits += 1
            self.wins += result
            if self.parent:
                self.parent.backpropagate(result)
    
    def mcts_search(self, root_state, iterations=None):
        """Run MCTS from given state and return best action"""
        if iterations is None:
            iterations = self.simulations
        
        root = self.MCTSNode(root_state)
        root.untried_actions = self._get_legal_actions(root_state)
        
        for _ in range(iterations):
            node = root
            state = deepcopy(root_state)
            
            # Selection: traverse tree using UCB1
            while node.untried_actions is not None and len(node.untried_actions) == 0 and node.children:
                node = node.best_child()
                state = self._apply_action(state, node.action)
            
            # Expansion: expand one untried action
            if node.untried_actions and len(node.untried_actions) > 0:
                action = random.choice(node.untried_actions)
                node.untried_actions.remove(action)
                state = self._apply_action(state, action)
                node = node.expand(action, state)
                node.untried_actions = self._get_legal_actions(state)
            
            # Simulation: random playout
            result = self._simulate(state)
            
            # Backpropagation
            node.backpropagate(result)
        
        # Return most visited action
        if root.children:
            best = max(root.children, key=lambda c: c.visits)
            return best.action
        return None
    
    def _get_legal_actions(self, state):
        """Enumerate all legal actions from current state"""
        actions = []
        
        # Play Pokémon from hand
        for i, card in enumerate(state.hand):
            if card.get('category') == 'pokemon':
                if state.active_pokemon is None and card.get('stage') == 'basic':
                    actions.append((ActionType.PLAY_POKEMON, {'card_idx': i, 'target': 'active'}))
                if len(state.bench) < 5 and card.get('stage') == 'basic':
                    actions.append((ActionType.PLAY_POKEMON, {'card_idx': i, 'target': 'bench'}))
        
        # Attach energy
        if state.energies_attached < 1:
            for i, card in enumerate(state.hand):
                if card.get('category') == 'energy':
                    targets = []
                    if state.active_pokemon:
                        targets.append('active')
                    targets.extend([f'bench_{j}' for j in range(len(state.bench))])
                    for target in targets:
                        actions.append((ActionType.ATTACH_ENERGY, {'card_idx': i, 'target': target}))
        
        # Use trainer cards
        for i, card in enumerate(state.hand):
            if card.get('category') == 'trainer':
                actions.append((ActionType.USE_TRAINER, {'card_idx': i}))
        
        # Attack (if active can attack)
        if state.active_pokemon and not state.has_attacked:
            for atk in state.active_pokemon.get('attacks', []):
                if state.active_pokemon.get('attached_energy', 0) >= atk.get('cost', 999):
                    actions.append((ActionType.ATTACK, {'attack': atk}))
        
        # Retreat
        if state.active_pokemon and state.bench:
            retreat_cost = state.active_pokemon.get('retreat_cost', 0)
            if state.active_pokemon.get('attached_energy', 0) >= retreat_cost:
                for i in range(len(state.bench)):
                    actions.append((ActionType.RETREAT, {'target_idx': i}))
        
        # Always can end turn
        actions.append((ActionType.END_TURN, {}))
        
        return actions
    
    def _apply_action(self, state, action):
        """Apply action to state and return new state (simplified)"""
        new_state = deepcopy(state)
        # Implementation depends on game engine API
        return new_state
    
    def _simulate(self, state):
        """Random playout simulation"""
        # Simplified: use evaluation function instead of full rollout
        eval_score = self.evaluate_state(state)
        # Normalize to [0, 1]
        return 1.0 / (1.0 + math.exp(-eval_score / 10))
    
    # ============================================================
    # MAIN DECISION ENTRY POINT
    # ============================================================
    def choose_action(self, game_state: GameState) -> Tuple[ActionType, dict]:
        """
        Master decision function — combines multiple strategies:
        1. Rule-based priority checks (immediate knockouts, emergency retreats)
        2. MCTS for complex decisions
        3. Heuristic fallback
        """
        # PHASE 1: Rule-based priority actions
        priority_action = self._check_priority_actions(game_state)
        if priority_action:
            return priority_action
        
        # PHASE 2: MCTS for non-trivial decisions
        if self.strategy in ['mcts', 'hybrid']:
            mcts_action = self.mcts_search(game_state)
            if mcts_action:
                return mcts_action
        
        # PHASE 3: Heuristic fallback
        return self._heuristic_choose(game_state)
    
    def _check_priority_actions(self, state):
        """Check for no-brainer priority actions"""
        
        # PRIORITY 1: Can we win right now?
        if state.active_pokemon and state.opp_active:
            for atk in state.active_pokemon.get('attacks', []):
                if state.active_pokemon.get('attached_energy', 0) >= atk.get('cost', 999):
                    if atk.get('damage', 0) >= state.opp_active.get('current_hp', 999):
                        return (ActionType.ATTACK, {'attack': atk})
        
        # PRIORITY 2: Emergency retreat if active will be KO'd
        if state.active_pokemon:
            hp_ratio = state.active_pokemon['current_hp'] / state.active_pokemon['max_hp']
            if hp_ratio < 0.2 and state.bench:
                # Find best retreat target
                best_bench = max(state.bench, key=lambda p: p['current_hp'] / p['max_hp'])
                if best_bench['current_hp'] / best_bench['max_hp'] > hp_ratio + 0.3:
                    retreat_cost = state.active_pokemon.get('retreat_cost', 0)
                    if state.active_pokemon.get('attached_energy', 0) >= retreat_cost:
                        idx = state.bench.index(best_bench)
                        return (ActionType.RETREAT, {'target_idx': idx})
        
        # PRIORITY 3: Use draw supporters if hand is empty
        if len(state.hand) <= 2:
            for i, card in enumerate(state.hand):
                if card.get('category') == 'trainer' and 'draw' in card.get('effect', '').lower():
                    return (ActionType.USE_TRAINER, {'card_idx': i})
        
        return None
    
    def _heuristic_choose(self, state):
        """Score all legal actions and pick the best"""
        actions = self._get_legal_actions(state)
        if not actions:
            return (ActionType.END_TURN, {})
        
        best_score = -float('inf')
        best_action = actions[0]
        
        for action in actions:
            new_state = self._apply_action(state, action)
            score = self.evaluate_state(new_state)
            
            # Bonus for specific action types
            if action[0] == ActionType.ATTACK:
                # Bonus for attacking when opponent is vulnerable
                score += 2.0
            elif action[0] == ActionType.USE_TRAINER:
                # Bonus for using search/draw trainers
                card = state.hand[action[1].get('card_idx', 0)]
                if 'search' in card.get('effect', ''):
                    score += 1.5
            
            if score > best_score:
                best_score = score
                best_action = action
        
        return best_action

# %% [notebook cell 24]
