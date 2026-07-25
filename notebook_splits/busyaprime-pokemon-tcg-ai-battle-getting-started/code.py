# Extracted from busyaprime__pokemon-tcg-ai-battle-getting-started.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import os, glob, re
import numpy as np, pandas as pd
import matplotlib.pyplot as plt

plt.rcParams.update({'figure.dpi': 110, 'axes.grid': True, 'grid.alpha': 0.3,
                     'axes.spines.top': False, 'axes.spines.right': False})

# Pokemon TCG type colours, kept close to the game's own palette.
COL = {'Grass': '#5fae5f', 'Fire': '#e8603c', 'Water': '#4fa3d8',
       'Lightning': '#f2c14e', 'Psychic': '#b167a8', 'Fighting': '#c4733b',
       'Darkness': '#4b4a63', 'Metal': '#9aa5b1', 'Dragon': '#c9a227',
       'Colorless': '#cfc8bd'}
INK = '#2b2b3a'
ACCENT = '#e8603c'

def find_file(name):
    # Works on Kaggle (/kaggle/input/pokemon-tcg-ai-battle/) and locally (data/ptcg/),
    # then falls back to a recursive search so a nested path still resolves.
    for base in ['/kaggle/input/pokemon-tcg-ai-battle', 'data/ptcg', '.']:
        hit = glob.glob(os.path.join(base, name))
        if hit:
            return hit[0]
    for pat in ['/kaggle/input/**/' + name, '**/' + name]:
        hit = glob.glob(pat, recursive=True)
        if hit:
            return hit[0]
    return None

def load_csv(name):
    path = find_file(name)
    if path is None:
        print(f'[skip] {name} not found - the cell below will report what is missing.')
        return None
    df = pd.read_csv(path)
    print(f'loaded {name}: {df.shape[0]:,} rows x {df.shape[1]} columns  ({path})')
    return df

en = load_csv('EN_Card_Data.csv')
jp = load_csv('JP_Card_Data.csv')

# %% [notebook cell 4]
STAGE = 'Stage (Pokémon)/Type (Energy and Trainer)'

if en is None:
    print('EN_Card_Data.csv is not available, so the EDA cells will no-op.')
    cards = None
else:
    rows = len(en)
    n_cards = en['Card ID'].nunique()
    # One representative row per card for card-level (non-attack) facts.
    cards = en.drop_duplicates('Card ID').copy()
    moves_per_card = en['Card ID'].value_counts()
    print(f'{rows:,} attack-level rows describe {n_cards:,} distinct cards.')
    print(f'cards with 1 row: {(moves_per_card == 1).sum():,}  | '
          f'2 rows: {(moves_per_card == 2).sum():,}  | '
          f'3 rows: {(moves_per_card == 3).sum():,}')
    print('columns:', list(en.columns))
    en[['Card ID', 'Card Name', STAGE, 'HP', 'Type', 'Move Name', 'Cost', 'Damage']].head(4)

# %% [notebook cell 7]
# The token vocabulary used in the Type and Cost columns.
ENERGY = {'{G}': 'Grass', '{R}': 'Fire', '{W}': 'Water', '{L}': 'Lightning',
          '{P}': 'Psychic', '{F}': 'Fighting', '{D}': 'Darkness',
          '{M}': 'Metal', '{C}': 'Colorless', '竜': 'Dragon'}

def energy_units(cost):
    # Each {X} or dot is one energy unit; count tokens to get the cost size.
    if pd.isna(cost):
        return None
    return len(re.findall(r'\{[^}]+\}|●', str(cost)))

if en is not None:
    sample = en['Cost'].dropna().iloc[:6].tolist()
    print('raw Cost strings:', sample)
    print('decoded sizes:   ', [energy_units(c) for c in sample])
    # The colorless dot is by far the most common single token.
    dot = en['Cost'].dropna().str.count('●').sum()
    print(f'colorless dots across all costs: {int(dot):,}')

# %% [notebook cell 10]
if cards is not None:
    mix = cards[STAGE].value_counts()
    is_pokemon = cards[STAGE].str.contains('Pokémon', na=False) &                  ~cards[STAGE].str.contains('Tool', na=False)
    n_pokemon = int(is_pokemon.sum())
    n_support = len(cards) - n_pokemon

    fig, ax = plt.subplots(figsize=(9.5, 5))
    order = mix.sort_values()
    colors = [ACCENT if 'Pokémon' in str(k) and 'Tool' not in str(k) else INK
              for k in order.index]
    bars = ax.barh(order.index, order.values, color=colors)
    for b, v in zip(bars, order.values):
        ax.text(v + 4, b.get_y() + b.get_height() / 2, f'{v:,}',
                va='center', fontweight='bold')
    ax.set_xlabel('distinct cards')
    ax.set_title('Card supertypes (orange = Pokemon, dark = support cards)')
    plt.tight_layout(); plt.show()

    print(f'{n_pokemon:,} Pokemon vs {n_support:,} support cards '
          f'({n_support / len(cards) * 100:.0f}% of the pool is non-Pokemon).')
    print('Basic / Stage 1 / Stage 2:',
          int(mix.get('Basic Pokémon', 0)),
          int(mix.get('Stage 1 Pokémon', 0)),
          int(mix.get('Stage 2 Pokémon', 0)))
else:
    print('No card data loaded; skipping the supertype chart.')

# %% [notebook cell 13]
if cards is not None:
    poke = cards[cards[STAGE].str.contains('Pokémon', na=False) &
                 ~cards[STAGE].str.contains('Tool', na=False)].copy()
    poke['type_name'] = poke['Type'].map(lambda t: ENERGY.get(str(t).strip()))
    by_type = poke['type_name'].value_counts()
    untyped = int(poke['type_name'].isna().sum())

    fig, ax = plt.subplots(figsize=(10, 5))
    bars = ax.bar(by_type.index, by_type.values,
                  color=[COL.get(t, INK) for t in by_type.index])
    for b, v in zip(bars, by_type.values):
        ax.text(b.get_x() + b.get_width() / 2, v + 1.5, str(v),
                ha='center', fontweight='bold')
    ax.set_ylabel('distinct Pokemon')
    ax.set_title('Pokemon by energy type')
    plt.xticks(rotation=30, ha='right')
    plt.tight_layout(); plt.show()

    print(f'{len(poke):,} distinct Pokemon across {by_type.notna().sum()} types.')
    print('most common:', ', '.join(f'{t} ({int(n)})'
          for t, n in by_type.head(3).items()))
    print(f'Dragon (decoded from the Japanese glyph): {int(by_type.get("Dragon", 0))}')
    print(f'Pokemon with no parsed type (genuine blanks): {untyped}')
else:
    print('No card data loaded; skipping the type chart.')

# %% [notebook cell 16]
if en is not None:
    # HP by evolution stage (card-level, Pokemon only).
    stage_order = ['Basic Pokémon', 'Stage 1 Pokémon', 'Stage 2 Pokémon']
    hp_by_stage = (cards[cards[STAGE].isin(stage_order)]
                   .groupby(STAGE)['HP'].median().reindex(stage_order))

    # Damage vs energy-cost size (attack-level: every row with a cost and damage).
    mv = en.dropna(subset=['Cost']).copy()
    mv['units'] = mv['Cost'].map(energy_units)
    mv['dmg'] = mv['Damage'].map(lambda d: int(m.group(1))
                                 if (m := re.match(r'^(\d+)', str(d))) else np.nan)
    dmg = mv.dropna(subset=['dmg'])
    by_units = dmg.groupby('units')['dmg'].median()
    corr = dmg['units'].corr(dmg['dmg'])

    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    bars = ax[0].bar([s.replace(' Pokémon', '') for s in hp_by_stage.index],
                     hp_by_stage.values, color=['#9aa5b1', '#e8a13c', ACCENT])
    for b, v in zip(bars, hp_by_stage.values):
        ax[0].text(b.get_x() + b.get_width() / 2, v + 2, f'{v:.0f}',
                   ha='center', fontweight='bold')
    ax[0].set_ylabel('median HP'); ax[0].set_title('Median HP by evolution stage')

    bars = ax[1].bar(by_units.index.astype(int), by_units.values, color=INK)
    for b, v in zip(bars, by_units.values):
        ax[1].text(b.get_x() + b.get_width() / 2, v + 3, f'{v:.0f}',
                   ha='center', fontweight='bold')
    ax[1].set_xlabel('energy units in the attack cost')
    ax[1].set_ylabel('median damage')
    ax[1].set_title(f'Damage vs energy cost (r = {corr:.2f})')
    plt.tight_layout(); plt.show()

    print('median HP  - Basic / Stage 1 / Stage 2:',
          ' / '.join(f'{v:.0f}' for v in hp_by_stage.values))
    print('median dmg - by cost size:',
          ', '.join(f'{int(u)}E={v:.0f}' for u, v in by_units.items()))
    print(f'correlation(energy units, damage) = {corr:.2f} over {len(dmg):,} attacks')
else:
    print('No card data loaded; skipping the HP/damage charts.')

# %% [notebook cell 19]
# A static, dependency-free description of the API surface - no engine import,
# so this runs anywhere. The signatures below mirror cg/game.py and cg/api.py.
engine_calls = [
    ('battle_start(deck0, deck1)', 'two 60-int decks -> (first Observation dict, StartData)'),
    ('battle_select(select_list)', 'list[int] option indices -> next Observation dict'),
    ('battle_finish()',            'free the native battle memory'),
    ('all_card_data()',            'list[CardData] for every card the engine knows'),
    ('search_begin(...)',          'open a look-ahead search from the current Observation'),
    ('search_step(id, select)',    'advance a hypothetical line inside the search'),
]
print('cg engine - Python surface:')
for name, desc in engine_calls:
    print(f'  {name:30s} {desc}')

# The deck is a flat list of 60 Card IDs; repeats are how you run multiples.
sample_deck = find_file('deck.csv')
if sample_deck:
    with open(sample_deck) as f:
        ids = [int(x) for x in f.read().split() if x.strip().isdigit()]
    from collections import Counter
    top = Counter(ids).most_common(3)
    print(f'\nsample deck.csv: {len(ids)} card IDs, '
          f'{len(set(ids))} distinct. Most repeated: '
          + ', '.join(f'ID {i} x{n}' for i, n in top))
else:
    print('\n[note] deck.csv not downloaded locally; on Kaggle it sits beside main.py.')

# %% [notebook cell 21]
# The smallest legal agent - this is essentially the shipped main.py.
# It deck-submits when asked, then picks random legal options otherwise.
import random

def read_deck_csv(path='deck.csv'):
    # On Kaggle the file is also mirrored under /kaggle_simulations/agent/.
    for p in [path, '/kaggle_simulations/agent/' + path, find_file('deck.csv')]:
        if p and os.path.exists(p):
            with open(p) as f:
                ids = [int(x) for x in f.read().split() if x.strip().lstrip('-').isdigit()]
            return ids[:60]
    return None

def agent(obs_dict):
    # obs_dict is the raw Observation; in the engine you'd call
    # to_observation_class(obs_dict) to get typed access to .select etc.
    select = obs_dict.get('select') if isinstance(obs_dict, dict) else None
    if select is None:
        # Initial selection: return the 60-card deck (list of Card IDs).
        return read_deck_csv() or []
    n = len(select.get('option', []))
    k = select.get('maxCount', 0)
    # A valid answer: k distinct indices in range, capped at what's available.
    return random.sample(range(n), min(k, n)) if n else []

# Exercise the deck-submission branch with no real engine present.
demo = agent({'select': None})
print('agent at deck-submission step returned',
      len(demo), 'card IDs' if demo else '(no local deck.csv to read)')
print('a random-move branch would call random.sample(range(len(option)), maxCount)')
print('replace that line with real logic and you have a competitive bot.')
