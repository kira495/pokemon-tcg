# Extracted from pokemon-strategy-abomasnow-kyogre-report.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import pandas as pd
from pathlib import Path

# Works on Kaggle and locally. Kaggle competition input mount names can vary,
# so we first glob all mounted inputs and then fall back to local project paths.
candidates = list(Path('/kaggle/input').glob('**/EN_Card_Data.csv')) if Path('/kaggle/input').exists() else []
candidates += [
    Path('data_download/pokemon-tcg-ai-battle/EN_Card_Data.csv'),
    Path('data/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv'),
    Path('../data_download/pokemon-tcg-ai-battle/EN_Card_Data.csv'),
    Path('../data/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv'),
]
for p in candidates:
    if p.exists():
        data_path = p
        break
else:
    raise FileNotFoundError('EN_Card_Data.csv not found; checked: ' + ', '.join(map(str, candidates)))

df = pd.read_csv(data_path)
print(data_path)
print(df.shape)
df.head()

# %% [notebook cell 3]
deck = {
    3: ('Basic Water Energy', 31, 'Energy density for Waitress, Kyogre, and Hammer-lanche'),
    722: ('Snover', 4, 'Basic stage for Mega Abomasnow ex'),
    723: ('Mega Abomasnow ex', 4, 'Main attacker: 350 HP, Frost Barrier, Hammer-lanche'),
    721: ('Kyogre', 4, 'Backup attacker; uses Water Energy in discard'),
    1145: ('Mega Signal', 4, 'Searches Mega Evolution Pokémon ex'),
    1227: ("Lillie's Determination", 4, 'Hand refresh / draw'),
    1235: ('Waitress', 4, 'Energy acceleration from top six cards'),
    1205: ('Cyrano', 4, 'Searches Pokémon ex'),
    1158: ('Maximum Belt', 1, 'Damage amplifier against ex targets'),
}
deck_df = pd.DataFrame([{'Card ID': k, 'Card': v[0], 'Count': v[1], 'Role': v[2]} for k,v in deck.items()])
deck_df, deck_df['Count'].sum()

# %% [notebook cell 4]
key_ids = list(deck.keys())
cols = ['Card ID','Card Name','Stage (Pokémon)/Type (Energy and Trainer)','HP','Move Name','Cost','Damage','Effect Explanation']
key_cards = df[df['Card ID'].isin(key_ids)][cols].sort_values(['Card ID','Move Name'], na_position='last')
key_cards

# %% [notebook cell 5]
history = pd.DataFrame([
    {'Version':'v1','Main change':'Robust starter agent; avoid random option-count crashes','Latest observed public score':304.1},
    {'Version':'v2','Main change':'Setup-before-attack action priority','Latest observed public score':431.5},
    {'Version':'v3','Main change':'More Kyogre and Cyrano in Abomasnow deck','Latest observed public score':563.5},
    {'Version':'v4','Main change':'Context-specific targets and special attack scoring','Latest observed public score':600.0},
])
history

# %% [notebook cell 6]
ax = history.plot.bar(x='Version', y='Latest observed public score', legend=False, figsize=(7,4), title='Simulation iteration path')
ax.set_ylabel('Public score')
ax.set_ylim(0, max(history['Latest observed public score']) * 1.15)

# %% [notebook cell 8]
policy_rules = pd.DataFrame([
    ('Opening active', 'Prefer Snover to enable Mega Abomasnow'),
    ('Bench setup', 'Prefer Kyogre and Snover'),
    ('Main action', 'PLAY / EVOLVE / ATTACH / ABILITY before ATTACK'),
    ('Attach target', 'Mega Abomasnow > Kyogre > Snover'),
    ('Search effects', 'Mega Abomasnow, Kyogre, Snover, Waitress, Cyrano, Mega Signal, Lillie, Maximum Belt'),
    ('Attack choice', 'Hammer-lanche high expected value; Frost Barrier and Kyogre attacks next'),
], columns=['Context','Rule'])
policy_rules
