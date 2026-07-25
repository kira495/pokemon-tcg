# Extracted from pok-mon-tcg-eda-starter-kit-v1.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [notebook cell 4]
import pandas as pd
import warnings
warnings.filterwarnings("ignore")   

# Load the dataset
card_data = pd.read_csv('/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy/EN_Card_Data.csv')

# Inspect columns and basic stats
print(card_data.columns)
print(card_data['Category'].value_counts())

# Example: Filter for specific Pokémon (e.g., 'Pikachu')
pikachu_cards = card_data[card_data['Card Name'].str.contains('Pikachu', case=False, na=False)]
print(pikachu_cards[['Card ID', 'Card Name', 'HP', 'Move Name']])

# %% [notebook cell 6]
# Example: Create a simple list of 60 Card IDs (Replace with your strategy)
# For testing, we just repeat the first valid ID 60 times (NOT a real deck)
# In practice, select 60 unique IDs based on your analysis above.
my_deck_ids = card_data['Card ID'].head(60).tolist() 

# Save to deck.csv
deck_df = pd.DataFrame(my_deck_ids, columns=['Card ID'])
deck_df.to_csv('deck.csv', index=False)
print("deck.csv created with", len(deck_df), "cards.")

# %% [notebook cell 8]
# [IPython cell magic] %%writefile main.py

import random

def agent(obs_dict, config):
    # Deck Selection Phase (Step 0)
    if obs_dict['step'] == 0:
        # Return the 60 Card IDs you defined in deck.csv logic
        # Hardcoding the list here is common for simplicity
        return [YOUR_60_CARD_IDS_HERE] 

    # Game Play Phase
    legal_moves = obs_dict['legalMoves']
    
    # Simple Fallback: Pick a random legal move to ensure no crash
    if legal_moves:
        return [random.choice(legal_moves)]
    
    # Emergency Fallback (Must never happen if logic is correct)
    return [0]

# %% [notebook cell 10]
# In a Notebook Code Cell (using bash magic)
# Ensure cg folder is correctly linked from the 'cg-lib' dataset
# [IPython command] !ln -s /kaggle/input/cg-lib/cg ./cg

# Create the submission archive
# [IPython command] !tar -czvf submission.tar.gz main.py deck.csv cg

# Verify contents
# [IPython command] !tar -tzf submission.tar.gz

# %% [notebook cell 13]
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

# --- DATA CLEANING ---
# Ensure HP is numeric (coerce errors to NaN)
card_data['HP'] = pd.to_numeric(card_data['HP'], errors='coerce')

# --- PLOT 1: Category Distribution (Left Panel Only) ---
plt.figure(figsize=(10, 6))

# Filter only valid categories for counting
valid_categories = card_data['Category'].dropna()

ax = sns.countplot(data=card_data, x='Category', palette='viridis', order=valid_categories.value_counts().index)

plt.title('Distribution of Card Categories', fontsize=14, fontweight='bold')
plt.xlabel('Category')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')

# Add count labels on top of bars
for p in ax.patches:
    if p.get_height() > 0:
        ax.annotate(f'{int(p.get_height())}', 
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='bottom', fontsize=10, color='black')

plt.tight_layout()
plt.show()

# %% [notebook cell 15]
# --- DATA CLEANING FOR PLOT 2 ---
# 1. Filter for Pokémon only (Trainers/Energy have no HP/Damage)
pokemon_df = card_data[card_data['Category'].str.contains('Pokémon', na=False)].copy()

# 2. Clean 'Damage' column: Remove brackets, text, and '+' signs, then convert to numeric
# Example: "[Tera]" -> NaN, "10+" -> 10, "20" -> 20
pokemon_df['Damage_Clean'] = pokemon_df['Damage'].astype(str).str.extract('(\d+)')
pokemon_df['Damage_Clean'] = pd.to_numeric(pokemon_df['Damage_Clean'], errors='coerce')

# 3. Ensure HP is numeric (already done above, but safe to repeat)
pokemon_df['HP'] = pd.to_numeric(pokemon_df['HP'], errors='coerce')

# 4. Drop rows where HP or Cleaned Damage is missing
plot_data = pokemon_df.dropna(subset=['HP', 'Damage_Clean'])

# --- PLOT 2: HP vs. Damage ---
if not plot_data.empty:
    plt.figure(figsize=(12, 8))
    
    scatter = sns.scatterplot(
        data=plot_data, 
        x='HP', 
        y='Damage_Clean', 
        hue='HP', 
        palette='RdYlGn_r', 
        size='Damage_Clean', 
        sizes=(50, 300), 
        alpha=0.7,
        legend='full'
    )
    
    plt.title('Pokémon HP vs. Move Damage (Cleaned Data)', fontsize=16, fontweight='bold')
    plt.xlabel('HP (Durability)')
    plt.ylabel('Move Damage (Offense)')
    plt.grid(True, linestyle='--', alpha=0.6)
    
    # Move legend outside
    plt.legend(title='HP / Dmg', bbox_to_anchor=(1.05, 1), loc='upper left')
    plt.tight_layout()
    plt.show()
else:
    print("No valid Pokémon data with numeric Damage found after cleaning.")

# %% [notebook cell 17]
plt.figure(figsize=(12, 7))

# Get top 10 categories
top_10_cats = card_data['Category'].value_counts().head(10)

sns.barplot(x=top_10_cats.values, y=top_10_cats.index, palette='magma')

plt.title('Top 10 Most Common Card Categories', fontsize=16, fontweight='bold')
plt.xlabel('Count')
plt.ylabel('Category')

# Add value labels
for i, v in enumerate(top_10_cats.values):
    plt.text(v + 0.5, i, str(v), va='center', fontsize=11)

plt.tight_layout()
plt.show()

# %% [notebook cell 19]
# Prepare data
efficiency_df = card_data[card_data['Category'].str.contains('Pokémon', na=False)].copy()

# Clean Damage (extract numbers)
efficiency_df['Damage_Num'] = efficiency_df['Damage'].astype(str).str.extract('(\d+)')
efficiency_df['Damage_Num'] = pd.to_numeric(efficiency_df['Damage_Num'], errors='coerce')

# Proxy for Cost: Length of string (e.g., "FireFire" = 8, "1" = 1) 
# Note: Adjust this logic if your 'Cost' column uses specific numeric formats
efficiency_df['Cost_Proxy'] = efficiency_df['Cost'].astype(str).str.len()

# Filter valid rows
efficiency_df = efficiency_df.dropna(subset=['Damage_Num', 'Cost_Proxy'])
efficiency_df = efficiency_df[efficiency_df['Cost_Proxy'] > 0]

# Calculate Efficiency
efficiency_df['Efficiency'] = efficiency_df['Damage_Num'] / efficiency_df['Cost_Proxy']

# Plot
plt.figure(figsize=(12, 7))
sns.scatterplot(data=efficiency_df, x='Cost_Proxy', y='Damage_Num', hue='Efficiency', palette='coolwarm', size='Efficiency', sizes=(50, 200), alpha=0.8)

plt.title('Energy Cost (Proxy) vs. Damage: Efficiency Analysis', fontsize=16, fontweight='bold')
plt.xlabel('Cost String Length (Proxy for Energy Count)')
plt.ylabel('Damage Output')
plt.grid(True, linestyle='--', alpha=0.5)
plt.legend(title='Efficiency', bbox_to_anchor=(1.05, 1), loc='upper left')

plt.tight_layout()
plt.show()

# %% [notebook cell 21]
# Filter & Clean
pokemon_df = card_data[card_data['Category'].str.contains('Pokémon', na=False)].copy()
pokemon_df['Damage_Num'] = pokemon_df['Damage'].astype(str).str.extract('(\d+)').astype(float)
pokemon_df['HP'] = pd.to_numeric(pokemon_df['HP'], errors='coerce')
plot_data = pokemon_df.dropna(subset=['HP', 'Damage_Num'])

# Plot
plt.figure(figsize=(12, 8))
sns.scatterplot(data=plot_data, x='HP', y='Damage_Num', hue='HP', palette='RdYlGn_r', size='Damage_Num', alpha=0.7)
plt.title('HP vs. Damage: Durability vs. Offense')
plt.grid(True, linestyle='--')
plt.show()
