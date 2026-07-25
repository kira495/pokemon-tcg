# Extracted from pokemon-tcg-eda-deck-engine.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import os
import re
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Fallback for display() when running as a standard script
try:
    from IPython.display import display
except ImportError:
    display = print

# Configure professional plotting aesthetics
sns.set_theme(style="whitegrid", context="notebook", palette="crest")
plt.rcParams.update({
    'font.size': 11,
    'axes.labelsize': 12,
    'axes.titlesize': 14,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'figure.titlesize': 16
})

# %% [notebook cell 4]
# Define paths for Kaggle environment and local execution fallback
data_dir = '/kaggle/input/competitions/pokemon-tcg-ai-battle-challenge-strategy'
csv_path = f"{data_dir}/EN_Card_Data.csv"

if not os.path.exists(csv_path):
    print("Running locally or path incorrect. Assuming CSV is in current workspace directory.")
    csv_path = 'EN_Card_Data.csv'

try:
    df = pd.read_csv(csv_path)
    print(f"Dataset successfully loaded. Raw shape: {df.shape}")
except Exception as e:
    print(f"Failed to load dataset: {e}")
    # Demonstration fallback data
    df = pd.DataFrame()

# Clean column names and object columns of whitespaces
df.columns = df.columns.str.strip()
for col in df.select_dtypes(include=['object']).columns:
    df[col] = df[col].astype(str).str.strip()
    df[col] = df[col].replace({'nan': np.nan, 'None': np.nan, 'n/a': np.nan})

# %% [notebook cell 6]
def parse_damage(dmg_str):
    """
    Parses a damage string into a numeric base value and a damage classification type.
    """
    if pd.isna(dmg_str):
        return np.nan, 'None'
    dmg_str = str(dmg_str).strip()
    if not dmg_str or dmg_str == 'No cost':
        return np.nan, 'None'
    
    # Scaling damage (e.g. 30×)
    if '×' in dmg_str:
        val = re.findall(r'\d+', dmg_str)
        if val:
            return float(val[0]), 'Multiplier'
    # Decreasing/Conditional damage (e.g. -120)
    elif '-' in dmg_str:
        val = re.findall(r'\d+', dmg_str)
        if val:
            return float(val[0]), 'Conditional'
    # Standard static damage
    else:
        val = re.findall(r'\d+', dmg_str)
        if val:
            return float(val[0]), 'Static'
    
    return np.nan, 'None'

def parse_cost_count(cost_str):
    """
    Calculates the total number of energy attachments required for an attack.
    ● represents Colorless energy. Brackets like {G} represent typed energy.
    """
    if pd.isna(cost_str) or cost_str == 'No cost':
        return 0
    cost_str = str(cost_str).strip()
    colorless_count = cost_str.count('●')
    colored_count = cost_str.count('{')
    return colorless_count + colored_count

# Clean and clean specific columns
df['HP'] = pd.to_numeric(df['HP'], errors='coerce')
df['Retreat_Cleaned'] = df['Retreat'].fillna(0.0) # Map NaN retreat to 0.0
df['Type'] = df['Type'].replace('竜', '{Dragon}') # Fix Dragon type encoding

# %% [notebook cell 8]
df_unique = df.drop_duplicates(subset=['Card ID']).copy()

print(f"Total rows in raw CSV: {len(df)}")
print(f"Total unique cards in set: {len(df_unique)}")
print(f"Double-counted rows avoided: {len(df) - len(df_unique)}")

# %% [notebook cell 10]
plt.figure(figsize=(10, 4))
sns.countplot(
    data=df_unique, 
    y='Stage (Pokémon)/Type (Energy and Trainer)', 
    order=df_unique['Stage (Pokémon)/Type (Energy and Trainer)'].value_counts().index,
    hue='Stage (Pokémon)/Type (Energy and Trainer)',
    legend=False
)
plt.title('Distribution of Cards by Category in Card Pool')
plt.xlabel('Number of Unique Cards')
plt.ylabel('Category')
plt.tight_layout()
plt.show()

# %% [notebook cell 12]
rule_counts = df_unique['Rule'].fillna('Normal').value_counts()
print("Card Rule Types Distribution:")
for rule, count in rule_counts.items():
    print(f"- {rule:18s}: {count:4d} cards ({count/len(df_unique)*100:.1f}%)")

# %% [notebook cell 14]
pok_unique = df_unique[df_unique['Stage (Pokémon)/Type (Energy and Trainer)'].str.contains('Pokémon', na=False) & 
                       ~df_unique['Stage (Pokémon)/Type (Energy and Trainer)'].str.contains('Tool', na=False)].copy()

print(f"Total Unique Pokémon Characters: {len(pok_unique)}")

# %% [notebook cell 16]
fig, axes = plt.subplots(1, 2, figsize=(15, 6))

# Subplot 1: HP Histogram
sns.histplot(data=pok_unique, x='HP', kde=True, bins=25, ax=axes[0], color='#1f77b4')
axes[0].set_title('Overall Pokémon HP Distribution')
axes[0].set_xlabel('Hit Points (HP)')
axes[0].set_ylabel('Count')

# Subplot 2: Stage & Rule Grouped Boxplot
stage_order = ['Basic Pokémon', 'Stage 1 Pokémon', 'Stage 2 Pokémon']
rule_order = ['Normal', 'Pokémon ex', 'Mega Pokémon ex']
pok_stages = pok_unique[pok_unique['Stage (Pokémon)/Type (Energy and Trainer)'].isin(stage_order)].copy()
pok_stages['Rule_Clean'] = pok_stages['Rule'].fillna('Normal')

sns.boxplot(
    data=pok_stages, 
    x='Stage (Pokémon)/Type (Energy and Trainer)', 
    y='HP', 
    hue='Rule_Clean',
    hue_order=rule_order,
    order=stage_order,
    palette='crest',
    ax=axes[1]
)
axes[1].set_title('HP Progression by Stage & Special Rules')
axes[1].set_xlabel('Evolution Stage')
axes[1].set_ylabel('Hit Points (HP)')
axes[1].legend(title='Card Rule')

plt.tight_layout()
plt.show()

# %% [notebook cell 18]
plt.figure(figsize=(8, 4))
sns.countplot(data=pok_stages, x='Retreat_Cleaned', hue='Stage (Pokémon)/Type (Energy and Trainer)', palette='crest')
plt.title('Distribution of Pokémon Retreat Costs by Stage')
plt.xlabel('Retreat Cost (Energy Units)')
plt.ylabel('Count')
plt.legend(title='Stage')
plt.tight_layout()
plt.show()

# %% [notebook cell 20]
pok_unique['Weakness_Clean'] = pok_unique['Weakness'].fillna('None')
crosstab = pd.crosstab(pok_unique['Type'], pok_unique['Weakness_Clean'])

plt.figure(figsize=(12, 8))
sns.heatmap(crosstab, annot=True, fmt='d', cmap='crest', cbar=True, linewidths=0.5)
plt.title('Pokémon Type vs Weakness Cross-Tabulation Heatmap')
plt.xlabel('Weakness Type')
plt.ylabel('Pokémon Type')
plt.tight_layout()
plt.show()

# %% [notebook cell 23]
# Extract all attacks (rows containing a move name and an energy cost)
attacks = df[df['Move Name'].notna() & df['Cost'].notna()].copy()
attacks['Energy_Cost'] = attacks['Cost'].apply(parse_cost_count)

# Clean damage values using our parser
parsed_dmg = attacks['Damage'].apply(lambda x: parse_damage(x))
attacks['Base_Damage'] = [x[0] for x in parsed_dmg]
attacks['Damage_Type'] = [x[1] for x in parsed_dmg]

# Calculate DPE for active attacks (excluding 0 energy cost abilities)
attacks_dpe = attacks[(attacks['Energy_Cost'] > 0) & (attacks['Base_Damage'].notna())].copy()
attacks_dpe['DPE'] = attacks_dpe['Base_Damage'] / attacks_dpe['Energy_Cost']

# Plot DPE Histogram
plt.figure(figsize=(10, 4))
sns.histplot(data=attacks_dpe, x='DPE', kde=True, bins=25, color='#4393c3')
plt.title('Attack Efficiency: Damage-per-Energy (DPE) Distribution')
plt.xlabel('DPE (Damage / Energy Cost)')
plt.ylabel('Number of Attacks')
plt.tight_layout()
plt.show()

# %% [notebook cell 25]
top_dpe = attacks_dpe.sort_values(by='DPE', ascending=False).drop_duplicates(subset=['Card Name']).head(10)
display(top_dpe[['Card Name', 'Move Name', 'Cost', 'Energy_Cost', 'Damage', 'DPE']])

# %% [notebook cell 27]
class TCGDeckBuilder:
    """
    A rule-compliant Pokémon TCG deck generator and validator.
    """
    def __init__(self, df):
        self.df = df.copy()
        
    def trace_evolution(self, pokemon_name):
        """
        Recursively trace evolution stages back to the Basic Pokémon.
        """
        path = [pokemon_name]
        current = pokemon_name
        while True:
            rows = self.df[self.df['Card Name'] == current]
            if rows.empty:
                break
            prev = rows.iloc[0]['Previous stage']
            if pd.isna(prev) or prev == current or prev == 'None':
                break
            prev = str(prev).strip()
            path.append(prev)
            current = prev
        return path

    def build_deck(self, main_attacker, archetype_name):
        """
        Builds a legal 60-card deck themed around a main attacker.
        """
        deck = {}
        evo_line = self.trace_evolution(main_attacker)
        
        # Add evolution line for main attacker (4 Basic, 3 Stage 1, 3 Stage 2/Mega)
        for idx, card in enumerate(reversed(evo_line)):
            if idx == 0:
                deck[card] = 4
            elif idx == 1:
                deck[card] = 3
            else:
                deck[card] = 3
                
        # Archetype specific support cards
        if archetype_name == 'Lightning Blitz':
            deck['Eevee'] = 3
            deck['Jolteon ex'] = 2
            deck['Tapu Koko ex'] = 2
            ace_spec = 'Prime Catcher'
        elif archetype_name == 'Dragon Overlord':
            deck['Raging Bolt ex'] = 2
            deck['Koraidon'] = 2
            ace_spec = 'Sparkling Crystal'
        elif archetype_name == 'Team Rocket Darkness':
            deck["Team Rocket's Mewtwo ex"] = 2
            deck["Team Rocket's Houndour"] = 3
            deck["Team Rocket's Houndoom"] = 2
            ace_spec = 'Legacy Energy'
        else:
            ace_spec = 'Master Ball'
            
        # Check if evolution Stage 2 is present -> Inject Rare Candy
        has_stage_2 = any('Stage 2' in str(row['Stage (Pokémon)/Type (Energy and Trainer)']) 
                          for card in deck 
                          for _, row in self.df[self.df['Card Name'] == card].iterrows())
        if has_stage_2:
            deck['Rare Candy'] = 4
            
        # Draw and Search Engine skeleton
        deck['Ultra Ball'] = 4
        deck['Dusk Ball'] = 2
        
        # Search low-HP basics with Buddy-Buddy Poffin (Basics with <= 70 HP)
        has_low_hp_basic = False
        for card in deck:
            rows = self.df[self.df['Card Name'] == card]
            if not rows.empty:
                stage = str(rows.iloc[0]['Stage (Pokémon)/Type (Energy and Trainer)'])
                hp = pd.to_numeric(rows.iloc[0]['HP'], errors='coerce')
                if 'Basic' in stage and hp <= 70:
                    has_low_hp_basic = True
                    break
        if has_low_hp_basic:
            deck['Buddy-Buddy Poffin'] = 3
            
        deck['Boss’s Orders'] = 2  # Gust effect
        deck['Carmine'] = 4        # Draw supporter
        deck['Judge'] = 2          # Disruption/Draw
        deck['Night Stretcher'] = 2 # Recovery
        deck[ace_spec] = 1         # 1 ACE SPEC limit
        
        # Calculate deck sum and fill remaining slots with Energy
        current_sum = sum(deck.values())
        needed_energy = 60 - current_sum
        
        if needed_energy > 0:
            if archetype_name == 'Lightning Blitz':
                deck['Basic {L} Energy'] = needed_energy
            elif archetype_name == 'Dragon Overlord':
                w_energy = needed_energy // 3
                f_energy = needed_energy // 3
                l_energy = needed_energy - w_energy - f_energy
                deck['Basic {W} Energy'] = w_energy
                deck['Basic {F} Energy'] = f_energy
                deck['Basic {L} Energy'] = l_energy
            elif archetype_name == 'Team Rocket Darkness':
                deck["Team Rocket's Energy"] = min(4, needed_energy)
                remaining = needed_energy - deck["Team Rocket's Energy"]
                if remaining > 0:
                    d_energy = remaining // 2
                    p_energy = remaining - d_energy
                    deck['Basic {D} Energy'] = d_energy
                    deck['Basic {P} Energy'] = p_energy
            else:
                deck['Basic {C} Energy'] = needed_energy
                
        self.validate_deck(deck)
        return deck
        
    def validate_deck(self, deck):
        """
        Validates all deck building criteria against standard Pokémon TCG tournament rules.
        """
        total_cards = sum(deck.values())
        assert total_cards == 60, f"Deck must have exactly 60 cards, found {total_cards}."
        
        for card, qty in deck.items():
            if 'Basic' in card and 'Energy' in card:
                continue
            assert qty <= 4, f"Card '{card}' has {qty} copies, exceeding the limit of 4."
            
        ace_specs = []
        for card in deck:
            rows = self.df[self.df['Card Name'] == card]
            if not rows.empty:
                rule = str(rows.iloc[0]['Rule'])
                if 'ACE SPEC' in rule:
                    ace_specs.append(card)
        assert len(ace_specs) <= 1, f"Deck contains multiple ACE SPEC cards: {ace_specs}."
        
        for card in deck:
            rows = self.df[self.df['Card Name'] == card]
            if not rows.empty:
                prev = rows.iloc[0]['Previous stage']
                if not pd.isna(prev) and prev != 'None' and prev != card:
                    stage = str(rows.iloc[0]['Stage (Pokémon)/Type (Energy and Trainer)'])
                    if 'Stage 1' in stage:
                        assert prev in deck, f"Evolution validation failed: '{card}' requires '{prev}' in the deck."
                    elif 'Stage 2' in stage:
                        basic_stage = self.trace_evolution(card)[-1]
                        assert basic_stage in deck, f"Evolution validation failed: '{card}' requires Basic '{basic_stage}' in the deck."

# %% [notebook cell 29]
builder = TCGDeckBuilder(df)

archetypes = [
    ("Pikachu ex", "Lightning Blitz"),
    ("Mega Dragonite ex", "Dragon Overlord"),
    ("Team Rocket's Houndoom", "Team Rocket Darkness")
]

for mon, name in archetypes:
    print(f"\n==================================================")
    print(f"🧬 ARCHETYPE: {name.upper()}")
    print(f"==================================================")
    deck_list = builder.build_deck(mon, name)
    
    # Sort card names by type for a professional deck layout
    sorted_deck = sorted(deck_list.items(), key=lambda x: x[0])
    for card, qty in sorted_deck:
        print(f"{qty}x {card}")
    print(f"\n✓ Validation Status: Deck matches all tournament regulations.")
