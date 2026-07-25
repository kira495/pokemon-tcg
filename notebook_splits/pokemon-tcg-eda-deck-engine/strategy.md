# Pokémon TCG AI Battle Challenge: Systematic Exploratory Data Analysis & Deck Strategy Engine

> Extracted from `pokemon-tcg-eda-deck-engine.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle Challenge: Systematic Exploratory Data Analysis & Deck Strategy Engine
 
This notebook provides a professional, detailed, and mathematically rigorous Exploratory Data Analysis (EDA) of the card pool for the [Pokémon TCG AI Battle Challenge Strategy Track](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy). 

### Key Technical Implementations
1. **Card ID Deduplication**: Multi-attack Pokémon appear as duplicate rows in the raw CSV. We isolate card-level statistics (HP, Stage, Category) from attack-level statistics to prevent statistical double-counting.
2. **Game-Mechanic Cleansing**: We map null retreat costs to `0.0` (Free Retreat) and parse damage strings into static, scaling (`×` multiplier), and conditional decreasing (`-`) damage types.
3. **Attribute Balance Analysis**: We map HP progression across evolution stages and rules (Normal vs ex vs Mega ex) and plot weakness matrix heatmaps.
4. **Strategy Deck Engine**: We build a complete, rule-compliant TCG deck generator class that automatically traces evolution lines, handles card limits, integrates draw/search Trainer packages, and allocates energy ratios.

<!-- notebook cell 3 -->

---
## 1. Data Ingestion & Preprocessing
We begin by loading the English card dataset `EN_Card_Data.csv` and cleaning trailing whitespaces.

<!-- notebook cell 5 -->

### Data Cleansing & Parsing Functions
To conduct rigorous analysis, we parse game-mechanic constants:
- **Retreat Costs**: Null values on Pokémon cards represent **Free Retreat (0.0 energy)**.
- **Damage Metrics**: Attacks can deal flat damage (`100`), scaling damage (`30×`), or conditional decreasing damage (`-120`).
- **Attack Energy Costs**: Attacks require specific energy counts (e.g., `{G}●` is 2 energy).

<!-- notebook cell 7 -->

---
## 2. Data Rigor: Card Deduplication
In the raw dataset, a single card appears multiple times if it has multiple attacks or abilities.
 
Analyzing card-level properties (like HP or Stage counts) directly on the raw rows results in severe double-counting bias for cards with multiple attacks. 
 
We explicitly isolate a **deduplicated unique card pool** for card-level statistics.

<!-- notebook cell 9 -->

---
## 3. Card Pool Macro Analysis
Let's inspect the distribution of unique cards by Category (Pokémon, Trainer, Energy) and Trainer sub-types.

<!-- notebook cell 11 -->

### Rarity and Rule Types
How common are special card rules (Pokémon ex, Mega Pokémon ex, and ACE SPEC cards)? These rules dictate major deck-building limits and prize-card mechanics.

<!-- notebook cell 13 -->

---
## 4. Pokémon Attributes & Balance Analysis
We filter our deduplicated set for actual Pokémon cards (excluding Trainers and Energy) to examine HP progression, evolution stages, and retreat costs.

<!-- notebook cell 15 -->

### HP Distribution & Progression Boxplots
We display the macro HP distribution, and then analyze the linear HP scaling designed by game developers:
- Stage progression: Basic -> Stage 1 -> Stage 2.
- Rule progression: Normal -> Pokémon ex -> Mega Pokémon ex.

<!-- notebook cell 17 -->

### Retreat Cost Profile
We display retreat costs. Note that Free Retreat (0.0) is accurately included due to our preprocessing.

<!-- notebook cell 19 -->

---
## 5. Weakness Heatmap Matrix
In Pokémon TCG, attacking a Pokémon's weakness deals **double damage**, representing a critical tactical match-up.
We create a cross-tabulation matrix of Pokémon Type vs Weakness to find meta-vulnerabilities.

<!-- notebook cell 21 -->

> **Competitive Insight**: Dragon-type (`{Dragon}`) Pokémon have **no weakness** in this format, meaning they are immune to type-match double-damage. Fire (`{R}`) and Fighting (`{F}`) represent the most common card-vulnerabilities in the format.

<!-- notebook cell 22 -->

---
## 6. Attack Dynamics & Damage-per-Energy (DPE)
We analyze individual moves and attacks across the dataset. 
We define **Damage-per-Energy (DPE)** as `Base_Damage / Energy_Cost`. A high DPE ratio represents high energy efficiency, enabling quick and cheap knockouts.

<!-- notebook cell 24 -->

### Top 10 Most Energy-Efficient Attacks
These attacks offer the highest raw damage return per attached energy card.

<!-- notebook cell 26 -->

---
## 7. The Strategy Deck-Building Engine
We implement a professional `TCGDeckBuilder` class. It uses recursive logic to construct a legal, fully valid 60-card TCG deck based on a main attacker archetype.
 
### Rules Validated:
1. Total cards must be exactly **60**.
2. Maximum of **4 copies** of any card with the same name (except Basic Energy).
3. Maximum of **1 ACE SPEC** card per deck.
4. Evolution chain completeness (Basic and Stage 1 pre-evolutions must be present for Stage 1/2 cards).

<!-- notebook cell 28 -->

### Generating Decks for Top Archetypes
We run our deck-building engine for three separate archetypes, printing details of the deck lists and confirmation of their validation status.

<!-- notebook cell 30 -->

---
## Conclusion & Next Steps
 
This EDA sets a rigorous, deduplicated foundation for analyzing the Pokémon TCG card pool. 
 
- Decks built around **Dragon-type Pokémon** (like `Mega Dragonite ex`) benefit from having zero weaknesses, but require complex dual-type energy systems.
- Decks built around **Lightning-type Pokémon** (like `Pikachu ex`) offer high DPE ratios and rapid bench setups.
- Decks built around **Team Rocket Pokémon** benefit from dedicated support like `Team Rocket's Energy` supplying multiple energy types.
 
You can use the `TCGDeckBuilder` class in this notebook to model and simulate the success rate of various deck skeletons. Best of luck in the challenge!
