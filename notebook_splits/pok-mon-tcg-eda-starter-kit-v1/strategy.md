# Pok Mon Tcg Eda Starter Kit V1

> Extracted from `pok-mon-tcg-eda-starter-kit-v1.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 2 -->

## Executive Summary
This notebook performs Exploratory Data Analysis (EDA) on the official Pokémon TCG AI Battle Challenge card pool. By cleaning string-based stats (HP, Damage, Cost) and visualizing distributions, we identify key strategic insights:

- Card Composition: The pool is dominated by specific "Trainer's Pokémon" variants and Tera types, influencing deck consistency.
- Stat Correlations: A clear trade-off exists between HP (Durability) and Damage Output, helping distinguish "tanks" from "glass cannons."
- Efficiency: Analyzing energy cost proxies reveals high-damage, low-cost attacks essential for fast-paced AI agents.

<!-- notebook cell 3 -->

## Load and Inspect Card Data

Use pandas to load the English card data. This allows you to filter cards for your deck strategy.

<!-- notebook cell 5 -->

## Create Your deck.csv
You must select exactly 60 Card IDs.  You can save this list directly from the notebook.

<!-- notebook cell 7 -->

## Write the main.py Agent
The core logic resides in main.py. The agent must define an agent(obs_dict, config) function.

Deck Selection Phase: If obs_dict['step'] == 0, return your list of 60 Card IDs. 
Game Play Phase: Return a list containing the index of the action you want to take from obs_dict['legalMoves'].

<!-- notebook cell 9 -->

## Package and Submit
Kaggle requires a .tar.gz file containing main.py, deck.csv, and the cg engine folder.

<!-- notebook cell 11 -->

## EDA Ideas for Pokémon TCG Card Data

<!-- notebook cell 12 -->

### 1. Data Cleaning & Plot 1: Category Distribution
This code cleans the HP column and filters out non-Pokémon cards to ensure the chart renders correctly.

<!-- notebook cell 14 -->

### 2. Plot 2: HP vs. Damage (Scatter Plot)
This code specifically isolates Pokémon cards, cleans the Damage column by removing non-numeric characters (like [Tera] or +), and converts them to numbers before plotting.

<!-- notebook cell 16 -->

### 3. Top 10 Most Common Card Categories
Since your dataset has many specific sub-categories (e.g., "Trainer's Pokémon（Hop）"), this bar chart highlights the dominant card types to help you decide if you should build around popular mechanics or niche strategies.

<!-- notebook cell 18 -->

## 4. Energy Cost vs. Damage Efficiency
This plot analyzes the "Cost" column. Since costs might be strings (e.g., "FireFire" or "1"), this code counts the length of the cost string as a proxy for energy required, then compares it to damage to find efficient attacks.

<!-- notebook cell 20 -->

### 5. HP vs. Damage Scatter Plot
