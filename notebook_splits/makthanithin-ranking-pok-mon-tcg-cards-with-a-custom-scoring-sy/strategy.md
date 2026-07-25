# Pokémon TCG AI Battle: Card Strength Ranking Engine

> Extracted from `makthanithin__ranking-pok-mon-tcg-cards-with-a-custom-scoring-sy.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 2 -->

# Pokémon TCG AI Battle: Card Strength Ranking Engine

This notebook analyzes Pokémon TCG cards from the competition dataset and builds a custom ranking system to identify strong cards based on HP, Damage, and Energy Efficiency.

<!-- notebook cell 13 -->

# Top Pokémon Cards by Nithin Score

This notebook creates a custom ranking score using:

- HP
- Damage
- Retreat Cost

Formula:

Nithin_Score = (HP × 0.4) + (Damage × 0.5) − (Retreat × 15)

This helps identify high-value cards with strong battle potential.

<!-- notebook cell 16 -->

## Statistical Summary

Let's examine the overall distribution of card attributes in the Pokémon card pool.

<!-- notebook cell 18 -->

## Relationship Between HP and Damage

This chart helps visualize whether high-HP cards also tend to have higher attack damage.

<!-- notebook cell 20 -->



<!-- notebook cell 21 -->

## Key Findings

- Mega Dragonite ex achieved the highest Nithin Score.
- High damage contributes heavily to the final score.
- Retreat cost reduces overall card efficiency.
- Several Mega Pokémon dominate the top rankings.
