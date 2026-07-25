# Abomasnow/Kyogre Setup-First Agent Strategy

> Extracted from `pokemon-strategy-abomasnow-kyogre-report.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Abomasnow/Kyogre Setup-First Agent Strategy

This notebook supports the Kaggle Writeup for the Pokémon TCG AI Battle Challenge Strategy category. It loads the official card data, summarizes the submitted deck, and records the Simulation iteration path that led to the current rule-based policy.

<!-- notebook cell 7 -->

## Strategic interpretation

The agent deliberately favors reliability over cleverness: establish Snover, find Mega Abomasnow ex, attach Water Energy, and only then convert setup into prize pressure. The rule that mattered most was not a complicated combo; it was preventing attacks from ending the turn before useful setup actions were played.

<!-- notebook cell 9 -->

## Limitations

The current policy is still heuristic. It does not calculate exact knockout math, prize-race value, remaining Water Energy, deck-out risk from Hammer-lanche, or matchup-specific retreat choices. These are the natural next features for a v5 evaluator.
