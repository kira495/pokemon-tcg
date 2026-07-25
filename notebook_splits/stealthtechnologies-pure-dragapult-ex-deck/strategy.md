# Stealthtechnologies  Pure Dragapult Ex Deck

> Extracted from `stealthtechnologies__pure-dragapult-ex-deck.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

Pure Dragapult ex Spread Deck — Rule-Based Agent
================================================
pattern: Phantom Dive (200 to the opponent's Active + 6 damage counters
spread on their Bench), 

Decision model: score every legal option for the current SelectContext and play
the highest. Higher score = "do this earlier in the turn" (evolve/abilities high,
attack last). Everything is wrapped in try/except so the agent ALWAYS returns a
legal selection

Energy (the key fix): attachment is TYPE-AWARE. The Dragapult line attacks for
(one Fire + one Psychic), so we only ever attach a type the Pokémon still
needs and never waste an attachment on a redundant/irrelevant type.

Card stats/costs are taken from the engine (card_table / live Pokemon.energies).
