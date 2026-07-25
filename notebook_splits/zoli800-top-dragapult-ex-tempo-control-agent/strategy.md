# Dragapult ex Tempo Control Agent

> Extracted from `zoli800__top-dragapult-ex-tempo-control-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Dragapult ex Tempo Control Agent

This public notebook builds a complete code-submission artifact for the Pokemon TCG AI Battle Simulation. The agent is a general-purpose rule based Dragapult ex tempo-control policy, not a one-opponent counter.

Design notes:

- Use the proven Dragapult core: 4 Dreepy, 4 Drakloak, 3 Dragapult ex, 2 Rare Candy.
- Add tempo disruption with 4 Crushing Hammer, Budew item lock, Unfair Stamp, and Boss's Orders.
- Build attackers with Buddy-Buddy Poffin, Ultra Ball, Poke Pad, Brock, Lillie, and Crispin.
- Prioritize early Phantom Dive pressure while keeping search and discard scoring hand-aware.

The notebook writes `main.py`, writes `deck.csv`, copies the official `cg` SDK from the competition input, and packages `submission.tar.gz`.
