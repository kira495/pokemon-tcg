# PTCG AI Battle — Ensemble-PIMC + MCTS Agent

> Extracted from `maximim__ptcg-ensemble-pimc-mcts-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle — Ensemble-PIMC + MCTS Agent

A search agent built on the official forward model (`search_begin`/`search_step`).
On high-impact MAIN decisions it runs an **ensemble of determinized MCTS**
searches: each determinization samples the hidden state (our deck/prize split; a
mirror prior for the opponent), runs UCT with **F0-heuristic-guided rollouts** at
the leaves, and the root action is chosen by aggregated visit counts. Every other
decision — and any search failure or low banked time — falls back to a robust,
deck-agnostic heuristic (`heuristic.py`, the F0 baseline).

**Why this approach** (see the research): with a forward model provided and a
tight per-move clock, determinization/PIMC + MCTS is the state-of-the-art fit for
imperfect-information card games — anytime, no offline solve, and the ensemble of
determinizations mitigates strategy fusion.

**Measured:** beats the F0 heuristic ~58% over 512 self-play games (p<0.001),
with 0 engine errors and 0 timeouts. Shipping config: 10 determinizations × 80
sims, 1.5s/decision, rollout depth 24, with a banked-time safety floor.

Files written below: `heuristic.py` (fallback), `main.py` (the agent),
`deck.csv` (60 card IDs). The submission bundles these plus the `cg/` SDK.

<!-- notebook cell 2 -->

## 1. Deck list

<!-- notebook cell 4 -->

## 2. Fallback heuristic (`heuristic.py`)

<!-- notebook cell 6 -->

## 3. Search agent (`main.py`)

<!-- notebook cell 8 -->

## 4. Bundle the official SDK and build `submission.tar.gz`

<!-- notebook cell 10 -->

## 5. Self-play sanity check vs the official random agent
