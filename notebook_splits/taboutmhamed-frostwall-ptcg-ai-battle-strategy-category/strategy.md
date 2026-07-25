# FrostWall — PTCG AI Battle (Strategy Category)

> Extracted from `taboutmhamed__frostwall-ptcg-ai-battle-strategy-category.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# FrostWall — PTCG AI Battle (Strategy Category)
**A Mega Abomasnow ex tank deck driven by a safety-first, two-layer agent: a robust heuristic + belief-aware ISMCTS, with an optional learned value head.**

This notebook is self-contained: it loads the engine, writes the deck, analyses consistency and the card pool, runs self-play validation **and a 3-way search ablation**, optionally trains the value head, then packages `submission.tar.gz`. No submission is consumed by running it.

<!-- notebook cell 2 -->

## 1 · Setup — load the engine and card data

<!-- notebook cell 4 -->

## 2 · The deck — FrostWall decklist & legality checks
Win condition: out-tank the prize race with a 350-HP Mega Abomasnow ex wall (Frost Barrier: 200 damage, then −30 taken next turn) backed by Kyogre as a 1-prize closer. Maximum Belt (ACE SPEC) lifts 200 → 250 to break opposing ex.

<!-- notebook cell 6 -->

## 3 · Consistency — opening hand math on the real list
We tune to **10 Basics** to keep the mulligan rate competitive while limiting the number of multi-prize liabilities the opponent can pick off.

<!-- notebook cell 8 -->

## 4 · Card-pool context
Why Mega Abomasnow ex: it pairs an elite HP wall with a full-heal reset (Wally's Compassion), and Kyogre adds a cheap 1-prize attacker so we don't only feed 3-prize Mega ex KOs. Raw damage-per-energy favours conditional attackers; we compete on the durability axis instead.

<!-- notebook cell 10 -->

## 5 · The agent (identical to the submitted `main.py`)
Layer 0 is a typed, crash-proof heuristic. Layer 1 is **Single-Observer ISMCTS** (Cowling, Powley & Whitehouse 2012) over the engine's forward model (`search_begin`/`search_step`): each iteration re-determinizes the hidden state and accumulates statistics per *determinization-invariant move*, which mitigates the *strategy fusion* of plain determinized rollouts. A **transposition table** (keyed by the visible board) merges the many action orderings a turn permits, and **progressive widening** expands the best moves first. Each determinization is **belief-sampled** for the opponent (biased by their revealed board), and the rollout includes one **opponent reply** (depth-2, `OPP_REPLY_PLIES`) so the search avoids leaving our wall in return-KO range. It re-ranks only the **same legal options** Layer 0 trusts, and cascades (ISMCTS → PIMC-1 → heuristic) on any error or time-out.

<!-- notebook cell 12 -->

## 6 · Validation & 3-way ablation (self-play)
We check the agent never crashes, beats a random policy decisively, and run a **3-way ablation** — heuristic vs PIMC-1 vs ISMCTS, in mirror matches — to measure exactly how much each search layer adds.

<!-- notebook cell 15 -->

## 7 · (Optional) learned value head — AlphaZero-lite
Self-play labels each visited board with the game's final outcome; a tiny tanh model regresses board features to that value and, once trained, **replaces the heuristic at ISMCTS leaves**. Inference is pure-Python (weights in JSON) so it ships with the agent. Default `TRAIN=False`; flip it on Kaggle to train and auto-ship `value_weights.json`.

<!-- notebook cell 17 -->

## 8 · Package the submission
