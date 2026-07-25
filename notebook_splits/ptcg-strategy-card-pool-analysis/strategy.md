# PTCG AI Battle Challenge — Strategy Card Pool Analysis

> Extracted from `ptcg-strategy-card-pool-analysis.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle Challenge — Strategy Card Pool Analysis

**Competition:** [The Pokémon Company - PTCG AI Battle Challenge Strategy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy)

This notebook is an analytical foundation for a Strategy Category writeup. It:
1. Maps the competition card pool into usable game features
2. Scores cards for deck-building heuristics (damage efficiency, stage cost, retreat, support density)
3. Frames agent design hypotheses that the Simulation Category agent can be built around

> **Reminder:** Strategy Category entry requires a parallel Simulation Category agent. The final judged deliverable is a ≤2000-word Kaggle Writeup (Model 70% / Deck 20% / Report 10%).

<!-- notebook cell 2 -->

## 0. Setup

<!-- notebook cell 4 -->

## 1. Load competition card data

Kaggle competition inputs live under `/kaggle/input/competitions/<slug>/`. We keep a local fallback for development.

<!-- notebook cell 6 -->

## 2. Deduplicate cards vs attacks

Pokémon with multiple attacks appear as multiple rows. Card-level stats (HP, stage, type) must use **one row per Card ID**; attack-level stats keep all rows.

<!-- notebook cell 8 -->

## 3. Card-pool overview

Understanding density of Basics / evolutions / trainers is the first constraint on both deck construction and agent search space.

<!-- notebook cell 11 -->

## 4. Attack parsing — damage efficiency features

Damage strings include flat values (`120`), multipliers (`30×`), and conditionals. For strategy heuristics we extract a numeric base where possible and count energy symbols in the cost.

<!-- notebook cell 14 -->

## 5. Weakness matrix — matchup priors

A simple type-advantage prior helps deck choice and agent value estimates before deep simulation.

<!-- notebook cell 16 -->

## 6. Evolution lines & stage pressure

Stage 2 lines need more setup cards and turns. For an AI agent under a 10-minute match clock, setup-heavy lines increase action branching and time risk.

<!-- notebook cell 18 -->

## 7. Trainer toolkit density

Supporters / Items / Tools / Stadiums define consistency. A Strategy report should explain which consistency pieces the agent relies on.

<!-- notebook cell 20 -->

## 8. Card scoring heuristic for deck shortlists

A lightweight score combining HP, best flat damage, energy efficiency, and retreat. This is **not** the competition metric — it is a reproducible shortlist for human/agent deck search.

<!-- notebook cell 23 -->

## 9. Strategy hypotheses for the AI Training Agent

These hypotheses are intended to guide Simulation Category design and the Strategy Writeup.

### H1 — Prefer low-setup attackers under match-time pressure
Matches cap at **10 minutes**. Setup-heavy Stage 2 lines expand the action tree and raise timeout risk. Prioritize Basic / Stage 1 attackers with competitive DPE unless simulation proves Stage 2 EV is higher.

### H2 — Deck = search policy constraints
The deck is not only a card list; it constrains the MDP. High Supporter/Item density increases the frequency of “useful” actions the agent can take from bad states (mulligan-like recoveries, energy acceleration, draw).

### H3 — Explicit matchup priors beat tabula rasa early
Use type weakness frequencies and prize-race proxies (ex HP, KO thresholds) as rollouts / heuristic priors before (or alongside) learned value functions.

### H4 — Evaluate stability, not peak
Judging emphasizes consistency across initial states and matchups. Report mean win rate **and** variance across seeds / opening hands / opponent archetypes.

### H5 — Avoid overfit to a single opener
Strategies that only win with a perfect Active Basic + energy curve will score poorly on Model Score even with a strong ladder peak.

---

### Suggested Writeup outline (≤2000 words)
1. **Problem framing** — partial observability, branching, time limit
2. **Deck concept** — archetype, win condition, key cards + why
3. **Agent architecture** — search / RL / heuristics / hybrids
4. **Experiments** — ablations, matchup matrix, stability metrics
5. **Failure modes** — what the agent still mishandles
6. **Figures** — reuse charts from this notebook + Simulation logs

<!-- notebook cell 24 -->

## 10. Export artifacts for the Writeup / agent pipeline
