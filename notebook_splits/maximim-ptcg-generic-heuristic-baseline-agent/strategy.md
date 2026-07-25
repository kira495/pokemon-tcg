# PTCG AI Battle — Generic Heuristic Baseline Agent

> Extracted from `maximim__ptcg-generic-heuristic-baseline-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle — Generic Heuristic Baseline Agent

A **deck-agnostic** rule-based agent for the Pokémon TCG AI Battle Challenge.
Instead of hard-coding one deck's card IDs, it reads the engine card database
(`all_card_data`, `all_attack`) and plays the fundamentals on any legal deck:

* build the bench with Basic Pokémon, evolve when possible;
* concentrate energy on the active attacker;
* attack with the highest-value move, prioritising knockouts and type weakness;
* retreat only when the active cannot attack and a better attacker is benched.

It is engineered to be **safe**: every decision falls back to a guaranteed-legal
selection (so it never raises an engine error), and a per-turn action cap
guarantees the turn ends well within the 10-minute match clock.

Local self-play (this deck): **92.7%** win rate vs the official random agent over
300 games (278-22), 0 errors, 0 timeouts; ~50% mirror. On a different deck (a
public Mega Lucario list) it still wins ~70% vs random with 0 errors — the
deck-agnostic, never-throw design holds. Treat this as a clean starting point to
extend with deck-specific logic or search.

<!-- notebook cell 2 -->

## 1. Deck list

<!-- notebook cell 4 -->

## 2. The agent (`main.py`)

<!-- notebook cell 6 -->

## 3. Bundle the official SDK and build `submission.tar.gz`

<!-- notebook cell 8 -->

## 4. Self-play sanity check vs the official random agent
