# Pokémon TCG AI Battle — Beginner Diary (Day 1)

> Extracted from `kokinnwakashuu__ptcg-diary-day1.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle — Beginner Diary (Day 1)

A short log of how I started this competition: load the official engine, benchmark a random agent, then build a simple Lucario rule-based bot and sanity-check it.

Submission format: `submission.tar.gz` with `main.py`, `deck.csv`, and `cg/`. The agent returns indices of legal moves — a neural net is not required.

<!-- notebook cell 2 -->

## Load the game engine

<!-- notebook cell 4 -->

## Random agent baseline

The official sample picks random legal moves. I use a small `run_game` loop (pattern inspired by [arnabselfplay's engine notebook](https://www.kaggle.com/code/arnabselfplay/cabt-engine-bring-up-self-play-v5-agent)).

<!-- notebook cell 6 -->

## Lucario rule-based agent

Strong public notebooks on this competition often use a Mega Lucario ex deck and score each legal `option`, then pick the highest. Below is my own rule-based policy (forward search off here for speed).

<!-- notebook cell 9 -->

## Quick validation

Before any leaderboard submit: zero engine errors in mirror games, and at least ~80% win rate vs the random baseline.

<!-- notebook cell 11 -->

## Day 1 done

- Engine loads on Kaggle
- Random baseline runs
- Rule-based Lucario agent passes a small local gate

**Day 2:** collect teacher trajectories and start imitation learning.

**References:** [Competition rules](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/rules) · [Official sample](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle/data) · [arnabselfplay harness](https://www.kaggle.com/code/arnabselfplay/cabt-engine-bring-up-self-play-v5-agent)
