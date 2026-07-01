# Kaggle Reference Agents

This folder contains copied Kaggle rule-based agents and decks for local evals.
They are intentionally isolated from `src/pokemon_tcg_ai` so competition sample
code can be useful without shaping the core architecture.

The sample agents import `cg.api`. This repo provides a small compatibility
shim in `cg/api.py` so the notebook agents can run against Kaggle environment
observations without making the core `pokemon_tcg_ai` package depend on their
helper API.
