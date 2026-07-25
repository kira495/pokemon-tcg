# Beginner Guide: From Deck List to First Valid Submission

> Extracted from `andreluizbarbosa__andrehlb-beginner-guide-from-deck-list-to-first.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 2 -->

# Beginner Guide: From Deck List to First Valid Submission

## Pokémon TCG AI Battle Challenge — Simulation

This notebook creates a minimal valid submission package for the Pokémon TCG AI Battle Challenge Simulation competition.

The goal of this first version is not to build the strongest possible agent. The goal is to understand the required submission structure and generate a valid `submission.tar.gz` file.

A valid submission package must include:

```text
submission.tar.gz
├── main.py
├── deck.csv
└── cg/
```

In this notebook:

* `main.py` contains the agent logic.
* `deck.csv` contains the selected 60-card deck.
* `cg/` contains the simulator interface required by the competition environment.

<!-- notebook cell 4 -->

## Compliance and Scope

This notebook uses the official competition resources available inside the Kaggle environment.

The first objective is to create a valid baseline submission package. This notebook does not redistribute competition data, card images, PDFs, logs, or replay files.

The generated submission is intended only for participation in the Pokémon TCG AI Battle Challenge Simulation competition.

At this stage, the notebook does not attempt to optimize the agent. The goal is to verify the required submission structure and create a clean first valid package.
