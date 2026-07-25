# ⚡ PTCG AI Battle — Public Replay Clone (Rocket Spidops)

> Extracted from `prvsiyan__ptcg-rocket-replay-clone-public-0722.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# ⚡ PTCG AI Battle — Public Replay Clone (Rocket Spidops)

## A reproducible, Kaggle-native ladder candidate

This notebook builds **`submission.tar.gz` inside Kaggle** for the Pokémon TCG AI Battle competition. It is a transparent behavioral clone of a currently public high-ladder Team Rocket Spidops deck:

| Ingredient | Public provenance | How it is used |
|---|---|---|
| Rocket-Spidops 60-card list | Completed public replays from the current public ladder | Exact deck reconstruction |
| Decision policy | 239 completed public replays from the current 1161.9-rated Rocket submission | Replay-disjoint behavior cloning |
| Policy checkpoint | [Public Kaggle dataset](https://www.kaggle.com/datasets/prvsiyan/ptcg-rocket-replay-clone-weights-v1) | Immutable model file with a verified SHA-256 |
| Policy architecture | [Fishcat's public attention BC notebook](https://www.kaggle.com/code/fishcat37/ptcg-v9-attention-all3d-end-to-end) | Public initialization and feature contract |
| Execution environment | Official competition input | The official `cg` simulator is copied directly into the archive |

The policy observes only the legal state and option list exposed by the official engine. It does not use internet access, hidden opponent cards, private datasets, or external weights at execution time.

> **Score discipline:** local replay-cloning and simulator matches are diagnostic evidence, not a leaderboard result. The notebook makes no score promise; the public score is established only by completed official Kaggle episodes after the archive is submitted from Kaggle's **Submit to Competition** flow.

<!-- notebook cell 2 -->

## Why this candidate

The current field is no longer well represented by a single old control deck. The source Rocket submission has a live public rating above 1100, so this notebook reconstructs its **deck and publicly observable decision behavior** rather than assuming a historical notebook title proves current strength.

The exported entrypoint uses two layers:

1. a public-replay behavior-cloning model to rank only legal actions; and
2. a short, legal forward lookahead at main-action decisions, bounded by time, candidates, and depth. If that optional lookahead is unavailable, the replay policy remains a complete fallback.

The artifact below is immutable: embedded source files and the separately public checkpoint are verified, packaged, checked, and smoke-tested in the same Kaggle execution that creates the competition archive.

<!-- notebook cell 4 -->

## 1. Materialize the public-policy payload

<!-- notebook cell 6 -->

## 2. Build a clean competition archive

Only the competition entrypoint, deck, public policy files, model checkpoint, and the official engine are packaged. Python caches and notebook build by-products are deliberately excluded.

<!-- notebook cell 8 -->

## 3. Raw-agent official-engine smoke test

<!-- notebook cell 10 -->

## Submission handoff

The notebook has created **`/kaggle/working/submission.tar.gz`**. Use the competition page's **Submit to Competition** control to evaluate that exact Kaggle-generated file. Keep this notebook public so the deck, policy architecture, public replay provenance, and packaging checks remain reproducible.

### Reproducibility checklist

- [x] Exact 60-card `deck.csv`
- [x] Public-replay decision policy embedded in the notebook and checkpoint loaded from a public Kaggle dataset
- [x] Official competition engine included in the archive
- [x] Archive membership checked before submission
- [x] Raw-agent official-engine smoke game run in Kaggle (matches competition execution mode)
- [x] No private data, hidden-card access, internet, or external run-time download
- [x] Official rating left to completed Kaggle competition episodes
