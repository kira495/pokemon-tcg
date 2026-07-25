# Prvsiyan  Ptcg Rmy Grimmsnarl Replay Hybrid V1

> Extracted from `prvsiyan__ptcg-rmy-grimmsnarl-replay-hybrid-v1.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

<div style="padding: 28px 30px; border-radius: 18px; background: linear-gradient(120deg, #251240, #174c5c 60%, #7a3551); color: #fff;">
<div style="font-size: 12px; letter-spacing: .15em; opacity: .85;">POKÉMON TCG AI BATTLE · PUBLIC REPLAY-HYBRID ENTRY</div>
<h1 style="margin: 9px 0 8px; color: #fff;">Rmy Grimmsnarl Replay Hybrid</h1>
<div style="font-size: 17px; line-height: 1.45; opacity: .95;">A replay-cloned Marnie's Grimmsnarl / Froslass policy, with two narrow visible-board corrections independently validated on held-out public replays.</div>
</div>

This public notebook produces **`submission.tar.gz` inside Kaggle** for the
Pokémon TCG AI Battle competition. It is fully self-contained apart from a
separately public immutable checkpoint and the official competition input.

> **Score discipline.** This notebook does not claim a public score. Its local
> checks validate archive construction and legal execution only. The official
> score is established exclusively after Kaggle completes public competition
> episodes for the exact archive submitted through the competition interface.

<!-- notebook cell 2 -->

## Evidence and design

| Component | Public provenance | Role in this artifact |
|---|---|---|
| Deck and decision traces | 125 completed public replays of the Rmy Grimmsnarl/Froslass ladder deck | Exact 60-card list and replay-only behavioral supervision |
| Policy architecture | [Fishcat's public attention BC notebook](https://www.kaggle.com/code/fishcat37/ptcg-v9-attention-all3d-end-to-end) | Public model architecture and initialization contract |
| Checkpoint | [Public Kaggle dataset](https://www.kaggle.com/datasets/prvsiyan/ptcg-rmy-grimmsnarl-replay-hybrid-weights-v1) | Immutable replay-cloned model with SHA-256 verification |
| Target correction | Replay-disjoint validation | In damage-counter placement, direct-damage targeting, and damage-counter removal, choose the legal visible Pokémon with the lowest remaining HP |
| Punk Up allocation | Replay-disjoint validation | A depth-limited visible-board decision tree for the forced Darkness-energy allocation triggered by Marnie's Grimmsnarl ex |

The base model was trained only on public replay observations, legal option
lists, and public actions. The two corrections are gated to their exact forced
selection contexts; ordinary main actions, setup, search, attachment,
evolution, switching, and attacks remain the neural replay policy.

### Validation, not Elo

The release candidate completed 128 released-engine local games per listed
opponent with no agent exception: 51–77 against the public Nurs Lucario policy,
85–43 against the public Alakazam v8 policy, and 90–38 against the exact public
Great Tusk/Crustle parent. These are diagnostic matchups, not a prediction or
substitute for Kaggle's public rating.

<!-- notebook cell 4 -->

## 1. Materialize the public policy payload

<!-- notebook cell 6 -->

## 2. Build a clean competition archive

<!-- notebook cell 8 -->

## 3. Raw-agent official-engine smoke test

<!-- notebook cell 10 -->

## Submission handoff

This Kaggle execution creates **`/kaggle/working/submission.tar.gz`**. Use the
competition page's **Submit to Competition** control to evaluate that exact
Kaggle-generated file. Keep this notebook public so the public replay
provenance, checkpoint hash, legal target corrections, archive contents, and
raw-engine smoke test are independently reproducible.

### Reproducibility checklist

- [x] Exact 60-card `deck.csv`
- [x] Public-replay behavior-cloning policy and immutable public checkpoint
- [x] Two narrow, described corrections using only visible legal options
- [x] Official competition engine copied into the archive
- [x] Archive membership verified before handoff
- [x] Raw-agent official-engine self-game run in Kaggle
- [x] No private data, hidden-card access, internet, or run-time download
- [x] Official rating left to completed Kaggle competition episodes
