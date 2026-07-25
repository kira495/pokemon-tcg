# PTCG AI Battle — Crustle / Great Tusk Library-Out

> Extracted from `prvsiyan__ptcg-tusk-crustle-library-out-public.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle — Crustle / Great Tusk Library-Out

## Transparent public baseline, packaged for Kaggle-native evaluation

This notebook builds **`submission.tar.gz`** in Kaggle for Pokémon TCG AI
Battle. It reproduces the public rule agent from
[SOUTA Sakurai's *Max Elo: 1208* notebook](https://www.kaggle.com/code/soutasakurai/max-elo-1208-libraryout-w-crustle-great-tusk),
with direct source attribution and byte-level checks.

The strategy combines three compatible routes:

1. Great Tusk's Library-Out pressure, amplified by Explorer's Guidance;
2. Crustle and Neutralization Zone as a non-ex wall against prize-heavy lines;
3. targeted disruption, recovery, and a small emergency attacker package.

The public source claims a peak Elo of 1208. That is provenance—not a promise
about this notebook's future rating. The only score evidence is a completed
official Kaggle evaluation after the archive below is submitted through the
competition UI.

<!-- notebook cell 3 -->

## Package only the entrypoint, deck, and official competition engine

<!-- notebook cell 5 -->

## Raw-agent official-engine smoke test

<!-- notebook cell 7 -->

## Submission handoff

The reproducible archive is now at **`/kaggle/working/submission.tar.gz`**.
Use the competition page's **Submit to Competition** control to create an
official evaluation for that exact Kaggle-generated archive. This notebook
does not claim a leaderboard score in advance.

### Reproducibility

- exact public-source `main.py` and 60-card deck, SHA-256 checked;
- official `cg` engine copied from the competition input;
- archive membership checked before handoff;
- raw-agent official-engine smoke test run in the notebook;
- no internet, hidden-card information, private weights, or external runtime
  dependencies.
