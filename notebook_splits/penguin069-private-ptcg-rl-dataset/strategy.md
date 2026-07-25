# 🗂️ PTCG Episode Parser — Pre-parse Replays to a Dataset

> Extracted from `penguin069__private-ptcg-rl-dataset.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 🗂️ PTCG Episode Parser — Pre-parse Replays to a Dataset
**CPU only — no GPU needed**

This notebook does the expensive one-time work of turning raw episode replay JSONs into
training-ready samples, then writes them to disk as compressed shards. Commit this
notebook and publish its output as a Kaggle Dataset; attach that dataset to the
**training notebook** so it never has to re-parse raw JSON again.

Why a separate notebook:
- Parsing all ~108K files sequentially took ~2.4-2.9 hours (measured from logs).
- This notebook parallelizes parsing with `ProcessPoolExecutor` across all available CPUs.
- It interleaves files across all dates (not just date-order-first) so any memory-driven
  cutoff still yields a representative cross-section of the full date range.
- It streams parsed samples to disk in shards, capped by *measured* RSS memory rather than
  a guessed sample count, since samples-per-file varies a lot across dates (~32 to ~49+).

> **Kaggle Datasets Required**: Add `pokemon-tcg-ai-battle`, plus the daily episode datasets
> (e.g. `pokemon-tcg-ai-battle-episodes-20260616` ... `20260705`)

<!-- notebook cell 7 -->

## Parse Episodes (parallel, sharded to disk, RAM-capped)
Parses all discovered episode files using a `ProcessPoolExecutor` across all available CPUs,
writing samples to compressed shard files as it goes. Stops early if measured process RSS
memory approaches the configured budget, since samples-per-file varies significantly by date
and a fixed sample-count cap would be a guess rather than a real constraint.

<!-- notebook cell 10 -->

## Sanity Check
Quick spot-check of a few samples before committing this notebook and publishing its
output as a dataset. Confirms shapes look reasonable and shards load back correctly.
