# Pokémon TCG AI research workspace

## Workspace layout

- `notebook_splits/` — normalized code and strategy text from Kaggle notebooks;
- raw Kaggle `.ipynb`/`.py` downloads — local inputs that are not tracked in
  this repository;
- `docs/insights/` — human-readable Kaggle and Discord findings;
- `legacy/research/discord/exports/` — raw Discord channel exports;
- `legacy/research/discord/analysis/` — structured Discord findings and message ledger;
- `legacy/research/deck_corpus/` — historical Limitless acquisition tooling;
- `legacy/research/notebook_corpus/` — historical notebook normalization tooling;
- `scripts/` — repeatable project development and validation commands.

## Rebuild the normalized notebook corpus

Choose a new output directory because the splitter deliberately refuses to
overwrite existing results. Supply the directory containing the local raw
downloads; those inputs are not part of the checked-in workspace:

```bash
python3 legacy/research/notebook_corpus/split_notebooks.py <raw-notebook-dir> \
  --output-dir notebook_splits_new
```

The splitter parses downloaded code but never executes it.

## Rebuild the Discord analysis

```bash
python3 legacy/research/discord/analyze.py legacy/research/discord/exports \
  --our-technique "lexicographic action keys" \
  --our-technique "priority tuples"
```

Discord conclusions are based on self-reported/community evidence and remain
limited by the completeness of the supplied export.
