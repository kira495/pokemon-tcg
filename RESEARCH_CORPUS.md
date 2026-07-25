# Pokémon TCG AI research workspace

## Workspace layout

- `notebook_splits/` — normalized code and strategy text from Kaggle notebooks;
- `legacy/kaggle_downloads/` — untouched original `.ipynb` and `.py` downloads;
- `insights/` — human-readable general and Discord findings;
- `scripts/discord/exports/` — raw Discord channel exports;
- `scripts/discord/analysis/` — structured Discord findings and message ledger;
- `scripts/` — reusable local processing utilities.

## Rebuild the normalized notebook corpus

Choose a new output directory because the splitter deliberately refuses to
overwrite existing results:

```bash
python3 scripts/split_kaggle_notebooks.py legacy/kaggle_downloads \
  --output-dir notebook_splits_new
```

The splitter parses downloaded code but never executes it.

## Rebuild the Discord analysis

```bash
python3 scripts/analyze_discord_insights.py scripts/discord/exports \
  --our-technique "lexicographic action keys" \
  --our-technique "priority tuples"
```

Discord conclusions are based on self-reported/community evidence and remain
limited by the completeness of the supplied export.
