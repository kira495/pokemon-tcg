# PTCG Replay Triage Starter

> Extracted from `rurururumi__ptcg-replay-triage-starter.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG Replay Triage Starter

Live LB movement is noisy, so I usually look at public replays as debugging data.

This notebook turns public episode JSON files into small review tables:
- broad visible archetype
- visible attacks
- final board summary
- manual loss-label columns

It is meant as a starter table for reviewing repeated loss patterns, not as an automatic deck evaluator.

All features here come from visible public replay JSON only. Hidden cards, private deck notes, and exact rule weights stay out of this notebook.

<!-- notebook cell 2 -->

## Load public episodes

Attach a public daily episode dataset, or upload replay JSON files as an input dataset.

The small `episodes-index` dataset only contains `manifest.csv`; it is useful for finding daily dataset slugs, but it does not contain replay JSON files by itself.

This notebook reads a capped sample of replay JSON files so it can run quickly in a public Kaggle Notebook.

<!-- notebook cell 4 -->

## Extract visible replay features

The parser keeps player 0 and player 1 separate. This matters because both players can expose cards from different archetypes in the same replay.

<!-- notebook cell 6 -->

## Broad archetype buckets

These are broad visible-card hints. Edit this map for your own review.

<!-- notebook cell 8 -->

## Build review tables

The main table is one row per episode. The archetype and attack tables are quick summaries for scanning.

<!-- notebook cell 11 -->

## Manual loss labels

The exported template leaves the final loss label manual. These labels are usually enough for quick review:

- setup miss
- tempo loss
- no backup attacker
- bench-snipe collapse
- wrong target priority
- resource exhaustion
- deck-out / low-deck risk
- probably variance

After labeling a few losses, I test one narrow local change at a time instead of reacting to a single replay.

This notebook only uses public replay information. Exact deck choices, rule weights, and matchup notes can stay in a separate private review sheet.

<!-- notebook cell 12 -->

## Export CSVs
