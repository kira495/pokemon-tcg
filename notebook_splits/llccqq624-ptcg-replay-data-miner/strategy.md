# PTCG replay data miner

> Extracted from `llccqq624__ptcg-replay-data-miner.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG replay data miner

This notebook turns public simulation episodes from
**The Pokémon Company - PTCG AI Battle Challenge Simulation** into analysis-ready
battle data.

It is inspired by Sławek Biel's
["Am I in the top 10% replays yet?"](https://www.kaggle.com/code/slawekbiel/am-i-in-the-top-10-replays-yet),
but the default path here is lighter for PTCG:

- list public episodes for recent submissions through the Kaggle competition API;
- download the selected replay JSON files;
- parse each battle into rows with teams, winner, first player, deck signatures,
  detected archetypes, and card-level deck lists;
- write reusable outputs to `/kaggle/working/`.

The daily PTCG episode datasets can be very large, so this notebook does not
download a 20GB daily replay archive by default. The API route gives a practical
"run it and get battle data" workflow for participants.

<!-- notebook cell 3 -->

## Configuration

Good defaults:

- Leave `SUBMISSION_IDS` empty to use your recent complete submissions.
- Set `TEAM_NAME` if you want opponent and win-rate summaries from your team's
  point of view. If empty, the notebook tries to infer it from your submissions.
- Keep `MAX_REPLAYS_TO_DOWNLOAD` modest while iterating. Replay files can be a
  few MB each.

<!-- notebook cell 5 -->

## Helpers

<!-- notebook cell 7 -->

## List submissions and episodes

This cell uses Kaggle's competition API. On Kaggle, the notebook must be run by
an account that has accepted the competition rules. Locally, it uses your Kaggle
credentials.

<!-- notebook cell 10 -->

## Download replays

<!-- notebook cell 12 -->

## Parse replays into battle tables

<!-- notebook cell 14 -->

## Summary tables

<!-- notebook cell 16 -->

## Quick visuals

<!-- notebook cell 18 -->

## Output manifest
