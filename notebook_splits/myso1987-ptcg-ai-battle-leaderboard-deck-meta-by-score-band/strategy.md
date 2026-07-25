# PTCG AI Battle — Leaderboard Deck Meta by Score Band

> Extracted from `myso1987__ptcg-ai-battle-leaderboard-deck-meta-by-score-band.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle — Leaderboard Deck Meta by Score Band


This notebook provides an aggregate snapshot of deck archetypes on the public
leaderboard for **The Pokémon Company - PTCG AI Battle Challenge Simulation**.
It is designed to be refreshed every other day. Using public-safe submission
and replay data, it identifies at most one deck per leaderboard team and reports
the ten most common archetypes in each 100-point score band from `500–599`
through `1100+`, a complete ranking across all included score bands, and a
cross-band heatmap of the twenty most-used archetypes.

### Collection modes

- **score-band stratified sample** — Recommended for routine analysis. It
  collects up to the configured number of teams from each score band (100 per
  band by default), reducing runtime and the likelihood of Kaggle API rate
  limits while keeping coverage balanced across score bands.
- **full leaderboard** — Attempts to collect every eligible leaderboard team.
  It provides the broadest possible coverage, but requires many more API calls,
  can take several hours, and is more likely to encounter HTTP 429 rate limits.

Both modes visit score bands in round-robin order, so an interrupted run does
not collect only the highest or lowest score bands first.

### How these results can be used

Because new submissions begin at a score of 600, the `600–699` band provides a
practical starting point for understanding the initial competitive environment.
Participants can use these results to build decks and refine AI strategies for
the archetypes they are most likely to encounter. As their score increases, they
can review their current and next-higher score bands to prioritize matchups,
adjust card choices, and improve battle logic.

The results are a metagame snapshot for each score band. They do not directly
measure deck strength, win rate, or causal performance.

### What is published

Only aggregate tables, charts, coverage statistics, and an aggregate error
summary are written to `/kaggle/working`. Team names, team IDs, submission IDs,
episode IDs, raw replay files, full deck lists, and card-ID sequences are not
displayed or included in the saved outputs.

### Unit of analysis

Each leaderboard team contributes at most one deck. If a team has several
leaderboard-eligible submissions, the notebook selects the public submission
whose score is closest to the team's current leaderboard score. A recent
completed public episode is then used to recover the submitted 60-card deck.

### Collection coverage and denominators

For every score band, the notebook reports the leaderboard team count, decks
retrieved, decks not retrieved, HTTP 429 skips, and successfully classified
decks. All Kaggle API requests are spaced at least one second apart. An HTTP 429
response is not retried; the affected item is counted as not retrieved.

Deck-usage percentages use **successfully classified teams in the score band**
as their denominator. Retrieval and classification coverage are shown alongside
the results. Archetype shares are suppressed when fewer than three teams are
classified in a score band.

### Attribution

The replay acquisition and deck-extraction approach was informed by
[PTCG Replay Data Miner](https://www.kaggle.com/code/llccqq624/ptcg-replay-data-miner).

<!-- notebook cell 2 -->

## 0. Setup and requirements

Before running:

1. Join the competition and accept its rules.
2. Add the competition data as a Notebook input so `EN_Card_Data.csv` is available.
3. Turn **Internet on** in Notebook settings.
4. Never paste an API token into a public cell. Use Kaggle's authenticated
   runtime or Kaggle Secrets if credentials are required.

The simulation endpoints used below require a recent Kaggle SDK. On a fresh
session, run this installation cell before importing `kaggle`.

<!-- notebook cell 6 -->

Choose one collection mode below. `score-band stratified sample` limits
each score band to a configurable number of teams and is the recommended
default. `full leaderboard` attempts every eligible leaderboard team and can
take several hours because of API pacing and cooldowns.

<!-- notebook cell 8 -->

## 2. Archetype rules

Rules are evaluated from top to bottom. Put specific hybrid archetypes before
broader single-card rules. Add new marker cards here as the field changes.

<!-- notebook cell 10 -->

## 3. Shared helpers

<!-- notebook cell 12 -->

## 4. Card reference data

<!-- notebook cell 14 -->

## 5. Fetch the public leaderboard

<!-- notebook cell 16 -->

## 6. Select one active submission per team

A simulation team can have multiple leaderboard-eligible submissions. The
public submission whose score is closest to the team's current leaderboard
score is used as the best available match.

All API endpoints share a fixed one-second request pacer. An HTTP `429` response
is not retried: that team is skipped for the affected collection stage and is
reported as missing in the aggregate coverage table. A temporary daily
checkpoint lets an interrupted run resume without repeating successful calls.
The checkpoint stays outside `/kaggle/working` and is deleted after a successful
run.

<!-- notebook cell 18 -->

## 7. Recover submitted decks from public episodes

Replay files are processed in a temporary directory and deleted at the end of
the run. No raw replay is written to the published output directory.

<!-- notebook cell 20 -->

## 8. Classify deck archetypes

<!-- notebook cell 22 -->

## 9. Overall and score-band archetype rankings

<!-- notebook cell 24 -->

## 10. Methodology and limitations

- **Request pacing:** all Kaggle API request start times are spaced at least one
  second apart through one shared pacer.
- **HTTP 429 policy:** an HTTP 429 response is not retried. The affected team is
  skipped for that collection stage and counted in `http_429_skipped_teams`.
  If the leaderboard request itself returns HTTP 429, the run stops because a
  trustworthy score-band denominator cannot be calculated.
- **Score timing:** score bands use the leaderboard snapshot taken when this
  notebook runs. A replay may have been played before that snapshot.
- **Submission matching:** when several active submissions exist, the closest
  public score is used as a practical matching heuristic.
- **Replay availability:** each team needs at least one accessible completed
  public episode. Missing or malformed replays reduce retrieval coverage.
- **Retrieval denominator:** `leaderboard_teams` is the total team count in the
  score band. `decks_retrieved` and `decks_not_retrieved` show collection
  completeness, with HTTP 429 skips reported separately.
- **Rule-based labels:** archetypes are assigned by ordered marker-card rules.
  New or hybrid lists may fall back to `Other / <main Pokémon>` or be mislabeled.
- **Usage denominator:** usage is calculated among classified teams, not all
  leaderboard teams. Retrieval and classification coverage are both reported.
- **Small groups:** archetype shares are suppressed when fewer than
  `MIN_CLASSIFIED_TEAMS_TO_PUBLISH` teams are classified in a score band.
- **Interpretation:** this is a metagame snapshot, not a measurement of deck
  strength, win rate, causal performance, or the full submitted field.
- **API stability:** the competition API and replay schema may change while the
  competition is active.

The notebook accesses only Kaggle's public-safe leaderboard, submission, episode,
and replay interfaces. It intentionally publishes aggregate results only.

<!-- notebook cell 25 -->

## 11. Visualization and aggregate outputs

<!-- notebook cell 28 -->

## 12. Publication and daily scheduling checklist

Before publishing a version:

1. Choose `RUN_MODE = "score-band stratified sample"` for the recommended bounded run, or `"full leaderboard"` to attempt every eligible team.
2. Confirm the competition data is attached and **Internet is on**.
3. Use **Save Version → Save & Run All**.
4. Check that the final run says `aggregate_only: true` and review coverage.
5. Confirm that `/kaggle/working/ptcg_leaderboard_meta/` contains only the
   aggregate files listed in `run_summary.json`.
6. Set an appropriate open-source license in the Kaggle Notebook settings.
7. Make the Notebook public only after the full run completes successfully.

To refresh it daily, open **Schedule**, choose **Daily**, and enable saved
outputs. The main deliverables are:

- `ptcg_leaderboard_meta/leaderboard_deck_meta_report.html`
- `ptcg_leaderboard_meta/overall_deck_ranking.csv`
- `ptcg_leaderboard_meta/score_band_top10.csv`
- `ptcg_leaderboard_meta/classification_coverage.csv`

### Maintenance notes

- Missing public episodes and temporary API failures reduce coverage and are
  summarized without identifiers in `aggregate_error_summary.csv`.
- Every API endpoint uses the shared one-second pacer. HTTP 429 responses
  are not retried; skipped teams are reported by score band and in the run summary.
- If a new deck appears as `Other / <main Pokémon>`, add a transparent marker
  rule to `ARCHETYPE_RULES` and rerun the Notebook.
- Review the archetype rules whenever new cards or strategies enter the field.
