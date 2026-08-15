# Replay lake data dictionary (`replay-lake.v2`)

Policy-independent semantic lake produced by `replay-semantic-extract.v2`.
Raw daily ZIPs under `data/replays/zips/` remain the durable source of truth and
are never deleted by this pipeline.

## Layout

```text
/mnt/HC_Volume_106620528/pokemon-replay-lake/lake/replay-lake.v2/
  manifests/
    checkpoint_manifest.jsonl
    quarantine.jsonl
    extraction_manifest.json
  tables/
    <table>/date=YYYY-MM-DD/<deterministic-shard>.parquet
```

Shard names are deterministic:
`{table}-date={date}-src={source_sha256[:16]}-shard={NNNN}.parquet`.

Workers never append concurrently to the same file. Checkpoints resume by
`date|source_sha256|shard_index` for the current extraction version.

## Core tables

### `episodes`
One row per successfully extracted episode.

| field | meaning |
| --- | --- |
| episode_id | Source episode id |
| date | Ladder day partition |
| source_zip / source_zip_sha256 | Provenance |
| content_sha256 | SHA-256 of the episode JSON bytes |
| step_count / step_limit | Observed length and configured cap |
| reward_0 / reward_1 / winner_seat | Terminal outcome |
| first_player_seat | From earliest observation |
| missing_* / unknown_card_count / unfinished / finish_reason | Quality flags |
| exact_deck_fingerprint_{0,1} | Order-independent multiset fingerprints |
| has_search_begin_input | Whether any decision observation carried a search token |
| decision_count_* / parse_error_count | Coverage diagnostics |

### `seats`
Per-seat agent and deck facts (`team_name`, `submission_id`, scores, archetypes,
deck fingerprints, winner/first-player flags).

### `decks` / `deck_cards`
Deduplicated exact-deck catalog and card-count rows keyed by
`exact_deck_fingerprint`.

### `observations`
One actor-visible, decision-producing CABT wire observation per `decision_id`.
`observation_json` retains the prompt/current/log payload needed to reparse the
observation for heuristic shadowing. Renderer-only fields and opaque
`search_begin_input` tokens are omitted; opponent hand identities are forcibly
redacted. `has_search_begin_input` records presence without preserving a
restorable native-search token.

### `decisions`
One row per recorded decision. Alignment is observation at `step_index` with
action from `step_index + 1` for the same seat.

Important fields:

- prompt identity: `select_type`, `select_context`, min/max counts, context card
- `chosen_indices` plus `chosen_semantic_option_ids`
- `selection_valid` / `chosen_in_range`
- actor-relative compact state JSON (`actor_state_json`)
- `exact_state_fp` / `coarse_state_fp`
- `forced_decision`
- `has_search_begin_input`

Opponent private hand identities are never stored in actor-relative state.

### `options`
Every legal option for a decision, with semantic identity fields
(`option_type`, areas, indices, `card_id`/`serial` when resolvable, `attack_id`,
etc.) and `semantic_option_id` that survives prompt reordering.

### `selections`
Chosen indices and semantic option ids for each decision.

### `events`
Per-decision event-type/visibility summary extracted from the seat-visible
observation logs.

### `transitions`
Ordered links between consecutive decisions for the same seat.

### `state_fingerprints`
Exact and coarse information-state fingerprints per decision.

## Derived tables

Derived assets preserve the core lake and are rebuilt from it:

- `trajectory_labels` — realized per-seat horizons from ordered decisions;
  observational labels, not counterfactual action values.
- `learning_bc_view`, `learning_value_view`, `learning_transition_view` — join
  keys, semantic selections, and weights for later feature encoding.
- split manifests are JSON under `manifests/`; they freeze temporal,
  policy-instance, exact-deck, family, and state holdouts.

Reports (deck/matchup/decision/tempo atlases, search readiness, and quality)
are JSON+Markdown files under
`/mnt/HC_Volume_106620528/pokemon-replay-lake/reports/`.

## Quarantine

Malformed JSON, non-object documents, and extraction exceptions are appended to
`manifests/quarantine.jsonl` instead of being silently dropped.

## Related reports

- `outputs/replays/corpus_inventory/` — host + source inventory
- `outputs/replays/reports/parallel_benchmark/` — worker calibration
- Thin legacy extracts remain at `data/replays/parquet/` (`replay-extract.v1`)
