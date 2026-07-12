# Committed research records

Authoritative, machine-readable ledgers. `outputs/` is scratch; these files
are the records of record.

All ledgers are written through `ledger.py` (ADR-0013 §8): exclusive lock →
duplicate/conflict check → `O_APPEND` → flush + `fsync`. Identical-key
re-appends are no-ops; same key with different content hard-fails; ledgers
are never rewritten or renamed.

- `locked_test_ledger.jsonl` — one line per locked-tier (iono) consultation,
  appended automatically by `run_research_loop.py`. Budget for the whole
  roadmap: ~5-6 consultations, after which iono is downgraded to the
  validation tier and "final test" claims become "validation" claims.
  Swapping reserved deck families does NOT create a new opponent.
- `confirmation_attempts.jsonl` — AUTHORITATIVE: one line per confirmation
  verdict of record (promoted / rejected / inconclusive), with candidate/
  baseline/compat/calibration/gate-version/result hashes.
- `promotions.jsonl` — materialized subset of `confirmation_attempts.jsonl`
  (promoted only); repair a crash between the two appends with
  `scripts/reconcile_ledgers.py`.
- `validation_consultations.jsonl` — one line per validation-tier
  (dragapult) consultation, so repeated use is visible rather than hidden
  model selection.
- `holdout_ledger.jsonl` — sealed-holdout lifecycle (`started`/`completed`);
  a `started` without `completed` burns the holdout; every holdout_id is
  globally single-use; every candidate artifact hash gets at most one
  sealed evaluation (`primary_opponents.py` and `ledger.py` enforce this).
- `../configs/promotion/primary_opponent_set_v1.json` — the frozen primary
  opponent×seat set (hash-verified via `primary_opponents.py`).

Model lifecycle records live next to the artifacts under `models/`:
immutable evidence blobs (`models/evidence/<sha256>.json`), append-only event
logs (`models/<name>.events.jsonl`), and regenerable summaries
(`models/<name>.experiment.json` — derived views, never hand-edited).
