# Committed research records

Authoritative, machine-readable ledgers. `outputs/` is scratch; these files
are the records of record.

- `locked_test_ledger.jsonl` — one line per locked-tier (iono) consultation,
  appended automatically by `run_research_loop.py`. Budget for the whole
  roadmap: ~5-6 consultations, after which iono is downgraded to the
  validation tier and "final test" claims become "validation" claims.
  Swapping reserved deck families does NOT create a new opponent.
- `promotions.jsonl` — one line per promotion-gate verdict of record
  (confirmation-phase runs).

Model lifecycle records live next to the artifacts under `models/`:
immutable evidence blobs (`models/evidence/<sha256>.json`), append-only event
logs (`models/<name>.events.jsonl`), and regenerable summaries
(`models/<name>.experiment.json` — derived views, never hand-edited).
