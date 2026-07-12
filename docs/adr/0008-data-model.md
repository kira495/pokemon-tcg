# ADR-0008: Immutable decision/game data model

Status: Accepted (2026-07)

## Decision
Per-decision trace records (features, options, identity digests, selection
with sampler metadata and annotations) are immutable append-only JSONL.
Outcomes live in a SEPARATE immutable game table; dataset export joins on
game_id — nothing is ever backfilled in place. Raw replays are retained
until: online==offline parity is continuously enforced, manifests and hashes
verified, re-export tested, and derived datasets reproducible from
documented inputs. Exports are deterministic (byte-identical re-export) and
verify every traced decision feature-by-feature during export — the
verification runs at every export, not just in CI. Replay semantics: a
decision is an ACTIVE agent on a select-bearing observation; its answer is
recorded at the NEXT step (verified against live trace ordinals).
