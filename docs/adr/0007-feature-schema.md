# ADR-0007: Versioned feature schemas and classification

Status: Accepted (2026-07)

## Decision
A learned feature schema is a canonical MANIFEST (names, ordering, defaults,
missing-value policy, normalization, interaction expression trees) hashed to
a `feature_set_id`. Git SHA is provenance, stored separately, never hashed
in. Manifests are immutable (loaders re-hash and reject edits). Every column
is classified RAW / DERIVED_EXACT / DERIVED_ESTIMATED / HEURISTIC; building
a manifest hard-fails on unclassified names. HEURISTIC columns (inherited v1
judgments) form a standing ablation set. Uncertainty is never silently
collapsed: tri-state payability keeps definitely/uncertain/definitely-not
separate, and unknown Special Energy widens toward UNCERTAIN with a
conservative DB-wide bound. Model artifacts are JSON, never pickle, and
hard-fail on feature_set mismatch.
