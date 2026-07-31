# Representation-testing archive

This directory quarantines the July 2026 notebook-policy, replay, and local
match experiments. It is evidence from a temporary validation phase, not an
evaluation framework and not part of the active runtime API.

What this phase contributed:

- reviewed canonical policies in `src/pokemon_tcg_ai/policies/`;
- four reviewed Kiyotah teacher strategies, now retained as ordinary canonical
  policy ports rather than a parallel legacy runtime; and
- focused tests under `tests/policies/`.

What is archived here:

- `reports/`: the full notebook review ledger, tournament results, teacher
  provenance, representation audits, and promotion-gate summaries;
- `tools/`: one-off analysis code that explains how a retained report was
  produced; and
- `local/`: ignored raw replays and match outputs retained on this machine.

Nothing under this directory is imported by active source code. Future
evaluation work should start from a deliberate design rather than growing this
prototype in place.
