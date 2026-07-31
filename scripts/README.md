# Repeatable project commands

Only commands expected to remain useful during normal development live here:

- `development/build_simulator.sh`: compile and install the local CABT native
  library;
- `development/smoke_simulator.py`: play and parse one complete local match;
- `validation/validate_deck.py`: validate a 60-card CSV deck;
- `validation/validate_domain.py`: validate definitions, identities, links,
  query vocabulary, and decks;
- `validation/audit_effects.py`: write the exhaustive Effect IR corpus report;
- `maintenance/snapshot_cabt_identity.py`: regenerate the compact native
  identity catalog; and
- `maintenance/snapshot_effect_semantics.py`: check or regenerate the frozen
  Effect IR semantic manifest.

Run Python commands with `PYTHONPATH=src .venv/bin/python`. Catalog generators
are deliberate maintenance operations; use their check/audit paths before
replacing a checked snapshot.

Historical corpus acquisition and analysis tools are archived under
`legacy/research/`.
