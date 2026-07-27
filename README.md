# Pokémon TCG AI Labs

`labs` is a clean foundation for rebuilding Pokémon TCG agents from the ground
up. It keeps the stable game-data contracts and a native local simulator, but
does not carry forward the previous policy, training, or evaluation stack.

## What remains

- `src/pokemon_tcg_ai/` — card, deck, effect, state, and legal-action schemas
- `configs/decks/` — small deck fixtures
- `scripts/` — validation, corpus-processing, and simulator utilities
- `simulator/` — local build wrapper around the supplied CABT engine source
- `insights/` — general and Discord-derived research findings
- `docs/study_notes.md` — game-agent machine-learning study notes
- `legacy/` and `notebook_splits/` — the original and normalized notebook corpus

There is intentionally no project policy, feature-ranking layer, tournament
runner, promotion gate, copied opponent registry, or submission bundle.

## Documentation map

- [`docs/architecture.md`](docs/architecture.md) — high-level data flow,
  subsystem boundaries, authority, identity linking, and future search
  integration.
- [`docs/schema.md`](docs/schema.md) — detailed reference for the wire enums,
  static definitions, runtime snapshots, legal options, events, Effect IR,
  links, diagnostics, and relevant dataclasses.
- [`docs/heuristic_core.md`](docs/heuristic_core.md) — planned strategic
  concepts above the representation layer.

## Validate the schemas

The card database is local data and is expected at `data/EN_Card_Data.csv`.

```bash
PYTHONPATH=src .venv/bin/python -m unittest
PYTHONPATH=src .venv/bin/python scripts/validate_domain.py
PYTHONPATH=src .venv/bin/python scripts/validate_deck.py \
  configs/decks/fire_test.csv
```

## CABT protocol contract

`src/pokemon_tcg_ai/cabt_protocol.py` is the single source of truth for the
numeric enums in CABT observation JSON. `actions.py` parses each `select`
payload into a lossless `SelectionPrompt` with typed legal options. It does not
infer strategic action intent from a `(type, context, option type)` triple.

`state.py` upgrades CABT `current` into fixed-player, index-stable snapshots:
hidden array slots remain present, attachments retain their physical locations,
effective energy units stay distinct from energy cards, known dense energy
indices are converted to canonical energy identities, and future indices remain
lossless integers. Active special conditions use CABT's legal product shape:
one of Asleep/Paralyzed/Confused plus independent Poisoned and Burned flags.
`events.py` represents every one of
CABT's 24 log types, including explicit redacted variants. `observation.py`
composes state, prompt, event delta, and the opaque search token without
turning derived facts into observed events.

The unit suite includes prompts and state from historical Linux CABT runs.
The local simulator smoke test additionally parses every complete observation
from a live match and fails if the installed engine disagrees with any
representation invariant:

```bash
PYTHONPATH=src .venv/bin/python scripts/smoke_simulator.py
```

## Engine-backed card definitions

`card_db.py` strictly reconciles the printed CSV with CABT's static catalogs.
Card attack ownership and order come from `AllCard`; attack cost and executable
base damage come from `AllAttack`; printed damage notation such as `30×`
remains separate. Engine `skills[]` are matched back to printed Ability,
Play-effect, and Attach-effect rows while retaining both engine and printed
component order. A production load fails on any unacknowledged mismatch.

The checked catalog at
`src/pokemon_tcg_ai/catalogs/cabt_engine_v1.json` includes its content
fingerprint and source-library/header hashes. Regenerate it from the native
engine and verify the fingerprint with:

```bash
PYTHONPATH=src .venv/bin/python scripts/snapshot_engine_catalog.py
PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/test_engine_catalog.py tests/test_card_db.py tests/test_vocabulary.py
```

Known CABT source anomalies are retained as explicit definition issues rather
than silently normalized. This includes the API's lossy
Psychic-or-Darkness-to-Colorless Energy flattening and the shifted name/text
metadata for Koraidon ex (card 979).

## Runtime definition and Effect IR links

`links.py` builds a strict index over the existing `CardDefinition`,
`AttackDefinition`, and `SkillDefinition` objects. The index rejects owner,
engine-order, attack-ID, component-kind, or Effect IR source drift before
search sees the data.

`parse_observation(..., definition_index=index)` then links CABT prompts and
events to those components. Attack IDs resolve exactly even when an attack is
copied by a different runtime Pokémon. Ability options resolve through their
index-stable board location. Skill-order options retain an explicit same-card
candidate set because CABT exposes a card ID and serial but no skill ID or
SkillType. Link results distinguish `exact`, `ambiguous`, `card_only`,
`unresolved`, and `not_applicable`; ambiguity is never converted into a name
guess. Each observation also carries the definition-link fingerprint used for
resolution, so recorded and live traces can prove they used the same mapping.

```bash
PYTHONPATH=src .venv/bin/python -m pytest -q tests/test_links.py
PYTHONPATH=src .venv/bin/python scripts/smoke_simulator.py
```

## Build and run the simulator on macOS

The competition engine is supplied separately as `ptcg_engine.zip`. Its license
does not permit republishing, so both the archive and extracted source stay
local and are ignored by Git.

The source is currently extracted at `simulator/ptcg_engine/`. Build it and
install the native library into this repo's virtual environment:

```bash
scripts/build_local_simulator.sh
```

Then run a real local smoke match:

```bash
PYTHONPATH=src .venv/bin/python scripts/smoke_simulator.py
```

Docker is not part of the `labs` runtime.

## Reference corpus

See `RESEARCH_CORPUS.md` for the material moved from `pokemon_dump`. Treat
downloaded notebooks and community exports as evidence and inspiration, not as
trusted code: the corpus scripts parse them but do not execute them.
