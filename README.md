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
Malformed prompt contracts are retained as explicitly non-actionable
`PromptState.INVALID` values.

`state.py` upgrades CABT `current` into fixed-player, index-stable snapshots:
hidden array slots remain present, attachments retain their physical locations,
effective energy units stay distinct from energy cards, known dense energy
indices are converted to canonical energy identities, and future indices remain
lossless integers. Missing or malformed critical fields remain nullable
rather than being replaced by player 0, zero, or `False`. Active special
conditions use CABT's legal product shape:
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

## Canonical card definitions

`card_db.py` builds one runtime database from the printed CSV. The compact CABT
identity mapping contributes global attack IDs and sparse engine-backed
identity sets for rules-critical traits, owner-group Pokémon, and
Basic/Special Energy.
Printed classifications remain independently derived from the CSV and strict
loading fails on any disagreement. Names, effects, costs, damage notation, and
stats come from the CSV.
For Pokémon, a blank/`n/a` printed retreat value means free retreat and is
normalized to `0`; blank retreat values on non-Pokémon remain `None`.

The checked mapping at
`src/pokemon_tcg_ai/catalogs/cabt_identity_v3.json` is fingerprinted and bound
to the source library and headers. Regenerate it from the native engine with:

```bash
PYTHONPATH=src .venv/bin/python scripts/snapshot_cabt_identity.py
PYTHONPATH=src .venv/bin/python -m pytest -q \
  tests/test_cabt_identity.py tests/test_card_db.py tests/test_vocabulary.py
```

The full `AllCard`/`AllAttack` payload is used only while regenerating the
mapping; it is not duplicated in the runtime database. Three narrow English
text overrides cover untranslated BLK rows while keeping the local CSV
unchanged. The compact fingerprint protects attack ownership/order plus the
sparse trait, owner-group, and Energy-kind sets. Changing either source must
be accompanied by the strict reconciliation tests and a deliberate
native-vs-CSV audit.

## Runtime definition and Effect IR links

`links.py` builds a strict index over the existing `CardDefinition`,
`AttackDefinition`, and `SkillDefinition` objects. The index rejects owner,
component-order, attack-ID, component-kind, or Effect IR source drift before
search sees the data.

`parse_observation(..., definition_index=index)` then links CABT prompts and
events to those components. Attack IDs resolve exactly even when an attack is
copied by a different runtime Pokémon. Ability options resolve through their
index-stable board location. Skill-order options retain an explicit same-card
candidate set because CABT exposes a card ID and serial but no skill ID or
SkillType. Link results distinguish `exact`, `ambiguous`, `card_only`,
`unresolved`, and `not_applicable`; ambiguity is never converted into a name
guess. Each observation also carries the definition-link fingerprint used for
resolution plus a full definition-content fingerprint, so recorded and live
traces can prove they used both the same topology and the same printed/effect
semantics.

The card layer also builds one immutable `CardDefinitionIndex` for exact name,
trait, printed owner-group, and evolution lookups. Effect IR query operands
are covered by the token-level `QUERY_VOCABULARY`: static entries resolve
against definitions, while status/source entries are explicitly runtime-only.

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
git apply --check simulator/patches/cabt_identity_export_flags.patch
git apply simulator/patches/cabt_identity_export_flags.patch
scripts/build_local_simulator.sh
```

The small tracked patch extends `AllCard` with existing CardMaster identity
flags used by the compact snapshot. The supplied engine source and build
output remain ignored and are not redistributed.

Then run a real local smoke match:

```bash
PYTHONPATH=src .venv/bin/python scripts/smoke_simulator.py
```

Docker is not part of the `labs` runtime.

## Effect semantic freeze

The checked
`src/pokemon_tcg_ai/catalogs/effect_semantics_v1.json` manifest records
activation, body, and combined semantic hashes for all 1,481 compiled effects.
It intentionally excludes display names, raw text, and provenance so
non-semantic metadata edits do not create card-level drift.

Check the working compiler against the manifest with:

```bash
PYTHONPATH=src .venv/bin/python scripts/snapshot_effect_semantics.py --check
```

On drift, the command reports added, removed, and changed effect IDs plus the
exact union of affected card IDs. After reviewing that list, regenerate with:

```bash
PYTHONPATH=src .venv/bin/python scripts/snapshot_effect_semantics.py
```

## Development notes

Any grammar or compiler change that alters compiled Effect IR must land in a
dedicated commit. Its commit message or body must list every affected card ID
from the full-corpus semantic diff; do not hide parse changes inside an
unrelated representation, cleanup, or infrastructure commit.

## Reference corpus

See `RESEARCH_CORPUS.md` for the material moved from `pokemon_dump`. Treat
downloaded notebooks and community exports as evidence and inspiration, not as
trusted code: the corpus scripts parse them but do not execute them.
