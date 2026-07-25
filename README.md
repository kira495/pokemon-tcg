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

## Validate the schemas

The card database is local data and is expected at `data/EN_Card_Data.csv`.

```bash
PYTHONPATH=src .venv/bin/python -m unittest
PYTHONPATH=src .venv/bin/python scripts/validate_domain.py
PYTHONPATH=src .venv/bin/python scripts/validate_deck.py \
  configs/decks/fire_test.csv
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
