# Labs architecture

This branch deliberately has only three layers:

```text
supplied CABT engine
        ↓ JSON observations and legal options
stable schemas in src/pokemon_tcg_ai
        ↓
new experiments (not implemented yet)
```

## Stable foundation

| Module | Responsibility |
| --- | --- |
| `card_db.py` | Load immutable card definitions from the competition CSV. |
| `decks.py` | Parse and validate 60-card deck lists. |
| `effects.py` | Classify effect text without making policy decisions. |
| `models.py` | Define card instances and in-play domain objects. |
| `state.py` | Parse CABT observations into structured snapshots. |
| `actions.py` | Preserve legal options and give known CABT action codes stable names. |

The engine remains the source of truth for rules and legality. Schema code may
describe an observation or option, but it must not choose an action.

## Native simulator

The supplied C++20 source lives locally at `simulator/ptcg_engine/` and is not
tracked because of its competition-only license. The CABT runtime's Python
bindings are supplied by `kaggle_environments`; this repo does not maintain a
second `cg` compatibility package.

`scripts/build_local_simulator.sh` builds an Apple Silicon shared library and
installs it into the repo-local Kaggle environment.
`scripts/smoke_simulator.py` verifies the installation with a complete
random-vs-random match.

The upstream engine source is kept unchanged. Project-owned build output goes
under `simulator/build/`.

## Future work

New policies, search, learning, and evaluation should be introduced as explicit
experiments above this foundation. They should not leak assumptions back into
the schema modules.
