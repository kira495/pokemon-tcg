# Pokemon TCG AI Battle Challenge - Simulation v2

> Extracted from `suneetsaini__ptcgai-simulation-category.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokemon TCG AI Battle Challenge - Simulation v2


This notebook ships an optimized agent with the following improvements over v1:

1. **Rich game-state parser** - extracts HP, prizes, bench/hand sizes, energy attachments, active Pokemon IDs from `obs["current"]`.
2. **Multi-factor option scoring** - each option scored on KO potential, damage, energy efficiency, hand size, board state.
3. **Defensive priority cascade** - even if every signal misfires, returns a valid action (never INVALID = never crash-loss).
4. **Tuned for Lucario ex aggro** - top-tier deck per the competition discussion (78% WR vs Iono, ~50% vs Dragapult).
5. **stdlib-only** - no external deps so it runs in the strict Kaggle sandbox.

<!-- notebook cell 2 -->

## 1. Environment setup

`kaggle-environments` ships the `cabt` engine (a limited Pokémon TCG
battle simulator). We install the latest version straight from PyPI and
verify the `cabt` env is registered.

<!-- notebook cell 4 -->

## 2. Reverse-engineering the observation format

The competition description tells us:

> *Each turn, your agent receives an observation — including game state,
> available selections, and logs.*

The exact schema is not published, but it is fully revealed the first
time we run a game. We run `random` vs `first` (the two built-in agents)
and print the first non-trivial observation so we can design our agent
against the real schema.

<!-- notebook cell 6 -->

## 3. Deck - Mega Lucario ex aggro (top-tier)

Per the competition discussion (Lucario and Dragapult are top tier, Lucario wins ~78% vs Iono and ~50% vs Dragapult), we ship the Lucario ex sample deck that ships with `kaggle_environments/envs/cabt/cabt.py`. It's guaranteed legal and competitive.

<!-- notebook cell 8 -->

## 4. Agent design

The cabt engine calls a single function:

```python
def agent(obs: dict) -> list[int]:
    ...
```

- **First call** (deck selection): `obs["select"] is None` → return 60 card IDs.
- **Every later call** (in-game decision): `obs["select"]` is a dict with
  - `option`   : list of selectable items
  - `maxCount` : how many indices to return

### Heuristic policy

For each selection prompt we score every option by:

| signal                                  | points |
|-----------------------------------------|--------|
| option kind = `attack`                  | +100   |
| option kind = `attack_main`             | +110   |
| option kind = `attach_energy` / `energy`| +80    |
| option kind = `search` / `supporter`    | +65–75 |
| option kind = `trainer`                 | +60    |
| option kind = `evolve` / `play_pokemon` | +50–55 |
| option kind = `bench`                   | +45    |
| option kind = `switch` / `retreat`      | +30–35 |
| option kind = `pass`                    | +10    |
| option kind = `end_turn`                | +5     |
| option payload mentions "damage"        | +20    |
| option payload mentions "ko"/"knockout" | +30    |
| option payload mentions "ex" + "attack" | +15    |

We then return the indices of the `maxCount` highest-scoring options.
Ties are broken by a stable hash so the agent is deterministic per turn.

### Safety rails

- If the option list is empty, return `[]` (a valid no-op).
- If anything throws, return `list(range(maxCount))` — always valid.
- The agent is **stdlib-only** so it runs in the Kaggle sandbox.

<!-- notebook cell 10 -->

## 5. Agent implementation

We write the agent to `main.py` on disk so it is byte-for-byte identical
to what ships inside the submission bundle.

<!-- notebook cell 12 -->

## 6. Local validation

We run our agent against the two built-in baselines (`random`, `first`)
and against itself. The cabt env uses `actTimeout=1s` per turn and
`episodeSteps=10000`, so each match finishes quickly.

<!-- notebook cell 14 -->

## 7. Build the submission bundle

The grader expects a `.tar.gz` with `main.py` and `deck.csv` at the
**top level** (not nested in a sub-directory). We also include a small
`README.md` describing the agent for human reviewers.
