# Pokemon TCG AI Battle Challenge - A Deck-Aware Rule-Based Agent

> Extracted from `emanuellcs__ptcg-deck-aware-rule-based-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokemon TCG AI Battle Challenge - A Deck-Aware Rule-Based Agent

This notebook walks through the design, implementation, and testing of a competitive AI agent
for the **Pokemon Company PTCG AI Battle Challenge Simulation** Kaggle competition.

**Competition link:** https://www.kaggle.com/competitions/pokemon-tcg-ai-battle

**Simulator API docs:** https://matsuoinstitute.github.io/cabt/

---

## What you will find in this notebook

1. **Competition background & simulator overview** -- what the agent must do each turn
2. **Card data inspection** -- using the provided `EN_Card_Data.csv`
3. **Deck selection & archetype detection** -- auto-detect which of the four sample decks we are playing
4. **Agent architecture** -- the scoring-based rule-following approach
5. **Full agent implementation** -- heavily commented `main.py`
6. **Local testing** -- running the agent vs a random baseline on the cabt engine
7. **Building the submission bundle** -- packaging `main.py + cg/` into `submission.tar.gz` (decks are hardcoded in main.py)

---

## TL;DR -- Strategy summary

The agent is a **deck-aware rule-based scorer**. Each turn it:

1. Receives an observation (`obs_dict`) containing the full board state and a list of legal options.
2. Converts the raw dict to the `Observation` dataclass provided by `cg.api`.
3. Detects the deck archetype (one of: `mega_abomasnow`, `dragapult`, `iono`, `mega_lucario`,
   or a generic fallback) -- done once and cached.
4. Scores every legal option with a heuristic function tailored to the archetype.
5. Returns the top `maxCount` option indices, respecting `minCount` and never returning duplicates.

The heuristic is wrapped in `try/except` so the agent **never crashes** -- on any unexpected
observation it falls back to a random legal move. This is critical because a single crash
marks the submission as `Error` on the leaderboard and the agent stops playing.

<!-- notebook cell 2 -->

## 1. Competition background & simulator overview

The Kaggle competition runs games on the **cabt engine** (a Pokemon TCG battle simulator
built for `kaggle-environments`). Each submission is a `.tar.gz` bundle containing:

- `main.py` -- the agent entry point, exposing a top-level `agent(obs_dict) -> list[int]` function
- the hardcoded deck lists -- 60 lines, one card ID per line, defining the deck the agent will play
- `cg/` -- the simulator's Python wrapper around the native `libcg.so` shared library

### The agent function contract

```python
def agent(obs_dict: dict) -> list[int]:
    ...
```

- **First call**: `obs_dict["select"] is None` -> return the 60-card deck (a `list[int]` of card IDs).
- **Subsequent calls**: `obs_dict["select"]` contains:
  - `option`: list of legal `Option` objects (each describes one available action)
  - `minCount`, `maxCount`: how many options must / may be selected
  - `context`: a `SelectContext` enum describing what is being selected (e.g., `MAIN`, `SETUP_ACTIVE_POKEMON`, `SWITCH`, `DISCARD`, `ATTACH_FROM`, ...)
  - `type`: a `SelectType` enum (`MAIN`, `CARD`, `ATTACHED_CARD`, `ENERGY`, ...)

The returned list must:
- have length between `minCount` and `maxCount` (inclusive)
- contain only integers `0 <= x < len(option)`
- have no duplicates

### The seven core option types

| OptionType       | Meaning                                                |
|------------------|--------------------------------------------------------|
| `PLAY`           | Play a card from your hand (Item / Supporter / Stadium) |
| `ATTACH`         | Attach an Energy or Tool card to a Pokemon             |
| `EVOLVE`         | Evolve a Pokemon in play                                |
| `ABILITY`        | Activate a Pokemon's Ability                            |
| `RETREAT`        | Retreat your Active Pokemon (paying the retreat cost)  |
| `ATTACK`         | Use one of your Active Pokemon's attacks                |
| `END`            | End your turn                                          |
| `CARD`           | Pick a specific card (context-dependent, e.g., which Pokemon to switch to) |
| `YES / NO`       | Answer a yes/no question (e.g., "go first?" / "activate ability?") |
| `NUMBER`         | Pick a number (e.g., how many cards to draw)            |
| `TOOL_CARD / ENERGY_CARD / ENERGY` | Pick a specific attached card (e.g., which energy to discard for retreat cost) |
| `SPECIAL_CONDITION` | Pick a Special Condition (Poison, Burn, Sleep, Paralyze, Confuse) |
| `SKILL`          | Pick the order of skill activation                      |

### Win conditions

A game ends when:
- A player has 0 prize cards remaining (they win), OR
- A player starts their turn with 0 cards in deck (they lose), OR
- A player has no Pokemon in the Active Spot (they lose), OR
- A card effect ends the game.

Each player starts with 6 prize cards. Knocking out an opponent's regular Pokemon takes 1 prize,
an `ex` Pokemon takes 2, and a `Mega ex` Pokemon takes 3.

<!-- notebook cell 3 -->

## 2. Setup -- paths, imports, and asset discovery

In a Kaggle notebook, the cabt library and dataset are mounted under `/kaggle/input/...`.
Locally, we can unzip the provided `sample_submission.zip` and use the `cg/` directory inside.

The cell below handles both environments.

<!-- notebook cell 5 -->

## 3. Inspecting the card data

The competition provides `EN_Card_Data.csv` (and a JP version) with metadata for every card
in the simulator. We'll load it and look at the cards that appear in the four sample decks.

<!-- notebook cell 7 -->

### The four sample decks

The organizers shipped four sample rule-based agents, each tuned for a specific deck.
The card IDs below are taken from those notebooks' decklists.

<!-- notebook cell 9 -->

## 4. Deck selection & archetype detection

The agent's first job (when `obs.select is None`) is to return its 60-card deck. We randomly
select one of four hardcoded sample decks (Mega Abomasnow ex, Dragapult ex, Iono's
Bellibolt ex, or Mega Lucario ex) so that each match uses a different deck.

We also **detect the deck archetype** by intersecting the deck with the four signature
Pokemon card IDs. The detection result is cached for the lifetime of the agent process
(Kaggle spawns a fresh process per episode, so caching here is just about avoiding
repeated work within a single long episode).

<!-- notebook cell 11 -->

## 5. Agent architecture

### Why rule-based (and not RL/MCTS)?

The competition ships a `reinforcement-learning-and-mcts-sample-code.ipynb` notebook that
shows how to train a Transformer policy with MCTS on top of the simulator's `search_begin` /
`search_step` API. That approach is **powerful** but requires:

- Significant training time (the sample runs 5 epochs of self-play with a tiny model)
- A neural network bundled into the submission (and the cabt engine has a strict no-torch
  assumption in some deployment environments)
- Careful handling of the search API's `agent_ptr` global state

For a deliverable that needs to be **robust, fast, and reliable**, a well-tuned rule-based
agent is the better engineering choice. It also makes the agent's behavior interpretable,
which is invaluable for debugging losses.

### The scoring approach

The core idea (borrowed from the Dragapult sample notebook) is:

1. For every legal option `o` in `obs.select.option`, compute a heuristic integer score.
2. Sort options by score descending.
3. Return the top `maxCount` indices (respecting `minCount`; skipping options with strongly
   negative scores when `minCount` is already satisfied).

The **score reflects priority within a turn** rather than absolute strength. For example:

- **EVOLVE** gets ~9000+ because evolving first unlocks the rest of the turn
- **PLAY** (Supporter draw) gets ~6000-7000 -- useful early in the turn
- **ATTACH** (Energy) gets ~5000 -- usually mid-turn after setup
- **ATTACK** gets ~1000-5000 -- usually the last action of the turn
- **END** gets -5000 -- only picked when nothing else makes sense

The exact scores are **archetype-specific**. Each of the four sample decks has a different
"main attacker" with different energy requirements, different search targets, and different
supporter priorities. We dispatch on the detected archetype to a per-archetype scorer.

### Robustness layer

Every score computation is wrapped in `try/except`. If any unexpected observation causes
an exception, the agent falls back to a random legal selection. **The agent never crashes**,
which is critical because a single crash marks the submission as `Error` on the leaderboard
and the agent stops playing for the rest of the evaluation period.

<!-- notebook cell 12 -->

## 6. Helper functions

These helpers are shared across all archetypes:

- `get_card(obs, area, index, player_index)` -- safely extract a `Card` or `Pokemon` from any zone
- `prize_value(pokemon, card_table)` -- how many prizes a Pokemon is worth when KO'd
- `is_main_attacker(pokemon, archetype)` -- is this Pokemon one of our deck's primary attackers?
- `_state_features(obs, my_index, archetype)` -- pre-compute commonly-used state features
  (field/hand/discard counts, opponent active HP, prize counts, whether active can attack, etc.)

<!-- notebook cell 14 -->

## 7. The full agent (`main.py`)

The cell below writes the complete `main.py` to disk. It is the exact file we will bundle
into `submission.tar.gz`. The implementation is long but heavily commented -- each archetype
has its own `score_play_*`, `score_attach_*`, and `score_attack_*` functions, plus a generic
fallback for unknown decks.

**Architecture at a glance:**

```
agent(obs_dict)
  +-- if obs.select is None -> return randomly selected deck (one of four hardcoded)
  +-- select_action(obs)
        +-- _state_features(obs, my_index, archetype)
        +-- for each option:
        |     score_option(o, obs, f)
        |       +-- NUMBER / YES / NO / END          -> universal defaults
        |       +-- CARD (context-dependent)         -> SETUP_*, SWITCH, TO_BENCH, DISCARD, DAMAGE, HEAL
        |       +-- PLAY                              -> dispatch to score_play_<archetype>
        |       +-- ATTACH                            -> dispatch to score_attach_<archetype>
        |       +-- EVOLVE                            -> high priority (9000+)
        |       +-- ABILITY                           -> generally positive (6000)
        |       +-- RETREAT                           -> only when active can't attack & benched can
        |       +-- ATTACK                            -> dispatch to score_attack_<archetype>
        +-- sort by score descending, return top maxCount (respecting minCount)
```

<!-- notebook cell 16 -->

## 8. Local testing -- agent vs random

We can run a full battle locally using `cg.game.battle_start` / `battle_select` /
`battle_finish`. The cell below runs N games alternating who goes first, and reports
the win rate.

On the bundled Mega Abomasnow ex deck, this agent typically wins **~80% of games vs random**
over 50 games.

<!-- notebook cell 18 -->

## 9. Cross-archetype smoke test

A quick sanity check that the agent **never crashes** when handed any of the four
sample decks. The win rate isn't the focus here -- we just want to confirm the
archetype detection and per-archetype scorers all execute cleanly.

<!-- notebook cell 20 -->

## 10. Visualizing a game (optional)

The cabt engine exposes a `visualize_data()` function that returns JSON the official
[PTCG visualizer](https://ptcgvis.heroz.jp) can render. The cell below runs one game
with our agent and dumps the visualization JSON to `vis.json`, which you can then
load into the visualizer HTML provided in the
`how-to-output-local-battle-as-json-and-view.ipynb` notebook.

<!-- notebook cell 22 -->

## 11. Building the `submission.tar.gz` bundle

Per the competition rules, the submission must be a `.tar.gz` archive with:

- `main.py` at the top level (NOT nested in a subdirectory)
- `cg/` directory (containing `__init__.py`, `api.py`, `game.py`, `sim.py`, `utils.py`,
  and the platform-specific native library `libcg.so` / `libcg.dylib` / `cg.dll`)
- ~~`deck.csv`~~ (no longer needed -- the four sample decks are hardcoded directly in main.py)

The bundle is created with `tar -czvf submission.tar.gz main.py cg/` (or
equivalently with Python's `tarfile` module).
