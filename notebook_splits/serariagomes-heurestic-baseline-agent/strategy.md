# Pokémon TCG AI Battle Challenge — Heuristic Baseline Agent

> Extracted from `serariagomes__heurestic-baseline-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle Challenge — Heuristic Baseline Agent

A from-scratch agent for the [PTCG AI Battle Challenge (Simulation track)](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle), built on the `cabt` engine that ships with `kaggle-environments`.

**This notebook is the full workflow:**
1. Install the engine and dump the card/attack databases
2. Build a deck (`deck.csv`)
3. Write the agent (`main.py`)
4. Evaluate locally vs a random agent + watch a replay
5. Package `submission.tar.gz`

How the agent works, in one paragraph: the engine only ever presents *legal* options, so the agent is a scoring function over options, branched by `select.type` / `select.context`. On the MAIN menu it greedily evolves → plays Pokémon → attaches energy to the active → uses abilities (with a loop guard) → plays supporters/items → attacks with the highest-damage attack (which ends the turn). Card selections are context-aware: setup picks the tankiest basic, damage targets the opponent's most killable Pokémon, discards throw away energy before Pokémon, deck searches grab the highest-value cards. A top-level fallback guarantees a legal random action, so it can never error out of an episode.

<!-- notebook cell 2 -->

## 1. Setup — install engine, dump card database

The card/attack databases are embedded in the engine's native library (`AllCard` / `AllAttack`). We dump them to JSON so the agent can reason about HP, card types, and attack damage — and so they can be shipped inside the submission tarball.

> **Note:** the `-U` matters on Kaggle - the preinstalled `kaggle-environments` is older and its cabt renderer looks for a `cabt.js` file that isn't shipped, so replay rendering raises `FileNotFoundError`. Upgrading fixes it (restart the kernel after upgrading if you already imported the package). The render calls below are wrapped in try/except regardless, so evaluation never breaks.

<!-- notebook cell 5 -->

## 2. Deck

`deck.csv` is 60 card IDs, one per line. We start from the engine's known-legal sample deck (Kyogre / Mega Abomasnow ex + Water energy). **This is a placeholder, not a competitive list** — deck building is probably the single highest-leverage improvement. Check the competition Data page for the legal card pool; you can explore candidates with the `cards` list above.

<!-- notebook cell 7 -->

## 3. The agent (`main.py`)

Written to disk with `%%writefile` because the submission needs it as a standalone file. Key API facts (from the [cabt docs](https://matsuoinstitute.github.io/cabt/)):

- The **first action of an episode is the deck itself**: when `obs["select"] is None`, return 60 card IDs.
- All other turns: return **indices into `select.option`** (not card IDs), between `minCount` and `maxCount` of them.
- Module-level state persists across turns within one episode (used for the ability loop guard), but not across episodes.

<!-- notebook cell 9 -->

## 4. Local evaluation

Plays vs a uniform-random agent, alternating seats so first/second-player advantage cancels out. Expect roughly **~85% winrate** — random is a weak floor, but this validates the full option-API surface without crashes. The last game is rendered to `result.html` (or watch inline below).

<!-- notebook cell 13 -->

## 5. Package the submission

Requirements: `main.py` at the **top level** (not nested), `deck.csv` included, ≤197.7 MiB. On the Kaggle servers your files live in `/kaggle_simulations/agent/` — `main.py` already searches that path for `deck.csv` / `cards.json` / `attacks.json`.

Kaggle also runs a validation episode (your agent vs itself) before ladder entry, so we replicate that first.

<!-- notebook cell 16 -->

## Roadmap (rough priority order)

1. **Deck building.** Build around a coherent strategy from the competition's legal card pool: consistent energy curve, draw supporters, one clear win condition.
2. **Weakness/resistance-aware attack choice.** `cards.json` has `weakness`/`resistance`; multiply effective damage when the opponent's active is weak to your type, and prefer attacks that secure a KO *this turn* over max raw damage.
3. **1-ply search with `search_begin` / `search_step`.** The engine exposes a determinized simulator: sample plausible opponent hands/decks, roll each candidate action forward, and score the resulting states (prizes taken, board HP, energy tempo). Turns the greedy policy into expectimax-lite.
4. **Opponent modeling from logs.** `obs["logs"]` reveals every card the opponent has played face-up; maintain a card-count posterior over their remaining deck to make the determinization in (3) realistic.
5. **RL fine-tuning.** Self-play with the local simulator; the heuristic agent is a good opponent-pool seed and behavior-cloning target. Items 1–3 likely dominate until the ladder gets strong, though.

**Deadlines:** entry & team merger Aug 9, final submission Aug 16, 2026.
