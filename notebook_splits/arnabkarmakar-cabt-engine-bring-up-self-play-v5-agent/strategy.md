# Arnabkarmakar  Cabt Engine Bring Up Self Play V5 Agent

> Extracted from `arnabkarmakar__cabt-engine-bring-up-self-play-v5-agent.py`. Notebook outputs and executable code are excluded.

_This notebook contains no Markdown narrative cells. The material below was recovered from code comments and docstrings._

## Recovered code annotations

### Code cell 1

Cell 1: Environment setup - copy cg/ engine from mounted competition input
NOTE: kaggle-environments NOT needed. cg/ package loads libcg.so via ctypes directly.

Competition data is auto-mounted at /kaggle/input/<comp-slug>/ when
competition_sources is set in kernel-metadata.json

Find cg dir anywhere under /kaggle/input

Locate deck.csv + EN_Card_Data.csv

Cell 2: Test engine load

Test all_card_data

Test all_attack

Cell 3: Self-play harness - random agent vs random agent

Check for game end in logs

Determine whose turn

Call agent

Advance game

Test: random vs random

Cell 4: Batch self-play harness with statistics

Cell 5: Load card data + build card knowledge base

PRIMARY card KB from engine all_card_data() -> structured CardData (hp, ex, attacks, weakness...)

Attack lookup from engine

Sample

Cell 6: v5 Agent - dispatch on SelectType (correct axis), heuristic eval

---- MAIN: choose an action this turn ----

---- ATTACK: pick highest expected damage ----

---- EVOLVE: always evolve (board development) ----

---- YES/NO: context decides ----

---- ENERGY attach: attach toward attacker (first valid) ----

---- COUNT: take the max allowed (usually draw more = better) ----

---- CARD / ATTACHED_CARD / etc: context-aware card pick ----

---- SKILL order / SPECIAL_CONDITION: take minimum required ----

Go first; redraw on mulligan; activate beneficial effects; heads on coin

Setup: put strongest basic active, fill bench

Discard: dump lowest-value cards

Search to hand / draw: grab highest-value cards

1-4: development actions, in priority order (do these before attacking)

5: ATTACK - only reached when no development remains this MAIN cycle.

Attack even at 0 dmg if it's the only progress option (some attacks have effects)

6: END if nothing else

7: fallback (RETREAT or unknown) - take first

Cell 7: Benchmark v5 vs random

Cell 8: Save results + card KB for download

Cell 9: TRACE agent - run one game and log all select types/contexts

Run one game with trace agent

Cell 9: VERIFY the actual submission main.py (not notebook agent)

Pull submission main.py + deck.csv from the cabt-engine dataset (we add it there)

deck.csv must be findable by read_deck_csv() -> copy to cwd

sanity: deck load

benchmark submission.agent vs random

Cell 10: DIAGNOSE board-dev heuristic illegal-action crash

Run games manually with FULL exception capture on battle_select

Cell 11: Attack option logger

Log ALL select types to understand the distribution

Attack-first agent to actually reach attack selects

Run 20 games, collect attack logs

Print distribution of select types

Show a few type 6 (ATTACK) selects if any

Build attack mapping from collected data

Load card_db and try to match

Build card_db from CSV (available in dataset)

Cell 12: Benchmark smart attack agent vs simple attack-first

Inline smart attack agent

Cell 13: Deck benchmark — Lightning vs Water

Read Lightning deck

Cell 14: Lean Water deck benchmark

Cell 15: Board-dev vs smart attack-first opponent

Cell 16: Stress test — 1000 games with board-dev

Cell 17: Test FULL board-dev (evolve+ability+attach+play) vs random

Cell 19: Board-dev vs Board-dev (self-play) to check for crashes

Official sample random agent

Run one game, return winner (0, 1, or 2 for draw)

Wilson score interval for win rate

Run N games, return win rate with CI

Load EN_Card_Data.csv (raw reference). Real headers: 'Card ID','Card Name','HP','Type',...

Heuristic agent. Dispatch on select.TYPE (11 vals), refine with context.
Action = list of indices into select.option, length in [minCount, maxCount].

Return index of YES (type 1) or NO (type 2) based on context.

Pick a NUMBER option. Maximise draws; minimise self-damage counters.

Generic card selection refined by context.

Rough static value of a card option (higher = keep/take).

Highest-damage legal attack.

MAIN is called repeatedly within a turn until ATTACK or END is chosen.
Strategy: develop the board FULLY before attacking.
  1. EVOLVE (free, strengthens board)
  2. ABILITY (free value)
  3. ATTACH energy (build toward attack) - once/turn, engine enforces
  4. PLAY cards (supporters/items/bench pokemon)
  5. RETREAT only if active is stuck/weak (skip by default - costs energy)
  6. ATTACK with highest damage (only when no dev left)
  7. END
Attacking ends the turn, so it MUST be last resort each MAIN cycle.

Agent that logs every select, then plays randomly.
