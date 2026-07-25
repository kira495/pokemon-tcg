# **Pokémon Battle Visualizer**

> Extracted from `stpeteishii__pok-mon-battle-visualizer.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 2 -->

# **Pokémon Battle Visualizer**

<!-- notebook cell 3 -->

https://www.kaggle.com/competitions/pokemon-tcg-ai-battle

https://www.kaggle.com/datasets/kaggle/pokemon-tcg-ai-battle-episodes-2026-07-11

https://www.kaggle.com/code/stpeteishii/pok-mon-battle-visualizer

<!-- notebook cell 4 -->

## Game Rules (Pokemon TCG — "Limited Card Battle" / cabt)

This replay is from a **Pokemon Trading Card Game** match (a "Limited"-format variant, meaning smaller/simplified decks rather than full constructed decks). The core rules the pipeline needs to know about:

- **Objective**: each player starts with 6 **prize cards** face-down. Whenever you knock out (KO) an opponent's Pokemon, you draw one prize card. First to claim all 6 prizes wins — **unless** a player runs out of Pokemon to put into their Active slot, or runs out of cards to draw, in which case they lose immediately regardless of the prize count.
- **Board layout per player**: 1 **Active** Pokemon slot (the one currently in battle) + up to 5 **Bench** slots (reserves).
- **Each Pokemon** has HP/max HP, can have **Energy cards** attached (fuel for attacks — here two types appear: Colorless "Basic Energy" and "Telepath Psychic Energy"), and can **evolve** (Abra → Kadabra → Alakazam is the chain seen in this match).
- **Turn structure**: draw a card, optionally play Trainer/Supporter cards, attach one Energy, evolve, retreat the Active Pokemon, then attack (which can trigger a coin flip for effects/damage).
- **Hidden information**: each player's own hand is private; the opponent's hand size is known but its contents are not — this is what makes it a genuine imperfect-information game (unlike the poker notebook where hole cards are also hidden, the *mechanism* here is different but the visualizer needs to respect it the same way).

## Pipeline Explanation

**1. Load raw replay** (`load_json_game`)
Reads the Kaggle Game Arena JSON: match id, team names, final rewards/statuses, and the raw `steps` array (one entry per agent decision, not per turn).

**2. Build card database** (`build_card_database`)
The only place card *names* appear is a one-time full-decklist dump embedded in step 0's debug payload. The script walks the entire JSON to collect every `{id, name}` pair it can find, then classifies each id as **Pokemon** (appears in an active/bench slot with HP), **Energy** (appears in a Pokemon's attached-energy list), or **Trainer** (everything else, by elimination).

**3. Event narration** (`label_log`)
Each step carries a `logs` list of low-level engine events tagged with an integer `type` (draw, play Pokemon, attach energy, evolve, attack, retreat, coin flip, etc.). Since these type codes aren't documented, the script infers a human-readable label for each from context (card ids involved) and falls back to a generic `"(type N)"` label for anything unrecognized — this keeps the output honest rather than guessing.

**4. Normalize into per-step board snapshots** (`build_states`)
This is the trickiest part structurally:
- Each Kaggle step has *two* log entries (one per agent), but only one is `"ACTIVE"` (the one actually making a choice) — this becomes the `acting_player` for that frame.
- Board state (`observation.current`) is written from **one player's point of view** and hides the opponent's hand — but Active/Bench/HP/prizes/discard/counts are public either way, so the script just takes whichever side's `current` is populated.
- Some steps have no board data at all (mainly step 0, before setup); the previous snapshot is carried forward so the GIF never blanks out.
- Duplicate logs from both sides describing the same public event are de-duplicated.

**5. Knockout / prize summary** (`build_prize_events`)
Tracks each player's remaining-prize count frame by frame; a drop means that player just scored a KO. This is the direct analogue of the poker script's per-hand win/loss table.

**6. Render board** (`PokemonBoardRenderer`)
Draws two zones (opponent on top, self on bottom): bench row + centered Active slot, each Pokemon shown with name, HP bar (color-coded green/yellow/red by remaining %), attached-energy pips, plus hand/deck/discard counts and a prize-pip track. A caption bar at the bottom shows turn number, who's acting, and the narrated event(s).

**7. Export** (`ReplayExporter`)
Same pattern as the poker notebook: one animated GIF across all steps, plus a full directory of per-step PNGs.

**8. Charts**
- **Prize race** (poker's "bankroll curve" analogue): prizes taken by each side over time, with a dashed line at 6 (the win threshold).
- **Total HP swing** (poker's "win-equity" analogue, since this game has no built-in equity metric): sum of each side's active+bench HP over time — a proxy for momentum, since poker's win probability field doesn't exist in this dataset.

**9. Final state**
Renders the last board state at a larger scale and reports the winner from the top-level `rewards`.

In the sample match, this pipeline surfaced something non-obvious from raw logs alone: **bono led 5–1 on prizes but still lost** — visible immediately in the prize-race chart, pointing to a loss by exhausting resources (e.g. no Pokemon left to play, or deck-out) rather than by prize count.

<!-- notebook cell 9 -->

https://www.kaggle.com/code/stpeteishii/checkers-progress-analysis-in-checkers-gameplay

https://www.kaggle.com/code/stpeteishii/chess-game-progress-analysis-in-chess-gameplay

https://www.kaggle.com/code/stpeteishii/game-analysis-in-five-in-a-row-gameplay

https://www.kaggle.com/code/stpeteishii/poker-analysis-in-poker-heads-up-gameplay

https://www.kaggle.com/code/stpeteishii/pok-mon-battle-visualizer
