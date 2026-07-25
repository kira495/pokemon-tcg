# Live Submission Audit and Plan

> Extracted from `ravi123a321at__i-have-one-rear-card.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Live Submission Audit and Plan

- Previous submitted Archaludon metal-tempo agent finished at 812.8, below the older 937.8 baseline.
- Replay inspection showed the package ran correctly, but the strategy lost key games into Starmie and split Mega Lucario rather than acting like a rank-1 counter.
- Current rank 1 is ShumpeiNomura at 1428.6, which strongly suggests a robust non-linear control/search plan rather than a plain sample-deck tempo script.
- This notebook submits a Great Tusk plus Crustle LibraryOut control agent, preserving the official Simulation format: root main.py, deck.csv, and cg/ inside submission.tar.gz.
- Runtime target is well below 15 minutes because it only writes files and builds the archive; no training or internet access is required.

<!-- notebook cell 2 -->

# Control and Library Out: Crustle / Great Tusk / Terrakion Rule-based Agent

This notebook builds a Kaggle submission for **Pokémon TCG AI Battle**.

It has been about 15 years since I last engaged with Pokémon cards (I don't recall exactly when I last played), so this competition has been a fascinating experience for me.

The concept for this deck focused on destroying  a large number of cards from opponents library—a strategy seen in the durable Crustle and Lucario decks that were popular during the early stages of the competition.
Drawing on memories from 15 years ago, I also recalled the risk of losing by "Library out" (running out of cards in the library). Having enjoyed control decks in *Duel Masters*, I wondered if I could aim for a victory via LO—an unconventional approach.
By adding Great Tusk and some supplements to the Crustle deck, the strategy worked well for a time.
Although the card list included Grass-type Pokémon that seemed compatible with an LO strategy (Durant EX and Mega Heracross EX), I couldn't get them to work effectively in my own testing.

The deck has two main weaknesses: Lucario decks that have fully set up in play and are prepared to counter Crustle, and the risk of decking myself out. The former is self-explanatory; regarding the latter, the "Explorer's Guide", which accelerates the LO process—also destroys my own library, making it difficult to manage the pace. 

I also developed this rule-based agent in consultation with ChatGPT, but it isn't fully functional yet. Calling all volunteers: please help create a powerful version of this agent!

<!-- notebook cell 3 -->

### The deck is a rule-based control list built around three jobs:

1. Use **Great Tusk** as the primary deck-out attacker(Great Tusk does not really attack).
2. Use **Dwebble / Crustle** to stabilize the board and buy turns and wait opponet's LO.
3. Use **Terrakion** as a compact backup attacker.

<!-- notebook cell 4 -->

## Deck list

The list is fixed at 60 cards. The table below is for readability; the actual submission uses the card IDs written to `deck.csv` later in this notebook.

<!-- notebook cell 6 -->

## Agent rules

The full rule-based agent is written directly in the next cell. The main rule groups are:

- Prefer **Great Tusk** lines when it can attack and safely pressure the opponent's deck.
- Prioritize **Explorer's Guidance** before Great Tusk attacks when it increases the library-out pressure.
- Use **Dwebble / Crustle** to build a stable board state, especially when a wall plan is stronger than immediate attacking.
- Use **Boss's Orders** and **Lisia's Appeal** to control the opponent's Active Pokémon.
- Attach energy toward a ready Great Tusk first, then stabilize Crustle or Terrakion when needed.
- Avoid unnecessary self-decking when the remaining deck count is low.

The implementation is a scorer over legal options. Every legal option gets a numeric score, and the agent returns the best-scoring option indices.

<!-- notebook cell 10 -->

## Build submission

This cell creates `submission.tar.gz` from `main.py`, `deck.csv`, and the official competition `cg` API directory. It searches both common Kaggle layouts used for the Pokémon TCG AI Battle competition input, including the `competitions/pokemon-tcg-ai-battle` path used by the reference rule-based notebook.

<!-- notebook cell 12 -->

## Output

After running the notebook, submit:

`/kaggle/working/submission.tar.gz`
