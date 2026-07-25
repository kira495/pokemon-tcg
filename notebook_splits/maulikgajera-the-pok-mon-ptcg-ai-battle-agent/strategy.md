# Lucario vs the Crustle Wall: a Meta-Aware Agent

> Extracted from `maulikgajera__the-pok-mon-ptcg-ai-battle-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Lucario vs the Crustle Wall: a Meta-Aware Agent

**PTCG AI Battle Challenge — Simulation track.** Run All and it writes `deck.csv`, writes a hardened `main.py`, builds a ready-to-submit `submission.tar.gz`, and proves the agent against the day-1 meta.

This builds on v7's proven Mega Lucario ex rule-based policy. v8 re-validates every claim v7 shipped with against the actual `cg` simulator and changes what the data says to change:

1. **The deck list reverts to the original.** v7's "retuned" list was claimed to win both the neutral and Crustle matchups. Re-running those exact tests (see the matchup cell) shows the *original* list is equal-or-ahead in both -- so v8 ships it instead. Full numbers below.
2. **It answers the Crustle wall**, same as v7: routes damage through non-ex Hariyama instead of feeding Mega Lucario ex into Crustle's *Mysterious Rock Inn*.
3. **It never crashes** -- every decision is wrapped so an odd state can't throw.
4. **The forward-search hook now actually runs.** v7 shipped `search_begin`/`search_step` calls that don't match the real API signature, so every call raised immediately and silently fell back to the heuristic -- `USE_SEARCH` had no effect either way. v8 fixes the call signature, a memory leak (missing `search_end()`), and a perspective bug in the evaluator. It's genuinely working now (verified: 300+ self-play games, zero crashes, no memory growth) -- but A/B testing shows it currently **loses** to the plain heuristic (~5-10% win rate, overriding the heuristic's own pick ~60% of the time), so it ships **off** by default. Left in, documented, as a real foundation for whoever wants to improve the board evaluator.

<!-- notebook cell 2 -->

## What you get

| File | Purpose |
|---|---|
| `deck.csv` | 60 card IDs, one per line |
| `main.py` | The agent: proven heuristic + crash-safety + a now-working (but disabled) search hook |
| `submission.tar.gz` | `main.py` + `deck.csv` + `cg/`, ready to upload |

> **How submission works here.** Unlike a typical Kaggle comp, you don't submit a `submission.csv` -- you submit an **agent bundle**. `/kaggle/input` is just a source of the `cg/` engine files and card data used to build that bundle.

<!-- notebook cell 3 -->

## The Day-1 meta: the Crustle wall 🦀

On day 1 the leaderboard filled with **Crustle** decks. Crustle (card **345**) has the ability *Mysterious Rock Inn*: it takes **zero damage from the opponent's Pokémon ex.**

That wrecks almost every strong deck, because the meta is built on **ex** attackers — including this one. **Mega Lucario ex** is a mega-ex, so a naive Lucario agent swings its 270-damage attack into Crustle for **0**, turn after turn, and throws a matchup it should be able to fight.

**The counter is already in the deck.** **Hariyama** (674) is a **non-ex** 210-damage attacker, and the ability only blocks *ex* attackers — so Hariyama hits the wall at full force and one-shots a 150-HP Crustle. This notebook makes the policy **Crustle-aware**: when the opponent's active is Crustle, it stops feeding it ex attacks and instead routes damage through Hariyama (or Boss's Orders a non-Crustle target). The matchup test at the end shows the **before/after**.

Other angles worth exploring (strategy section): non-ex attackers, ability-ignoring effects, bench damage, and out-tempoing the wall before it heals.

<!-- notebook cell 4 -->

## 1. Write `deck.csv` — re-validated against the original

v7 shipped a "retuned" list with specific claimed deltas (mulligan rate, Crustle matchup). Re-running the actual matchup tests against the real `cg` simulator (see the matchup cell below) does **not** reproduce those numbers, and — new in this pass — neither claim actually clears a significance test:

| Test (this kernel, real engine) | Retuned list | Original list | Test used | Result |
|---|---|---|---|---|
| Neutral A/B, head-to-head (120 games, one shared game set) | 45.8% (55/120) | 54.2% (65/120) | one-sample z-test of 65/120 vs 50% | **not significant** (p≈0.36); Wilson 95% CI on the original's win share is [45.3%, 62.8%] — comfortably straddles 50% |
| vs. Crustle wall, policy ON (100 games each, two *independent* game sets) | 68.0% | 69.0% | two-proportion z-test | **not significant** (p≈0.88) — correctly called "tied" |

The original list is even-or-ahead on both axes that were actually tested, so v8 still ships it (`USE_RETUNED_DECK = False` below) — but it should be reported as a **modest, statistically inconclusive edge**, not as a settled win. Two different designs are at play here and need two different tests (see the stats-toolkit cell below for why): the neutral A/B is one shared 120-game set where a win for one deck *is* a loss for the other (single proportion, tested against 50%), while the Crustle matchup is two separate game sets, one per deck (genuinely independent samples, tested against each other). Collapsing both into the same two-proportion formula — as an earlier pass at this analysis did — understates the neutral A/B's uncertainty.

This is still a good general lesson for the competition: a deck change that looks good on paper (lower mulligan rate, more searchers) can still net negative once you actually run it through self-play, because the policy in `main.py` is hand-tuned around specific card ratios. **Always A/B in the real engine before trusting a deck-tuning argument — and check the result against a null of "no difference," not just against the other raw percentage.**

The list stays inside the Lucario shell on purpose: the policy in `main.py` is hardcoded to these cards, so a foreign netdeck would be piloted badly.

<!-- notebook cell 6 -->

## 1b. Stats toolkit (R1/R2/R3) -- significance, not raw percentages

Two *different* experimental designs show up in this notebook, and each needs its own test. Using the wrong one silently changes how confident the conclusion actually is:

- **Neutral A/B (retuned vs. original, head-to-head in the *same* game set).** A win for one deck is a loss for the other, so `wins_original + wins_retuned == n`. This is a **single proportion** (e.g. "original deck's win share of 120 games"), tested against a null of 50% with a one-sample z-test / Wilson CI -- not two independent samples.
- **Crustle matchup (retuned-vs-Crustle-agent and original-vs-Crustle-agent are two *separate* game sets).** These genuinely are independent samples, so the **two-proportion z-test** is the right tool here.

Treating the head-to-head number as if it were two independent 120-game trials (as an earlier draft of this analysis did) understates its uncertainty -- it doesn't match the actual standard error of a single shared game set. `required_n_one_sample` below also follows R3: compute the sample size a claimed effect actually needs *before* trusting a result, rather than rationalizing it after the fact.

<!-- notebook cell 8 -->

## 2. Write `main.py`

The agent below is built around the organizers' tuned Mega Lucario ex policy, with these additions, all marked in the code:

- **`agent()` wrapper** -- parses the observation, optionally runs search, and on *any* exception returns a guaranteed-legal move instead of crashing.
- **`_legal_fallback()`** -- the safety net: the first `minCount` distinct option indices.
- **`search_plan()`** -- single-turn lookahead via the engine's forward model. Fixed in v8 (correct `search_begin` call signature, no more memory leak, no more perspective bug) and genuinely working now, but `USE_SEARCH = False` by default because validated A/B testing showed it currently loses to the plain heuristic -- see the strategy section for the full story and what's left to do before flipping it on.

**Deck-out guard:** below `LOW_DECK_COUNT` (8) cards left, the agent stops firing draw-heavy actions (Carmine / Lillie / Lunatone's draw) so it can't deck itself out in long, grindy games -- exactly the games the Crustle matchup produces.

**Setup & discard intelligence:** the agent scores the bench-setup, to-bench, discard, and damage-counter choices instead of leaving them to chance -- it benches the Riolu (Lucario) line first, protects key pieces when forced to discard, and places damage counters on the highest-prize target. These are the silent decisions that decide close mirror games.

<!-- notebook cell 10 -->

## 3. The `cg/` engine folder

The agent imports from `cg.api`, so the archive must include the `cg/` folder that ships with the competition's sample submission files. You don't edit it — the cell below locates it under `/kaggle/input` automatically.

<!-- notebook cell 12 -->

## 4. Verify the archive

`main.py` must sit at the **top level** of the archive (not nested in a sub-folder), alongside `deck.csv` and `cg/`.

<!-- notebook cell 14 -->

## 5. Validation-safety check + matchup tests

Games run directly on the engine via `cg.game.battle_start` (clear winner index, fast). This proves three things before submitting:

- **0 errors across the games** -> survives the mirror, so it passes validation and keeps playing on the ladder.
- **Crushes a random agent** -> the policy is doing real work.
- **Crustle before/after** -> with `CRUSTLE_AWARE` off the agent feeds ex attacks into the wall; with it on it routes through Hariyama. We reconstruct the day-1 Crustle deck as a sparring partner (card IDs resolved at runtime; skipped cleanly if the card pool can't be resolved).

<!-- notebook cell 16 -->

## Strategy: from a safe baseline to a strong agent

Most of the ladder runs a near-identical copy of the sample agent, so beating the median is realistic. Three levers move rating, in decreasing order of payoff -- and v8 actually pulled on all three, with real numbers below instead of speculation.

### Lever 1 -- The deck (modest payoff, honestly reported)
Choosing the 60 cards matters more than fine-tuning the policy, in principle. v7 shipped a "retuned" list based on an *a priori* mulligan-rate argument that was never actually run through self-play. Doing that here: the original list has a **modest, statistically inconclusive edge** in the neutral matchup (54.2% vs 45.8% head-to-head, one-sample p ~ 0.36, Wilson 95% CI [45.3%, 62.8%] -- straddles 50%) and is statistically **tied** in the Crustle matchup (69.0% vs 68.0%, two-proportion p ~ 0.88). Neither clears significance on its own. It still ships, because it's even-or-better on both tested axes and never worse -- but that's a tie-break, not a confirmed win. Reliably confirming an 8pp-sized edge at 80% power would need ~800 games in this head-to-head design (see the stats-toolkit cell), so treat the deck choice as provisional until that's run. **Lesson: always A/B a deck change in the real engine (alternate who goes first to remove seat bias) -- and check the result against a null of "no difference" with the test that matches the actual game design, not just against the other raw percentage.**

### Lever 2 -- Lookahead via the engine's forward model (now actually tested)
The `cabt` engine exposes `search_begin(...)`, `search_step(search_id, select)`, and `search_end()`. v7 left this off behind `USE_SEARCH` with instructions to "probe which call form works" -- but the shipped call (`search_begin(sbi)`, one argument) doesn't match the real signature (7 positional args: your_deck, your_prize, opponent_deck, opponent_prize, opponent_hand, opponent_active, plus the observation) -- so every call raised, and the flag did nothing either way.

v8 fixes this properly: a real information-set determinization (your own deck/prize reconstructed almost exactly from what you've seen; the opponent's hidden zones filled with a harmless generic guess, since the rollout never actually simulates their turn), the missing `search_end()` call (without it, memory grew ~150MB/game and OOM-killed long sessions), and a perspective bug in the evaluator (the engine's `yourIndex` means "whoever must act in this observation", not "us" -- it flips once a rollout crosses past your own turn's `END`, and the original scoring silently started evaluating the board *for the opponent* at that point).

With all three fixed, search runs cleanly: 300+ self-play games, zero exceptions, flat memory, worst observed cumulative time per player in a single game ~3 seconds against a 600-second budget. But head-to-head against the plain heuristic (120 games), search **lost badly** -- about 5-10% win rate, overriding the heuristic's own top-ranked action roughly 60% of the time. The simple linear `evaluate_state()` (energy count, HP, hand size, prize differential) just isn't a good enough proxy for board value next to the heuristic's own deck-specific scoring, which already knows about Crustle-immunity, prize-trade economics, and specific card interactions that a few linear terms can't capture. **`USE_SEARCH` stays `False`.** The working, bug-fixed implementation is left in `main.py`, clearly commented, as a real starting point. The plumbing is no longer the bottleneck -- `evaluate_state()` is: a small learned value function (logistic regression or a shallow MLP over board features, trained on self-play outcomes the same way AlphaZero-style value heads are, rather than a handful of hand-picked linear terms) is the single highest-payoff next step here, since everything else in this notebook is optimizing a policy that's already close to its own ceiling.

### Lever 3 -- Imitation / RL from top replays (long game, untouched)
Top-rated episode replays are exported daily and downloadable via the CLI. Use them for behavior cloning, then self-play RL against a pool of your own agents. This is the path to the top of the table over the full two months -- out of scope here.

### Ladder mechanics worth exploiting
- 5 submissions/day; only your **latest 2** are scored -- don't waste slots on untested agents.
- Starts at mu=600 with wide uncertainty, so early games are frequent; an honest upgrade pays off fast.
- Margin of victory doesn't affect rating -- only win/draw/loss.
- Validation plays you against a copy of yourself, so the agent must survive the mirror (hence the crash-safety wrapper).

### v7 -> v8 net result
Head-to-head, v8's exact shipped configuration (original deck, bug-fixed `main.py`, search off) against v7's exact shipped configuration (retuned deck, original `main.py`) over 150 games, alternating seats: **v8 won 60.7%** (91-59, zero errors). Unlike the neutral-deck-only A/B above, this one *does* clear significance -- one-sample test of 91/150 against 50% gives p ~ 0.009 -- so this is the one confirmed, ship-worthy number in the notebook, and it's the one this notebook is actually betting on.

<!-- notebook cell 17 -->

## 6. Building the upgrade: a learned `evaluate_state()`

This section actually implements the highest-payoff next step called out above, instead of just describing it: collect self-play data with the currently-shipped, trusted heuristic; train a small value-regression head over a richer feature set; and re-validate search-with-learned-eval against the plain heuristic using the *same* significance tooling from the stats-toolkit section (R1/R2), rather than eyeballing a win rate.

**Honesty check on what's below:** these cells need the real `cg` engine (Kaggle-only, not available in every environment this notebook might be opened in), so they're written to run *after* cell 14 in the same session and will no-op with a clear message if that context isn't present. Treat any numbers they print as what running them actually produced, not a promise -- the whole point of this section is to gate the decision on a real test (R2: ship only if the CI excludes 50%), not on hope that a fancier model must be better.

**How to use this, end to end:**
1. Run cells 1-14 as normal (writes `main.py` with the new `extract_features`/`evaluate_state_learned` scaffold already in it, `USE_LEARNED_EVAL=False` by default).
2. Run the three cells below: collect data -> train -> validate.
3. Only if the validation cell reports a significant win: flip `USE_SEARCH = True` and `USE_LEARNED_EVAL = True` in cell 2 (the `main.py` writer), re-run cell 2, then re-run cell 6 (tar packaging) so `value_weights.json` gets bundled into `submission.tar.gz`.
4. Otherwise: leave both flags `False`. A negative or inconclusive result here is itself useful information -- it means the feature set or the amount of self-play data needs work before this lever pays off, and the notebook should say that rather than shipping an untested change.

<!-- notebook cell 21 -->

## 7. Architectural upgrades (R4-R7)

R4 (learned `evaluate_state()`) is already implemented above as a regression head, not `LogisticRegression` -- the target here is a 3-way outcome (+1/0/-1 including draws), and a continuous regression target is the more natural fit for that than a binary classifier; `sklearn.linear_model.LogisticRegression` or a small `MLPRegressor` are drop-in swaps for `train_value_model` in the training cell above if you want to compare. What's new below:

- **R5 (PIMC):** `main.py` now samples `PIMC_SAMPLES` independent determinizations per candidate action and averages the score, instead of trusting one guess (`USE_PIMC`, off by default). Validated the same way as everything else in this notebook -- against a real significance test, not a raw percentage.
- **R6 (deck optimization loop):** Bayesian optimization (`skopt.gp_minimize`) over the same flexible card pool the existing decks already draw from, using self-play win rate against a small opponent pool as the black-box objective, with a repair step that guarantees every sampled point is a legal 60-card deck. The optimizer's pick is then validated with the same one-sample test as the neutral A/B earlier -- R6 doesn't get to skip R1/R2 just because it's automated.
- **R7 (archetype tracking):** `classify_archetype()` in `main.py` buckets an opponent by revealed cards, and `weighted_matchup_score()` combines per-archetype win rates by observed frequency. **Important limitation:** this notebook only has access to its own self-play games, not real ladder traffic, so the frequencies below are a stand-in, not the actual meta share. Real frequencies require downloading episode replays from the competition's Submissions page and running the classifier over those -- the cell explains exactly where that hook goes.

All three cells below need the real `cg` engine from cell 14 in this same session, same as Section 6.
