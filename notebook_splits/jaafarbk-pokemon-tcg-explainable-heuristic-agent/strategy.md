# Pokemon TCG AI Battle: Explainable Heuristic Agent

> Extracted from `jaafarbk__pokemon-tcg-explainable-heuristic-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokemon TCG AI Battle: Explainable Heuristic Agent

A self-contained walkthrough of the agent submitted to Kaggle's
[Pokemon TCG AI Battle](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle)
competition: a legal-action-filtering, tactics-first, prize-centric heuristic
pipeline. No black-box model, every decision rule below is a short, named,
readable Python function.

<!-- notebook cell 2 -->

![A friendly robot weighing its next move at the card table](attachment:hero_card_table.jpg)

<!-- notebook cell 3 -->

## 1. Overview

This notebook presents the agent behind two ladder submissions to the
**Pokemon TCG AI Battle** (`cabt` engine) competition:

- **v1, official baseline**: the competition's own sample submission
  (uniform-random legal-action selection), submitted to confirm the pipeline
  end-to-end before any strategy work began.
- **v2, strategic heuristic agent**: this notebook's agent, a never-crash
  envelope wrapping a tactics-then-evaluation decision pipeline.

The competition simulates a two-player Pokemon Trading Card Game match. Each
turn the engine hands the agent a `select` object listing legal move
indices; the agent returns which indices to take. At deck-selection time
(`select is None`), the agent instead returns a legal 60-card deck. A crash
or timeout is an immediate loss, so every layer of this agent is designed to
degrade to a safe, legal fallback rather than raise.

> **Note:** This public notebook describes the approach; exact heuristic implementations and tuned weights are withheld while the competition is live.

<!-- notebook cell 4 -->

## 2. TL;DR, How the Agent Plays

- **Never crashes.** Every decision path is wrapped so a malformed/unexpected
  observation still returns a legal action instead of raising (`src/agent/envelope.py`).
- **Checks the clock first.** If the shared 600s time budget is running low,
  the agent skips deliberation and goes straight to the fast tactical path.
- **Takes a free knockout when one exists.** An available lethal attack is
  taken outright, before any heuristic is consulted.
- **Develops the board before attacking.** Attaching energy, playing
  Pokemon, and evolving are preferred over ending the turn on an early,
  often weak, attack, this single fix took the pipeline from a 6.3% to an
  83.3% win rate against random play (see Section 9).
- **Values board state by named, human-readable weights**, not a trained
  model, so a reviewer can read six lines and know exactly what the agent
  cares about (Section 5).

<!-- notebook cell 5 -->

## 3. Solution Strategy

The brief's own constraints point directly at a heuristic pipeline over a
trained model:

- **Explainability is a first-class requirement.** The core value statement
  for this project is a win rate a human reviewer can understand from
  reading code in 5-10 minutes, a linear, named-weight evaluation function
  is legible in a way a trained policy is not.
- **The public competitive baseline is rule-based.** The best-known public
  agent for this competition (a competitor repo referenced in this
  project's own research) is Elo ~836 and is itself heuristic, evidence
  that heuristics are competitive here, not a fallback choice.
- **Simplicity bias is explicit project policy**: prefer strong-and-clear
  over marginally-stronger-and-complicated unless the performance gap is
  substantial.

The resulting architecture (Section 4) is a strict priority pipeline:
**legal-action filtering, tactical safety net, named-weight state
evaluation, optional shallow lookahead.** Every layer was tested against a
random-legal baseline in the local harness before being kept (Section 9),
and two candidate extensions, depth-1 lookahead and two weight variants --
were tested and honestly rejected when they did not clear the statistical
bar (Section 10).

<!-- notebook cell 6 -->

## 4. Agent Architecture

`decide_action(obs_dict)` (`src/strategy/pipeline.py`) runs, in order:

1. **Clock watchdog**, reads `obs_dict["remainingOverageTime"]`; below a
   conservative threshold, the rest of this turn's decision takes the fast
   tactical-only path (never skips step 2-4, only step 5).
2. **Classify options** by `OptionType` (`ATTACK`, `ATTACH`, `EVOLVE`,
   `RETREAT`, `END`, ...) from the engine's own option-type field.
3. **`take_lethal`**, an available knockout on the opponent's active
   Pokemon wins the decision outright, before any heuristic runs.
4. **Develop-before-attack heuristic**, prefer any non-`ATTACK`/non-`END`
   option (attach energy, play/evolve a Pokemon, use an ability, retreat)
   over attacking; attack only once nothing else is offered.
5. **`veto_losing`**, corrects an obviously-losing candidate (e.g.
   selecting `END` when a safe `ATTACK` was available).
6. **`score_state`** (Section 5), consulted only when the watchdog did not
   force the fast path; establishes the scoring call site for future
   lookahead/search comparisons.

| Component | File | Purpose |
|---|---|---|
| `envelope.decide` | `src/agent/envelope.py` | Never-crash outer shell; deck-selection branch; legal-random fallback |
| `options.OptionType` | `src/strategy/options.py` | Classifies each legal option by its engine-provided `type` field |
| `tactics.take_lethal` / `veto_losing` | `src/strategy/tactics.py` | Tactical safety net: always take a free knockout, never pick an obviously losing option |
| `clock.should_use_fast_path` | `src/strategy/clock.py` | Conservative time-budget watchdog (never assumes ample time) |
| `evaluation.score_state` | `src/strategy/evaluation.py` | Named-weight linear evaluation of the current board state |
| `pipeline.decide_action` | `src/strategy/pipeline.py` | Wires the above into the priority order listed above |
| `strategic_agent.agent` | `src/agent/strategic_agent.py` | Wires `decide_action` into `envelope.decide` as the gameplay policy |

If the pipeline has no strategic preference, `decide_action` returns `None`,
signalling the envelope to fall back to its already-proven random-legal
selection, the strategy layer never re-implements legality handling.

<!-- notebook cell 7 -->

![Figure 1, The decision pipeline: engine observation → never-crash envelope → clock watchdog → tactical rules → development heuristic → action.](attachment:decision_pipeline.png)

*Figure 1, The decision pipeline: engine observation → never-crash envelope → clock watchdog → tactical rules → development heuristic → action.*

<!-- notebook cell 8 -->

## 5. State Evaluation

`score_state(obs_dict)` is a linear combination of **named, one-line-
explained** weighted features, every coefficient is a module-level
`WEIGHT_*` constant with an intuition comment, so a reviewer can read the
weight list and know what the agent values in under a minute. Values are
small, round, hand-chosen numbers for relative ordering (not tuned against
real match data, see Section 10's honest note on the two weight variants
that were tried and rejected).

<!-- notebook cell 9 -->

`score_state` combines **six named, one-line-explained weighted
features** from `you`'s perspective (higher is better for `you`):

1. **Prize lead**, prizes remaining is the literal win condition
   (fewest-remaining-wins), so this factor dominates every other term on
   purpose.
2. **KO threat**, a near-term knockout on the opponent's active Pokemon
   directly advances the prize race next turn, so it outweighs
   slower-building terms (but is a coarse state-value signal, not a lethal
   guarantee, the authoritative lethal check is a separate tactical rule,
   Section 4 step 3).
3. **HP / damage advantage**, total HP across active + bench, yours minus
   the opponent's; weighted small per point, since many HP points of
   cushion are worth roughly one prize-swing's worth of safety margin.
4. **Energy efficiency**, attached energy is banked progress toward
   future attacks, rewarded modestly since it is potential, not yet a
   scored prize.
5. **Bench development**, each healthy bench Pokemon is a future
   attacker and a backup KO target for the opponent to spend a turn on, a
   resilience buffer.
6. **Resource preservation**, cards remaining in the deck guard against a
   deck-out loss, a real but secondary risk compared to the active prize
   race, so weighted lightly.

The function returns `0.0` for a missing/malformed board state (it never
guesses and never raises). **The exact numeric weight values and the full
implementation (board-state parsing, the KO-threat ratio calculation) are
withheld while the competition is live**, see the note in Section 1.

<!-- notebook cell 10 -->

`score_state` is consulted *after* the tactical layer (Section 4, step
6) and values the *current* board state, using it to compare multiple
*simulated future* states (real lookahead/search) is the optional layer
described in Section 10.

<!-- notebook cell 11 -->

## 6. Agent Implementation

### The never-crash envelope

`envelope.decide` is the outer shell every ship agent wraps around its
strategy: it branches on the deck-selection phase, otherwise delegates to an
injected `policy` (here, `decide_action`), and validates the policy's
result before trusting it, any invalid result, `None`, or raised exception
falls back to a proven random-legal selection. The whole body runs inside a
top-level `try/except` so this function itself never raises.

<!-- notebook cell 13 -->

### `decide_action`'s priority order

The full tactics/scoring pipeline (`take_lethal` -> develop-before-attack ->
`veto_losing` -> `score_state`) is defined in `src/strategy/pipeline.py` and
walked step-by-step in Section 4. In short: an available knockout is taken
outright before anything else runs; otherwise any board-development option
(attach energy, play/evolve a Pokemon, use an ability, retreat) is preferred
over attacking, with attacking only chosen once no development option is
offered; a final tactical veto corrects an obviously-losing candidate before
`score_state` is consulted. **The concrete implementation of this ordering
and of the tactical rules (`take_lethal`, `veto_losing`, including the
weakness/resistance damage math) is withheld while the competition is
live**, see the note in Section 1. This develop-before-attack reordering
was this project's single largest measured win-rate improvement (Section 9).

<!-- notebook cell 14 -->

### Deck loading and the shipped `agent()` entry point

`strategic_agent.agent` is the exact function the Kaggle submission's
`main.py` exposes as its `agent(obs_dict) -> list[int]` entry point, it
wires `decide_action` in as `envelope.decide`'s gameplay policy, sourced
from this module's own `read_deck_csv`.

<!-- notebook cell 16 -->

### Card data (generated constants, excerpt only)

`score_state`'s KO-threat term and `tactics.take_lethal` both read static
card/attack stats from `src/strategy/card_data.py`, a **generated**,
stdlib-only file (`CARD_STATS`, `ATTACK_STATS`) covering the full ~2,000-card
competition pool. It is never hand-edited and is far too large to reproduce
here in full; a small excerpt (2 cards, 3 attacks) is shown below purely to
illustrate the shape of the data these functions consume, and to prove the
scoring/tactics functions run cleanly against real (if partial) data.

<!-- notebook cell 18 -->

## 7. Local Evaluation

All numbers below are copied verbatim from `experiments/experiments.csv`
(gated via `scripts/evaluate.py`'s Wilson-CI statistical harness, `n=300`
decisive games per row) and are cross-checked by
`tests/check_number_traceability.py`, no number in this notebook is
hand-typed without a traceable source.

| Agent configuration | Games | Win Rate | 95% CI | Avg Match Time (local) |
|---|---|---|---|---|
| Random-vs-random (harness sanity baseline) | 300 | 52.7% | [0.470, 0.582] | 0.186s |
| Strategic slice, options-only, develop-first | 300 | 83.3% | [0.787, 0.871] | 0.165s |
| Full strategic agent vs random baseline | 300 | 92.7% | [0.891, 0.951] | 0.115s |
| **Final AGNT-07 gate** (shipped v2 champion) vs random baseline | 300 | **90.3%** | **[0.865, 0.932]** | 0.145s |

`Avg Match Time (local)` is `runtime / games` from each ledger row (wall-clock
seconds per full local match under `scripts/evaluate.py`'s harness, not a
per-move engine timer). The champion agent is the configuration shipped in
the v2 submission (v1 was the official random baseline, Section 1).

### Optional: live demo match

This cell attempts a single live match (shipped strategic agent vs. the
random-legal baseline) via `kaggle_environments`, purely to demonstrate the
agent running end-to-end. It is guarded: on Kaggle or any environment
without this repo's local modules / `kaggle_environments` available, it
prints a short message and continues rather than raising.

<!-- notebook cell 19 -->

![Figure 2, Every change had to survive this evidence-gated loop; variants ship only on a statistically significant IMPROVEMENT verdict.](attachment:improvement_loop.png)

*Figure 2, Every change had to survive this evidence-gated loop; variants ship only on a statistically significant IMPROVEMENT verdict.*

<!-- notebook cell 20 -->

*(The live demo-match cell that ran the shipped strategic agent end-to-end
via `kaggle_environments` is omitted from this public notebook because it
imports `src.agent.strategic_agent`, i.e. the withheld strategy code
directly. The results table above already reports this agent's evaluated
win rates from `experiments/experiments.csv`.)*

<!-- notebook cell 21 -->

## 8. Submission

`scripts/build_submission.py` deterministically assembles the shipped
`submission.tar.gz`:

1. **Inlines** `envelope.decide`, the full `src/strategy/*` pipeline, and
   `strategic_agent`'s `read_deck_csv`/`agent` via `inspect.getsource` into
   one stdlib-only `main.py`, no `kaggle_environments`/`ctypes`/`src`-tree
   import survives in the artifact (build-time leak guards assert this).
2. **Includes** the locked deck (`src/agent/deck.csv`, Section 9) and the
   ladder-matching `cg/` engine folder at the archive root (no wrapper
   directory).
3. **Self-checks** the assembled `main.py` before writing the archive: it is
   executed in a clean namespace against synthetic observations to prove
   the strategic policy is genuinely wired (not silently shadowed by the
   envelope's own random fallback) and that no dead code (e.g. the
   unshipped lookahead layer) survives.
4. **Builds byte-reproducibly**, deterministic tar/gzip metadata (`mtime`,
   `uid`/`gid`, empty gzip filename header) so two builds from the same
   source produce an identical archive.

This notebook does not perform a competition submission or print any
credential, `kaggle competitions submit` is a separate, explicit step run
outside this notebook, and no Kaggle credentials file or API token value is
referenced anywhere in this file.

<!-- notebook cell 22 -->

## 9. What Worked

- **Develop-before-attack ordering.** An initial "always prefer ATTACK"
  heuristic measured a **6.3% win rate** against random play (0-damage
  status attacks like Kyogre's Riptide were ending turns before any board
  development happened). Reordering to prefer any development option before
  attacking jumped the same matchup to **83.3%**, the single largest
  measured improvement in this project.
- **A conservative clock watchdog.** Timing out is an immediate loss, so
  the watchdog defaults to the fast tactical-only path on *any*
  missing/malformed `remainingOverageTime` reading, never assuming ample
  time is left.
- **Tactical safety net before scoring.** `take_lethal` and `veto_losing`
  always run, independent of the clock watchdog, a free knockout is never
  missed, and an obviously losing choice is never made, regardless of
  whether the slower evaluation layer gets to run this turn.
- **Empirically deciding the deck, not assuming it.** Two candidate decks
  were piloted by the *identical* strategic pipeline and gated head-to-head
  (300/300 games, 95% CI [0.987, 1.0]) rather than choosing a deck by
  intuition (Section 10 has the honest account of why the intuitively
  "simpler" deck actually lost).
- **A single, auditable evaluate-and-gate code path.** Every accept/reject
  decision in this project (deck lock, weight variants, lookahead) went
  through the same `gate_verdict` statistical gate, no verdict was ever
  hand-adjusted or eyeballed from a raw win rate.

<!-- notebook cell 23 -->

## 10. Limitations

- **Depth-1 lookahead did not clear the bar.** A shallow forward-model
  lookahead over ambiguous development choices was built and gated against
  the champion greedy pipeline: **141/300 (47.0%)** vs the champion's own
  record, a **NO-DECISION**, not an improvement, and honestly not
  shipped. The lookahead code exists in the dev-side pipeline but is
  stripped from the shipped `main.py` (Section 8's build-time dead-code
  guard).
- **Two weight-variant experiments were also NO-DECISION.** Raising the
  KO-threat weight and, separately, doubling the bench-development weight
  (Section 5) measured 271/300 (90.3%) and 268/300 (89.3%) respectively --
  both numerically above the 260/300 champion record they were gated
  against, but neither difference is statistically significant at `n=300`
  (overlapping 95% confidence intervals). Per this project's no-parameter-
  fishing policy, neither change was kept; the original weights (Section 5,
  values withheld) ship unchanged.
- **Local win rate vs. the ladder is not directly comparable.** Local
  evaluation (Section 7) is gated against a uniformly-random-legal
  opponent, a strong signal for regression-testing, not a ladder-rank
  prediction. The ladder's other competitors are of unknown but plainly
  non-random strength (a public reference agent for this competition is
  Elo ~836), so a ~90% local margin against random play does not translate
  into a proportionally high ladder rating. The shipped v2 submission's
  polled `publicScore` moved 600.0 (nominal) to 494.0 to 455.4 within about
  20 minutes of its first ladder matches resolving, consistent with an
  Elo-like rating still converging, not a defect in the local harness or
  the agent itself.

<!-- notebook cell 24 -->

## 11. Next Steps

- Re-poll the ladder rating for both submissions over a longer window to
  characterize whether v2's rating is still converging or has settled.
- Re-run the depth-1 lookahead experiment at a larger `n` (or against a
  stronger, non-random baseline) before concluding it is not worth
  pursuing, the current NO-DECISION reflects one `n=300` sample, not a
  larger-sample rejection.
- Consider deck-and-weights co-tuning as a joint search, now that both are
  individually locked, rather than the current sequential (deck-then-
  weights) ordering.
- Explore an engine-level rollout budget model that ties lookahead depth to
  the live `remainingOverageTime` reading, so deeper search is attempted
  only when the clock genuinely allows it.
