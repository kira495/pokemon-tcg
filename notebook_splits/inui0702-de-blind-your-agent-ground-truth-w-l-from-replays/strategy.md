# 🔍 De-blind your agent: ground-truth W/L from Episode replays

> Extracted from `inui0702__de-blind-your-agent-ground-truth-w-l-from-replays.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 🔍 De-blind your agent: ground-truth W/L from Episode replays

In an adversarial simulation competition, **local self-play proxies systematically mislead you.** Your win-rate against a fixed bot in a notebook is *not* your real ladder rating — you face a moving, diverse field, and a deck/policy that looks great locally can settle far lower (and vice-versa). The ladder is the only ground truth.

The good news: Kaggle records **every one of your games as a replay**, with both seats' observations *and* actions. This notebook shows how to pull your own submission's episodes and turn them into **real, per-matchup W/L and a settled-rating trajectory** — using only public Kaggle features and your own credentials.

It also documents a **non-obvious replay-decoding gotcha** (the action is off-by-one) that will silently corrupt your analysis if you miss it.

*This measures **your own** agent's results. Plug in your own submission id below.*

<!-- notebook cell 2 -->

## 1. Auth 
Add-ons → Secrets → add `KAGGLE_USERNAME` and `KAGGLE_KEY` (from your `kaggle.json`).

<!-- notebook cell 4 -->

## 2. List your episodes (Episode API) + download replays (public CDN)
`ListEpisodes` takes your `submissionId` and returns the games it played, each with the opponents' `teamId` and post-game `updatedScore` (their rating after the game). The replay JSON itself is on a **public CDN** — no auth needed for the download.

<!-- notebook cell 6 -->

## 3. Win/Loss + opponent strength (the cheap signal — no replay download needed)
Each episode already carries the result (your agent's `reward`: +1 win / -1 loss / 0 draw) and the opponent's `updatedScore`. So you can get your **real win-rate, and the rating of the field you actually faced**, from the episode list alone.

<!-- notebook cell 8 -->

## 4. Rating trajectory — judge by the *settled median*, not the peak
A TrueSkill-style rating starts at a default and converges over many games. A single peak episode is noise. Order your episodes by time and look at the **median of the last K** plus a rising/falling trend — that is your real level. (Chasing a transient peak is the single most common way to fool yourself.)

<!-- notebook cell 10 -->

## 5. ⚠️ The replay-decoding gotcha: the action is **off-by-one**
If you want per-decision analysis (what your agent chose, where it diverged), you must decode the replay correctly. The trap:

**The action that responds to the select shown in `steps[t][seat]["observation"]` is recorded at `steps[t+1][seat]["action"]`, not the same step.** At step `t` the `action` field for that select is empty; it appears one step later, while step `t`'s observation has already advanced to the *next* select.

Pair `observation[t]` with `action[t+1]`. (How to spot it yourself: a select with N options sometimes shows a same-step `action` index ≥ N — out of range — which is the tell that the action belongs to a different, larger select.)

The action value is the **index into `select.option`** (the chosen option(s); length within `[minCount, maxCount]`).

<!-- notebook cell 12 -->

## 6. ✅ Validate your decode with a self-consistency check
Before trusting any per-decision analysis, confirm your pipeline reproduces *your own* agent's recorded moves. Feed each replayed observation to **your actual submitted agent** and check it returns the recorded action. It should agree ~**100%** of the time.

If it doesn't, something in your pipeline is wrong — usually one of:
- the **off-by-one** pairing (section 5),
- you're running a *different* agent version than the one that played (load the exact code you submitted),
- a stateful agent whose internal state you didn't reset/replay in order.

Only once self-consistency ≈ 1.0 can you trust a cross-player decision-diff (comparing your agent's choice to a stronger player's on the same state).

<!-- notebook cell 13 -->

## Takeaways
- **Local proxies lie; the ladder is truth.** Use your own replays to measure real per-matchup W/L and the rating of the field you face.
- **Judge by the settled median, never the peak.**
- **Mind the off-by-one** when decoding actions, and **validate with a self-consistency check** before drawing per-decision conclusions.

Happy de-blinding — and good luck on the ladder. 🃏
