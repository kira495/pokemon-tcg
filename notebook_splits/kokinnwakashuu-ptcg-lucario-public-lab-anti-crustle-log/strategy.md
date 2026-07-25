# PTCG 915+ Lucario v4: Evaluation Log + Dual-Slot Strategy

> Extracted from `kokinnwakashuu__ptcg-lucario-public-lab-anti-crustle-log.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG 915+ Lucario v4: Evaluation Log + Dual-Slot Strategy

This notebook keeps the reproducible public baseline workflow: **Run All** writes `main.py`, writes `deck.csv`, copies the official `cg/` engine, applies the v3 anti-Crustle patch, and builds `submission.tar.gz`.

The v3 update is a conservative upgrade on top of the 915+ Lucario search baseline. After reviewing public notebooks and the early meta, the highest-signal changes were:

- `penguin069/public-scores-915`: strong Mega Lucario ex + optional forward-search baseline.
- `romanrozen/strong-start-crustle-lucario-agent-v6/v7` and `kacchan/crustle-aware-mega-lucario-ex-anti-wall`: Crustle wall counterplay through non-ex Hariyama routing.
- `kojimar/validated-rule-based-agent-matchup-tests`: validation structure and archive checks.
- `pilkwang/pokemon-tcg-lucario-v2-strategy-baseline`: notebook EDA and diagnostics for action-space / fallback behavior.

What changed in v3:

- Keeps the proven Mega Lucario ex deck and search hook.
- Adds **Crustle-aware planning** so Mega Lucario ex does not repeatedly swing for 0 into Crustle (`345`).
- Routes energy/search priority toward **Makuhita -> Hariyama**, the in-deck non-ex answer.
- Fixes optional action selection so negative-score choices are not taken just because `maxCount` allows them.
- Adds an anti-stall `END` guard for very long turns.

**What changed in v4 (this version)**

- Added a public **evaluation log** after the first settled scores from the June 22 dual-slot experiment.
- Documents why we stopped chasing Dragapult as a scored slot and paired **Nithin 1084.5** with **Roman V10**.
- Explains the rule that only the **latest two submissions** count, so every test must be a deliberate pair.

Local smoke tests on the generated agent passed: mirror/random games and a Crustle sparring check completed with 0 engine errors. This is still a public research notebook, not a promise of first place; the active scored slots now follow the best reproduced public packages documented below.

<!-- notebook cell 3 -->

## Agent Structure

The agent has three layers. First, it scores legal options with a Lucario-specific heuristic. Second, if the deployed `cg.api` exposes the forward-search API, it evaluates a small candidate set under a per-decision time budget. Third, if anything unexpected happens, it falls back to a legal `minCount`/`maxCount` selection instead of throwing.

The practical reason to keep the wrapper is simple: in this competition, an exception is often worse than a merely mediocre move.

<!-- notebook cell 5 -->

## v3 meta patch: Crustle routing + safer option selection

After reviewing the strongest public notebooks and discussion themes, the most useful low-risk upgrade is not a new deck: it is making the 915+ Lucario search baseline more robust against the visible meta.

This patch keeps the same proven Mega Lucario ex list and forward-search hook, then adds three targeted changes:

- **Crustle-aware planning**: avoid zero-damage ex attacks into Crustle (`345`) and route energy/search pressure toward the non-ex Makuhita -> Hariyama line.
- **Safer `minCount`/`maxCount` handling**: do not fill optional selections with negative-score actions just because `maxCount` allows them.
- **Anti-stall guard**: if a turn has too many main actions, choose `END` when legal to protect the 10-minute match clock.

The code below patches the generated `main.py` in-place, then compiles it before the archive is built.

<!-- notebook cell 7 -->

## June 22 meta read: what changed after v3

The public ladder moved again, so I re-checked recent public notebooks, author leaderboard snapshots, and my own latest submissions.

Key observations:

- **Nithin's 1084.5 compact Lucario** is a strong public reference for a small Lucario shell with Crustle and water/Snover target tuning. My reproduction of that public package scored better than the v3 search notebook snapshot, so I treat it as the current Lucario baseline to beat.
- **Roman V9/V10** remains a good explanation source for retuned anti-Crustle Lucario, but in my current public run V9 landed below the compact Lucario candidate. It is useful as a safety and validation reference, not necessarily the active best slot.
- **Ryota's Alakazam public agent** is important because it represents a different axis from Lucario mirrors. The author leaderboard snapshot was stronger than the public Lucario references, and local smoke tests were clean, so it is a useful second-slot candidate.
- **tomatomato's Starmie/Froslass note** does not include a ready submission, but the strategic lesson is valuable: prize-card tracking matters when forward search depends on hidden deck/prize assumptions. Wrong prize inference can make search choose impossible lines.
- **Dragapult ex** is a serious strategic direction because it attacks the meta from a different angle: spread damage, Budew item lock, and energy denial. The public notebook is reproducible and passed local smoke tests, but it needs a longer evaluation before replacing a known-scoring slot.

Operational lesson:

This competition scores only the **latest two submissions**, and ratings move for many hours as more games are played. A single new test submission can accidentally push out a better evaluated agent. When testing a new candidate, submit it together with the current keeper agent so the latest two slots stay intentional.

<!-- notebook cell 8 -->

## June 23 evaluation log: what the settled scores told us

After waiting for the ratings to move, the latest two-slot experiment produced:

| Submission | Public package | Settled publicScore | Read |
|---|---|---:|---|
| `submission.tar.gz` | Nithin 1084.5 compact Lucario | **866.8** | Best recent Lucario shell; keep as slot #1 |
| `submission_dragapult.tar.gz` | SK Arin Dragapult spread | **762.9** | Interesting meta read, but too weak to keep scored |
| earlier Roman V9 | retuned anti-Crustle Lucario | **795.8** | Useful reference, below Nithin |
| earlier v3 search notebook | patched 915+ Lucario | **744.8** | Good teaching baseline, not the active best slot |

### Decision for the next dual submission

We chose **imitate a stronger public notebook** rather than keep iterating on Dragapult:

1. **Slot A — Nithin 1084.5 compact Lucario**  
   Still our best settled Lucario result in this cycle. Compact target tuning beats a heavier search notebook snapshot on public rating.

2. **Slot B — Roman V10**  
   Highly voted public notebook that claims `LB 950+`. It ships a data-tuned deck, crash-safe wrapper, and Crustle-aware routing with `EXTRA_CONTEXTS=False` after the author found mirror regressions. This is a cleaner public imitation target than Dragapult at 762.9.

### Why not keep Dragapult?

Dragapult is strategically attractive against wall / Mist meta, but our reproduced public package only reached **762.9** after settlement. That is below both Nithin and Roman V9, so it does not deserve a scored slot yet. We keep the build locally for future local A/B, not as an active leaderboard bet.

### Why not submit this notebook's patched v3 agent directly?

The v3 patch notebook is still valuable as a **builder and teaching artifact**, but its own settled score trail is weaker than Nithin 1084.5. Public notebooks should be honest: document the best known public packages, then keep improving the builder here.

### Competition operations reminder

- Only the **latest two** submissions are scored.
- Early values like `600.0` are not meaningful; wait hours to a day before judging.
- When testing a new candidate, submit it together with the keeper agent so you do not accidentally drop the better slot.

<!-- notebook cell 9 -->

## Dual-slot plan submitted on June 23

The two active submissions after this update are intentionally different axes:

| Slot | Agent family | Why it is in the pair |
|---|---|---|
| A | Nithin 1084.5 compact Lucario | Best settled Lucario result we reproduced; strong into mirror / Crustle / water lines |
| B | Roman V10 retuned Lucario | Top public imitation target with validated deck retune and Crustle routing |

This is **not** a duplicate pair. Both are Lucario shells, but Roman V10 and Nithin 1084.5 are different public packages with different deck counts and policy details. The goal is to keep one known-good compact shell while testing whether Roman's retuned list climbs higher on the public ladder.

### What we are *not* submitting yet

- **Dragapult ex** — kept for local experiments only until it beats Nithin in longer A/B
- **Alakazam** — different axis, but our first public run was too noisy to trust immediately
- **Starmie / prize-tracking search** — strategic north star from tomatomato's note, but no ready public submission package yet

### Next improvement loop after these two settle

1. If Roman V10 > Nithin, keep Roman and replace the weaker slot with a non-Lucario axis (Alakazam or Starmie-style agent).
2. If Nithin stays ahead, port Roman's deck retune ideas into the v3 patch builder and re-test locally before another public submit.
3. Add conservative prize tracking from the Starmie note before turning search back on in this notebook.

<!-- notebook cell 12 -->

## Smoke Test

A tiny runtime check catches import errors and illegal selections without making the public notebook slow.
