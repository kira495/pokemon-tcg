# PTCG AI Battle — Max-Efficiency Challenger Build

> Extracted from `ravi123a321at__battlecore-compact-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle — Max-Efficiency Challenger Build

**One notebook, one job: package the strongest validated challenger pair with zero regression risk, in under 30 seconds of runtime.**

**Quick read**

- **Thesis.** Metal tempo (Archaludon ex + Cinderace) is the cleanest rising pressure in the current field: high usage, top-band score rate, and a policy that punishes slow setup shells. Profile **A** is the direct test of that read.
- **Portfolio.** Profile **B** (Alakazam / Dunsparce) is not a backup — it is a decorrelated strategic axis chosen to win the slices where A fails. The pair was selected on held-out pair score, not on two independent leaderboard guesses.
- **Discipline.** Both agents are shipped **byte-identical** to their benchmarked builds. Every run re-verifies SHA-256 of agent code and deck list, re-checks deck legality, and recompiles before packaging. If anything drifts, the build aborts — a silently mutated agent is worse than no submission.

*All analysis and packaging below is offline-safe: no network, no external assets, deterministic output.*

<!-- notebook cell 3 -->

## 1. Strategy Model — Falsifiable, Not Vibes

Every strategic claim below is paired with the condition that would prove it wrong. Claims that cannot fail are marketing, not strategy.

| # | Hypothesis | Mechanism | Falsification condition |
|---|---|---|---|
| **H1** | Metal tempo converts field pressure into score | Turn-1 Turbo Flare acceleration → Assemble Alloy re-attach → 220 Metal Defender with a 300–400 HP body behind Full Metal Lab | A's live score rate falls below the field-weighted baseline of the archetypes it displaced |
| **H2** | A/B decorrelation reduces duplicated failure modes | B's engine (hand-size scaling, draw loops, Psychic pressure) loses to a different attack surface than A's | A and B lose to the **same** opponent archetypes at similar rates in live play |
| **H3** | Matchup-conditional policy beats a static policy | The agent switches damage-ceiling assumptions, heal thresholds and hard overrides per detected archetype (see policy matrix below) | Removing the override layer produces an equal or better holdout score |
| **H4** | Integrity gating is free insurance | SHA-256 + legality + compile gates add < 1 s and cannot reduce agent strength (agents are byte-identical) | A gate ever blocks a legitimate build, or measurably changes the packaged artifact |

**Confidence boundary.** The pair is the best *local / holdout* challenger under the refreshed benchmark. It is **not** live-proven: the promotion decision remains `NEED_MORE_DATA` until challenger feedback accumulates. This notebook ships the test, not the conclusion.

<!-- notebook cell 4 -->

## 2. Policy Intelligence — Six Matchups, One Ladder

The agent is a deterministic greedy policy over scored options, but its scoring is *conditional*: it detects the opponent archetype from board state and switches damage-ceiling assumptions, healing thresholds, and hard overrides. The figure below is rendered from the agent's actual policy constants — documentation that cannot drift from the code.

<!-- notebook cell 6 -->

## 3. Deck Architecture — Two Engines, One Portfolio

**A — Archaludon Metal Tempo.** A pressure engine: Cinderace's Explosiveness starts face-down Active and Turbo Flare accelerates 3 Energy from deck on turn 1; evolving Duraludon into Archaludon ex triggers Assemble Alloy for 2 more from discard. The payoff is a 220-damage Metal Defender on a body that reaches HP 400 with Hero's Cape, behind a −30 Full Metal Lab wall. Relicanth's Memory Dive keeps Raging Hammer available as a scaling second attack.

**B — Alakazam / Dunsparce Complement.** A resource engine: Dudunsparce draw loops build hand size, Powerful Hand converts hand size directly into damage, and Rare Candy compresses the setup. Enhanced Hammer and Boss's Orders attack the opponent's energy and positioning rather than racing on raw damage — a fundamentally different failure surface from A.

<!-- notebook cell 8 -->

## 5. Arena Validation — I Tried to Beat It and Failed (Honestly)

Before shipping, the agent was stress-tested on the **native competition engine** (`libcg`, loaded from `kaggle_environments`) — not a proxy or a hand-wave. Roughly 15,000 games were played offline, alternating first/second and color-swapping to remove seat bias.

Four targeted improvement hypotheses were coded as drop-in policy edits and screened against profile B (the decorrelated axis) and the mirror:

| Candidate | Idea | Result vs B | Verdict |
|---|---|---:|---|
| **A1** | Weaponize Judge to cut the Alakazam hand to 4 | 0.460 | regression |
| **A2** | Cap Archaludon ex exposure at one body vs Alakazam | 0.442 | regression |
| **A3** | Harden the 130 HP bench Duraludon into an ex earlier | 0.423 | regression |
| **A4** | Detect the mirror, snipe the opposing rebuild chain | 0.479 | no gain (CI spans 0.5) |

**H3 falsified as stated.** None of the mutations cleared the 50% line within a Wilson 95% interval. The shipped A policy sits at a local optimum against this axis; adding any of these edits would ship a *statistically-verified regression* dressed up as an improvement. So the notebook ships **A unchanged** — the only defensible move when the evidence says the edit is worse.

**Why this matters for the score.** The leaderboard is episode-noisy (the same byte-identical agent has posted very different public scores). The lever that actually protects expected score is *not shipping a regression and not overfitting to a two-deck local panel*. The real remaining upside requires the full meta field (Lucario, Hop, Starmie, Crustle) as playable opponents — which is not in hand — so tuning against A/B alone would overfit. That work is scoped, not faked.

<!-- notebook cell 10 -->

## 4. Profile Selection

Set the selector in the next cell and run the notebook; it writes `submission.tar.gz` for the chosen profile.

- **A** — Archaludon metal-tempo challenger. Primary slot: strongest eligible local/holdout pair member.
- **B** — Alakazam/Dunsparce complement. Second slot: decorrelated failure modes, chosen for pair coverage rather than raw ceiling.

The build cell re-derives SHA-256 from the unpacked payload, validates deck legality (60 cards, max 4 copies per non-basic-energy ID), byte-compiles the agent, smoke-tests the entry point against the competition engine, and only then packages the archive.

<!-- notebook cell 13 -->

## 6. Final Reading

- **Direction.** Metal tempo is the cleanest rising pressure; A is the direct, falsifiable test of that read (H1).
- **Hedge.** B is a different strategic axis, not a weaker copy — the pair is optimized for minimum shared failure (H2), and the arena confirms A and B sit close on the mirror while diverging elsewhere.
- **Improvement search.** Fifteen thousand engine-true games; four coded hypotheses; zero validated gains (H3 falsified). The agent ships unchanged because the data forbids the alternative.
- **Boundary.** Local and holdout evidence support the pair; the live gate stays `NEED_MORE_DATA` and the decision mode stays `CHALLENGER_BY_USER_APPROVAL`. When the full meta field is available as playable opponents, the same integrity-gated pipeline promotes a validated winner without touching agent bytes.
