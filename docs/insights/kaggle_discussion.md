# PTCG AI Battle - competition intelligence and experiment guide

Last updated: 2026-07-24

This document synthesizes the supplied Kaggle discussion captures, comments,
deck notes, and the paper *Summarizing Strategy Card Game AI Competition*.
It is meant to guide engineering decisions: what to try, how to test it, and
what is unlikely to be worth more time.

This is a research-evidence snapshot, not the live implementation inventory.
The heuristic, bounded-search, and learning-contract phases proposed here now
have initial implementations; use
[the current future path](../strategic_agent_future_path.md) for present project
status and next work.

## How to read the evidence

Leaderboard ranks below are snapshots from the supplied page captures, not
permanent credentials. Some people moved several places between captures, so a
range is shown where appropriate. Rank is useful context, but measured results,
sample sizes, independent replication, and methodological detail carry more
weight.

Confidence labels:

- **High confidence** - repeated by multiple participants, supported by measured
  experiments, or confirmed by Kaggle staff.
- **Medium confidence** - credible and technically consistent, but based on one
  team's setup or incomplete controls.
- **Hypothesis** - promising idea that still needs a controlled experiment.
- **Historical/context only** - useful background, but competition conditions
  later changed.

## Executive decisions

1. **Build the evaluation system before spending heavily on a new algorithm.**
   The public leaderboard is too path-dependent and noisy to serve as an A/B
   test. Promote locally with seat-balanced, matchup-stratified games and
   confidence bounds.

2. **Treat the deck and policy as one coupled system.** The same checkpoint can
   move dramatically when paired with a different deck. A strong general policy
   on the wrong deck can lose to a simpler specialist on the right deck.

3. **Start from a strong public deck and policy, verify parity, then improve one
   measured weakness.** Several teams found that faithful copies of mature
   public policies beat months of unconstrained invention under the available
   budget.

4. **Representation is a first-order lever.** The policy must see card identity,
   option identity, resources, prize race, sequencing context, and matchup
   information. Increasing model width cannot repair missing information.

5. **Prefer deck specialists with shared helpers over one universal agent.**
   Generality is desirable later, but specialists have repeatedly produced much
   larger gains under current time and data constraints.

6. **Use RL deliberately, not indiscriminately.** The credible routes are:
   behavioral cloning from strong and diverse teachers, then curriculum/league
   PPO or another controlled self-play method; or a carefully designed pure-RL
   curriculum. Random self-play from scratch is a poor default.

7. **Use search selectively.** Search can greatly improve a weak heuristic and
   badly damage a strong policy when its leaf evaluator is crude. Use policy
   priors, pruning, lethal detection, good value estimation, and matchup- or
   uncertainty-based gating.

8. **Protect a proven submission.** Only the two newest submissions receive
   ranked games, early games carry disproportionate weight, and identical
   submissions have separated by 50 to more than 400 rating points. Do not
   replace a champion for a marginal or noisy local gain.

## What high-ranked participants said

| Rank at capture | Participant | Evidence or claim | Practical implication |
|---:|---|---|---|
| 7th | NguyenThanhNhan | Reached the current score with pure imitation learning on about 21,000 games; training took 3-4 hours on one H200. The same checkpoint scored very differently with different decks. | More data is not automatically the bottleneck. Test architecture, representation, and deck-policy pairing first. |
| 13th | Moritz Paal | Observed top submissions continuously sparring among themselves. | The live data and opponent distribution are rating-band dependent. |
| 23rd | Aliy Elbekov | Used a roughly 700k-parameter model plus heuristic search when the model was uncertain, while noting that zero-think-time bots could still win. | Search should be uncertainty-gated and measured, not assumed to help. |
| 25th | Jack | Highlighted that strong heuristic agents were already highly competitive. | Do not treat ML as a prerequisite for a top result. |
| 32nd-37th | Timmy Juicehouse | Deck matchups create large score gaps under the same training strategy. Later-stage control policies are difficult but potentially strong; his heuristic control implementation exceeded 3,000 lines. | Model the meta and matchups explicitly. Complexity is justified only where it wins controlled games. |
| 33rd | Li Bingrui / ntumlnoob | Warned that timing-based method classification likely mislabeled many RL and RL+search agents. | Runtime fingerprints are clues, not ground truth. |
| 43rd-50th | Jake | Uses six learned and three public rule agents in local tournaments, with held-out agents for validation. Stressed state representation and expanded the local pool to nine deck types. Also noted that removing replay visualization data roughly halves storage. | Maintain train/eval separation, broaden the opponent pool, and stream compact replay data. |
| 61st-69th | Tony Li | Policy accuracy rose from about 79% to 95% without correlating with leaderboard strength; similar versions differed by 30-80 points. Estimated 7-12 hours for stabilization and warned that only the two newest submissions play. | Accuracy is diagnostic, not the target. Use local win-rate gates and protect the active champion. |
| 66th | Yiheng Wang | Asked about score stabilization and active-submission behavior, prompting the two-agent clarification. | Operational submission rules affect experiment design. |
| 83rd-84th | Yigit Kayali | After reaching roughly 700 Elo, recommended a larger, more varied opponent pool and exploiters. Considered large nets plus MCTS too compute-heavy. On environment speed, said 1.3k steps/s for a 3M model can be adequate and the neural net may be the real bottleneck. | Profile before rewriting the engine. Spend compute on opponent diversity and useful samples, not raw SPS alone. |
| 89th | theredbluepill | Said indiscriminate self-play is not useful; uses BC with RL and search, a refined curriculum, and heuristic agents for local evaluation. | Curriculum, opponent selection, and evaluation discipline matter more than raw self-play volume. |
| 115th | c-number | Argued that engine access and reimplementation determine the feasibility of fast RL/search. | Historical concern: now that source availability changed, optimize and validate the official engine before funding a separate reimplementation. |
| 132nd | e-toppo | From 5,333 games, reported that first was chosen 91.5% of the time and won 55.2% versus 44.8% for second. | Seat/order must be stratified in evaluation. A second-oriented strategy is controllable but must overcome a real disadvantage. |
| 132nd | e-toppo | Raised Boss's Orders and Ultra Ball as hard long-horizon decisions. | These are good targeted benchmarks for policy/value quality and action pruning. |
| 153rd-180th | MagicTrashBag and Santiago J. | Reported large leaderboard swings and said public-ladder A/B tests are nearly meaningless because early matches and matchup RNG dominate. | Use the ladder as a final external check, not an optimizer. |
| 161st | Julian | Said engine recreation was inevitable and source release would level the field. | Reimplementation has strategic value only if it is accurate and rules-compliant; mismatch risk is substantial. |
| 180th | Santiago J. | Recommended local testing because first games have very high weight and public MMR is noisy. | Require a local promotion gate before every upload. |
| 216th-265th | Sayaka Miki and yaroslaw voropaew | Sayaka trained on millions of games without confidence in the result. Yaroslaw saw 90%+ imitation accuracy while win rate stayed 5-10% below the teacher. | Dataset scale and clone accuracy do not guarantee on-policy strength. |

## Confirmed leaderboard mechanics and their consequences

Kaggle staff stated:

- The matchmaker runs about every four minutes.
- Scheduling need uses rating uncertainty, time since the last game, submission
  age/staleness, and a rating multiplier.
- Higher-rated submissions accumulate priority faster; the multiplier can
  explain roughly an 8x difference.
- Both the selected agent and the opponent receive rating and uncertainty
  updates.
- Non-random opponents are sampled with a Gaussian preference around the focal
  agent's rating; nearby ratings are more likely.
- Higher-rated agents are also selected more often as opponents, further
  increasing their episode counts.
- All submissions were expected to receive a minimum/target near 48 episodes per
  day, while observed low-ranked submissions sometimes received fewer.
- New submissions are prioritized.
- Final evaluation was described as generating additional episodes to reduce
  uncertainty, but the supplied capture did not settle all questions about
  resets, common stopping criteria, equal match counts, or opponent
  distributions.

Consequences for us:

- Live score is a property of agent, deck, rating band, early path, opponent
  distribution, and game variance - not a pure estimate of policy quality.
- A high-rated incumbent receives faster convergence and more replay data.
- An early losing path can move an agent into a different opponent band and slow
  its recovery.
- A low-rated score does not identify whether the policy, deck, or initial
  matchup path failed.
- Uploading a marginal change can destroy a valuable active evaluation lane.

Observed variance:

- Two byte-identical copies differed by about 50 points in one eight-submission
  experiment.
- Other identical copies separated by about 150 points and more than 400 points.
- One study found the first approximately 15 high-volatility games created far
  more spread than the next 20-70 games corrected.
- A 20,000-match local TrueSkill experiment found best-of-three much more stable
  than best-of-one, with only small additional stability from longer series.

Operating rule:

> Never use one public score as evidence that a code change helped. Duplicate
> submissions are acceptable only as a controlled variance measurement, not as
> a strategy for choosing the luckiest score.

## The local evaluation system we should build

### Opponent panel

Maintain a versioned panel containing:

- Current champion and previous champion.
- Organizer sample agents.
- Strong public agents and faithful ports.
- At least one competent policy for each major archetype.
- Explicit exploiters/counter-decks.
- Lower-, middle-, and high-strength opponents.
- A held-out subset that is not used for training or heuristic tuning.

The panel should cover at least:

- Mega Lucario / Hariyama.
- Crustle and other anti-ex or mill/control variants.
- Alakazam / Dudunsparce.
- Dragapult variants.
- Starmie / Froslass.
- Trevenant variants.
- Marnie's Grimmsnarl ex.
- Fast aggro, slower control, and toolbox decks.

Do not freeze weights forever. Refresh matchup frequencies from recent public
episodes, while retaining a stable historical panel to detect regressions.

### Required measurements

For every candidate:

- Run both seats/turn orders against every opponent.
- Report per-matchup win rate, pooled weighted win rate, and worst-matchup win
  rate.
- Report confidence intervals or a sequential-test decision, not only point
  estimates.
- Track win condition, loss condition, turn count, prize path, deck-out, illegal
  or fallback actions, and latency.
- Track card/action-specific behavior: Boss targets, Ultra Ball discards,
  tutor choices, missed lethal, zero-damage attacks, energy over-attachment,
  evolution timing, and retreat decisions.
- Separate mirror performance from non-mirror transfer.
- Keep training opponents separate from held-out evaluators.

### Sample-size policy

The supplied experiments suggest:

- Fewer than 200 games is a smoke test, not a promotion test.
- Recheck apparent gains at at least 400 games.
- Use roughly 600 games per important deck when practical.
- Use around 1,000-1,200 games for small, consequential improvements or noisy
  matchups.
- A promotion should require a positive lower confidence bound on the weighted
  field and no unacceptable collapse in an important matchup.

If common random numbers are available locally, use the same deals for both
policies and swap seats. The supplied postmortem measured large variance
reduction for near-clone comparisons. If common seeds are unavailable, use
larger samples and sequential tests.

### Champion/challenger promotion gate

A challenger advances only if it:

1. Passes packaging and legal-action smoke tests.
2. Beats the champion with both seats represented.
3. Has a positive confidence lower bound on the current weighted field.
4. Does not regress materially against any high-frequency archetype.
5. Repeats the gain in a second independent run.
6. Passes held-out opponents that were not used for tuning.

Protect the live champion unless the challenger clears this gate by a
meaningful margin.

## Highest-priority experiments

### P0 - Reproduce and verify strong baselines

- Port the best available public policies and exact 60-card lists.
- Trace sampled decisions and require parity with the source implementation.
- Benchmark the engine's native option order. One detailed study found that
  simply returning the first legal option was an unexpectedly strong local
  optimum; naive reordering lost badly.
- Reproduce the Kaggle loader in an isolated environment. Do not rely on
  `__file__`, undeclared SDK packages, local paths, or ambient dependencies.
- Fail closed to a legal action if any model or artifact load fails.

Why first: the best measured gains in two detailed postmortems came from deck
repair, faithful public-policy ports, or using an elite public deck. These give
us a credible floor and expose whether a new method is actually better.

### P1 - Deck-policy matrix

Evaluate every viable policy across several decks rather than selecting a
checkpoint and deck independently.

Record:

- Policy x deck x opponent x seat win rate.
- Mulligan/opening stability.
- Time to first powered attacker.
- Prize-map completion rate.
- Deck-out and resource-exhaustion frequency.

Kill criterion: stop treating a policy as "generally stronger" when gains are
confined to one deck or mirror.

### P2 - Representation audit and card-identity model

The observation/action representation should include:

- Exact card identity and role.
- Legal-option identity and ordered position.
- Active/bench identities, HP, damage, energy, evolution stage, abilities, and
  tools.
- Hand, deck, discard, and prize counts.
- Publicly observed opponent cards and inferred archetype.
- Turn, seat/order, prize map, available lethal, and resource tempo.
- Target identity for multi-target actions.
- Previous decisions or a short recurrent history when sequencing matters.

Run ablations. A detailed study broke a long plateau only after adding
per-card identity to option tokens and using a small multi-head transformer.
Larger MLPs did not fix the missing feature.

### P3 - Specialist policies with shared infrastructure

Build one policy per important deck or archetype, sharing:

- Option parsing.
- Lethal detection.
- Resource accounting.
- Prize mapping.
- Generic draw/search sequencing.
- Logging and safety fallbacks.

Keep matchup-specific policy and card rules isolated. This follows multiple
reports where Dragapult, Lucario, water, and mill specialists strongly
outperformed a deck-agnostic controller.

### P4 - BC-seeded curriculum/league RL

Recommended sequence:

1. Behavioral-clone several strong, diverse teachers.
2. Evaluate the clone by head-to-head win rate, not move accuracy.
3. Audit critical-state accuracy separately from average accuracy.
4. Initialize PPO/self-play from the best clone.
5. Use a league with public agents, previous checkpoints, counters, and
   exploiters.
6. Use a curriculum that expands card/deck diversity after competence on a
   smaller pool.
7. Keep some opponents held out.
8. Monitor policy entropy, KL to the teacher, value calibration, and matchup
   transfer.

Evidence is mixed but promising:

- 7th place reported strong results from pure imitation on about 21k games.
- Another participant reported PPO on a Crustle clone at about +65 Elo over the
  rule teacher.
- Several others achieved 85-95% imitation accuracy while remaining below the
  teacher in actual win rate.
- Pure self-play teams emphasized curriculum, state richness, and diverse
  opponents; a high-ranked participant explicitly called indiscriminate
  self-play unhelpful.

Kill criteria:

- Stop if policy accuracy rises while held-out head-to-head win rate falls.
- Stop if mirror performance improves without field transfer.
- Stop if PPO cannot beat the BC seed on two independent, seat-balanced runs.
- Do not buy more data until representation and evaluator quality have been
  audited.

### P5 - Selective, policy-guided search

Search priorities:

- Lethal detection first.
- Strong move ordering from the policy or native option order.
- Prune obviously dominated targets and discard combinations.
- Use a learned or validated state evaluator; prize-only leaves are too crude.
- Gate search by opponent archetype, policy uncertainty, or tactical class.
- Search a weak base policy before wrapping a strong one.

One study found:

- Beam search improved a weak Alakazam heuristic by about 11 percentage points.
- The same beam reduced a strong Starmie policy by about 15 points.
- One-ply search hurt Lucario but dramatically helped Crustle.
- An opponent-belief gate recovered the useful matchup and produced the best
  aggregate policy in that study.

The external CCG paper independently supports:

- Move ordering, pruning, and lethal detection as the most common important
  search improvements.
- MCTS or minimax paired with heuristic/neural state evaluation.
- Full rollouts being noisy in stochastic card games.
- Searching the opponent turn being useful but expensive because branching
  explodes.

Do not assume MCTS is useful under a tiny rollout budget. One competition post
estimated only about ten rollouts per move under its timeout; at that budget,
policy-guided top-k expansion is more plausible than vanilla UCT.

### P6 - Tactical decision benchmarks

Create focused scenario suites for:

- Boss's Orders: lethal, threat removal, energy denial, retreat-cost stall, and
  preserving Boss for a later prize-map turn.
- Ultra Ball: whether to play it, target selection, and which two cards to
  discard.
- Draw-before-search sequencing.
- Deck thinning before random draw.
- Evolution and energy sequencing.
- Retreating a damaged active versus taking a prize before being knocked out.
- Avoiding deck-out and zero-damage attacks.

For search:

- Treat Boss and Ultra Ball as real actions.
- Use cheap priors to retain only the best one or two discard/target branches.
- Keep priors soft so search can override them.
- Improve the long-horizon evaluator rather than hard-coding every trigger.

For heuristics:

- Boss is more amenable to "good enough" rules: take a benched KO, disrupt a
  future threat, or stall a high-retreat target.
- Ultra Ball is harder because the cost appears across multiple future turns.
- Instrument every rule on real games so "never fires" is distinguishable from
  "fires incorrectly."

## Concrete game-strategy insights

### Turn order

From 5,333 games in the supplied capture:

- The choosing player selected first in 91.5% of games.
- First won 55.2%; second won 44.8%.
- Because most opponents choose first, a player who wants second can reportedly
  obtain it about 96% of the time, while a player who wants first obtains it only
  about 54% of the time.

Actions:

- Report every evaluation separately by seat/order.
- Test whether any archetype can turn "reliably getting second" into a lower
  variance strategy.
- Do not adopt second by default; it must overcome the measured disadvantage.

### Sequencing and prize mapping

The domain-expert discussion emphasized:

- Use generic draw before a specific tutor when possible, so the tutor can
  respond to what was drawn.
- Thin the deck before random draw only when the desired target is clear.
- Plan a prize sequence such as 2-2-2 and anticipate the opponent changing the
  available prize map.
- Treat Boss's Orders, Legacy Energy, scoop effects, and single-prize boards as
  prize-map tools, not isolated card actions.
- Prefer "generically good" play before overfitting rare edge cases.
- Obvious audit targets include energy attached beyond attack/retreat needs,
  self-deck-out, passing a guaranteed knockout, and attacks that do zero damage.

### Meta archetype map

The supplied deck survey identifies these useful opponent classes:

- Dragapult: bench pressure and damage spreading; setup intensive.
- Dragapult/Dusknoir: stronger KO math with explicit prize-risk management.
- Dragapult/Blaziken: faster energy acceleration with more setup pieces.
- Slowking: flexible copied attacks; sequencing sensitive.
- Ogerpon/Meganium and Venusaur/Ogerpon: energy acceleration and durable
  mid/late-game scaling.
- Raging Bolt/Ogerpon: explosive one-hit damage with rapid resource burn.
- Crustle: anti-ex wall; structurally vulnerable to non-ex answers.
- Mega Lucario/Hariyama: direct damage, acceleration, and gust pressure.
- Alakazam/Dudunsparce: hand-size damage and draw engine; vulnerable to hand
  disruption.
- Starmie/Froslass: bench chip/control; may struggle against fast pressure.
- Marnie's Grimmsnarl ex: large darkness-energy acceleration.
- Kangaskhan/Bouffalant: durable basic shell with a weaker finishing plan.
- Mega Absol/toolbox: flexible but difficult to pilot consistently.

Use these as behavioral classes, not immutable decklists. The live meta changes.

## What not to spend time on without new evidence

### 1. Public-leaderboard A/B testing

Do not infer improvement from one upload. Early high-volatility games,
rating-band matchmaking, and deck matchups overwhelm small changes.

### 2. Indiscriminate self-play from scratch

Self-play can work, but not as unstructured random experience. Without a
curriculum, competent opponents, exploiters, and a good representation, it
learns the pool rather than robust play.

### 3. More data before diagnosing the bottleneck

Participants reported useful results from about 21k games and uncertainty even
after millions. First test:

- State/action representation.
- Teacher quality and deck diversity.
- Critical-decision accuracy.
- Value calibration.
- On-policy win rate.
- Deck-policy compatibility.

### 4. Clone accuracy as the main objective

Accuracy can reach 95-99% while head-to-head strength worsens. A few wrong
decisions create states absent from the teacher distribution.

### 5. Mirror-only progress

A self-play value net reached 54.5% in its mirror and failed to transfer.
Separate mirror and field gates.

### 6. Stateless per-option scoring

Multiple projects found that independent option scores missed turn coherence,
card synergy, and sequence-level planning. Use option identity, shared state,
history, and a sequence-aware architecture.

### 7. Bigger models when information is missing

A wider MLP did not beat the feature ceiling in one detailed study. Add card and
action identity before scaling parameters.

### 8. Exhaustive action expansion

Ultra Ball discard pairs, Boss targets, and multi-action turns explode the
branching factor. Use priors and pruning.

### 9. Blanket search around a strong policy

A weak leaf evaluator can replace good tempo play with greedy prize grabbing.
Search must beat the raw policy in a controlled matchup test.

### 10. Loss-only forensic patching

One team used an LLM to propose plausible fixes from 40 losses. The fixes caused
a statistically significant pooled regression of about 7.6 percentage points.
Losses omit the wins produced by the same behavior. Every replay-derived patch
needs an unbiased A/B and, where relevant, a random-intervention control.

### 11. Hill-climbing below the evaluator's noise floor

An accept threshold of 0.5 percentage points created apparent progress that
disappeared at 2,000 games. The minimum detectable effect must be larger than
sampling noise.

### 12. Assuming better setup means better match strength

A deck variant sharply reduced mulligans but lost more in the mirror. Opening
consistency is diagnostic, not a sufficient objective.

### 13. Building a fully general policy too early

Several participants found specialists much stronger. Share infrastructure, not
necessarily one decision policy.

### 14. Reimplementing the engine before profiling the real bottleneck

Historical comments reported days of AI-assisted reimplementation followed by
rule mismatches. Another high-ranked commenter said 1.3k steps/s for a 3M model
may already be adequate when the network is the bottleneck. Profile serialization,
environment stepping, inference, and learning separately. Optimize the official
source first.

## Data and infrastructure notes

- Strip replay visualization-only fields when they are not needed; one
  high-ranked commenter estimated about a 50% reduction.
- Download and convert replay pages incrementally to Parquet rather than
  accumulating raw pages.
- Store complete provenance: episode ID, player/deck identity, seat/order,
  legal actions, chosen action, state features, terminal result, and extraction
  version.
- Deduplicate episodes before training.
- Keep recent data for the changing meta and older data for regression tests.
- Validate every packaging artifact in a clean, bare runtime.
- Measure startup, median move time, p95/p99 move time, and total game budget.

The timing-analysis post based on 30,000 games inferred:

- Most of the field acts like rule-based agents or public copies.
- Neural policies may show model-load time followed by steady fast actions.
- Search policies may spend more time in complex states.
- The top agent appeared consistent with a heavy model plus bounded search.

This is useful for generating hypotheses, not labeling teams. High-ranked
commenters explicitly warned that many RL and RL+search agents may be
misclassified by timing alone.

## Lessons transferred from the CCG competition paper

The paper covers Legends of Code and Magic rather than this exact Pokémon
environment, so these are priors to test, not direct proof.

Strong transferable lessons:

- Card games combine long-horizon planning, imperfect information, randomness,
  large action spaces, and deck construction.
- Search-based agents dominated one competition version; neural RL agents
  dominated a later version after the game and construction phase changed.
- Successful search usually combined move ordering, pruning, lethal detection,
  and a heuristic or neural state evaluator.
- MCTS enhancements commonly improve rollout policy and reduce branching;
  unrestricted full rollouts are noisy.
- Some strong agents searched only their own turn; opponent-turn search helped
  but required much heavier pruning.
- Fixed or optimized card ordering remained competitive in construction/draft
  phases even when battle play used search or neural methods.
- A deep RL agent with recurrent memory beat an earlier field by more than 20
  percentage points in a cross-version comparison.
- Fair evaluation used common seeds, repeated seeds, and both player
  configurations.

The paper therefore supports our hybrid direction: strong priors, compact
search, good evaluation, explicit randomness control, and seat balancing.

## Recommended experiment queue

| Order | Experiment | Minimum gate | Stop if |
|---:|---|---|---|
| 1 | Reproduce strongest public policies/decks | Decision-trace parity and clean packaging | Source behavior cannot be reproduced |
| 2 | Build stable meta panel | At least one competent agent per major archetype plus held-outs | Pool is dominated by weak/random agents |
| 3 | Deck x policy matrix | Seat-balanced per-matchup estimates | "Best" policy changes arbitrarily with small samples |
| 4 | Representation ablation | Card/action identity improves held-out field WR | Only training accuracy improves |
| 5 | Specialist policies | Meaningful lower-bound gain over generalist | Gain exists only in mirror |
| 6 | BC from diverse teachers | Clone beats a simple baseline and approaches teacher WR | Accuracy rises while WR falls |
| 7 | PPO/curriculum from BC | Two-run held-out gain over BC | Collapse, forgetting, or no transfer |
| 8 | Search on weak policy | Controlled matchup gain under latency budget | Raw policy is stronger |
| 9 | Opponent-belief search gate | Weighted-field gain without key-matchup collapse | Archetype inference switches too late or poisons openings |
| 10 | Boss/Ultra Ball benchmark | Fewer tactical errors and positive game-level A/B | Rule fires rarely, incorrectly, or hurts long-horizon WR |
| 11 | Turn-order strategy | Improvement in second-seat WR without first-seat collapse | Aggregate result remains worse |
| 12 | Live challenger upload | Clears local gate twice and protects champion lane | Expected gain is smaller than live uncertainty |

## Snapshot-era immediate next actions

1. Build or audit the seat-balanced evaluation harness.
2. Populate it with the strongest available public agents from
   `notebook_splits/` and exact deck lists from the replay/notebook corpus.
3. Select one champion deck-policy pair and create a matchup matrix.
4. Audit its state/action representation, especially exact card and option
   identity.
5. Identify the single largest weighted matchup weakness.
6. Test one specialist or gated-search intervention against that weakness.
7. Require at least 400 games for initial confirmation and 1,000+ for a small
   promotion claim.
8. Only then start BC-seeded curriculum/league PPO.

## Source ledger

Supplied local captures:

- **D1** - RL Beginner Question: How Much Training Data Does a PTCG-Game Agent Need?
  (`af9e951e...`; `dc5d596c...` is a near-duplicate captured at slightly
  different ranks).
- **D2** - Large systematic disparity in episode rates between leaderboard
  agents (`446c4d6e...`).
- **D3** - How do you tell if your new version is actually better?
  (`78391c5f...`).
- **D4** - Sharing my Reinforcement Learning journey (`86f66ed4...`).
- **D5** - Leaderboard Scoring Inconsistency (`e9e11922...`).
- **D6** - Public essay / heuristic and control-agent discussion
  (`2bb4a358...`).
- **D7** - How has your experience been with RL/PPO/MCTS?
  (`2a6cd7dd...`).
- **D8** - What We Tried, What Ceilinged, and Two Questions We Can't Answer
  Alone (`467d5d15...`).
- **D9** - Engine source, reverse engineering, and community engine ruling
  (`c299315c...`).
- **D10** - Boss's Orders and Ultra Ball decision discussion
  (`b0181b23...`).
- **D11** - Pokémon Deck List and card-ID survey (`ef95c363...`).
- **D12** - Things I tried that didn't work / PokéForge postmortem
  (`decdc11e...`).
- **D13** - User-pasted discussion on adapting to leaderboard variance.
- **D14** - User-pasted 30,000-game timing analysis of top-player methods and
  comments.
- **D15** - User-pasted 5,333-game first-versus-second analysis.
- **D16** - User-pasted discussion on representing moves as state transitions
  and mining theories from replays.
- **D17** - User-pasted environment-speed and vectorization discussion.
- **P1** - Kowalski and Miernik, *Summarizing Strategy Card Game AI
  Competition*, supplied as `2544f7fbafaa5bb02350c31a9d1e5d5e.pdf`.

Important limitation: public comments are self-reports and may omit failed
controls, exact code, private data, or later corrections. Treat every tactic as
an experiment proposal until it passes our own reproducible evaluation.
