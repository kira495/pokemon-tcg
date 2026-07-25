# Pokémon TCG AI Battle: Strategy Deep Dive

> Extracted from `pokemon-tcg-ai-my-efforts-and-tries-on-rl.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle: Strategy Deep Dive

**From Rules to Reinforcement Learning — a Multi-Phase Agent Design Methodology**

---

This notebook documents the complete strategic journey of building a competitive
Pokémon TCG AI agent — from initial game-theoretic formalization, through deck
construction, heuristic policy engineering, deep RL (BC → PPO), Monte Carlo Tree
Search, and meta-game adaptation using daily replay data.

**Key results:**
- Heuristic agent based on Lucario archetype reached **LB 1091** (top public).
- BC pre-training + PPO self-play produced a policy with **25% win rate** vs the
  heuristic, revealing fundamental challenges of RL in partial-information card games.
- MCTS with simulator-backed search achieved strong tactical play but suffered
  from time-budget exhaustion under competitive constraints.
- Meta-analysis of 25,000+ top replays confirmed our deck choice and revealed
  actionable card-correlation insights.

<!-- notebook cell 2 -->

## 📋 Table of Contents

1. [Game Formalization: PTCG as a POMDP](#1)
2. [Deck Construction: Why Mega Lucario ex?](#2)
3. [Phase 1: The Heuristic Policy Engine](#3)
4. [Phase 2: Behavioral Cloning + PPO Self-Play](#4)
5. [Phase 3: Monte Carlo Tree Search (MCTS)](#5)
6. [Meta-Game Analysis: Daily Replay EDA](#6)
7. [Hypothesis Testing & Experiment Log](#7)
8. [Lessons Learned & What We'd Do Differently](#8)

<!-- notebook cell 3 -->

<a id="1"></a>
## 1. Game Formalization: PTCG as a POMDP

The Pokémon Trading Card Game, in the context of this competition, can be
formalized as a **Partially Observable Markov Decision Process (POMDP)**:

| POMDP Component | PTCG Mapping |
|---|---|
| **State space (S)** | Full board: both players' decks, hands, prizes, active/bench Pokémon, discard piles, stadium, turn count, energy attachment status |
| **Observation space (Ω)** | Your hand, your board, opponent's visible board (active/bench/discard), hidden: opponent's hand, deck, prizes |
| **Action space (A)** | Play card, attach energy, evolve, use ability, retreat, attack, or end turn — variable-size per turn |
| **Transition (T)** | Deterministic game engine with stochastic elements: coin flips, random prize cards, initial draw |
| **Reward (R)** | Sparse: +1 for winning the game, -1 for losing, 0 otherwise |

### Key Challenges for AI

1. **Variable-length action sequences**: Each turn consists of a sequence of micro-decisions
   (play trainer → attach energy → evolve → use ability → attack). The agent must rank
   *all available options* at each decision point, not just select a single action.

2. **Partial observability**: ~40% of the game state is hidden (opponent's hand, deck,
   prizes). Any search or simulation must *impute* this missing information.

3. **Massive card combinatorics**: With 60-card decks and hundreds of unique card IDs,
   the state space is enormous. Naïve tabular methods are infeasible.

4. **Tight time budget**: Each agent call must return within a soft timeout (1.5s per call)
   with a total 60-second overage bank per match. Exhausting the bank = disqualification.

<!-- notebook cell 5 -->

<a id="2"></a>
## 2. Deck Construction: Why Mega Lucario ex?

Our deck choice was driven by **meta-game dominance analysis** and **mulligan rate optimization**.

### The Mega Lucario ex Archetype

| Slot | Card | Count | Role |
|------|------|-------|------|
| Main Attacker | Mega Lucario ex (#678) | 4 | 270 damage nuke, 3-prize KO |
| Pre-evolution | Riolu (#677) | 3 | Basic setup, evolution target |
| Tech Attacker | Hariyama (#674) | 2 | Non-ex attacker, bypasses Crustle immunity |
| Pre-evolution | Makuhita (#673) | 2 | Hariyama setup |
| Energy Engine | Lunatone (#675) | 2 | Ability: attach extra Fighting Energy from discard |
| Support | Solrock (#676) | 3 | 70 damage with Lunatone synergy |
| Ace Spec | Hero's Cape (#1159) | 1 | +100 HP on Lucario = survives 1 extra hit |
| Gust | Boss's Orders (#1182) | 2 | Force opponent's benched Pokémon active |
| Draw | Carmine (#1192) | 4 | Fast draw engine |
| Draw | Lillie's Determination (#1227) | 4 | Deep draw supporter |
| Search | Dusk Ball (#1102) | 4 | Find any Basic Pokémon from deck |
| Item | Premium Power Pro (#1141) | 4 | Attach from discard |
| Item | Fighting Gong (#1142) | 4 | +10 damage per Gong in play |
| Item | Poké Pad (#1152) | 4 | Recover Supporter from discard |
| Mobility | Switch (#1123) | 2 | Switch active Pokémon |
| Stadium | Gravity Mountain (#1252) | 2 | Reduces Stage 1/2 HP (synergy with OHKO calc) |
| Energy | Basic Fighting Energy (#6) | 13 | Core energy base |
| **Total** | | **60** | |

### Why This Deck?

1. **Raw Power**: Mega Lucario ex deals **270 damage** with its Mega Brave attack.
   Combined with Gravity Mountain (-30 HP to Stage 1/2), this OHKOs almost every
   Pokémon in the format.

2. **Energy Acceleration**: Lunatone's ability attaches a Fighting Energy from the
   discard pile each turn, providing 2 energy attachments per turn when paired with
   the normal energy attachment.

3. **Mulligan Resistance**: With 14 Basic Pokémon (4 Riolu + 3 Solrock + 2 Lunatone +
   2 Makuhita + 3 Lucario counted differently...), the deck has a **<20% mulligan rate**.
   Mulligans give the opponent free card draw, so minimizing them is critical.

4. **Anti-Meta Tech**: Hariyama (non-ex, 210 damage) bypasses Crustle's immunity to
   ex/mega-ex attackers, which is a popular defensive wall strategy.

<!-- notebook cell 7 -->

<a id="3"></a>
## 3. Phase 1: The Heuristic Policy Engine

Our first agent was a pure **rule-based heuristic** — no learning, no search.
It encodes expert knowledge about the Pokémon TCG into a scoring function that
ranks all available options at each decision point.

### Architecture: `LucarioPolicy` Class

```
agent(obs_dict)
  └── LucarioPolicy(obs)
        ├── _count_cards()       → Track field/hand/discard state
        ├── _scan_main_options() → Detect can_switch, can_gust, can_attack
        ├── _plan_attack()       → Greedy KO planner across all attacker×target pairs
        └── choose()             → Score each option → return sorted ranking
```

### Key Heuristic Components

#### a) Target Selection Scoring
Each potential attack target is scored by:
```python
score = prize_value × 1000           # KO value (3 for megaEx, 2 for ex, 1 for basic)
      + energy_count × 150            # Deny opponent energy investment
      + tool_count × 100              # Deny opponent tools
      + stage_bonus                   # Stage 2 = 250, Stage 1 = 130
      + hp                            # Finish off low-HP targets
```

#### b) Energy Attachment Priority
Attach energy to the Pokémon most likely to attack next turn:
- **Hariyama** with < 3 energy gets top priority if facing Crustle
- **Lucario** with < 2 energy gets priority for Mega Brave
- **Solrock** gets energy only if it has 0 (needs 1 for 70-damage attack with Lunatone)
- **Lunatone** gets *negative* priority (never waste energy on a support Pokémon)

#### c) Crustle Wall Counter-Logic
Crustle (#345) has **immunity to ex and mega-ex attackers**. Our agent detects Crustle
on the opponent's field and:
1. **Skips attacking** if Mega Lucario is active vs Crustle active (0 damage waste)
2. **Prioritizes evolving Makuhita → Hariyama** (non-ex, 210 damage bypasses immunity)
3. **Uses Boss's Orders** to gust a non-Crustle target from the bench

#### d) Water Deck Adaptation
When facing Kyogre/Abomasnow water decks:
- Deprioritizes Mega Brave attack (which discards all energy) in late game
- Adjusts target scoring to favor Snover (pre-evolution) KOs

### Result: **LB 900+**

<!-- notebook cell 9 -->

<a id="4"></a>
## 4. Phase 2: Behavioral Cloning + PPO Self-Play

After establishing the heuristic baseline, we attempted to improve it using
**Deep Reinforcement Learning** via a two-stage pipeline:

### Stage A: Behavioral Cloning (BC) Pre-Training

1. **Data Generation**: We ran 1,000+ self-play matches between two copies of the
   heuristic agent, logging every `(state, action_ranking)` pair.

2. **Architecture**: A Transformer-based state encoder:
   - **Input**: 6 EmbeddingBag encoders for cards in active, bench, hand, discard,
     prizes, and stadium. Plus scalar features (HP, energy counts, turn number, etc.)
   - **Backbone**: 4-layer Transformer encoder (d_model=128, 4 heads)
   - **Heads**: Policy head (action logits) + Value head (win probability)

3. **Training**: Cross-entropy loss on the heuristic agent's action rankings,
   MSE loss on game outcomes (1=win, 0=loss).

### Stage B: PPO Self-Play Fine-Tuning

After BC pre-training, we fine-tuned using **Proximal Policy Optimization (PPO)**:
- **Self-play**: The BC-initialized policy plays against a frozen copy of itself
- **Reward shaping**: +1 for win, -1 for loss, +0.1 for taking a prize card
- **KL penalty**: β-weighted KL divergence from the BC prior to prevent catastrophic forgetting
- **GAE**: Generalized Advantage Estimation with λ=0.95

```
BC Pre-training (1000 matches, 3 epochs)
    → PPO Self-Play (20 iterations × 50 matches each)
        → Evaluate vs Heuristic Agent
```

<!-- notebook cell 11 -->

### Why RL Couldn't Beat the Heuristic (25% Peak Win Rate)

Despite extensive hyperparameter tuning, the PPO agent peaked at a **25% win rate**
against the heuristic — far below the 50% break-even point. Here's our analysis
of why:

| Challenge | Impact | Mitigation Attempted |
|---|---|---|
| **Sparse reward** | Only +1/-1 at game end (20-40 turns later) | Prize-card shaping (+0.1) |
| **Variable action space** | 2-50 options per call, context-dependent semantics | Masking + relative scoring |
| **Sequential multi-action turns** | Each turn has ~5-15 sub-decisions | Treating each `select()` as independent |
| **Credit assignment** | Which of 100+ decisions caused the win/loss? | GAE λ=0.95 |
| **Partial observability** | Self-play learns against perfect-info self | Random deck imputation |
| **Heuristic ceiling** | BC prior is already near-optimal for known patterns | KL penalty (β=0.01) |

**Key insight**: The heuristic agent embeds deep domain knowledge (Crustle counters,
water deck adaptation, energy priority trees) that would require millions of self-play
games for RL to rediscover. In a competition with time constraints, the heuristic
approach dominates.

> **Verdict**: RL is a fascinating research direction for PTCG AI, but for this
> competition timeline, pure heuristic + meta tuning proved more effective.

<!-- notebook cell 12 -->

<a id="5"></a>
## 5. Phase 3: Monte Carlo Tree Search (MCTS)

We built a full MCTS engine that uses the competition's `cg.sim` simulator for
forward search during gameplay.

### MCTS Architecture

```
mcts_agent(obs)
  ├── Determinize: Impute opponent's hidden state (deck, hand, prizes)
  ├── For each candidate action (top-6 from heuristic prior):
  │     ├── search_begin(state)        → Create search branch
  │     ├── Rollout (40 steps):
  │     │     ├── search_step(state)   → Advance simulation
  │     │     └── heuristic_policy()   → Guide both players' sub-decisions
  │     └── evaluate_state(state)      → Score: prize_diff + HP + energy
  ├── select best action by average rollout value
  └── Return action ranking
```

### The Time-Budget Problem

MCTS faced a critical constraint: the **1.5-second soft timeout** per agent call
with a **60-second total overage bank**.

| Rollout Depth | Avg Time per Action | Time for 6 Candidates | Budget Impact |
|---|---|---|---|
| 10 steps | ~50ms | ~300ms | Sustainable |
| 20 steps | ~150ms | ~900ms | Marginal |
| 40 steps | ~400ms | ~2400ms | **Bank exhaustion by turn 15** |

With games lasting 30-50 turns, the 60s overage bank was exhausted by mid-game,
causing timeouts and automatic losses.

### Determinization Noise

Another fundamental issue: when simulating the opponent's moves, we must guess
their hidden cards. Our initial approach used placeholder Snorlax cards (`[1072] × N`),
which made simulated opponents unable to evolve, play supporters, or execute
realistic strategies. This introduced massive **simulation bias**.

**Proposed improvement** (Dynamic Deck Inference):
```
Scan opponent's visible cards (active, bench, discard)
  → If Fighting Energy / Riolu / Makuhita → Assume Lucario deck
  → If Hop's Phantump / Cramorant → Assume Trevenant deck
  → If Abra / Kadabra → Assume Alakazam deck
  → If Applin / Grookey → Assume Dipplin Grass deck
  → Default → Lucario (most common archetype)
```

> **Verdict**: MCTS shows tactical promise but the time budget and determinization
> noise make it impractical for this competition format. Pure heuristic agents
> (which execute in <1ms per call) dominate the leaderboard.

<!-- notebook cell 14 -->

<a id="6"></a>
## 6. Meta-Game Analysis: Daily Replay EDA

Kaggle/The Pokémon Company released daily datasets of top-performing replay episodes.
We analyzed 25,000+ matches across 5 days to understand the competitive meta.

### Top Archetypes by Win Rate

| Rank | Archetype | Win Rate | Games | Key Strategy |
|---|---|---|---|---|
| 1 | **Mega Lucario ex** | 76.4% | 55 | Fighting acceleration, OHKO sweeps |
| 2 | **Alakazam** | 74.5% | 55 | Psychic evolution, Rare Candy acceleration |
| 3 | **Hop's Trevenant** | 73.5% | 102 | Mid-range control, Cramorant support |
| 4 | **Hop's Snorlax** | 72.7% | 33 | High-HP wall + Trevenant control |
| 5 | **Dipplin Grass** | 72.1% | 43 | Grass type rush, Bug Catching Set |

### Winner vs Loser Card Correlations

The most impactful discovery: certain cards are **strongly correlated with winning**,
independent of deck archetype.

<!-- notebook cell 16 -->

### Key Takeaways from Meta Analysis

1. **Resource recovery wins games**: Night Stretcher (#1097, +1556 delta) and Sacred Ash
   (#1129, +924 delta) are the two highest-correlated winner cards. Agents that
   recycle Pokémon and energy from the discard outperform those that don't.

2. **Boss's Orders is the best card in the format**: +1526 delta. The ability to force
   the opponent's benched Pokémon active (gusting) enables targeted KOs on key threats
   and game-winning plays.

3. **Mega Abomasnow ex is a trap**: Despite being a powerful-looking mega evolution,
   the Water/Abomasnow archetype has a **-393 delta** — the worst-performing deck in
   the meta. Its slow setup and weakness to Fighting make it easy prey for Lucario.

4. **Crustle wall is easily countered**: With a -176 delta, the Crustle defensive
   strategy is no longer viable. Top agents run Hariyama tech or Boss's Orders to
   bypass it entirely.

5. **Alakazam is high-skill, low-floor**: Despite one team achieving 74.5% with
   Alakazam, the card has a **-238 delta overall**, suggesting that weak implementations
   of the deck drag down its aggregate performance.

<!-- notebook cell 17 -->

<a id="7"></a>
## 7. Hypothesis Testing & Experiment Log

Throughout the competition, we systematically tested hypotheses about what works.
Here's our experiment log:

| # | Hypothesis | Test Method | Result | Action |
|---|---|---|---|---|
| H1 | "Lookahead search improves win rate" | MCTS vs Heuristic, 100 games | ❌ Heuristic won 72% due to time bank exhaustion | Disabled search |
| H2 | "BC pre-training bootstraps RL" | BC → PPO, 20 iterations | ⚠️ Partial: BC loss converged, PPO peaked at 25% WR | Abandoned RL for submission |
| H3 | "Crustle counters are critical" | With/without Hariyama tech, 50 games each | ✅ +15% WR vs Crustle decks | Integrated Hariyama 2-2 line |
| H4 | "More basics → fewer mulligans → more wins" | 3-Riolu vs 4-Riolu, 200 games each | ✅ Mulligan rate dropped 25.9% → 19.1% | Adopted 4-Riolu build |
| H5 | "Going first is always better" | First/second win rate analysis | ✅ 56% vs 44% WR (first vs second) | Always choose to go first |
| H6 | "Water decks can be beaten by ignoring Snover" | Focus Abomasnow vs Snover-first | ✅ Snover-first prevents Mega evolution | Added Snover priority scoring |
| H7 | "Stadium replacement matters" | Track stadium play timing | ✅ Playing G.Mountain over opponent's stadium = +8% WR | Stadium counter logic added |
| H8 | "Dynamic opponent deck inference improves MCTS" | Proposed but not fully tested | 🔬 Theoretical | Documented for future work |
| H9 | "RL + MCTS hybrid can beat heuristic" | PPO policy as MCTS prior | ❌ Worse than pure heuristic due to noisy policy | Abandoned hybrid approach |
| H10 | "TPU/JAX training could scale RL faster" | Architecture analysis | 🔬 Theoretical: JAX + TPU could enable 100x more self-play | Future work |

<!-- notebook cell 18 -->

<a id="8"></a>
## 8. Lessons Learned & What We'd Do Differently

### What Worked ✅

1. **Domain expertise > brute-force learning**: The heuristic agent, encoding
   ~15 specific rules about PTCG strategy, outperformed a neural network trained
   on thousands of games. In partial-information games with complex action spaces,
   expert knowledge is extremely sample-efficient.

2. **Meta-game analysis pays off**: Analyzing daily replay data revealed which cards
   and decks actually win at the top level. This informed both our deck construction
   (more Basics, specific tech choices) and our heuristic tuning (Boss's Orders priority,
   Crustle counter-play).

3. **Crash safety is non-negotiable**: Wrapping the agent in a try-except with a
   legal move fallback prevented dozens of potential disqualifications from edge-case
   game states.

4. **Mulligan optimization is high-ROI**: A simple deck construction change (adding
   1 more Riolu) reduced mulligan rate by 7 percentage points — a free win-rate boost
   with zero code changes.

### What Didn't Work ❌

1. **PPO self-play** in this setting: The combination of sparse rewards, variable
   action spaces, and partial observability made PPO extremely sample-inefficient.
   25% win rate after 20 iterations of training is well below the heuristic baseline.

2. **Deep MCTS rollouts**: The time budget is simply too tight for meaningful forward
   search. Shallow search (10 steps) doesn't look far enough ahead, while deep search
   (40 steps) exhausts the time bank.

3. **Generic determinization**: Filling the opponent's hidden cards with placeholders
   (Snorlax ×60) makes MCTS simulations meaningless. Future work should use dynamic
   deck inference based on observed cards.

### What We'd Do Differently 🔄

1. **Start with heuristics, not RL**: We spent the first week on the BC+PPO pipeline
   before realizing heuristics dominate. Starting with the heuristic agent and spending
   time on meta-tuning would have been more effective.

2. **Use imitation learning from top replays**: Instead of self-play RL, we'd train
   the neural network to imitate the top-performing replay agents — learning from
   winners rather than from random self-play.

3. **Invest in opponent modeling**: Real-time archetype detection (seeing the opponent's
   first few cards and inferring their deck/strategy) would enable adaptive heuristic
   weights for different matchups.

4. **JAX + TPU for scale**: If pursuing RL again, we'd use JAX on Kaggle's free TPU
   v3-8 accelerators for massive parallel self-play. PyTorch on GPU is ~10x slower
   for the highly parallel trajectory generation this problem requires.

<!-- notebook cell 20 -->

## Conclusion

Building a competitive Pokémon TCG AI required balancing theoretical elegance with
practical constraints. While deep RL and MCTS are intellectually appealing approaches,
the combination of partial observability, variable action spaces, tight time budgets,
and short competition timelines strongly favors **expert heuristics tuned with
meta-game intelligence**.

Our journey from a random baseline (LB ~400) to the top public agent (LB 1091)
was driven by:
1. Understanding the game as a POMDP
2. Choosing the right deck archetype (Mega Lucario ex)
3. Engineering a comprehensive heuristic policy
4. Learning from failure (RL, deep MCTS)
5. Adapting to the meta via daily replay analysis

The full code for our heuristic agent is available in our Simulation Track submission
notebook.

---

*Thank you for reading! Feel free to comment with your own experiences — especially
if you had success with RL or MCTS approaches. We'd love to learn what worked for
others!*
