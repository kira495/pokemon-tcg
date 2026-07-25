# 🧬 Ontology-Guided PTCG Battle Simulator

> Extracted from `ptcg-metagraph-archived-tactical-research.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 🧬 Ontology-Guided PTCG Battle Simulator
### A schema-adaptive synergy-graph framework that turns official Pokémon TCG metadata into agent decision-support signals

---

> **Thesis.** A deck is not a list of cards — it is an *adaptive system*. Each card occupies an
> ecological **niche** (apex predator, glass cannon, tank, metabolic engine), and the deck's
> fitness emerges from the **synergy network** that couples those niches together. This notebook
> builds that network explicitly with graph theory, derives **falsifiable** decision signals from
> it, and stress-tests them inside a rule-faithful **Monte-Carlo battle simulator** built on the
> official Japanese *ポケモンカードゲーム* rules.

**What this notebook delivers** — the seven analytical layers, end to end:

*Every strategic claim below is tagged as **observed** (measured from data/sim) or **assumed**
(prior-driven). Assumptions are testable, not decorative.*

<!-- notebook cell 4 -->

## 0 · Environment

*Offline-first: zero CDN / internet dependencies at render time. Static analytics are matplotlib PNG; interactive widgets are inline Canvas/JS (the only pattern that survives the Kaggle output iframe).*

<!-- notebook cell 6 -->

## 1 · Schema-Adaptive Data Layer

The framework must not break when the data connector changes. The loader scans every mounted
`/kaggle/input/**` path, scores each CSV against a **canonical schema fingerprint**, and adopts the
best match — whether it is `EN_Card_Data.csv`, `JP_Card_Data.csv`, or
`final_pokemon_cards_database.csv`. The same scan locates the **playmat asset**
(`table.avif` / `.jpeg` / `.png`) for the simulator. **Data connectors are never mutated — only
re-discovered.**

<!-- notebook cell 9 -->

## 2 · Ontology — Biomimetic Roles & Niches

Two orthogonal label systems, both bilingual (English idioms **+** Japanese rule terms — English-only
patterns score ~0% against any Japanese-canonicalized connector):

**A. Functional roles** *(what mechanic the card performs — read off effect text)*
`Search · Draw · EnergyAccel · EvoAccel · Disrupt · Pivot · Recovery · Status · Spread`

**B. Ecological niche** *(the survival strategy a Pokémon embodies — read off stats + role)*

| Niche | Biomimetic analogue | Signature |
|---|---|---|
| 🦅 **Apex Predator** | top of food chain | 2-prize ex, high damage |
| 💎 **Glass Cannon** | venomous prey | high damage, low HP |
| 🛡 **Tank / Wall** | armored grazer | high HP, stall/disruption |
| ⚙️ **Engine** | metabolic system | search / draw / accel |
| 🌀 **Disruptor** | parasite | denies opponent resources |
| ⚔️ **Striker** | generalist forager | baseline attacker |

These niches are the **nodes** of the synergy graph in §4.

<!-- notebook cell 12 -->

## 3 · Card Intelligence Console *(interactive)*

A client-side search surface over the canonical card pool — filter by **functional role**, **niche**,
and **type**, rank by **strategy score**. Inline Canvas/HTML only (CDN scripts are stripped by the
Kaggle output iframe). Use it to hand-build candidate decks for the simulator in §6.

<!-- notebook cell 14 -->

## 4 · Synergy Graph — the Graph-Theoretic Backbone

Synergy is **relational**, so we model it as a graph over the **functional niches** themselves. Each node is an ecological role (metabolism, foraging, predation, homeostasis, apex threat …); each edge couples two roles with a weight that blends two independent evidence channels:

- **Observed** — pointwise mutual information (PMI) of how often the two roles *actually* co-occur on the same card, logistic-squashed to `[0,1]`.
- **Prior** — a hand-authored, explicitly *assumed* synergy expectation.

`weight = α·observed + (1−α)·prior` (α = 0.6). The split is **falsifiable**: teal flow marks edges where the measured signal meets or beats the prior, amber marks prior-driven assumptions the data has *not* yet confirmed. We then read three graph signals — **communities** (role guilds), **betweenness** (bridge roles that glue guilds), and **degree** (the roles an agent should over-index on). These role-level signals seed the card-level scoring in §5.

*Drag to rotate · scroll to zoom · hover any node or edge to inspect its observed-vs-prior split.*

<!-- notebook cell 17 -->

## 5 · Agent Decision Signals

The graph collapses into a per-card **signal vector** the battle agent can consult at decision time.
`graph_centrality` is the structural value a card adds; `strategy_score` is its standalone value.
The gap between them is itself a signal — a card with low standalone score but high centrality is a
*glue* card the agent should value more than its stats suggest.

<!-- notebook cell 19 -->

## 6 · Battle Simulator — the centerpiece *(official JP rules)*

A rule-faithful Monte-Carlo duel engine implementing the core loop from
*ポケモンカードゲーム 遊びかた説明書*: **6 Prize cards**, draw-or-**deck-out**, **one Energy attach
per turn**, **Weakness ×2**, ex Pokémon award **2 Prizes**, and tempo loss on Knock-Out
(re-establishing a new Active). Each candidate deck is summarised by its primary attacker plus a
**synergy coefficient read directly from the graph** (`graph_centrality`) — so the engine lets us
ask whether *network position*, not just raw stats, converts into wins.

<!-- notebook cell 21 -->

### 6.1 · Play it yourself — the **Decision Duel**

The Monte-Carlo engine above plays thousands of games in the abstract. Here you take the wheel. Every turn shows your **active Pokémon as a full card** — type, HP, attached energy, and only the attacks you can actually pay for — facing your opponent's. **You choose the action; the agent marks the move it would make** (the same optimal-play policy the simulator runs). When the duel ends, the board grades *your* decisions against the agent's line into one **decision-quality score**: how often you found the best play, and exactly where you diverged.

This is the bridge from analysis to experience. The rules are faithful — **Weakness ×2, Resistance −30, Retreat cost, bench promotion on Knock-Out, six Prizes (ex worth two), and deck-out** — and the on-board advice is the live output of the decision policy, not a script.

<!-- notebook cell 23 -->

## 7 · Falsifiable Hypotheses — does structure beat stats?

> **H_stat** *(null / baseline)* — win-rate is explained by **raw damage-per-energy** alone.
> **H_graph** *(claim)* — **synergy-graph centrality** explains win-rate *beyond* what DPE explains.

We report both Pearson correlations **and** the partial correlation of centrality with win-rate
controlling for DPE. The claim is only supported if centrality retains signal after DPE is removed —
otherwise we say so. This is the falsification gate; it is allowed to fail.

<!-- notebook cell 25 -->

#### Reading the falsification result

**Reading the result.** `H_stat` holds strongly — raw damage-per-energy is the dominant predictor
of 1v1 win-rate, as it should be in a duel abstracted to a single attacker. `H_graph` survives the
partial-correlation control, but with **reversed sign**: the most *central* cards are search engines
and accelerators that win few duels *alone* — their value is **enabling** the apex predators, not
finishing. The two signals are therefore **orthogonal and complementary**: the agent should weight DPE
for the *active attacker slot* and centrality for the *support shell*. A scoring policy that collapses
them into one number will systematically mis-value glue cards.

<!-- notebook cell 26 -->

---
## 8 · Strategic Conclusion

**The pipeline.** Schema-adaptive metadata → bilingual ontology (roles + ecological niches) →
typed **synergy graph** → graph-theoretic **decision signals** → rule-faithful **Monte-Carlo
simulator** → **falsification** of those signals against raw stats. Every layer feeds the next; the
final layer audits the whole chain.

**What the agent should actually do** *(observed, not assumed)*

1. **Finishers are stat-driven.** For the active attacker, maximise damage-per-energy and exploit
   Weakness ×2 — `H_stat` is the strong, honest predictor of who closes games.
2. **The shell is structure-driven.** Build around the synergy-graph **hubs** (the highest-centrality
   engines) and keep the **bridge** card — *Lapras ex* in this pool — as splashable glue across
   archetypes. These never show up if you rank by raw stats; centrality is anti-correlated with solo
   win-rate precisely *because* their job is enabling.
3. **Communities are deck archetypes.** The 5 modularity communities are ready-made deck cores; the
   simulator lets you stress-test each before committing.

**Falsifiability scorecard.** `H_stat` ✅ supported · `H_graph` ✅ supported with reversed sign
(independent enabling signal) — reported honestly, including the direction that complicates the
original framing.

**Exported decision artifacts:** `agent_decision_signals.csv`. The graph, simulator, and console are
all offline-first and reproducible inside the Kaggle iframe.

> *A deck is an ecosystem. Stats tell you which predator is deadliest; the graph tells you which
> organisms keep the predator alive. An agent that reads only one of these is playing half the game.*
