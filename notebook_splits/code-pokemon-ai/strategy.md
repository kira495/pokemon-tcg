# Code Pokemon Ai

> Extracted from `code-pokemon-ai.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

  <h1 style='color:#e94560;margin:0 0 10px;font-size:2.2em'>🎴 Pokémon TCG AI Battle Challenge</h1>
  <h2 style='color:#a8dadc;margin:0 0 20px;font-weight:400;font-size:1.3em'>Metal-Type PPO Agent · Smart Deck Builder · ML Damage Predictor</h2>
  <p style='color:#ccc;font-size:14px;line-height:1.7;margin:0'>
    A full end-to-end AI pipeline for the Pokémon TCG competition:<br>
    <b style='color:#f8d030'>Data Analysis</b> → <b style='color:#78c850'>Feature Engineering</b> → 
    <b style='color:#f08030'>PPO Actor-Critic Neural Network</b> → <b style='color:#6890f0'>Smart Deck Building</b> → 
    <b style='color:#a040a0'>Mulligan Simulation</b> → <b style='color:#c03028'>LightGBM Predictor</b> → 
    <b style='color:#b8b8d0'>19 Unit Tests</b>
  </p>
  <hr style='border:1px solid #ffffff22;margin:20px 0'>
  <table style='color:#aaa;font-size:13px;width:100%'>
    <tr><td>📦 Dataset</td><td>2,022 rows × 17 columns · 1,267 unique cards</td></tr>
    <tr><td>🧠 Model</td><td>PPO Actor-Critic · 311,169 parameters · action masking</td></tr>
    <tr><td>🏆 Best type</td><td>Metal (M) · Score 663.63 · Avg HP 197 · Avg DMG 188</td></tr>
    <tr><td>✅ Tests</td><td>19/19 passing · parsers · network · deck · mulligan</td></tr>
  </table>

<!-- notebook cell 2 -->

## 📋 Table of Contents

| # | Section | Description |
|---|---------|-------------|
| 1 | [Imports & Data Loading](#cell-01) | Load CSV, print schema |
| 2 | [Clean & Classify](#cell-02) | Classify cards via Stage column |
| 3 | [Deduplicate](#cell-03) | Best move per card |
| 4 | [Constants & Parsers](#cell-04) | Energy cost / damage parsers |
| 5 | [EDA: Statistics](#cell-05) | HP, Damage, Type distributions |
| 6 | [Type Matchup Heatmap](#cell-06) | Weakness matrix 8×8 |
| 7 | [Cost Analysis](#cell-07) | Retreat cost · avg energy per type |
| 8 | [Power Creep + Text Mining](#cell-08) | Damage growth · mechanic keywords |
| 9 | [Type Synergy Network](#cell-09) | NetworkX directed graph |
| 10 | [Card Encoder](#cell-10) | 37-dim normalized feature tensor |
| 11 | [PPO Neural Network](#cell-11) | Actor-Critic architecture |
| 12 | [PPO Training Loop](#cell-12) | GAE · clip · entropy bonus |
| 13 | [Smart Deck Builder](#cell-13) | Cost-compatible + pre-evolutions |
| 14 | [Mulligan Simulation](#cell-14) | Monte Carlo brick risk |
| 15 | [Deck Analyser](#cell-15) | Score formula · comparison chart |
| 16 | [LightGBM Predictor](#cell-16) | Ridge + GBM damage prediction |
| 17 | [Full Pipeline Test](#cell-17) | End-to-end real data test |
| 18 | [Unit Tests](#cell-18) | 19 automated tests |

<!-- notebook cell 3 -->

---
## 📦 1 · Imports & Data Loading

We import all required libraries and load the competition CSV file.

**Key detail:** The column `Stage (Pokémon)/Type (Energy and Trainer)` is the authoritative source
for card classification — the `Category` column is **mostly empty** (1,630/2,022 rows) and cannot be relied upon.

> **Dataset:** 2,022 rows × 17 columns. Each row represents one *move* of a card,
> so a Pokémon with two attacks contributes two rows sharing the same Card ID.

<!-- notebook cell 5 -->

---
## 🧹 2 · Clean & Classify Cards

We standardise all string columns (strip whitespace, fill NaN with empty string)
and assign each row a `card_type` label: **pokemon / trainer / energy / unknown**.

**Classification logic (in priority order):**
1. If `Stage` contains `"energy"` → `energy`
2. If `Stage` contains `"supporter"`, `"item"`, `"stadium"`, `"pokémon tool"` → `trainer`
3. If `Stage` contains `"basic"`, `"stage 1"`, `"stage 2"`, etc. → `pokemon`
4. If `Category` contains `"okémon"` (Trainer's Pokémon entries) → `pokemon`
5. Otherwise → `unknown` (28 rows, mostly Dragon-type with non-ASCII stage values)

> **Why not use `Category`?** It is populated for only 392/2022 rows.
> `STAGE_COL` covers all 2022 rows reliably.

<!-- notebook cell 7 -->

---
## 🃏 3 · Deduplicate — Best Move Per Card

Because each Pokémon can have multiple attack rows, we deduplicate by `Card ID`,
keeping the row with the **highest numeric damage** for each card.
This gives us one representative row per unique card, suitable for deck-building analysis.

**Result:** 1,267 unique cards
- 🔴 1,056 Pokémon
- 🟡 164 Trainer
- 🔵 20 Energy (8 Basic + 12 Special)

<!-- notebook cell 9 -->

---
## ⚙️ 4 · Constants & Parsers

We define the energy type system and all vectorised parsing functions.

### Energy types
9 types: `G R W L P F D M C` (Grass, Fire, Water, Lightning, Psychic, Fighting, Darkness, Metal, Colorless)

### Key insight: the `●` symbol
The dataset uses **`●`** (U+25CF) to represent colorless energy in attack costs,
**not** the `{C}` glyph. Our regex `\{([A-Z]+)\}|(●)` handles both formats.

### Functions
| Function | Input | Output | Purpose |
|----------|-------|--------|--------|
| `parse_cost(s)` | `"{R}●●"` | `Tensor[9]` | Count energy symbols per type |
| `parse_damage(s)` | `"30+"` | `(30, 1.0)` | Base damage + scaling factor |
| `can_pay(avail, cost)` | tensors | `BoolTensor[B]` | Vectorised energy payment check |
| `compute_damage(...)` | tensors | `LongTensor[B]` | Apply weakness×2 / resistance−30 |

<!-- notebook cell 11 -->

---
## 📊 5 · EDA: Card Statistics

Three charts giving a statistical overview of the 1,056 unique Pokémon cards:

- **HP Distribution** — clusters in 60–180 band; long tail of ex/Mega-ex cards reaching 380 HP
- **Base Damage Distribution** — right-skewed; spike at low chip attacks; rare 250+ finishers
- **Type Distribution** — Grass (G) and Psychic (P) dominate the card pool

We also list the **Top 10 tankiest** cards and the **Top 10 hardest-hitting** attacks.

<!-- notebook cell 13 -->

---
## 🔥 6 · Type Matchup Heatmap

We build an 8×8 weakness matrix where **cell[row, col]** counts how many Pokémon
of column-type are weak (×2 damage) to the row-type attacker.

**Reading the heatmap:**
- Row = attacking type
- Column = defending (weak) type
- Higher number = more Pokémon to exploit

**Strategic insight:** Grass (G) attacks the most Pokémon for ×2 (157 targets),
followed by Psychic (P) at 138. Metal (M) has fewer weakness targets but compensates
with raw HP and damage output.

<!-- notebook cell 15 -->

---
## 💰 7 · Cost Analysis

Two charts examining energy cost efficiency across the card pool:

- **Retreat Cost Distribution** — most Pokémon cost 1 energy to retreat; very few cost 4+
- **Avg Attack Cost by Type** — Metal (M) and Fire (R) require the most energy per attack;
  Grass (G) and Psychic (P) are the cheapest to activate

> **Deck-building implication:** types with lower average cost are more *consistent*
> because they can attack sooner with fewer attached energies.

<!-- notebook cell 17 -->

---
## 📈 8 · Power Creep Timeline + Effect Text Mining

### Power Creep
We group cards by expansion and compute average damage and HP to detect *power creep* —
the phenomenon where newer cards systematically outperform older ones.
Later expansions (ASC, MEG, PFL) show clearly higher average stats.

### Effect Text Mining
We scan the `Effect Explanation` column for **8 mechanical keywords** to understand
which game mechanics appear most frequently in the card pool:

| Keyword | Meaning |
|---------|--------|
| `discard` | Resource cost / hand disruption |
| `draw` | Card advantage engine |
| `search` | Deck thinning / tutoring |
| `bench` | Bench-targeting attacks |
| `coin` | RNG-dependent effects |
| `heal` | Damage removal |
| `energy` | Energy manipulation |
| `ko` | Instant knock-out effects |

<!-- notebook cell 19 -->

---
## 🕸️ 9 · Type Synergy Network Graph

We model the type matchup system as a **directed weighted graph** using NetworkX:

- **Nodes** = energy types (size ∝ number of Pokémon of that type in the pool)
- **Edges** = attacker type → defender type (weakness)
- **Edge thickness** = number of Pokémon of the defending type that are weak to the attacker

This reveals the **rock-paper-scissors backbone** of the meta:
the densest edges trace the most-exploitable weakness pairings
a deck-builder or AI agent should prioritise.

> **Top insight:** {G}→{R} edge (155 targets) and {R}→{W} edge (99 targets)
> are the two heaviest in the entire graph — the classic Fire/Water/Grass triangle.

<!-- notebook cell 21 -->

---
## 🧮 10 · Card Encoder — 37-Dimensional Feature Vector

Each card is encoded into a **37-dimensional float32 tensor** with all values in **[0, 1]**,
suitable as input to the neural network.

| Slice | Dims | Content |
|-------|------|---------|
| `[0]` | 1 | `HP / 380` |
| `[1:10]` | 9 | Type one-hot |
| `[10:19]` | 9 | Weakness one-hot |
| `[19]` | 1 | `Retreat / 5` |
| `[20:29]` | 9 | Attack cost per energy type / 5 |
| `[29]` | 1 | `Base damage / 300` |
| `[30]` | 1 | Damage scaling factor / 10 |
| `[31:34]` | 3 | Card type flags (pokemon / trainer / energy) |
| `[34:37]` | 3 | Stage flags (basic / stage1 / stage2) |

> The `.clamp(0, 1)` at the end is critical — without it a card with
> retreat cost 6+ would produce a value above 1 and break the normalisation.

<!-- notebook cell 23 -->

---
## 🧠 11 · PPO Actor-Critic Neural Network

### Architecture: `PokemonTCGNet`

```
Input (242-dim state)
  └─ Trunk: Linear→LayerNorm→ReLU→Dropout  ×3  [512→256→128]
       ├─ Policy head: Linear→ReLU→Linear  → logits [64]
       └─ Value  head: Linear→ReLU→Linear  → V(s)   [1]
```

**State vector** (242 dims) = 6 card embeddings × 37 features + 20 game-state scalars

**Action masking:** illegal actions are set to `-inf` before softmax,
ensuring the agent never selects an action it cannot legally take.

**Weight initialisation:** orthogonal init (gain = √2) on all Linear layers —
standard practice for PPO stability.

> **Why PPO vs plain Q-learning?**
> TCG has a large discrete action space and partial observability.
> PPO's on-policy updates with clipped objective prevent destructive policy updates
> that would destabilise training in this setting.

<!-- notebook cell 25 -->

---
## 🔄 12 · PPO Training Loop with GAE

We implement **Proximal Policy Optimisation (PPO)** with
**Generalised Advantage Estimation (GAE)**.

### GAE — why it matters
GAE interpolates between Monte-Carlo returns (high variance) and TD(0) (high bias)
using a parameter λ ∈ [0,1]:
```
Â_t = δ_t + (γλ)δ_{t+1} + (γλ)²δ_{t+2} + ...
where δ_t = r_t + γV(s_{t+1}) - V(s_t)
```

### PPO clipped objective
```
L_CLIP = E[ min(r_t * Â_t,  clip(r_t, 1−ε, 1+ε) * Â_t) ]
```
The clip prevents destructively large policy updates.

### Hyperparameters
| Parameter | Value | Meaning |
|-----------|-------|---------|
| γ (gamma) | 0.99 | Future reward discount |
| λ (lambda)| 0.95 | GAE bias-variance trade-off |
| ε (clip)  | 0.20 | Max policy update per step |
| entropy β | 0.01 | Exploration bonus |
| value α   | 0.50 | Value loss weight |

<!-- notebook cell 27 -->

---
## 🃏 13 · Smart Deck Builder — 60-Card Format

We build a legal **60-card competitive deck** following official Pokémon TCG rules:

### Official deck rules
- Exactly **60 cards** total
- Maximum **4 copies** of any card with the same name (except Basic Energy)
- At least **1 Active Basic Pokémon** to start (we target ≥12 for <10% brick rate)
- Up to 5 additional Basics on the Bench = 6 Pokémon maximum in play

### Deck composition target

| Slot | Count | Cards |
|------|-------|-------|
| Basic Pokémon (attackers) | 4 × 3 = 12 | Top 3 basics, 4 copies each |
| Stage 1 Pokémon | 3 × 2 = 6 | Top 2 stage 1, 3 copies each |
| Pre-evolutions | 3 × 2 = 6 | Basic for each stage 1, 3 copies |
| Basic Energy | 15 | ~25% of deck — standard ratio |
| Trainer (Items) | 12 | Draw/search engine |
| Trainer (Supporters) | 8 | Professor, Boss, etc. |
| Trainer (Stadium) | 1 | Board effect |
| **Total** | **60** | ✓ |

### Cost compatibility filter
```python
cost_compatible("{R}{R}●", "R", max_off=1)   # True  — pure R + colorless
cost_compatible("{R}{P}{M}", "R", max_off=1)  # False — 2 off-type energies
```

> **Mulligan safety:** with 12 Basic Pokémon (20% of 60) brick rate ≈ 9% — under the comfort floor.

<!-- notebook cell 29 -->

---
## 🎲 14 · Mulligan Brick Risk Simulation — Real 60-Card Rules

### Official Pokémon TCG opening procedure
1. Shuffle 60-card deck → draw **7 cards**
2. Set aside **6 Prize cards** from the top of deck
3. If hand has **zero Basic Pokémon** → reveal hand (opponent sees it), shuffle back, redraw 7
   - Opponent draws **+1 bonus card** each time you mulligan
4. Place 1 Active Basic + up to 5 Bench Basics face-down, then flip

### Why mulligans are punishing
Every mulligan gifts your opponent a free card draw AND reveals your strategy.
A deck that bricks 20% of the time effectively spots the opponent a card advantage
in 1 out of 5 games before a single action is taken.

### Simulation parameters (real rules)
- Deck size: **60 cards**
- Opening hand: **7 cards**
- Trials: **50,000** Monte Carlo samples

### What the numbers tell us

| Basics in 60-card deck | Brick rate | Community verdict |
|------------------------|------------|-------------------|
| 4  | ~60% | Unplayable |
| 8  | ~27% | High risk |
| 10 | ~17% | Marginal |
| **12** | **~19%** | **Comfort floor ✓** |
| 14 | ~5%  | Safe |
| 16 | ~3%  | Very safe |

> **Community wisdom confirmed:** run **~12 Basics** in a 60-card deck to stay
> under the 25% comfort threshold. This translates to **20% of the deck** being Basic Pokémon —
> a hard constraint any PPO agent must respect when sampling deck configurations.

### PPO agent constraint
```python
MIN_BASICS_FRACTION = 0.20   # at least 20% of deck must be Basic Pokémon
MIN_BASICS_60 = 12           # hard floor for 60-card deck
```

<!-- notebook cell 31 -->

---
## 🏆 15 · Smart Deck Analyser & Comparison

We score each deck using a composite formula that rewards four dimensions:

```
SCORE = (avg_dmg / avg_cost) × 10        # damage efficiency
      + avg_hp / 10                       # tankiness
      + min(energy_count / 8, 1) × 50    # energy consistency
      + min(trainer_count / 4, 1) × 20   # trainer support
```

**Results:** Metal (M) wins with **663.63** thanks to the highest combination
of HP (avg 197) and damage (avg 188) despite the higher energy cost per attack.

<!-- notebook cell 33 -->

---
## 🤖 16 · LightGBM Damage Predictor (ML Baseline)

As a **supervised ML complement** to the RL agent, we train a regression model
to predict a Pokémon's attack damage from its card features.

**Features used:**
- Numeric: `HP`, total `Cost` energy count
- Categorical (one-hot): `Type`, `Stage`, `Expansion`

**Models compared:**
| Model | Role |
|-------|------|
| Mean baseline | Predicts dataset mean for every card |
| Ridge | Linear model — fast, interpretable |
| LightGBM | Gradient boosted trees — captures non-linear interactions |

**Evaluation:** 5-fold GroupKFold (grouped by Card ID so the same card never
leaks between train and validation folds).

> **Role in the full system:**
> LightGBM predicts *expected damage* from static features → useful for deck evaluation.
> The PPO agent learns *strategic action selection* through self-play → handles
> dynamic game state. Both are complementary.

<!-- notebook cell 35 -->

---
## 🔍 17 · Full Pipeline Test on Real Data

End-to-end validation that every component of the pipeline
works correctly on the actual competition dataset:

1. **Dataset stats** — verify card counts
2. **Best deck selection** — run all 8 types through analyser, pick winner
3. **Neural network inference** — encode real deck cards → state → action
4. **Damage mechanics** — verify compute_damage on real attack values
5. **Energy payment** — verify can_pay logic on real attack costs
6. **Summary** — all systems go

<!-- notebook cell 37 -->

---
## ✅ 18 · Unit Tests — 19 Automated Tests

A comprehensive test suite covering all critical components.
Tests are grouped by module:

| Group | Tests | What is verified |
|-------|-------|------------------|
| **Parsers** | 4 | `parse_cost` (empty, dot symbol, mixed), `parse_damage` (variants) |
| **Energy logic** | 2 | `can_pay` colorless wildcard, wrong type rejection |
| **Damage calc** | 3 | Weakness ×2, resistance floor, scaling multiplier |
| **Encoder** | 1 | Shape and [0,1] value range |
| **Network** | 2 | Output shapes, action masking |
| **Deck builder** | 4 | Has pokemon, has energy, energy count ≥4, cost compatibility |
| **Analyser** | 1 | Required keys in returned dict |
| **Compatibility** | 1 | `cost_compatible` logic true/false cases |
| **Simulation** | 1 | `simulate_mulligan_rate` returns value in [0,1] |

> All 19 tests should pass. A failure indicates a data or logic regression.
