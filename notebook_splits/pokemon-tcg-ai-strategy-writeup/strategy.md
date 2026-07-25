# Pokemon Tcg Ai Strategy Writeup

> Extracted from `pokemon-tcg-ai-strategy-writeup.py`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

Pokémon TCG AI Battle Challenge Strategy — Competition Overview & Writeup

## Competition Overview

The Pokémon Company has launched the **PTCG AI Battle Challenge Strategy**, a Kaggle competition challenging developers to build AI agents that can play the Pokémon Trading Card Game at a competitive level. The competition runs on Google's Kaggle platform with a total prize pool exceeding **$300,000**.

**Organizers:** The Pokémon Company, Matsuo Institute, HEROZ
**Partners:** Google, Google Cloud, Nvidia
**Platform:** Kaggle
**Deadline:** September 13, 2026

---

## Why Pokémon TCG Is Hard for AI

Unlike Chess or Go, Pokémon TCG presents unique challenges that make it significantly harder for AI systems:

1. **Hidden Information** — You can't see your opponent's hand, deck, or prizes. Decisions must be made under uncertainty.
2. **Card Draw Randomness** — Outcomes depend on shuffled decks. The same play can succeed or fail based on what you draw.
3. **Massive Action Space** — ~2,022 legal cards, each with unique abilities, attacks, evolution chains, and type matchups.
4. **Complex State** — Active Pokémon, benched Pokémon, attached energy, Trainer cards, tool effects, stadium effects, status conditions — all interact simultaneously.
5. **Multi-Turn Planning** — Building energy for a knockout 3 turns ahead while managing an opponent's board state.
6. **Meta Adaptation** — The best deck today may be countered tomorrow. Agents must handle shifting metagames.
7. **Time Pressure** — 10 minutes per match. No time for exhaustive search.

---

## Competition Structure

### Two Categories, Two Deadlines

| | Simulation Category | Strategy Category |
|---|---|---|
| **What** | Submit AI agents for automated matches | Submit a written report on your strategy |
| **Deadline** | August 16, 2026 | September 13, 2026 |
| **Ranking** | Live ELO-style ladder | Judged on stability, deck design, report quality |
| **Prize** | None (pathway to Strategy) | Top 8: $30,000 each + Finals invite |

### Strategy Category Scoring

| Factor | Weight |
|---|---|
| Model/Agent Approach | 70% |
| Deck Design Concept | 20% |
| Report Quality | 10% |

**Key insight:** A high ladder ranking helps but does NOT guarantee a top Strategy finish. Teams in the middle or lower tiers can place highly through original analysis and well-structured reporting.

### Finals (Second Round)

- **Top 8 teams** from Strategy Category advance
- **Location:** Japan (venue TBD)
- **Format:** Live tournament broadcast on Pokémon's official YouTube
- **Prize:** 1st place: $50,000 | 2nd place: $30,000
- **Finalists also receive:** $3,000 Google Cloud credits each

---

## The Card Pool

The competition provides a curated pool of **2,022 cards** from the Standard format:

| Card Type | Count | % |
|---|---|---|
| Basic Pokémon | 958 | 47.4% |
| Stage 1 Pokémon | 618 | 30.6% |
| Stage 2 Pokémon | 229 | 11.3% |
| Item | 82 | 4.1% |
| Supporter | 61 | 3.0% |
| Pokémon Tool | 28 | 1.4% |
| Stadium | 26 | 1.3% |
| Special Energy | 12 | 0.6% |
| Basic Energy | 8 | 0.4% |

### Card Categories (Special Traits)

| Category | Count |
|---|---|
| Trainer's Pokémon (Team Rocket) | 85 |
| Tera (Stellar) | 60 |
| Ancient | 26 |
| Trainer's Pokémon (N) | 26 |
| Trainer's Pokémon (Hop) | 21 |
| Future | 17 |
| Various Trainer's Pokémon | 150+ |
| Fossil | 10 |
| Tera (multi-type) | 30+ |

### Data Provided

- `EN_Card_Data.csv` — English card data (2,022 cards, 17 columns)
- `JP_Card_Data.csv` — Japanese card data
- `Card_ID List_EN.pdf` — Visual card reference (English)
- `Card_ID List_JP.pdf` — Visual card reference (Japanese)

---

## Technical Architecture

### What You Build

An **AI Training Agent** — a Python program that:

1. Reads the current game state from the simulator API
2. Decides which action to take (play a card, attack, retreat, use an ability, end turn, etc.)
3. Returns the chosen action to the simulator
4. Runs within 10 minutes per match

### Simulator Components (from sample submission)

```
sample_submission/
├── cg/
│   ├── __init__.py
│   ├── api.py          # Game state API (26.9 KB — substantial)
│   ├── cg.dll          # Compiled simulator (Windows)
│   ├── libcg.so        # Compiled simulator (Linux)
│   ├── libcg.dylib     # Compiled simulator (macOS)
│   ├── libcg-arm64.so  # Compiled simulator (ARM Linux)
│   ├── game.py         # Game interface
│   ├── sim.py          # Simulator wrapper
│   └── utils.py        # Utility functions
├── deck.csv            # Sample deck (60 cards)
└── main.py             # Entry point
```

The simulator is provided as compiled binaries (`.dll`, `.so`, `.dylib`) — you don't build the game engine, you build the **player**.

### Submission Format

- Submit an **agent bundle** (Python code + dependencies)
- Max 5 submissions per team per day
- Only your 2 most recent submissions count for final ranking
- ELO-style Gaussian rating system (wins rise, losses fall, margin doesn't matter)

---

## Strategic Considerations

### Deck Building (20% of Strategy Score)

With ~2,022 cards available, deck construction is a core strategic decision:

- **60-card decks** — Standard Pokémon TCG rules
- **Type balance** — Energy types, weakness coverage, resistance
- **Evolution lines** — Basic → Stage 1 → Stage 2 (consistency vs. power)
- **Trainer ratios** — Items, Supporters, Tools, Stadiums
- **Win conditions** — Aggressive rush, control, combo, stall
- **Meta reads** — What will other teams bring?

### Agent Design (70% of Strategy Score)

The most heavily weighted factor. Potential approaches:

1. **Rule-based / Heuristic** — Hand-crafted rules from competitive TCG knowledge
   - Pros: Fast, interpretable, no training data needed
   - Cons: Brittle, hard to generalize

2. **Monte Carlo Tree Search (MCTS)** — Search future game states
   - Pros: Theoretically sound, handles uncertainty
   - Cons: Very slow with large action spaces (10-min limit)

3. **Reinforcement Learning** — Train against self-play
   - Pros: Can discover novel strategies
   - Cons: Requires massive compute, reward shaping is hard

4. **LLM-based** — Use a language model to reason about game state
   - Pros: Can handle complex state descriptions
   - Cons: Slow inference, may not make optimal tactical decisions

5. **Hybrid** — Combine approaches (e.g., MCTS for tactical decisions + heuristic for deck management)

### Report Writing (10% of Strategy Score)

The 2,000-word report must explain:
- Your agent's decision-making architecture
- Why you chose this approach
- How your deck design supports your strategy
- What makes your approach novel or interesting
- Honest assessment of strengths and weaknesses

---

## Key Deadlines

| Date | Milestone |
|---|---|
| June 16, 2026 | Competition launched |
| August 6, 2026 | Strategy Category entry/merge deadline |
| August 9, 2026 | Simulation Category entry/merge deadline |
| August 16, 2026 | Simulation Category final submission deadline |
| August 17, 2026 | Simulation matches end (~2 weeks for leaderboard convergence) |
| September 6, 2026 | Strategy Category entry/merge deadline |
| September 13, 2026 | Strategy Category final submission deadline |
| September 14 – October 11, 2026 | Judging period |
| Late 2026 | Finals in Japan (live broadcast) |

---

## Getting Started

### 1. Join the Competition

- Go to [kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy](https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy)
- Accept the rules
- Join a team (or create one)

### 2. Download the Data

```bash
kaggle competitions download pokemon-tcg-ai-battle-challenge-strategy
```

### 3. Study the Card Pool

- Read `EN_Card_Data.csv` — understand card stats, types, moves, effects
- Study type matchups (Grass > Water > Fire > Grass, etc.)
- Identify strong evolution lines and combos

### 4. Build Your Agent

- Start with the sample submission as a template
- Implement your game logic in `main.py`
- Test locally before submitting

### 5. Submit & Iterate

- Max 5 submissions/day
- Monitor the leaderboard
- Iterate on both agent and deck

---

## Competition Analysis

### Strengths of This Competition

- **Well-defined problem** — Clear rules, provided simulator, measurable outcomes
- **Real-world relevance** — TCG AI has practical applications (PTCG Live, game testing)
- **Multi-faceted evaluation** — Not just win rate; creativity and explanation matter
- **Accessible** — Anyone can enter, no special hardware required for submission

### Challenges

- **Black-box simulator** — The compiled binaries limit debugging
- **Time pressure** — 10 minutes per match constrains complexity
- **Meta game** — Other teams' strategies affect your performance
- **Report quality** — Writing well is as important as building well

### Edge Cases to Consider

- What happens when both players run out of cards?
- How does the agent handle prize card mechanics?
- What about Pokémon with multiple evolution paths?
- How does the agent respond to unexpected opponent plays?

---

## Conclusion

The Pokémon TCG AI Battle Challenge is a unique intersection of game theory, AI/ML engineering, and competitive card game strategy. With $300,000+ in prizes and the backing of The Pokémon Company, Google, and Nvidia, it represents a significant opportunity for AI researchers and game developers alike.

The key to winning isn't just building the strongest agent — it's about presenting a well-reasoned, novel approach that demonstrates deep understanding of both the game and the AI techniques employed.

**The clock is ticking. The competition closes September 13, 2026.**

---

*Competition URL: https://www.kaggle.com/competitions/pokemon-tcg-ai-battle-challenge-strategy*
