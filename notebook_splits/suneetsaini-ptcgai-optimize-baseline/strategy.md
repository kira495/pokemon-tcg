# Pokémon TCG AI Battle - Phase 3 Optimized Agent

> Extracted from `suneetsaini__ptcgai-optimize-baseline.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle - Phase 3 Optimized Agent

## Key Features:
- **Opponent Deck Archetype Recognition** - Identifies opponent's deck from played cards
- **Matchup-Specific Strategy Adaptation** - Adjusts playstyle based on identified matchup
- **Probabilistic Decision Making** - Expected value calculations for all actions
- **Multi-Turn Lookahead** - Plans energy attachment 2-3 turns ahead
- **Adaptive Aggression** - Shifts between aggressive and defensive based on game state
- **Meta Adaptation** - Counters popular deck archetypes (Dragapult, Control, Abomasnow)

<!-- notebook cell 2 -->

## Stage 1 - Generate Optimized `deck.csv` (Phase 1)

### Deck Philosophy:
- **Consistency:** 4× key cards, abundant search (Secret Box, Korrina, Ultra Ball, Nest Ball)
- **Speed:** Rare Candy for turn-2 Mega Lucario ex, Lunatone/Solrock energy acceleration
- **Disruption:** Iono, Cyrus, Sabrina, Boss's Orders to control opponent's board
- **Recovery:** Super Rod, Pal Pad to recover from setbacks

### Card Breakdown:
- **Pokémon (13):** 4 Riolu, 3 Mega Lucario ex, 2 Lunatone, 2 Solrock, 1 Hariyama, 1 Fezandipiti ex
- **Trainers (34):** 4 Secret Box, 4 Professor's Research, 4 Iono, 3 Korrina, 3 Ultra Ball, 3 Nest Ball, 3 Rare Candy, 2 Cyrus, 2 Sabrina, 2 Boss's Orders, 2 Escape Rope, 1 Counter Catcher, 1 Pal Pad, 1 Super Rod
- **Energy (13):** 10 Fighting Energy, 3 Double Turbo Energy

<!-- notebook cell 4 -->

## Stage 2 - Phase 3 Advanced Agent (`main.py`)

### Architecture Overview:
```
PTCGAgent (Main Entry Point)
├── OpponentModel (Phase 3)
│   ├── Archetype Recognition
│   ├── Confidence Scoring
│   └── Strategy Adjustments
├── StateEvaluator (Phase 2)
│   ├── Weighted Heuristic Scoring
│   ├── Type Effectiveness
│   └── Damage Estimation
├── DecisionEngine (Phase 2 + 3)
│   ├── Attack Selection
│   ├── Retreat Logic
│   ├── Trainer Timing
│   ├── Energy Attachment
│   └── Matchup Adaptation
└── Planner (Phase 3)
    ├── Multi-Turn Energy Planning
    ├── Win Probability Estimation
    └── Setup vs KO Decision
```

### Phase 3 Key Innovations:

**1. Opponent Deck Archetype Recognition**
- Tracks all cards played by opponent
- Matches against signature cards for each archetype:
  - `lucario`: Riolu, Mega Lucario, Lunatone, Solrock
  - `dragapult`: Dreepy, Drakloak, Dragapult
  - `abomasnow`: Abomasnow, Snover, Mega Abomasnow
  - `control`: Iono, Judge, Crushing Hammer
  - `mew`: Mew, Mewtwo, Genesect
  - `gardevoir`: Gardevoir, Ralts, Kirlia
- Calculates confidence score for identification

**2. Matchup-Specific Strategy Adjustments**
| Matchup | Strategy | Key Adjustments |
|---------|----------|----------------|
| vs Dragapult | Protect Bench | Minimize bench size, rush setup, protect with Manaphy |
| vs Lucario | Race Setup | Disrupt energy, prioritize speed, use Cyrus |
| vs Abomasnow | Type Advantage | Leverage Fighting > Ice, focus on high damage |
| vs Control | Aggressive | Win before control locks, conserve resources, small bench |
| vs Mew | Race Setup | Speed is critical, don't let them combo |
| vs Gardevoir | Disrupt Energy | Target energy attachment, aggressive pressure |

**3. Probabilistic Decision Making**
- Every action scored with weighted heuristics
- Considers: KO potential, type advantage, energy efficiency, next-turn setup
- Game phase adjustments (early/mid/late)

**4. Multi-Turn Planning**
- Energy attachment planned 2-3 turns ahead
- Win probability estimation from board state
- Dynamic aggression level based on position

**5. Adaptive Aggression**
- `win_prob > 0.7`: Aggressive (press advantage)
- `win_prob < 0.3`: Desperate (take risks)
- `0.3 < win_prob < 0.7`: Balanced (standard play)

<!-- notebook cell 6 -->

## Stage 3 - Testing & Validation

### Local Testing Strategy:
1. Test against all sample agents (Lucario, Dragapult, Abomasnow, Iono)
2. Run 100+ games per matchup for statistical significance
3. Track metrics: Win rate, setup speed, average game length
4. Use simulator logs to debug decision-making

### Submission Strategy:
- **Max 5 submissions/day** - use them wisely
- Make ONE change at a time
- Monitor leaderboard after each submission
- If score drops, revert immediately
- Keep detailed changelog

### Meta Adaptation:
- Watch leaderboard for emerging strategies
- Adapt deck/agent to counter popular approaches
- Consider rock-paper-scissors meta dynamics
- Be ready to switch deck archetypes if needed

<!-- notebook cell 8 -->

## Stege 4 - Submission Package
The competition expects a single archive containing main.py and deck.csv. We create it here.
