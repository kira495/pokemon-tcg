# Pokémon TCG AI: Hybrid Heuristic & Search Planning Agent 🤖

> Extracted from `nursrijan__pok-mon-tcg-advanced-heuristic-planning-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI: Hybrid Heuristic & Search Planning Agent 🤖
 
Welcome to the **Pokémon TCG AI Battle Competition!** This notebook implements a highly competitive **Hybrid Agent** combining a meta-tuned rule-based policy with **Simulator-Backed Lookahead Search** designed to play the Pokémon Trading Card Game against other AI agents.
 
### 🧠 Hybrid Architecture
1. **LucarioPolicy Engine**: Formulated as a robust object-oriented policy class covering bench evolution logic, low-deck protection (preventing self-deckout), and stadium counterplay.
2. **Simulator Lookahead Search**: Leverages the 600s per-game budget to perform multi-step forward rollouts (`search_begin`, `search_step`) across candidate options, scored by `_eval_state()`.
3. **Meta Matchup Tech**: Features targeted heuristics for handling **Crustle Wall** immune setups and **Water Deck** (Abomasnow/Kyogre) counters.
4. **Crash-Safe Wrapper**: Integrates a try-except fallback guard returning legal moves on any runtime anomaly.

<!-- notebook cell 3 -->

---
## 2. Local Battle Simulation ⚔
Setup simulation locally using the competition library.

<!-- notebook cell 5 -->

---
## 3. Submission Packaging 📦
Packaging code for submission.
