# Pokémon TCG AI: Public Advanced Heuristic Planning Agent 🤖

> Extracted from `nursrijan__pokemon-ai-battle-agent-mega-lucario.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI: Public Advanced Heuristic Planning Agent 🤖
 
Welcome to the **Pokémon TCG AI Battle Competition!** This notebook implements a highly competitive, rule-based **Heuristic Planning Agent** designed to play the Pokémon Trading Card Game against other AI agents.
 
### 🧠 Heuristic Planning Engine & Search Lookahead
This agent combines the validated rule-based heuristics of the best public agents with an optional determinized forward search model:
1. **LucarioPolicy**: Formulated as a robust object-oriented policy class covering bench evolution logic, low-deck protection (preventing self-deckout), and stadium counterplay.
2. **Forward Search Lookahead**: Uses the simulation engine's determinized lookahead model to search up to 40 steps ahead for the best actions, falling back to LucarioPolicy on any failure.
3. **Self-Contained Deck Profile**: Hardcodes deck configurations directly inside the agent for 100% crash-safety.

<!-- notebook cell 3 -->

---
## 2. Local Battle Simulation ⚔
Setup simulation locally using the competition library.

<!-- notebook cell 5 -->

---
## 3. Submission Packaging 📦
Packaging code for submission.
