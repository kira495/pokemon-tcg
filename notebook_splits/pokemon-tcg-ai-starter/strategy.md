# Pokémon TCG AI Battle Challenge — Starter Kit Notebook

> Extracted from `pokemon-tcg-ai-starter.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle Challenge — Starter Kit Notebook
This notebook serves as the initial workspace for participating in the **Pokémon Trading Card Game AI Battle Challenge** (both Simulation and Strategy categories).

### Strategic Rationale: The Zacian ex One-Shot Economy
Based on advanced card-pool analyses and empirical game engine simulations, we have constructed a strategy centered around **Zacian ex + Maximum Belt**:
*   **The Prize Race Framework**: A Pokémon TCG game is won by taking 6 prize cards. One-shotting a 2-prize ex Pokémon requires only **3 attacks** to win, while two-shotting requires **6 attacks**. Doubling damage cuts the opponent's response window by 50%.
*   **One-Shot Coverage**: A base *Slashing Strike* of 210 damage covers 40% of Basic ex targets. Adding the *Maximum Belt* (+50 damage) raises this to **260 damage**, which one-shots **87%** of Basic ex Pokémon in the competitive pool.
*   **Net Card Investment (NCI)**: Zacian ex self-attaches energy from hand using its *Steel Armament* ability, requiring **0 external acceleration supporters** and minimal search cards. This leaves more deck space for disruption and consistency items.

---
### Notebook Structure
1. **Data Setup & Loading**: Loading the competition card data or falling back to a synthetic dataset.
2. **The Strategy Heatmap**: Visualizing the prize race and one-shot curves.
3. **HP Distribution Coverage**: Analyzing target HP values in the card pool.
4. **NCI Investment Bar**: Comparing setup overhead of different ex attackers.
5. **Monte Carlo Consistency**: Simulating 20,000 opening hands and 50,000 prize card distributions.
6. **Game Engine API Integration**: Interfacing with the `cg.game` environment.
7. **Action-Masked RL (PPO)**: Implementing deep learning training stubs with action masking.
8. **Empirical Statistics**: Visualizing 300 game-engine simulations.
9. **Submission Packager**: Generating the final `main.py` and `deck.csv` inside `submission.tar.gz`.

<!-- notebook cell 4 -->

## Section 2: The Prize Race Framework
Here, we construct the prize race heatmap. It shows how the number of attacks required to take 6 prizes changes based on your damage output and your opponent's Active HP.
Our target is basic ex Pokémon (typically having 220 HP). One-shotting them with 260 damage requires only 3 attacks, cutting down game duration and limiting the opponent's response window.

<!-- notebook cell 6 -->

## Section 3: The One-Shot Economy
This section plots the HP distribution of Basic ex Pokémon (primary competitive targets) to calculate the coverage of Zacian ex's attacks.
We plot the cumulative probability of one-shotting the competitive pool using base damage (210) vs. Maximum Belt damage (260).

<!-- notebook cell 8 -->

## Section 4: Net Card Investment (NCI)
We define **Net Card Investment (NCI)** as:
$$\text{NCI} = \text{Energy in deck} + \text{Search cards needed} + \text{Accel supporters needed}$$
This cell compares Zacian ex to other popular attackers. Zacian ex features a self-sustaining energy engine, leading to a much lower card slots footprint.

<!-- notebook cell 10 -->

## Section 5: Opening Hand Consistency & Prize Card Variance
We perform Monte Carlo simulations to verify deck reliability.
*   **Opening 7**: We simulate drawing 7 cards from the deck 20,000 times, assessing the probability of having a Zacian ex or search options (Ultra Ball, Cyrano).
*   **Prize Cards**: We simulate placing 6 cards face-down 50,000 times, tracking key card prizing and its impact on the Turn 1 attack probability.

<!-- notebook cell 13 -->

## Section 6: Game Engine API Integration & Submission Agent
Here, we implement the interface with the official competition environment `cg`.
Since the competition evaluates submissions by invoking `agent(obs_dict)`, we configure our agent to parse options and choose the optimal action. We also add a robust mock system so the agent can compile and test offline without throwing import errors.

<!-- notebook cell 15 -->

## Section 7: Action-Masked PPO RL Agent (Neural Network)
To scale up to complex decisions, we define the Action-Masked Proximal Policy Optimization (PPO) Actor-Critic model.
*   **Action Masking**: Sets output logits of illegal actions to a massive negative number (`-1e9`) before computing action probabilities. This ensures the model only makes legal moves.
*   **Shared Feature Extractor**: Extracts shared belief representations before passing them to the Actor (policy) and Critic (value approximation) heads.

<!-- notebook cell 19 -->

## Section 9: Submission File Generation
Running this cell creates:
1. `main.py`: The entry point with the `agent(obs_dict)` function.
2. `deck.csv`: The list of 60 card IDs.
3. `submission.tar.gz`: The tarball archive required for submission on the Kaggle platform.
