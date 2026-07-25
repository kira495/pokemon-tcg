# Pokémon TCG AI Battle: Probabilistic Expectimax + UCB1 Search

> Extracted from `raunakdey07__pok-mon-tcg-advanced-heuristic-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle: Probabilistic Expectimax + UCB1 Search

This notebook implements an advanced heuristic agent optimized for the Pokémon Trading Card Game competitive simulation framework. Because winning requires real-time adaptation and dealing with unknown variables like opponent hands and deck orders, rule-based programming alone is insufficient. 

To solve this, our agent combines a strictly evaluated heuristic baseline (the `AdvancedPolicy`) with a lightweight Monte Carlo Tree Search (MCTS) utilizing the UCB1 algorithm for action selection.

### Competition Mechanics & Strategy
* Each day, we can submit up to 5 agents to the ladder.
* Submissions are evaluated using an estimated Skill Rating modeled by a Gaussian $N(\mu, \sigma^2)$, where $\mu$ is the estimated skill and $\sigma$ is the uncertainty. 
* To maximize our $\mu$, the agent simulates forward-looking episodes (rollouts) within a defined time budget, selecting the action path that yields the highest expected board state evaluation.

<!-- notebook cell 2 -->

## Deck Configuration

<!-- notebook cell 4 -->

## Agent Architecture & Logic

The agent script (`main.py`) operates in two primary phases:
1. **Base Policy Evaluation (`AdvancedPolicy`)**: Evaluates the immediate board state, mapping out lethal threats, prize differentials, and deck conservation (crucial against Crustle/Snorlax stall decks).
2. **Search & Rollout (`SEARCH_ALGO`)**: Takes the top `SEARCH_MAX_CANDIDATES` from the base policy and simulates them using the official simulator SDK. It balances exploration vs. exploitation using the UCB1 formula.

*Note: The UCB1 Exploration Constant and Time Budgets have been extracted to the top of the file for easy tuning.*

<!-- notebook cell 6 -->

## Package Submission

This cell automatically formats and zips our `main.py`, `deck.csv`, and the provided simulator toolkit (SDK) into the `submission.tar.gz` format required for the ladder.
