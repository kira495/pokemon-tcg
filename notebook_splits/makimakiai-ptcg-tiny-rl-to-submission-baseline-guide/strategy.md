# Pokemon TCG AI Battle: beginner RL-to-submission baseline

> Extracted from `makimakiai__ptcg-tiny-rl-to-submission-baseline-guide.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokemon TCG AI Battle: beginner RL-to-submission baseline

This notebook is a public, end-to-end baseline for the Pokemon TCG AI Battle competition.

If you are new to this competition, the important idea is:

- your submission is not a CSV,
- your submission is an **agent**,
- the agent receives a game state and returns which legal option indexes it wants to choose,
- at the beginning of a game the agent returns its 60-card deck,
- Kaggle expects these files inside `submission.tar.gz`.

It intentionally keeps the learning loop small:

1. start from the official sample submission deck,
2. learn a compact policy-weight table by reward-driven self-play/search,
3. write a Kaggle-agent compatible `main.py`,
4. write `deck.csv`,
5. package `submission.tar.gz`.

This is not intended to beat the leaderboard. It is a clear baseline showing how to connect
training feedback to a submission artifact.

<!-- notebook cell 2 -->

## What you will learn

This notebook is meant to be read before it is optimized. By the end, you should understand:

- how a Pokemon TCG agent decides among `obs.select.option`,
- how to turn legal options into simple numeric features,
- how a tiny reinforcement-learning style loop can improve policy weights,
- how to write the learned policy back into `main.py`,
- how to package a valid `submission.tar.gz`.

The learning method here is intentionally simple. It is closer to **evolutionary policy search**
than deep RL:

1. make several slightly different policies,
2. play games,
3. score each policy by wins and losses,
4. keep the best one,
5. repeat.

This is still useful as a first RL baseline because the policy changes are selected by reward.

<!-- notebook cell 3 -->

## Settings

Keep these small for a fast public notebook run. Increase them after you confirm the notebook
creates a valid submission archive.

Beginner tips:

- `GENERATIONS`: how many rounds of search to run.
- `POPULATION`: how many policy variants to try per generation.
- `GAMES_PER_CANDIDATE`: how many games each policy plays before scoring.
- `FINAL_EVAL_GAMES`: how many games to run after training for a final battle check.
- `MUTATION_SCALE`: how strongly we change the weights.
- `MAX_STEPS_PER_GAME`: safety cap so a long game does not run forever.

For a first run, leave these values alone. After the notebook works, increase
`GENERATIONS` and `GAMES_PER_CANDIDATE`.

<!-- notebook cell 5 -->

## Import the competition runtime

Kaggle submissions must include the `cg` runtime folder in `submission.tar.gz`. During notebook
training we import the same runtime from the competition input or from a public `cg-lib` dataset
when available.

The `cg` package contains the game API:

- `to_observation_class`: converts the raw dictionary into easier Python objects,
- `battle_start`, `battle_select`, `battle_finish`: lets us simulate local games,
- enums such as `OptionType`, `AreaType`, and `CardType`.

In a Kaggle submission, `cg/` must be bundled into the tar file because the agent runs in a
separate simulation environment.

<!-- notebook cell 7 -->

## Deck

For a public baseline, use the official sample submission deck. This avoids private artifacts and
keeps the notebook easy to fork. You can replace this list with your own valid 60-card deck.

A valid `deck.csv` has exactly 60 lines. Each line is a card ID. The agent returns this list when
`obs.select is None`, which means the game is asking for the deck before the first turn.

<!-- notebook cell 9 -->

## Compact policy representation

The learned policy is deliberately simple: score each legal option with a small feature-weight
table, then return the option indexes sorted by score. The RL loop mutates the weight table and
keeps policies that win more games.

For example:

- if the option is `ATTACK`, add the `attack` weight,
- if the option is `ATTACH`, add the `attach` weight,
- if the option chooses a Pokemon card, add a Pokemon-related weight,
- if the option targets the opponent, add `damage_target`.

The agent does not need to know every card effect to be a baseline. It only needs to rank legal
options consistently. Later, you can add card-specific rules here.

<!-- notebook cell 11 -->

## Reward loop

This is a tiny evolutionary policy-search loop. Each generation mutates the current best policy,
plays games, and keeps the highest-reward weights.

Reward is `win - loss`, with draws at `0`. This is the simplest possible RL signal.

Why this counts as a reinforcement-learning baseline:

- the policy takes actions in an environment,
- the environment returns game outcomes,
- the policy parameters are updated based on reward.

Why this is still a beginner baseline:

- there is no neural network,
- there is no backpropagation,
- it uses only a small number of games,
- the opponent is a simple baseline policy.

This makes the notebook easy to understand and quick to run.

<!-- notebook cell 13 -->

## Visualize learning

A beginner-friendly RL notebook should not only print numbers. A graph makes it easier to see
whether the search is improving or just bouncing around randomly.

This plot shows two lines:

- **best reward per generation**: the strongest candidate in each generation,
- **mean reward per generation**: the average candidate quality.

With very few games, the curve will be noisy. That is normal. Increase `GAMES_PER_CANDIDATE`
when you want a more reliable signal.

<!-- notebook cell 15 -->

## Final battle check

After training, run a separate battle check with the learned policy against the original baseline
policy. This is still a small evaluation, but it proves the learned weights can actually drive an
agent through complete battles after the training loop.

The notebook saves the result as `final_battle_evaluation.json`.

<!-- notebook cell 17 -->

## Write the submission agent

The final `main.py` is self-contained. It embeds the learned weights and reads `deck.csv`.

This is the key bridge from training to submission:

- training produces `best_weights`,
- we paste those weights into `LEARNED_WEIGHTS`,
- the submitted `agent(obs_dict)` uses the same scoring logic,
- the submitted file does not need to rerun training.

This keeps the submission fast and deterministic enough for the competition simulator.

<!-- notebook cell 19 -->

## Write `deck.csv`

Kaggle reads `deck.csv` from the same folder as `main.py` during simulation. The order is simply
one card ID per line.

<!-- notebook cell 21 -->

## Package `submission.tar.gz`

Kaggle agents need three top-level entries:

- `main.py`
- `deck.csv`
- `cg/`

Common beginner mistake: putting files inside an extra folder such as
`my_submission/main.py`. The top level of the tar must contain `main.py` directly.

<!-- notebook cell 23 -->

## Next steps

This notebook gives you a valid RL-to-submission baseline. To improve it:

- use a stronger fixed deck,
- evaluate against public sample agents instead of only self-play,
- add matchup-specific reward floors,
- increase `GENERATIONS`, `POPULATION`, and `GAMES_PER_CANDIDATE`,
- inspect losing games before trusting a higher reward.

For competition submissions, download `submission.tar.gz` from the notebook output and submit it
from the competition page.

Suggested beginner experiments:

1. Increase `GENERATIONS` from `4` to `10`.
2. Increase `GAMES_PER_CANDIDATE` from `4` to `20`.
3. Add one new feature to `option_score`, such as a bonus for evolving the active Pokemon.
4. Replace the sample deck with a stronger public deck.
5. Save and compare the training histories.

When a change looks better, inspect actual games. A policy can win a few games by luck, especially
when `GAMES_PER_CANDIDATE` is small.
