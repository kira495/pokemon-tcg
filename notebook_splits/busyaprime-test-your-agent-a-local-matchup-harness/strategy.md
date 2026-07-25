# Test your agent before you submit: a local matchup harness

> Extracted from `busyaprime__test-your-agent-a-local-matchup-harness.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Test your agent before you submit: a local matchup harness

You get a handful of ladder submissions a day, and the leaderboard only tells you a converged rating after
many games. That is a slow loop for trying a new deck or a new decision rule. This notebook is the fast
loop: a small, dependency free harness that runs full games between any two agents on the competition's own
engine, right here on CPU, and reports win rates in seconds.

It ships with a transparent rule based baseline so the harness has something to run out of the box. The
baseline is deliberately simple and it is meant to be beaten, it is a floor to measure your ideas against,
not a top ladder agent. Everything here is honest: the numbers below are produced by the code in the
notebook, and there is no leaderboard figure anywhere because a local harness cannot produce one.

<!-- notebook cell 3 -->

## The harness

An agent is a function `agent(obs_dict) -> list[int]`. On the very first call the observation has no
selection and the agent returns its 60 card deck; after that the engine hands it a list of legal options
each turn and the agent returns the indices it picks. `play` runs one full game between two agents, routing
each decision to whichever agent is on the move, and `matchup` runs a batch with the seats alternated so a
first player advantage does not bias the number. The engine keeps one battle at a time, so games run in
sequence and `battle_finish` is called before the next one.

<!-- notebook cell 5 -->

## The baseline agent

The engine only ever offers legal options, so a rule based agent is just a way to score those options. This
one scores by option type: use free abilities, evolve, attach the turn's energy and play cards first, then
attack, and only end the turn if nothing else is worth doing. For attacks it looks up the real damage from
the card data and jumps on any attack that knocks out the defender, taking weakness into account. It never
returns an illegal index, so it always finishes a game. It is short on purpose. Fork it and make it smarter.

<!-- notebook cell 7 -->

## Run it

Below the baseline plays the competition's own sample agent, which picks legal options at random, and then
a mirror of itself. The baseline should win comfortably against random play and sit near half against its
own mirror, which is exactly what a sane harness and a sane floor look like. Swap in your own agent and
deck and you have your local test bench.

<!-- notebook cell 9 -->

## Using it on your own work

Point `matchup` at your agent and any opponent:

```python
your_agent = make_your_agent(your_deck)       # any agent(obs_dict) -> list[int]
print(matchup(your_agent, your_deck, opponent_agent, opponent_deck, n=100))
```

To measure against the strong published agents rather than random play, fork one of the public sample
kernels (the rule based Mega Lucario ex, Dragapult ex, Iono and Mega Abomasnow ex decks, and the
reinforcement learning sample), lift its `agent` function and deck, and pass them in as the opponent. Run a
few hundred games per opponent and alternate seats, as `matchup` already does, before you trust a number.

Two things the harness makes easy to see. An agent that ever returns an illegal option index throws, and
that counts as a loss, so the `errors` field being zero is the first thing to check on a new agent. And
margin of victory does not matter on the ladder, only the win, so tune for winning more games, not for
winning them faster.

If you want to know which decks are actually worth testing against right now, the companion notebook
[What actually wins on the ladder](https://www.kaggle.com/code/busyaprime/what-actually-wins-on-the-ladder)
recomputes the current deck tier list and matchup grid from the day's battle logs.
