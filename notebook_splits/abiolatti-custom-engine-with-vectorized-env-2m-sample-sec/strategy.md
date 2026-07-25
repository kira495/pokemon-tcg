# Abiolatti  Custom Engine With Vectorized Env 2M Sample Sec

> Extracted from `abiolatti__custom-engine-with-vectorized-env-2m-sample-sec.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

I have been working on a custom implementation of the game engine in the past week (since before the release of the official engine code).

It can run the games in the same format as the original engine (and it is about 50% faster on my experiments).

It also have a compact and vectorized versions that are much faster (I can get to 2M steps/sec on my laptop)

Keep in mind
- interface for the compact and vectorized versions is WIP
- observations and actions features are still WIP
- results are almost always identical, but not 100% yet

You can find the code here: https://github.com/AmedeoBiolatti/kaggle_ptcg_engine
Feel free to contribute!

<!-- notebook cell 5 -->

### Compact direct mode
Use this when you want fixed-size numeric observations and action masks directly from the C++ engine. This avoids building the full cg observation dictionaries on every step.

<!-- notebook cell 7 -->

## Vectorized compact mode
VectorEnv runs many games per call. It returns one compact observation row and legal-action mask per game, plus the current player for each row.
