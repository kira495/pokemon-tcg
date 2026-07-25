# Arnabkarmakar  Ptcg Evo Opt V2

> Extracted from `arnabkarmakar__ptcg-evo-opt-v2.py`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

Evolutionary self-play optimizer (native Kaggle engine).

Fundamentally different from imitation: directly optimize the agent's evaluation
WEIGHTS by ACTUAL WIN-RATE via self-play, using TRULY-RANDOM (os.urandom-seeded)
Gaussian perturbations (hill-climb / (1+lambda)-ES). Scored by games vs the meta
decks (Alakazam, Lucario, Crustle, w_wall) so we optimize for beating the field.

Runs on the native cabt engine (fast on Kaggle, unlike Mac x86 emulation).
Exports the best weight vector for deployment in the turn-lookahead agent.
