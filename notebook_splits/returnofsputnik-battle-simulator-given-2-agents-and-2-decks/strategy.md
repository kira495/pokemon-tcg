# Important: In your agent.py, you need to add this to the top of the file:

> Extracted from `returnofsputnik__battle-simulator-given-2-agents-and-2-decks.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Important: In your agent.py, you need to add this to the top of the file:

```
import sys, glob
sys.path.append(glob.glob('/kaggle/input/**/cg-lib', recursive=True)[0])
```

<!-- notebook cell 3 -->

# Deck 1:

<!-- notebook cell 5 -->

# Deck 2:

<!-- notebook cell 7 -->

# It's time to d d d d d duel

<!-- notebook cell 9 -->

## You can study erroneous game logs by using the --debug flag or looking into cabt_traces. For example:

```
python battle_simulator.py \
  --agent-a deck1.py \
  --agent-b deck2.py \
  --deck-a /kaggle/input/datasets/kiyotah/dragapult-ex-deck/deck.csv \
  --deck-b /kaggle/input/datasets/kiyotah/mega-lucario-ex-deck/deck.csv \
  --matches 1 \
  --alternate-seats \
  --debug \
  --abort-on-exception \
  --trace-dir cabt_debug_one
```
