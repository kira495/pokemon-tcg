# [Beginner Guide] From Deck to First Valid Submission

> Extracted from `kazutamizuta__beginner-guide-from-deck-to-first-valid-submiss.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

## Reference notebook

This notebook is based on the official/sample Mega Lucario ex rule-based agent notebook:

- [A Sample Rule-Based Agent: Mega Lucario ex Deck](https://www.kaggle.com/code/kiyotah/a-sample-rule-based-agent-mega-lucario-ex-deck/notebook)

The core implementation is mostly unchanged.  
My main contribution in this notebook is to add beginner-friendly explanations about:

- how the deck is represented
- how `deck.csv` is created or read
- how files under `/kaggle/input` and `/kaggle/working` are used
- how `submission.tar.gz` is built
- how to submit safely from Kaggle Notebooks

<!-- notebook cell 2 -->

# [Beginner Guide] From Deck to First Valid Submission

This notebook is a beginner guide for **The Pokémon Company - PTCG AI Battle Challenge Simulation**.

The goal is not to build the strongest agent. The goal is simpler:

**Create a valid `submission.tar.gz` and understand what files are involved.**

Once your first valid submission works, you can start improving the deck, the rule-based policy, self-play evaluation, reinforcement learning, or MCTS.

<!-- notebook cell 3 -->

## What is `deck.csv`?

`deck.csv` is just a 60-line list of Card IDs.

Each line represents one card in the deck.

It is not a list of card names.

The sample agent reads `deck.csv` at the start of the game. When the simulator first asks for the deck, the agent returns this 60-card list.

<!-- notebook cell 6 -->

## Two kinds of hardcoding in the sample agent

There are two different things in the code:

1. **The actual 60-card deck**
2. **Card ID constants used by the rule-based policy**

The original sample agent already hardcodes many Card IDs for its rule-based logic, such as `Mega_Lucario_ex = 678`.

That does not mean the 60-card deck must also be hardcoded. The 60-card deck can come from `deck.csv`, or it can be written directly as a Python list.

For a first submission, hardcoding the deck list is fine. For repeated deck experiments, `deck.csv` is easier to manage.

<!-- notebook cell 8 -->



<!-- notebook cell 9 -->



<!-- notebook cell 10 -->

import sys
sys.path.insert(0, "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg")
sys.path.insert(0, "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission")
from cg import api
from kaggle_environments import make

with open("/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/deck.csv") as f:
    deck = [int(l) for l in f if l.strip()]

# 全observationを記録する
records = []
def probe_agent(obs_dict):
    obs = api.to_observation_class(obs_dict)
    sel = obs.select
    has_current = obs.current is not None
    has_select = sel is not None
    n_opt = len(sel.option) if sel else 0
    records.append((has_current, has_select, n_opt))
    if sel is None or n_opt == 0:
        return []
    return [0]

env = make("cabt", configuration={"decks": [deck, deck]})
env.run([probe_agent, probe_agent])

print("総ステップ数:", len(records))
print("current有り:", sum(1 for r in records if r[0]))
print("select有り:", sum(1 for r in records if r[1]))
print("\n最初の10ステップ (current有, select有, 選択肢数):")
for r in records[:10]:
    print(r)

# 対戦結果
print("\n各プレイヤーの状態:")
for i, agent_state in enumerate(env.state):
    print(f"Player {i}: status={agent_state['status']}, reward={agent_state.get('reward')}")

<!-- notebook cell 11 -->

## Write `main.py`

The next cell writes the agent code to `main.py`.

This is the main entry point of the submitted agent.

The code below is based on the Mega Lucario ex rule-based sample agent. It still reads `deck.csv`, so the `deck.csv` file created above will be included in the final `submission.tar.gz`.

<!-- notebook cell 14 -->



<!-- notebook cell 15 -->

## About the `cg/` folder

The `cg/` folder comes from the sample submission files.

You usually do not need to edit it.

The sample agent imports from `cg.api`, so the final archive should include the `cg/` folder together with `main.py` and `deck.csv`.

<!-- notebook cell 16 -->

## Build `submission.tar.gz`

The final submission bundle should contain the files needed by the agent.

For this notebook, we package:

```text
submission.tar.gz
├── main.py
├── deck.csv
└── cg/
```

The code below searches common Kaggle input paths for the `cg/` folder. In this competition, it is usually available under the sample submission files.

<!-- notebook cell 18 -->

## Check the archive before submitting

Before submitting, inspect the archive.

The important point is that `main.py` should be at the top level of the archive, not inside an extra folder.

<!-- notebook cell 20 -->

## Short summary

For your first valid submission, keep the workflow simple:

1. Use the hardcoded 60-card deck, or read `deck.csv` if you prefer.
2. Write `deck.csv`.
3. Write `main.py`.
4. Package `main.py`, `deck.csv`, and `cg/` into `submission.tar.gz`.
5. Check the archive contents.
6. Use **Save Version → Save & Run All** before submitting.

You do not need to understand every Kaggle Dataset detail at the beginning.

First, make a valid submission. Then improve the deck and the agent.
