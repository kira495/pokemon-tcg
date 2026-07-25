# [Beginner Guide] From Deck to First Valid Submission

> Extracted from `ryona0123__beginner-guide-from-deck-list-to-first-valid-sub.ipynb`. Notebook outputs and executable code are excluded.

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

## Deck image

The original sample notebook shows the Mega Lucario ex deck visually. We keep that here because it is easier to understand the deck before looking at Card IDs.

![Deck](https://ptcgvis.heroz.jp/img/pnlksjwueblpgmez/hbpnvivyrpqpnbc.png)

<!-- notebook cell 4 -->

## What this notebook explains

This competition is a **simulation competition**.

In many Kaggle competitions, you read `train.csv` and `test.csv` from `/kaggle/input`, train a model, and submit `submission.csv`.

This competition is different. We submit an **agent bundle**. In this notebook, `/kaggle/input` is mostly used as a source of files needed to build that bundle, such as sample submission files, card data, and optionally a `deck.csv`.

The final output is:

```text
submission.tar.gz
```

For this notebook, the important idea is:

```text
Read existing files from /kaggle/input
Create submission files under /kaggle/working
Submit submission.tar.gz
```

<!-- notebook cell 5 -->

## The Kaggle Notebook screen

The right sidebar is important.

It shows:

- **Input**: files available from `/kaggle/input`
- **Output**: files generated under `/kaggle/working`
- **Submit to competition**: a shortcut for submitting from the editor

![picture_1.png](attachment:fce95336-a3d0-412e-a32e-bd7309b0bc59.png)

In the screenshot, `submission.tar.gz` appears in the Output section. That is the file we want to submit.

<!-- notebook cell 6 -->

## Deck setup: easiest option first

For the first submission, the easiest option is to hardcode the 60 Card IDs in the notebook and write them to `deck.csv`.

This avoids extra setup around Kaggle Datasets.

You can also read an existing deck file from:

```text
/kaggle/input/datasets/kiyotah/mega-lucario-ex-deck/deck.csv
```

Both approaches are valid. This notebook defaults to the hardcoded deck because it is easier for a first valid submission.

Later, when you test many decks, keeping decks as separate `deck.csv` files becomes more convenient.

<!-- notebook cell 8 -->

## What is `deck.csv`?

`deck.csv` is just a 60-line list of Card IDs.

Each line represents one card in the deck.

It is not a list of card names.

The sample agent reads `deck.csv` at the start of the game. When the simulator first asks for the deck, the agent returns this 60-card list.

<!-- notebook cell 10 -->

## Two kinds of hardcoding in the sample agent

There are two different things in the code:

1. **The actual 60-card deck**
2. **Card ID constants used by the rule-based policy**

The original sample agent already hardcodes many Card IDs for its rule-based logic, such as `Mega_Lucario_ex = 678`.

That does not mean the 60-card deck must also be hardcoded. The 60-card deck can come from `deck.csv`, or it can be written directly as a Python list.

For a first submission, hardcoding the deck list is fine. For repeated deck experiments, `deck.csv` is easier to manage.

<!-- notebook cell 11 -->

## Write `main.py`

The next cell writes the agent code to `main.py`.

This is the main entry point of the submitted agent.

The code below is based on the Mega Lucario ex rule-based sample agent. It still reads `deck.csv`, so the `deck.csv` file created above will be included in the final `submission.tar.gz`.

<!-- notebook cell 13 -->

## About the `cg/` folder

The `cg/` folder comes from the sample submission files.

You usually do not need to edit it.

The sample agent imports from `cg.api`, so the final archive should include the `cg/` folder together with `main.py` and `deck.csv`.

<!-- notebook cell 14 -->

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

<!-- notebook cell 16 -->

## Check the archive before submitting

Before submitting, inspect the archive.

The important point is that `main.py` should be at the top level of the archive, not inside an extra folder.

<!-- notebook cell 18 -->

## Submission method 1: Direct Submit button

You can submit directly from the Notebook editor.

![picture_2.png](attachment:ac676c12-1f5e-4628-8ce9-ac4c4099ca8e.png)

This is the quickest way to submit.

However, this is a real competition submission.  
The UI shows the daily submission count, such as `0 / 5 used`.

When you click **Submit**, Kaggle opens a confirmation dialog.

![picture_3.png](attachment:3f2a2098-ab7c-46a9-9006-5d741023d191.png)

This dialog says that submitting will save a new version.

This method is convenient after your notebook is already stable.  
For your first attempt, I recommend using Method 2 below so that you can first confirm that the notebook runs successfully and that `submission.tar.gz` is created.

<!-- notebook cell 19 -->

## Submission method 2: Save Version → check Output → Submit

For beginners, I recommend this workflow.

This method has one extra step, but it is easier to debug because you first run the whole notebook and check the output before submitting.

### Step 1: Click Save Version

Click **Save Version** in the top-right corner of the Notebook editor.

![picture_4.png](attachment:8757dd86-4120-4b4e-869b-9de8a412b4d7.png)

Choose **Save & Run All (Commit)**.

This runs the notebook from top to bottom in a fresh session and saves the output.

---

### Step 2: Wait until the version finishes

After the run finishes, open the version history from the top-right area.

![picture_5.png](attachment:3a07b016-646b-4d67-ad75-12984fd1e5f3.png)

You should see a saved version such as **Version 1**.

---

### Step 3: Open the completed version

Open the saved version in Viewer.

![picture_6.png](attachment:b9c0177a-bb2c-4d00-a7c5-23c17931b562.png)

You can also see options such as **View logs** and **Submit to Competition** from the version menu.

If the notebook failed, check **View logs** first instead of submitting.

---

### Step 4: Check the Output tab

In the Viewer, open the **Output** tab.

Confirm that `submission.tar.gz` was created.

![picture_7.png](attachment:174fcf9e-840d-485f-8772-384ef5023c78.png)

Then click **Submit to Competition** next to `submission.tar.gz`.

This is the safer workflow for beginners:

1. Save Version
2. Save & Run All
3. Wait for the version to finish
4. Open the Viewer
5. Check the Output tab
6. Confirm that `submission.tar.gz` exists
7. Submit the generated archive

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

<!-- notebook cell 21 -->

import shutil
from IPython.display import FileLink, display

src = "/kaggle/input/notebooks/kiyotah/a-sample-rule-based-agent-mega-lucario-ex-deck/submission.tar.gz"
dst = "/kaggle/working/submission.tar.gz"

shutil.copyfile(src, dst)
display(FileLink(dst))
