# [日本語/EN] Submission Sanity Checker(提出前0点事故チェック)

> Extracted from `godhand__en-submission-sanity-checker-0.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# [日本語/EN] Submission Sanity Checker(提出前0点事故チェック)

> Japanese: Version 1 / English: Version 2
>
> 日本語で読みたい方は Kaggle の Version から Version 1 を開いてください。


You cook a deck for 3 hours, pack the tarball, hit submit, refresh the leaderboard:

```text
score: 0
```

then u run it locally and it works. classic.

The cause is usually boring: `main.py` is one folder too deep, the deck has 59 cards, or `__file__` disappears during Kaggle's load step. Ugly way to lose. ask me how i know.

So here is a small pre-submit doctor.

| Check | catches |
|---|---|
| 1. deck legality | 59 cards, fake ids, no Basic, ACE SPEC oops |
| 2. tarball layout | buried `main.py`, missing `deck.csv`, missing `cg/` |
| 3. full-game smoke | crashes and illegal moves during a game |
| 4. `__file__` trap | works local, dies on Kaggle import |

Run em before u burn a submit. green means ur bot actually gets to play pokemon before embarrassing itself.

<!-- notebook cell 3 -->

## How to use

Run top to bottom. If a check goes red, fix that first. Then rerun.

<!-- notebook cell 4 -->

## 1. Check deck legality

Deck first. no vibes. no "should be fine". ask the engine before the leaderboard does.

<!-- notebook cell 7 -->

## 2. Check tarball layout

This one gets everybody once. u tar up ur stuff, `main.py` ends up inside a folder, Kaggle checks the top level, finds air, and the match is cooked before the coin flip.

Look inside the box.

<!-- notebook cell 10 -->

## 3. Check full-game survival

It loads. cute. now make it finish a few games.

Every throw becomes free damage to ur score, so count crashes and illegal moves before Kaggle does.

<!-- notebook cell 13 -->

## 4. Check the `__file__` trap

This one is rude. ur agent reads its deck file with `os.path.dirname(__file__)`. works flawless on ur machine. Kaggle loads u with `exec()`, `__file__` goes missing, import explodes, leaderboard says 0.

ngl this one cost me a whole evening.

<!-- notebook cell 15 -->

yeah. one deck path line just deleted ur run. heres the boring fix.

<!-- notebook cell 17 -->

and wrap ur real agent so one weird turn doesnt nuke the whole game.

<!-- notebook cell 19 -->

thats it. run all 4, get all green, then submit.

folder names dont deserve leaderboard points. make pokemon decisions take the blame. gl bro.

<!-- notebook cell 20 -->
