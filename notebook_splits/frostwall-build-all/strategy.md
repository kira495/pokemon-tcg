# FrostWall — Master Build Notebook

> Extracted from `frostwall-build-all.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# FrostWall — Master Build Notebook
**One run rebuilds the entire submission: the deck, the agent (`main.py` + `value_net.py`), all figures, the walkthrough video, the Goofspiel benchmark, and an AI strategy brief from a recent, powerful model.**

Engine-free — runs anywhere. The LLM brief is an *offline* asset (an LLM can't be the in-game agent: no internet / ms budget in the sim sandbox); it skips cleanly with no API key.

<!-- notebook cell 2 -->

## 1 · Write the source files (full parity with the submission)

<!-- notebook cell 4 -->

## 2 · Build the deck

<!-- notebook cell 6 -->

## 3 · Generate every figure (matplotlib, no engine)

<!-- notebook cell 8 -->

## 4 · Render the walkthrough video (MP4 + GIF)

<!-- notebook cell 10 -->

## 5 · Run the neutral search benchmark (Goofspiel) — real measured numbers

<!-- notebook cell 12 -->

## 6 · AI strategy brief — a recent, powerful model (offline)
Add `ANTHROPIC_API_KEY` (Claude Opus 4.8) or `GEMINI_API_KEY` (Gemini 2.5 Pro) via **Kaggle → Add-ons → Secrets** (or an env var) to enable it; otherwise a built-in brief is used.

<!-- notebook cell 14 -->

## 7 · Package & manifest
