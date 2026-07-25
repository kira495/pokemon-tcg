# Reproducible crash (SIGSEGV) in the official PTCG game engine

> Extracted from `shlomoron__ptcg-engine-crash-repro-nb.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Reproducible crash (SIGSEGV) in the official PTCG game engine

This notebook reproduces a **segmentation fault in the competition's own game simulator**
(`sample_submission/cg`, the publicly released engine -- the same one used for evaluation,
including the **2026-07-17 "Updated game engine" build**).

It uses **only the official public Python API** (`cg.game.battle_start / battle_select /
battle_finish`) and the **sample agent's own random-selection method** -- nothing beyond what
every competitor already has.

**What it shows:** a specific **legal 60-card deck** makes the engine **SIGSEGV** during normal
play, while the *same* deck with **one card swapped out** plays hundreds of games cleanly. Each
deck is played in a **child process**, so the crash is observed as the child's exit signal
(`SIGSEGV` -> return code `-11`), rather than something that takes the notebook down.

> **How to run:** add the **`pokemon-tcg-ai-battle`** competition as a data source (the engine
> lives at `sample_submission/sample_submission/cg/`), then *Run All*.

<!-- notebook cell 2 -->

## Suspected cause (from the public card text + released engine source -- a lead for the maintainer)

* **Ninetales** (`cardId 660`) has the attack **"Supernatural Shapeshifter"**: *discard the top
  card of your deck, and if it is a Supporter, use that Supporter's effect as the effect of this
  attack.*
* **Amarys** (`cardId 1207`) is a **Supporter** whose effect is **delayed** (*"...and at the end of
  this turn, if you have 5+ cards in hand, discard your hand"*) -- an `EffectType::DelayEffect`.
* When Ninetales's attack **borrows Amarys's effect**, the `DelayEffect` resolves while the engine
  is in the **attack** branch, where it looks up the delay skill on the **attacker's** card
  (Ninetales -- which has *no* delay skill) instead of the Supporter's -> **null pointer** ->
  `EffectInstatnt()` dereferences it -> crash. (The released source even has
  `assert(delay != nullptr)` at that spot, which is compiled out of the release build.)

The two controls below (**remove Amarys**, or **remove Ninetales**) each stop the crash,
confirming it is this interaction.

<!-- notebook cell 3 -->

## 1. Load the official engine
Locate the released `cg` package in the competition input and copy it to a writable dir so we can
`import` it normally. We print each shared library's size + md5 so it's clear **which build** this is.

<!-- notebook cell 5 -->

## 2. The decks
`CRASH_DECK` is a legal 60-card deck (a Ninetales line + Amarys). Each **control** is the *same*
deck with **one card** swapped for a **Basic {R} Energy** (`cardId 2`):

| deck | change |
|---|---|
| `CRASH_DECK` | -- (the deck that crashes) |
| `NO_AMARYS` | Amarys (`1207`) x3 -> Basic {R} Energy (`2`) |
| `NO_NINETALES` | Ninetales (`660`) x2 -> Basic {R} Energy (`2`) |

<!-- notebook cell 7 -->

## 3. The player (official public API only)
A tiny worker plays `N` self-play games with a deck using **only** `cg.game.battle_start /
battle_select / battle_finish` and the **sample agent's** random selection
(`random.sample(range(len(option)), maxCount)`). It reads the engine's ordinary JSON observation
to choose moves -- **no memory inspection, no private tooling**.

We run it in a **child process** so a native `SIGSEGV` in the engine is captured as the child's
exit signal (`-11`) instead of killing this notebook. Ordinary Python errors (e.g. a rare rejected
selection) are caught, so **only a real engine crash** can terminate the child.

<!-- notebook cell 9 -->

## 4a. The crashing deck -> expect **SIGSEGV**

<!-- notebook cell 11 -->

## 4b. The controls -> expect **clean completion**

<!-- notebook cell 14 -->

## Verdict
