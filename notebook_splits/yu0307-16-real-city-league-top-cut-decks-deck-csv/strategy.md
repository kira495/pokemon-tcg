# 16 Real City League Top-Cut Decks → ready-to-use `deck.csv` for Pokémon TCG AI Battle

> Extracted from `yu0307__16-real-city-league-top-cut-decks-deck-csv.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 16 Real City League Top-Cut Decks → ready-to-use `deck.csv` for Pokémon TCG AI Battle
## [Dataset](https://www.kaggle.com/datasets/yu0307/deck-csv)

**TL;DR:** This is a dataset of **16 real Japanese deck archetypes** that finished **1st or 2nd place at official
City League events** during roughly the same Standard regulation period this competition's card pool covers,
already converted into this competition's own card-id numbering (`data/competition/JP_Card_Data.csv`). Every
file is exactly 60 lines (one card id per line) -- the exact format `deck.csv` already uses, so you can drop any
of them straight into `submission/agents/<name>/deck.csv` with zero conversion. Each file is named after its
representative Pokémon in English (e.g. `Grafaiai_deck.csv`); the Japanese archetype name is in the
name-mapping table below.

This notebook resolves every deck's card ids back to readable card names so you can actually see what's in each
one, checks that they're all legal, and adds a short composition/staple-card/type summary across the set. If
it's useful, an upvote is appreciated 🙏

<!-- notebook cell 2 -->

## What this is (and isn't)

- **What it is**: 16 archetype decklists, each file named after its representative Pokémon in English (e.g.
  `Grafaiai_deck.csv`, `MegaLucario_deck.csv`), compiled from publicly reported City League results. Two
  archetypes are community nicknames rather than a single Pokémon (`FestivalLead`, `TerastalBox`) -- kept as-is
  since that's how they're actually referred to. The Japanese archetype name for each file is in the
  name-mapping table below (filenames themselves are English-only, since Kaggle's dataset upload strips
  non-ASCII characters from filenames).
- **What it isn't**: there's no per-event metadata (tournament name/date/exact placement) attached -- only the
  archetype label survives. Treat these as "what a strong, real build of this archetype looks like," not a
  specific traceable result.
- **Not official data**: this is a community compilation, not data published by The Pokémon Company / Creatures
  / GAME FREAK. No card artwork or card text is included -- each file is just a list of this competition's own
  numeric card ids (`カード ID` from `JP_Card_Data.csv`), the same ids the competition's own engine consumes.
- **No internet needed.** Unlike a deck-code importer, this is a static, offline dataset -- everything below
  runs from the attached data alone.

<!-- notebook cell 3 -->

## Setup

Add **two** data sources to this notebook (Add Data):
1. The dataset containing these 16 `*_deck.csv` files.
2. The `pokemon-tcg-ai-battle` competition (for `JP_Card_Data.csv`, used only to resolve each card id to a name/kind/type for the analysis below).

<!-- notebook cell 6 -->

## Archetype name mapping (English filename ↔ Japanese name)

<!-- notebook cell 8 -->

## Sanity check: are these actually legal 60-card decks?

The competition's battle engine enforces: exactly 60 cards, ≤4 copies of any one named card (except Basic
Energy), ≤1 ACE SPEC card, and at least 1 Basic Pokémon. Worth checking before you trust any of these as a
drop-in deck:

<!-- notebook cell 10 -->

All **16/16** decks pass every check -- every file here is a legal, complete 60-card deck for this competition's card pool.

<!-- notebook cell 11 -->

## Deck contents (the actual point of this dataset)

Raw card ids aren't readable on their own, so here's every deck resolved back to card names, grouped by card
type and sorted by count. Pick whichever archetype matches the playstyle you want to test against, or copy
straight from here.

<!-- notebook cell 13 -->

### Arboliva (オリーヴァ)

<!-- notebook cell 15 -->

### ClefairyOgerpon (ピッピオーガポン)

<!-- notebook cell 17 -->

### DragapultBlaziken (ドラパバシャーモ)

<!-- notebook cell 19 -->

### Dragapult (ドラパルト)

<!-- notebook cell 21 -->

### FestivalLead (おまつり)

<!-- notebook cell 23 -->

### Garchomp (ガブリアス)

<!-- notebook cell 25 -->

### Grafaiai (オーロンゲ)

<!-- notebook cell 27 -->

### Honchkrow (ドンカラス)

<!-- notebook cell 29 -->

### MegaLucario (メガルカリオ)

<!-- notebook cell 31 -->

### MegaSharpedo (メガサメハダー)

<!-- notebook cell 33 -->

### MegaStarmie (メガスターミー)

<!-- notebook cell 35 -->

### MegaVenusaur (メガフシギバナ)

<!-- notebook cell 37 -->

### RagingBolt (タケルライコ)

<!-- notebook cell 39 -->

### Slowking (ヤドキング)

<!-- notebook cell 41 -->

### TerastalBox (宝石バレッド)

<!-- notebook cell 43 -->

### Zoroark (ゾロアーク)

<!-- notebook cell 45 -->

## Card-type composition

How each archetype splits its 60 slots across Pokémon (by evolution stage), Trainer cards, and Energy:

<!-- notebook cell 48 -->

## Staples of the format

Which non-Pokémon cards show up across *most* of these 16 winning decks? These are the closest thing to
"auto-includes" in this slice of the meta -- cards worth knowing well regardless of which archetype you're
building around (or facing).

<!-- notebook cell 50 -->

`夜のタンカ` (Night Stretcher) appears in literally all 16 decks, and `ボスの指令` (Boss's Orders),
`リーリエの決心` (Lillie's Determination), and `ポケパッド` (Poké Pad) are in the large majority. If your own deck
is missing several of these, that alone is worth a second look.

<!-- notebook cell 51 -->

## Pokémon type distribution

Across all Pokémon cards in the 16 decks combined:

<!-- notebook cell 53 -->

## Using this dataset

- **Drop-in deck**: copy any `<archetype>_deck.csv` to `submission/agents/<your_idea>/deck.csv` (rename to
  exactly `deck.csv`) to start from a real, legal, competitive build instead of hand-picking 60 cards.
- **Evaluation opponents**: if you're developing an agent, pointing it at one of these decks (rather than only a
  toy/random deck) while testing is a more realistic stress test of your search/policy logic, since these decks
  are built around real synergies and sequencing requirements.
- **Meta awareness for your own deck**: use the staple-card and type-distribution breakdown above as a sanity
  check when building your own 60.

---
If this dataset/notebook saved you some deck-building time, please consider upvoting -- it helps other
competitors find it too. Good luck with your agent! 🎮
