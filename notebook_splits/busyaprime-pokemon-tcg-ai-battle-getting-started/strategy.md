# Pokemon TCG AI Battle: reading the cards before you build the bot

> Extracted from `busyaprime__pokemon-tcg-ai-battle-getting-started.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokemon TCG AI Battle: reading the cards before you build the bot

This competition is not a tabular prediction task. You write an **agent** that
plays the Pokemon Trading Card Game inside a shipped game engine, and your bot
is scored by winning battles against other bots. Two kinds of material come with
it, and this notebook treats each on its own terms:

1. **Card data** - `EN_Card_Data.csv` and a parallel `JP_Card_Data.csv`: the
   1,267 distinct cards your decks are built from, with stage, type, HP, attack
   costs, damage and effect text. This is fully explorable, so the runnable part
   of the notebook is an honest EDA of it.
2. **A game engine** - the `cg/` package (`game.py`, `sim.py`, `api.py`) wrapping
   a compiled simulator (`cg.dll` / `libcg.so` / `libcg.dylib`). Your agent
   receives an `Observation`, returns a list of option indices, and the engine
   advances the match. The engine is a native binary, so we **describe** its API
   from the source rather than running it in this kernel.

The plan:

1. Find and load the card CSVs, degrading gracefully if a file is missing.
2. Decode the energy-symbol notation (`{R}`, `{W}`, the colorless dot).
3. Card mix: stage, supertype, and the long tail of trainers and energy.
4. Pokemon by type, and the honest data quirk where one type leaked in Japanese.
5. HP by evolution stage; attack cost vs damage (the engine's core trade-off).
6. The engine API: how a battle starts, what an `Observation` contains, and what
   a turn looks like - then the smallest agent that is legal to submit.

<!-- notebook cell 3 -->

## 1. What the card files hold

Each CSV is one **row per attack**, not one row per card, so the row count
overstates the number of cards. A Pokemon with two attacks appears twice with
its name, HP and type repeated and a different `Move Name` / `Cost` / `Damage`
on each line. We key on `Card ID` to recover the true card count, and we keep
the EN file as the working copy (the JP file is the same 17 columns in
Japanese, useful only if you want localized names).

<!-- notebook cell 5 -->

The file carries **2,022 attack-level rows for 1,267 distinct cards**. Most
cards (**544**) have a single line; **691** have two (a typical Pokemon with two
attacks, or an attack plus an ability) and **32** have three. Every card-level
count below is taken after collapsing to one row per `Card ID`, so a Pokemon
with three attacks is counted once, not three times.

<!-- notebook cell 6 -->

## 2. The energy-symbol notation

Costs and types are written with brace tokens, one per energy unit, and a dot
for colorless. `{R}` is a single Fire energy; `{R}{R}` is two Fire; the dot is
one colorless energy that any type can pay. So `Cost = {R}{R}` followed by a dot
means "two Fire plus one of anything". Decoding this is the prerequisite for
every chart that follows, and it is exactly the mapping the engine uses in its
`EnergyType` enum.

<!-- notebook cell 8 -->

The dot (colorless) is the workhorse of the cost system: it appears far more
often than any single typed symbol, because most attacks ask for one or two
energies of the Pokemon's own type plus some flexible colorless. Reading a cost
as "typed requirement + colorless filler" is the right mental model, and it is
why colorless-hungry decks lean on energy-acceleration cards.

<!-- notebook cell 9 -->

## 3. The card mix: a few Pokemon stages and a long trainer tail

The first structural question for deck-building is supertype balance. We group
the per-card rows by the stage/supertype column. The Pokemon split into Basic,
Stage 1 and Stage 2 (the evolution chain), and everything else - Items,
Supporters, Stadiums, Tools and the two energy kinds - is the support shell that
makes a deck function.

<!-- notebook cell 11 -->

The pool is Pokemon-heavy but the support tail matters out of proportion to
its size. There are **595 Basic**, **345 Stage 1** and **116 Stage 2** Pokemon -
the evolution chain narrows sharply, because every Stage 2 needs its Stage 1 and
Basic to exist first. The non-Pokemon shell is **211 cards (about 17% of the
pool)**: **77 Items**, **61 Supporters**, **27 Tools**, **26 Stadiums**, plus
**8 Basic** and **12 Special Energy**. A 60-card deck is mostly Pokemon and
energy with a carefully chosen handful of trainers, and the sample `deck.csv`
shipped with the engine reflects that - it is dominated by repeated energy IDs.

<!-- notebook cell 12 -->

## 4. Pokemon by type - and an honest data quirk

Energy type is the axis decks are built around (it drives weakness, resistance
and which energy you run). Counting Pokemon by type surfaces a real wrinkle in
this dataset worth flagging up front: one type, **Dragon**, was left in its
Japanese glyph (`竜`) in the English file rather than translated to a brace
token. We map it explicitly rather than silently dropping it, because Dragon
Pokemon (Koraidon, Miraidon, Raging Bolt) are competitively relevant.

<!-- notebook cell 14 -->

**Grass (157)**, **Psychic (138)** and **Water (137)** are the deepest type
pools; **Dragon (35)** is the shallowest, and **104** Pokemon are typed Colorless
(in this game Colorless is a real Pokemon type, not only a cost symbol). Once
Tools are excluded, **all 1,056 Pokemon carry a parsed type** - there are no
type-blank Pokemon left, which is a useful sanity check on the mapping. The
Dragon-in-Japanese quirk is the kind of thing that quietly breaks a naive
`value_counts()`: if you do not map `竜`, those 35 cards vanish from your type
tally. Worth a defensive check when you build deck logic on top of this file.

<!-- notebook cell 15 -->

## 5. HP rises with evolution; damage rises with energy

Two relationships drive every battle decision. First, **HP grows along the
evolution chain** - a Stage 2 is a bigger body than the Basic it came from.
Second, and more important for the agent, **attack damage scales with energy
cost**: bigger attacks demand more energy, and energy is the scarce resource
(you may attach one per turn by default). That trade-off is the engine's central
tension, so we measure it directly.

<!-- notebook cell 17 -->

Both relationships are clean and steep. **Median HP climbs 70 -> 120 -> 170**
from Basic to Stage 2, so committing to a Stage 2 line buys a much sturdier
attacker at the cost of two evolution steps. On the attack side, **median damage
rises 20 -> 50 -> 100 -> 150 -> 235** as energy cost goes from one to five units,
a **0.66 correlation** across 1,283 attacks. That is the economic spine of the
game: damage is paid for in energy, and since you normally attach one energy per
turn, a five-energy attack is a multi-turn investment your agent has to set up
and protect. A good bot reasons about that tempo, not just raw damage numbers.

<!-- notebook cell 18 -->

## 6. The game engine: what your agent actually talks to

Now the part you cannot run in a plain notebook. The `cg/` package wraps a
compiled simulator (`cg.dll` on Windows, `libcg.so` / `libcg.dylib` elsewhere)
through `ctypes`. Importing it loads the native library and calls
`GameInitialize()`, so it only works in the competition's submission
environment, not here. We read the contract straight from the source files so
you know the shape of what you are building against.

**The files** (all under `cg/`, plus `main.py` at the submission root):

- `sim.py` - picks the right shared library for the OS, declares the C function
  signatures, and holds the `Battle` singleton (`battle_ptr`, last `obs`).
- `game.py` - the thin Python surface: `battle_start(deck0, deck1)`,
  `battle_select(select_list)`, `battle_finish()`, plus `_get_battle_data()`.
- `api.py` - the data contract: the `Observation` / `State` / `PlayerState` /
  `Pokemon` dataclasses, the `Option` and `SelectData` your agent reads, and the
  `EnergyType` / `AreaType` / `OptionType` / `SelectContext` enums. It also
  exposes a search/look-ahead API (`search_begin` / `search_step`) backed by an
  internal agent pointer.
- `main.py` - the entry point you edit: an `agent(obs_dict)` function that
  returns a list of integer option indices.

**Starting a battle** (`game.battle_start`): you pass two 60-card decks as lists
of `Card ID` integers - the same IDs you explored above. It validates the length
(exactly 60 each), hands the concatenated array to the native `BattleStart`, and
returns the first `Observation` as a dict. The sample `deck.csv` is just 60 IDs,
one per line, which `main.py` reads at deck-selection time.

<!-- notebook cell 20 -->

**Reading an `Observation`.** Every time the engine needs a decision it hands
your agent a dict that deserializes (via `to_observation_class`) into an
`Observation` with three parts:

- `current` (`State`) - whose turn (`turn`, `yourIndex`), what is on the board
  (`players[0]` and `players[1]`, each a `PlayerState` with `active`, `bench`,
  `discard`, `prize`, hand/deck counts), and per-turn flags such as
  `energyAttached`, `supporterPlayed`, `retreated`.
- `logs` (`list[Log]`) - the events since your last decision: draws, attacks,
  HP changes, special conditions, and the match `RESULT`. This is your only view
  of what the opponent did.
- `select` (`SelectData`) - the decision being asked of you right now. It carries
  a `context` (one of ~50 `SelectContext` values - "put your Active Pokemon",
  "choose an attack", "discard a card", "go first?"), an `option` list, and the
  constraint `minCount <= len(answer) <= maxCount`.

**Answering.** Your agent returns a `list[int]`: indices into `select.option`,
between `minCount` and `maxCount`, no duplicates. At the very first call
`select` is `None` - that is the deck-submission step, and you return your
60-card list of IDs. `battle_select` passes your indices to the native `Select`,
which raises on an out-of-range or duplicate index.

<!-- notebook cell 22 -->

That is a complete, **legal** agent - it just plays randomly. The shipped
`main.py` is almost exactly this. It loses, but it never crashes the engine,
which is the bar for a valid submission. Everything past here is strategy: read
`select.context` to know what kind of decision you face, inspect `current` to
weigh your board against the opponent's, and for the hard turns use
`search_begin` / `search_step` to roll the engine forward and compare lines
before committing your indices.

<!-- notebook cell 23 -->

## Where to start building

A realistic path from this notebook to a submission:

1. **Replace the random branch with rules.** Handle the common `SelectContext`
   values first - set up your Active Pokemon, attach energy to your main
   attacker, and use your highest-damage *affordable* attack. That alone beats a
   random bot.
2. **Build decks from the card data above.** Pick one or two type lines with
   deep HP and efficient damage-per-energy, fill with the support shell (draw
   Supporters, energy acceleration), and keep the evolution chain consistent
   (every Stage 2 needs its Stage 1 and Basic).
3. **Use the look-ahead API for the hard turns.** `search_begin` opens a
   hypothetical from the current `Observation`; `search_step` advances it. Score
   the resulting states (prizes taken, damage dealt, your Active surviving) and
   pick the best line.
4. **Mind the unknowns.** Several enums are flagged "new elements may be appended
   during the competition", and one type already ships in Japanese. Code
   defensively - unknown `context` or type, fall back to a safe legal move.

## Takeaways

- The CSVs hold **2,022 attack-level rows for 1,267 distinct cards**; collapse on
  `Card ID` before counting anything card-level.
- Costs use brace tokens plus a colorless dot; **decode `竜` as Dragon** or 35
  Pokemon silently disappear from your type counts, and 27 Pokemon are genuinely
  type-blank.
- The pool is **595 Basic / 345 Stage 1 / 116 Stage 2** Pokemon plus a **211-card
  support shell** (~17%) of Items, Supporters, Stadiums, Tools and energy.
- **HP climbs 70 -> 120 -> 170** by stage; **damage climbs 20 -> 50 -> 100 -> 150
  -> 235** with energy cost (**r = 0.66**). Energy is the currency; tempo is the
  game.
- The engine speaks `Observation` in, `list[int]` indices out. The smallest legal
  agent deck-submits then plays random - valid but losing. Strategy is reading
  `select.context` and the board, and using `search_begin`/`search_step` for the
  deep turns.

If this gave you a running start on the competition, an upvote is appreciated.
The natural next notebook is a rule-based agent that handles the core
`SelectContext` cases - tell me in the comments if that is the one you want.
