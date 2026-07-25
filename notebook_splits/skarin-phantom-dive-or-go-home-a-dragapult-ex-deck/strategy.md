# 🐉 Phantom Dive or Go Home: A Dragapult ex Submission

> Extracted from `skarin__phantom-dive-or-go-home-a-dragapult-ex-deck.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 🐉 Phantom Dive or Go Home: A Dragapult ex Submission

### Reading the room in the PTCG AI ladder, then bringing the deck that actually beats it

`kaggle-environments` · `cabt engine` · single-shot rule-based agent · no training required

---

> "Everyone is teching for the mirror. Nobody is teching for the dragon."

If you have scrolled the leaderboard and felt like every notebook is running the same three sample
agents, this one goes a different direction. I spent a while staring at the meta before writing a
single line of agent code, and the data kept pointing at one Pokemon. So that is the one we are
bringing. Let me walk you through the why, then we build the `submission.tar.gz` at the end so you
can fork and ship it in about two minutes.

If this saves you a few hours of trial and error, an upvote means a lot. Now let me cook.

<!-- notebook cell 2 -->

## What is in this notebook

1. The 30 second version (for people who just want the deck)
2. A quick reminder of how this competition actually scores you
3. Reading the meta like a Pokemon player, not a Kaggler
4. Why Dragapult ex, in one matchup table
5. The decklist, card by card, with the nerd notes
6. The agent: how it thinks each turn
7. Build the submission tar (the part you fork)
8. Honest weaknesses and what I would try next

---

<!-- notebook cell 3 -->

## 1. The 30 second version

- The ladder is currently top heavy. Three archetypes make up roughly half of all games.
- A wall and disruption deck built on Mist Energy sits at number one by play rate.
- **Dragapult ex beats or splits every single one of the top decks.** It is the highest win rate
  archetype in the format, and almost nobody is piloting it because it is fiddly to play by hand.
- "Fiddly to play by hand" is exactly the gap a rule based agent is allowed to exploit. The engine
  hands us the legal moves. We just have to pick the prize trade that wins.

That is the whole thesis. Bring the strong deck that humans avoid because it has too many decisions,
and let the agent make those decisions every single turn without getting bored.

---

<!-- notebook cell 4 -->

## 2. How this competition actually scores you

Quick refresher, because it changes how you should think about deck choice.

- You upload a `.tar.gz` with `main.py` at the top level plus a `deck.csv`.
- Your agent plays episodes against other agents near your skill rating. Win, your rating goes up.
  Lose, it goes down. Ties pull both ratings toward the middle.
- Rating is a Gaussian. The mean is your skill, the spread shrinks as you play more games.
- The score by which you win or lose does not matter. A blowout and a topdeck win are worth the
  same. **Only the result matters.**

So the move is not "build the deck with the highest ceiling." The move is "build the deck that wins
the most individual games against the field that is actually out there." Those are different
questions, and the second one is the one that pays.

---

<!-- notebook cell 5 -->

## 3. Reading the meta like a Pokemon player

Here is the field by play rate. I am rounding, and the long tail of fun brews is folded into
"everything else."

| Archetype | Share of field | Vibe |
|---|---|---|
| Colress's Tenacity / Legacy Energy | ~25% | Hop's Phantump wall, Mist Energy, grind you out |
| Mega Lucario ex | ~15% | Fighting beatdown, hits like a truck, falling off |
| Dunsparce / Abra (Alakazam) | ~12% | Powerful Hand combo, 20 damage per card in hand |
| Team Rocket's Petrel / Secret Box | ~10% | Hop's Trevenant plus Rocket toolbox disruption |
| Dragapult ex | ~6% | Spread, snipe, Budew lock. Strong, rare, fiddly |
| Everything else | ~22% | Dipplin, Comfey, Cinderace, the brew zoo |

Two things jump out if you have played a game of Pokemon in your life.

First, the top of the meta is a **single prize disruption mirror**. Colress, Petrel, and a big slice
of the field are running Hop's Phantump and Mist Energy. Mist Energy is the key tech. It reads:

> Prevent all effects of attacks done to the Pokemon this card is attached to.

That word **effects** is doing a lot of work. It shuts off damage counter placement, status, and
gimmicks. It does not stop raw damage. Hold that thought, it matters in a second.

Second, Mega Lucario is still 15% of the lobby but its win rate has cratered. It is the deck people
are leaving, not joining. You do not need to beat it. You need to not get countered by the thing
everyone is actually playing.

---

<!-- notebook cell 6 -->

## 4. Why Dragapult ex, in one matchup table

I checked the head to head win rates for the top decks against the rest of the field. Here is
Dragapult against the decks that matter, using real ladder results.

| Dragapult ex versus | Result | Read |
|---|---|---|
| Colress / Mist wall (~25% of field) | **~81% win** | Spread goes around the wall, Budew locks their items |
| Team Rocket's Petrel (~10%) | **~79% win** | Same story, disruption decks fold to faster spread |
| Mega Lucario (~15%) | **~50%** | Even. Fine. You do not need the edge here |
| Alakazam combo (~12%) | favored | Phantom Dive picks off the fragile Abra line early |

Now compare that to a fast Lightning aggro deck I also tested, the kind a lot of people are
laddering with. It loses to Colress, loses to Petrel, and loses to Lucario. It beats up the brew
zoo and nothing else. Against the real top three it is winning somewhere in the 25 to 40% range.
That is a deck that feels fine on the way up and then hits a wall around the players who know what
they are doing.

Dragapult does the opposite. It is **the highest win rate archetype in the format**, and it is doing
that while only about 6% of players bring it. The reason for that gap is not a secret. Dragapult is
a deck of a hundred small decisions. Where do the six damage counters go. Do I gust now or set up.
Do I Crushing Hammer their energy this turn or next. Humans get tired and misplace counters. An
agent does not.

This is the whole pitch. **Take the deck that is too much work for a human, and let the bot do the
work.**

---

<!-- notebook cell 7 -->

## 5. The decklist, card by card

Here is the 60. It is a Phantom Dive spread build with a Budew lock package and a light energy
denial kit. I will gush about a few cards under the list.

**Pokemon (16)**

| Count | Card | Job |
|---|---|---|
| 4 | Dreepy | The baby. You want it turn one, every time |
| 4 | Drakloak | Recon Directive keeps the hand full while you build |
| 3 | Dragapult ex | The dragon. Phantom Dive is the whole game plan |
| 2 | Budew | Itchy Pollen locks their Item cards while you set up |
| 1 | Fezandipiti ex | Flip the Script refuels after you take a prize |
| 1 | Latias ex | Free retreat for the team, sneaky good in a spread deck |
| 1 | Meowth ex | Early draw body to smooth the opening |

**Trainers (36)**

| Count | Card | Job |
|---|---|---|
| 4 | Buddy-Buddy Poffin | Fills the bench with babies for free |
| 4 | Ultra Ball | The best ball, find anything |
| 4 | Crispin | Grabs the two energy types you need in one card |
| 4 | Crushing Hammer | Coin flip energy denial. Annoying. Effective |
| 4 | Lillie's Determination | Draw to refill |
| 3 | Boss's Orders | Drag up the thing you want to knock out |
| 3 | Poke Pad | Cheap consistency |
| 2 | Brock's Scouting | Setup and recovery |
| 2 | Night Stretcher | Get a piece back from the discard |
| 2 | Rare Candy | Dreepy straight to Dragapult, skip the wait |
| 2 | Team Rocket's Watchtower | Stadium control |
| 1 | Lucky Helmet | Draw two when this Pokemon is hit |
| 1 | Unfair Stamp | The ACE SPEC. Hand disruption on a knockout turn |

**Energy (8)**

| Count | Card | Job |
|---|---|---|
| 4 | Basic Fire Energy | Half of the Phantom Dive cost |
| 4 | Basic Psychic Energy | The other half |

Total: 60. One ACE SPEC, Unfair Stamp, which is the legal limit.

### The nerd notes

**Phantom Dive** is why this deck exists. You hit the active for a chunk, then you sprinkle six damage
counters onto the bench wherever you want. That is sixty damage you get to aim. Over two turns you
set up knockouts the opponent cannot see coming, and you pick off their support Pokemon before they
come online. A human has to recompute the optimal counter spread every single turn. The agent just
does it.

**Budew** is the quiet MVP into this exact meta. Itchy Pollen locks the opponent out of Item cards
while Budew is active. The number one deck leans on Items to set up. You lock the lock deck. Poetic.

**Crushing Hammer** plus the spread is the soft lock. They cannot get going if their energy keeps
getting flipped off and their bench keeps taking counters. Yes it is a coin flip. Over a full ladder
the variance evens out and the tempo you steal is real.

And the Mist Energy point from earlier. Mist stops attack **effects**, not damage. Most of Phantom
Dive's damage is straight damage, not counter placement gimmickry, so the Mist wall does not save
them the way it saves them against a counter based combo deck. That is a big reason the matchup is
so lopsided.

---

<!-- notebook cell 8 -->

## 6. The agent: how it thinks each turn

The engine is generous. Every turn it hands your agent the full list of legal moves and asks for the
index you want. You never have to check the rules yourself. So the agent is a scoring function. It
looks at every legal option, gives each one a number, and plays the best one.

The priority order, in plain words:

1. **Set up the line.** Get Dreepy down, evolve toward Dragapult, use Rare Candy when it is the fast
   path. Drakloak's draw keeps the hand healthy.
2. **Lock with Budew early.** If it is the opening and Budew is available, Itchy Pollen buys turns.
3. **Aim the damage.** When Phantom Dive fires, the counters go where they set up the most prizes.
   Finish a wounded benched threat, or soften a fresh one for next turn.
4. **Gust for the knockout that wins.** Boss's Orders drags up the target that takes the prize we
   actually need, not just the easy one.
5. **Deny and disrupt.** Crushing Hammer on their energy, Unfair Stamp on a knockout turn to wreck
   their refill.
6. **Do not deck yourself out.** Late game, stop drawing for the sake of drawing and just close.

There is no neural net here and it does not need one. The deck has a clear plan, and a clean scoring
function executes that plan more consistently than a tired human would at game forty of a ladder
grind.

---

<!-- notebook cell 9 -->

## 7. Build the submission tar

This is the part you fork. The cell below assembles the bundle the grader wants:

```
submission.tar.gz
├── main.py        <- the agent, top level, not nested
├── deck.csv       <- the 60 card list
└── cg/            <- the engine package that ships with the competition
```

**One setup step first.** The `cg` engine lives inside the competition dataset, so that dataset has
to be attached to your notebook. In the right sidebar click Add Input, search for the Pokemon TCG AI
Battle competition, and add it. The build cell below then finds `cg` automatically no matter what the
mount path is. If you skip this step the build cell will tell you the dataset is missing and list
what is attached so you can fix it.

First we write the deck. The agent reads `deck.csv` and returns these 60 ids on the very first
decision.

<!-- notebook cell 11 -->

Now the agent. The full policy is written to `main.py` by the cell below. It is a scoring
function: it reads every legal option the engine offers, scores each one by how well it
advances the Dragapult plan (evolve the line, lock with Budew, aim Phantom Dive counters at
the best prize setup, gust the knockout that wins, deny energy, and avoid decking out), and
returns the best move. On the first decision it registers the 60 card deck. There is a hard
fallback so it always returns a legal move and never crashes out of a game.

<!-- notebook cell 13 -->

Last step, package it. The competition wants `main.py` at the top level, not nested inside a
folder. The cell below copies the engine in and tars everything with the right structure.

<!-- notebook cell 15 -->

### Sanity check before you upload

The single most common way a submission fails is a nested `main.py` or a missing `cg` folder. The
listing above should show `main.py` and `deck.csv` sitting at the top level, with `cg/` next to them.
If `main.py` shows up as `something/main.py`, fix the tar command before you upload, otherwise the
validation game will error and burn one of your daily submissions.

If you want to be extra safe, the competition runs your agent against a copy of itself before
accepting it. You can mimic that locally by importing your `main.py` and stepping a self play game
with the engine. Worth doing once.

---

<!-- notebook cell 16 -->

## 8. Honest weaknesses and what I would try next

I am not going to pretend this is a free win button. A few real things to know.

- **Mega Lucario is a coin flip, not a beatdown.** If the meta swings back toward Fighting, that even
  matchup gets uncomfortable. Right now Lucario is falling, so it is fine, but watch it.
- **Dragapult is a setup deck.** Roughly one game in ten you brick the opening and never get the
  dragon online. That is the tax for playing a Stage 2. The Budew lock and the heavy ball count keep
  it low, but it is not zero.
- **The meta moves fast.** This format has shifted noticeably day to day. The number one deck today
  might be number four next week. Treat the matchup table as a snapshot, not a law.

Things on my list to test next:

- A second Boss's Orders versus a third Crushing Hammer. Tempo versus reach.
- Whether Latias ex is worth the slot or if a second Fezandipiti smooths the prize math better.
- Tuning the counter placement scoring against the Alakazam combo specifically, since that matchup
  is winnable but sometimes races closer than it should.

If you fork this and find a tweak that climbs, I would genuinely love to hear it in the comments.

---

### If this helped, an upvote keeps it visible for the next person grinding the ladder. 🐉

Go aim some damage counters.
