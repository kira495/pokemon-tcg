# Answering the Day-1 #1 Crustle bot: the counter needs the one thing it skipped 🦀➡️🧠

> Extracted from `takerusq__answering-the-day-1-1-crustle-bot.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Answering the Day-1 #1 Crustle bot: the counter needs the one thing it skipped 🦀➡️🧠

A popular notebook this week opened up the Day-1 #1 **Crustle** deck and made a great point: that agent is *deliberately* dumb — a plain "do all your setup, then attack last" rule-based bot, no search, no ML — and it reached #1 because the **deck** was so stable a baby-simple pilot could run it. The author then threw down a challenge: *somebody beat these Crustles* — with **non-ex attackers**, by **racing** the wall.

*This is a response to [@dashimaki360's "Beating the Day-1 #1 Crustle Bot"](https://www.kaggle.com/code/dashimaki360/beating-the-day-1-1-crustle-bot) — go read theirs first; it's a great piece.*

Here's the twist this notebook is about:

> **The decks that beat Crustle are exactly the ones a dumb pilot can't run.**

Crustle is stable, so a static priority list is plenty. But a non-ex counter-deck wins through *conditional* decisions — "is this the turn to commit?", "which attack is actually huge *right now*?" — and a static rule literally cannot express "great here, bad there." Beating the wall needs the one thing the #1 bot skipped: **a little lookahead.**

I'll show exactly why on a ~30-line synthetic game (no card data, nothing IP), then give concrete takeaways. *(I'm keeping my own decklist and pilot internals private for competitive reasons — sharing them is allowed, but the part that helps everyone is the principle, not my recipe.)*

<!-- notebook cell 2 -->

## Why the wall loves a dumb pilot — and its counters don't

The #1 author nailed the asymmetry: **Crustle is easy to play, hard to play against.** A "setup → attack last" agent gets to be on the easy side. There's almost nothing context-dependent: attach, evolve, heal-when-damaged, attack. A single fixed priority order captures the whole game plan — which is *exactly* why a trivial bot piloted it to the top.

A non-ex counter-deck is the opposite. Its damage and tempo come from **conditional lines**: a cheap attacker that's weak normally but lethal once a condition is met; a commit (an evolution, a setup) that's correct on some turns and a tempo-losing *trap* on others. Rank those moves with one fixed number and you'll pick the wrong one half the time. You have to look at **where the line leads**, not at the move in isolation.

Let's make that precise.

<!-- notebook cell 3 -->

## A tiny synthetic game (no cards, no IP)

`Combo Turn`: each turn you take up to two sub-actions, then the turn passes.
- `POKE` — deal 3 now
- `LOAD` — deal 0, but set `loaded = True`
- `BLAST` — deal **12 if loaded** (then consume it), else **2**
- `END` — end the turn

The whole point is the last action: `BLAST`'s value **reverses** depending on hidden context (`loaded`). That single reversal is a stand-in for every "is this worth committing to *right now*?" decision a real counter-deck is full of.

<!-- notebook cell 5 -->

Two pilots, same game:
- **Greedy** — the static heuristic (the #1 bot's family): pick the action with the best **immediate** reward.
- **Lookahead (1-ply rollout)** — the small shift: **simulate** each action to the end of the turn, **evaluate the resulting state**, pick the best. Notice it needs almost no game knowledge — it just uses the game's own `step` to try things out.

<!-- notebook cell 7 -->

Watch what each pilot does from the **same** position:

<!-- notebook cell 9 -->

The greedy pilot never picks `LOAD` — it deals 0 *right now*, so a "best immediate reward" rule always skips it. It tops out at `POKE, POKE`. The lookahead pilot tries `LOAD`, sees it unlocks a far bigger `BLAST`, and plays the combo. **No static ranking of the four actions can encode "LOAD is worthless alone but best as a setup" — one ply of simulation discovers it for free.**

<!-- notebook cell 10 -->

## When does it actually matter?

<!-- notebook cell 12 -->

Read the curve left to right and map it back to the meta:

- **Small context-swing → a static pilot is fine.** That's the stable wall deck: attach, evolve, heal, attack. Nothing to plan around — which is precisely why a trivial bot took it to #1.
- **Big context-swing → static plateaus, lookahead pulls away.** That's a non-ex counter-deck, whose best plays are conditional. A fixed priority list is blind to them.

So the wall being "hard to play against" and "answerable only by conditional counter-decks" are the same fact from two sides. The counter exists — but a dumb pilot can't fly it.

<!-- notebook cell 13 -->

## Takeaways if your rule-based agent has plateaued

1. **Plan the turn, not the move.** A turn is a sequence; search over the sequence instead of greedily picking each sub-action.
2. **Hunt for value reversals.** Any decision whose value flips with context is one a static rule will get wrong — that's where points leak.
3. **Replace "rank the options" with "try the options."** If you can simulate forward, do it, and score the *resulting* state.
4. **Measure your time budget first.** Lookahead is only on the table if you know how much compute per decision you have.
5. **Make your evaluation function explicit.** "What am I maximising at the end of the line?" is now the heart of your agent.

<!-- notebook cell 14 -->

## What I'm withholding — and the challenge

The rules let me post my decklist and pilot (people are sharing those openly), but I'm keeping my specific counter-deck, my **evaluation function**, and my **search details** private for competitive reasons. The transferable part — the part worth your upvote — is the shift: **stop ranking moves, start simulating them.**

To the #1 author's challenge: yes, the wall is beatable, and a small lookahead pilot is what makes a non-ex counter *consistent* rather than streaky. Go build one — and give it eyes. 🚀…and pay the wall its ”last respects”. 🦀➡️🪦

If this helped, an upvote helps others find it, and I'd love to hear in the comments where a static heuristic has bitten you.

---
*License: This Notebook has been released under the Apache 2.0 open source license.
*
