# Scizor and Metang as a Water-ex Pivot: A Metal Experiment That Did Not Survive the Meta

> Extracted from `naoto714__scizor-metang-water-pivot-failed-en.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Scizor and Metang as a Water-ex Pivot: A Metal Experiment That Did Not Survive the Meta

## TL;DR

- I submitted a Metal deck built around **Scizor ex, Metang, and Archaludon ex**.
- The idea was to translate the useful part of real-world Mega Excadrill ex decks: accelerate Metal Energy with Metang, then keep sending durable Metal attackers into play.
- Local validation found one promising angle: **119-81 against a Starmie water proxy (59.5%)**.
- The same build was very weak into the main field: **7.0% vs Lucario**, **11.5% vs Alakazam**, and **21.5% vs Dragapult** in 200-game local checks.
- The live result was harsh: **publicScore 551.5**, with 12 PUBLIC games going 6-6. More importantly, the target did not transfer: the build went **0-2 against live Mega Starmie ex opponents**.
- Takeaway: a meta pivot needs more than one good proxy matchup. It also needs to generalize to the real public variants and keep an acceptable floor into the common decks.

This is not a success note. It is a useful failure note.

The interesting part is that the deck was not random. It had a clear reason to exist, passed stability checks, and did find a matchup it could beat locally. The failure came from something more subtle: **the target was too narrow, and the bad matchups were too common.**

## Why I Tried Metal

The recent public field had started to show more water-ex decks, especially Mega Starmie ex-style attackers. That made me want a pivot deck instead of another incremental Alakazam or Lucario tuning pass.

The starting idea came from Mega Excadrill ex deck concepts outside this local card pool:

1. build a board that can keep producing Metal Energy,
2. use Metang to accelerate that Energy,
3. convert the Energy into repeated attacks from large Metal Pokemon,
4. use Metal durability tools to buy one extra turn.

Mega Excadrill ex itself is not available in this environment, so I translated the idea rather than copying the list. The submitted version used:

| Role | Cards |
|---|---|
| Main attacker | Scizor ex |
| Energy engine | Beldum / Metang |
| Durable secondary attacker | Duraludon / Archaludon ex |
| Support attacker / draw-ish body | Genesect ex |
| Durability package | Full Metal Lab, Iron Defender, Jumbo Ice Cream, Hero's Cape |
| Setup | Buddy-Buddy Poffin, Poké Pad, Hilda, Dawn, Night Stretcher |

The main plan was simple:

- Set up Beldum into Metang.
- Use Metang to keep Metal Energy flowing.
- Attack with Scizor ex's **Cross Breaker** for 240 when it can take prizes.
- Use Archaludon ex and the durability package when trading cleanly is not enough.

This was deliberately a rule-based, hard-coded pilot. The point was not to build a clever agent first. The point was to test whether the **deck shape** had a live meta purpose.

## Local Validation

The best local version was **Scizor ex + Archaludon ex + Metang + durability tools**.

I confirmed it with 200 games per matchup:

| Opponent | Record | Win rate | Read |
|---|---:|---:|---|
| Starmie water proxy | 119-81 | **59.5%** | The target matchup. Metal durability and healing could keep up. |
| Dragapult tempo | 43-157 | 21.5% | Better than early versions, but still a clear tempo loss. |
| Lucario v3 | 14-186 | 7.0% | The deck could not solve Mega Lucario's HP and damage race. |
| Alakazam rule | 23-177 | 11.5% | Too slow and not disruptive enough to stop Powerful Hand. |

The deck was stable enough to test. The problem was not that the agent failed to run; the problem was matchup quality.

So the honest pre-submit read was:

**This is not a main meta deck. It is a water-ex pivot.**

That is why I still submitted it. The goal was not to replace the stronger Alakazam/Lucario line. The goal was to see whether the water-ex angle was real enough to deserve a future article or branch.

## Live Result

The live submission reached **publicScore 551.5**.

I analyzed 12 PUBLIC games. The raw record was 6-6, but the matchup breakdown matters more than the raw win rate:

| Live matchup | Record | Read |
|---|---:|---|
| Mega Lucario / Hariyama / Solrock-like | 2-3 | The known bad matchup stayed bad. |
| Water-ex / water-leaning | 1-2 | The local target did not transfer. Mega Starmie ex itself was 0-2. |
| Dragapult / Munkidori | 0-1 | Matched the local warning. |
| Hop / Snorlax | 1-0 | A fringe win, not the reason to play the deck. |
| Grass / Ogerpon | 1-0 | A fringe win. |
| Raging Bolt / Koraidon-style big basics | 1-0 | A fringe win. |

The most important result is not "6-6."

It is this:

**The deck was built to punish water-ex, but the live Mega Starmie ex games were losses.**

That is the difference between a proxy being useful and a proxy being too narrow.

## What Worked

The concept was at least coherent.

The deck could set up, the agent did not crash, and Metang acceleration created real games. In some slower or less optimized matchups, the Metal attackers survived long enough to win. The Hop/Snorlax and big-basic wins suggest that the list was not completely nonfunctional.

The local water result was also not meaningless. A 59.5% result over 200 games is not just noise. It showed that **Metal durability plus repeated attackers can be a real plan against a certain kind of water-ex opponent**.

That part is worth keeping.

## What Failed

### 1. The water target was too specific

The Starmie water proxy was beatable locally. The live Starmie variants were not.

Possible reasons:

- The live lists may set up faster or hit different prize targets.
- The proxy may not represent the exact Mega Starmie ex/Froslass/Cinderace variants showing up in PUBLIC games.
- The agent may be choosing the wrong attacker or attack mode in the live Starmie games.

The safe conclusion is not "Metal cannot beat water."

The safe conclusion is:

**One proxy is not enough to prove a pivot.**

### 2. Lucario was too common to ignore

Local testing already warned me: 14-186 against Lucario v3.

The live result was not as catastrophic, but Lucario-like decks still made up a large share of the games and the record was negative. The structural problem is clear:

- Scizor ex usually hits 200-240.
- Mega Lucario ex has 340 HP.
- Lucario-style decks can hit back hard enough to win the prize race.
- Metal durability buys turns, but it does not change the fact that the deck often needs too many attacks to take the key knockout.

If Lucario is common, this Metal build is not a safe ladder deck.

### 3. Alakazam and Dragapult remain outside the plan

The local checks were also very clear:

- 11.5% vs Alakazam
- 21.5% vs Dragapult

That is too much red on the matchup table for a general-purpose submission. A pivot can accept one bad cluster, but it cannot accept several common bad clusters unless the target matchup is extremely frequent and extremely good.

Here, the target was neither frequent enough nor reliable enough.

## The Bigger Lesson

This run is a good example of how a meta pivot can fail even when the deck idea is not silly.

I now think a pivot submission needs to pass three questions:

1. **Is the target matchup actually present in the live field?**
2. **Does the local proxy represent the live variants closely enough?**
3. **Are the bad common matchups still within an acceptable floor?**

This Metal deck passed the first question only partially, failed the second question against live Mega Starmie ex, and failed the third question against Lucario, Alakazam, and Dragapult.

That makes it a poor ladder submission, but a useful experiment.

## What I Would Do Next

I would not keep grinding this exact list as the main branch.

If I return to Metal, I would treat it as a targeted water-ex research branch and do three things first:

- Add multiple live water-ex variants to the local opponent set, not just one Starmie proxy.
- Review the two live Mega Starmie ex losses before changing cards, to see whether the issue was deck structure or attack selection.
- Keep a hard guardrail against Lucario. If the build cannot reach at least a playable Lucario floor, it should stay as an article deck, not a ladder deck.

For ladder score, I would go back to the stronger Alakazam/Lucario-style branches.

For learning and writing, though, this is exactly the kind of failed experiment I want to keep: a clear hypothesis, a local signal, a live test, and a concrete reason the signal did not hold.

## Decklist

Submitted raw card IDs, in submission order:

```text
916
916
916
916
84
84
84
84
85
85
85
85
86
86
86
86
169
169
190
190
547
547
1086
1086
1152
1152
1152
1152
1225
1225
1225
1225
1231
1231
1097
1097
1123
1244
1244
1244
1140
1140
1147
1147
1159
8
8
8
8
8
8
8
8
8
8
8
8
8
8
8
```

<!-- notebook cell 2 -->

## Code & deck

The two cells below are the exact submitted files. `cg/` is Competition Use Only — place the competition-provided `cg/` alongside them to run locally.
