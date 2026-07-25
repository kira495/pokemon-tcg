# Leafeon ex: Turning Opponent Energy into Damage

> Extracted from `naoto714__en-leafeon-ex-energy-punish-with-prize-delay.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Leafeon ex: Turning Opponent Energy into Damage

## TL;DR

- I tested a Leafeon ex deck built around Verdant Storm, an attack that scales with the total Energy attached to the opponent's Pokémon.
- The first fast version only looked good into Starmie-like Energy-heavy decks. The stronger idea was to delay Leafeon ex, use 1-Prize walls, let the opponent build Energy, then answer with Counter Gain + Leafeon ex.
- In local validation, the delay build reached 65.5% into Dragapult ex and 34.5% into Archaludon-style decks. It still stayed very poor into Mega Lucario ex at 7.0%, Alakazam at 11.0%, and Great Tusk / Crustle library-out at 31.0%.
- As of July 9, 2026, the PUBLIC sample I checked was 8-5 across 13 games, with a publicScore of 749.7. The deck went 8-0 into ex-heavy opponents, 0-4 into non-ex / low-Energy opponents, and 0-1 into a Crustle wall.
- The reusable lesson: an anti-Energy attack can work in this AI environment, but only if the deck also buys enough time for the opponent's Energy count to matter.

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Leafeon ex + Verdant Storm |
| Time buyers | Dwebble / Crustle, Sylveon, Shaymin, Chansey |
| Key cards | Counter Gain, Legacy Energy, Salvatore, Hilda, Tera Orb, Buddy-Buddy Poffin |
| Plan | Give up time with 1-Prize Pokémon, let the opponent attach Energy, then recover with Leafeon ex |
| Target matchups | Dragapult ex and Archaludon-style ex decks that keep Energy on the board |
| Accepted risks | Mega Lucario ex / Hariyama, Alakazam, and low-Energy library-out decks |
| Agent style | Lightweight rule-based policy. Early game prioritizes walls and setup; late game prioritizes Counter Gain Leafeon ex turns. |

The key card is Leafeon ex.
Verdant Storm does 60 damage for each Energy attached to all of the opponent's Pokémon.

That creates an interesting incentive.
Instead of racing to attack immediately, Leafeon ex often wants the opponent to build a bigger board first.
If the opponent is ahead on Prize cards, Counter Gain also lowers Leafeon's attack requirement.
So the deck is less about fast setup and more about choosing when Leafeon ex should finally enter the Prize race.

## Deck List

| Card | Count | Role |
|---|---:|---|
| Basic {G} Energy | 10 | Core resource for Leafeon ex, Shaymin, and Chansey lines |
| Eevee | 4 | Boosted Evolution into Leafeon ex or Sylveon |
| Leafeon ex | 3 | Main payoff attacker with Verdant Storm |
| Dwebble | 3 | Ascension starter for the Crustle wall |
| Crustle | 3 | 1-Prize wall against Pokémon ex attackers |
| Shaymin | 3 | Attaches Energy from the deck to Benched Grass Pokémon |
| Sylveon | 2 | Eevee-line ex wall |
| Chansey | 2 | Attaches basic Energy from hand |
| Buddy-Buddy Poffin | 4 | Finds Basic Pokémon |
| Poké Pad | 4 | Accesses Hilda, Salvatore, and Lillie's Determination |
| Tera Orb | 3 | Finds Leafeon ex |
| Ultra Ball | 3 | Finds evolution pieces and missing Pokémon |
| Hilda | 3 | Main search Supporter |
| Salvatore | 3 | Accelerates evolution into Leafeon ex |
| Lillie's Determination | 2 | Hand refresh |
| Counter Gain | 2 | Lowers Leafeon ex's attack cost when behind on Prizes |
| Switch | 2 | Manages wall and Leafeon ex positioning |
| Battle Cage | 2 | Supports durability and Prize-race timing |
| Legacy Energy | 1 | ACE SPEC that shifts the Prize race when the holder is Knocked Out |
| Night Stretcher | 1 | Recovers key Pokémon lines |

## Why the Fast Version Was Not Enough

My first build tried to make Leafeon ex as quickly as possible with Boosted Evolution Eevee, Salvatore, Tera Orb, and Hilda.
I also tested Maximum Belt early, because five opposing Energy would let Verdant Storm reach 350 damage.

That idea had one real success: Starmie-like Energy-heavy decks.
In the larger check, the fast build reached 57.0% into that matchup.

But I do not think that is a useful enough benchmark by itself.
Starmie-like decks tend to be beatable by many decks in this local pool.
If Leafeon ex is actually worth building around, it needs to show something against harder structural matchups such as Dragapult ex, Archaludon, Mega Lucario ex, Alakazam, and Crustle-style library-out.

The fast build did not.

| Opponent | Fast Leafeon local win rate |
|---|---:|
| Dragapult ex | 22.0% |
| Archaludon-style | 7.5% |
| Mega Lucario ex | 7.0% |
| Alakazam | 7.0% |
| Great Tusk / Crustle library-out | 31.0% |

Leafeon ex could evolve, but the second Energy attachment and the attack timing were too slow.
The deck wanted the opponent to accumulate Energy, but it was not buying the time needed for that scaling to matter.

## The Delay Plan

The next build changed the question.

Instead of asking "How fast can I attack with Leafeon ex?", I asked "How long can I keep Leafeon ex out of danger while the opponent builds the damage for me?"

The answer was a 1-Prize delay shell.

| Card | Role |
|---|---|
| Dwebble | Uses Ascension to become Crustle and create a wall |
| Crustle | Its Ability blocks attack damage from Pokémon ex |
| Sylveon | Another ex-resistant wall using the shared Eevee line |
| Shaymin | Attaches Energy from the deck to Benched Grass Pokémon |
| Chansey | Attaches a basic Energy from hand to one of my Pokémon |
| Legacy Energy | Shifts the Prize race by one when the holder is Knocked Out |
| Counter Gain | Turns being behind on Prizes into a cheaper Leafeon ex attack |

Leafeon ex is also a Tera Pokémon, so while it sits on the Bench it does not take attack damage.
That is not absolute protection: damage counters and gust effects still matter.
But it made the delayed Leafeon plan much more reasonable than an early Active Leafeon plan.

## Local Evaluation

The final delay build was tested against the main local opponents with 100 to 200 games per matchup.
Across these checks, my agent had 0 errors, 0 timeouts, and 0 fallback actions.

| Opponent | Games | Record | Win rate | Read |
|---|---:|---:|---:|---|
| Dragapult ex | 200 | 131-69 | 65.5% | The cleanest success. The opponent leaves enough Energy in play, and the wall into late Leafeon ex plan lines up well. |
| Archaludon-style | 200 | 69-131 | 34.5% | A large improvement from the fast build's 7.5%, but still unfavored because of Steel tempo and durability. |
| Mega Lucario ex | 200 | 14-186 | 7.0% | Almost no improvement. Hariyama's gust effect, non-ex 210 damage, and Mega Lucario's pressure break the wall plan. |
| Alakazam | 100 | 11-89 | 11.0% | The opponent does not need much Energy in play, so Verdant Storm does not scale enough. |
| Great Tusk / Crustle library-out | 100 | 31-69 | 31.0% | The game becomes about deck-out pressure before Leafeon ex can convert Energy into damage. |

The result is very sharp.

Into Dragapult ex, the idea worked.
Going from 22.0% to 65.5% is not a small tuning gain.
Changing Leafeon ex from an early attacker into a late-game punisher changed the deck's identity.

Into Archaludon-style decks, the improvement was also real: 7.5% to 34.5%.
Still not favored, but the delay shell at least created games where Verdant Storm mattered.

Mega Lucario ex was the opposite story.
On paper, it looks like a good target because it spreads Energy with Aura Jab.
In practice, Hariyama brings a non-ex gust effect and 210 damage, while Mega Lucario ex itself applies very high pressure.
The opponent can break the wall and Prize plan before Leafeon ex gets a clean recovery turn.

That was the key miss: Energy count is only one part of the matchup.
The opponent's ability to disrupt the delay shell matters just as much.

## Rejected Tweaks

I tried delaying Leafeon ex, Counter Gain, and Salvatore even harder.
That pushed Dragapult ex to around 66%, but Mega Lucario ex stayed around 10% and the Crustle library-out matchup fell to 28%.
It was too narrow.

I also tried Maximum Belt.
The goal was to make five opposing Energy enough to Knock Out Mega Lucario ex, Dragapult ex, or Archaludon ex.
It failed because losing Legacy Energy hurt the Prize plan, and Maximum Belt competed with Counter Gain.
The result dropped to 4% into Mega Lucario ex and 50% into Dragapult ex.

Finally, I tested a Sinistcha-style 1-Energy counter package for Alakazam and Crustle library-out.
That did not solve the problem either: Alakazam stayed around 10%, and Crustle library-out fell to 22%.
Low-Energy matchups need a real alternate win condition, not just a small side attacker.

## Public Result

As of July 9, 2026, the PUBLIC sample I checked was 8-5 across 13 games, with a publicScore of 749.7.

Classifying the opponents by the Pokémon that appeared gives this split:

| Visible opponent deck | Record | Main Pokémon seen | Read |
|---|---:|---|---|
| Mega Lucario ex / Hariyama | 3-0 | Mega Lucario ex, Hariyama, Solrock, Lunatone | This was the biggest positive surprise. The local Mega Lucario test was very poor, but these public games had enough implementation or setup differences for the wall into Leafeon ex plan to work. |
| Archaludon ex / Duraludon | 2-0 | Archaludon ex, Duraludon, Relicanth, Cinderace | This matches the local direction: the delay build improved this matchup a lot, and public games also let Leafeon ex convert opposing Energy and high-HP ex boards into damage. |
| Mega Starmie ex / Cinderace | 1-0 | Mega Starmie ex, Cinderace | This is naturally aligned with the concept because the opponent tends to leave Energy in play. |
| Grass Tera / Meganium | 1-0 | Meganium, Teal Mask Ogerpon ex, Meowth ex, Tapu Bulu | A board with evolved Pokémon and high-HP ex targets gave late Leafeon ex a real Prize recovery path. |
| Marnie's Grimmsnarl ex / Munkidori | 1-0 | Marnie's Grimmsnarl ex, Munkidori, Budew, Dunsparce | This was a long 36-turn win, which is a good sign for the delay shell. |
| Alakazam / Dunsparce | 0-3 | Alakazam, Kadabra, Abra, Dunsparce | This matched the local weakness. The opponent does not need much Energy in play, so Verdant Storm does not become a large enough attack. |
| Crustle wall | 0-1 | Crustle, Dwebble | Leafeon ex did not find a clean damage plan, and the game ended with 0 estimated damage from my side. This needs a different plan. |
| Duraludon-only Steel | 0-1 | Duraludon | This did not show Archaludon ex before the game moved away from the expected pattern, so I would not count all Steel decks as solved. |

The public result and the local tests point in the same general direction.
Against ex-heavy opponents, this deck went 8-0 in the current PUBLIC sample.
That fits the core plan: buy time with 1-Prize walls, then turn the opponent's Energy board into Verdant Storm damage.

Against non-ex or low-Energy opponents, it went 0-4.
Alakazam / Dunsparce and Crustle wall exposed the same weakness the local tests showed: if the opponent does not build a large Energy board, Leafeon ex does not become a large enough payoff.

The most interesting mismatch was Mega Lucario ex.
Locally, my Mega Lucario test was only 7.0%.
In PUBLIC, the visible Mega Lucario / Hariyama games were 3-0.
That does not mean the local weakness disappeared; it means the next question is more specific: which Lucario implementations break the wall plan, and which ones give Leafeon ex enough time?

## What Worked

The successful part was proving that "punish the opponent's Energy" can be more than a cute text box.

The fast build had only 22.0% into Dragapult ex.
The delay build reached 65.5%.
That tells me Verdant Storm is not mainly a race attack.
It is a payoff attack, and the deck needs to create the payoff turn.

Legacy Energy and Counter Gain also fit the concept well.
Letting the opponent take the first Prize cards is normally bad, but here it can become the condition that makes Leafeon ex efficient.

## What Did Not Work

The biggest mistake was oversimplifying Mega Lucario ex as just an Energy-stacking target.

Yes, Mega Lucario ex puts Energy into play.
In my local Mega Lucario test, Hariyama and Mega Lucario could pull apart the wall plan and advance the Prize race before Leafeon ex punished the Energy board.
Energy scaling was not enough when the opponent could force the important Pokémon into the Active Spot or take Prizes too quickly.

But PUBLIC showed a more nuanced picture: the visible Mega Lucario / Hariyama games were 3-0.
So the lesson is not "all Lucario decks are impossible."
It is that I need to separate Lucario implementations that break the wall plan from Lucario implementations that give Leafeon ex enough time.

The other problem was low-Energy opponents.
Alakazam and library-out decks do not give Verdant Storm a large number.
Against those decks, Leafeon ex needs a separate win condition.
Small tech changes did not solve that.

## Next Step

If I keep developing this direction, I would not spend time chasing a few extra points into Starmie-like decks.
The important questions are harder:

1. Can the deck include a 1-Prize attacker that still fits the delay plan but punishes Mega Lucario / Hariyama?
2. Can it add a real alternate plan for Alakazam and library-out decks that do not build Energy?
3. Or should this simply be treated as a narrow anti-ex Energy-punish deck for Dragapult and Archaludon-heavy fields?

My current answer is closest to the third option.
This Leafeon ex build is not a broad Simulation anchor.
It is a targeted anti-Energy experiment that becomes genuinely interesting when the opponent's normal setup gives Verdant Storm enough damage.

## Takeaway

In an AI-vs-AI environment, "the opponent will keep attaching Energy" is a real deckbuilding hypothesis.
But it is not enough by itself.

For Energy-punish cards, I now want to check three things:

- Can my deck survive until the opponent's Energy count is high enough?
- Can the opponent break my delay plan with gust effects, non-ex attackers, or damage counters?
- Is the opponent a low-Energy deck where my payoff attack never becomes large?

Leafeon ex's Verdant Storm is a very interesting attack.
But the best version was not the one that attacked fastest.
It was the one that waited until Verdant Storm was finally worth using.

<!-- notebook cell 2 -->

## Code and Deck

The cells below write the submitted `deck.csv` and `main.py`. To run local battles, place the competition-provided `cg/` directory separately.
