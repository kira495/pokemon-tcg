# Iron Thorns ex: How Far Can Ability Lock Go?

> Extracted from `naoto714__en-iron-thorns-ex-how-far-can-ability-lock-go.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Iron Thorns ex: How Far Can Ability Lock Go?

## TL;DR

- I submitted an Iron Thorns ex / Future tempo deck using Reboot Pod as the main recovery engine.
- The plan was to keep Iron Thorns ex in the Active Spot, pressure with Future attackers, and punish opponents that rely on Rule Box Abilities or low-HP setup Pokémon.
- In local tests, one copy of Night Stretcher improved the deck's floor without repeating the tempo loss I saw with two copies.
- The public result was 486.0 publicScore. In the 11 visible PUBLIC episodes I checked, the deck went 5-6.
- The main lesson: Ability lock is not a universal answer. It matters whether the opponent's key engine is actually a Rule Box Ability, whether the lock Pokémon survives the matchup, and whether the deck can still win the Prize race.

## Deck at a Glance

| Item | Summary |
|---|---|
| Main axis | Iron Thorns ex / Iron Crown ex / Miraidon / Miraidon ex |
| Key cards | Reboot Pod, Night Stretcher, Powerglass, Mist Energy |
| Target matchups | Starmie-style Water tempo, Hop-style non-ex tempo, some Rule Box Ability decks |
| Accepted risks | Fighting Weakness into Lucario, high-HP Steel decks, non-Rule Box evolution engines |
| Agent style | Lightweight rule-based agent with deck-specific attachment, switching, Boss target, and recovery priorities |

The idea was not to make Iron Thorns ex win games by itself.

Iron Thorns ex gives the deck a disruptive Active Pokémon, but its damage output is not enough on its own. The Future package tries to cover that gap: Miraidon accelerates Energy, Iron Crown ex adds pressure to the Bench, Miraidon ex gives another attacker, and Reboot Pod restores the basic Energy needed to keep attacking.

The deck is trying to do three things at once: slow down some Ability-based opponents, keep Energy moving, and avoid running out of attackers.

## Why I Played Only One Night Stretcher

The most useful tuning lesson was about Night Stretcher.

Two copies helped against Lucario-like and Alakazam-like opponents in local testing, but the cost was real. Cutting too much tempo, especially Powerglass, made the Dragapult matchup worse. The deck survived a little longer, but it took Prizes more slowly.

The submitted list used only one Night Stretcher, replacing one Energy Retrieval while keeping both Powerglass copies. That made Night Stretcher a recovery safety valve rather than a full defensive package.

## Local Evaluation

The final submitted version was tested in 1000-game local matchups.

| Opponent | Win rate | What it suggested |
|---|---:|---|
| Mega Starmie ex style | 50.4% | Close to even; the Water tempo plan was playable |
| Dragapult ex style | 22.6% | Still unfavored, but the one-copy Stretcher plan avoided the two-copy regression |
| Alakazam style | 14.2% | Ability lock did not matter enough into non-Rule Box evolution pressure |
| Lucario style | 10.6% | Night Stretcher improved the floor, but Fighting Weakness remained a major issue |
| Archaludon style | 4.2% | The deck struggled to beat high-HP Steel attackers |
| Crustle Library-Out style | 14.3% | Some resistance, but not a favorable long-game matchup |

This was enough to justify a public test, but not enough to call the deck broadly strong. The hope was that the public field would include enough Water tempo, Hop-like decks, and ex decks that were vulnerable to the Future tempo plan.

## Public Result

The submission reached 486.0 publicScore.

I checked 11 visible PUBLIC episodes from the submission. The record was 5 wins and 6 losses.

| Group | Record | What I saw |
|---|---:|---|
| ex-heavy opponents | 3-5 | The deck could beat some ex decks, but lost hard to pressure from Dragapult ex, Archaludon ex, and Marnie's Grimmsnarl ex |
| non-ex leaning opponents | 2-1 | The deck beat a Hop-style deck, but lost to a Great Tusk / Crustle library-out plan |
| Overall | 5-6 | The public result matched the local warning signs: the good matchups existed, but the bad ones were too bad |

The clearest losses were not subtle. Dragapult ex could overwhelm the deck before the Iron Thorns plan mattered. Archaludon ex and other high-HP attackers made the 120-140 damage range feel too slow. Crustle-style long games attacked the deck from a completely different angle: instead of caring about Ability lock, they pressured the deck's ability to close before running out of resources.

The wins were still useful signal. A Hop-style non-ex opponent was beatable, and some ex decks did fold to the Future pressure plan. The concept was not empty. It was just too narrow for the public field I hit.

## What Worked

Iron Thorns ex was not only a Starmie counter. The deck had real games into some non-ex tempo decks and some ex decks.

The one-copy Night Stretcher also felt like the right kind of small tech. Two copies pushed the deck toward slower survival, while one copy gave back a knocked-out attacker or Energy without cutting the deck's tempo too much.

## What Did Not Work

The deck did not solve the matchups where the opponent's main pressure ignored the lock.

Lucario-style decks punish Iron Thorns ex's Fighting Weakness. Archaludon-style decks and Mega Abomasnow ex-style decks push high HP totals that are hard to race with 120-140 damage attacks. Alakazam-style decks are not built around Rule Box Abilities in the way this deck wants to punish.

So the miss was structural. This was not just a matter of making the rule-based agent a little smarter. The deck was trying to lock one axis of the game while losing on Weakness, HP, or long-game pressure.

## Takeaway

When evaluating an Ability-lock deck, I should not ask only: "Does this card turn off Abilities?"

The better checklist is:

1. Is the opponent's important engine actually a Rule Box Ability?
2. Can the locking Pokémon survive the opponent's main attacker type?
3. Can the deck take Prizes fast enough while the lock is active?

Iron Thorns ex passed the first test in some matchups, but failed the second and third tests too often. If I continue this direction, the next change should not be more recovery. It should change the damage plan against non-ex, Steel, and Fighting matchups.

## Next Questions

- If Iron Thorns ex stays in the deck, what attacker can cover Archaludon-style and Lucario-style opponents?
- If the Future package is the real strength, should the deck become a faster Miraidon / Iron Crown ex tempo deck instead of an Ability-lock deck?
- Is Reboot Pod still worth the ACE SPEC slot if the public field is less vulnerable to Ability lock than expected?

This was not a high-scoring submission, but it was a clean experiment. The local matchup table predicted the public failure mode fairly well, and that makes the result useful for the next build.

## Code and Deck

The published notebook should include the submitted `deck.csv` first and `main.py` second so the deck and agent can be inspected directly.
The competition-provided `cg/` runtime is Competition Use Only, so it is not redistributed in this notebook.
