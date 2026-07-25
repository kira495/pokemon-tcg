# The Energy Economy of Pokemon TCG: What 1,267 Cards Reveal About Winning

> Extracted from `busyaprime__pokemon-tcg-energy-economy.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# The Energy Economy of Pokemon TCG: What 1,267 Cards Reveal About Winning

Every Pokemon TCG turn is a budgeting decision. You attach one Energy per turn, so
the real currency of the game is not damage but **damage per Energy**. A card that hits
for 250 off a single Energy is not just strong, it is breaking the economy that every
other card has to obey.

This notebook treats the official competition card database as an economy and asks the
questions a deck-builder actually cares about: *where does damage stop being free, what
do you pay for a wall of HP, which Pokemon ex are worth their bloated cost, and which
types are quietly overexposed in the current meta?* Every number below is computed from
the data, none are quoted from outside sources.

<!-- notebook cell 3 -->

## 1. The shape of the database

The table stores **one row per attack**, so a Pokemon with two moves appears twice.
We parse the two fields that drive the entire economy:

- **Cost** uses `{X}` for a specific Energy type and `●` for any (Colorless) Energy, so
  the total Energy required is simply the count of those symbols.
- **Damage** can carry a `×` or `+` suffix for conditional output, so we read the printed
  base number and keep the conditional flag separately.

Everything downstream is built from these two parsers plus the per-card stats (HP,
Retreat, Type, Weakness).

<!-- notebook cell 5 -->

## 2. The efficiency cliff: where damage stops being cheap

If you plot the printed damage of every attack against the Energy it costs, a flat,
honest line appears: each Energy buys you a roughly fixed amount of damage. The
interesting part is the **median**, because a handful of conditional one-Energy nukes
drag the mean around. The median is what your average attacker actually delivers.

<!-- notebook cell 8 -->

**Read it like a bank statement.** A one-Energy attack returns a median of 20
damage per Energy and a two-Energy attack returns 25 - basically the same rate,
so the second Energy buys you nothing extra in efficiency, only a higher ceiling. Then at
three Energy the median jumps to 33 damage per Energy, a **33% lift**.
That is the efficiency cliff: the game rewards you for committing to a heavier attacker,
but only once you cross the three-Energy threshold. Decks that stall at two Energy are
paying full price for half the economy.

<!-- notebook cell 9 -->

## 3. The one-Energy snipers that break the curve

The mean DPE for one-Energy attacks sits far above its median, which means a small group
of cards is doing something the rest cannot. These are the attacks that print huge numbers
off a single Energy - almost always gated behind a condition (a coin flip, a discard, a
full bench). They are the cards that decide games when their setup lines up.

<!-- notebook cell 11 -->

The top one-Energy attacks reach into the hundreds of damage, led by **Palafin ex** at
**250**. Across all single-Energy attacks, **10%** carry a conditional
marker. The lesson for an agent or a player: a cheap attack with a big number is rarely
free money - it is a payoff that has to be engineered, and the deck around it exists to
guarantee the condition.

<!-- notebook cell 12 -->

## 4. The price of a wall: HP versus Retreat cost

Bulk is the other half of the economy. A high-HP Pokemon survives longer, but the game
balances it with a heavier **Retreat cost** - the Energy you forfeit to swap it out. If
you build a wall, you pay to move it. The data shows exactly how steep that tax is.

<!-- notebook cell 14 -->

The relationship is almost perfectly monotone. A Pokemon you can retreat for a single
Energy averages **98 HP**; one that costs four Energy to retreat averages **215 HP**
- a **2.2x** jump in bulk for the heaviest retreaters. This is why free-retreat and
low-retreat attackers are prized in fast decks: the tankiest Pokemon are also the most
expensive to reposition, and a wall you cannot move is a wall that gets stranded in the
active spot.

<!-- notebook cell 15 -->

## 5. What you actually pay for "ex"

Pokemon ex (and Mega ex) are the headline cards: enormous HP and damage, but they hand
the opponent **two prize cards** when knocked out instead of one. The database lets us
quantify the raw stat premium you are buying with that risk.

<!-- notebook cell 17 -->

Regular Pokemon average **98 HP**. Pokemon ex average **254 HP**
(**+159%**) and Mega ex average **324 HP** (**+231%**). That
is the trade in plain numbers: you roughly triple your survivability, but every ex you
play is half of a lost game if it falls. The strategic question is never "is this ex
strong" - it always is - but "can I afford to give up two prizes if it dies before it
attacks twice.

<!-- notebook cell 18 -->

## 6. The type meta: who is overexposed

Type matchups in this game are one-directional - Weakness doubles incoming damage from a
specific type, and most cards have no Resistance to offset it. So a type can be dangerous
in two different ways: by being a **common attacker** (lots of cards deal that damage) or
by being a **common weakness target** (lots of cards take double from it). The ratio of
"how often a type is targeted as a weakness" to "how many attackers of that type exist"
is a leverage score: a high score means the type punches far above its population.

<!-- notebook cell 21 -->

Above the dashed line sit the **overexposed** types: they are targeted as a weakness more
often than their attacker population would justify. **Fire** tops the board at a
leverage of **2.14** from only 103 attacker cards, meaning Fire
attackers are comparatively rare yet a large slice of the field folds to Fire damage. A
deck-builder reading this looks for the cheap, available type that exploits the most
common weakness, and an agent learns to value a Fire or Lightning attacker higher than its
raw stats suggest because the matchup spread is in its favor.

<!-- notebook cell 22 -->

## Takeaways for players and battle agents

1. **The economy is flat until three Energy.** One- and two-Energy attacks return roughly
   the same damage per Energy; the real efficiency lift arrives only at the three-Energy
   tier. Stalling at two Energy means paying full freight for half the value.
2. **Cheap big hits are conditional, not free.** A large share of one-Energy attacks carry
   a `×`/`+` condition. The top single-Energy nuke prints triple-digit damage - but the
   deck exists to guarantee its setup.
3. **Bulk has a movement tax.** Average HP rises monotonically with Retreat cost, so the
   tankiest Pokemon are also the most expensive to reposition. Low-retreat attackers stay
   prized in fast decks.
4. **"ex" buys survivability at the price of a prize.** ex and Mega ex roughly triple HP
   over regular Pokemon, but every one is half a lost game if knocked out early.
5. **Fire and Lightning are leverage types.** They are scarce as attackers yet over-
   represented as weakness targets, so an attacker of these types is worth more than its
   stat line implies.

The unifying idea: in this game you are not buying damage or HP, you are buying *rates* -
damage per Energy, HP per Retreat point, survivability per prize. The cards that win are
the ones that quietly beat those rates.

---

*If this framing of the card pool as an economy was useful, an upvote helps it reach other
players and anyone building a battle agent. Happy to extend it - fork it and try the same
lens on the Trainer and Special Energy cards next.*
