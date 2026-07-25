# Beating the Day-1 #1 Crustle Bot 🦀

> Extracted from `biohack44__beating-the-day-1-1-crustle-bot-780c4c.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Beating the Day-1 #1 Crustle Bot 🦀
![スクリーンショット 2026-06-17 22.45.29.png](attachment:0937e054-9321-4457-95d6-b41ff5676db9.png)


Welcome! On the **first day** of the competition, My Crustle deck sat at the top of the
leaderboard. This notebook opens up that exact agent so you can understand it.

Here is the surprising part: the agent itself is *almost embarrassingly* simple. It is a
plain rule-based bot, no search, no machine learning. The real work went somewhere else —
into **deck building**. The whole idea was *not* "write a clever agent to pilot a strong
deck," but the opposite: **build a deck so stable that even a baby-simple agent can pilot
it well.**

By the end you'll understand:
- The one rule that drives every decision: *do all your setup, then attack last*
- Why a "low-power" deck with a dumb pilot still reached #1
- Concrete ideas for building a deck that **counters** it


## Please — somebody, take down this horde of Crustles!" 🦀🙏

<!-- notebook cell 2 -->

## Code walkthrough
### `agent` — score every option, return the best
   
| Action | Score | Meaning |
|---|---|---|
| `ATTACH` | 1000 | Attach energy first |
| `EVOLVE` | 800 | Then evolve |
| `PLAY` | 600 | Then play cards |
| `ABILITY` | 400 | Then use abilities |
| `ATTACK` | 100 | **Attack last** (it ends your turn) |
| `RETREAT` | -1 | Basically never |

This is the whole brain. Read it top to bottom; the logic is:

1. If the engine is asking for our deck (`obs.select is None`), return the 60 cards.
2. Otherwise, score each option.
   - On the **main turn** (`SelectContext.MAIN`), the score encodes our priority order:
     A handful of cards get **special-cased** with much higher scores when they're clearly
     good right now (e.g. attach *Hero's Cape* to the active Pokémon → 2100; only use a
     healing card *when actually damaged*, otherwise 0 so we don't waste it).
   - For every **other** context (forced sub-choices like "pick a Pokémon to put on the
     bench", "discard a card", "yes/no", "pick a number"), we just give a solid positive
     score so the agent always makes a *valid* choice and keeps the game moving.
3. Sort by score, return the top options — always filling up to `minCount`, never going
   over `maxCount`.

<!-- notebook cell 3 -->

```python
def agent(obs_dict: dict) -> list[int]:
    """A simple rule-based Pokémon TCG agent.

    Strategy:
      1. Do all your setup first (Attach -> Evolve -> Play -> Ability)
      2. Attack last
      3. Always make a valid choice for any forced sub-selection
    """
    obs: Observation = to_observation_class(obs_dict)
    if obs.select == None:
        return read_deck_csv()

    select = obs.select
    options = select.option
    context = select.context

    scores = []
    for o in options:
        score = 0

        # 1. Main turn actions: the score IS the priority order
        if context == SelectContext.MAIN:
            if o.type == OptionType.ATTACH:
                score = 1000
                # Attach "Hero's Cape" (ID 1159) to the Active Pokemon only
                card = get_card(obs, o.area, o.index, obs.current.yourIndex)
                if card is not None and card.id == 1159:
                    if o.inPlayArea == AreaType.ACTIVE:
                        score = 2100
                    else:
                        score = 0  # never attach it to the bench
            elif o.type == OptionType.EVOLVE:
                score = 800
            elif o.type == OptionType.PLAY:
                score = 600
                card = get_card(obs, AreaType.HAND, o.index, obs.current.yourIndex)
                if card is not None:
                    # "Jumbo Ice Cream" (1147): heal only when damaged AND 3+ energy
                    if card.id == 1147:
                        active = obs.current.players[obs.current.yourIndex].active
                        if len(active) > 0 and active[0] is not None:
                            pokemon = active[0]
                            if pokemon.hp < pokemon.maxHp and len(pokemon.energies) >= 3:
                                score = 2000
                            else:
                                score = 0
                    # "Cook" (1212): heal only when damaged
                    elif card.id == 1212:
                        active = obs.current.players[obs.current.yourIndex].active
                        if len(active) > 0 and active[0] is not None:
                            pokemon = active[0]
                            if pokemon.hp < pokemon.maxHp:
                                score = 1500
                            else:
                                score = 0
                    # "Cheren" (1224): draw 3 cards
                    elif card.id == 1224:
                        score = 1400
                    # "Battle Cage" (1264): stadium
                    elif card.id == 1264:
                        score = 1300
            elif o.type == OptionType.ABILITY:
                score = 400
            elif o.type == OptionType.ATTACK:
                score = 100
            elif o.type == OptionType.RETREAT:
                score = -1

        # 2. Forced sub-selections: always make a valid, sensible choice
        else:
            score = 2000

            if o.type == OptionType.CARD:
                card = get_card(obs, o.area, o.index, o.playerIndex)
                if card != None:
                    # When searching/evolving, prefer cards in deck/hand
                    if context == SelectContext.EVOLVE or context == SelectContext.TO_BENCH:
                        score += 500

                    if isinstance(card, Pokemon):
                        if o.playerIndex != obs.current.yourIndex:
                            # Targeting an opponent: prefer their active & energy-loaded mons
                            score += 500 if o.area == AreaType.ACTIVE else 100
                            score += len(card.energies) * 50
                        else:
                            # Targeting ourselves: prefer the higher-HP Pokemon
                            score += card.hp

            elif o.type == OptionType.YES:
                score += 100
            elif o.type == OptionType.NUMBER:
                score += o.number

        scores.append(score)

    # Sort options by score, highest first
    sorted_options = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)

    output = []
    for i in range(min(len(sorted_options), select.maxCount)):
        idx = sorted_options[i]
        # Only keep negative-scored options if we still need to reach minCount
        if scores[idx] >= 0 or len(output) < select.minCount:
            output.append(idx)

    return output
```

<!-- notebook cell 4 -->

## Next steps — go dethrone the Crustles 🦀➡️🪦

Here's the asymmetry that made this deck so effective: **Crustle is easy to *play*, but
hard to *play against*.** That's a perfect fit for a simple agent — it gets to be on the
easy side of that matchup.

The reason is Crustle's Ability, **Mysterious Rock Inn**:

> *Prevent all damage done to this Pokémon by attacks from your opponent's Pokémon ex.*

Most strong decks in the meta are built around **Pokémon ex**. Against those, Crustle is
effectively **immune** — and we stack even more durability on top of it. So the leaderboard
filled up with Crustles. I'd love for you all to **wipe them out.**

For readers who don't play the Pokémon TCG, here are the key cards in the deck so you know
what you're up against:

| Card | Type | Why it matters |
|---|---|---|
| **Crustle** (345) | Stage 1, 150 HP | Ability negates *all* damage from opponent **ex** attacks. The wall. |
| **Dwebble** (344) | Basic | Evolves into Crustle (its *Ascension* attack can fetch Crustle straight from the deck). |
| **Hero's Cape** (1159) | Pokémon Tool | +100 HP → a **250 HP** Crustle. |
| **Jumbo Ice Cream** (1147) | Item | Heal 80 if the active mon has 3+ energy. |
| **Cook** (1212) | Supporter | Heal 70. |
| **Battle Cage** (1264) | Stadium | Protects benched Pokémon from opponent attack/ability damage counters. |
| **Cheren** (1224) | Supporter | Draw 3 — keeps the simple engine flowing. |
| **Grow Grass / Mist / Spiky Energy** (18 / 11 / 14) | Special Energy | Extra durability & utility on top of basic Grass energy. |
| **Buddy-Buddy Poffin** (1086) | Item | Search out Basic Pokémon to set up fast. |

**How might you beat it?** A few angles to explore as you build your own deck + agent:
- Attack with **non-ex** Pokémon — the Ability only stops *ex* attackers.
- Look for effects that **ignore Abilities** or hit the **bench** directly.
- Out-tempo it: it heals and walls, but it's **slow**. Race it before the wall sets up.
- Apply effects (poison, special conditions) it has no answer to.

Good luck — and have fun breaking the meta. 🚀

<!-- notebook cell 6 -->

deck.csv

| Count | Card | Type |
|---|---|---|
| 4 | Dwebble | Basic |
| 4 | Crustle | Stage 1 |
| 4 | Buddy-Buddy Poffin | Item |
| 4 | Jumbo Ice Cream | Item |
| 4 | Cook | Supporter |
| 4 | Cheren | Supporter |
| 4 | Battle Cage | Stadium |
| 1 | Hero's Cape | Tool |
| 4 | Grow Grass Energy | Special E |
| 4 | Mist Energy | Special E |
| 4 | Spiky Energy | Special E |
| 19 | Basic {G} Energy | Basic E |
| **60** | **Total** | |

Why Cheren? Cheren's raw power is low, but unlike Lillie it doesn't care much about play order — it's decent whenever you use it. That consistency is why a dumb agent loves it, so it's in the deck.
