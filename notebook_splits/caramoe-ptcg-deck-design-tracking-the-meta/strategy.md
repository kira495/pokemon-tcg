# Caramoe  Ptcg Deck Design Tracking The Meta

> Extracted from `caramoe__ptcg-deck-design-tracking-the-meta.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

Why I made this

I wanted to pick a deck based on the replay data. Noting crustle, a deck can win big on day one just because nobody has adapted to it yet, so I just put a few days side by side to see which archetypes actually hold up once the field starts countering them and I thought it'd be helpful to have a tool that would track top persisting decks for the rest of the comp. 

What it does

It reads several daily episode datasets at once, pulls both decklists out of every clean
game, groups them into archetypes by their defining Pokemon, and prints win percentage and
field share per archetype, per day. Card names come from the cg library.

How to use it

Attach the cg-lib dataset plus one or more daily episode datasets named
pokemon-tcg-ai-battle-episodes-2026-MM-DD (more days for a clearer trend) as inputs.
Lower MAX_PER_DAY if you hit a memory limit; a random subset still gives reliable rates.
In the output table, each row is an archetype, each column a day, showing win percent with
field share in parentheses. For example, 62% (21%) means it won 62 percent of its games
that day and was 21 percent of the field. A dash means it didn't appear.

If a deck...
Holds or climbs while spreading: it's durable. The field is trying to beat it and
failing.
Spike then fade: strong early, eroding as counters arrive. A trap.
Late riser: climbing in both share and win rate later on, often a counter deck.


Caveats

Win percent is within the curated top-episode set, so read it as "trades well against strong
decks," not an absolute win rate. Archetypes merge tech variants of the same core. Rare decks
have noisy rates. Only clean games where both agents finished DONE are counted.
