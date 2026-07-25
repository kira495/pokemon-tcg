# A Sample Archaludon: 75% WR vs my 1300+ Starmie

> Extracted from `masamikobayashi__a-sample-archaludon-75-wr-vs-my-1300-starmie.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# A Sample Archaludon: 75% WR vs my 1300+ Starmie

I'm sharing a simple Archaludon ex / Cinderace rule-based agent for the Pokémon
TCG AI Battle competition.

The deck was inspired by the Archaludon list used by マルヤク出川-san, who
finished 2nd at City League 2026 Season 4, Open League, held at Dragon Star
Nipponbashi 3rd Store on March 19, 2026:

https://players.pokemon-card.com/event/detail/952959/result

The original deck creator also wrote a Japanese note article about this City
League run. I have not read the paid section, but if you want to understand the
real deck and support the original creator, please check it out:

https://note.com/masarusansexy/n/n0da68b578ddc

The basic idea is very straightforward:

* Use Cinderace's Explosiveness to start with Cinderace Active.
* Use Turbo Flare on turn 1 to accelerate Energy to benched Duraludon.
* Evolve into Archaludon ex and use Assemble Alloy to reach 3 Energy.
* Attack mainly with Metal Defender.
* Use Duraludon / Relicanth + Raging Hammer as an alternative line, especially
  when evolving into an ex is not ideal.

I tested this exact public version locally against my 1300+ leaderboard Starmie
/ Froslass submission, and it achieved **74.4% win rate over 1000 games**.
So I think this might actually be pretty strong. lol

One important note: this result is specifically against my Starmie / Froslass
version. Froslass is weak to Metal, so this matchup is probably much better for
Archaludon than other Starmie variants.

I do not guarantee the same win rate against Cinderace-based Starmie or Dusknoir
Bomb-based Starmie lists.

I would like to submit it myself, but my older active submissions are still
performing well, and I do not want to deactivate them under the current latest
two active submissions system.

So if anyone wants to try this agent, I would be very interested to hear how it
performs for you.

If you try this deck, please leave a comment and say something like:

**"I use Arch btw."**

This agent does not use machine learning. It is a simple, readable rule-based
baseline with a coherent game plan, so it may be a good starting point for your
own experiments. Adding learning-based methods, search, or matchup-specific
logic could make it much stronger.

Small disclaimer: I made this public agent in about 3 hours, so there could be
a lot of bugs. Sorry in advance!

## Changelog

**v2 (2026-06-26):** Added Froslass weakness note. "I use Arch btw" meme.

**v5 (2026-06-26):** TO_ACTIVE: prefer Cinderace (retreat cost 0) when promoting after KO. vs Crustle: don't attack into Spike Energy when you can't OHKO — wait to be hit, then Raging Hammer back. vs Crustle: allow Lillie when no energy in hand. Ultra Ball: use when bench is empty to prevent donk loss. vs Hop: Boss Snorlax to remove Extra Helpings (+30), target selection by context. Jumbo Ice Cream logic rewritten with per-matchup HP threshold — heal when HP ≤ N, skip above to preserve Raging Hammer damage. Lucario threshold = 270 (grid searched N=500, 200-280 in steps of 10; 250-270 optimal at 70%). Raging Hammer KO guard refined — allow healing if Metal Defender 220 can KO anyway.

**v6 (2026-06-27):** vs Alakazam: dynamic Ice Cream heal line based on Powerful Hand floor/ceiling estimate from board state; after a planned Active KO, recalculate the ceiling from the remaining bench only. vs Crustle: only skip Raging Hammer in the specific full-HP Duraludon vs Spiky Energy Crustle 345 with 2+ Energy spot, where waiting avoids Spiky recoil and sets up a better counterattack. Added original deck creator's note article link.
