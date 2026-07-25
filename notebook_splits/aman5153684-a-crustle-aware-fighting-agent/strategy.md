# Aman5153684  A Crustle Aware Fighting Agent

> Extracted from `aman5153684__a-crustle-aware-fighting-agent.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 2 -->

**The deck at a glance.**
Mega Lucario ex is the win condition: Vacuum Upper for 130+ (scales with Fighting energy in discard) handles damaged targets, Mega Brave for 270 one-shots anything without special protection. The Makuhita/Hariyama line exists entirely to beat Crustle — Hariyama is a non-ex attacker so *Mysterious Rock Inn* doesn't touch it, and 210 damage kills a 150-HP Crustle in one swing. Lunatone's ability (draw 3) is the engine; Solrock can bridge early turns when Lunatone is in play. Four of each search item, three Boss Orders for the Crustle gust, and 14 energy so the discard bonus on Vacuum Upper actually shows up.

<!-- notebook cell 4 -->

**What changed and why.**

*Crustle Boss priority (3200 → 7600).* When Crustle is active and the opponent has any non-Crustle Pokémon on the bench, Boss Orders to expose that target is the *entire gameplan* — not a mild upgrade to a normal Boss play. Scoring it at 3200 made it compete with Carmine and Lillie as if it were a normal turn option. At 7600 it now correctly outbids everything except evolving, which means the turn sequence becomes: Boss → switch Hariyama forward → attach energy → attack. That's the right order.

*Hero Cape vs Crustle.* Mega Lucario ex with Hero Cape is 380 HP and hits for 270 — none of which matters if Crustle's ability cancels the damage. The +200 ex bonus gets replaced with a −200 penalty when Crustle is detected; non-ex targets (Hariyama) gain +350 instead. A 310 HP Hariyama takes four swings to knock out, longer than most games run.

*Bench saturation guard.* Dusk Ball and Poke Pad search the deck for a Pokémon to bench. When all five bench slots are full, there's nowhere to put what they find. Score returns −1 when bench is at capacity.

*Gravity Mountain self-play guard.* If Gravity Mountain is already the active stadium, playing a second copy produces no effect. The engine may still present it as legal — returning −1 prevents the wasted card.

*Setup active logic.* Solrock as an opener only works going second *and* with Lunatone already in hand (otherwise it has no attack). Previously it scored 4 going second regardless of hand. Now it checks both conditions before preferring Solrock over Riolu.
