# Iwapalace Crustle Wall: Testing a Structural Anti-ex Strategy

> Extracted from `naoto714__crustle-wall-as-a-mega-lucario-counter.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Iwapalace Crustle Wall: Testing a Structural Anti-ex Strategy

<!-- notebook cell 2 -->

## TL;DR

- I submitted a Crustle wall (Iwapalace axis) agent to test a structural hypothesis: Crustle's ability nullifies damage from opposing ex Pokémon attacks, so a well-built Crustle deck should win cleanly against an ex-heavy meta.
- Local Arena showed 84% against the most common public Lucario agents and 100% against other ex-based opponents, which looked compelling given that Mega Lucario ex was 41% of the recent public ladder.
- Public result: submission `53959774`, publicScore **558.3** (down from **961.9** on the previous submission).
- The wall worked exactly as designed when it faced Mega Lucario ex — one clean win with 880 damage dealt and 50 taken. The problem was that the public ladder had more non-ex attackers and Alakazam damage-counter opponents than the local model assumed.
- This submission was an explicit high-variance bet on a single meta read, and the meta did not cooperate. The score regression was expected as a possible outcome.

<!-- notebook cell 3 -->

## What This Deck Does

Crustle's ability makes opposing ex Pokémon deal zero damage to it.
The deck's goal is simple: get Crustle into the Active spot, load it with energy, and heal any damage that does sneak through.
When the opponent's key attacker is an ex Pokémon, the game becomes one-sided.
The opponent can either attack for zero, or spend turns retreating to a non-ex option they may not have built.

The deck does not try to match Mega Lucario ex's damage output. It wins by removing the opponent's win condition, then slowly taking prizes with Crustle's attack.

| Item | Summary |
|---|---|
| Main axis | Crustle wall (Iwapalace) |
| Main Pokémon | Dwebble / Crustle |
| Key support | Jumbo Ice Cream, Cook, Hero's Cape, Buddy-Buddy Poffin, Cheren, Battle Cage |
| Win condition | Crustle outlasts the opponent's ex attackers |
| Target matchup | Mega Lucario ex / ex-heavy decks |
| Accepted risk | Non-ex attackers, damage-counter abilities, and Crustle mirrors are unaffected by the wall |

<!-- notebook cell 4 -->

## Why I Tried This

The previous submission, `hop-alakazam-target-20260622` (`53936323`), reached publicScore **961.9** with a Mega Lucario ex agent.
It closed with a question: when should I stop patching the Mega Lucario plan and try a genuinely different axis?

Looking at the public ladder distribution from the final 49-game window of that submission, Mega Lucario ex was 41% of opponents.
The 6 losses in that matchup all shared a pattern: the opposing Mega Lucario ex was building with Hariyama on the bench as a non-ex pivot, and the agent had no structural answer to a fully set-up Hariyama.

That observation led to the Crustle hypothesis:

> If 41% of the ladder is running a deck built around an ex Pokémon attack, and Crustle makes ex attacks deal zero damage, can I convert that 41% into near-certain wins?

<!-- notebook cell 5 -->

## Local Arena Evidence

All Arena runs used Docker (`docker compose run --rm cabt`) for macOS compatibility.

| Opponent | Win rate | Sample | Notes |
|---|---:|---:|---|
| lucario_search (public notebook, naive) | **84%** | 100 games | Wall nullifies Mega Lucario ex attack; opponent cannot pivot |
| lucario_v3 (public notebook) | **80%** | 100 games | Slightly smarter; still mostly ex attacks |
| crustle_aware_lucario (public notebook) | 46% | 100 games | Recognizes Crustle, pivots to Hariyama (non-ex) immediately |
| anti_wall_lucario (public notebook) | 42% | 100 games | Explicitly built to bypass the wall |
| Dragapult tempo (public notebook) | **100%** | 50 games | ex attacker; wall shuts it down |
| Starmie water (public notebook) | **100%** | 100 games | ex attacker; same story |
| Alakazam rule (local proxy) | 9% | 50 games | Damage counters; bypasses wall entirely |
| Iono (public notebook) | 5% | 50 games | Disruption style; non-ex attackers |

The meta weighting from the previous submission's log (Mega Lucario 41%, Hop 18%, Alakazam 8%, Water 10%, Iono 4%, Crustle mirror 4%) gave a rough expected value that was slightly below the Mega Lucario agent at the time.
The bet was that the public ladder's Lucario agents were predominantly "naive" (ex attacks only), not the pivot-aware variants.

<!-- notebook cell 6 -->

## Public Result

| Field | Value |
|---|---|
| Submission ref | `53959774` |
| Message | `iwapalace-crustle-wall-anti-lucario-20260623` |
| publicScore | **558.3** |
| PUBLIC games | 7 |
| Record | 3-4 |

The 7-game sample is too small to draw reliable conclusions about matchup rates, but the losses tell the same story the local model predicted for non-target matchups.

| Opponent | Result | Read |
|---|---|---|
| Toriitechforge_John (Mega Lucario ex) | **WIN** | 880/50 damage. Wall worked as designed. |
| Maxim (Kyogre, Mega Abomasnow ex) | **WIN** | ex attackers; wall held. |
| Hiroki Maruo (unknown) | **WIN** | Short game, 120/0. Opponent may have had no Active at game start. |
| Team_Rocket (Alakazam, Fezandipiti ex) | **LOSS** | Alakazam uses damage counters, not direct attacks. Wall does not apply. |
| BuffaloMike (Crustle mirror) | **LOSS** | Mirror match; neither side's wall blocks the other. |
| Ykst51 (Ethan's Typhlosion) | **LOSS** | Typhlosion is a non-ex attacker. Took 540 damage through the wall. |
| keito k4 (Abra) | **LOSS** | 2-turn game. Crustle did not evolve in time; something ended the game before setup. |

The wins came against ex-heavy opponents, exactly as the local model predicted.
The losses came from structural blind spots: damage counters, non-ex attackers, and a mirror.

<!-- notebook cell 7 -->

## What Worked

- Against Mega Lucario ex, the wall performed exactly as designed. The 880/50 damage ratio in one game shows what the matchup looks like when the opponent has no non-ex pivot.
- The agent was crash-safe throughout: no errors and no timeouts across all 7 games. The raw-obs fallback that was fixed before submission (`_raw_legal_fallback`) did its job silently.
- The ex-only wins (Abomasnow ex, Mega Lucario ex) confirm the local Arena model was correct for that subset.

<!-- notebook cell 8 -->

## What Did Not Work

- The public meta had more non-ex opponents than assumed. Typhlosion is a non-ex attacker and bypasses the wall completely.
- Alakazam uses damage counters rather than direct attacks, which the wall explicitly does not block. This was a known weakness, but Alakazam appeared in the public games.
- The Crustle mirror matchup has no structural edge for either side.
- The assumption that most public Lucario agents are "naive" (no Hariyama pivot) is unverified. If a significant fraction already run the pivot, the wall loses its main value proposition.
- The score regression from 961.9 to 558.3 reflects the structural trade-off: the wall gains a lot against ex decks but gives up ~30% of the meta (Alakazam, Iono, Hop, non-ex attackers) almost entirely.

<!-- notebook cell 9 -->

## Takeaway

The structural observation was correct. Crustle's wall does neutralize ex-heavy opponents.
The problem was that neutralizing one archetype at 41% meta share is not sufficient when the other 59% includes multiple structural counters.

The core tension is:

> A meta bet that improves one matchup from 70% to 84%+ costs significant ground in the matchups the current agent handles reasonably well.

For this competition, building a hard counter to the most popular deck is tempting but risky unless the target archetype is 60%+ of the ladder. At 41%, a meta-bet submission requires the other matchups to at least be passable, and the Crustle wall gives up Alakazam (8%), Iono (4%), Hop (18%), and any non-ex attacker almost entirely.

The more productive direction is probably to fix the Mega Lucario agent's Hariyama-pivot losses structurally rather than switching the entire axis.

<!-- notebook cell 10 -->

## Next Questions

- What share of public Lucario agents use the Hariyama pivot? If most are still naive ex attackers, a partial Crustle inclusion (different deck structure) might capture some of the wall benefit without giving up the rest.
- Can the two 0-damage losses from the previous Mega Lucario submission (episodes 81293316 and 81303013) be reproduced and fixed? Those games were lost with a working setup, suggesting a logic gap in the current Mega Lucario agent.
- Is there a genuinely new axis (not Crustle, not Lucario) that hits Lucario's Fighting weakness with a fast Basic Psychic attacker? That is the structural angle the current pool is missing.

<!-- notebook cell 11 -->

## Code and Deck

Both files are from the submitted version and are safe to share.
