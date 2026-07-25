# ⚡ Pokémon TCG AI Battle — Meta Snapshot: 18 July

> Extracted from `pilkwang__pok-mon-tcg-ai-battle-meta-snapshot-18-july.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# ⚡ Pokémon TCG AI Battle — Meta Snapshot: 18 July

## Spidops and Festival Challenge the Alakazam–Crustle Core

**Field window: July 10–16, 2026**

> Alakazam remained the field center, but the pressure around it changed sharply: Team Rocket Spidops and Festival surged, Crustle lost ground, and Starmie produced the strongest exact-list signal. The week again showed that finding a powerful 60-card list is easier than reproducing the policy that makes it powerful.

<!-- notebook cell 3 -->

## ⚡ This Week in Three Signals

- 📈 **Team Rocket Spidops became a major lane:** its share climbed from 1.4% to 12.3% and finished with a 52.3% score rate.
- 🌿 **Festival arrived with real pressure:** it reached 7.2% share and 58.1% on July 15 before settling at 4.3% and 53.3%.
- ⭐ **Starmie led the exact-list power board:** the leading list reached +198.7 schedule-adjusted strength and 69.3% against high-strength opponents.

**Question of the week:** Can the emerging pressure decks turn strong field lists into reproducible agents, or will mature rule-based references keep winning the policy race?

<!-- notebook cell 5 -->

## 📖 The Week's Story

- 🏛️ **The center held:** Alakazam stayed between 35.7% and 46.4% of the daily field and closed at 39.7% with a near-neutral 50.1% score rate.
- 🧱 **The wall wave receded:** Crustle peaked at 28.0% on July 12, then fell to 19.5% and a 46.7% score rate by July 16.
- 🕸️ **A pressure shell scaled quickly:** Team Rocket Spidops expanded by 10.9 percentage points across the window while remaining above 52% on the final day.
- 🌿 **Festival added a second pressure lane:** it appeared suddenly, peaked at 7.2%, and retained a positive result as the field began adapting.
- 🔄 **Marnie split into different trajectories:** Marnie/Munkidori recovered to 9.9% and 51.8%, while Marnie/Grimmsnarl fell to 1.6% and 44.9%.

> 🧭 **Weekly read:** presence, schedule-adjusted deck power, and policy quality moved together in a few places this week, but not everywhere.

<!-- notebook cell 7 -->

## 🧠 Why The Field Moved

- 🕸️ **Spidops attacked both major pillars.** It scored 54.3% against Alakazam and about 61% against Crustle in the July 16 matrix, giving players a reason to move away from pure wall mirrors.
- 🌿 **Festival punished slower setups.** It scored 53.2% against Alakazam and 60.5% against Crustle, although its small samples against several fringe decks still require caution.
- ⭐ **Starmie created a sharper counter-pressure lane.** It scored 69.1% against Crustle and 87.0% against Spidops on the current day, while losing the larger Alakazam matchup at 40.5%.
- 🏛️ **Alakazam survived through breadth rather than dominance.** It remained slightly favorable into Crustle and clearly favorable into Starmie and Cynthia, but lost to Spidops, Festival, Dragapult, and Marnie/Munkidori.
- 🧱 **Crustle's decline was matchup-shaped, not merely fashionable.** Its largest new pressure lanes were unfavorable, even though it still handled Dragapult well.

These are mechanism-based interpretations of the observed rotation, not claims that a single card or matchup caused the entire field to move.

<!-- notebook cell 9 -->

## ⚔️ Matchup of the Week — The Old Center Meets the New Pressure Lanes

- 🟢 **Spidops found both centers:** 54.3% against Alakazam over 510 games and about 61% against Crustle over 247 games.
- ⭐ **Starmie checked the pressure shell:** 87.0% against Spidops over 46 games and 69.1% against Crustle over 81 games.
- 🏛️ **Alakazam still controlled selected lanes:** 59.5% against Starmie and 63.9% against Cynthia/Gible.
- 🐉 **Dragapult remained strategically awkward:** it beat Alakazam in the observed matrix but lost clearly to Crustle, preserving a rock-paper-scissors shape rather than one universal best deck.
- ⚠️ **Sample size still matters:** Festival versus Starmie was extremely one-sided, but only 26 games were observed.

> 🎯 **Strategic implication:** The current field rewards a portfolio of pressure and counter-pressure plans. Archetype labels alone are not enough; the exact list and the policy must survive the relevant matchup triangle.

<!-- notebook cell 11 -->

## 🌱 Emerging Challenger — Starmie

- ⭐ **Exact-list signal:** deck `c9902f0e` led the current reliable deck table at +198.7 schedule-adjusted strength, with 69.3% against high-strength opponents.
- 📊 **Field confirmation:** Starmie closed the window at 4.5% share and a 55.0% score rate, so the signal was not confined to a single isolated replay.
- ⚔️ **Matchup shape:** the shell pressured Crustle and Spidops strongly but remained vulnerable to the large Alakazam center.
- 🤖 **Policy result:** the best stable reconstructed Starmie pilot reached an 81.1% field-weighted holdout score locally, below the 86.5% Lucario reference and with overlapping uncertainty.
- 🧪 **Research status:** Starmie is the strongest current policy-development target, not a proven replacement for the mature references.

> 🧪 **Evidence status:** Strong deck signal and the most stable new policy candidate in the latest confirmation run. Reference supremacy and exact-panel coverage remain unresolved.

<!-- notebook cell 13 -->

## 🎮 Same Deck, Different Results

- 🎴 **Deck strength and agent strength remain different quantities.** A strong replay list identifies a promising search region, not a ready submission.
- ⭐ **Starmie improved the transfer result.** Pilot p006 retained 81.1% after focused holdout, while p005 fell from 89.2% at selection to 78.1% on confirmation.
- 📉 **The p005 drop is a textbook selection effect.** Choosing the largest score from a wide search overstated its likely repeat performance by 11.1 percentage points.
- 🧩 **Coverage still limits confidence.** The exact selected panel represented 82.8% of current field weight; Marnie/Munkidori, Cynthia/Gible, and Dragapult remained fidelity gaps.
- ⚖️ **The reference intervals overlap the challenger.** The evidence supports continued testing, not a claim that the new policy is already superior.

> 💡 **Bottom line:** deck discovery identifies *what deserves attention*; it does not establish a fixed agent strength by itself.

<!-- notebook cell 14 -->

## 🔬 What The Data Corrected

- 👓 **First impression:** the fastest route appeared to be selecting the highest-scoring Starmie policy from the wide search.
- 🔁 **What confirmation changed:** p005 regressed by 11.1 percentage points, while p006 was lower initially but much more stable.
- 🧭 **What exact binding changed:** apparent panel coverage above 90% fell to 82.8% when the benchmark was tied to the exact pilot builds that actually played.
- ⚖️ **What the references showed:** mature Lucario and Archaludon policies remained competitive or stronger under the same confirmation panel.
- 📌 **Revised conclusion:** publish the best available validated packages only with explicit uncertainty, and keep the next untouched date for a cleaner promotion test.

| Hypothesis | Test | Result | Decision |
|:--|:--|:--|:--|
| The wide-search winner will remain best on confirmation | Re-run Starmie p005 and p006 against a larger exact panel | p005 fell from 89.2% to 78.1%; p006 held near 81.1% | Prefer stability and independent holdout over the selection maximum |
| Nominal archetype coverage is enough | Bind every field row to the exact pilot build used in the benchmark | Validated field weight was 82.8%, not the nominal value above 90% | Use exact-build coverage for all promotion claims |
| The strongest new candidate clearly beats the references | Compare all candidates in the same 2,160-game confirmation run | Lucario led at 86.5%; Starmie p006 reached 81.1% with overlapping intervals | No proven replacement; expose only as an approved current-best challenger |

<!-- notebook cell 15 -->

## 🔭 Next Week Watchlist

1. Check whether Team Rocket Spidops can hold double-digit share once Starmie and Festival receive better pilots.
2. Acquire a faithful Festival policy before treating its field rise as a locally reproducible option.
3. Repair exact-deck Marnie/Munkidori, Cynthia/Gible, and Dragapult pilots to close the remaining 17.2% panel gap.
4. Keep the next daily corpus untouched until candidate and opponent-pilot choices are frozen.
5. Re-test Starmie p006 against the repaired panel; retire p005 unless its policy changes materially.

These are conditional signals to monitor, not point forecasts.

<!-- notebook cell 17 -->

## 🎯 Agent Board

- 🅰️ **Archaludon Metal Tempo:** independent strong-panel leader at 67.9%, with a 58.7% Wilson lower bound and the highest schedule-adjusted rating in the comparison.
- 🅱️ **Great Tusk / Crustle Library-Out:** 57.1% against the same strong panel and the best strategically distinct complement to the Metal-tempo leader.
- 🧩 **Portfolio evidence:** the pair reached a 74.0% opponent-level best-member score; both policies supplied unique matchup edges and no shared tested opponent fell below 50%.
- 🔍 **Why proxy leaders were not selected:** the latest Lucario and Starmie options fell to 41.4% and 21.9% in the independent strong-agent panel despite much stronger proxy scores.
- ⚖️ **Evidence boundary:** the engine does not expose a reproducible seed, so this is independent unpaired confirmation rather than common-random-number evidence.

> 📌 **Evidence rule:** a strong exact list becomes agent-strength evidence only after its policy clears independent holdout, matchup-direction, runtime, and package checks.

<!-- notebook cell 18 -->

## 🎒 Agent Profiles

Two package-validated profiles are available. Profile A is the strongest current independent-panel policy. Profile B is the highest-ranked complement with a different control and library-pressure plan. Selection follows the current agent benchmark and portfolio evidence rather than historical live rating.

Use `AGENT_SELECTION` below to choose one listed profile. Running the notebook writes `submission.tar.gz`.

<!-- notebook cell 21 -->

## 📦 Submission Package

The selected profile is compiled, checked for a 60-card deck and callable agent hook, and packaged with the competition engine files as `submission.tar.gz`.
