# ⚡ Pokémon TCG AI Battle: Meta Snapshot 06-29

> Extracted from `makthanithin__pok-mon-tcg-ai-battle-meta-snapshot-06-29.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# ⚡ Pokémon TCG AI Battle: Meta Snapshot 06-29

## 🔎 Quick Read

📈 **Metal tempo is the cleanest rising pressure.** Archaludon rose sharply in field share while keeping one of the strongest score rates among high-volume archetypes. The current field is no longer solved by asking only whether a Lucario list is playable.

🌊 **Starmie and Hop/Trevenant remain mandatory stress tests.** They explain why several locally comfortable Fighting-shell ideas collapse when the live ladder changes shape.

✅ **The cleanest local challenger pair is A/B:** A is an Archaludon metal-tempo candidate; B is an Alakazam/Dunsparce complement. They pass the local hold-period and pair-complement gates better than the refreshed public/reference candidates in this run.

⚠️ **The honest caveat:** the pair is still `NEED_MORE_DATA` at the live-reference gate. This notebook exposes it as a **user-approved challenger**, not as a fully proven replacement. The compromise is explicit: use it when you want to test the best current local/holdout read against the live ladder.

<!-- notebook cell 3 -->

## 🧾 Evidence Ledger

| Signal | Evidence | Strategic meaning | Decision impact |
|---|---:|---|---|
| 📈 Metal tempo rise | Archaludon jumped to a major field share while scoring above 60% | The ladder is rewarding durable, fast pressure | Keep an Archaludon challenger in the portfolio |
| 🌊 Tempo stress | Starmie and Hop/Trevenant remain high-share pressure points | Slow setup and generic Fighting pilots are fragile | Benchmark panels must include both |
| ✅ Best eligible A/B pair | Pair held score `0.772`, mean best score rate `0.875` | The two candidates cover different failure modes | A/B is the current challenger pair |
| ⚠️ Live-reference gate | Final status remains `NEED_MORE_DATA` | Local edge is promising but not live-proven | Treat the notebook as a deliberate challenger, not a victory lap |
| 🎯 Selector action | Choose A or B in the visible selector cell | One notebook can build either submission payload | Run once per profile if testing both slots |

<!-- notebook cell 4 -->

## 📊 1. Field Shape

The field is not simply one dominant deck. Alakazam/Dunsparce, Lucario, Hop/Trevenant, Archaludon, and Starmie all matter, but their conversion rates differ sharply.

📈 **Archaludon is the standout high-volume pressure.** It has enough usage to matter and enough score rate to demand an answer.

⚠️ **Lucario is common but not self-justifying.** The shell appears often, but generic field performance is weak. Pilot quality and matchup targeting decide whether it works.

<!-- notebook cell 6 -->

## 📈 2. Meta Movement

The movement chart is the reason this snapshot changed direction. The safest old comfort zone was Lucario, but the largest useful trend is metal tempo.

📈 **Rising pressure:** Archaludon is the main mover; Starmie is the second pressure point.

🧪 **Watch queue:** small high-score clusters are not submissions yet, but they are future stress-pilot candidates.

<!-- notebook cell 8 -->

## 🧪 3. Challenger Benchmark

The current workflow screened public examples, previous references, internal deck-search variants, and repaired pilot candidates. The result is not a blind local win-rate table: candidates are filtered through field coverage, held-out validation, winner-curse protection, and local-live gap checks.

✅ **A / Archaludon** is the strongest eligible metal-tempo challenger after the high raw-score but under-covered Archaludon variant is held back.

🧠 **B / Alakazam-Dunsparce** is the strongest eligible complement. It does not merely duplicate A's matchup profile, which is why it survives as the second portfolio profile.

⚠️ **Several attractive public/reference candidates are not selected.** Some looked decent in the screen but failed held-out edge, coverage, or debias checks.

<!-- notebook cell 10 -->

## 🎯 4. Portfolio Logic

A/B is not chosen as two separate leaderboard guesses. The pair is chosen because the second profile should win different slices when the first profile fails.

✅ **Best eligible pair:** Archaludon metal tempo + Alakazam/Dunsparce complement.

⚠️ **The raw highest pair is not used** when one member fails coverage/gap gates. That guard is intentional; otherwise the notebook would repeat the earlier mistake of promoting a tempting but under-validated result.

<!-- notebook cell 12 -->

## 🃏 5. Candidate Profiles And Deck Signatures

The two profiles are intentionally different.

🛡️📈 **A / Archaludon Metal Tempo** tries to turn the field's current pressure signal into a direct challenger. Its game plan is early acceleration, durable Metal bodies, and pressure that punishes slow setup.

🧠🎯 **B / Alakazam-Dunsparce Complement** keeps a different axis: hand-size scaling, draw loops, and Psychic pressure. It is here because the two-submission game rewards decorrelated failure modes.

<!-- notebook cell 14 -->

## ⚠️ 6. Confidence Boundary

This is the important part.

✅ The A/B pair is the best current **local/holdout challenger** under the refreshed benchmark.

⚠️ It is **not** a fully live-proven replacement. The final promotion decision is still `NEED_MORE_DATA` because the live-reference gate is provisional.

🎯 The compromise is deliberate: this snapshot can build A or B for a live challenger run after user approval. If the goal is zero-compromise submission safety, the correct next action is a wider panel with more high-fidelity stress pilots, not pretending the local edge is already final.

<!-- notebook cell 16 -->

## 🎛️ 7. Profile Selection

Use the visible selector below. Running the notebook writes `submission.tar.gz` for the selected profile.

- 🛡️📈 **A** is the primary Archaludon metal-tempo challenger.
- 🧠🎯 **B** is the Alakazam/Dunsparce complement for the second portfolio slot.

Default is **A** because it is the stronger first challenger in the current eligible pair. To test the full two-agent portfolio, run one version with A and another version with B.

<!-- notebook cell 20 -->

## 🧭 Final Reading

📈 **Development direction:** metal tempo is the cleanest rising pressure, and A is the direct test of that read.

🧠 **Portfolio hedge:** B is not just a backup; it is a different strategic axis that reduces duplicated failure modes.

⚠️ **Boundary:** A/B is a challenger pair under user-approved compromise, not a certified final answer. If live results underperform, the next fix is not random constant tuning; it is stronger pilot coverage, wider reference extraction, and another held-out benchmark.
