# Pokémon TCG AI Battle: From Card Stats to Simulated Game Reality

> Extracted from `sonika20000002__pokemon-tcg-analysis.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle: From Card Stats to Simulated Game Reality

**Thesis:** Static card analysis tells you what cards *can* do. Simulation tells you what actually *happens*. This notebook bridges both — deriving strategy from 300 engine-simulated games, not just CSV columns.

### What makes this analysis different
Most analyses compute Damage-per-Energy ratios from a CSV. We go further: we use the competition's **C game engine** to simulate 300 complete games and extract metrics no card-data analysis can produce — energy accumulation curves, prize timing, attack frequency distributions, and turn-resolved game states.

### Sections
1. Data Loading & Setup  
2. **The Prize Race Framework** — why damage threshold matters more than raw DPE  
3. **The One-Shot Economy** — which ex Pokémon does Zacian ex actually one-shot?  
4. **Net Card Investment (NCI)** — a better metric than Damage-per-Energy  
5. **Opening Hand Consistency** — Monte Carlo across 20,000 simulated hands  
6. **Prize Card Variance** — how often do key cards get prized, and what's the impact?  
7. **Empirical Game Statistics** — 300 simulated games, real engine data

<!-- notebook cell 3 -->

---
## Section 2 — The Prize Race Framework

Pokémon TCG is a **prize race**: first to claim 6 prize cards wins. Every card choice should be evaluated through this lens.

The prize math is decisive:  
- **One-shot** a 2-prize ex Pokémon → need **3 attacks** to win  
- **Two-shot** a 2-prize ex Pokémon → need **6 attacks** to win

Doubling your damage doesn't just deal more — it **halves the game length**, cutting your opponent's response window by 50%. This is why raw Damage-per-Energy understates the value of high damage.

<!-- notebook cell 5 -->

---
## Section 3 — The One-Shot Economy

Zacian ex's Slashing Strike deals **210 damage** base, or **260 damage** with Maximum Belt. The question is not "how much damage?" but **"what percentage of competitive ex Pokémon does this actually one-shot?"**

We plot the full HP distribution of all ex and Mega ex Pokémon in the card pool with vertical markers at each damage threshold.

<!-- notebook cell 7 -->

---
## Section 4 — Net Card Investment (NCI): A Better Metric Than DPE

**Damage-per-Energy (DPE)** ignores the cost of *acquiring and fueling* each attack. Palafin ex scores 250 DPE — but that 1 Water energy still needs to come from somewhere, and Palafin requires a Finizen pre-evolution.

We introduce **Net Card Investment (NCI)**: total card slots consumed to fire a competitive attack once:
$$\text{NCI} = \text{Energy in deck} + \text{Search cards needed} + \text{Accel supporters needed}$$

Lower NCI = more deck space left for draw, recovery, and disruption.

<!-- notebook cell 9 -->

---
## Section 5 — Opening Hand Consistency: Monte Carlo Analysis

Deck consistency is about having the right cards in your **opening 7**. We simulate 20,000 hands and measure the probability of key strategic milestones on turns 1 and 2. We also test how sensitive these probabilities are to the number of Zacian ex copies.

<!-- notebook cell 11 -->

---
## Section 6 — Prize Card Variance

In Pokémon TCG, **6 of your 60 cards** are placed face-down as prize cards before the game begins. If a key card is prized, your consistency drops for the entire game. We simulate 50,000 prize distributions and measure the downstream impact on turn-1 attack probability.

<!-- notebook cell 13 -->

---
## Section 7 — Empirical Game Statistics: 300 Engine-Simulated Games

Everything above was derived from card data and probability theory. This section uses the **competition's C game engine** to simulate 300 complete games and reveal what actually happens — energy curves, prize timing, attack frequency, and game length profiles. This data cannot be computed from a CSV.

<!-- notebook cell 16 -->


---
## Conclusion

### Theoretical findings (verified against card data)
| Insight | Finding |
|---|---|
| Prize race framework | One-shotting halves attacks to win (3 vs 6) — cuts opponent response turns 50% |
| One-shot coverage (Basic ex only) | 260 dmg (Slashing Strike + Max Belt) one-shots **87%** of Basic ex Pokémon; base 210 dmg covers **40%** |
| NCI metric | Zacian has the lowest Net Card Investment — Steel Armament self-fuels, freeing ~6 deck slots vs Palafin ex |
| Opener access | **~81%** of openers have Zacian, Ultra Ball, or Cyrano (at least one route to Zacian); ~40% have Zacian directly |
| Prize variance | Prizing 1 Zacian reduces T1 attack rate by ~10–15pp — justifies running 4× copies |

### Empirical findings (300 engine-simulated games)
| Metric | Value |
|---|---|
| Average game length | **9.3 turns** (bimodal: T6 sweeps vs T10 back-and-forth battles) |
| Energy threshold reached | **Turn 6** — avg 2.89 energy, exactly Slashing Strike's 3-energy requirement |
| First prize taken | **Turn 6–7** |
| Primary win condition | **81% no-active** (KO last Pokémon), 19% prizes |
| Engine speed | **56ms per game** — fast enough for MCTS with 600 nodes per decision |

### Why the empirical data validates the strategy
The energy curve confirms Steel Armament's self-search timing: energy reaches the Slashing Strike threshold precisely by turn 6 without any external acceleration. The bimodal game length reflects Zacian's two modes — sweep a poorly set-up opponent in 6 turns, or trade KOs with a well-set-up one in ~10. In both cases, the one-shot coverage (87% of Basic ex at 260 dmg) is the decisive advantage over two-shot strategies.

### The central thesis
> **Strategic simplicity at the deck level enables deeper, more accurate AI search at the agent level.** Zacian ex's self-sufficient energy engine eliminates an entire card category from the decision space — no energy acceleration supporters, no setup sequencing — letting MCTS focus its 1.5-second budget on the decisions that actually determine game outcomes.
