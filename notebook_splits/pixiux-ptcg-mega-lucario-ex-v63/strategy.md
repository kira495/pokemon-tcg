# Mega Lucario ex — Control-Teched Rule Agent (v63)

> Extracted from `pixiux__ptcg-mega-lucario-ex-v63.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Lucario ex — Control-Teched Rule Agent (v63)

A deterministic, rule-based agent for the **Pokemon TCG AI Battle** competition. This is the
*high-roll* build: v62 plus a **Judge** tech aimed squarely at the one archetype the deck
struggled with — the **Alakazam hand-size control deck**.

**Archetype:** Mega Lucario ex (Fighting) + Makuhita→Hariyama secondary attacker + Solrock/Lunatone
energy engine. The policy scores every legal option per `SelectContext` and picks the best legal action(s).

**Matchup tech (all gated — fires only when the relevant cards are on the opponent's board, so the
core game plan is untouched in every other matchup):**
- *Riolu-kill*: KO the opponent's Riolu to deny their Lucario line (mirror edge).
- *Abomasnow/water (v61)*: KO **Snover** before it evolves into the Fighting-walling Mega Abomasnow,
  and front-load **Hero's Cape** vs water to out-bulk the wall.
- *Psychic line (v62)*: moderate target priority on the **Abra → Kadabra** line.
- **Control tech (new in v63 — the high-roll):** Alakazam's attack places *2 damage counters per
  card in its controller's hand*, so the deck wins by hoarding a huge hand. We add **1 Judge**
  (−1 Poké Pad) and play it **only** when the opponent runs the Psychic engine and is hoarding
  (hand ≥ 6 and bigger than ours) — resetting their hand to 4 guts the combo. Because Lucario
  empties its hand fast, the symmetric reset barely costs us. Validated: **vs the Alakazam bot
  0.675 (v62 0.579, v61 0.537, 240 games — ~3σ)**, with **no measurable cost** in the mirror
  (0.594, identical to v61), dragapult (0.69) or crustle (0.77).

This notebook writes the agent in **plain readable source** (no base64 blob), packages
`submission.tar.gz`, and self-validates.

<!-- notebook cell 2 -->

## 1. The agent — `main.py`
Full, readable source. `%%writefile` saves it for packaging.

<!-- notebook cell 4 -->

## 2. The deck — `deck.csv` / `lucario_deck.csv`
60-card list. v63 swaps 1 Poké Pad for 1 Judge (the anti-control tech).

<!-- notebook cell 6 -->

## 3. Package `submission.tar.gz`
Locate the competition `cg/` package, copy it next to the agent, build the archive.

<!-- notebook cell 8 -->

## 4. Self-validate
Import the agent and confirm it returns a legal 60-card deck.
