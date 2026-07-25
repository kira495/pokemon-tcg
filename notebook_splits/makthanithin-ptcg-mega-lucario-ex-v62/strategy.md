# Mega Lucario ex — Psychic-Aware Rule Agent (v62)

> Extracted from `makthanithin__ptcg-mega-lucario-ex-v62.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Mega Lucario ex — Psychic-Aware Rule Agent (v62)

A deterministic, rule-based agent for the **Pokemon TCG AI Battle** competition.

**Archetype:** Mega Lucario ex (Fighting) with a Makuhita→Hariyama secondary attacker and
a Solrock/Lunatone energy-acceleration engine. The policy scores every legal option per
`SelectContext` and picks the highest-ranked legal action(s).

**Key ideas**
- Multi-KO attack planner (`_plan_attack`) accounting for weakness, resistance, Boss's Orders
  gusting, Switch, and lethal on prizes.
- *Crustle-aware*: Mega Lucario does 0 to opponent Crustle; we preserve Hariyama vs the Dwebble/Crustle axis.
- *Riolu-kill mirror edge*: prioritise KOing the opponent's Riolu to deny their Lucario line.
- *Abomasnow/water tech (v61)*: KO **Snover** before it evolves into the Fighting-walling Mega Abomasnow
  (`target_score +950`), and front-load **Hero's Cape** vs water to out-bulk the wall.
- **Psychic/Alakazam tech (new in v62)**: Mega Lucario is x2 weak to Psychic, so Alakazam is the
  hardest counter. We add a *moderate* target priority on the **Abra → Kadabra** line
  (`+400`) to deny the Alakazam evolution before it comes online. The value is deliberately
  moderate (a sweep showed high values over-commit and skip more valuable KOs).
- Per-turn state reset so the global policy state never leaks across turns or games.

**Design note — all matchup tech is gated.** The Snover/water and Abra/Kadabra boosts only fire
when those cards (which exist only in the Abomasnow and Alakazam archetypes) are on the opponent's
board. So v62 plays **identically to v61** in every other matchup, and is a strict, zero-downside
increment on the two hardest counters.

This notebook writes the agent files in **plain readable source** (no base64 blob), packages
`submission.tar.gz`, and self-validates by importing the agent and running deck selection.

<!-- notebook cell 2 -->

## 1. The agent — `main.py`
Full, readable source. The `%%writefile` magic saves it to the working directory for packaging.

<!-- notebook cell 4 -->

## 2. The deck — `deck.csv` / `lucario_deck.csv`
60-card decklist (unchanged from v61). Written readably, then expanded to the two CSV files.

<!-- notebook cell 6 -->

## 3. Package `submission.tar.gz`
Locate the competition `cg/` simulator package, copy it next to the agent, and build the archive.

<!-- notebook cell 8 -->

## 4. Self-validate
Import the agent and confirm it returns a legal 60-card deck for the initial selection observation.
