# Starmie V + Cinderace EX: Behavior Cloning with Systematic Phantom Elimination

> Extracted from `ygkojima__ptcg-strategy-report-v2.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Starmie V + Cinderace EX: Behavior Cloning with Systematic Phantom Elimination

**Author**: Majiro_ns  
**Date**: 2026-07-17  
**Simulation Elo**: 803.6 (rank 1127/5151) [measured]  
**Version**: v2 — revised per scoring criteria (Model 70% / Deck 20% / Report 10%)

---

### Scoring criteria → evidence mapping

| Criterion | Weight | Our primary evidence |
|-----------|--------|---------------------|
| **Model Score** | 70% | BC methodology; 7-defect audit; lethal solver; phantom elimination protocol |
| **Deck Score** | 20% | Starmie+Cinderace design rationale; Alakazam surge data; band-specific matchup |
| **Report Score** | 10% | Executed code; measured tables; honest limitation disclosure |

<!-- notebook cell 2 -->

---
## Cell 0: Environment Noise Floor — The Pre-requisite for Any Stability Claim

**Before evaluating any agent's 'stability', the Elo measurement environment itself must be characterized.**

We measured σ_aa: the Elo variation of the *same* agent submitted twice without any code change.

<!-- notebook cell 4 -->

---
## Chapter 1: Deck Design Concept (Deck Score — 20%)

### Deck: Starmie V + Cinderace EX (dual-axis)

**Starmie V axis** — fast aggressor  
- HP 280 / Gigaton Laser: 200 damage / Water-energy self-sufficient  
- Role: early prize acceleration, tempo pressure

**Cinderace EX axis** — mid-game threat  
- Acrobatics Coin → Rapid Strike Bomb: 180 damage + bench spread  
- Role: secondary pressure from turn 4–5, forces reactive play

**Complementary logic**: Starmie handles tempo; Cinderace handles attrition.

<!-- notebook cell 7 -->

---
## Chapter 2: AI Methodology (Model Score — 70%)

### 2.1 Behavior Cloning Baseline

Yushin was selected as sole teacher based on then-observed rank stability.  
**This selection premise was later invalidated — see Ch3 (phantom 4).**

<!-- notebook cell 9 -->

### 2.2 Prize Difference → Win Rate Calibration [Unique Contribution]

Public implementations (e.g., tientrum) use a fixed coefficient of 1000 for prize difference  
with no documented empirical basis. We replaced this with an empirically measured curve.

<!-- notebook cell 11 -->

### 2.3 Lethal Solver Design (EXP-031 v3) and TIME_BUDGET Analysis

<!-- notebook cell 13 -->

---
## Chapter 3: Experimental Discipline and Phantom Elimination (Model Score — 70%)

**This chapter is the primary differentiator.**  
We do not claim "we won" — we claim "we know exactly why we are at 803.6 and what to fix next."

<!-- notebook cell 15 -->

---
## Chapter 4: Experimental Results and Mechanism (Model Score — 70%)

<!-- notebook cell 17 -->

---
## Chapter 5: Limitations and Agent Stability (Model Score — 70%)

<!-- notebook cell 19 -->

---
*This notebook is the Writeup attachment for the Strategy Category submission.*  
*Cells marked [to measure] or [PENDING] will be updated before the report deadline (2026-09-13).*  
*Agent freeze: 2026-08-16. Improvements after that date cannot alter the submitted agent.*  
*tientrum implementation referenced with attribution: https://www.kaggle.com/code/tientrum/ptcg-ai-strategy-report*
