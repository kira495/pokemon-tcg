# PKA — Strategy Report (Pokémon TCG AI Battle Challenge)

> Extracted from `pka-strategy-report-pokemon-tcg-ai-battle.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PKA — Strategy Report (Pokémon TCG AI Battle Challenge)

**Team:** lev-76 · **Track:** Strategy / report · **Engine:** organizer `cg` (1267
cards, 1556 attacks) · **Agent:** `agent/main.py` (`agent(obs) -> list[int]`).

This report documents the agent's strategy, deck design, and the measured,
data-driven process that produced them. Everything here is reproducible from the
repository (`tools/`), and every claim is backed by self-play measurement.

---

## 1. Agent architecture (decision engine)

The agent is **not** a hand-written heuristic at the top level — the heuristic
plateaued (~660–673 leaderboard rating, confirmed from match history). The
shipped decision policy is a **determinized Monte-Carlo search** over the
engine's own forward model (`api.search_begin/step/end`):

1. At every main-phase decision it samples `PKA_DETERM` hidden-information worlds
   — our deck/prizes are reconstructed exactly from the known decklist minus the
   visible cards; the opponent's deck is filled from an **inferred meta
   archetype** (Section 4).
2. For each legal option it rolls out the rest of the turn(s) inside the search
   sandbox and scores the resulting position with a **prize-dominated
   evaluation** (`100000·(opp_prizes − my_prizes)` + board terms).
3. Averaging each option's value across the sampled worlds cancels the
   hidden-card noise that makes naive single-world search *worse* than a
   heuristic. This is the first configuration measured to beat the heuristic
   (~56% head-to-head) and is what ships.

Because the search uses the **real engine** as its model, it evaluates
conditional and complex effects correctly (e.g. damage that scales, spread,
self-discard) — so the deck is not constrained to "flat-damage, heuristic-
friendly" cards.

**Stability.** Every decision is wrapped so any unexpected state falls back to a
**legal random move**; the search is budget-capped (`PKA_TIME_BUDGET`, ~0.3 s/
decision measured) and degrades to the heuristic on any error or overrun. The
agent has never crashed in self-play or on the ladder (a crash counts as a
loss). Validation episodes pass; the agent completes 100% of games.

## 2. Card model layer (`agent/cards.py`)

Every usable card is turned into a typed object: a `Card` subclass per type
(`PokemonCard`/`ItemCard`/`ToolCard`/`SupporterCard`/`StadiumCard`/Basic &
SpecialEnergy), each card's text parsed into a structured set of `Effect` tags
(draw, search, heal, gust, energy-accel, status, damage-counter, …; 879/1267
cards carry ≥1 tag). It provides:

- `evaluate()` — a programmatic value score per card (HP, attack efficiency,
  effect richness, prize liability);
- `is_playable(state)` — per-turn legality (one Supporter/Stadium/Energy, a free
  Pokémon for a Tool, an evolution's pre-evolution in play, an attack's energy);
- `AttackModel.effective_damage(...)` — Weakness ×2, Resistance −30, tool bonus.

This layer powers deck analysis (`tools/evaluate_cards.py` scores all 1267) and
keeps card reasoning in one place.

## 3. Deck design — Dragapult ex spread (8 Energy)

The current deck is a **Dragapult ex** spread/snipe deck, chosen deliberately
over a single-target beatdown:

| Role | Cards |
|---|---|
| Attacker line | Dreepy ×4 → Drakloak ×4 → **Dragapult ex ×4** (Rare Candy ×4) |
| Basic bodies | Munkidori ×4 (lifts the Basic count → ~19% mulligan) |
| Search / setup | Buddy-Buddy Poffin ×4, Ultra Ball ×4, Energy Search ×2, Pokégear ×1 |
| Draw / disruption | Lillie's Determination ×4, Cheren ×3, Carmine ×3, Judge ×2, Cyrano ×2 |
| Recovery | Night Stretcher ×3 |
| ACE SPEC | **Energy Search Pro ×1** |
| Energy (8) | Basic {P} ×4, Basic {R} ×4 |

**Win condition.** Dragapult ex's **Phantom Dive** does 200 to the Active *and*
places **6 damage counters anywhere** on the opponent's Bench. This sets up
multi-prize turns: soften two benched threats, then **Boss's Orders** drags one
into the Active and a follow-up Phantom Dive (or the residual counters) knocks it
out. The plan takes prizes in **clusters**, unlike a one-big-hit beatdown.

**Why 8 Energy (a hard design constraint we kept).** Phantom Dive costs only
`{R}{P}`, so a thin two-type count suffices; `Night Stretcher` recycles spent
Energy and the deck never floods. 8 Energy maximizes non-Energy density
(consistency) — the deck is ~87% action cards.

**Key design lessons (each measured, not assumed):**

- **Two-type consistency was the real bottleneck.** 4 {R}/4 {P} did not reliably
  yield *one of each* for Phantom Dive, so Dragapult missed attacks and lost the
  race. Switching the ACE SPEC from Maximum Belt to **Energy Search Pro** (fetch
  Basic Energy of *different types* in one card) lifted the hardest matchups by
  +16–17 percentage points (vs Mega Lucario 50→67%, vs Mega Absol 46→62%).
  Belt's +50 never one-shot a 340-HP Mega anyway; attacking *every* turn matters
  more.
- **The agent punishes "clever" self-sacrifice.** A Dusknoir line (Cursed Blast:
  130 free damage but it knocks itself out) was rejected — the prize it concedes
  outweighs the reach in this engine.

## 4. Opponent model (`agent/meta_decks.py`)

Built from public June-2026 "Mega Evolution" meta coverage, with every card
resolved to a concrete in-pool ID (web content treated as untrusted — only names
used). It holds **signatures** (key Pokémon per archetype: Mega Lucario,
Dragapult, Greninja, N's Zoroark, Raging Bolt, Mega Lopunny, Mega Absol) and a
representative 60-card list each. `classify(seen_ids)` infers the opponent's
archetype from revealed cards; the matching list fills hidden cards for the
search so it plans against a *realistic* opponent rather than generic energy.

## 5. Decision logic tuned to the deck

The search drives main-phase choices, but **sub-selections** (placing counters,
gusting, promoting, searching) are decided directly. Two fixes were decisive for
the spread plan:

- **Damage-counter targeting.** Phantom Dive's 6 counters arrive as repeated
  single-target selections with no `cardId`; we resolve each to its board
  Pokémon (`_resolve_pokemon`) and **concentrate on the most valuable opponent
  we can knock out** (prefer ex, lowest remaining HP) so counters convert into
  prizes instead of being smeared across the bench.
- **Maximize offensive counts** (place *all* available damage counters), gust
  the highest-value/lowest-HP target, fetch/keep Energy when scarce.

## 6. Measured performance

Self-play, sides swapped, with the **search agent** (heuristic dropped):

| Opponent archetype | Win rate |
|---|---:|
| Mega Lucario | ~67% |
| Dragapult (mirror) | ~71% |
| Mega Absol | ~62% |

All games run to completion; ~100% vs a random baseline. The full pipeline —
loss-cause diagnostics (`tools/diagnose.py`), card evaluation
(`tools/evaluate_cards.py`), self-play (`tools/selfplay.py`) and the search-agent
A/B harness — is in the repository.

## 7. Research: learned evaluation (honest negative results)

We built a full AlphaZero-style loop (per-option policy + value nets trained on
the search's own self-play distribution, exported to dependency-free Python).
**Honest finding:** a learned value net is a *worse* search-leaf evaluator than
the hand-tuned prize-dominated proxy (44% vs 56% vs the heuristic), and a
distilled policy ties the search teacher but the coarse per-option features cap
it (~58% top-1) — beating the proxy needs a richer representation and several
self-play iterations. The infrastructure ships **gated off** (`PKA_VALUENET=0`,
`PKA_POLICY=0`) so it can never regress the agent, and remains the basis for
future iteration.

---

### Summary

A search-driven (not heuristic) agent over the engine's forward model, a thin
**8-Energy Dragapult ex spread** deck whose every card earns its slot, and a
decision layer tuned so the spread converts into prizes. Stability is guaranteed
by a legal-move fallback and a time budget; deck and logic decisions are all
backed by self-play measurement rather than intuition.
