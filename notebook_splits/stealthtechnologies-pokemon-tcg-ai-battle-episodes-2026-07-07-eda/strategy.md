# Pokémon TCG — Episode Replay EDA

> Extracted from `stealthtechnologies__pokemon-tcg-ai-battle-episodes-2026-07-07-eda.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG — Episode Replay EDA 
### Extensive exploratory analysis of a large dataset of game replays

This notebook ingests a directory of **episode replay JSON files** produced by the
 Pokémon-TCG battle simulator and mines **every insight it can**
about the games, the agents, and the cards in play. It is built to scale to **thousands of
files** — it globs the whole folder, streams one file at a time, and every table/chart
recomputes from whatever replays are present.

**What each JSON is:** one full episode (a single game between two agents). Top-level keys:
`configuration, info, rewards, statuses, steps, …`. The substance is `steps` — a list of
`[player0_state, player1_state]` snapshots. Each player state has an `observation` with:

| field | meaning |
|---|---|
| `current` | full board state from that player's perspective (`players`, `turn`, `firstPlayer`, `stadium`, `yourIndex`, …) |
| `logs` | chronological game events that happened (typed integer event codes) |
| `select` | the legal options the player was asked to choose from |
| `action` | the indices the player actually chose |

Top-level `rewards` = `[reward_player0, reward_player1]` (`+1` win, `−1` loss, `0` draw);
`info.Agents` / `info.TeamNames` name the two competitors.

**Decoded event (`logs[i].type`) codes** — inferred empirically from field signatures & card
categories (the engine docs are gated, so these were reverse-engineered and validated
against the card database):

| code | meaning | key fields |
|---|---|---|
| 0 | turn/draw phase marker | playerIndex |
| 1 | setup: has-basic-Pokémon check (mulligan) | hasBasicPokemon |
| 2,3 | phase markers | playerIndex |
| 4 | card revealed / placed into play | cardId, serial |
| 5 | turn marker | playerIndex |
| 6 | **move a (visible) card** between zones | fromArea→toArea, cardId |
| 7 | move a **hidden** card | fromArea→toArea |
| 8 | **switch** active ↔ bench (retreat/gust) | cardIdActive, cardIdBench |
| 10 | **play a Trainer/Item** | cardId |
| 11 | **attach Energy** | cardId(energy) → cardIdTarget |
| 12 | **evolve** Pokémon | cardId(evo) → cardIdTarget |
| 15 | **declare an attack** | attackId, cardId(attacker) |
| 16 | **HP change** — `value<0` = damage, `value>0` = heal | value, putDamageCounter |
| 21 | KO / special-condition event | isRecover |

Throughout, the two competitors are referred to neutrally as **Player 0** and **Player 1**
(their seat / listing order). Where it adds signal, results are also broken down by the
**agent name** and by **who went first**.

<!-- notebook cell 2 -->

## 1 · Setup & configuration

<!-- notebook cell 4 -->

## 2 · Card database
Map every `cardId` → name, type, HP. Used everywhere to turn raw IDs into readable cards.

<!-- notebook cell 6 -->

## 3 · Episode parser
One pass per file produces (a) a **per-game summary row** and (b) a flat **event stream**.
Everything is split symmetrically between **Player 0** and **Player 1** (by seat). The parser
is defensive (bad files are skipped and reported) and memory-light (one file at a time), so
it scales cleanly to thousands of replays.

<!-- notebook cell 8 -->

### 3.1 · Run the parser over every file

<!-- notebook cell 10 -->

## 4 · Dataset overview & data quality

<!-- notebook cell 12 -->

## 5 · Match outcomes & the first-player edge
How games end across the dataset — win/loss/draw balance, and whether the seat that goes
**first** has an advantage (a well-known factor in Pokémon TCG).

<!-- notebook cell 14 -->

## 6 · Agent leaderboard
Every agent that appears in the dataset, ranked by win rate (min-games filtered).

<!-- notebook cell 16 -->

## 7 · Game length & tempo
How long games run, in engine steps and in game turns.

<!-- notebook cell 18 -->

## 8 · Card usage across the whole dataset
The most-played cards and the category mix, aggregated over every game and both players.

<!-- notebook cell 20 -->

## 9 · Deck / archetype signatures per agent
For the most active agents, the cards that most distinguish their play — a quick read on the
archetypes present in the dataset.

<!-- notebook cell 22 -->

## 10 · Prize race over time
Reconstructs each player's **prizes-taken timeline** for sample games, showing when the
lead is built and the game turns decisive.

<!-- notebook cell 24 -->

## 11 · Damage analysis
Type-16 events are HP changes (`value < 0` = damage). We aggregate damage output per side
and the distribution of individual hit sizes.

<!-- notebook cell 26 -->

### 11.1 · Which Pokémon absorb the most damage
Pokémon receiving the most damage events — the frontline / attack magnets of the format.

<!-- notebook cell 28 -->

## 12 · Attack usage
Most-declared attacks (type 15) across the dataset, grouped by the attacking card.

<!-- notebook cell 30 -->

## 13 · Energy economy
Energy attachment (type 11) — total volume and the **turn** each attach lands, a proxy for
how fast decks power up their attackers.

<!-- notebook cell 32 -->

## 14 · Openers & setup
Mulligan / has-basic checks (type 1) and how fast the board develops early.

<!-- notebook cell 34 -->

## 15 · Special conditions
How often Pokémon are asleep / poisoned / burned / confused / paralyzed across board snapshots.

<!-- notebook cell 36 -->

## 16 · Trainer / Item usage
The support engine — which Trainers/Items are played most across the dataset.

<!-- notebook cell 38 -->

## 17 · Board-state trajectories
Average hand size, bench size and deck count over the game — reveals flooding, board
presence, and deck-out risk.

<!-- notebook cell 40 -->

## 18 · Automated insight summary
A read-out of the strongest signals in the corpus. Re-run after adding more replays — the
numbers below update to whatever the dataset says.

<!-- notebook cell 42 -->

## 19 · Export tidy tables
Persist the parsed data so downstream analysis (BC/RL/IL, dashboards) can reuse it without re-parsing.
