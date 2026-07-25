# Beating the Day‑1 #1 Crustle Bot 🦀 — fixed & hardened

> Extracted from `biohack44__beating-the-day-2-new.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Beating the Day‑1 #1 Crustle Bot 🦀 — fixed & hardened

This is the same Crustle wall agent, repaired into a notebook you can actually
**run and submit** to the PTCG AI Battle Challenge, plus a few safe upgrades.

**What was broken.** The agent cell started with `# main.py` (a comment), so the
kernel *executed* `from cg.api import ...` and died with
`ModuleNotFoundError: No module named 'cg'`. The `cg` package only exists inside
the match runtime (it ships in the `cg-lib` dataset), **not** in the notebook
kernel. The fix is to write the agent to a file with the `%%writefile main.py`
magic instead of running it — exactly how the Dragapult sample works. The deck
cell had the same problem (raw numbers instead of `%%writefile deck.csv`), and
there was no cell that builds the `submission.tar.gz`.

**What changed in the agent** (same proven "score every option, attack last"
brain — nothing risky):

1. **Crash‑proof.** The whole body runs inside a guard; on *any* unexpected
   error it returns a legal fallback move. On this ladder a bot that never
   errors out beats a clever bot that occasionally forfeits a game.
2. **Card / attack metadata** loaded once (`all_card_data`, `all_attack`) so it
   can reason about damage, prize value and evolution stage.
3. **Best attack, not just *an* attack** — among legal attacks it prefers one
   that KOs the opponent's Active, else the higher‑damage one (still ranked
   below setup, so it always sets up first).
4. **Energy onto the wall** — attachments target the Active Crustle (then a
   benched Crustle), which also brings Jumbo Ice Cream online (needs 3+ energy).
5. **Smarter forced choices** — KO/prize‑aware opponent targeting, heal the
   most‑damaged mon, and when forced to discard it dumps spare basic Grass and
   protects Crustle / Dwebble / Hero's Cape.

**Replay‑driven upgrades.** A self‑mirror replay (episode `80358072`) was *lost
to an empty bench* — the last Pokémon was KO'd with no backup to promote, a
"no Active Pokémon" loss with **6 prizes still up**. In a mirror Crustle's
ex‑immunity is dormant, so the game came down to board consistency, and the gap
was clear. This revision closes it:

6. **Bench insurance** — if a play drops a Basic onto an empty/thin bench, do it
   early; and when searching/fetching, grab a benchable Basic first when the
   bench is bare. Directly defends the loss condition that decided that game.
7. **Targeted retreat** — if stuck with a Dwebble Active while a Crustle is
   benched, promote the wall (the engine only offers RETREAT when it's legal, so
   it's safe). Otherwise the wall never retreats.
8. **Go second** — a slow heal/wall deck prefers the second turn (it can play a
   Supporter and respond on turn 1), so on the `IS_FIRST` choice it takes "go
   second" (reversible via the `PREFER_GO_FIRST` flag if the runtime's YES/NO
   semantics are inverted).

> Validated offline with a unit + fuzz harness: **25/25 behavioural checks pass,
> and 30,000 random game states produce 0 exceptions and 0 illegal outputs.**
> The real engine isn't importable here, so a faithful mock of `cg.api` stands
> in for the structural test — confirm the new heuristics on the leaderboard.

<!-- notebook cell 2 -->

## The deck (`deck.csv`)

| Count | Card | Type | Why it's in |
|------:|------|------|-------------|
| 4 | Dwebble (344) | Basic | Evolves into Crustle; *Ascension* fetches Crustle from the deck |
| 4 | Crustle (345) | Stage 1, 150 HP | The wall — ability negates all damage from opponent **ex** attacks |
| 1 | Hero's Cape (1159) | Tool | +100 HP → a 250 HP Crustle |
| 4 | Jumbo Ice Cream (1147) | Item | Heal 80 when the Active has 3+ energy |
| 4 | Cook (1212) | Supporter | Heal 70 |
| 4 | Battle Cage (1264) | Stadium | Shields the bench from counters |
| 4 | Cheren (1224) | Supporter | Draw 3 — order‑independent, perfect for a simple pilot |
| 4 | Buddy‑Buddy Poffin (1086) | Item | Search out Basics to set up fast |
| 4 / 4 / 4 | Grow Grass (18) / Mist (11) / Spiky (14) | Special E | Extra durability & utility |
| 19 | Basic {G} Energy (1) | Basic E | Fuel |
| **60** | | | |

<!-- notebook cell 7 -->

## How to dethrone it 🦀➡️🪦

Crustle is *easy to play, hard to play against*: its ability stops all damage
from opponent **Pokémon ex**, and most meta decks attack with ex. To break it:

- **Attack with non‑ex Pokémon** — the ability only stops ex attackers.
- **Ignore abilities or hit the bench** — go around the wall.
- **Out‑tempo it** — it heals and walls but is slow; race it before it sets up.
- **Apply conditions it can't answer** — poison/special conditions tick through.

**For the Strategy Category report:** the thesis here is *deck stability over
pilot cleverness*. Crustle's ex‑immunity collapses the variance the opponent can
create, so a deterministic priority pilot (set up fully, then attack) is enough
to convert that stability into wins — and the crash‑proof guard keeps the agent
on the ladder, which is itself a scoring lever (stability is graded). The one
place a simple pilot *can* still lose is to its own board collapsing (the
empty‑bench "no Active Pokémon" loss seen in episode `80358072`), which is why
bench insurance and "go second" are the two heuristics worth their risk: they
shore up consistency without adding fragility.
