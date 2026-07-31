# Recovered v1 teacher agents

> Historical July 2026 report. The `src/kaggle_agents/`, `src/cg/`, teacher
> registry entries, and runner commands described below are no longer active.
> The four strategies that remain are reviewed ordinary policy ports under
> `src/pokemon_tcg_ai/policies/`, not a parallel teacher runtime.

During the archived validation phase, the four reference teachers from the
`v1` branch were available as:

| Registry key | Original package | Deck | Fidelity |
|---|---|---|---|
| `teacher_dragapult` | `kaggle_agents/dragapult_ex` | `dragapult_ex.csv` | exact v1 source |
| `teacher_iono` | `kaggle_agents/iono` | `iono.csv` | exact v1 source |
| `teacher_abomasnow` | `kaggle_agents/mega_abomasnow_ex` | `mega_abomasnow_ex.csv` | exact v1 source |
| `teacher_lucario` | `kaggle_agents/mega_lucario_ex` | `mega_lucario_ex.csv` | exact v1 source |

The source packages live under `src/kaggle_agents/`. Tests pin the SHA-256 of
every `agent.py` to its `v1` version and verify that every adjacent deck
byte-matches the existing file in `configs/decks/`.

## Integration boundary

These teachers are intentionally distinct from the reviewed canonical policy
ports:

- `src/kaggle_agents/` preserves their original rule logic.
- `src/cg/api.py` is a compatibility view aligned to the authoritative CABT
  enums in `pokemon_tcg_ai.cabt_protocol`.
- `teacher_references.py` creates a fresh teacher module per seat and converts
  its returned indices into a recorded canonical `Decision`.
- The teacher receives `ParsedObservation.raw`, the lossless retained wire
  payload. It does not consume the typed strategic representation directly.

This lets the strict runner validate and record the exact teachers without
allowing their legacy API or module-global state into the core architecture.

The old v1 compatibility shim had stale numeric values for several selection
contexts and card areas. Those values caused Dragapult and Iono to address the
wrong zones. The restored shim now has tests proving parity with the canonical
wire protocol; the four teacher source files were not modified.

## Run them

One match uses each teacher's registered deck automatically:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_match.py \
  --p0 teacher_iono --p1 generic \
  --seed 808 --out outputs/match/teacher-iono-vs-generic
```

Gate all four in both seat orders:

```bash
PYTHONPATH=src .venv/bin/python scripts/run_policy_gate.py \
  --policies teacher_abomasnow teacher_dragapult teacher_iono teacher_lucario \
  --seed 808 --out outputs/teacher_gate/paired_808
```

The initial paired gate completed all 8 matches with zero policy failures,
material representation issues, or invalid recorded actions.

Teacher keys can also be passed explicitly to `run_policy_tournament.py` for a
teacher-only or combined round robin. The default tournament remains the eight
promoted canonical policies.
