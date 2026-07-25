# PTCG AI Battle — Tusk / Crustle / Terrakion v1

> Extracted from `prvsiyan__ptcg-tusk-crustle-terrakion-v1-public.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG AI Battle — Tusk / Crustle / Terrakion v1

## An auditable, public one-card refinement of a Library-Out baseline

This notebook builds **`submission.tar.gz`** inside Kaggle for the Pokémon TCG
AI Battle competition. Its rule policy is reproduced byte-for-byte from
[SOUTA Sakurai's public *Max Elo: 1208* Library-Out notebook](https://www.kaggle.com/code/soutasakurai/max-elo-1208-libraryout-w-crustle-great-tusk).

The only deck change is explicit and small:

| public baseline | this derivative | purpose |
| --- | --- | --- |
| 1 × Jumbo Ice Cream (`1147`) | 1 × Terrakion (`607`) | add a searchable non-rule-box counterattacker without changing the policy architecture |

Terrakion can be found by Fighting Gong and can trade after an opposing KO;
that preserves the original Great Tusk Library-Out / Crustle wall plan while
giving it a second copy of its existing anti-fighting pivot.

### Local diagnostic evidence

All rows are independently seeded, alternating-seat games in the released
official engine. These are development checks, not leaderboard claims.

| opponent | result |
| --- | ---: |
| advanced public Lucario search agent | 41 / 64 wins (64.1%) |
| field-audited Alakazam v8 | 46 / 64 wins (71.9%) |
| search-audited Alakazam v9 | 42 / 64 wins (65.6%) |
| public 1084.5 baseline | 39 / 64 wins (60.9%) |

The final score remains defined only by completed official Kaggle episodes
after the archive is submitted via the competition's **Submit to Competition**
interface.

<!-- notebook cell 3 -->

## Package only the entrypoint, deck, and official competition engine

<!-- notebook cell 5 -->

## Raw-agent official-engine smoke test

<!-- notebook cell 7 -->

## Submission handoff

The reproducible archive is now at **`/kaggle/working/submission.tar.gz`**.
Use the competition page's **Submit to Competition** control to evaluate that
exact Kaggle-generated archive.

### Reproducibility

- byte-identical public-source `main.py`, SHA-256 checked;
- a fully disclosed one-card deck derivation, SHA-256 checked;
- official `cg` engine copied from the competition input;
- archive membership checked before handoff;
- raw-agent official-engine smoke test run in Kaggle;
- no internet, hidden-card information, private weights, or external runtime
  dependencies.
