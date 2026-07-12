# ADR-0013: Decision-complete evaluation semantics and R5 operational rules

Status: Accepted (2026-07-12)

Locks the operational rules for the R5 promotion campaign. Changes here bump
`gate_logic_version` and require recalibration before any confirmation run.

## 1. Verified CABT/Kaggle error scoring (evidence, not assumption)

Read from the installed `kaggle_environments` (module 1.30.1, the same code
the competition runs):

- `envs/cabt/cabt.py` interpreter, mid-game error path: when the acting agent
  has status TIMEOUT/ERROR or its action raises, the survivor gets
  `status=DONE, reward=+1` and the game ends.
- `core.py::__loop_through_interpreter`: any agent whose status is
  ERROR/INVALID/TIMEOUT then has its reward overwritten to `None`.

Wire truth: **an opponent-agent error is a candidate win (+1 vs None).** All
46 non-clean games in the R3 interim runs match this exact pattern
(candidate DONE/+1, opponent ERROR/None) — including the 10 games the local
adjudicator labeled `unknown_unclear` and the 24 it labeled the *opponent's*
"pre-error win". The local pre-error board adjudication
(`pX_error_win`/`pre_error_board_margin`/`pre_error_prizes`) is a diagnostic
view and **contradicts Kaggle scoring**; it must never feed the gate.

## 2. Global opponent-error rule (chosen once for iut.v2)

**Verified opponent-agent errors are included in G4 as candidate wins**, with
the distinct result label `opponent_error_win`. This is global to
`gate_logic_version iut.v2` — experiments cannot opt in or out.

Rationale: it is the verified deployment scoring; it is symmetric (both arms
face the same crashy opponents); the distinct label keeps "won by crash"
separable in every report. "Verified" is a wire-pattern check, not a guess:
opponent status ∈ {ERROR, INVALID, TIMEOUT}, candidate status DONE, candidate
reward == 1, opponent reward is None. Anything failing the pattern is NOT an
opponent-error win.

## 3. Decision-complete result semantics (gate_logic_version `iut.v2`)

Per game, exactly one category:

| Category | Definition | G4 treatment |
|---|---|---|
| `clean_win` / `clean_loss` / `draw` | reward-decided | win / loss / non-win game |
| `opponent_error_win` | verified wire pattern (§2) | **candidate win** |
| `candidate_agent_error` | candidate status ∈ {ERROR, INVALID, TIMEOUT} | **candidate loss**, and the run is REJECTED (safety) — infrastructure failure is never the reason for this rejection |
| `infrastructure_invalid` | runner/container/shim error, or any unattributable residue (e.g. missing statuses, unverifiable pattern) | **excluded symmetrically from both arms** |

Invalid-rate rule: if `infrastructure_invalid` games exceed **10% of
scheduled games in any primary stratum in either arm**, the verdict is
`inconclusive` with reason `evaluation_invalid_rate_exceeded` — never a
candidate rejection. This replaces iut.v1's blanket
`runner_error_rate_nonzero` / `unknown_result_rate_too_high` rejections.

## 4. Power is computed at the preregistered minimum worthwhile effect

`research/analysis/power.py` (Step 4) takes the preregistered minimum
worthwhile game-level effect as its effect input. Observed interim estimates
(e.g. the +20.9 aggregate, the +3.6/+5.3 Lucario deltas) appear **only in
sensitivity analysis** and can never replace the target effect to make a
schedule affordable. Candidate and baseline are independent arms (CABT
randomness is not seed-controlled).

## 5. G3 offline-imitation bootstrap (exact specification)

- Resample whole games independently within each primary opponent×seat
  stratum, preserving each stratum's original game count.
- Compute per-context agreement using fixed preregistered stratum weights.
- Interval: percentile 2.5% / 97.5%.
- At least 2,000 valid replicates; deterministic seed derived from
  `(holdout_id, candidate_artifact_hash)`.
- A replicate containing zero decisions for an intended context is invalid
  for that context; if valid replicates fall below 95% for any intended
  context, G3 **fails** with reason `insufficient_bootstrap_support`.
- Decision-level Wilson intervals are prohibited for agreement claims
  (decisions within a game are correlated).

## 6. Mechanical primary-opponent criterion and the frozen decision

Criterion (mechanical, applied at the end of Step 2): an opponent stays
primary iff, after project-owned shim fixes, (a) the infrastructure-invalid
rate is ≤10% in both seats, and (b) opponent-agent errors are confidently
attributable and match Kaggle scoring. Otherwise it becomes diagnostic-only
and every downstream claim narrows accordingly.

Applied to R3 evidence (100 games):

- Infrastructure-invalid rate: **0% in all four opponent×seat strata**.
- Attribution: all 46 opponent-error games **reproduce deterministically**
  by replaying the opponent's final recorded observation through its agent —
  `mega_abomasnow_ex/agent.py:245` (36× AttributeError),
  `mega_abomasnow_ex/agent.py:49` (5× IndexError),
  `mega_lucario_ex/agent.py:70` (5× IndexError). Zero `cg/api.py` (shim)
  frames; no shim defect found, so no shim fix applies. Root cause of the
  `agent.py:49` class: the engine emits select options referencing a discard
  index one past the visible discard array; the reference agents assume
  option validity. The same engine + agent code runs on Kaggle, so the same
  crashes occur there and are scored per §1.
- Kaggle-scoring match: 46/46 wire patterns.

**Decision: `mega_abomasnow_ex` remains primary.** The frozen set is
`{mega_abomasnow_ex, mega_lucario_ex} × {seat0, seat1}` —
`research/configs/promotion/primary_opponent_set_v1.json`, referenced
everywhere by its `content_hash`. Changing the set means re-freezing there,
bumping the artifact version, and invalidating downstream schedule/
calibration artifacts. Reference opponents are never modified to improve
clean yield.

## 7. Exposure preflight before holdout spending

Before a sealed holdout is generated (Step 6), a development-trace exposure
preflight runs over dev-tier TraceV2 (`policy_handled_by`). It is advisory —
the live exposure gate after G3 remains authoritative — but it **blocks
holdout generation** when the frozen candidate clearly misses any floor:
≥20% of non-forced decisions, ≥80% of games, ≥10% per primary stratum, or
the strategic-context composition rule (≥1 strategic context from
{main, promote, search_pick, discard, energy_discard} passing G2+G3-dev, and
strategic contexts ≥50% of learned-head decisions). `choose_prize` and
`other` are never routed.

## 8. Ledger discipline

All committed ledgers go through `research/records/ledger.py`: exclusive
lock → duplicate/conflict check while locked → `O_APPEND` write → flush +
`fsync`. Identical key re-appends are no-ops; same key with different
content hard-fails. Append-only files are never rewritten or renamed.

- `confirmation_attempts.jsonl` is **authoritative**: every confirmation
  verdict (promoted / rejected / inconclusive), keyed by run id, carrying
  candidate/baseline/compat/calibration/gate-version/result hashes.
- `promotions.jsonl` is a **materialized subset** (promoted only);
  `scripts/reconcile_ledgers.py` repairs a crash between the two appends and
  hard-fails on a promotions entry with no authoritative counterpart.
- `holdout_ledger.jsonl`: `started`/`completed` events; holdout data access
  begins only after `started` is fsynced; a `started` without `completed`
  burns the holdout; every `holdout_id` is globally single-use; every
  candidate artifact hash gets at most one sealed-holdout evaluation.
- `validation_consultations.jsonl`: every validation-tier (dragapult)
  consultation, so repeated use is visible, not hidden model selection.
- `locked_test_ledger.jsonl`: unchanged budget (~5–6 iono consultations).
