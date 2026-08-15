# kira overnight shadow — launcher spec

Vultr and kira shadow **disjoint dates** so the pooled morning corpus is not
double-counting the same trajectories. Kira's 12 dates are the tail of the
corpus; `2026-08-02` is deliberately shared with vultr so the morning report can
row-diff one date across boxes and prove the two agree.

## Inputs (in this branch)

- `ops/overnight/shadow_sample_kira/` — 13 sample shards, 1,833 trajectories,
  ~140k decisions. Copy to `/mnt/HC_Volume_106620528/shadow_sample_kira/`.
- `ops/overnight/run_shadow.py` — parametrized: `--lake-root --sample-root
  --out --report-out --shadow-version --git-sha`. Stamps `git_sha` into every
  row, and writes its report **inside** the out tree instead of clobbering the
  parent.

## Run

```bash
cd <repo>                      # cwd must be the repo: the card-db path is relative
git checkout 40fc94a5c49a999141f1d68f86705638fe7ea1ed   # same sha vultr pins
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
PYTHONPATH=src python /path/to/run_shadow.py \
  --workers 7 \
  --lake-root /mnt/HC_Volume_106620528/pokemon-replay-lake/lake/replay-lake.v2/tables \
  --sample-root /mnt/HC_Volume_106620528/shadow_sample_kira \
  --out /mnt/HC_Volume_106620528/pokemon-replay-lake/shadow-overnight/kira-40fc94a
```

Output must land under
`/mnt/HC_Volume_106620528/pokemon-replay-lake/shadow-overnight/` — vultr
**pulls** from there at assembly time; kira does not push.

## Notes

- `run_shadow.py` skips a date whose output parquet already exists, so it is
  resumable: re-run the identical command after any kill.
- Worker RSS is 1.6–3.2 GB. On an 8-core box 7 workers is the ceiling; drop to
  5 if available memory goes under 8 GB.
- One date is ~11k decisions here and costs roughly 0.4–0.9 core-seconds per
  decision depending on contention, so budget ~1.5–3 h per date-batch and do
  not set a stall watchdog under 3 h.
- Pin the same sha as vultr (`40fc94a`, the search-enable commit). A different
  sha is not fatal — rows carry `git_sha` and the morning analysis groups by it
  — but it means the two boxes are not measuring the same heuristic.
