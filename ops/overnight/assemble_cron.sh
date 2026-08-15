#!/usr/bin/env bash
# Cron entry point. cwd must be the repo: build_case_bank imports from src and
# the card-db path is relative.
set -Eeuo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
export PATH=/usr/local/bin:/usr/bin:/bin
cd /data/workspace/pokemon
exec /data/venvs/pokemon/bin/python /data/ops/overnight/assemble.py \
  >> /data/results/overnight/assemble.log 2>&1
