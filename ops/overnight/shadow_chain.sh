#!/usr/bin/env bash
# Walk the tier trees in order: general -> strong -> weak.
#
# general first because it is the unbiased slice the morning pooled numbers
# rest on; strong and weak are enrichments and are the ones to lose if the
# night is cut short.
set -Eeuo pipefail

SHA=${SHA:?set SHA}
TREE=${TREE:-/data/workspace/shadow-v1-pin}
VER=${VER:-v1}
BASE=${BASE:-/data/lake/shadow-overnight/$VER-$SHA}
SAMPLES=${SAMPLES:-/data/lake/shadow_sample_v2}
CPUS=${CPUS:-0-19}
WORKERS=${WORKERS:-16}

mkdir -p /data/results/overnight "$BASE"
echo "[$(date -Is)] chain start sha=$SHA tree=$TREE base=$BASE" \
  >> /data/results/overnight_status.txt

cd "$TREE"
for tier in general strong weak; do
  echo "[$(date -Is)] chain -> $tier" >> /data/results/overnight_status.txt
  TREE="$TREE" TIER="$tier" \
  SAMPLE_ROOT="$SAMPLES/$tier" \
  OUT="$BASE/$tier" \
  CPUS="$CPUS" WORKERS="$WORKERS" STALL_MIN="${STALL_MIN:-180}" \
  WORKERS_FILE=/data/results/overnight/shadow_workers \
    /data/ops/overnight/shadow_supervisor.sh || \
    echo "[$(date -Is)] chain: tier $tier gave up, continuing" >> /data/results/overnight_status.txt
done
echo "[$(date -Is)] chain complete" >> /data/results/overnight_status.txt
