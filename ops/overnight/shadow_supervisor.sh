#!/usr/bin/env bash
# Supervise the overnight shadow walk across tier trees.
#
# run_shadow.py is already resumable (it skips a date whose output parquet
# exists), so every failure mode here is handled by killing and re-invoking it
# with the same arguments. The supervisor's job is only to decide *when* to do
# that, and to keep shrinking the worker count when the evidence says memory,
# not code, is the problem.
#
# Guards:
#   restart      nonzero exit -> exponential backoff 30s..5m, max 20 restarts
#   stall        no new parquet for STALL_MIN -> kill -9 and resume
#   RAM floor    available < MIN_FREE_GB -> step workers down, restart
#   OOM-livelock repeated failure on the SAME date -> step workers down
set -Eeuo pipefail

TREE=${TREE:-/data/workspace/shadow-v1-pin}
SAMPLE_ROOT=${SAMPLE_ROOT:?set SAMPLE_ROOT}
OUT=${OUT:?set OUT}
TIER=${TIER:-unknown}
WORKERS_FILE=${WORKERS_FILE:-/data/results/overnight/shadow_workers}
CPUS=${CPUS:-0-19}
MAX_RESTARTS=${MAX_RESTARTS:-20}
# One date is ~5.8k decisions at ~0.89 core-s/decision under SMT contention,
# i.e. ~85 min on a single worker. The stall threshold must clear that by a
# wide margin or the watchdog kills every date just before it lands.
STALL_MIN=${STALL_MIN:-180}
MIN_FREE_GB=${MIN_FREE_GB:-8}
MIN_WORKERS=${MIN_WORKERS:-4}
STATUS=/data/results/overnight_status.txt

mkdir -p "$(dirname "$WORKERS_FILE")" "$OUT"
if [[ ! -f $WORKERS_FILE ]]; then echo "${WORKERS:-16}" > "$WORKERS_FILE"; fi

log() { echo "[$(date -Is)] shadow/$TIER: $*" ; }
heartbeat() {
  local n; n=$(find "$OUT" -maxdepth 1 -name "shadow-date=*.parquet" 2>/dev/null | wc -l)
  local free_gb; free_gb=$(free -g | awk '/^Mem:/{print $7}')
  echo "[$(date -Is)] shadow/$TIER dates_done=$n workers=$(cat "$WORKERS_FILE") free_gb=$free_gb" >> "$STATUS"
}

step_down() {
  local cur; cur=$(cat "$WORKERS_FILE")
  local next=$(( cur - 2 ))
  if (( next < MIN_WORKERS )); then next=$MIN_WORKERS; fi
  echo "$next" > "$WORKERS_FILE"
  log "stepping workers $cur -> $next"
}

restarts=0
backoff=30
last_fail_signature=""

while :; do
  workers=$(cat "$WORKERS_FILE")
  remaining=$(comm -23 \
    <(find "$SAMPLE_ROOT" -maxdepth 1 -name "sample-date=*.parquet" 2>/dev/null | sed 's/.*sample-date=//; s/\.parquet//' | sort) \
    <(find "$OUT" -maxdepth 1 -name "shadow-date=*.parquet" 2>/dev/null | sed 's/.*shadow-date=//; s/\.parquet//' | sort) \
    | wc -l)
  if [[ $remaining -eq 0 ]]; then
    log "tier complete"
    heartbeat
    exit 0
  fi
  log "launching workers=$workers remaining_dates=$remaining"
  heartbeat

  before=$(find "$OUT" -maxdepth 1 -name "shadow-date=*.parquet" 2>/dev/null | wc -l)

  # Watchdogs run alongside the job and kill it; the outer loop resumes.
  (
    while :; do
      sleep 300
      free_gb=$(free -g | awk '/^Mem:/{print $7}')
      if (( free_gb < MIN_FREE_GB )); then
        echo "[$(date -Is)] shadow/$TIER: RAM floor hit (${free_gb}GB) -> kill" >> "$STATUS"
        pkill -9 -f "run_shadow.py.*--out $OUT" || true
        exit 0
      fi
    done
  ) & ram_pid=$!

  (
    last_count=$before; idle=0
    while :; do
      sleep 300
      now=$(find "$OUT" -maxdepth 1 -name "shadow-date=*.parquet" 2>/dev/null | wc -l)
      if (( now > last_count )); then last_count=$now; idle=0; else idle=$(( idle + 5 )); fi
      if (( idle >= STALL_MIN )); then
        echo "[$(date -Is)] shadow/$TIER: stalled ${idle}m, no new parquet -> kill -9" >> "$STATUS"
        pkill -9 -f "run_shadow.py.*--out $OUT" || true
        exit 0
      fi
      heartbeat
    done
  ) & stall_pid=$!

  set +e
  taskset -c "$CPUS" env \
    OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
    PYTHONPATH=src /data/venvs/pokemon/bin/python /data/ops/run_shadow.py \
      --workers "$workers" \
      --sample-root "$SAMPLE_ROOT" \
      --out "$OUT" \
      --shadow-version "replay-heuristic-shadow.v1" \
    >> "/data/results/overnight/shadow-$TIER.log" 2>&1
  rc=$?
  set -e
  kill "$ram_pid" "$stall_pid" 2>/dev/null || true
  wait "$ram_pid" "$stall_pid" 2>/dev/null || true

  after=$(find "$OUT" -maxdepth 1 -name "shadow-date=*.parquet" 2>/dev/null | wc -l)
  if [[ $rc -eq 0 ]]; then
    log "run exited 0 (dates $before -> $after)"
    continue
  fi

  restarts=$(( restarts + 1 ))
  log "run exited $rc (dates $before -> $after), restart $restarts/$MAX_RESTARTS"
  if (( restarts >= MAX_RESTARTS )); then
    log "restart budget exhausted; giving up on this tier"
    echo "[$(date -Is)] shadow/$TIER: GAVE UP after $MAX_RESTARTS restarts" >> "$STATUS"
    exit 1
  fi

  # No progress since the last attempt means we are failing on the same date.
  # Memory is the usual cause at this worker count, so shrink rather than spin.
  sig="$after"
  if [[ "$sig" == "$last_fail_signature" ]]; then
    log "no progress since last failure -> OOM-livelock guard"
    step_down
  fi
  last_fail_signature="$sig"

  sleep "$backoff"
  backoff=$(( backoff * 2 ))
  if (( backoff > 300 )); then backoff=300; fi
done
