#!/usr/bin/env bash
# Rotate the strategic vs strategic_search A/B across the deck panel.
#
# The scheduler needs unique policy keys and one deck per key, so a mirror A/B
# is one tournament PER deck. run_tournament exits 0 when every job is done,
# which is the signal to rotate to the next deck -- NOT a crash.
#
# --max-attempts is fixed at 6 for the first call and every resume: passing a
# lower value on resume than an earlier invocation trips the executor's
# validation and bricks the output directory permanently.
set -Eeuo pipefail

TREE=${TREE:-/data/workspace/arena-pin}
BASE=${BASE:-/data/results/arena/overnight}
CPUS=${CPUS:-20-31}
WORKERS=${WORKERS:-8}
MATCH_TIMEOUT=${MATCH_TIMEOUT:-1800}
MAX_ATTEMPTS=6           # never lower this, on any invocation
GAMES=${GAMES:-400}      # generous: must not finish early
SEED=${SEED:-20260816}
STATUS=/data/results/overnight_status.txt
DECKS=(
  configs/decks/mega_lucario_ex.csv
  configs/decks/dragapult_ex.csv
  configs/decks/charizard_fire.csv
)

mkdir -p "$BASE" /data/results/overnight
cd "$TREE"

log() { echo "[$(date -Is)] arena: $*" >> "$STATUS"; }

# `cat glob | wc -l || echo 0` is a trap: under pipefail the failing cat makes
# the pipeline fail, so BOTH wc's "0" and the fallback "0" are captured and the
# result is the string "0\n0", which blows up in arithmetic. find never fails.
# find exits nonzero on a missing directory, and heartbeat counts all three
# deck dirs before the later two exist, so the missing case must be handled
# explicitly rather than relying on find succeeding.
count_rows() {
  [[ -d $1 ]] || { echo 0; return 0; }
  find "$1" -maxdepth 1 -name 'results-*.jsonl' -exec cat {} + 2>/dev/null | wc -l
}

heartbeat() {
  local n=0 d
  for d in "${DECKS[@]}"; do
    local tag; tag=$(basename "$d" .csv)
    local c; c=$(count_rows "$BASE/$tag")
    n=$(( n + c ))
  done
  local free_gb; free_gb=$(free -g | awk '/^Mem:/{print $7}')
  echo "[$(date -Is)] arena games_total=$n free_gb=$free_gb" >> "$STATUS"
}

round=0
while :; do
  round=$(( round + 1 ))
  progressed=0
  for deck in "${DECKS[@]}"; do
    tag=$(basename "$deck" .csv)
    out="$BASE/$tag"
    mkdir -p "$out"
    resume=""
    if [[ -f "$out/manifest.json" ]]; then resume="--resume"; fi

    log "round $round deck=$tag ${resume:-fresh}"
    heartbeat

    before=$(count_rows "$out")

    # Stall watchdog: >= 2x match timeout with no new result row.
    (
      last=$before; idle=0; step=$(( MATCH_TIMEOUT / 2 ))
      while :; do
        sleep "$step"
        now=$(count_rows "$out")
        if (( now > last )); then last=$now; idle=0; else idle=$(( idle + step )); fi
        if (( idle >= 2 * MATCH_TIMEOUT )); then
          echo "[$(date -Is)] arena: $tag stalled ${idle}s -> kill -9 (torn tail is tolerated)" >> "$STATUS"
          pkill -9 -f "run_tournament.py.*--out $out" || true
          exit 0
        fi
        heartbeat
      done
    ) & stall_pid=$!

    # --resume reloads the frozen manifest and REFUSES schedule flags, so the
    # fresh and resume invocations cannot share one argument list.
    if [[ -n $resume ]]; then
      sched=(--resume)
    else
      sched=(
        --policies strategic strategic_search
        --fallback-deck "strategic=$deck"
        --fallback-deck "strategic_search=$deck"
        --no-mirrors
        --games-per-pairing "$GAMES"
        --seed "$SEED"
      )
    fi

    set +e
    taskset -c "$CPUS" env \
      OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 \
      PYTHONPATH=src /data/venvs/pokemon/bin/python scripts/arena/run_tournament.py \
        "${sched[@]}" \
        --workers "$WORKERS" \
        --match-timeout "$MATCH_TIMEOUT" \
        --max-attempts "$MAX_ATTEMPTS" \
        --out "$out" \
      >> "/data/results/overnight/arena-$tag.log" 2>&1
    rc=$?
    set -e
    kill "$stall_pid" 2>/dev/null || true
    wait "$stall_pid" 2>/dev/null || true

    after=$(count_rows "$out")
    if (( after > before )); then progressed=1; fi
    if [[ $rc -eq 0 ]]; then
      log "deck=$tag complete for this pass (rows $before -> $after), rotating"
    else
      log "deck=$tag exited $rc (rows $before -> $after), will retry next round"
      sleep 60
    fi
  done

  if (( progressed == 0 )); then
    log "no deck progressed in round $round; sleeping 10m before retry"
    sleep 600
  fi
done
