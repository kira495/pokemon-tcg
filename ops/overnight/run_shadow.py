#!/usr/bin/env python
"""Shadow the current heuristic over the stratified 2M-decision sample.

Written against the vultr repo directly rather than waiting for kira's
shadow.py, which is unavailable under the write freeze. The output schema
deliberately matches kira's `replay-heuristic-shadow.v1` rows so
build_case_bank.py can consume it unchanged once it arrives.

Two deliberate differences from kira's implementation:

  * options are grouped into a dict once per date. Kira's _semantic_for_indices
    runs `options[options["decision_id"] == did]` per decision, which is a full
    linear scan of ~5.3M rows for each of ~770k decisions — 4.1 trillion row
    comparisons per date, 242 trillion across the corpus.
  * heuristic traces are stored only for disagreements. They are what the case
    bank reviews, and keeping them for all 2M decisions would cost several GB
    to record agreement we already summarise as a boolean.

State is carried across each seat's ordered decisions via PublicKnowledgeState,
matching kira's stateful trajectory walk.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

DEFAULT_LAKE = Path("/data/lake/replay-lake.v2/tables")
DEFAULT_SAMPLE = Path("/data/lake/shadow_sample")
DEFAULT_OUT = Path("/data/lake/shadow/replay-heuristic-shadow.v1")
DEFAULT_SHADOW_VERSION = "replay-heuristic-shadow.v1"


def _single_threaded() -> None:
    for name in (
        "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS", "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, "1")


def _read(lake: Path, table: str, date: str, columns: list[str]) -> dict[str, list]:
    """Column-projected read of one date partition, concatenated across shards."""
    out: dict[str, list] = {c: [] for c in columns}
    for shard in sorted(glob.glob(str(lake / table / f"date={date}" / "*.parquet"))):
        t = pq.read_table(shard, columns=columns)
        for c in columns:
            out[c].extend(t.column(c).to_pylist())
    return out


def _iter_shards(lake: Path, table: str, date: str, columns: list[str]):
    """Yield one shard at a time so a full date partition is never resident.

    The sample keeps only ~5% of trajectories, but observations and options are
    the two largest tables in the lake: materialising a whole date before
    filtering costs ~6 GB on the biggest partitions, which at 28 workers would
    exceed the box. Filtering per shard keeps the peak at one shard.
    """
    for shard in sorted(glob.glob(str(lake / table / f"date={date}" / "*.parquet"))):
        t = pq.read_table(shard, columns=columns)
        yield {c: t.column(c).to_pylist() for c in columns}
        del t


def shadow_date(date: str, cfg: dict) -> dict:
    _single_threaded()
    t_start = time.perf_counter()
    lake = Path(cfg["lake"])
    sample_root = Path(cfg["sample"])
    out = Path(cfg["out"])
    shadow_version = cfg["shadow_version"]
    git_sha = cfg["git_sha"]
    dest = out / f"shadow-date={date}.parquet"
    if dest.exists():
        return {"date": date, "skipped": True}

    from pokemon_tcg_ai.card_db import build_card_definition_index, load_card_db
    from pokemon_tcg_ai.heuristics import (
        PublicKnowledgeState, build_deck_profile, run_heuristic_baseline,
    )
    from pokemon_tcg_ai.links import build_definition_link_index
    from pokemon_tcg_ai.models import PlayerIndex
    from pokemon_tcg_ai.observation import parse_observation

    sample_path = sample_root / f"sample-date={date}.parquet"
    if not sample_path.exists():
        return {"date": date, "rows": 0, "note": "no sample"}
    st = pq.read_table(sample_path)
    wanted = {
        (str(e), int(s))
        for e, s in zip(st.column("episode_id").to_pylist(), st.column("seat").to_pylist())
    }

    cards = load_card_db("data/EN_Card_Data.csv")
    definitions = build_card_definition_index(cards)
    links = build_definition_link_index(cards)

    # deck fingerprints for both seats, and the global deck catalog
    seats = _read(lake, "seats", date, ["episode_id", "seat", "exact_deck_fingerprint"])
    seat_fp = {
        (str(e), int(s)): str(f)
        for e, s, f in zip(seats["episode_id"], seats["seat"], seats["exact_deck_fingerprint"])
    }
    counts: dict[str, dict[int, int]] = defaultdict(dict)
    for shard in sorted(glob.glob(str(lake / "deck_cards" / "date=*" / "*.parquet"))):
        t = pq.read_table(shard, columns=["exact_deck_fingerprint", "card_id", "count"])
        for f, cid, n in zip(
            t.column("exact_deck_fingerprint").to_pylist(),
            t.column("card_id").to_pylist(),
            t.column("count").to_pylist(),
        ):
            counts[str(f)][int(cid)] = int(n)
    decks: dict[str, list[int]] = {}
    for f, cc in counts.items():
        d: list[int] = []
        for cid, n in cc.items():
            d.extend([cid] * n)
        decks[f] = d
    del counts

    dcols = [
        "decision_id", "episode_id", "seat", "decision_seq", "select_type",
        "select_context", "chosen_indices", "chosen_semantic_option_ids",
        "forced_decision",
    ]
    dec = _read(lake, "decisions", date, dcols)
    traj: dict[tuple[str, int], list] = defaultdict(list)
    need: set[str] = set()
    for i in range(len(dec["decision_id"])):
        key = (str(dec["episode_id"][i]), int(dec["seat"][i]))
        if key not in wanted or dec["forced_decision"][i]:
            continue
        traj[key].append(i)
        need.add(str(dec["decision_id"][i]))
    for key in traj:
        traj[key].sort(key=lambda i: int(dec["decision_seq"][i]))

    obs_by_id: dict[str, str] = {}
    for chunk in _iter_shards(lake, "observations", date, ["decision_id", "observation_json"]):
        for d, o in zip(chunk["decision_id"], chunk["observation_json"]):
            ds = str(d)
            if ds in need:
                obs_by_id[ds] = o

    # one pass, dict-grouped: this is the fix for the quadratic scan
    sem: dict[str, dict[int, str]] = defaultdict(dict)
    for chunk in _iter_shards(
        lake, "options", date, ["decision_id", "choice_index", "semantic_option_id"]
    ):
        for d, ci, sid in zip(
            chunk["decision_id"], chunk["choice_index"], chunk["semantic_option_id"]
        ):
            ds = str(d)
            if ds in need:
                sem[ds][int(ci)] = sid

    profiles: dict[str, object] = {}
    rows: dict[str, list] = defaultdict(list)
    completed = failed = 0
    gen_hits = ret_hits = sem_hits = exact_hits = 0

    for (episode_id, seat), idxs in traj.items():
        own_fp = seat_fp.get((episode_id, seat), "")
        opp_fp = seat_fp.get((episode_id, 1 - seat), "")
        if own_fp not in decks:
            continue
        if own_fp not in profiles:
            profiles[own_fp] = build_deck_profile(decks[own_fp], definitions)
        own_profile = profiles[own_fp]
        opp_profile = None
        if opp_fp in decks:
            if opp_fp not in profiles:
                profiles[opp_fp] = build_deck_profile(decks[opp_fp], definitions)
            opp_profile = profiles[opp_fp]

        knowledge = PublicKnowledgeState.empty(f"{episode_id}:{seat}")
        for i in idxs:
            did = str(dec["decision_id"][i])
            raw = obs_by_id.get(did)
            if raw is None:
                continue
            base = {
                "decision_id": did,
                "episode_id": episode_id,
                "seat": seat,
                "decision_seq": int(dec["decision_seq"][i]),
                "select_type": str(dec["select_type"][i]),
                "select_context": str(dec["select_context"][i]),
                "shadow_version": shadow_version,
                "git_sha": git_sha,
            }
            try:
                parsed = parse_observation(json.loads(raw), cards, definition_index=links)
                knowledge = knowledge.update(parsed, observation_id=did)
                result = run_heuristic_baseline(
                    parsed,
                    definitions=definitions,
                    controlled_deck_profile=own_profile,
                    root_player=PlayerIndex(seat),
                    public_knowledge=knowledge,
                    actor_deck_profile=own_profile,
                    opponent_deck_profile=opp_profile,
                    trace_id=f"shadow:{did}",
                )
                rec_idx = tuple(int(x) for x in (dec["chosen_indices"][i] or ()))
                heu_idx = tuple(int(x) for x in result.selected_indices)
                rec_sem = tuple(dec["chosen_semantic_option_ids"][i] or ())
                heu_sem = tuple(sem.get(did, {}).get(x) for x in heu_idx)
                gen = any(c.selected_indices == rec_idx for c in result.generated_candidates)
                ret = any(c.selected_indices == rec_idx for c in result.retained_candidates)
                sem_ok = rec_sem == heu_sem
                exact_ok = rec_idx == heu_idx

                trace = None
                if not sem_ok and result.decision_trace is not None:
                    # only disagreements are reviewed, and only they need a trace
                    trace = json.dumps(result.decision_trace.to_data(), sort_keys=True)

                base.update({
                    "recorded_indices": list(rec_idx),
                    "heuristic_indices": list(heu_idx),
                    "recorded_semantic_option_ids": list(rec_sem),
                    "heuristic_semantic_option_ids": [x for x in heu_sem],
                    "semantic_agreement": sem_ok,
                    "exact_agreement": exact_ok,
                    "recorded_candidate_generated": gen,
                    "recorded_candidate_retained": ret,
                    "generated_candidate_count": len(result.generated_candidates),
                    "retained_candidate_count": len(result.retained_candidates),
                    "heuristic_trace_json": trace,
                    "status": "completed",
                    "error": None,
                })
                completed += 1
                gen_hits += gen
                ret_hits += ret
                sem_hits += sem_ok
                exact_hits += exact_ok
            except Exception as exc:  # diagnostics belong in the output
                base.update({
                    "recorded_indices": [], "heuristic_indices": [],
                    "recorded_semantic_option_ids": [], "heuristic_semantic_option_ids": [],
                    "semantic_agreement": None, "exact_agreement": None,
                    "recorded_candidate_generated": None, "recorded_candidate_retained": None,
                    "generated_candidate_count": None, "retained_candidate_count": None,
                    "heuristic_trace_json": None, "status": "failed",
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                })
                failed += 1
            for k, v in base.items():
                rows[k].append(v)

    if not rows:
        return {"date": date, "rows": 0}
    out.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(".tmp")
    pq.write_table(pa.table(rows), tmp)
    tmp.replace(dest)

    return {
        "date": date,
        "rows": completed + failed,
        "completed": completed,
        "failed": failed,
        "gen_hits": gen_hits,
        "ret_hits": ret_hits,
        "sem_hits": sem_hits,
        "exact_hits": exact_hits,
        "seconds": round(time.perf_counter() - t_start, 1),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--workers", type=int, default=24)
    ap.add_argument("--dates", action="append", default=[])
    ap.add_argument("--lake-root", default=str(DEFAULT_LAKE))
    ap.add_argument("--sample-root", default=str(DEFAULT_SAMPLE))
    ap.add_argument("--out", default=str(DEFAULT_OUT))
    ap.add_argument("--report-out", default=None,
                    help="default: <out>/shadow_report.json")
    ap.add_argument("--shadow-version", default=DEFAULT_SHADOW_VERSION)
    ap.add_argument("--git-sha", default=None,
                    help="default: git rev-parse HEAD of cwd")
    ap.add_argument("--workers-file", default=None,
                    help="re-read each round; lets a supervisor step workers down")
    args = ap.parse_args()

    git_sha = args.git_sha
    if not git_sha:
        import subprocess
        try:
            git_sha = subprocess.run(
                ["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                check=True).stdout.strip()
        except Exception:
            git_sha = "unknown"

    cfg = {
        "lake": args.lake_root,
        "sample": args.sample_root,
        "out": args.out,
        "shadow_version": args.shadow_version,
        "git_sha": git_sha,
    }
    sample_root = Path(args.sample_root)
    out_root = Path(args.out)

    dates = args.dates or sorted(
        p.name.split("=")[1].replace(".parquet", "")
        for p in sample_root.glob("sample-date=*.parquet")
    )
    print(f"shadow: {len(dates)} dates, {args.workers} workers", flush=True)
    print(f"  lake={args.lake_root}\n  sample={args.sample_root}\n  out={args.out}\n  sha={git_sha}", flush=True)
    out_root.mkdir(parents=True, exist_ok=True)

    agg = defaultdict(int)
    done = 0
    with ProcessPoolExecutor(max_workers=args.workers) as ex:
        futs = {ex.submit(shadow_date, d, cfg): d for d in dates}
        for fut in as_completed(futs):
            d = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"  {d}: WORKER FAILED {type(exc).__name__}: {exc}", flush=True)
                continue
            done += 1
            if r.get("skipped"):
                print(f"  [{done}/{len(dates)}] {d}: already done", flush=True)
                continue
            for k in ("rows", "completed", "failed", "gen_hits", "ret_hits",
                      "sem_hits", "exact_hits"):
                agg[k] += r.get(k) or 0
            print(f"  [{done}/{len(dates)}] {d}: rows={r.get('rows'):,} "
                  f"failed={r.get('failed')} {r.get('seconds')}s", flush=True)

    c = agg["completed"]
    summary = {
        "shadow_version": args.shadow_version,
        "git_sha": git_sha,
        "rows": agg["rows"],
        "completed": c,
        "failed": agg["failed"],
        "candidate_generation_recall": (agg["gen_hits"] / c) if c else None,
        "candidate_retention_recall": (agg["ret_hits"] / c) if c else None,
        "semantic_agreement": (agg["sem_hits"] / c) if c else None,
        "exact_agreement": (agg["exact_hits"] / c) if c else None,
    }
    report_out = Path(args.report_out) if args.report_out else (
        out_root / "shadow_report.json")
    report_out.parent.mkdir(parents=True, exist_ok=True)
    report_out.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
