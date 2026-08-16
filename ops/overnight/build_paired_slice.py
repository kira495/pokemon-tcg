#!/usr/bin/env python
"""Carve a fixed ~10k-decision slice for the paired retention evaluation.

Paired, not two independent samples: the gate compares retention recall between
retention_limit 24 and 64 on the *same decisions*. At n=10k a two-independent-
samples comparison is badly underpowered for the contexts that matter --
TO_DECK carries only ~300 decisions in a 130k baseline -- whereas pairing
removes between-sample variance entirely and lets a per-decision McNemar-style
comparison work at this size.

The slice is drawn from dates the overnight v1 walk has NOT yet reached, so the
evaluation never contends with the running job for the same output files.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

WEAK = {"DISCARD", "TO_DECK", "ATTACH_TO", "ATTACHED_CARD", "DAMAGE_COUNTER",
        "MULLIGAN", "EVOLVES_TO", "DAMAGE", "ATTACH_FROM"}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--cache", default="/data/lake/shadow_sample_v2/_cache")
    ap.add_argument("--exclude-out", default=None,
                    help="skip dates this shadow tree has already produced")
    ap.add_argument("--out", default="/data/lake/shadow_sample_paired")
    ap.add_argument("--target", type=int, default=10_000)
    ap.add_argument("--max-dates", type=int, default=16,
                    help="spread the slice so run_shadow's workers parallelise")
    args = ap.parse_args()

    done: set[str] = set()
    if args.exclude_out:
        for p in Path(args.exclude_out).rglob("shadow-date=*.parquet"):
            done.add(p.name.split("=")[1].replace(".parquet", ""))

    rows = []
    for p in sorted(Path(args.cache).glob("traj-date=*.parquet")):
        date = p.name.split("=")[1].replace(".parquet", "")
        if date in done:
            continue
        t = pq.read_table(p)
        cols = {c: t.column(c).to_pylist() for c in t.schema.names}
        for i in range(t.num_rows):
            rows.append({c: cols[c][i] for c in cols})

    # Weight toward trajectories that touch the defective contexts: the gate is
    # about ATTACH_TO and TO_DECK retention, and an unweighted 10k slice would
    # carry only a few dozen TO_DECK decisions.
    # Spread across dates, round-robin. run_shadow parallelises across DATES,
    # so a slice concentrated on one date runs single-threaded -- about an hour
    # per arm instead of a few minutes.
    weak = [r for r in rows if r["weak"]]
    rest = [r for r in rows if not r["weak"]]
    by_date: dict[str, list[dict]] = defaultdict(list)
    for pool in (weak, rest):
        for r in sorted(pool, key=lambda x: (x["date"], x["episode_id"], x["seat"])):
            by_date[r["date"]].append(r)

    dates = sorted(by_date)[: args.max_dates]
    picked, got, idx = [], 0, 0
    while got < args.target and dates:
        progressed = False
        for d in dates:
            bucket = by_date[d]
            if idx < len(bucket):
                picked.append(bucket[idx])
                got += bucket[idx]["non_forced"]
                progressed = True
                if got >= args.target:
                    break
        if not progressed:
            break
        idx += 1

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    for f in out.glob("sample-date=*.parquet"):
        f.unlink()
    by_date = defaultdict(list)
    for r in picked:
        by_date[r["date"]].append(r)
    for date, items in sorted(by_date.items()):
        pq.write_table(pa.table({
            "episode_id": [r["episode_id"] for r in items],
            "seat": [r["seat"] for r in items],
            "date": [date] * len(items),
            "non_forced": [r["non_forced"] for r in items],
        }), out / f"sample-date={date}.parquet")
    meta = {"trajectories": len(picked), "decisions": got,
            "dates": sorted(by_date), "excluded_dates": sorted(done)}
    (out / "sample_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    print(json.dumps(meta, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
