#!/usr/bin/env python
"""Build the overnight shadow sample tiers as SEPARATE trees.

Separate directories, never one manifest with a tier column: run_shadow.py
resolves a date to exactly one sample file per tree and writes one output
parquet per date, so two tiers sharing a tree would collide on the same
filename and the second would be skipped as "already done".

Tiers
  general  proportional over (date, deck, seat), deduped against the existing
           baseline sample so pooled morning numbers are not double-counting
           the same trajectories.
  strong   winning seats of consistently strong teams on decks the atlas rates
           highly. This is the population whose choices are worth contrasting
           against ours -- but note the shadow only ever measures *agreement*
           with them, which is observational; it cannot say they were right.
  weak     trajectories touching at least one of the prompt contexts where
           retention is known to be defective. Enriches the slice that carries
           the actual signal for the retention fix.
  kira     general+weak drawn from dates held back from the vultr tiers, so the
           two boxes do not shadow the same trajectories, plus one deliberately
           shared validation date for cross-box row-diffing.

Trajectory metadata is cached: the scan over 44M decisions is the expensive
part and both the tier builds and any retry need it.
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import random
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

import pyarrow as pa
import pyarrow.parquet as pq

LAKE = Path("/data/lake/replay-lake.v2/tables")
ATLAS = Path("/data/lake/reports/deck_atlas.json")
BASELINE_SAMPLE = Path("/data/lake/shadow_sample")
CACHE = Path("/data/lake/shadow_sample_v2/_cache")

# Contexts whose retention recall is measurably defective (shadow_findings.md).
WEAK_CONTEXTS = {
    "DISCARD", "TO_DECK", "ATTACH_TO", "ATTACHED_CARD", "DAMAGE_COUNTER",
    "MULLIGAN", "EVOLVES_TO", "DAMAGE", "ATTACH_FROM",
}


def _scan_date(date: str) -> dict:
    """Per-trajectory facts for one date. Runs in a worker."""
    for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ.setdefault(name, "1")

    traj: dict[tuple[str, int], dict] = {}
    for shard in sorted(glob.glob(str(LAKE / "decisions" / f"date={date}" / "*.parquet"))):
        t = pq.read_table(
            shard,
            columns=["episode_id", "seat", "forced_decision", "select_context"],
        )
        for ep, seat, forced, ctx in zip(
            t.column("episode_id").to_pylist(),
            t.column("seat").to_pylist(),
            t.column("forced_decision").to_pylist(),
            t.column("select_context").to_pylist(),
        ):
            key = (str(ep), int(seat))
            rec = traj.get(key)
            if rec is None:
                rec = traj[key] = {"n": 0, "weak": False}
            if not forced:
                rec["n"] += 1
            if str(ctx) in WEAK_CONTEXTS:
                rec["weak"] = True
        del t

    seats: dict[tuple[str, int], dict] = {}
    for shard in sorted(glob.glob(str(LAKE / "seats" / f"date={date}" / "*.parquet"))):
        t = pq.read_table(
            shard,
            columns=["episode_id", "seat", "team_name", "is_winner",
                     "exact_deck_fingerprint"],
        )
        for ep, seat, team, win, fp in zip(
            t.column("episode_id").to_pylist(),
            t.column("seat").to_pylist(),
            t.column("team_name").to_pylist(),
            t.column("is_winner").to_pylist(),
            t.column("exact_deck_fingerprint").to_pylist(),
        ):
            seats[(str(ep), int(seat))] = {
                "team": str(team) if team is not None else "",
                "win": bool(win) if win is not None else False,
                "deck": str(fp) if fp is not None else "",
            }
        del t

    rows = {
        "episode_id": [], "seat": [], "date": [], "non_forced": [],
        "weak": [], "team": [], "is_winner": [], "deck": [],
    }
    for key, rec in traj.items():
        if rec["n"] <= 0:
            continue  # nothing shadowable in this trajectory
        s = seats.get(key, {})
        rows["episode_id"].append(key[0])
        rows["seat"].append(key[1])
        rows["date"].append(date)
        rows["non_forced"].append(rec["n"])
        rows["weak"].append(rec["weak"])
        rows["team"].append(s.get("team", ""))
        rows["is_winner"].append(s.get("win", False))
        rows["deck"].append(s.get("deck", ""))

    CACHE.mkdir(parents=True, exist_ok=True)
    dest = CACHE / f"traj-date={date}.parquet"
    tmp = dest.with_suffix(".tmp")
    pq.write_table(pa.table(rows), tmp)
    tmp.replace(dest)
    return {"date": date, "trajectories": len(rows["episode_id"])}


def build_cache(dates: list[str], workers: int) -> None:
    todo = [d for d in dates if not (CACHE / f"traj-date={d}.parquet").exists()]
    if not todo:
        print(f"cache complete ({len(dates)} dates)", flush=True)
        return
    print(f"caching trajectory metadata for {len(todo)} dates, {workers} workers", flush=True)
    with ProcessPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(_scan_date, d): d for d in todo}
        done = 0
        for fut in as_completed(futs):
            d = futs[fut]
            try:
                r = fut.result()
            except Exception as exc:  # noqa: BLE001
                print(f"  {d}: FAILED {type(exc).__name__}: {exc}", flush=True)
                continue
            done += 1
            print(f"  [{done}/{len(todo)}] {d}: {r['trajectories']:,} trajectories", flush=True)


def load_cache(dates: set[str]) -> list[dict]:
    out: list[dict] = []
    for p in sorted(CACHE.glob("traj-date=*.parquet")):
        date = p.name.split("=")[1].replace(".parquet", "")
        if date not in dates:
            continue
        t = pq.read_table(p)
        cols = {c: t.column(c).to_pylist() for c in t.schema.names}
        for i in range(t.num_rows):
            out.append({c: cols[c][i] for c in cols})
    return out


def baseline_keys() -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    for p in sorted(BASELINE_SAMPLE.glob("sample-date=*.parquet")):
        t = pq.read_table(p, columns=["episode_id", "seat"])
        keys.update(
            (str(e), int(s))
            for e, s in zip(t.column("episode_id").to_pylist(),
                            t.column("seat").to_pylist())
        )
    return keys


def strong_decks() -> set[str]:
    atlas = json.loads(ATLAS.read_text())
    return {
        str(d["exact_deck_fingerprint"])
        for d in atlas["exact_decks"]
        if (d.get("shrinkage_win_rate") or 0) >= 0.55 and (d.get("games") or 0) >= 200
    }


def strong_teams(rows: list[dict]) -> set[str]:
    agg: dict[str, list[int]] = defaultdict(lambda: [0, 0])  # [wins, games]
    for r in rows:
        team = r["team"]
        if not team:
            continue
        agg[team][1] += 1
        if r["is_winner"]:
            agg[team][0] += 1
    return {t for t, (w, g) in agg.items() if g >= 100 and w / g >= 0.55}


def allocate(candidates: list[dict], target: int, seed: int) -> list[dict]:
    """Proportional over (date, deck, seat), targeting ``target`` decisions.

    Each stratum gets a decision quota proportional to its share of the pool.
    A stratum whose quota is smaller than a single trajectory is admitted with
    probability equal to that fractional quota, which keeps the 3,428-deck tail
    represented in expectation without a hard floor-of-one -- with this many
    strata a hard floor would overshoot the target by more than an order of
    magnitude.

    Strata are visited in a seeded random order rather than sorted order, so
    that stopping at the target does not systematically favour early dates.
    """
    rng = random.Random(seed)
    strata: dict[tuple, list[dict]] = defaultdict(list)
    for r in candidates:
        strata[(r["date"], r["deck"], r["seat"])].append(r)

    total = sum(r["non_forced"] for r in candidates)
    if total <= 0:
        return []

    keys = sorted(strata)
    rng.shuffle(keys)

    picked: list[dict] = []
    got = 0
    for key in keys:
        if got >= target:
            break
        bucket = strata[key]
        rng.shuffle(bucket)
        quota = target * (sum(r["non_forced"] for r in bucket) / total)
        if quota <= 0:
            continue
        mean_size = sum(r["non_forced"] for r in bucket) / len(bucket)
        if quota < mean_size and rng.random() >= (quota / mean_size):
            continue  # fractional quota: admitted probabilistically
        taken = 0
        for r in bucket:
            if taken >= quota or got >= target:
                break
            picked.append(r)
            taken += r["non_forced"]
            got += r["non_forced"]
    return picked


def write_tier(rows: list[dict], out: Path, label: str) -> dict:
    out.mkdir(parents=True, exist_ok=True)
    by_date: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_date[r["date"]].append(r)
    decisions = 0
    for date, items in sorted(by_date.items()):
        tbl = pa.table({
            "episode_id": [r["episode_id"] for r in items],
            "seat": [r["seat"] for r in items],
            "date": [date] * len(items),
            "non_forced": [r["non_forced"] for r in items],
        })
        dest = out / f"sample-date={date}.parquet"
        tmp = dest.with_suffix(".tmp")
        pq.write_table(tbl, tmp)
        tmp.replace(dest)
        decisions += sum(r["non_forced"] for r in items)
    meta = {
        "tier": label,
        "trajectories": len(rows),
        "decisions": decisions,
        "dates": sorted(by_date),
    }
    (out / "sample_manifest.json").write_text(json.dumps(meta, indent=2, sort_keys=True))
    print(f"  {label}: {len(rows):,} trajectories, ~{decisions:,} decisions, "
          f"{len(by_date)} dates -> {out}", flush=True)
    return meta


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--root", default="/data/lake/shadow_sample_v2")
    ap.add_argument("--kira-root", default="/data/lake/shadow_sample_kira")
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--general", type=int, default=280_000)
    ap.add_argument("--strong", type=int, default=280_000)
    ap.add_argument("--weak", type=int, default=140_000)
    ap.add_argument("--kira", type=int, default=140_000)
    ap.add_argument("--kira-dates", type=int, default=12)
    ap.add_argument("--seed", type=int, default=20260816)
    ap.add_argument("--cache-only", action="store_true")
    args = ap.parse_args()

    all_dates = sorted(
        p.name.split("=")[1]
        for p in (LAKE / "decisions").glob("date=*")
    )
    build_cache(all_dates, args.workers)
    if args.cache_only:
        return 0

    # Hold the tail dates back for kira so the two boxes do not shadow the same
    # trajectories; the first held-back date is deliberately shared so the
    # morning report can row-diff one date across boxes.
    kira_dates = set(all_dates[-args.kira_dates:])
    validation_date = sorted(kira_dates)[0]
    vultr_dates = set(all_dates[: -args.kira_dates]) | {validation_date}

    print(f"dates: {len(all_dates)} total, vultr {len(vultr_dates)}, "
          f"kira {len(kira_dates)}, shared validation {validation_date}", flush=True)

    seen = baseline_keys()
    print(f"baseline sample covers {len(seen):,} trajectories (deduped out)", flush=True)

    vultr_rows = load_cache(vultr_dates)
    print(f"vultr candidate trajectories: {len(vultr_rows):,}", flush=True)

    fresh = [r for r in vultr_rows if (r["episode_id"], r["seat"]) not in seen]
    print(f"  after baseline dedup: {len(fresh):,}", flush=True)

    root = Path(args.root)
    summary = {"validation_date": validation_date}

    general = allocate(fresh, args.general, args.seed)
    summary["general"] = write_tier(general, root / "general", "general")
    used = {(r["episode_id"], r["seat"]) for r in general}

    decks = strong_decks()
    teams = strong_teams(vultr_rows)
    print(f"strong: {len(decks):,} decks, {len(teams):,} teams", flush=True)
    strong_pool = [
        r for r in fresh
        if (r["episode_id"], r["seat"]) not in used
        and r["is_winner"] and r["team"] in teams and r["deck"] in decks
    ]
    print(f"  strong pool: {len(strong_pool):,} trajectories", flush=True)
    strong = allocate(strong_pool, args.strong, args.seed + 1)
    summary["strong"] = write_tier(strong, root / "strong", "strong")
    used |= {(r["episode_id"], r["seat"]) for r in strong}

    weak_pool = [
        r for r in fresh
        if (r["episode_id"], r["seat"]) not in used and r["weak"]
    ]
    print(f"  weak pool: {len(weak_pool):,} trajectories", flush=True)
    weak = allocate(weak_pool, args.weak, args.seed + 2)
    summary["weak"] = write_tier(weak, root / "weak", "weak")

    # kira: disjoint dates (plus the shared validation date), general+weak mix.
    kira_rows = [r for r in load_cache(kira_dates)
                 if (r["episode_id"], r["seat"]) not in seen]
    print(f"kira candidate trajectories: {len(kira_rows):,}", flush=True)
    kroot = Path(args.kira_root)
    k_general = allocate(kira_rows, args.kira // 2, args.seed + 3)
    kused = {(r["episode_id"], r["seat"]) for r in k_general}
    k_weak_pool = [r for r in kira_rows
                   if (r["episode_id"], r["seat"]) not in kused and r["weak"]]
    k_weak = allocate(k_weak_pool, args.kira // 2, args.seed + 4)
    summary["kira"] = write_tier(k_general + k_weak, kroot, "kira")

    root.mkdir(parents=True, exist_ok=True)
    (root / "tier_summary.json").write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
