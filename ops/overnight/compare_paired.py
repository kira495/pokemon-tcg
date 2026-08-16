#!/usr/bin/env python
"""Evaluate the precommitted retention gates on the paired slice.

Gates were fixed before any result existed:

  BLOCKING   ATTACH_TO retention recall            >= 0.97
             TO_DECK   retention given generated   >= 0.95
             MAIN      semantic agreement delta    within +/- 0.01
             mean latency                           <= +15%
             (full pytest is checked separately by the caller)

  REPORT-ONLY DISCARD -- its binding defect is GENERATION (0.783), which
             retention cannot fix, so it must not be allowed to veto.

Paired means we compare the same decision_id under both configs, so per-context
deltas are not contaminated by sampling differences.
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from pathlib import Path

import pyarrow.parquet as pq

COLS = ["decision_id", "select_context", "status",
        "recorded_candidate_generated", "recorded_candidate_retained",
        "semantic_agreement"]


def load(root: Path) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for p in sorted(root.glob("shadow-date=*.parquet")):
        have = set(pq.read_schema(p).names)
        t = pq.read_table(p, columns=[c for c in COLS if c in have])
        d = {c: t.column(c).to_pylist() for c in t.schema.names}
        for i in range(t.num_rows):
            r = {c: d[c][i] for c in d}
            out[str(r["decision_id"])] = r
    return out


def ctx_stats(rows: list[dict]) -> dict[str, dict]:
    agg: dict[str, dict] = defaultdict(
        lambda: {"n": 0, "ret": 0, "gen": 0, "ret_given_gen": 0, "gen_n": 0, "sem": 0})
    for r in rows:
        if r.get("status") not in (None, "completed"):
            continue
        a = agg[str(r.get("select_context"))]
        a["n"] += 1
        g = bool(r.get("recorded_candidate_generated"))
        t = bool(r.get("recorded_candidate_retained"))
        a["gen"] += g
        a["ret"] += t
        a["sem"] += bool(r.get("semantic_agreement"))
        if g:
            a["gen_n"] += 1
            a["ret_given_gen"] += t
    return agg


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--before", required=True)
    ap.add_argument("--after", required=True)
    ap.add_argument("--before-seconds", type=float, default=None)
    ap.add_argument("--after-seconds", type=float, default=None)
    ap.add_argument("--out", default="/data/results/paired_retention_gate.json")
    args = ap.parse_args()

    b, a = load(Path(args.before)), load(Path(args.after))
    shared = sorted(set(b) & set(a))
    if not shared:
        print("NO SHARED DECISIONS — cannot evaluate paired gates")
        return 2

    bl = [b[d] for d in shared]
    al = [a[d] for d in shared]
    bs, as_ = ctx_stats(bl), ctx_stats(al)

    def ret(stats, ctx):
        s = stats.get(ctx)
        return (s["ret"] / s["n"]) if s and s["n"] else float("nan")

    def rgg(stats, ctx):
        s = stats.get(ctx)
        return (s["ret_given_gen"] / s["gen_n"]) if s and s["gen_n"] else float("nan")

    def sem(stats, ctx):
        s = stats.get(ctx)
        return (s["sem"] / s["n"]) if s and s["n"] else float("nan")

    checks = []

    def check(name, value, ok, detail, blocking=True):
        checks.append({"name": name, "value": value, "passed": bool(ok),
                       "detail": detail, "blocking": blocking})

    v = ret(as_, "ATTACH_TO")
    check("ATTACH_TO retention recall >= 0.97", v, v >= 0.97,
          f"before {ret(bs,'ATTACH_TO'):.4f} -> after {v:.4f} "
          f"(n={as_.get('ATTACH_TO',{}).get('n',0)})")

    v = rgg(as_, "TO_DECK")
    check("TO_DECK retention|generated >= 0.95", v, v >= 0.95,
          f"before {rgg(bs,'TO_DECK'):.4f} -> after {v:.4f} "
          f"(n_gen={as_.get('TO_DECK',{}).get('gen_n',0)})")

    d = sem(as_, "MAIN") - sem(bs, "MAIN")
    check("MAIN semantic agreement delta within +/-0.01", d, abs(d) <= 0.01,
          f"before {sem(bs,'MAIN'):.4f} -> after {sem(as_,'MAIN'):.4f} (delta {d:+.4f})")

    if args.before_seconds and args.after_seconds:
        ratio = args.after_seconds / args.before_seconds
        check("mean latency <= +15%", ratio, ratio <= 1.15,
              f"{args.before_seconds:.0f}s -> {args.after_seconds:.0f}s "
              f"({(ratio-1)*100:+.1f}%)")
    else:
        check("mean latency <= +15%", None, False,
              "timings not supplied — cannot verify, treated as FAIL", blocking=True)

    v = rgg(as_, "DISCARD")
    check("DISCARD retention|generated (report-only)", v, True,
          f"before {rgg(bs,'DISCARD'):.4f} -> after {v:.4f}; its binding defect is "
          f"GENERATION ({(bs.get('DISCARD',{}).get('gen',0)/max(bs.get('DISCARD',{}).get('n',1),1)):.3f}), "
          "which retention cannot fix", blocking=False)

    blocking_failed = [c for c in checks if c["blocking"] and not c["passed"]]
    verdict = "PASS" if not blocking_failed else "FAIL"
    report = {"verdict": verdict, "paired_decisions": len(shared),
              "checks": checks, "before": args.before, "after": args.after}
    Path(args.out).write_text(json.dumps(report, indent=2, sort_keys=True))

    print(f"paired decisions: {len(shared):,}")
    for c in checks:
        flag = "PASS" if c["passed"] else ("FAIL" if c["blocking"] else "note")
        print(f"  [{flag}] {c['name']}: {c['detail']}")
    print(f"VERDICT: {verdict}")
    return 0 if verdict == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
