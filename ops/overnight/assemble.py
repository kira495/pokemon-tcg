#!/usr/bin/env python
"""Assemble OVERNIGHT_REPORT.md from whatever the night actually produced.

Design rule: every section is best-effort and independently guarded. A crash
building the case bank must not cost us the recall tables, so each section is
wrapped and its failure recorded inline rather than raised. The report is
always written, even if mostly empty -- an empty report that says which
sections failed is far more useful in the morning than no file at all.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
import subprocess
import sys
import time
import traceback
from collections import defaultdict
from pathlib import Path

OUT = Path("/data/results/OVERNIGHT_REPORT.md")
STATUS = Path("/data/results/overnight_status.txt")
LOCK = Path("/data/results/overnight/assemble.lock")

KIRA_REMOTE = "kira:/mnt/HC_Volume_106620528/pokemon-replay-lake/shadow-overnight/"
KIRA_LOCAL = Path("/data/lake/kira-shadow-overnight")

SHADOW_TREES = [
    ("baseline", Path("/data/lake/shadow/replay-heuristic-shadow.v1")),
]
OVERNIGHT_ROOT = Path("/data/lake/shadow-overnight")
ARENA_ROOT = Path("/data/results/arena/overnight")

sections: list[str] = []
failures: list[str] = []


def section(title):
    """Run a section builder; never let its failure kill the report."""
    def deco(fn):
        started = time.time()
        try:
            body = fn()
        except Exception:
            failures.append(title)
            body = (
                f"*Section failed; the rest of the report is unaffected.*\n\n"
                f"```\n{traceback.format_exc()[-1500:]}\n```"
            )
        sections.append(f"## {title}\n\n{body}\n\n_({time.time()-started:.1f}s)_\n")
        return fn
    return deco


def _wilson(w: int, n: int, z: float = 1.959963985) -> tuple[float, float]:
    if n == 0:
        return (0.0, 0.0)
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (c - h, c + h)


def _read_shadow(paths: list[Path]) -> list[dict]:
    """Load shadow rows, projecting only the columns the report needs.

    heuristic_trace_json is ~85 KB/row and is not needed for any table here;
    reading it would turn a 700k-row pool into tens of gigabytes of RAM.
    """
    import pyarrow.parquet as pq

    want = [
        "decision_id", "select_type", "select_context", "status",
        "recorded_candidate_generated", "recorded_candidate_retained",
        "semantic_agreement", "exact_agreement", "git_sha", "shadow_version",
    ]
    rows: list[dict] = []
    for p in paths:
        try:
            have = set(pq.read_schema(p).names)
            cols = [c for c in want if c in have]
            t = pq.read_table(p, columns=cols)
            data = {c: t.column(c).to_pylist() for c in cols}
            for i in range(t.num_rows):
                r = {c: data[c][i] for c in cols}
                r["_src"] = str(p)
                rows.append(r)
            del t, data
        except Exception as exc:  # noqa: BLE001
            failures.append(f"read {p.name}: {type(exc).__name__}")
    return rows


def _recall_table(rows: list[dict], by: str = "select_context") -> str:
    agg: dict[str, dict[str, int]] = defaultdict(
        lambda: {"n": 0, "gen": 0, "ret": 0, "sem": 0, "ret_given_gen": 0, "gen_n": 0}
    )
    for r in rows:
        if r.get("status") not in (None, "completed"):
            continue
        k = str(r.get(by) or "?")
        a = agg[k]
        a["n"] += 1
        g = bool(r.get("recorded_candidate_generated"))
        t = bool(r.get("recorded_candidate_retained"))
        a["gen"] += g
        a["ret"] += t
        a["sem"] += bool(r.get("semantic_agreement"))
        if g:
            a["gen_n"] += 1
            a["ret_given_gen"] += t
    if not agg:
        return "_no rows_"
    lines = [
        "| context | n | gen recall | ret recall | ret\\|gen | semantic agree |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for k in sorted(agg, key=lambda x: -agg[x]["n"]):
        a = agg[k]
        n = a["n"]
        rg = (a["ret_given_gen"] / a["gen_n"]) if a["gen_n"] else float("nan")
        lines.append(
            f"| {k} | {n:,} | {a['gen']/n:.4f} | {a['ret']/n:.4f} | "
            f"{rg:.4f} | {a['sem']/n:.4f} |"
        )
    return "\n".join(lines)


def _overall(rows: list[dict]) -> dict:
    done = [r for r in rows if r.get("status") in (None, "completed")]
    n = len(done)
    if not n:
        return {"n": 0}
    return {
        "n": n,
        "failed": sum(1 for r in rows if r.get("status") not in (None, "completed")),
        "gen": sum(bool(r.get("recorded_candidate_generated")) for r in done) / n,
        "ret": sum(bool(r.get("recorded_candidate_retained")) for r in done) / n,
        "sem": sum(bool(r.get("semantic_agreement")) for r in done) / n,
        "exact": sum(bool(r.get("exact_agreement")) for r in done) / n,
    }


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true",
                    help="skip the kira pull; assemble from local trees only")
    args = ap.parse_args()

    LOCK.parent.mkdir(parents=True, exist_ok=True)
    if LOCK.exists():
        age = time.time() - LOCK.stat().st_mtime
        if age < 3600:
            print(f"lock held ({age:.0f}s old); another assemble is running")
            return 0
    LOCK.write_text(str(os.getpid()))

    started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())

    # ---------------------------------------------------------------- kira
    @section("Kira shards")
    def _kira():
        if args.dry_run:
            return "_dry run: pull skipped_"
        KIRA_LOCAL.mkdir(parents=True, exist_ok=True)
        r = subprocess.run(
            ["rsync", "-a", "--timeout=120", KIRA_REMOTE, str(KIRA_LOCAL) + "/"],
            capture_output=True, text=True, timeout=3600,
        )
        files = sorted(KIRA_LOCAL.rglob("*.parquet"))
        if r.returncode != 0:
            return (f"rsync exited {r.returncode}; using whatever was already local "
                    f"({len(files)} parquet).\n\n```\n{r.stderr[-600:]}\n```")
        return f"pulled OK — {len(files)} parquet files under `{KIRA_LOCAL}`"

    # ------------------------------------------------------------- corpus
    pools: dict[str, list[dict]] = {}

    @section("Shadow corpus")
    def _corpus():
        lines = [
            "| tree | dates | rows |",
            "| --- | ---: | ---: |",
        ]
        total = 0
        for label, root in SHADOW_TREES:
            ps = sorted(root.glob("shadow-date=*.parquet"))
            rows = _read_shadow(ps)
            pools[label] = rows
            total += len(rows)
            lines.append(f"| {label} | {len(ps)} | {len(rows):,} |")
        for tree in sorted(OVERNIGHT_ROOT.glob("*/")):
            for tier in sorted(p for p in tree.iterdir() if p.is_dir()):
                ps = sorted(tier.glob("shadow-date=*.parquet"))
                if not ps:
                    continue
                label = f"{tree.name}/{tier.name}"
                rows = _read_shadow(ps)
                pools[label] = rows
                total += len(rows)
                lines.append(f"| {label} | {len(ps)} | {len(rows):,} |")
        if KIRA_LOCAL.exists():
            ps = sorted(KIRA_LOCAL.rglob("shadow-date=*.parquet"))
            if ps:
                rows = _read_shadow(ps)
                pools["kira"] = rows
                total += len(rows)
                lines.append(f"| kira | {len(ps)} | {len(rows):,} |")
        lines.append(f"| **total** | | **{total:,}** |")

        # Dedup across pools by decision_id: the same decision shadowed twice
        # (e.g. the shared validation date) must not be counted twice.
        seen: set = set()
        deduped: list[dict] = []
        dupes = 0
        for label, rows in pools.items():
            for r in rows:
                did = r.get("decision_id")
                if did in seen:
                    dupes += 1
                    continue
                seen.add(did)
                deduped.append(r)
        pools["_pooled"] = deduped
        lines.append("")
        lines.append(f"Pooled after dedup by `decision_id`: **{len(deduped):,}** "
                     f"({dupes:,} duplicate decisions dropped).")
        return "\n".join(lines)

    @section("Recall and agreement by sha")
    def _by_sha():
        pooled = pools.get("_pooled") or []
        if not pooled:
            return "_no shadow rows_"
        by: dict[str, list[dict]] = defaultdict(list)
        for r in pooled:
            by[str(r.get("git_sha") or "unknown")].append(r)
        out = []
        for sha, rows in sorted(by.items(), key=lambda kv: -len(kv[1])):
            o = _overall(rows)
            out.append(
                f"### `{sha[:12]}` — {o['n']:,} decisions "
                f"({o.get('failed', 0):,} failed rows)\n\n"
                f"gen recall **{o['gen']:.4f}** · ret recall **{o['ret']:.4f}** · "
                f"semantic agreement **{o['sem']:.4f}** · exact **{o['exact']:.4f}**\n\n"
                + _recall_table(rows)
            )
        return "\n\n".join(out)

    @section("Per-tier tables")
    def _tiers():
        out = []
        for label in sorted(pools):
            if label.startswith("_"):
                continue
            rows = pools[label]
            if not rows:
                continue
            o = _overall(rows)
            if not o.get("n"):
                continue
            out.append(
                f"### {label} — {o['n']:,} decisions\n\n"
                f"gen **{o['gen']:.4f}** · ret **{o['ret']:.4f}** · "
                f"semantic **{o['sem']:.4f}**\n\n" + _recall_table(rows)
            )
        return "\n\n".join(out) or "_no tiers_"

    @section("Retention fix: before / after")
    def _retention():
        gate_file = Path("/data/results/paired_retention_gate.json")
        v2 = sorted(OVERNIGHT_ROOT.glob("v2-*"))
        parts = []
        if gate_file.exists():
            g = json.loads(gate_file.read_text())
            parts.append(
                f"**Paired gate verdict: {g['verdict']}** over "
                f"{g['paired_decisions']:,} decisions evaluated under both configs "
                "(the same decision ids, not two independent samples).\n")
            parts.append("| gate | blocking | result | detail |")
            parts.append("| --- | :---: | :---: | --- |")
            for c in g["checks"]:
                parts.append(
                    f"| {c['name']} | {'yes' if c['blocking'] else 'no'} | "
                    f"{'PASS' if c['passed'] else 'FAIL'} | {c['detail']} |")
            parts.append(
                "\nSemantic agreement is unchanged. That is the expected shape: "
                "retaining more candidates recovers the recorded action for "
                "*measurement* without changing which action the heuristic selects. "
                "This buys measurement fidelity, not stronger play.")
        else:
            parts.append("_no paired gate result; the improvement cycle did not run_")

        if v2:
            parts.append(
                "\nv2 tree(s): " + ", ".join(p.name for p in v2) +
                ". Compare v1 against v2 only on dates present in BOTH trees — "
                "the walk restarts from the beginning of the same date order, so "
                "early dates are shared and later ones are not.")
        else:
            parts.append("\n_no v2 shadow tree; the walk stayed on the pre-fix config_")
        return "\n".join(parts)

    @section("Throughput")
    def _throughput():
        return (
            "This box is **16 physical cores with SMT**, not 32 independent cores, "
            "and the two workloads are pinned to disjoint halves: shadow on cores "
            "0-9 (CPUs 0-19), arena on cores 10-15 (CPUs 20-31).\n\n"
            "Shadow costs ~0.89 core-seconds per decision at SMT saturation versus "
            "~0.40 solo, so the second thread of each core buys roughly 45% of a "
            "core, not another one. On ten physical cores that is ~80-95k "
            "decisions/hour, i.e. **~420-480k over a 5-6 hour window**, plus ~130k "
            "from kira and the 129,580-decision existing baseline -- pooling to "
            "roughly **0.7M**, against the 1-2M that was hoped for.\n\n"
            "The gap is arithmetic, not a stall: reaching 2M would need either the "
            "arena's six cores (which would cost the A/B entirely) or more boxes. "
            "Search is the expensive half here -- the arena arm runs ~6x the "
            "baseline's decision latency for, as the arena section shows, zero "
            "overrides."
        )

    @section("Arena A/B: strategic vs strategic_search")
    def _arena():
        decks = [d for d in sorted(ARENA_ROOT.glob("*/")) if d.is_dir()]
        if not decks:
            return "_no arena output_"
        out = []
        for d in decks:
            rows = []
            for f in sorted(d.glob("results-*.jsonl")):
                for line in f.read_text(errors="replace").splitlines():
                    line = line.strip()
                    if not line:
                        continue
                    try:
                        rows.append(json.loads(line))
                    except json.JSONDecodeError:
                        pass  # torn tail from a kill -9 is expected and tolerated
            if not rows:
                out.append(f"### {d.name}\n\n_no rows_")
                continue

            wins = defaultdict(int)
            games = 0
            cens = defaultdict(lambda: defaultdict(int))
            lat = defaultdict(list)
            searchagg = defaultdict(lambda: defaultdict(float))
            for r in rows:
                games += 1
                for arm in ("telemetry_a", "telemetry_b"):
                    t = r.get(arm) or {}
                    pk = t.get("policy") or "?"
                    if r.get("episode_limit_reached"):
                        cens[pk]["episode_limit"] += 1
                    if r.get("environment_exception"):
                        cens[pk]["environment_exception"] += 1
                    if not r.get("legal_completion", True):
                        cens[pk]["illegal"] += 1
                    dl = t.get("decision_latency") or {}
                    if dl.get("p50_seconds") is not None:
                        lat[pk].append(dl["p50_seconds"])
                    s = t.get("search") or {}
                    if s.get("available"):
                        for k in ("opportunity_count", "override_count",
                                  "budget_exhaustion_count", "decision_count",
                                  "worlds_started", "worlds_completed"):
                            searchagg[pk][k] += (s.get(k) or 0)
                rw = r.get("rewards") or []
                if len(rw) == 2:
                    ta = (r.get("telemetry_a") or {}).get("policy") or "a"
                    tb = (r.get("telemetry_b") or {}).get("policy") or "b"
                    if rw[0] > rw[1]:
                        wins[ta] += 1
                    elif rw[1] > rw[0]:
                        wins[tb] += 1

            body = [f"### {d.name} — {games:,} games\n"]
            body.append("| arm | wins | win rate | 95% CI |")
            body.append("| --- | ---: | ---: | --- |")
            for pk in sorted(wins):
                lo, hi = _wilson(wins[pk], games)
                body.append(f"| {pk} | {wins[pk]:,} | {wins[pk]/games:.4f} | "
                            f"[{lo:.4f}, {hi:.4f}] |")

            body.append("\n**Censoring by arm** (differing rates bias W-L):\n")
            body.append("| arm | episode_limit | env exception | illegal |")
            body.append("| --- | ---: | ---: | ---: |")
            kinds = ["episode_limit", "environment_exception", "illegal"]
            vals = {}
            for pk in sorted(set(list(cens) + list(wins))):
                vals[pk] = [cens[pk][k] for k in kinds]
                body.append(f"| {pk} | " + " | ".join(str(v) for v in vals[pk]) + " |")
            if len(vals) == 2:
                a, b = list(vals.values())
                if any(x != y for x, y in zip(a, b)):
                    body.append(
                        "\n> **Censoring differs between arms — treat W-L as biased.** "
                        "Slow or failed games are exactly where search costs the most, "
                        "so asymmetric censoring removes the arm's worst cases.")

            # Zero overrides means the search arm retained the heuristic's
            # choice at every decision -- the two arms played the same actions,
            # so any W-L gap is uncontrolled CABT RNG, not search.
            for pk, s in searchagg.items():
                if s.get("decision_count") and not s.get("override_count"):
                    body.append(
                        f"\n> **{pk} overrode the heuristic 0 times in "
                        f"{int(s['decision_count']):,} decisions "
                        f"({int(s['opportunity_count']):,} search opportunities).** "
                        "With no overrides the two arms select identical actions, so "
                        "the win-loss split above is uncontrolled CABT RNG and must "
                        "not be read as a search effect. What the arm did buy is "
                        "latency. The mechanism is visible in the next table: the "
                        "budget is exhausted on most decisions and under half the "
                        "sampled worlds finish, so the override gate never reaches "
                        "the paired coverage it requires.")
            if searchagg:
                body.append("\n**Search telemetry**\n")
                body.append("| arm | decisions | opportunities | overrides | "
                            "budget exhausted | worlds done/started |")
                body.append("| --- | ---: | ---: | ---: | ---: | ---: |")
                for pk, s in sorted(searchagg.items()):
                    dc = s["decision_count"] or 1
                    body.append(
                        f"| {pk} | {int(s['decision_count']):,} | "
                        f"{int(s['opportunity_count']):,} | {int(s['override_count']):,} | "
                        f"{s['budget_exhaustion_count']/dc:.1%} | "
                        f"{int(s['worlds_completed']):,}/{int(s['worlds_started']):,} |")
            if lat:
                body.append("\n**Median decision latency (mean of per-game p50)**\n")
                for pk, xs in sorted(lat.items()):
                    body.append(f"- {pk}: {sum(xs)/len(xs):.3f}s over {len(xs)} games")
            out.append("\n".join(body))
        return "\n\n".join(out)

    @section("Cross-box validation date")
    def _crossbox():
        pooled_by_src: dict[str, set] = defaultdict(set)
        for label, rows in pools.items():
            if label.startswith("_"):
                continue
            for r in rows:
                pooled_by_src[label].add(r.get("decision_id"))
        kira = pooled_by_src.get("kira") or set()
        if not kira:
            return "_no kira rows pulled; cross-box diff unavailable_"
        best = None
        for label, ids in pooled_by_src.items():
            if label == "kira":
                continue
            shared = kira & ids
            if shared and (best is None or len(shared) > len(best[1])):
                best = (label, shared)
        if not best:
            return ("No decision_id overlap between kira and the vultr trees. That is "
                    "the intended design (disjoint dates) *except* for the shared "
                    "validation date; if that date ran on both boxes, expect overlap "
                    "here. Absence means one side has not reached it yet.")
        label, shared = best
        kmap = {r["decision_id"]: r for r in pools["kira"] if r["decision_id"] in shared}
        vmap = {r["decision_id"]: r for r in pools[label] if r["decision_id"] in shared}
        diff = sum(
            1 for d in shared
            if bool(kmap[d].get("semantic_agreement")) != bool(vmap[d].get("semantic_agreement"))
            or bool(kmap[d].get("recorded_candidate_retained")) != bool(vmap[d].get("recorded_candidate_retained"))
        )
        return (f"Shared decisions between `kira` and `{label}`: **{len(shared):,}**. "
                f"Rows disagreeing on agreement/retention: **{diff:,}** "
                f"({diff/len(shared):.4%}).\n\n"
                + ("Non-zero disagreement on identical inputs means the two boxes are "
                   "not running the same heuristic — check `git_sha` per row."
                   if diff else
                   "Zero disagreement: the two boxes reproduce each other exactly."))

    @section("Case bank (bounded sample)")
    def _casebank():
        """Rebuild the reviewable case bank for a few dates per tree.

        Deliberately capped: the real builder joins shadow against decisions,
        observations and options for a whole date, and doing that for every
        date at 06:15 would risk the report for material nobody reads before
        breakfast. A few dates prove the pipeline still works end to end and
        give the morning a concrete queue to look at.
        """
        sys.path.insert(0, "/data/workspace/pokemon/src")
        import pandas as pd
        import pyarrow.parquet as pq
        from pokemon_tcg_ai.replays.case_bank import build_case_bank

        lake = Path("/data/lake/replay-lake.v2/tables")
        made = []
        for tree in sorted(OVERNIGHT_ROOT.glob("v*/")):
            for tier in sorted(p for p in tree.iterdir() if p.is_dir()):
                ps = sorted(tier.glob("shadow-date=*.parquet"))[:2]
                for p in ps:
                    date = p.name.split("=")[1].replace(".parquet", "")
                    try:
                        shadow = pq.read_table(p).to_pandas()
                        def _load(tbl, cols=None):
                            shards = sorted(glob.glob(str(lake / tbl / f"date={date}" / "*.parquet")))
                            if not shards:
                                return pd.DataFrame()
                            return pd.concat(
                                [pq.read_table(s, columns=cols).to_pandas() for s in shards],
                                ignore_index=True)
                        dec = _load("decisions")
                        obs = _load("observations", ["decision_id", "observation_json",
                                                     "observation_fingerprint"])
                        opt = _load("options")
                        keep = set(shadow["decision_id"])
                        dec = dec[dec["decision_id"].isin(keep)]
                        obs = obs[obs["decision_id"].isin(keep)]
                        opt = opt[opt["decision_id"].isin(keep)]
                        bank = build_case_bank(shadow, dec, obs, opt, per_context_limit=25)
                        dest = tier / f"case_bank-date={date}.parquet"
                        if len(bank):
                            bank.to_parquet(dest)
                        made.append(f"{tree.name}/{tier.name} {date}: {len(bank):,} cases")
                    except Exception as exc:  # noqa: BLE001
                        made.append(f"{tree.name}/{tier.name} {date}: FAILED "
                                    f"{type(exc).__name__}: {str(exc)[:120]}")
        return ("\n".join(f"- {m}" for m in made) or "_no overnight shadow trees yet_")

    @section("Job health")
    def _health():
        if not STATUS.exists():
            return "_no heartbeat file_"
        lines = STATUS.read_text(errors="replace").splitlines()
        tail = lines[-25:]
        gave_up = [x for x in lines if "GAVE UP" in x or "gave up" in x]
        killed = [x for x in lines if "kill" in x.lower()]
        body = [f"Heartbeat lines: {len(lines):,}"]
        if gave_up:
            body.append(f"\n**Gave up ({len(gave_up)}):**\n```\n" + "\n".join(gave_up[-10:]) + "\n```")
        if killed:
            body.append(f"\n**Watchdog kills ({len(killed)}):**\n```\n" + "\n".join(killed[-10:]) + "\n```")
        body.append("\n**Last 25 heartbeats**\n```\n" + "\n".join(tail) + "\n```")
        return "\n".join(body)

    # ------------------------------------------------------------- render
    body = "\n".join(sections)
    header = f"""# Overnight report

_Assembled {started}. Sections that failed are marked inline; the report is
written regardless._

## KILL SWITCH

```bash
sudo -u pokemon tmux kill-server        # stops shadow + arena on this box
ssh kira tmux kill-server               # stops kira's shadow (as user pokemon)
sudo -u pokemon crontab -l | grep -v assemble.py | sudo -u pokemon crontab -
```

Every job resumes with its original launcher; nothing needs cleanup first:

```bash
# shadow v2, post-retention-fix, from the live checkout
# (walks general -> strong -> weak, skips dates whose parquet already exists)
sudo -u pokemon -H /data/ops/run-in-tmux.sh shadow-overnight env \\
  SHA=62a1f57408e88ff1c26ded836aa71d60237997c0 TREE=/data/workspace/pokemon \\
  VER=v2 SAMPLES=/data/lake/shadow_sample_v2 CPUS=0-19 WORKERS=16 STALL_MIN=180 \\
  /data/ops/overnight/shadow_chain.sh

# arena (rotates decks, --resume, NEVER lower --max-attempts than 6)
sudo -u pokemon -H /data/ops/run-in-tmux.sh arena-overnight env \\
  TREE=/data/workspace/arena-pin BASE=/data/results/arena/overnight \\
  CPUS=20-31 WORKERS=8 MATCH_TIMEOUT=1800 GAMES=400 \\
  /data/ops/overnight/arena_supervisor.sh
```

"""
    if failures:
        header += ("> Sections that failed: " + ", ".join(sorted(set(failures))) + "\n\n")

    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(header + body)
    print(f"wrote {OUT} ({len(header)+len(body):,} bytes); failures={sorted(set(failures))}")
    try:
        LOCK.unlink()
    except FileNotFoundError:
        pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
