#!/usr/bin/env python3
"""Parametrize /data/ops/run_shadow.py for the overnight multi-tree run.

Why a patch script rather than hand edits: the module-level LAKE/SAMPLE/OUT
constants are read *inside* the worker function, and Python 3.14 defaults
multiprocessing to forkserver on Linux, so workers re-import this module rather
than inheriting the parent's memory. Assigning those globals in main() would
silently have no effect in the children -- they would keep writing to the
baseline tree. The config therefore has to be passed explicitly as a picklable
argument to every worker call.
"""

from __future__ import annotations

import re
import shutil
import sys
from pathlib import Path

SRC = Path("/data/ops/run_shadow.py")
BAK = Path("/data/ops/run_shadow.py.orig")


def patch(text: str) -> str:
    # 1. Defaults stay as module constants (they document the baseline tree),
    #    but everything runtime-variable now flows through cfg.
    text = text.replace(
        'LAKE = Path("/data/lake/replay-lake.v2/tables")\n'
        'SAMPLE = Path("/data/lake/shadow_sample")\n'
        'OUT = Path("/data/lake/shadow/replay-heuristic-shadow.v1")\n'
        'SHADOW_VERSION = "replay-heuristic-shadow.v1"\n',
        'DEFAULT_LAKE = Path("/data/lake/replay-lake.v2/tables")\n'
        'DEFAULT_SAMPLE = Path("/data/lake/shadow_sample")\n'
        'DEFAULT_OUT = Path("/data/lake/shadow/replay-heuristic-shadow.v1")\n'
        'DEFAULT_SHADOW_VERSION = "replay-heuristic-shadow.v1"\n',
    )

    # 2. Readers take the lake root explicitly.
    text = text.replace(
        'def _read(table: str, date: str, columns: list[str]) -> dict[str, list]:',
        'def _read(lake: Path, table: str, date: str, columns: list[str]) -> dict[str, list]:',
    )
    text = text.replace(
        'def _iter_shards(table: str, date: str, columns: list[str]):',
        'def _iter_shards(lake: Path, table: str, date: str, columns: list[str]):',
    )
    text = text.replace(
        'for shard in sorted(glob.glob(str(LAKE / table / f"date={date}" / "*.parquet"))):',
        'for shard in sorted(glob.glob(str(lake / table / f"date={date}" / "*.parquet"))):',
    )
    text = text.replace(
        'for shard in sorted(glob.glob(str(LAKE / "deck_cards" / "date=*" / "*.parquet"))):',
        'for shard in sorted(glob.glob(str(lake / "deck_cards" / "date=*" / "*.parquet"))):',
    )

    # 3. Worker takes cfg and rebinds the paths locally.
    text = text.replace(
        'def shadow_date(date: str) -> dict:\n'
        '    _single_threaded()\n'
        '    t_start = time.perf_counter()\n'
        '    dest = OUT / f"shadow-date={date}.parquet"\n',
        'def shadow_date(date: str, cfg: dict) -> dict:\n'
        '    _single_threaded()\n'
        '    t_start = time.perf_counter()\n'
        '    lake = Path(cfg["lake"])\n'
        '    sample_root = Path(cfg["sample"])\n'
        '    out = Path(cfg["out"])\n'
        '    shadow_version = cfg["shadow_version"]\n'
        '    git_sha = cfg["git_sha"]\n'
        '    dest = out / f"shadow-date={date}.parquet"\n',
    )
    text = text.replace(
        '    sample_path = SAMPLE / f"sample-date={date}.parquet"',
        '    sample_path = sample_root / f"sample-date={date}.parquet"',
    )
    text = text.replace('    OUT.mkdir(parents=True, exist_ok=True)\n    tmp = dest',
                        '    out.mkdir(parents=True, exist_ok=True)\n    tmp = dest')

    # 4. Every _read/_iter_shards call inside the worker gains the lake root.
    # Match call sites whose first argument is on the same line OR wrapped
    # onto the next one; the multi-line form is what the first pass missed.
    text = re.sub(r'\b_read\(\s*"', '_read(lake, "', text)
    text = re.sub(r'\b_iter_shards\(\s*\n(\s*)"', r'_iter_shards(\n\1lake, "', text)
    text = re.sub(r'\b_iter_shards\("', '_iter_shards(lake, "', text)

    # 5. Stamp provenance into every row. Without the sha, pooled trees from
    #    different commits are indistinguishable -- the exact defect that made
    #    the discovery-campaign divergence take four runs to attribute.
    text = text.replace(
        '                "shadow_version": SHADOW_VERSION,\n'
        '            }',
        '                "shadow_version": shadow_version,\n'
        '                "git_sha": git_sha,\n'
        '            }',
    )

    # 6. main(): full argument surface, cfg construction, explicit report path.
    text = text.replace(
        '    ap.add_argument("--workers", type=int, default=24)\n'
        '    ap.add_argument("--dates", action="append", default=[])\n'
        '    args = ap.parse_args()\n',
        '    ap.add_argument("--workers", type=int, default=24)\n'
        '    ap.add_argument("--dates", action="append", default=[])\n'
        '    ap.add_argument("--lake-root", default=str(DEFAULT_LAKE))\n'
        '    ap.add_argument("--sample-root", default=str(DEFAULT_SAMPLE))\n'
        '    ap.add_argument("--out", default=str(DEFAULT_OUT))\n'
        '    ap.add_argument("--report-out", default=None,\n'
        '                    help="default: <out>/shadow_report.json")\n'
        '    ap.add_argument("--shadow-version", default=DEFAULT_SHADOW_VERSION)\n'
        '    ap.add_argument("--git-sha", default=None,\n'
        '                    help="default: git rev-parse HEAD of cwd")\n'
        '    ap.add_argument("--workers-file", default=None,\n'
        '                    help="re-read each round; lets a supervisor step workers down")\n'
        '    args = ap.parse_args()\n'
        '\n'
        '    git_sha = args.git_sha\n'
        '    if not git_sha:\n'
        '        import subprocess\n'
        '        try:\n'
        '            git_sha = subprocess.run(\n'
        '                ["git", "rev-parse", "HEAD"], capture_output=True, text=True,\n'
        '                check=True).stdout.strip()\n'
        '        except Exception:\n'
        '            git_sha = "unknown"\n'
        '\n'
        '    cfg = {\n'
        '        "lake": args.lake_root,\n'
        '        "sample": args.sample_root,\n'
        '        "out": args.out,\n'
        '        "shadow_version": args.shadow_version,\n'
        '        "git_sha": git_sha,\n'
        '    }\n'
        '    sample_root = Path(args.sample_root)\n'
        '    out_root = Path(args.out)\n',
    )
    text = text.replace(
        '    dates = args.dates or sorted(\n'
        '        p.name.split("=")[1].replace(".parquet", "")\n'
        '        for p in SAMPLE.glob("sample-date=*.parquet")\n'
        '    )\n'
        '    print(f"shadow: {len(dates)} dates, {args.workers} workers", flush=True)\n'
        '    OUT.mkdir(parents=True, exist_ok=True)\n',
        '    dates = args.dates or sorted(\n'
        '        p.name.split("=")[1].replace(".parquet", "")\n'
        '        for p in sample_root.glob("sample-date=*.parquet")\n'
        '    )\n'
        '    print(f"shadow: {len(dates)} dates, {args.workers} workers", flush=True)\n'
        '    print(f"  lake={args.lake_root}\\n  sample={args.sample_root}\\n'
        '  out={args.out}\\n  sha={git_sha}", flush=True)\n'
        '    out_root.mkdir(parents=True, exist_ok=True)\n',
    )
    text = text.replace(
        '        futs = {ex.submit(shadow_date, d): d for d in dates}',
        '        futs = {ex.submit(shadow_date, d, cfg): d for d in dates}',
    )
    text = text.replace(
        '        "shadow_version": SHADOW_VERSION,\n'
        '        "rows": agg["rows"],',
        '        "shadow_version": args.shadow_version,\n'
        '        "git_sha": git_sha,\n'
        '        "rows": agg["rows"],',
    )
    # 7. The report wrote to OUT.parent, so two trees under one parent
    #    overwrote each other's summary. Default it inside the tree.
    text = text.replace(
        '    (OUT.parent / "shadow_report.json").write_text('
        'json.dumps(summary, indent=2, sort_keys=True))',
        '    report_out = Path(args.report_out) if args.report_out else (\n'
        '        out_root / "shadow_report.json")\n'
        '    report_out.parent.mkdir(parents=True, exist_ok=True)\n'
        '    report_out.write_text(json.dumps(summary, indent=2, sort_keys=True))',
    )
    return text


def main() -> int:
    original = SRC.read_text()
    if "DEFAULT_LAKE" in original:
        print("already parametrized; nothing to do")
        return 0
    if not BAK.exists():
        shutil.copy2(SRC, BAK)
    patched = patch(original)

    # Every substitution must have landed; a silent no-op here would send the
    # overnight run into the baseline tree.
    required = [
        "def shadow_date(date: str, cfg: dict)",
        '"git_sha": git_sha,',
        "--sample-root",
        "--report-out",
        "ex.submit(shadow_date, d, cfg)",
        "report_out.write_text",
        "def _read(lake: Path",
    ]
    # No reader call may survive without a lake root.
    for m in re.finditer(r'_(read|iter_shards)\(\s*\n?\s*"', patched_probe := patched):
        raise SystemExit(f"PATCH FAILED: reader call without lake root at offset {m.start()}")
    missing = [needle for needle in required if needle not in patched]
    if missing:
        print("PATCH FAILED, not writing. missing:", missing, file=sys.stderr)
        return 1
    for stale in ("SAMPLE /", "OUT /", "OUT.parent", "str(LAKE "):
        if stale in patched:
            print(f"PATCH FAILED, stale global reference remains: {stale!r}", file=sys.stderr)
            return 1

    SRC.write_text(patched)
    print(f"patched {SRC} (backup {BAK})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
