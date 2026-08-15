"""Shadow the unchanged current heuristic using compact lake observations.

Processes one date partition at a time so observation JSON stays within RAM.
Use ``--workers`` to process multiple dates concurrently.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.lake_paths import (
    LAKE_ROOT,
    REPORT_ROOT,
    SHADOW_ROOT,
    SHADOW_TRACE_VERSION,
)
from pokemon_tcg_ai.replays.lake_read import list_dates, load_table, write_report
from pokemon_tcg_ai.replays.lake_write import atomic_write_parquet
from pokemon_tcg_ai.replays.shadow import shadow_heuristic


def _configure_worker_threads() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, "1")


def _summarize_date_rows(rows: pd.DataFrame, *, date: str, path: Path) -> dict[str, Any]:
    """Return a JSON/pickle-friendly aggregate for one durable shadow shard."""
    done = rows[rows["status"] == "completed"]
    by_select = (
        done["select_type"].astype(str).value_counts().to_dict() if not done.empty else {}
    )
    return {
        "date": date,
        "path": str(path),
        "rows": int(len(rows)),
        "completed": int(len(done)),
        "failed": int((rows["status"] == "failed").sum()),
        "gen_hits": int(done["recorded_candidate_generated"].fillna(False).sum())
        if not done.empty
        else 0,
        "ret_hits": int(done["recorded_candidate_retained"].fillna(False).sum())
        if not done.empty
        else 0,
        "semantic_hits": int(done["semantic_agreement"].fillna(False).sum())
        if not done.empty
        else 0,
        "exact_hits": int(done["exact_agreement"].fillna(False).sum())
        if not done.empty
        else 0,
        "by_select": {str(k): int(v) for k, v in by_select.items()},
    }


def _shadow_one_date(args: tuple[str, str, str, bool, bool]) -> dict[str, Any] | None:
    root_s, shadow_root_s, date, include_forced, resume = args
    _configure_worker_threads()
    root = Path(root_s)
    shadow_root = Path(shadow_root_s)
    path = shadow_root / f"shadow-date={date}" / "heuristic-shadow.parquet"
    if resume and path.exists():
        print(f"shadow {date} skipped (checkpoint)", flush=True)
        return _summarize_date_rows(pd.read_parquet(path), date=date, path=path)

    print(f"shadow {date}", flush=True)
    # Date-scoped inventory avoids cross-partition duplicate card rows and
    # keeps each worker from loading the full corpus deck_cards table.
    deck_cards = load_table("deck_cards", root=root, dates=[date])
    rows = shadow_heuristic(
        load_table("observations", root=root, dates=[date]),
        load_table("decisions", root=root, dates=[date]),
        load_table("options", root=root, dates=[date]),
        load_table("seats", root=root, dates=[date]),
        deck_cards,
        include_forced=include_forced,
    )
    if rows.empty:
        return None
    atomic_write_parquet(rows, path)
    summary = _summarize_date_rows(rows, date=date, path=path)
    print(
        f"shadow {date}: rows={summary['rows']} failed={summary['failed']}",
        flush=True,
    )
    return summary


def main(argv: list[str] | None = None) -> int:
    _configure_worker_threads()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-root", default=str(LAKE_ROOT))
    parser.add_argument("--shadow-root", default=str(SHADOW_ROOT))
    parser.add_argument("--report-root", default=str(REPORT_ROOT))
    parser.add_argument("--dates", action="append", default=[])
    parser.add_argument("--include-forced", action="store_true")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument(
        "--resume",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse already-written date shadow shards after an interruption.",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    # Observation JSON is large; cap concurrency on 30GiB hosts while allowing
    # a checkpoint-safe four-worker trial.
    if args.workers > 4:
        print(
            f"warning: clamping shadow --workers from {args.workers} to 4 for RAM safety",
            flush=True,
        )
        args.workers = 4
    root = Path(args.lake_root)
    shadow_root = Path(args.shadow_root)
    dates = args.dates or list_dates("episodes", root=root)
    print(f"shadow dates={len(dates)} workers={args.workers}", flush=True)

    jobs = [
        (str(root), str(shadow_root), date, args.include_forced, args.resume)
        for date in dates
    ]
    if args.workers == 1:
        partials = [_shadow_one_date(job) for job in jobs]
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as executor:
            partials = list(executor.map(_shadow_one_date, jobs))

    paths: list[str] = []
    total_rows = 0
    completed = 0
    failed = 0
    gen_hits = 0
    ret_hits = 0
    semantic_hits = 0
    exact_hits = 0
    by_select: Counter[str] = Counter()
    for partial in partials:
        if partial is None:
            continue
        paths.append(partial["path"])
        total_rows += int(partial["rows"])
        completed += int(partial["completed"])
        failed += int(partial["failed"])
        gen_hits += int(partial["gen_hits"])
        ret_hits += int(partial["ret_hits"])
        semantic_hits += int(partial["semantic_hits"])
        exact_hits += int(partial["exact_hits"])
        by_select.update(partial["by_select"])

    summary = {
        "report_version": "replay-heuristic-shadow-report.v1",
        "shadow_version": SHADOW_TRACE_VERSION,
        "rows": total_rows,
        "completed": completed,
        "failed": failed,
        "candidate_generation_recall": (gen_hits / completed) if completed else None,
        "candidate_retention_recall": (ret_hits / completed) if completed else None,
        "semantic_agreement": (semantic_hits / completed) if completed else None,
        "exact_agreement": (exact_hits / completed) if completed else None,
        "by_select_type": dict(sorted(by_select.items())),
        "shadow_paths": paths,
        "shadow_path": paths[0] if paths else None,
    }
    write_report(
        summary,
        "# Heuristic shadow report\n\n"
        "Candidate recall and disagreement are observational diagnostics; "
        "recorded agent actions do not prove counterfactual heuristic errors.\n",
        root=Path(args.report_root),
        stem="heuristic_shadow",
    )
    print(
        json.dumps(
            {k: summary[k] for k in summary if k not in {"by_select_type", "shadow_paths"}},
            sort_keys=True,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
