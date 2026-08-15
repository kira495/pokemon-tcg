"""Shadow a small bounded sample of recent decisions, then keep the shard.

Full-corpus shadowing costs hours; this produces a durable shard fast so the
critical case bank has something to rank. Writes incrementally per trajectory
so an interrupted run still leaves usable output.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.lake_paths import LAKE_ROOT, REPORT_ROOT, SHADOW_ROOT
from pokemon_tcg_ai.replays.lake_read import list_dates, load_table
from pokemon_tcg_ai.replays.lake_write import atomic_write_parquet
from pokemon_tcg_ai.replays.shadow import shadow_heuristic


def _log(msg: str) -> None:
    print(f"{datetime.now(timezone.utc).isoformat()} {msg}", flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-root", default=str(LAKE_ROOT))
    parser.add_argument("--shadow-root", default=str(SHADOW_ROOT))
    parser.add_argument("--report-root", default=str(REPORT_ROOT))
    parser.add_argument("--date", default=None, help="defaults to latest lake date")
    parser.add_argument("--target-decisions", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args(argv)

    root = Path(args.lake_root)
    shadow_root = Path(args.shadow_root)
    date = args.date or sorted(list_dates("episodes", root=root))[-1]
    _log(f"quick shadow date={date} target_decisions={args.target_decisions}")

    decisions = load_table("decisions", root=root, dates=[date])
    unforced = decisions[~decisions["forced_decision"].fillna(False)]
    pool = unforced if not unforced.empty else decisions

    # Whole episodes keep the stateful public-knowledge trajectory intact.
    counts = pool.groupby("episode_id").size().sort_index()
    shuffled = pd.Series(counts.index).sample(frac=1.0, random_state=args.seed)
    episode_ids: set[str] = set()
    budget = 0
    for episode_id in shuffled:
        episode_ids.add(episode_id)
        budget += int(counts.loc[episode_id])
        if budget >= args.target_decisions:
            break

    dec_sub = decisions[decisions["episode_id"].isin(episode_ids)]
    decision_ids = set(dec_sub["decision_id"])
    observations = load_table("observations", root=root, dates=[date])
    options = load_table("options", root=root, dates=[date])
    seats = load_table("seats", root=root, dates=[date])
    deck_cards = load_table("deck_cards", root=root, dates=[date])
    _log(
        f"sample episodes={len(episode_ids)} decisions={len(dec_sub)} "
        f"unforced_budget={budget}"
    )

    started = time.monotonic()

    def progress(episode_id: str, seat: int, rows_so_far: int) -> None:
        elapsed = time.monotonic() - started
        rate = rows_so_far / elapsed if elapsed > 0 else 0.0
        _log(
            f"trajectory {episode_id} seat={seat} rows={rows_so_far} "
            f"elapsed={elapsed:.1f}s rate={rate:.2f}/s"
        )

    rows = shadow_heuristic(
        observations[observations["decision_id"].isin(decision_ids)],
        dec_sub,
        options[options["decision_id"].isin(decision_ids)],
        seats[seats["episode_id"].isin(episode_ids)],
        deck_cards,
        include_forced=False,
        max_rows=args.target_decisions,
        on_progress=progress,
    )
    if rows.empty:
        _log("no shadow rows produced")
        return 1

    path = shadow_root / f"shadow-date={date}" / "heuristic-shadow.parquet"
    atomic_write_parquet(rows, path)

    done = rows[rows["status"] == "completed"]
    meta = {
        "date": date,
        "target_decisions": args.target_decisions,
        "episodes_sampled": len(episode_ids),
        "shadow_rows": int(len(rows)),
        "completed": int(len(done)),
        "failed": int((rows["status"] == "failed").sum()),
        "semantic_disagreements": int(
            (~done["semantic_agreement"].fillna(False).astype(bool)).sum()
        )
        if not done.empty
        else 0,
        "elapsed_seconds": round(time.monotonic() - started, 1),
        "path": str(path),
        "scope": "bounded recent-day sample, not full corpus",
    }
    (Path(args.report_root) / "scoped_shadow_meta.json").write_text(
        json.dumps(meta, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    _log(f"wrote shadow {json.dumps(meta, sort_keys=True)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
