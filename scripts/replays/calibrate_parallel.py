"""Calibration and worker-throughput benchmarks for semantic lake ingest.

Runs representative episode budgets and worker counts, then compares
one-worker versus multi-worker content fingerprints on the same input.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.lake_paths import (
    INVENTORY_ROOT,
    REPORT_ROOT,
    VOLUME_ROOT,
    require_volume_layout,
)
from pokemon_tcg_ai.replays.parallel_ingest import run_ingest


def _is_under(path: Path, parent: Path) -> bool:
    try:
        path.resolve().relative_to(parent.resolve())
    except ValueError:
        return False
    return True


def _storage_bytes(root: Path) -> int:
    return sum(path.stat().st_size for path in root.rglob("*") if path.is_file())


def _load_inventory(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _resolve_sources(inventory: dict, dates: list[str] | None) -> list[dict]:
    sources = list(inventory["sources"])
    if dates:
        wanted = set(dates)
        sources = [row for row in sources if row["date"] in wanted]
    resolved = []
    for row in sources:
        item = dict(row)
        path = Path(item["path"])
        if not path.is_absolute():
            path = _REPO_ROOT / path
        item["path"] = str(path)
        item["path_resolved"] = str(path)
        resolved.append(item)
    return resolved


def _run(
    *,
    label: str,
    sources: list[dict],
    lake_root: Path,
    workers: int,
    episode_limit: int | None,
    host: dict,
    episode_batch_size: int | None = None,
    enforce_volume: bool,
    cleanup_root: Path,
) -> dict:
    if lake_root.exists():
        if not _is_under(lake_root, cleanup_root):
            raise RuntimeError(
                f"refusing to remove calibration lake outside {cleanup_root}: {lake_root}"
            )
        shutil.rmtree(lake_root)
    lake_root.mkdir(parents=True, exist_ok=True)
    started = time.perf_counter()
    summary = run_ingest(
        sources,
        lake_root=lake_root,
        worker_count=workers,
        episode_limit_per_archive=episode_limit,
        episode_batch_size=episode_batch_size,
        host=host,
        benchmark={
            "label": label,
            "workers": workers,
            "episode_batch_size": episode_batch_size,
        },
        enforce_volume=enforce_volume,
    )
    elapsed = time.perf_counter() - started
    episodes = sum(int(row.get("episode_count") or 0) for row in summary["results"])
    decisions = sum(int(row.get("decision_count") or 0) for row in summary["results"])
    fingerprints = sorted(
        (
            row["date"],
            row.get("shard_index", 0),
            row["batch_fingerprint"],
        )
        for row in summary["results"]
    )
    return {
        "label": label,
        "workers": workers,
        "episode_limit_per_archive": episode_limit,
        "episode_batch_size": episode_batch_size,
        "elapsed_seconds": elapsed,
        "episodes": episodes,
        "decisions": decisions,
        "episodes_per_sec": episodes / elapsed if elapsed else None,
        "decisions_per_sec": decisions / elapsed if elapsed else None,
        "batch_fingerprints": fingerprints,
        "results": summary["results"],
        "storage_bytes_written": _storage_bytes(lake_root),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--inventory",
        default=str(INVENTORY_ROOT / "corpus_inventory.json"),
    )
    parser.add_argument(
        "--out",
        help="report directory; required when the replay volume is unavailable",
    )
    parser.add_argument(
        "--lake-parent",
        help="parent directory for disposable calibration lakes (default: <out>/lakes)",
    )
    parser.add_argument(
        "--dates",
        action="append",
        default=[],
        help="calibration dates; defaults to all dates so throughput reaches budget",
    )
    parser.add_argument(
        "--correctness-episodes",
        type=int,
        default=1000,
    )
    parser.add_argument(
        "--throughput-episodes",
        type=int,
        default=10000,
    )
    parser.add_argument(
        "--workers",
        default="1,4,6,7",
        help="comma-separated worker counts for throughput sweep",
    )
    parser.add_argument(
        "--skip-throughput",
        action="store_true",
        help="only run the 1-worker correctness sample",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=500,
        help="episode member-range batch size for multi-worker throughput runs",
    )
    args = parser.parse_args(argv)

    inventory = _load_inventory(Path(args.inventory))
    dates = args.dates or []
    sources = _resolve_sources(inventory, dates)
    # Prefer the small first-day archive for correctness, then a large day.
    sources = sorted(sources, key=lambda row: row["date"])
    if args.out:
        out_dir = Path(args.out)
    else:
        try:
            require_volume_layout(create=True)
        except RuntimeError as exc:
            parser.error(f"replay volume unavailable; pass --out explicitly ({exc})")
        out_dir = REPORT_ROOT / "parallel_benchmark"
    lake_parent = Path(args.lake_parent) if args.lake_parent else out_dir / "lakes"
    on_volume = _is_under(out_dir, VOLUME_ROOT) or _is_under(lake_parent, VOLUME_ROOT)
    if on_volume:
        require_volume_layout(create=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    lake_parent.mkdir(parents=True, exist_ok=True)
    host = inventory.get("host", {})

    report: dict = {
        "benchmark_version": "replay-parallel-benchmark.v1",
        "dates": dates,
        "host": host,
        "volume_root": str(VOLUME_ROOT),
        "runs": [],
    }

    correctness_root = lake_parent / "correctness_lake"
    print(
        f"correctness pass: up to {args.correctness_episodes} episodes/archive "
        f"on { [s['date'] for s in sources] }",
        flush=True,
    )
    correctness = _run(
        label="correctness_1k",
        sources=sources[:1],
        lake_root=correctness_root,
        workers=1,
        episode_limit=args.correctness_episodes,
        host=host,
        enforce_volume=on_volume,
        cleanup_root=out_dir,
    )
    report["runs"].append(correctness)
    print(
        f"correctness: {correctness['episodes']} episodes, "
        f"{correctness['decisions']} decisions, "
        f"{correctness['episodes_per_sec']:.2f} ep/s",
        flush=True,
    )

    if not args.skip_throughput:
        worker_counts = [int(part) for part in args.workers.split(",") if part]
        # Use multiple date partitions where needed to meet the requested
        # budget rather than silently benchmarking a smaller sample.
        remaining = int(args.throughput_episodes)
        throughput_sources = []
        for source in sorted(sources, key=lambda row: -int(row["size_bytes"])):
            if remaining <= 0:
                break
            capped = dict(source)
            capped["index_episode_count"] = min(
                int(capped["index_episode_count"]), remaining
            )
            throughput_sources.append(capped)
            remaining -= int(capped["index_episode_count"])
        benchmark_budget = sum(
            int(source["index_episode_count"]) for source in throughput_sources
        )
        for workers in worker_counts:
            label = f"throughput_w{workers}"
            lake_root = lake_parent / f"lake_{label}"
            print(
                f"{label}: episodes<={benchmark_budget} batch={args.batch_size} "
                f"archives={','.join(source['date'] for source in throughput_sources)}",
                flush=True,
            )
            run = _run(
                label=label,
                sources=throughput_sources,
                lake_root=lake_root,
                workers=workers,
                episode_limit=None,
                host=host,
                episode_batch_size=args.batch_size,
                enforce_volume=on_volume,
                cleanup_root=lake_parent,
            )
            report["runs"].append(run)
            print(
                f"{label}: {run['episodes']} ep in {run['elapsed_seconds']:.1f}s "
                f"({run['episodes_per_sec']:.2f} ep/s)",
                flush=True,
            )

        # Determinism: compare worker=1 fingerprints with best multi-worker.
        one = next(run for run in report["runs"] if run["workers"] == 1 and run["label"].startswith("throughput"))
        multi_runs = [
            run
            for run in report["runs"]
            if run["workers"] > 1 and run["label"].startswith("throughput")
        ]
        determinism = []
        for run in multi_runs:
            match = one["batch_fingerprints"] == run["batch_fingerprints"]
            determinism.append(
                {
                    "workers": run["workers"],
                    "matches_one_worker": match,
                    "one_worker_fingerprints": one["batch_fingerprints"],
                    "multi_worker_fingerprints": run["batch_fingerprints"],
                }
            )
        report["determinism"] = determinism

        # Choose best sustained throughput that leaves a core free when helpful.
        ranked = sorted(
            [
                run
                for run in report["runs"]
                if run["label"].startswith("throughput")
            ],
            key=lambda run: (
                -(run["episodes_per_sec"] or 0),
                run["workers"],
            ),
        )
        chosen = ranked[0] if ranked else None
        # Prefer 6/7 if within 5% of the top rate.
        if ranked:
            best_rate = ranked[0]["episodes_per_sec"] or 0
            preferred = [
                run
                for run in ranked
                if run["workers"] in {6, 7}
                and (run["episodes_per_sec"] or 0) >= 0.95 * best_rate
            ]
            if preferred:
                chosen = sorted(preferred, key=lambda run: -run["workers"])[0]
        report["chosen_workers"] = None if chosen is None else chosen["workers"]
        report["chosen_rationale"] = {
            "selected": None if chosen is None else chosen,
            "note": (
                "Prefer the highest sustained episodes/sec among worker counts "
                "that leave one core free (6 or 7) when within 5% of the peak."
            ),
        }

    (out_dir / "parallel_benchmark.json").write_text(
        json.dumps(report, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    lines = [
        "# Parallel ingest benchmark",
        "",
        f"Dates: {', '.join(dates)}",
        "",
        "| label | workers | episodes | ep/s | decisions/s | storage bytes |",
        "| --- | ---: | ---: | ---: | ---: | ---: |",
    ]
    for run in report["runs"]:
        lines.append(
            f"| {run['label']} | {run['workers']} | {run['episodes']} | "
            f"{(run['episodes_per_sec'] or 0):.2f} | "
            f"{(run['decisions_per_sec'] or 0):.1f} | "
            f"{run['storage_bytes_written']} |"
        )
    if report.get("chosen_workers") is not None:
        lines.extend(
            [
                "",
                f"**Chosen worker count:** {report['chosen_workers']}",
            ]
        )
    for item in report.get("determinism", []):
        lines.append(
            f"- workers={item['workers']} fingerprint match vs 1-worker: "
            f"**{item['matches_one_worker']}**"
        )
    (out_dir / "parallel_benchmark.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8"
    )
    print(f"wrote {out_dir / 'parallel_benchmark.md'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
