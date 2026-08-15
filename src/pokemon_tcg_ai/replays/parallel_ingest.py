"""Archive-parallel semantic lake ingestion with resumable checkpoints."""

from __future__ import annotations

import os
import time
import traceback
import gc
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.replays.lake_paths import (
    LAKE_ROOT,
    RAW_ZIP_ROOT,
    TEMP_ROOT,
    VOLUME_ROOT,
    require_volume_layout,
)
from pokemon_tcg_ai.replays.lake_write import (
    completed_work_keys,
    load_checkpoint_rows,
    work_key,
    write_episode_batch,
    write_extraction_manifest,
    write_failure_checkpoint,
    write_parent_completion_checkpoint,
)
from pokemon_tcg_ai.replays.semantic import extract_episode
from pokemon_tcg_ai.replays.store import iter_zip_episodes


def _configure_worker_threads() -> None:
    """Prevent nested BLAS/Arrow thread storms under multiprocessing."""

    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, "1")


@dataclass(frozen=True, kw_only=True)
class WorkUnit:
    date: str
    zip_path: Path
    source_sha256: str
    size_bytes: int
    index_episode_count: int | None
    shard_index: int = 0
    member_start: int | None = None
    member_limit: int | None = None


def plan_archive_work(
    sources: Sequence[Mapping[str, Any]],
    *,
    zip_root: Path = RAW_ZIP_ROOT,
    largest_first: bool = True,
    episode_batch_size: int | None = None,
) -> list[WorkUnit]:
    """One work unit per daily archive, or per episode batch within archives.

    Prefer whole-archive units for the full corpus.  When
    ``episode_batch_size`` is set (calibration / few-archive benchmarks),
    split each archive into deterministic member ranges so multiple workers
    can share one ZIP without extracting it to disk.
    """

    units: list[WorkUnit] = []
    for source in sources:
        zip_path = Path(source["path"])
        if not zip_path.is_absolute():
            zip_path = Path(source.get("path_resolved", zip_path))
        if not zip_path.exists():
            candidate = zip_root / Path(source["path"]).name
            if candidate.exists():
                zip_path = candidate
            else:
                raise FileNotFoundError(source["path"])
        index_count = (
            int(source["index_episode_count"])
            if source.get("index_episode_count") is not None
            else None
        )
        size_bytes = int(source["size_bytes"])
        date = str(source["date"])
        source_sha256 = str(source["sha256"])
        if episode_batch_size is None or index_count is None:
            units.append(
                WorkUnit(
                    date=date,
                    zip_path=zip_path,
                    source_sha256=source_sha256,
                    size_bytes=size_bytes,
                    index_episode_count=index_count,
                )
            )
            continue
        shard_index = 0
        start = 0
        while start < index_count:
            units.append(
                WorkUnit(
                    date=date,
                    zip_path=zip_path,
                    source_sha256=source_sha256,
                    size_bytes=size_bytes,
                    index_episode_count=index_count,
                    shard_index=shard_index,
                    member_start=start,
                    member_limit=episode_batch_size,
                )
            )
            start += episode_batch_size
            shard_index += 1
    units.sort(
        key=lambda unit: (
            -unit.size_bytes if largest_first else unit.date,
            unit.date,
            unit.shard_index,
        )
    )
    return units


def _process_work_unit(
    unit: WorkUnit,
    *,
    lake_root: Path,
    card_db_path: Path,
    worker_count: int,
    episode_limit: int | None,
    stream_batch_size: int = 100,
) -> dict[str, Any]:
    _configure_worker_threads()
    started = time.perf_counter()
    try:
        cards = load_card_db(card_db_path)
        definition_index = build_definition_link_index(cards)
        seen = 0
        start = unit.member_start or 0
        # Prefer explicit member-range sharding; fall back to a simple prefix limit.
        if unit.member_limit is not None:
            limit = unit.member_limit
            if episode_limit is not None:
                limit = min(limit, episode_limit)
        else:
            limit = episode_limit
        # Archive-level work avoids repeated ZIP opens, but never retains a
        # whole day in memory. Child shards are durable/restartable batches;
        # only the parent checkpoint makes the archive work key complete.
        bounded_archive = unit.member_limit is None
        batch_size = stream_batch_size if bounded_archive else None
        child_base = (unit.shard_index + 1) * 1_000_000
        existing = {
            work_key(
                str(row["date"]),
                str(row["source_sha256"]),
                int(row.get("shard_index", 0)),
            ): row
            for row in load_checkpoint_rows(lake_root)
            if row.get("status") == "completed"
            and row.get("extraction_version") == "replay-semantic-extract.v2"
        }
        child_results: list[dict[str, Any]] = []
        recorded_child_keys: set[str] = set()
        buffered = []
        active_child_index: int | None = None

        def flush() -> None:
            nonlocal buffered, active_child_index
            if not buffered or active_child_index is None:
                return
            child_key = work_key(
                unit.date, unit.source_sha256, active_child_index
            )
            if child_key in existing:
                child_results.append(existing[child_key])
                recorded_child_keys.add(child_key)
            else:
                child_results.append(
                    write_episode_batch(
                        root=lake_root,
                        date=unit.date,
                        source_zip=unit.zip_path.name,
                        source_sha256=unit.source_sha256,
                        extractions=buffered,
                        shard_index=active_child_index,
                        worker_count=worker_count,
                        elapsed_seconds=None,
                        size_bytes=unit.size_bytes,
                        index_episode_count=unit.index_episode_count,
                        checkpoint_kind="archive_child",
                    )
                )
            buffered = []
            active_child_index = None
            gc.collect()

        for episode_id, document, payload in iter_zip_episodes(
            unit.zip_path,
            start=start,
            limit=limit,
        ):
            seen += 1
            child_index = (
                child_base + ((seen - 1) // batch_size) + 1
                if batch_size is not None
                else unit.shard_index
            )
            if active_child_index is not None and child_index != active_child_index:
                flush()
            active_child_index = child_index
            child_key = work_key(unit.date, unit.source_sha256, child_index)
            if child_key in existing:
                # The archive is re-streamed only to reach later missing
                # batches; completed child outputs are never reparsed.
                if child_key not in recorded_child_keys:
                    child_results.append(existing[child_key])
                    recorded_child_keys.add(child_key)
                continue
            buffered.append(
                extract_episode(
                    episode_id,
                    document,
                    date=unit.date,
                    source_zip=unit.zip_path.name,
                    source_zip_sha256=unit.source_sha256,
                    payload=payload,
                    cards=cards,
                    definition_index=definition_index,
                )
            )
        flush()
        if batch_size is None:
            checkpoint = child_results[0] if child_results else write_episode_batch(
                root=lake_root,
                date=unit.date,
                source_zip=unit.zip_path.name,
                source_sha256=unit.source_sha256,
                extractions=[],
                shard_index=unit.shard_index,
                worker_count=worker_count,
                elapsed_seconds=time.perf_counter() - started,
                size_bytes=unit.size_bytes,
                index_episode_count=unit.index_episode_count,
            )
        else:
            checkpoint = write_parent_completion_checkpoint(
                root=lake_root,
                date=unit.date,
                source_zip=unit.zip_path.name,
                source_sha256=unit.source_sha256,
                shard_index=unit.shard_index,
                worker_count=worker_count,
                child_checkpoints=child_results,
                elapsed_seconds=time.perf_counter() - started,
            )
        checkpoint["episodes_seen"] = seen
        checkpoint["member_start"] = start
        checkpoint["member_limit"] = limit
        checkpoint["episodes_per_sec"] = (
            seen / checkpoint["elapsed_seconds"]
            if checkpoint["elapsed_seconds"]
            else None
        )
        return checkpoint
    except Exception as exc:  # noqa: BLE001 - checkpoint failure, resume later
        detail = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()}"
        failure = write_failure_checkpoint(
            root=lake_root,
            date=unit.date,
            source_zip=unit.zip_path.name,
            source_sha256=unit.source_sha256,
            shard_index=unit.shard_index,
            detail=detail,
            worker_count=worker_count,
        )
        failure["status"] = "failed"
        failure["elapsed_seconds"] = time.perf_counter() - started
        raise


def _worker_entry(payload: dict[str, Any]) -> dict[str, Any]:
    unit = WorkUnit(
        date=payload["date"],
        zip_path=Path(payload["zip_path"]),
        source_sha256=payload["source_sha256"],
        size_bytes=payload["size_bytes"],
        index_episode_count=payload.get("index_episode_count"),
        shard_index=payload.get("shard_index", 0),
        member_start=payload.get("member_start"),
        member_limit=payload.get("member_limit"),
    )
    return _process_work_unit(
        unit,
        lake_root=Path(payload["lake_root"]),
        card_db_path=Path(payload["card_db_path"]),
        worker_count=payload["worker_count"],
        episode_limit=payload.get("episode_limit"),
    )


def run_ingest(
    sources: Sequence[Mapping[str, Any]],
    *,
    lake_root: Path = LAKE_ROOT,
    zip_root: Path = RAW_ZIP_ROOT,
    card_db_path: Path = Path("data/EN_Card_Data.csv"),
    worker_count: int = 1,
    episode_limit_per_archive: int | None = None,
    episode_batch_size: int | None = None,
    host: Mapping[str, Any] | None = None,
    benchmark: Mapping[str, Any] | None = None,
    progress_callback: Any | None = None,
    projected_peak_bytes: int = 0,
    enforce_volume: bool = True,
) -> dict[str, Any]:
    """Ingest planned archives with one parallelism layer and checkpoints."""

    _configure_worker_threads()
    volume_info: dict[str, Any] = {}
    if (
        Path(lake_root).resolve() == LAKE_ROOT.resolve()
        and episode_limit_per_archive is not None
    ):
        raise RuntimeError(
            "refusing a partial ingest in the production lake root; use a "
            "separate calibration/smoke lake so its checkpoint cannot mask "
            "a full source shard"
        )
    if enforce_volume:
        resolved_lake_root = Path(lake_root).resolve()
        resolved_volume_root = VOLUME_ROOT.resolve()
        if resolved_lake_root == LAKE_ROOT.resolve():
            volume_info = require_volume_layout(
                projected_peak_bytes=projected_peak_bytes,
                create=True,
            )
        elif resolved_volume_root in resolved_lake_root.parents:
            volume_info = require_volume_layout(create=True)
            lake_root.mkdir(parents=True, exist_ok=True)
            # All overridden calibration/derived lake paths still spill under
            # the dedicated volume root, never the caller's current /tmp.
            temp_root = TEMP_ROOT
            temp_root.mkdir(parents=True, exist_ok=True)
            for name in ("TMPDIR", "TEMP", "TMP"):
                os.environ[name] = str(temp_root)
        else:
            raise RuntimeError(
                f"refusing lake root outside verified replay volume: {lake_root}"
            )
    else:
        lake_root.mkdir(parents=True, exist_ok=True)

    units = plan_archive_work(
        sources,
        zip_root=zip_root,
        episode_batch_size=episode_batch_size,
    )
    # When an episode prefix limit is requested without batching, keep one unit
    # per archive but stop early inside the worker.
    done = completed_work_keys(lake_root)
    pending = [
        unit
        for unit in units
        if work_key(unit.date, unit.source_sha256, unit.shard_index) not in done
    ]
    results: list[dict[str, Any]] = []
    failures: list[dict[str, Any]] = []

    if worker_count <= 1 or len(pending) <= 1:
        for unit in pending:
            try:
                result = _process_work_unit(
                    unit,
                    lake_root=lake_root,
                    card_db_path=card_db_path,
                    worker_count=1,
                    episode_limit=episode_limit_per_archive,
                )
                results.append(result)
                if progress_callback is not None:
                    progress_callback(result)
            except Exception as exc:  # noqa: BLE001
                failures.append(
                    {
                        "date": unit.date,
                        "source_sha256": unit.source_sha256,
                        "shard_index": unit.shard_index,
                        "error": str(exc),
                    }
                )
                if progress_callback is not None:
                    progress_callback(
                        {
                            "date": unit.date,
                            "episode_count": 0,
                            "decision_count": 0,
                            "quarantine_count": 0,
                            "episodes_per_sec": 0,
                            "batch_fingerprint": "failed",
                            "status": "failed",
                        }
                    )
    else:
        payloads = [
            {
                "date": unit.date,
                "zip_path": str(unit.zip_path),
                "source_sha256": unit.source_sha256,
                "size_bytes": unit.size_bytes,
                "index_episode_count": unit.index_episode_count,
                "shard_index": unit.shard_index,
                "member_start": unit.member_start,
                "member_limit": unit.member_limit,
                "lake_root": str(lake_root),
                "card_db_path": str(card_db_path),
                "worker_count": worker_count,
                "episode_limit": episode_limit_per_archive,
            }
            for unit in pending
        ]
        with ProcessPoolExecutor(max_workers=worker_count) as pool:
            futures = {
                pool.submit(_worker_entry, payload): payload
                for payload in payloads
            }
            for future in as_completed(futures):
                payload = futures[future]
                try:
                    result = future.result()
                    results.append(result)
                    if progress_callback is not None:
                        progress_callback(result)
                except Exception as exc:  # noqa: BLE001
                    failures.append(
                        {
                            "date": payload["date"],
                            "source_sha256": payload["source_sha256"],
                            "shard_index": payload.get("shard_index", 0),
                            "error": str(exc),
                        }
                    )

    manifest_path = write_extraction_manifest(
        lake_root,
        host=host or {},
        sources=sources,
        worker_count=worker_count,
        benchmark=benchmark,
        volume=volume_info,
    )
    return {
        "pending": len(pending),
        "completed_now": len(results),
        "skipped_existing": len(units) - len(pending),
        "failed": len(failures),
        "failures": failures,
        "results": results,
        "manifest_path": str(manifest_path),
        "volume": volume_info,
    }


__all__ = [
    "WorkUnit",
    "plan_archive_work",
    "run_ingest",
]
