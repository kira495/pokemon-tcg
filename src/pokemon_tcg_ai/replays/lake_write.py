"""Atomic shard writers and checkpoint manifests for the replay lake."""

from __future__ import annotations

import json
import os
import tempfile
from collections.abc import Mapping, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pandas as pd

from pokemon_tcg_ai.learning.contracts import canonical_fingerprint
from pokemon_tcg_ai.replays.lake_paths import (
    EXTRACTION_VERSION,
    LAKE_SCHEMA_VERSION,
    checkpoint_path,
    extraction_manifest_path,
    quarantine_path,
    shard_path,
    table_dir,
)
from pokemon_tcg_ai.replays.semantic import EpisodeExtraction, content_fingerprint_rows


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def atomic_write_parquet(frame: pd.DataFrame, path: Path) -> None:
    """Write Parquet via a same-directory temp file, then replace."""

    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp.parquet",
        dir=str(path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        frame.to_parquet(tmp_path, index=False)
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def atomic_write_json(payload: Mapping[str, Any], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        prefix=f".{path.name}.",
        suffix=".tmp.json",
        dir=str(path.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        tmp_path.write_text(
            json.dumps(dict(payload), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        os.replace(tmp_path, path)
    finally:
        if tmp_path.exists():
            tmp_path.unlink(missing_ok=True)


def append_jsonl(path: Path, row: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(dict(row), sort_keys=True) + "\n")


def load_checkpoint_rows(root: Path) -> list[dict[str, Any]]:
    path = checkpoint_path(root)
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def completed_work_keys(root: Path) -> set[str]:
    """Keys that must not be reprocessed: date|source_sha|shard_index|version."""

    done: set[str] = set()
    for row in load_checkpoint_rows(root):
        if row.get("status") != "completed":
            continue
        if row.get("extraction_version") != EXTRACTION_VERSION:
            continue
        done.add(
            f"{row['date']}|{row['source_sha256']}|{row.get('shard_index', 0)}"
        )
    return done


def work_key(date: str, source_sha256: str, shard_index: int = 0) -> str:
    return f"{date}|{source_sha256}|{shard_index}"


def write_failure_checkpoint(
    *,
    root: Path,
    date: str,
    source_zip: str,
    source_sha256: str,
    shard_index: int,
    detail: str,
    worker_count: int = 1,
) -> dict[str, Any]:
    checkpoint = {
        "status": "failed",
        "date": date,
        "source_zip": source_zip,
        "source_sha256": source_sha256,
        "shard_index": shard_index,
        "extraction_version": EXTRACTION_VERSION,
        "lake_schema_version": LAKE_SCHEMA_VERSION,
        "worker_count": worker_count,
        "detail": detail,
        "failed_at_utc": _now(),
    }
    append_jsonl(checkpoint_path(root), checkpoint)
    return checkpoint


def write_parent_completion_checkpoint(
    *,
    root: Path,
    date: str,
    source_zip: str,
    source_sha256: str,
    shard_index: int,
    worker_count: int,
    child_checkpoints: Sequence[Mapping[str, Any]],
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Mark an archive work unit complete after bounded child shards finish."""

    fingerprints = [
        str(row.get("batch_fingerprint", ""))
        for row in child_checkpoints
    ]
    checkpoint = {
        "status": "completed",
        "kind": "archive_parent",
        "date": date,
        "source_zip": source_zip,
        "source_sha256": source_sha256,
        "shard_index": shard_index,
        "extraction_version": EXTRACTION_VERSION,
        "lake_schema_version": LAKE_SCHEMA_VERSION,
        "episode_count": sum(
            int(row.get("episode_count") or 0) for row in child_checkpoints
        ),
        "decision_count": sum(
            int(row.get("decision_count") or 0) for row in child_checkpoints
        ),
        "option_count": sum(
            int(row.get("option_count") or 0) for row in child_checkpoints
        ),
        "quarantine_count": sum(
            int(row.get("quarantine_count") or 0) for row in child_checkpoints
        ),
        "worker_count": worker_count,
        "elapsed_seconds": elapsed_seconds,
        "completed_at_utc": _now(),
        "child_shard_count": len(child_checkpoints),
        "child_batch_fingerprints": fingerprints,
        "batch_fingerprint": canonical_fingerprint(fingerprints),
    }
    append_jsonl(checkpoint_path(root), checkpoint)
    return checkpoint


def write_sources_shard(
    *,
    root: Path,
    date: str,
    source_zip: str,
    source_sha256: str,
    size_bytes: int,
    index_episode_count: int | None,
    shard_index: int,
    episode_count: int,
    decision_count: int,
    quarantine_count: int,
) -> Path:
    path = shard_path(
        root,
        "sources",
        date=date,
        source_sha256=source_sha256,
        shard_index=shard_index,
    )
    row = {
        "date": date,
        "source_zip": source_zip,
        "source_sha256": source_sha256,
        "size_bytes": size_bytes,
        "index_episode_count": index_episode_count,
        "shard_index": shard_index,
        "episode_count": episode_count,
        "decision_count": decision_count,
        "quarantine_count": quarantine_count,
        "extraction_version": EXTRACTION_VERSION,
        "lake_schema_version": LAKE_SCHEMA_VERSION,
    }
    atomic_write_parquet(pd.DataFrame([row]), path)
    return path


def write_episode_batch(
    *,
    root: Path,
    date: str,
    source_zip: str,
    source_sha256: str,
    extractions: Sequence[EpisodeExtraction],
    shard_index: int = 0,
    worker_count: int = 1,
    elapsed_seconds: float | None = None,
    size_bytes: int | None = None,
    index_episode_count: int | None = None,
    checkpoint_kind: str = "work",
) -> dict[str, Any]:
    """Write all table shards for one completed work unit and checkpoint."""

    tables: dict[str, list[dict[str, Any]]] = {
        "episodes": [],
        "seats": [],
        "decks": [],
        "deck_cards": [],
        "observations": [],
        "decisions": [],
        "options": [],
        "selections": [],
        "events": [],
        "transitions": [],
        "state_fingerprints": [],
    }
    quarantine_rows: list[dict[str, Any]] = []
    for extraction in extractions:
        if extraction.episode:
            tables["episodes"].append(extraction.episode)
        tables["seats"].extend(extraction.seats)
        tables["decks"].extend(extraction.decks)
        tables["deck_cards"].extend(extraction.deck_cards)
        tables["observations"].extend(extraction.observations)
        tables["decisions"].extend(extraction.decisions)
        tables["options"].extend(extraction.options)
        tables["selections"].extend(extraction.selections)
        tables["events"].extend(extraction.events)
        tables["transitions"].extend(extraction.transitions)
        tables["state_fingerprints"].extend(extraction.state_fingerprints)
        quarantine_rows.extend(extraction.quarantine)

    written: dict[str, str] = {}
    fingerprints: dict[str, str] = {}
    for table, rows in tables.items():
        path = shard_path(
            root,
            table,
            date=date,
            source_sha256=source_sha256,
            shard_index=shard_index,
        )
        if rows:
            # Decks/deck_cards may repeat across episodes; keep first occurrence.
            if table in {"decks", "deck_cards"}:
                seen: set[tuple[Any, ...]] = set()
                unique_rows: list[dict[str, Any]] = []
                for row in rows:
                    if table == "decks":
                        key = (row["exact_deck_fingerprint"],)
                    else:
                        key = (row["exact_deck_fingerprint"], row["card_id"])
                    if key in seen:
                        continue
                    seen.add(key)
                    unique_rows.append(row)
                rows = unique_rows
            frame = pd.DataFrame(rows)
            atomic_write_parquet(frame, path)
            written[table] = str(path)
            fingerprints[table] = content_fingerprint_rows(rows)
        else:
            fingerprints[table] = content_fingerprint_rows([])

    sources_path = write_sources_shard(
        root=root,
        date=date,
        source_zip=source_zip,
        source_sha256=source_sha256,
        size_bytes=int(size_bytes or 0),
        index_episode_count=index_episode_count,
        shard_index=shard_index,
        episode_count=len(tables["episodes"]),
        decision_count=len(tables["decisions"]),
        quarantine_count=len(quarantine_rows),
    )
    written["sources"] = str(sources_path)
    fingerprints["sources"] = content_fingerprint_rows(
        [
            {
                "date": date,
                "source_sha256": source_sha256,
                "shard_index": shard_index,
                "episode_count": len(tables["episodes"]),
                "decision_count": len(tables["decisions"]),
            }
        ]
    )

    for row in quarantine_rows:
        append_jsonl(quarantine_path(root), row)

    # Validate decision/option foreign-key coverage before marking complete.
    decision_ids = {row["decision_id"] for row in tables["decisions"]}
    for observation in tables["observations"]:
        if observation["decision_id"] not in decision_ids:
            raise RuntimeError(
                f"observation references missing decision {observation['decision_id']}"
            )
    orphan_options = [
        row["decision_id"]
        for row in tables["options"]
        if row["decision_id"] not in decision_ids
    ]
    if orphan_options:
        raise RuntimeError(
            f"option rows reference missing decisions: {orphan_options[:5]}"
        )
    for selection in tables["selections"]:
        if selection["decision_id"] not in decision_ids:
            raise RuntimeError(
                f"selection references missing decision {selection['decision_id']}"
            )

    checkpoint = {
        "status": "completed",
        "kind": checkpoint_kind,
        "date": date,
        "source_zip": source_zip,
        "source_sha256": source_sha256,
        "shard_index": shard_index,
        "extraction_version": EXTRACTION_VERSION,
        "lake_schema_version": LAKE_SCHEMA_VERSION,
        "episode_count": len(tables["episodes"]),
        "decision_count": len(tables["decisions"]),
        "option_count": len(tables["options"]),
        "quarantine_count": len(quarantine_rows),
        "worker_count": worker_count,
        "elapsed_seconds": elapsed_seconds,
        "completed_at_utc": _now(),
        "paths": written,
        "content_fingerprints": fingerprints,
        "batch_fingerprint": canonical_fingerprint(
            {
                "episodes": fingerprints.get("episodes"),
                "decisions": fingerprints.get("decisions"),
                "options": fingerprints.get("options"),
                "selections": fingerprints.get("selections"),
                "sources": fingerprints.get("sources"),
            }
        ),
    }
    append_jsonl(checkpoint_path(root), checkpoint)
    return checkpoint


def write_extraction_manifest(
    root: Path,
    *,
    host: Mapping[str, Any],
    sources: Sequence[Mapping[str, Any]],
    worker_count: int,
    benchmark: Mapping[str, Any] | None = None,
    volume: Mapping[str, Any] | None = None,
) -> Path:
    checkpoints = load_checkpoint_rows(root)
    completed = [
        row
        for row in checkpoints
        if row.get("status") == "completed"
        and row.get("extraction_version") == EXTRACTION_VERSION
        and row.get("kind") != "archive_child"
    ]
    failed = [
        row
        for row in checkpoints
        if row.get("status") == "failed"
        and row.get("extraction_version") == EXTRACTION_VERSION
    ]
    manifest = {
        "manifest_version": "replay-extraction-manifest.v1",
        "created_at_utc": _now(),
        "lake_schema_version": LAKE_SCHEMA_VERSION,
        "extraction_version": EXTRACTION_VERSION,
        "host": dict(host),
        "volume": dict(volume or {}),
        "worker_count": worker_count,
        "benchmark": dict(benchmark or {}),
        "source_count": len(sources),
        "completed_shards": len(completed),
        "failed_shards": len(failed),
        "episode_count": sum(int(row.get("episode_count") or 0) for row in completed),
        "decision_count": sum(int(row.get("decision_count") or 0) for row in completed),
        "quarantine_count": sum(
            int(row.get("quarantine_count") or 0) for row in completed
        ),
        "sources": list(sources),
        "checkpoints": completed,
        "failures": failed,
        "table_dirs": {
            table: str(table_dir(root, table))
            for table in (
                "sources",
                "episodes",
                "seats",
                "decks",
                "deck_cards",
                "observations",
                "decisions",
                "options",
                "selections",
                "events",
                "transitions",
                "state_fingerprints",
            )
        },
    }
    path = extraction_manifest_path(root)
    atomic_write_json(manifest, path)
    return path


__all__ = [
    "append_jsonl",
    "atomic_write_json",
    "atomic_write_parquet",
    "completed_work_keys",
    "load_checkpoint_rows",
    "work_key",
    "write_episode_batch",
    "write_extraction_manifest",
    "write_failure_checkpoint",
    "write_parent_completion_checkpoint",
    "write_sources_shard",
]
