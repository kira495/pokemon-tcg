"""Append-only JSONL result storage with strict resume validation."""

from __future__ import annotations

import json
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any

from .game import ARENA_RESULT_VERSION
from .schedule import ArenaManifest, ArenaValidationError

MANIFEST_FILENAME = "manifest.json"
RESULT_GLOB = "results-*.jsonl"


def write_manifest(manifest: ArenaManifest, out_dir: Path) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / MANIFEST_FILENAME
    payload = {
        "manifest": manifest.to_data(),
        "manifest_fingerprint": manifest.fingerprint,
    }
    path.write_text(
        json.dumps(payload, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return path


def read_manifest(out_dir: Path) -> ArenaManifest:
    path = Path(out_dir) / MANIFEST_FILENAME
    raw = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(raw, Mapping) or set(raw) != {
        "manifest",
        "manifest_fingerprint",
    }:
        raise ArenaValidationError(
            "stored manifest keys differ from the versioned schema"
        )
    manifest = ArenaManifest.from_data(raw["manifest"])
    if raw["manifest_fingerprint"] != manifest.fingerprint:
        raise ArenaValidationError(
            "stored manifest fingerprint does not match its contents"
        )
    return manifest


def iter_result_rows(out_dir: Path) -> Iterator[dict[str, Any]]:
    """Yield result rows from every worker file, tolerating one torn tail.

    A worker killed mid-write can leave a final partial line in its own
    file; that line is skipped.  A malformed line anywhere else is data
    corruption and raises.
    """

    for path in sorted(Path(out_dir).glob(RESULT_GLOB)):
        lines = path.read_text(encoding="utf-8").splitlines()
        for line_number, line in enumerate(lines):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                if line_number == len(lines) - 1:
                    continue
                raise ArenaValidationError(
                    f"corrupt result line {line_number + 1} in {path}"
                )
            if not isinstance(row, dict):
                raise ArenaValidationError(
                    f"result line {line_number + 1} in {path} "
                    "is not an object"
                )
            yield row


def load_result_rows(
    out_dir: Path,
    manifest: ArenaManifest,
) -> tuple[dict[str, Any], ...]:
    """Load, validate, and reconcile all rows recorded for ``manifest``.

    One benign race is reconciled rather than rejected: a worker can append
    its completed row in the instant before a watchdog pool kill, so the
    same attempt may also have a parent-synthesized failure row
    (``worker_id`` is None, no ``statuses``).  The played row wins and the
    synthesized row is dropped.  Any other duplicate attempt is corruption.
    """

    by_attempt: dict[tuple[str, int], dict[str, Any]] = {}
    known_ids = {job.job_id for job in manifest.jobs}
    for row in iter_result_rows(out_dir):
        version = row.get("result_version")
        if version != ARENA_RESULT_VERSION:
            raise ArenaValidationError(
                f"unsupported result version {version!r}"
            )
        if row.get("manifest_fingerprint") != manifest.fingerprint:
            raise ArenaValidationError(
                "result row belongs to a different manifest"
            )
        job_id = row.get("job_id")
        if job_id not in known_ids:
            raise ArenaValidationError(
                "result row references an unknown job"
            )
        attempt_index = row.get("attempt_index")
        if (
            isinstance(attempt_index, bool)
            or not isinstance(attempt_index, int)
            or attempt_index < 0
        ):
            raise ArenaValidationError(
                "result rows must carry a non-negative attempt_index"
            )
        attempt = (job_id, attempt_index)
        existing = by_attempt.get(attempt)
        if existing is None:
            by_attempt[attempt] = row
            continue
        replacement = _reconcile_duplicate(existing, row)
        if replacement is None:
            raise ArenaValidationError(
                "duplicate arena job attempt result"
            )
        by_attempt[attempt] = replacement
    return tuple(by_attempt.values())


def _is_synthesized(row: Mapping[str, Any]) -> bool:
    return row.get("worker_id") is None and not row.get("statuses")


def _reconcile_duplicate(
    first: dict[str, Any],
    second: dict[str, Any],
) -> dict[str, Any] | None:
    """Return the surviving row for a benign duplicate, else None."""

    if _is_synthesized(first) and not _is_synthesized(second):
        return second
    if _is_synthesized(second) and not _is_synthesized(first):
        return first
    return None


def select_job_results(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """Pick exactly one authoritative row per job for reporting.

    Preference order: the earliest terminal attempt that actually played
    (has ``statuses``), else the earliest terminal failure, else the latest
    non-terminal row.  Guards against the watchdog race double-running a
    job — reports must never count one scheduled game twice.
    """

    by_job: dict[str, list[Mapping[str, Any]]] = {}
    for row in rows:
        by_job.setdefault(str(row.get("job_id")), []).append(row)
    selected: dict[str, dict[str, Any]] = {}
    for job_id, job_rows in by_job.items():
        ordered = sorted(
            job_rows, key=lambda item: int(item.get("attempt_index", 0))
        )
        played_terminal = [
            row
            for row in ordered
            if row.get("terminal_attempt") and row.get("statuses")
        ]
        terminal = [row for row in ordered if row.get("terminal_attempt")]
        if played_terminal:
            selected[job_id] = dict(played_terminal[0])
        elif terminal:
            selected[job_id] = dict(terminal[0])
        else:
            selected[job_id] = dict(ordered[-1])
    return selected


def next_attempt_indices(
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Return the next unused attempt index for every recorded job."""

    next_by_job: dict[str, int] = {}
    for row in rows:
        job_id = str(row["job_id"])
        attempt_index = int(row["attempt_index"])
        next_by_job[job_id] = max(
            next_by_job.get(job_id, 0),
            attempt_index + 1,
        )
    return next_by_job


def append_result_row(path: Path, row: Mapping[str, Any]) -> None:
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(row, sort_keys=True) + "\n")
        handle.flush()


__all__ = [
    "MANIFEST_FILENAME",
    "append_result_row",
    "iter_result_rows",
    "load_result_rows",
    "next_attempt_indices",
    "read_manifest",
    "select_job_results",
    "write_manifest",
]
