"""Shared append-only JSONL ledger discipline (ADR-0013 §8).

Every committed record-of-record ledger goes through :func:`append_unique`:
exclusive file lock -> duplicate/conflict check while locked -> ``O_APPEND``
write -> flush + ``fsync``. Append-only files are never rewritten or renamed.

Idempotence contract: re-appending an entry whose key fields match an
existing line is a no-op when the canonical content (minus volatile fields,
by default ``at``) is identical, and a hard failure otherwise.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any


RECORDS_DIR = Path(__file__).resolve().parent

CONFIRMATION_ATTEMPTS_LEDGER = RECORDS_DIR / "confirmation_attempts.jsonl"
PROMOTIONS_LEDGER = RECORDS_DIR / "promotions.jsonl"
VALIDATION_CONSULTATIONS_LEDGER = RECORDS_DIR / "validation_consultations.jsonl"
HOLDOUT_LEDGER = RECORDS_DIR / "holdout_ledger.jsonl"

VOLATILE_FIELDS = ("at",)

HOLDOUT_EVENT_STARTED = "started"
HOLDOUT_EVENT_COMPLETED = "completed"


class LedgerConflictError(RuntimeError):
    """Same key, different content: the ledger refuses to lie quietly."""


class LedgerCorruptionError(RuntimeError):
    """A materialized ledger disagrees with its authoritative source."""


def canonical_content_hash(
    entry: Mapping[str, Any],
    volatile_fields: Sequence[str] = VOLATILE_FIELDS,
) -> str:
    stripped = {k: v for k, v in entry.items() if k not in volatile_fields}
    data = json.dumps(stripped, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(data).hexdigest()


def read_entries(path: str | Path) -> list[dict[str, Any]]:
    path = Path(path)
    if not path.exists():
        return []
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _key_of(entry: Mapping[str, Any], key_fields: Sequence[str]) -> tuple:
    return tuple(entry.get(field) for field in key_fields)


def append_unique(
    path: str | Path,
    entry: Mapping[str, Any],
    key_fields: Sequence[str] = ("run_id",),
    volatile_fields: Sequence[str] = VOLATILE_FIELDS,
) -> str:
    """Append ``entry`` unless its key already exists; returns the outcome.

    * ``"appended"`` — the entry was written, flushed, and fsynced.
    * ``"duplicate"`` — an entry with the same key and identical canonical
      content already exists; nothing was written.
    * raises :class:`LedgerConflictError` — same key, different content.

    The duplicate/conflict check happens while holding an exclusive lock on
    the ledger, so two concurrent writers cannot both pass it.
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = _key_of(entry, key_fields)
    if any(part is None for part in key):
        raise ValueError(f"ledger entry is missing key fields {key_fields}: {dict(entry)!r}")

    lock_fd = os.open(path, os.O_CREAT | os.O_RDWR, 0o644)
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        entry_hash = canonical_content_hash(entry, volatile_fields)
        for existing in read_entries(path):
            if _key_of(existing, key_fields) != key:
                continue
            if canonical_content_hash(existing, volatile_fields) == entry_hash:
                return "duplicate"
            raise LedgerConflictError(
                f"{path.name}: entry with key {key!r} already exists with "
                f"different content — append-only ledgers never overwrite"
            )
        line = (json.dumps(dict(entry), sort_keys=True) + "\n").encode("utf-8")
        append_fd = os.open(path, os.O_WRONLY | os.O_APPEND)
        try:
            os.write(append_fd, line)
            os.fsync(append_fd)
        finally:
            os.close(append_fd)
        return "appended"
    finally:
        fcntl.flock(lock_fd, fcntl.LOCK_UN)
        os.close(lock_fd)


# -- confirmation attempts (authoritative) + promotions (materialized) --------


def record_confirmation_attempt(
    entry: Mapping[str, Any],
    *,
    records_dir: str | Path | None = None,
) -> dict[str, str]:
    """Record one confirmation verdict of record.

    ``confirmation_attempts.jsonl`` is authoritative and receives every
    verdict (promoted / rejected / inconclusive). ``promotions.jsonl`` is a
    materialized subset receiving only ``promoted`` entries. A crash between
    the two appends is repaired by :func:`reconcile_promotions`.
    """
    attempts, promotions = _confirmation_paths(records_dir)
    outcome = {"confirmation_attempts": append_unique(attempts, entry)}
    if entry.get("decision") == "promoted":
        outcome["promotions"] = append_unique(promotions, entry)
    return outcome


def reconcile_promotions(*, records_dir: str | Path | None = None) -> dict[str, Any]:
    """Repair the materialized promotions ledger from the authoritative one.

    Appends any ``promoted`` attempt missing from ``promotions.jsonl``
    (idempotent). Hard-fails if ``promotions.jsonl`` contains an entry with
    no matching authoritative attempt, or one whose content disagrees —
    that is corruption, not drift, and must be investigated by hand.
    """
    attempts_path, promotions_path = _confirmation_paths(records_dir)
    attempts = {
        entry["run_id"]: entry
        for entry in read_entries(attempts_path)
        if entry.get("decision") == "promoted"
    }
    for existing in read_entries(promotions_path):
        run_id = existing.get("run_id")
        source = attempts.get(run_id)
        if source is None:
            raise LedgerCorruptionError(
                f"promotions.jsonl has run_id {run_id!r} with no promoted "
                f"entry in confirmation_attempts.jsonl (authoritative)"
            )
        if canonical_content_hash(existing) != canonical_content_hash(source):
            raise LedgerCorruptionError(
                f"promotions.jsonl entry {run_id!r} disagrees with the "
                f"authoritative confirmation_attempts.jsonl entry"
            )
    appended = []
    for run_id, entry in attempts.items():
        if append_unique(promotions_path, entry) == "appended":
            appended.append(run_id)
    return {"appended": appended, "promoted_total": len(attempts)}


def _confirmation_paths(records_dir: str | Path | None) -> tuple[Path, Path]:
    base = Path(records_dir) if records_dir is not None else RECORDS_DIR
    return base / "confirmation_attempts.jsonl", base / "promotions.jsonl"


# -- sealed-holdout lifecycle --------------------------------------------------


def record_holdout_event(
    holdout_id: str,
    event: str,
    payload: Mapping[str, Any] | None = None,
    *,
    ledger_path: str | Path | None = None,
) -> str:
    if event not in (HOLDOUT_EVENT_STARTED, HOLDOUT_EVENT_COMPLETED):
        raise ValueError(f"unknown holdout event {event!r}")
    entry = dict(payload or {})
    entry["holdout_id"] = holdout_id
    entry["event"] = event
    path = Path(ledger_path) if ledger_path is not None else HOLDOUT_LEDGER
    return append_unique(path, entry, key_fields=("holdout_id", "event"))


def holdout_state(holdout_id: str, *, ledger_path: str | Path | None = None) -> str:
    """``unused`` | ``burned`` (started, never completed) | ``consumed``."""
    path = Path(ledger_path) if ledger_path is not None else HOLDOUT_LEDGER
    events = {
        entry.get("event")
        for entry in read_entries(path)
        if entry.get("holdout_id") == holdout_id
    }
    if HOLDOUT_EVENT_COMPLETED in events:
        return "consumed"
    if HOLDOUT_EVENT_STARTED in events:
        return "burned"
    return "unused"


def require_holdout_available(
    holdout_id: str,
    candidate_artifact_hash: str,
    *,
    ledger_path: str | Path | None = None,
) -> None:
    """Enforce the reuse rules before any holdout data access.

    * every holdout_id is globally single-use (any ``started`` event, even
      without ``completed``, makes it unavailable — a crash burns it);
    * every candidate artifact hash gets at most one sealed-holdout
      evaluation, ever.
    """
    path = Path(ledger_path) if ledger_path is not None else HOLDOUT_LEDGER
    for entry in read_entries(path):
        if entry.get("event") != HOLDOUT_EVENT_STARTED:
            continue
        if entry.get("holdout_id") == holdout_id:
            raise LedgerConflictError(
                f"holdout {holdout_id!r} was already started "
                f"(state: {holdout_state(holdout_id, ledger_path=path)}) — "
                f"holdouts are globally single-use"
            )
        if (
            candidate_artifact_hash
            and entry.get("candidate_artifact_hash") == candidate_artifact_hash
        ):
            raise LedgerConflictError(
                f"candidate artifact {candidate_artifact_hash[:12]}… already "
                f"consumed holdout {entry.get('holdout_id')!r} — one sealed "
                f"evaluation per candidate, ever"
            )


__all__ = [
    "CONFIRMATION_ATTEMPTS_LEDGER",
    "HOLDOUT_EVENT_COMPLETED",
    "HOLDOUT_EVENT_STARTED",
    "HOLDOUT_LEDGER",
    "LedgerConflictError",
    "LedgerCorruptionError",
    "PROMOTIONS_LEDGER",
    "VALIDATION_CONSULTATIONS_LEDGER",
    "append_unique",
    "canonical_content_hash",
    "holdout_state",
    "read_entries",
    "reconcile_promotions",
    "record_confirmation_attempt",
    "record_holdout_event",
    "require_holdout_available",
]
