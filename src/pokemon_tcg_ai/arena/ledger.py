"""Append-only JSONL ledgers for evaluation verdicts.

Ported from ``v1:research/records/ledger.py``.  Every write goes through
:func:`append_unique`: exclusive lock → duplicate/conflict check *while
locked* → ``O_APPEND`` write → ``flush`` + ``fsync``.  Files are never
rewritten or renamed.

The point is not durability for its own sake.  A confirmation verdict is only
worth something if it was recorded before anyone knew whether they liked it,
and if a disappointing run cannot quietly become a rerun.  An append-only
ledger with a conflict error on same-key-different-content is what makes
"we ran this once and this is what it said" checkable later.

Two ledgers, one authoritative:

``confirmation_attempts.jsonl``
    Authoritative.  Receives *every* verdict — promoted, rejected, and
    inconclusive alike.
``promotions.jsonl``
    A materialized subset carrying only ``promoted`` entries.  A crash between
    the two appends is repaired by :func:`reconcile_promotions`.
``validation_consultations.jsonl``
    Each time the validation tier is consulted, so tier budgets stay auditable.

Deliberately absent: the sealed-holdout lifecycle.  Branch ``v1`` needed it
because it had sealed offline corpora to spend; there is no sealed data here
yet, and a ledger guarding nothing is theatre that later gets trusted.
"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

RECORDS_DIR = Path(__file__).resolve().parents[3] / "records"

CONFIRMATION_ATTEMPTS_LEDGER = RECORDS_DIR / "confirmation_attempts.jsonl"
PROMOTIONS_LEDGER = RECORDS_DIR / "promotions.jsonl"
VALIDATION_CONSULTATIONS_LEDGER = RECORDS_DIR / "validation_consultations.jsonl"

#: Fields excluded from the content hash, so re-recording an identical verdict
#: with a fresh timestamp is a no-op rather than a conflict.
VOLATILE_FIELDS = ("at",)


class LedgerConflictError(RuntimeError):
    """Same key, different content: the ledger refuses to lie quietly."""


class LedgerCorruptionError(RuntimeError):
    """A materialized ledger disagrees with its authoritative source."""


def canonical_content_hash(
    entry: Mapping[str, Any],
    volatile_fields: Sequence[str] = VOLATILE_FIELDS,
) -> str:
    stripped = {
        key: value for key, value in entry.items() if key not in volatile_fields
    }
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


def _key_of(entry: Mapping[str, Any], key_fields: Sequence[str]) -> tuple[Any, ...]:
    return tuple(entry.get(field) for field in key_fields)


def append_unique(
    path: str | Path,
    entry: Mapping[str, Any],
    key_fields: Sequence[str] = ("run_id",),
    volatile_fields: Sequence[str] = VOLATILE_FIELDS,
) -> str:
    """Append ``entry`` unless its key already exists.

    Returns ``"appended"`` or ``"duplicate"``; raises
    :class:`LedgerConflictError` when the key exists with different content.
    The check happens under an exclusive lock, so two concurrent writers
    cannot both pass it.
    """

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    key = _key_of(entry, key_fields)
    if any(part is None for part in key):
        raise ValueError(
            f"ledger entry is missing key fields {tuple(key_fields)}: {dict(entry)!r}"
        )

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


def _confirmation_paths(records_dir: str | Path | None) -> tuple[Path, Path]:
    base = Path(records_dir) if records_dir is not None else RECORDS_DIR
    return (
        base / "confirmation_attempts.jsonl",
        base / "promotions.jsonl",
    )


def record_confirmation_attempt(
    entry: Mapping[str, Any],
    *,
    records_dir: str | Path | None = None,
) -> dict[str, str]:
    """Record one confirmation verdict of record, whatever it says."""

    attempts, promotions = _confirmation_paths(records_dir)
    outcome = {"confirmation_attempts": append_unique(attempts, entry)}
    if entry.get("decision") == "promoted":
        outcome["promotions"] = append_unique(promotions, entry)
    return outcome


def record_validation_consultation(
    entry: Mapping[str, Any],
    *,
    records_dir: str | Path | None = None,
) -> str:
    base = Path(records_dir) if records_dir is not None else RECORDS_DIR
    return append_unique(base / "validation_consultations.jsonl", entry)


def reconcile_promotions(
    *,
    records_dir: str | Path | None = None,
) -> dict[str, Any]:
    """Repair the materialized promotions ledger from the authoritative one.

    Appends any ``promoted`` attempt missing from ``promotions.jsonl``.  Hard
    fails if ``promotions.jsonl`` holds an entry with no matching
    authoritative attempt, or one whose content disagrees — a promotion that
    exists only in the derived ledger is corruption, not drift.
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


__all__ = [
    "CONFIRMATION_ATTEMPTS_LEDGER",
    "PROMOTIONS_LEDGER",
    "RECORDS_DIR",
    "VALIDATION_CONSULTATIONS_LEDGER",
    "LedgerConflictError",
    "LedgerCorruptionError",
    "append_unique",
    "canonical_content_hash",
    "read_entries",
    "reconcile_promotions",
    "record_confirmation_attempt",
    "record_validation_consultation",
]
