"""Shared ledger discipline tests (ADR-0013 §8, R5 Step 1)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from unittest import mock

from research.records.ledger import (
    LedgerConflictError,
    LedgerCorruptionError,
    append_unique,
    canonical_content_hash,
    holdout_state,
    read_entries,
    reconcile_promotions,
    record_confirmation_attempt,
    record_holdout_event,
    require_holdout_available,
)


class AppendUniqueTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.dir, ignore_errors=True))
        self.path = self.dir / "ledger.jsonl"

    def test_append_then_idempotent_duplicate(self) -> None:
        entry = {"run_id": "r1", "decision": "rejected", "at": "2026-07-12T00:00:00"}
        self.assertEqual(append_unique(self.path, entry), "appended")
        # Same content, different volatile timestamp: no-op.
        retry = dict(entry, at="2026-07-12T09:99:99")
        self.assertEqual(append_unique(self.path, retry), "duplicate")
        self.assertEqual(len(read_entries(self.path)), 1)

    def test_conflicting_content_hard_fails(self) -> None:
        append_unique(self.path, {"run_id": "r1", "decision": "rejected"})
        with self.assertRaises(LedgerConflictError):
            append_unique(self.path, {"run_id": "r1", "decision": "promoted"})
        self.assertEqual(len(read_entries(self.path)), 1)

    def test_missing_key_fields_rejected(self) -> None:
        with self.assertRaises(ValueError):
            append_unique(self.path, {"decision": "promoted"})

    def test_writes_are_fsynced_and_o_append(self) -> None:
        with mock.patch("research.records.ledger.os.fsync") as fsync:
            append_unique(self.path, {"run_id": "r1"})
        fsync.assert_called_once()

    def test_concurrent_writers_never_lose_or_duplicate_entries(self) -> None:
        def write(i: int) -> str:
            return append_unique(self.path, {"run_id": f"r{i % 20}", "payload": i % 20})

        with ThreadPoolExecutor(max_workers=8) as pool:
            outcomes = list(pool.map(write, range(100)))

        entries = read_entries(self.path)
        self.assertEqual(len(entries), 20)
        self.assertEqual(sorted({e["run_id"] for e in entries}), sorted({f"r{i}" for i in range(20)}))
        self.assertEqual(outcomes.count("appended"), 20)

    def test_canonical_hash_ignores_volatile_fields_only(self) -> None:
        a = {"run_id": "r", "x": 1, "at": "t1"}
        b = {"run_id": "r", "x": 1, "at": "t2"}
        c = {"run_id": "r", "x": 2, "at": "t1"}
        self.assertEqual(canonical_content_hash(a), canonical_content_hash(b))
        self.assertNotEqual(canonical_content_hash(a), canonical_content_hash(c))


class ConfirmationLedgerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.dir, ignore_errors=True))

    def _attempt(self, run_id: str, decision: str) -> dict:
        return {"run_id": run_id, "decision": decision, "gate_logic_version": "iut.v2"}

    def test_every_verdict_lands_in_attempts_only_promoted_materializes(self) -> None:
        record_confirmation_attempt(self._attempt("r1", "rejected"), records_dir=self.dir)
        record_confirmation_attempt(self._attempt("r2", "inconclusive"), records_dir=self.dir)
        record_confirmation_attempt(self._attempt("r3", "promoted"), records_dir=self.dir)
        attempts = read_entries(self.dir / "confirmation_attempts.jsonl")
        promotions = read_entries(self.dir / "promotions.jsonl")
        self.assertEqual([e["run_id"] for e in attempts], ["r1", "r2", "r3"])
        self.assertEqual([e["run_id"] for e in promotions], ["r3"])

    def test_re_recording_is_idempotent(self) -> None:
        entry = self._attempt("r1", "promoted")
        first = record_confirmation_attempt(entry, records_dir=self.dir)
        second = record_confirmation_attempt(entry, records_dir=self.dir)
        self.assertEqual(first, {"confirmation_attempts": "appended", "promotions": "appended"})
        self.assertEqual(second, {"confirmation_attempts": "duplicate", "promotions": "duplicate"})

    def test_reconcile_repairs_crash_between_appends(self) -> None:
        # Simulate a crash: the authoritative append landed, materialization didn't.
        append_unique(self.dir / "confirmation_attempts.jsonl", self._attempt("r9", "promoted"))
        result = reconcile_promotions(records_dir=self.dir)
        self.assertEqual(result["appended"], ["r9"])
        self.assertEqual(
            [e["run_id"] for e in read_entries(self.dir / "promotions.jsonl")], ["r9"]
        )
        # Idempotent on rerun.
        self.assertEqual(reconcile_promotions(records_dir=self.dir)["appended"], [])

    def test_reconcile_hard_fails_on_orphan_promotion(self) -> None:
        append_unique(self.dir / "promotions.jsonl", self._attempt("ghost", "promoted"))
        with self.assertRaises(LedgerCorruptionError):
            reconcile_promotions(records_dir=self.dir)


class HoldoutLedgerTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.dir, ignore_errors=True))
        self.path = self.dir / "holdout_ledger.jsonl"

    def test_lifecycle_states(self) -> None:
        self.assertEqual(holdout_state("h1", ledger_path=self.path), "unused")
        record_holdout_event("h1", "started", {"candidate_artifact_hash": "c1"}, ledger_path=self.path)
        self.assertEqual(holdout_state("h1", ledger_path=self.path), "burned")
        record_holdout_event("h1", "completed", {"candidate_artifact_hash": "c1"}, ledger_path=self.path)
        self.assertEqual(holdout_state("h1", ledger_path=self.path), "consumed")

    def test_started_without_completed_burns_the_holdout(self) -> None:
        record_holdout_event("h1", "started", {"candidate_artifact_hash": "c1"}, ledger_path=self.path)
        with self.assertRaises(LedgerConflictError):
            require_holdout_available("h1", "c2", ledger_path=self.path)

    def test_holdout_ids_are_globally_single_use(self) -> None:
        record_holdout_event("h1", "started", {"candidate_artifact_hash": "c1"}, ledger_path=self.path)
        record_holdout_event("h1", "completed", {"candidate_artifact_hash": "c1"}, ledger_path=self.path)
        with self.assertRaises(LedgerConflictError):
            require_holdout_available("h1", "c2", ledger_path=self.path)

    def test_one_sealed_evaluation_per_candidate_ever(self) -> None:
        record_holdout_event("h1", "started", {"candidate_artifact_hash": "c1"}, ledger_path=self.path)
        with self.assertRaises(LedgerConflictError):
            require_holdout_available("h2", "c1", ledger_path=self.path)
        # A different candidate may use a fresh holdout.
        require_holdout_available("h2", "c2", ledger_path=self.path)

    def test_unknown_event_rejected(self) -> None:
        with self.assertRaises(ValueError):
            record_holdout_event("h1", "aborted", ledger_path=self.path)


if __name__ == "__main__":
    unittest.main()
