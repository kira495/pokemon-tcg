"""Canonical fingerprint + dataset integrity tests (R5 Step 5)."""

from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from research.datasets.fingerprint import (
    DatasetIntegrityError,
    assert_fingerprint_disjoint,
    dataset_fingerprints,
    game_fingerprint,
    verify_dataset_integrity,
)


def _row(
    game_id: str = "runA:battle_0001",
    decision_id: str | None = None,
    seat: int = 0,
    ordinal: int = 0,
    chosen: list[int] | None = None,
    result: str = "clean_win",
    replay_path: str = "outputs/runA/battle_0001/replay.json",
) -> dict:
    return {
        "game_id": game_id,
        "decision_id": decision_id or f"{game_id}:{seat}:{ordinal}",
        "seat": seat,
        "decision_ordinal": ordinal,
        "select_header": {"type": 0, "context": 0},
        "options": [
            {"index": 0, "identity_digest": "aaaa", "kind": "play_card", "raw": {}},
            {"index": 1, "identity_digest": "bbbb", "kind": "end_turn", "raw": {}},
        ],
        "behavior": {"policy": "v1", "chosen_indices": chosen or [0], "scores": [1.0, 0.0]},
        "outcome": {"result": result, "winner": "p0", "winner_reason": "reward"},
        "features": {"state": [0.0], "actions": [[0.0]], "joint": [[0.0]]},
        "provenance": {"replay_path": replay_path, "run_id": game_id.split(":")[0]},
    }


class GameFingerprintTest(unittest.TestCase):
    def test_identical_content_under_different_ids_and_paths_collides(self) -> None:
        original = [_row(), _row(ordinal=1, chosen=[1])]
        re_export = [
            _row(
                game_id="runB_copy:battle_0042",
                replay_path="somewhere/else/replay.json",
            ),
            _row(
                game_id="runB_copy:battle_0042",
                ordinal=1,
                chosen=[1],
                replay_path="somewhere/else/replay.json",
            ),
        ]
        self.assertEqual(game_fingerprint(original), game_fingerprint(re_export))

    def test_one_changed_action_changes_the_fingerprint(self) -> None:
        base = [_row(), _row(ordinal=1, chosen=[1])]
        changed = [_row(), _row(ordinal=1, chosen=[0])]
        self.assertNotEqual(game_fingerprint(base), game_fingerprint(changed))

    def test_different_terminal_result_changes_the_fingerprint(self) -> None:
        win = [_row(result="clean_win")]
        loss = [_row(result="clean_loss")]
        self.assertNotEqual(game_fingerprint(win), game_fingerprint(loss))

    def test_row_order_and_volatile_fields_do_not_matter(self) -> None:
        rows = [_row(), _row(seat=1, ordinal=0), _row(ordinal=1, chosen=[1])]
        shuffled = [dict(rows[2]), dict(rows[0]), dict(rows[1])]
        for row in shuffled:
            row["features"] = {"state": [9.9], "actions": [[9.9]], "joint": [[9.9]]}
            row["provenance"] = {"replay_path": "/mnt/other/replay.json", "run_id": "x"}
            row["behavior"] = dict(row["behavior"], scores=[5.0, 4.0], policy="someone_else")
        self.assertEqual(game_fingerprint(rows), game_fingerprint(shuffled))


class DatasetIntegrityTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.dir, ignore_errors=True))

    def _write(self, split: str, rows: list[dict]) -> None:
        with gzip.open(self.dir / f"{split}.jsonl.gz", "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    def test_clean_dataset_verifies(self) -> None:
        self._write("train", [_row(), _row(ordinal=1, chosen=[1])])
        self._write("val", [_row(game_id="runA:battle_0002", chosen=[1])])
        report = verify_dataset_integrity(self.dir)
        self.assertTrue(report["verified"])
        self.assertEqual(report["games"], 2)
        self.assertEqual(report["distinct_fingerprints"], 2)

    def test_same_content_new_id_hard_fails(self) -> None:
        self._write("train", [_row()])
        self._write("val", [_row(game_id="runB_copy:battle_0042")])
        with self.assertRaisesRegex(DatasetIntegrityError, "content-duplicate"):
            verify_dataset_integrity(self.dir)

    def test_duplicate_decision_id_hard_fails(self) -> None:
        self._write("train", [_row(), _row(ordinal=1, decision_id="runA:battle_0001:0:0")])
        with self.assertRaisesRegex(DatasetIntegrityError, "duplicate decision_id"):
            verify_dataset_integrity(self.dir)

    def test_game_split_leakage_hard_fails(self) -> None:
        self._write("train", [_row()])
        self._write("val", [_row(ordinal=1, chosen=[1])])
        with self.assertRaisesRegex(DatasetIntegrityError, "multiple splits"):
            verify_dataset_integrity(self.dir)

    def test_holdout_disjointness_check(self) -> None:
        self._write("train", [_row()])
        prior = dataset_fingerprints(self.dir)
        candidate_same = {"newid": next(iter(prior.values()))}
        with self.assertRaisesRegex(DatasetIntegrityError, "fingerprint-disjointness"):
            assert_fingerprint_disjoint(candidate_same, prior)
        assert_fingerprint_disjoint({"newid": "f" * 64}, prior)


if __name__ == "__main__":
    unittest.main()
