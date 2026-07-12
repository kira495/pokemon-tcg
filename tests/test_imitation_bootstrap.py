"""G3 stratified game-cluster bootstrap + G2 support report tests (R5 Step 5)."""

from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from research.analysis.eligibility import g2_support_report, row_stratum
from research.analysis.imitation_bootstrap import (
    derive_seed,
    game_cluster_agreement,
)
from research.records.frozen_config import load_frozen_config


ROOT = Path(__file__).resolve().parents[1]


def _record(game: str, stratum: str, context: str, agree: int) -> dict:
    return {"game_id": game, "stratum": stratum, "context": context, "agree": agree}


class GameClusterBootstrapTest(unittest.TestCase):
    def test_deterministic_per_seed_and_seed_derivation(self) -> None:
        records = [
            _record(f"g{i}", "s/seat0", "main", i % 2) for i in range(20)
        ]
        a = game_cluster_agreement(records, ["main"], seed=derive_seed("h1", "c1"), n_replicates=200)
        b = game_cluster_agreement(records, ["main"], seed=derive_seed("h1", "c1"), n_replicates=200)
        c = game_cluster_agreement(records, ["main"], seed=derive_seed("h2", "c1"), n_replicates=200)
        self.assertEqual(a, b)
        self.assertNotEqual(a["per_context"]["main"]["ci"], c["per_context"]["main"]["ci"])
        self.assertNotEqual(derive_seed("h1", "c1"), derive_seed("h1", "c2"))

    def test_point_estimate_and_interval_cover_the_truth(self) -> None:
        records = [
            _record(f"g{i}", "s/seat0", "main", 1 if i < 8 else 0) for i in range(10)
        ]
        report = game_cluster_agreement(records, ["main"], seed=7, n_replicates=500)
        entry = report["per_context"]["main"]
        self.assertAlmostEqual(entry["point"], 0.8)
        low, high = entry["ci"]
        self.assertLess(low, 0.8)
        self.assertGreater(high, 0.79)
        self.assertEqual(entry["status"], "ok")

    def test_stratum_weights_apply(self) -> None:
        records = [_record(f"a{i}", "a/seat0", "main", 1) for i in range(10)] + [
            _record(f"b{i}", "b/seat0", "main", 0) for i in range(10)
        ]
        lopsided = game_cluster_agreement(
            records,
            ["main"],
            stratum_weights={"a/seat0": 0.9, "b/seat0": 0.1},
            seed=7,
            n_replicates=50,
        )
        self.assertAlmostEqual(lopsided["per_context"]["main"]["point"], 0.9)
        equal = game_cluster_agreement(records, ["main"], seed=7, n_replicates=50)
        self.assertAlmostEqual(equal["per_context"]["main"]["point"], 0.5)

    def test_zero_decision_context_is_insufficient_support(self) -> None:
        # Context appears in one game out of many: most replicates miss it.
        records = [_record(f"g{i}", "s/seat0", "main", 1) for i in range(30)] + [
            _record("g_rare", "s/seat0", "promote", 1)
        ]
        report = game_cluster_agreement(
            records, ["promote"], seed=7, n_replicates=300, min_valid_fraction=0.95
        )
        entry = report["per_context"]["promote"]
        self.assertEqual(entry["status"], "insufficient_bootstrap_support")
        self.assertIsNone(entry["ci"])

    def test_replicates_preserve_stratum_game_counts(self) -> None:
        records = [_record(f"a{i}", "a/seat0", "main", 1) for i in range(5)] + [
            _record(f"b{i}", "b/seat0", "main", 0) for i in range(15)
        ]
        report = game_cluster_agreement(records, ["main"], seed=7, n_replicates=20)
        self.assertEqual(report["strata"], {"a/seat0": 5, "b/seat0": 15})


class G2SupportReportTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.dir, ignore_errors=True))
        self.eligibility = load_frozen_config(
            ROOT / "research" / "configs" / "routing_eligibility" / "v2.json"
        )

    def _write_train(self, rows: list[dict]) -> None:
        with gzip.open(self.dir / "train.jsonl.gz", "wt", encoding="utf-8") as handle:
            for row in rows:
                handle.write(json.dumps(row) + "\n")

    def _row(self, game: int, seat: int, opponent: str, run: str, context: str = "main") -> dict:
        return {
            "game_id": f"{run}:battle_{game:04d}",
            "decision_id": f"{run}:battle_{game:04d}:{seat}:{game}",
            "seat": seat,
            "decision_ordinal": 0,
            "context_key": context,
            "behavior": {"policy": "teach", "chosen_indices": [0], "scores": [1.0]},
            "options": [{"index": 0, "identity_digest": "x", "kind": "k", "raw": {}}],
            "select_header": {"type": 0, "context": 0},
            "outcome": {"result": "clean_win", "winner": "p0"},
            "features": {"joint": [[0.0]]},
            "provenance": {
                "opponent_policy": opponent,
                "run_id": run,
                "deck_family": "mega_lucario_ex",
            },
        }

    def test_context_below_floors_is_unsupported_not_exempted(self) -> None:
        rows = [
            self._row(i, seat, opponent, run)
            for i, (seat, opponent, run) in enumerate(
                [(0, "mega_abomasnow_ex", "run1"), (1, "mega_lucario_ex", "run2")] * 3
            )
        ]
        self._write_train(rows)
        report = g2_support_report(
            self.dir,
            {"teach"},
            self.eligibility,
            [
                "mega_abomasnow_ex/seat0",
                "mega_abomasnow_ex/seat1",
                "mega_lucario_ex/seat0",
                "mega_lucario_ex/seat1",
            ],
        )
        entry = report["per_context"]["main"]
        self.assertFalse(entry["supported"])
        self.assertFalse(entry["checks"]["min_unique_train_decisions"])
        self.assertFalse(entry["checks"]["min_distinct_games_per_primary_stratum"])

    def test_never_routed_contexts_are_marked(self) -> None:
        rows = [self._row(i, 0, "mega_abomasnow_ex", "run1", context="other") for i in range(3)]
        self._write_train(rows)
        report = g2_support_report(
            self.dir, {"teach"}, self.eligibility, ["mega_abomasnow_ex/seat0"]
        )
        entry = report["per_context"]["other"]
        self.assertTrue(entry["never_routed"])
        self.assertFalse(entry["supported"])

    def test_row_stratum_key(self) -> None:
        row = self._row(1, 1, "mega_abomasnow_ex", "run1")
        self.assertEqual(row_stratum(row), "mega_abomasnow_ex/seat1")


if __name__ == "__main__":
    unittest.main()
