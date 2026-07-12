"""Exporter tests over the committed mini-run fixture (Iteration 4 gates):
both-seat reconstruction, the online==offline verification gate against a
real live trace, deterministic re-export, and composition reporting."""

from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.feature_schema import load_manifest

from research.datasets.export_decisions import (
    DecisionExporter,
    ExportVerificationError,
    composition_report,
    deck_family_from_source,
    write_dataset,
)


ROOT = Path(__file__).resolve().parents[1]
MINI_RUN = ROOT / "tests" / "fixtures" / "runs" / "mini_run"


def _exporter() -> DecisionExporter:
    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    manifest, _ = load_manifest(ROOT / "configs" / "features" / "manifests", "v2_learned")
    return DecisionExporter(cards, manifest)


class DeckFamilyTest(unittest.TestCase):
    def test_family_derivation(self) -> None:
        self.assertEqual(
            deck_family_from_source("configs/decks/dragapult_ex.csv"), "dragapult_ex"
        )
        self.assertEqual(
            deck_family_from_source("kaggle_agents/mega_lucario_ex/deck.csv"),
            "mega_lucario_ex",
        )
        self.assertEqual(
            deck_family_from_source(
                "research/configs/decks/generated/quality/quality_03_grass_mega_venusaur_ex_stage2_candy.json"
            ),
            "grass_mega_venusaur_ex_stage2_candy",
        )
        self.assertEqual(
            deck_family_from_source("/work/configs/decks/fire_test.csv"), "fire_test"
        )
        self.assertEqual(deck_family_from_source(None), "unknown")


class ExporterTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.exporter = _exporter()
        rows_iter, stats = cls.exporter.export_run(MINI_RUN, verify_against_traces=True)
        cls.rows = list(rows_iter)
        cls.stats = stats

    def test_both_seats_reconstructed(self) -> None:
        seats = {row["seat"] for row in self.rows}
        self.assertEqual(seats, {0, 1})
        p0 = [row for row in self.rows if row["seat"] == 0]
        p1 = [row for row in self.rows if row["seat"] == 1]
        self.assertGreater(len(p0), 5)
        self.assertGreater(len(p1), 5)
        # Both-seat provenance: p1 was the scripted opponent.
        self.assertEqual(p0[0]["behavior"]["policy"], "v1")
        self.assertEqual(p1[0]["behavior"]["policy"], "mega_lucario_ex")

    def test_online_offline_verification_ran(self) -> None:
        """The committed live trace covers seat 0; every one of its decisions
        must have been cross-checked feature-by-feature."""
        p0_count = sum(1 for row in self.rows if row["seat"] == 0)
        self.assertEqual(self.stats.verified_decisions, p0_count)
        self.assertGreater(self.stats.verified_decisions, 5)

    def test_row_schema(self) -> None:
        row = self.rows[0]
        self.assertEqual(
            row["decision_id"],
            f"{row['game_id']}:{row['seat']}:{row['decision_ordinal']}",
        )
        features = row["features"]
        self.assertEqual(len(features["actions"]), len(row["options"]))
        self.assertEqual(len(features["joint"]), len(row["options"]))
        self.assertEqual(features["feature_set_id"], self.exporter.feature_set_id)
        self.assertGreater(len(features["state"]), 100)
        chosen = set(row["behavior"]["chosen_indices"])
        legal = {option["index"] for option in row["options"]}
        self.assertTrue(chosen <= legal)
        self.assertIn(row["outcome"]["result"],
                      {"clean_win", "clean_loss", "draw", "our_error", "opponent_error", "unknown"})

    def test_outcome_label_usability_rule(self) -> None:
        for row in self.rows:
            outcome = row["outcome"]
            if outcome["adjudicated"] or outcome["result"] not in {
                "clean_win", "clean_loss", "draw"
            }:
                self.assertFalse(outcome["usable_for_outcome_labels"])

    def test_verification_catches_tampered_trace(self) -> None:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
        run_copy = directory / "mini_run"
        shutil.copytree(MINI_RUN, run_copy)
        trace_path = run_copy / "battle_0001" / "p0_trace_v2.jsonl.gz"
        records = []
        with gzip.open(trace_path, "rt", encoding="utf-8") as handle:
            for line in handle:
                record = json.loads(line)
                if record.get("record") == "decision" and record["decision_ordinal"] == 2:
                    name = next(iter(record["state_features"]))
                    record["state_features"][name] += 1.0  # corrupt one value
                records.append(record)
        with gzip.open(trace_path, "wt", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")

        exporter = _exporter()
        rows, _ = exporter.export_run(run_copy, verify_against_traces=True)
        with self.assertRaises(ExportVerificationError):
            list(rows)

    def test_reexport_is_byte_identical(self) -> None:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
        first_rows, _ = _exporter().export_run(MINI_RUN)
        second_rows, _ = _exporter().export_run(MINI_RUN)
        sha_a = write_dataset(directory / "a.jsonl.gz", first_rows)
        sha_b = write_dataset(directory / "b.jsonl.gz", second_rows)
        self.assertEqual(sha_a, sha_b)

    def test_composition_report(self) -> None:
        report = composition_report(self.stats)
        self.assertEqual(report["rows"], len(self.rows))
        self.assertIn("main", report["by_context_key"])
        self.assertIn("v1", report["by_behavior_policy"])
        self.assertIn("mega_lucario_ex", report["by_behavior_policy"])
        self.assertEqual(sum(report["by_context_key"].values()), len(self.rows))


if __name__ == "__main__":
    unittest.main()
