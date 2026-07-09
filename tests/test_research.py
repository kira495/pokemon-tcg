from __future__ import annotations

import json
import csv
import tempfile
import unittest
from collections import Counter
from pathlib import Path

from research.analysis.decision_miner import write_suspicious_csv
from research import SCHEMA_VERSION
from research.runners.matchmaker import expand_schedule, load_experiment
from research.stores.trace_store import classify_candidate_result, load_run
from scripts.analyze_losses import analyze_run


class ResearchTraceStoreTest(unittest.TestCase):
    def test_candidate_result_keeps_opponent_error_separate_from_clean_win(self) -> None:
        row = {
            "winner": "p0_error_win",
            "winner_reason": "pre_error_board_margin",
            "statuses": ["DONE", "ERROR"],
            "rewards": [1, None],
        }

        result = classify_candidate_result(row, 0)

        self.assertEqual(result["candidate_result"], "opponent_error")
        self.assertEqual(result["opponent_result"], "our_error")
        self.assertEqual(result["adjudicated_result"], "candidate_adjudicated_win")

    def test_load_run_without_policy_traces(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "legacy_no_traces"
            run_dir.mkdir()
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "battle_count": 1,
                        "battles": [
                            {
                                "battle": 1,
                                "agents": {"p0": "v1", "p1": "random"},
                                "statuses": ["ERROR", "ERROR"],
                                "rewards": [],
                                "winner": "error",
                                "winner_reason": "runner_error",
                                "error": "missing env",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            data = load_run(run_dir)

            self.assertEqual(len(data.games), 1)
            self.assertEqual(data.games[0].schema_version, SCHEMA_VERSION)
            self.assertEqual(data.games[0].candidate_player_index, 0)
            self.assertEqual(data.games[0].opponent_player_index, 1)
            self.assertEqual(data.games[0].candidate_result, "runner_error")
            self.assertFalse(data.has_policy_traces)

    def test_load_run_reclassifies_legacy_unknown_action_kinds(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp) / "legacy_unknown_trace"
            battle_dir = run_dir / "battle_0001"
            battle_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "battle_count": 1,
                        "battles": [
                            {
                                "battle": 1,
                                "agents": {"p0": "v1", "p1": "random"},
                                "statuses": ["DONE", "DONE"],
                                "rewards": [-1, 1],
                                "winner": "p1",
                                "winner_reason": "reward",
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (battle_dir / "p0_policy.jsonl").write_text(
                json.dumps(
                    {
                        "turn": 3,
                        "your_index": 0,
                        "chosen": [0],
                        "select": {"type": 1, "context": 5, "max_count": 1},
                        "ranked_actions": [
                            {
                                "index": 0,
                                "kind": "unknown",
                                "context": 5,
                                "raw_type": 3,
                                "raw": {"area": 1, "index": 5, "playerIndex": 0, "type": 3},
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            data = load_run(run_dir)

            self.assertEqual(data.decisions[0].ranked_actions[0]["kind"], "pick_to_bench")


class ResearchAnalyzeLossesTest(unittest.TestCase):
    def test_analyze_losses_writes_outputs_when_no_traces_exist(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "legacy_no_traces"
            out_dir = root / "analysis"
            run_dir.mkdir()
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "battle_count": 1,
                        "battles": [
                            {
                                "battle": 1,
                                "agents": {"p0": "v1", "p1": "random"},
                                "statuses": ["DONE", "DONE"],
                                "rewards": [1, -1],
                                "winner": "p0",
                                "winner_reason": "reward",
                                "steps": 20,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )

            result = analyze_run(run_dir, out_dir=out_dir)
            summary = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))

            self.assertEqual(result["trace_count"], 0)
            self.assertEqual(summary["decision_mining"], "skipped_no_policy_traces")
            self.assertTrue((out_dir / "metrics.json").exists())
            self.assertTrue((out_dir / "reports" / "suspicious_decisions.csv").exists())

    def test_diagnostic_report_uses_non_causal_suspect_language(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run_dir = root / "legacy_with_trace"
            battle_dir = run_dir / "battle_0001"
            out_dir = root / "analysis"
            battle_dir.mkdir(parents=True)
            (run_dir / "summary.json").write_text(
                json.dumps(
                    {
                        "battle_count": 1,
                        "battles": [
                            {
                                "battle": 1,
                                "agents": {"p0": "v1", "p1": "random"},
                                "statuses": ["DONE", "DONE"],
                                "rewards": [-1, 1],
                                "winner": "p1",
                                "winner_reason": "reward",
                                "steps": 20,
                            }
                        ],
                    }
                ),
                encoding="utf-8",
            )
            (battle_dir / "p0_policy.jsonl").write_text(
                json.dumps(
                    {
                        "turn": 3,
                        "your_index": 0,
                        "chosen": [0],
                        "select": {"type": 1, "context": 4, "max_count": 1},
                        "ranked_actions": [
                            {
                                "index": 0,
                                "kind": "choose_new_active",
                                "score": [100.0, 0.0],
                                "reasons": ["forced_action_priority"],
                                "context": 4,
                            }
                        ],
                    }
                )
                + "\n",
                encoding="utf-8",
            )

            analyze_run(run_dir, out_dir=out_dir)
            report = (out_dir / "reports" / "diagnostic_report.md").read_text(encoding="utf-8")

            self.assertIn("## Heuristic Suspect Labels", report)
            self.assertIn("These labels are investigation hints, not causal proof.", report)
            self.assertIn("suspected=BAD_PROMOTION", report)
            self.assertIn("confidence=", report)
            self.assertNotIn("class=BAD_", report)
            self.assertNotIn("lost because", report.lower())

    def test_suspicious_decision_csv_uses_suspect_columns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "suspicious.csv"
            write_suspicious_csv(
                path,
                [
                    {
                        "schema_version": SCHEMA_VERSION,
                        "suspected_label": "BAD_PROMOTION",
                        "suspect_confidence": 0.35,
                        "suspect_reason": "promotion/switch context occurred in an eventual non-win",
                    }
                ],
            )

            with path.open(newline="", encoding="utf-8") as f:
                header = next(csv.reader(f))

            self.assertIn("suspected_label", header)
            self.assertIn("suspect_confidence", header)
            self.assertIn("suspect_reason", header)
            self.assertNotIn("suspected_failure_class", header)


class ResearchMatchmakerTest(unittest.TestCase):
    def test_expand_schedule_records_candidate_and_opponent_seats(self) -> None:
        experiment = {
            "candidate": {"id": "candidate", "agent": "v1", "deck": "configs/decks/fire_test.csv"},
            "opponent_config": "research/configs/opponents/kaggle_train.yaml",
            "seeds": [1],
            "games_per_matchup": 1,
            "both_seats": True,
        }

        specs = expand_schedule(experiment, max_games=2)

        self.assertEqual(specs[0].candidate_player_index, 0)
        self.assertEqual(specs[0].opponent_player_index, 1)
        self.assertEqual(specs[1].candidate_player_index, 1)
        self.assertEqual(specs[1].opponent_player_index, 0)

    def test_kaggle_50_each_v1_expands_to_200_games(self) -> None:
        experiment = load_experiment(Path("research/configs/experiments/kaggle_50_each_v1.yaml"))

        specs = expand_schedule(experiment)

        self.assertEqual(len(specs), 200)
        matchup_counts: dict[str, int] = {}
        seat_counts: dict[tuple[str, int], int] = {}
        for spec in specs:
            matchup_counts[spec.opponent_id] = matchup_counts.get(spec.opponent_id, 0) + 1
            key = (spec.opponent_id, spec.candidate_player_index)
            seat_counts[key] = seat_counts.get(key, 0) + 1

        self.assertEqual(set(matchup_counts.values()), {50})
        self.assertEqual(set(seat_counts.values()), {25})

    def test_deck_quality_experiment_expands_to_240_games(self) -> None:
        experiment = load_experiment(Path("research/configs/experiments/deck_quality_v1.yaml"))

        specs = expand_schedule(experiment)

        self.assertEqual(len(specs), 240)
        self.assertEqual(len({spec.candidate_deck_id for spec in specs}), 30)
        self.assertEqual({spec.candidate_deck_bucket for spec in specs}, {"quality"})
        self.assertEqual(
            set(Counter(spec.candidate_player_index for spec in specs).values()),
            {120},
        )

    def test_deck_coverage_experiment_expands_to_536_games(self) -> None:
        experiment = load_experiment(Path("research/configs/experiments/deck_coverage_v1.yaml"))

        specs = expand_schedule(experiment)

        self.assertEqual(len(specs), 536)
        self.assertEqual(len({spec.candidate_deck_id for spec in specs}), 134)
        self.assertEqual({spec.candidate_deck_bucket for spec in specs}, {"coverage"})
        self.assertEqual({spec.candidate_player_index for spec in specs}, {0})


if __name__ == "__main__":
    unittest.main()
