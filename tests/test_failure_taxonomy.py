"""Failure taxonomy and context-coverage audit tests (ADR-0013 §2–3, R5 Step 2)."""

from __future__ import annotations

import gzip
import json
import shutil
import tempfile
import unittest
from pathlib import Path

from research.analysis.context_coverage import audit_contexts, iter_trace_files
from research.analysis.failure_taxonomy import (
    CATEGORY_CANDIDATE_AGENT_ERROR,
    CATEGORY_CLEAN,
    CATEGORY_INFRASTRUCTURE_INVALID,
    CATEGORY_OPPONENT_ERROR_WIN,
    aggregate_by_stratum,
    classify_game,
    infrastructure_invalid_rates,
    verified_opponent_error_win,
)


ROOT = Path(__file__).resolve().parents[1]
R3_FIXTURE = ROOT / "tests" / "fixtures" / "r3_gate_regression" / "games.json"


def _game(**overrides) -> dict:
    base = {
        "opponent_id": "opp",
        "candidate_player_index": 0,
        "statuses": ["DONE", "DONE"],
        "rewards": [1, -1],
        "winner": "p0",
        "winner_reason": "reward",
        "candidate_result": "clean_win",
        "error": None,
    }
    base.update(overrides)
    return base


class ClassifyGameTest(unittest.TestCase):
    def test_reward_decided_games_are_clean(self) -> None:
        self.assertEqual(classify_game(_game())["category"], CATEGORY_CLEAN)

    def test_verified_opponent_error_is_a_win_category(self) -> None:
        game = _game(
            statuses=["DONE", "ERROR"],
            rewards=[1, None],
            winner="p1_error_win",
            winner_reason="pre_error_board_margin",
            candidate_result="opponent_error",
        )
        self.assertTrue(verified_opponent_error_win(game))
        self.assertEqual(classify_game(game)["category"], CATEGORY_OPPONENT_ERROR_WIN)

    def test_verification_requires_the_full_wire_pattern(self) -> None:
        # Missing statuses: cannot verify, falls to infrastructure-invalid.
        no_statuses = _game(statuses=None, rewards=[1, None], candidate_result="opponent_error")
        self.assertFalse(verified_opponent_error_win(no_statuses))
        self.assertEqual(
            classify_game(no_statuses)["category"], CATEGORY_INFRASTRUCTURE_INVALID
        )
        # Both rewards missing: not the Kaggle survivor pattern.
        both_none = _game(
            statuses=["DONE", "ERROR"], rewards=[None, None], candidate_result="unknown"
        )
        self.assertFalse(verified_opponent_error_win(both_none))
        self.assertEqual(
            classify_game(both_none)["category"], CATEGORY_INFRASTRUCTURE_INVALID
        )

    def test_candidate_error_status_is_candidate_agent_error(self) -> None:
        game = _game(
            statuses=["ERROR", "DONE"], rewards=[None, 1], candidate_result="our_error"
        )
        self.assertEqual(
            classify_game(game)["category"], CATEGORY_CANDIDATE_AGENT_ERROR
        )

    def test_legacy_our_error_without_statuses_still_counts_against_candidate(self) -> None:
        game = _game(statuses=None, rewards=None, candidate_result="our_error")
        self.assertEqual(
            classify_game(game)["category"], CATEGORY_CANDIDATE_AGENT_ERROR
        )

    def test_runner_error_is_infrastructure(self) -> None:
        game = _game(
            winner="error",
            winner_reason="runner_error",
            statuses=["ERROR", "ERROR"],
            rewards=[],
            error="run_battles exited 1",
            candidate_result="runner_error",
        )
        self.assertEqual(
            classify_game(game)["category"], CATEGORY_INFRASTRUCTURE_INVALID
        )

    def test_unknown_unclear_with_verified_pattern_is_reclassified_as_win(self) -> None:
        # R3 recorded 10 of these: the local adjudicator said "unknown" but the
        # wire shows the Kaggle survivor pattern.
        game = _game(
            statuses=["DONE", "ERROR"],
            rewards=[1, None],
            winner="unknown",
            winner_reason="unknown_unclear",
            candidate_result="unknown",
        )
        self.assertEqual(classify_game(game)["category"], CATEGORY_OPPONENT_ERROR_WIN)


class AggregationTest(unittest.TestCase):
    def test_rates_per_stratum_and_invalid_rate(self) -> None:
        games = (
            [_game()] * 7
            + [_game(winner="error", winner_reason="runner_error", error="x", candidate_result="runner_error")] * 3
        )
        report = aggregate_by_stratum(games)
        row = report["opp/seat0"]
        self.assertEqual(row["scheduled"], 10)
        self.assertEqual(row[CATEGORY_CLEAN], 7)
        self.assertEqual(row[CATEGORY_INFRASTRUCTURE_INVALID], 3)
        self.assertEqual(row["infrastructure_invalid_rate"], 0.3)
        self.assertEqual(infrastructure_invalid_rates(games), {"opp/seat0": 0.3})

    def test_r3_fixture_classification_matches_the_recorded_campaign(self) -> None:
        games = json.loads(R3_FIXTURE.read_text(encoding="utf-8"))["games"]
        report = aggregate_by_stratum(games)
        self.assertEqual(report["mega_abomasnow_ex/seat0"][CATEGORY_OPPONENT_ERROR_WIN], 20)
        self.assertEqual(report["mega_abomasnow_ex/seat1"][CATEGORY_OPPONENT_ERROR_WIN], 21)
        self.assertEqual(report["mega_lucario_ex/seat0"][CATEGORY_OPPONENT_ERROR_WIN], 2)
        self.assertEqual(report["mega_lucario_ex/seat1"][CATEGORY_OPPONENT_ERROR_WIN], 3)
        for row in report.values():
            self.assertEqual(row[CATEGORY_INFRASTRUCTURE_INVALID], 0)
            self.assertEqual(row[CATEGORY_CANDIDATE_AGENT_ERROR], 0)
            self.assertEqual(row["scheduled"], 25)


class ContextCoverageTest(unittest.TestCase):
    def _write_trace(self, path: Path, records: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        with gzip.open(path, "wt", encoding="utf-8") as handle:
            for record in records:
                handle.write(json.dumps(record) + "\n")

    def test_audit_enumerates_rows_with_frequencies_and_examples(self) -> None:
        tmp = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(tmp, ignore_errors=True))
        decision = {
            "schema": 2,
            "record": "decision",
            "game_id": "g1",
            "seat": 0,
            "turn": 1,
            "decision_ordinal": 0,
            "context_key": "other",
            "select_header": {"type": 9, "context": 40},
            "options": [{"kind": "choose_turn_order"}, {"kind": "choose_turn_order"}],
        }
        forced = dict(decision, decision_ordinal=1, options=[{"kind": "end_turn"}])
        self._write_trace(
            tmp / "battle_0001" / "p0_trace_v2.jsonl.gz",
            [{"record": "game_start", "game_id": "g1"}, decision, decision, forced],
        )

        files = iter_trace_files([tmp])
        self.assertEqual(len(files), 1)
        report = audit_contexts(files)

        self.assertEqual(report["decisions"], 3)
        self.assertEqual(report["context_totals"], {"other": 3})
        top = report["rows"][0]
        self.assertEqual(top["select_type"], "9")
        self.assertEqual(top["context_key"], "other")
        self.assertEqual(top["action_kinds"], ["choose_turn_order"])
        self.assertEqual(top["decisions"], 2)
        self.assertEqual(top["forced_decisions"], 0)
        self.assertEqual(top["examples"][0]["raw_context"], 40)
        forced_row = report["rows"][1]
        self.assertEqual(forced_row["forced_decisions"], 1)


if __name__ == "__main__":
    unittest.main()
