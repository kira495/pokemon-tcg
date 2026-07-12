"""Model records, unified gate, and provenance tests (R2)."""

from __future__ import annotations

import json
import shutil
import tempfile
import unittest
from pathlib import Path

from research.analysis.promotion import (
    GATE_LOGIC_VERSION,
    PHASE_CONFIRMATION,
    PHASE_INTERIM,
    strata_from_game_records,
    unified_gate,
)
from research.records.model_records import ModelRecords
from research.records.provenance import evaluation_compat_hash_v2, tree_sha256


ROOT = Path(__file__).resolve().parents[1]


class ModelRecordsTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.dir, ignore_errors=True))
        self.records = ModelRecords(self.dir)
        # A minimal artifact so summaries have something to describe.
        (self.dir / "m.policy.json").write_text(
            json.dumps({"training": {"dataset": "x"}, "params": {}}), encoding="utf-8"
        )

    def test_evidence_is_content_addressed_and_tamper_evident(self) -> None:
        digest = self.records.store_evidence({"a": 1}, kind="report")
        self.assertEqual(self.records.store_evidence({"a": 1}, kind="report"), digest)
        blob = self.records.load_evidence(digest)
        self.assertEqual(blob["payload"], {"a": 1})
        path = self.dir / "evidence" / f"{digest}.json"
        path.write_text(path.read_text().replace('"a":1', '"a":2'), encoding="utf-8")
        with self.assertRaises(ValueError):
            self.records.load_evidence(digest)

    def test_status_change_requires_evidence(self) -> None:
        with self.assertRaises(ValueError):
            self.records.append_event("m", kind="status_change", status="candidate")
        with self.assertRaises(ValueError):
            self.records.append_event(
                "m", kind="status_change", status="candidate", evidence_sha256s=("0" * 64,)
            )  # evidence must actually exist

    def test_event_log_is_append_only_and_status_derived(self) -> None:
        digest = self.records.store_evidence({"gate": "x"}, kind="gate_report")
        self.records.append_event("m", kind="created", status="experimental", evidence_sha256s=(digest,))
        self.records.append_event("m", kind="note")  # non-status event needs no evidence
        self.records.append_event("m", kind="status_change", status="archived", evidence_sha256s=(digest,))
        events = self.records.read_events("m")
        self.assertEqual(len(events), 3)
        self.assertEqual(self.records.current_status("m"), "archived")

    def test_summary_is_regenerable_derived_view(self) -> None:
        digest = self.records.store_evidence({"x": 1}, kind="offline_eval")
        self.records.append_event("m", kind="created", status="experimental", evidence_sha256s=(digest,))
        path = self.records.regenerate_summary("m")
        summary = json.loads(path.read_text(encoding="utf-8"))
        self.assertEqual(summary["status"], "experimental")
        self.assertEqual(summary["evidence"][0]["sha256"], digest)
        self.assertIn("do not hand-edit", summary["_generated"])
        # Regeneration is idempotent.
        first = path.read_text()
        self.records.regenerate_summary("m")
        self.assertEqual(path.read_text(), first)

    def test_unknown_status_rejected(self) -> None:
        digest = self.records.store_evidence({}, kind="r")
        with self.assertRaises(ValueError):
            self.records.append_event("m", kind="x", status="champion", evidence_sha256s=(digest,))


def _game(opponent: str, seat: int, result: str) -> dict:
    return {
        "opponent_id": opponent,
        "candidate_player_index": seat,
        "candidate_result": result,
    }


def _games(opponent: str, seat: int, wins: int, losses: int) -> list[dict]:
    return [_game(opponent, seat, "clean_win")] * wins + [
        _game(opponent, seat, "clean_loss")
    ] * losses


CALIBRATION_OK = {"gate_logic_version": GATE_LOGIC_VERSION, "false_promotion_rate": 0.0}
SAFE_METRICS = {"runner_error_rate": 0, "our_error_rate": 0, "unknown_result_rate": 0.0}


class UnifiedGateTest(unittest.TestCase):
    def test_strata_from_game_records(self) -> None:
        candidate = _games("a", 0, 10, 5) + _games("a", 1, 8, 7) + [_game("a", 0, "our_error")]
        baseline = _games("a", 0, 5, 10) + _games("a", 1, 6, 9)
        strata = strata_from_game_records(candidate, baseline)
        self.assertEqual([s.name for s in strata], ["a/seat0", "a/seat1"])
        # iut.v2 (ADR-0013): the candidate's own error counts as a LOSS in the
        # stratum (iut.v1 silently excluded it, so this was (10, 15)).
        self.assertEqual((strata[0].candidate_wins, strata[0].candidate_games), (10, 16))
        self.assertEqual((strata[0].baseline_wins, strata[0].baseline_games), (5, 15))

    def test_interim_positive_signal_is_never_a_promotion(self) -> None:
        candidate = _games("a", 0, 150, 50) + _games("a", 1, 150, 50)
        baseline = _games("a", 0, 90, 110) + _games("a", 1, 90, 110)
        gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=PHASE_INTERIM,
                            calibration=CALIBRATION_OK)
        self.assertEqual(gate["decision"], "continue_positive_signal")
        self.assertNotEqual(gate["decision"], "promoted")

    def test_confirmation_promotes_with_current_calibration(self) -> None:
        candidate = _games("a", 0, 150, 50) + _games("a", 1, 150, 50)
        baseline = _games("a", 0, 90, 110) + _games("a", 1, 90, 110)
        gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=PHASE_CONFIRMATION,
                            calibration=CALIBRATION_OK)
        self.assertEqual(gate["decision"], "promoted")
        self.assertEqual(gate["gate_logic_version"], GATE_LOGIC_VERSION)

    def test_confirmation_without_calibration_cannot_promote(self) -> None:
        candidate = _games("a", 0, 150, 50)
        baseline = _games("a", 0, 90, 110)
        gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=PHASE_CONFIRMATION)
        self.assertEqual(gate["decision"], "inconclusive")
        self.assertIn("calibration_not_current", gate["reason"])

    def test_stale_calibration_version_cannot_promote(self) -> None:
        stale = {"gate_logic_version": "iut.v0", "false_promotion_rate": 0.0}
        candidate = _games("a", 0, 150, 50)
        baseline = _games("a", 0, 90, 110)
        gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=PHASE_CONFIRMATION,
                            calibration=stale)
        self.assertEqual(gate["decision"], "inconclusive")
        self.assertIn("recalibrate", gate["reason"])

    def test_stratum_regression_rejected_at_confirmation(self) -> None:
        candidate = _games("a", 0, 190, 10) + _games("b", 0, 40, 160)
        baseline = _games("a", 0, 90, 110) + _games("b", 0, 100, 100)
        gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=PHASE_CONFIRMATION,
                            calibration=CALIBRATION_OK)
        self.assertEqual(gate["decision"], "rejected")

    def test_candidate_error_rejects_on_safety_regardless_of_phase(self) -> None:
        candidate = _games("a", 0, 10, 5) + [_game("a", 0, "our_error")]
        baseline = _games("a", 0, 5, 10)
        for phase in (PHASE_INTERIM, PHASE_CONFIRMATION):
            gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=phase)
            self.assertEqual(gate["decision"], "rejected")
            self.assertEqual(gate["reason"], "candidate_agent_error_safety")

    def test_infrastructure_failure_is_never_a_candidate_rejection(self) -> None:
        # iut.v2 (ADR-0013 §3): iut.v1 rejected on runner_error_rate_nonzero;
        # now a >10% per-stratum infrastructure-invalid rate voids the
        # evaluation instead.
        runner_error = {
            "opponent_id": "a",
            "candidate_player_index": 0,
            "candidate_result": "runner_error",
            "winner": "error",
            "winner_reason": "runner_error",
            "error": "run_battles exited 1",
        }
        candidate = _games("a", 0, 10, 5) + [dict(runner_error)] * 3
        baseline = _games("a", 0, 5, 10)
        for phase in (PHASE_INTERIM, PHASE_CONFIRMATION):
            gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=phase)
            self.assertEqual(gate["decision"], "inconclusive")
            self.assertEqual(gate["reason"], "evaluation_invalid_rate_exceeded")
            self.assertIn("a/seat0", gate["infrastructure_invalid"]["breaches"]["candidate"])

    def test_invalid_rate_at_or_below_ceiling_does_not_void(self) -> None:
        runner_error = {
            "opponent_id": "a",
            "candidate_player_index": 0,
            "candidate_result": "runner_error",
            "winner": "error",
            "winner_reason": "runner_error",
            "error": "boom",
        }
        candidate = _games("a", 0, 100, 100) + [dict(runner_error)] * 20  # 20/220 ≈ 9.1%
        baseline = _games("a", 0, 100, 100)
        gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=PHASE_INTERIM)
        self.assertNotEqual(gate["reason"], "evaluation_invalid_rate_exceeded")

    def test_verified_opponent_error_counts_as_candidate_win(self) -> None:
        opponent_error = {
            "opponent_id": "a",
            "candidate_player_index": 0,
            "candidate_result": "opponent_error",
            "statuses": ["DONE", "ERROR"],
            "rewards": [1, None],
        }
        candidate = _games("a", 0, 2, 3) + [dict(opponent_error)] * 20
        baseline = _games("a", 0, 2, 3) + [dict(opponent_error)] * 20
        strata = strata_from_game_records(candidate, baseline)
        # iut.v1 saw (2, 5) here; iut.v2 counts the 20 verified Kaggle-scored
        # error wins: (22, 25).
        self.assertEqual((strata[0].candidate_wins, strata[0].candidate_games), (22, 25))

    def test_unverified_opponent_error_is_excluded_not_counted(self) -> None:
        unverified = {
            "opponent_id": "a",
            "candidate_player_index": 0,
            "candidate_result": "opponent_error",
            # No statuses/rewards: cannot verify the wire pattern.
        }
        candidate = _games("a", 0, 2, 3) + [dict(unverified)] * 4
        baseline = _games("a", 0, 2, 3)
        strata = strata_from_game_records(candidate, baseline)
        self.assertEqual((strata[0].candidate_wins, strata[0].candidate_games), (2, 5))

    def test_futility_stop_on_clearly_negative_interim(self) -> None:
        candidate = _games("a", 0, 40, 160)
        baseline = _games("a", 0, 120, 80)
        gate = unified_gate(SAFE_METRICS, candidate, baseline, phase=PHASE_INTERIM)
        self.assertEqual(gate["decision"], "futility_stop")

    def test_no_baseline_is_inconclusive(self) -> None:
        gate = unified_gate(SAFE_METRICS, _games("a", 0, 5, 5), None)
        self.assertEqual(gate["decision"], "inconclusive")


class GateRegressionR3Test(unittest.TestCase):
    """Recorded-run regression for the iut.v1 -> iut.v2 semantics change.

    Fixture: the 100 R3 interim games (tests/fixtures/r3_gate_regression).
    Every intentional difference between the two gate versions is enumerated
    here; anything not listed must behave identically.
    """

    @classmethod
    def setUpClass(cls) -> None:
        fixture = ROOT / "tests" / "fixtures" / "r3_gate_regression" / "games.json"
        cls.games = json.loads(fixture.read_text(encoding="utf-8"))["games"]

    def test_v2_stratum_counts_with_enumerated_diffs_from_v1(self) -> None:
        strata = {s.name: s for s in strata_from_game_records(self.games, self.games)}
        # iut.v1 counted only reward-decided games (wins/games):
        #   abomasnow/seat0 2/5, abomasnow/seat1 2/4,
        #   lucario/seat0 10/23,  lucario/seat1 8/22.
        # iut.v2 additionally counts the 46 VERIFIED opponent-error games as
        # candidate wins (Kaggle wire scoring, ADR-0013 §1-2):
        expected = {
            "mega_abomasnow_ex/seat0": (22, 25),
            "mega_abomasnow_ex/seat1": (23, 25),
            "mega_lucario_ex/seat0": (12, 25),
            "mega_lucario_ex/seat1": (11, 25),
        }
        for name, (wins, games) in expected.items():
            self.assertEqual(
                (strata[name].candidate_wins, strata[name].candidate_games),
                (wins, games),
                name,
            )

    def test_v2_gate_runs_clean_on_r3_with_no_invalid_games(self) -> None:
        gate = unified_gate(SAFE_METRICS, self.games, self.games, phase=PHASE_INTERIM)
        # Self-comparison: zero delta, spans zero -> inconclusive; the point
        # is that nothing is rejected and no stratum is voided (iut.v1
        # rejected any run with nonzero unknown residue over 20%).
        self.assertEqual(gate["decision"], "inconclusive")
        self.assertEqual(gate["reason"], "aggregate_ci_spans_zero")
        self.assertEqual(gate["strata_count"], 4)


class PrimaryOpponentSetTest(unittest.TestCase):
    def test_frozen_artifact_loads_and_hash_verifies(self) -> None:
        from research.records.primary_opponents import (
            PRIMARY_OPPONENT_SET_V1,
            load_primary_opponent_set,
            primary_stratum_keys,
        )

        payload = load_primary_opponent_set(PRIMARY_OPPONENT_SET_V1)
        self.assertEqual(payload["gate_logic_version"], GATE_LOGIC_VERSION)
        self.assertEqual(
            primary_stratum_keys(payload),
            [
                "mega_abomasnow_ex/seat0",
                "mega_abomasnow_ex/seat1",
                "mega_lucario_ex/seat0",
                "mega_lucario_ex/seat1",
            ],
        )

    def test_tampered_artifact_hard_fails(self) -> None:
        import tempfile as _tempfile

        from research.records.primary_opponents import (
            PRIMARY_OPPONENT_SET_V1,
            load_primary_opponent_set,
        )

        payload = json.loads(PRIMARY_OPPONENT_SET_V1.read_text(encoding="utf-8"))
        payload["diagnostic_opponents"] = ["mega_abomasnow_ex"]
        with _tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as handle:
            json.dump(payload, handle)
            tampered = Path(handle.name)
        self.addCleanup(tampered.unlink)
        with self.assertRaises(ValueError):
            load_primary_opponent_set(tampered)


class ProvenanceTest(unittest.TestCase):
    def test_tree_sha_is_deterministic_and_content_sensitive(self) -> None:
        directory = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(directory, ignore_errors=True))
        (directory / "a.py").write_text("x = 1", encoding="utf-8")
        (directory / "sub").mkdir()
        (directory / "sub" / "b.py").write_text("y = 2", encoding="utf-8")
        first = tree_sha256(directory)
        self.assertEqual(first, tree_sha256(directory))
        (directory / "a.py").write_text("x = 2", encoding="utf-8")
        self.assertNotEqual(first, tree_sha256(directory))

    def test_compat_v2_requires_provenance(self) -> None:
        self.assertIsNone(evaluation_compat_hash_v2({"experiment_config": {}}))

    def test_compat_v2_match_and_mismatch(self) -> None:
        manifest = {
            "experiment_config": {"seeds": [1], "games_per_matchup": 2, "both_seats": True,
                                   "opponent_config": "dev.yaml"},
            "schedule": [{}, {}],
            "provenance": {
                "card_db_sha256": "c" * 64,
                "decks": {"d.csv": "d" * 64},
                "opponent_bundles": {"x": "e" * 64},
                "docker_image_id": "sha256:f",
                "kaggle_environments_version": "1.0",
                "v1_behavior_fingerprint": "a" * 64,
            },
        }
        same = evaluation_compat_hash_v2(json.loads(json.dumps(manifest)))
        self.assertEqual(evaluation_compat_hash_v2(manifest), same)
        changed = json.loads(json.dumps(manifest))
        changed["provenance"]["card_db_sha256"] = "0" * 64
        self.assertNotEqual(evaluation_compat_hash_v2(changed), same)


class CommittedRecordsTest(unittest.TestCase):
    def test_all_committed_artifacts_have_records_and_status(self) -> None:
        records = ModelRecords(ROOT / "models")
        names = [
            "distill_v1", "distill_v1_hi", "teacher_lucario", "teacher_lucario_ablate",
            "teacher_lucario_ow0", "teacher_lucario_ow03",
            "curve/distill_v1_g25", "curve/distill_v1_g50", "curve/distill_v1_g100",
        ]
        for name in names:
            status = records.current_status(name)
            self.assertIsNotNone(status, f"{name} has no status events")
            summary_path = ROOT / "models" / f"{name}.experiment.json"
            self.assertTrue(summary_path.exists(), f"{name} has no experiment summary")

    def test_teacher_lucario_is_experimental_not_promoted(self) -> None:
        records = ModelRecords(ROOT / "models")
        self.assertEqual(records.current_status("teacher_lucario"), "experimental")
        events = records.read_events("teacher_lucario")
        note = " ".join(event.get("note", "") for event in events)
        self.assertIn("did not promote", note)


if __name__ == "__main__":
    unittest.main()
