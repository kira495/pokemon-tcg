"""The gate, its taxonomy, power sizing, and the ledger discipline."""

from __future__ import annotations

import os
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.arena.ledger import (
    LedgerConflictError,
    LedgerCorruptionError,
    append_unique,
    read_entries,
    reconcile_promotions,
    record_confirmation_attempt,
)
from pokemon_tcg_ai.arena.power import (
    DEFAULT_MARGIN,
    DEFAULT_SIMULATIONS,
    DEFAULT_TARGET_POWER,
    StratumAssumptions,
    estimate_stratum_history,
    required_schedule,
    simulate_power,
)
from pokemon_tcg_ai.arena.promotion import (
    CATEGORY_CANDIDATE_AGENT_ERROR,
    CATEGORY_CLEAN,
    CATEGORY_INFRASTRUCTURE_INVALID,
    CATEGORY_OPPONENT_ERROR_WIN,
    GATE_LOGIC_VERSION,
    build_strata,
    classify_game,
    infrastructure_invalid_rates,
    iut_promotion_gate,
    stratum_key,
)
from pokemon_tcg_ai.arena.stats import (
    Stratum,
    noninferiority_ok,
    stratified_bootstrap,
    stratified_delta,
)


def row(
    *,
    rewards=(1, -1),
    legal=True,
    issues=(),
    a_invalid=0,
    b_invalid=0,
    a_errors=(),
    b_errors=(),
    opponent="abomasnow",
    seat_a=0,
    environment_exception=None,
):
    return {
        "job": {
            "policy_a_key": "candidate",
            "policy_b_key": opponent,
            "policy_a_seat": seat_a,
        },
        "rewards": list(rewards),
        "rewards_are_valid": True,
        "legal_completion": legal,
        "completion_issues": list(issues),
        "environment_exception": environment_exception,
        "telemetry_a": {
            "policy": "candidate",
            "invalid_selections": a_invalid,
            "callback_errors": list(a_errors),
        },
        "telemetry_b": {
            "policy": opponent,
            "invalid_selections": b_invalid,
            "callback_errors": list(b_errors),
        },
    }


class TaxonomyTest(unittest.TestCase):
    def test_clean_win_and_loss(self) -> None:
        won = classify_game(row(rewards=(1, -1)), candidate_role="a")
        self.assertEqual(won, {"category": CATEGORY_CLEAN, "decidable": True, "won": True})
        lost = classify_game(row(rewards=(-1, 1)), candidate_role="a")
        self.assertEqual(lost["category"], CATEGORY_CLEAN)
        self.assertFalse(lost["won"])

    def test_role_b_reads_the_other_seat(self) -> None:
        """The same row is a win for one arm and a loss for the other."""

        record = row(rewards=(1, -1))
        self.assertTrue(classify_game(record, candidate_role="a")["won"])
        self.assertFalse(classify_game(record, candidate_role="b")["won"])

    def test_opponent_failure_is_a_candidate_win(self) -> None:
        classified = classify_game(row(rewards=(-1, 1), b_invalid=2), candidate_role="a")
        self.assertEqual(classified["category"], CATEGORY_OPPONENT_ERROR_WIN)
        self.assertTrue(classified["decidable"])
        self.assertTrue(classified["won"], "opponent crash is a real win under iut.v2")

    def test_candidate_failure_is_a_loss_even_when_it_won_on_reward(self) -> None:
        classified = classify_game(row(rewards=(1, -1), a_invalid=1), candidate_role="a")
        self.assertEqual(classified["category"], CATEGORY_CANDIDATE_AGENT_ERROR)
        self.assertTrue(classified["decidable"])
        self.assertFalse(classified["won"])

    def test_candidate_fault_outranks_opponent_fault(self) -> None:
        """Both sides broke: it must not be laundered into a win."""

        classified = classify_game(
            row(a_errors=("boom",), b_invalid=3), candidate_role="a"
        )
        self.assertEqual(classified["category"], CATEGORY_CANDIDATE_AGENT_ERROR)

    def test_infrastructure_failures_are_excluded_not_scored(self) -> None:
        for record in (
            row(issues=("environment_exception",)),
            row(issues=("worker_timeout",)),
            row(issues=("episode_step_limit_reached",)),
            row(legal=False),
            row(environment_exception={"type": "RuntimeError"}),
            row(rewards=(None, None)),
        ):
            with self.subTest(record["completion_issues"]):
                classified = classify_game(record, candidate_role="a")
                self.assertEqual(classified["category"], CATEGORY_INFRASTRUCTURE_INVALID)
                self.assertFalse(classified["decidable"])

    def test_unattributable_policy_issue_is_infrastructure_not_a_guess(self) -> None:
        classified = classify_game(
            row(issues=("invalid_policy_selection",)), candidate_role="a"
        )
        self.assertEqual(classified["category"], CATEGORY_INFRASTRUCTURE_INVALID)

    def test_stratum_key_is_opponent_by_candidate_seat(self) -> None:
        self.assertEqual(
            stratum_key(row(opponent="crustle", seat_a=1), candidate_role="a"),
            "crustle|seat1",
        )
        self.assertEqual(
            stratum_key(row(opponent="crustle", seat_a=1), candidate_role="b"),
            "candidate|seat0",
        )

    def test_invalid_rate_is_over_scheduled_games(self) -> None:
        rows = [row() for _ in range(8)] + [row(legal=False) for _ in range(2)]
        rates = infrastructure_invalid_rates(rows, candidate_role="a")
        self.assertAlmostEqual(rates["abomasnow|seat0"], 0.2)


class GateTest(unittest.TestCase):
    def _strata(self, candidate: int, baseline: int, games: int = 400):
        return [
            Stratum(
                name=f"s{i}",
                weight=1.0,
                candidate_wins=candidate,
                candidate_games=games,
                baseline_wins=baseline,
                baseline_games=games,
            )
            for i in range(2)
        ]

    def test_clear_win_promotes(self) -> None:
        verdict = iut_promotion_gate(self._strata(300, 200))
        self.assertEqual(verdict["decision"], "promoted")
        self.assertEqual(verdict["gate_logic_version"], GATE_LOGIC_VERSION)

    def test_clear_loss_rejects(self) -> None:
        self.assertEqual(
            iut_promotion_gate(self._strata(200, 300))["decision"], "rejected"
        )

    def test_tie_is_inconclusive_not_a_rejection(self) -> None:
        verdict = iut_promotion_gate(self._strata(200, 200))
        self.assertEqual(verdict["decision"], "inconclusive")
        self.assertEqual(verdict["reason"], "aggregate_ci_spans_zero")

    def test_stratum_collapse_blocks_a_positive_aggregate(self) -> None:
        """The whole point of the per-stratum floor."""

        strata = [
            Stratum(
                name="easy",
                weight=1.0,
                candidate_wins=390,
                candidate_games=400,
                baseline_wins=200,
                baseline_games=400,
            ),
            Stratum(
                name="denial",
                weight=1.0,
                candidate_wins=100,
                candidate_games=400,
                baseline_wins=200,
                baseline_games=400,
            ),
        ]
        verdict = iut_promotion_gate(strata)
        self.assertGreater(verdict["aggregate"]["ci95"][0], 0)
        self.assertEqual(verdict["decision"], "rejected")
        self.assertEqual(verdict["reason"], "stratum_noninferiority_failed")

    def test_safety_failure_rejects_regardless_of_win_rates(self) -> None:
        verdict = iut_promotion_gate(self._strata(300, 200), safety_failures=1)
        self.assertEqual(verdict["decision"], "rejected")
        self.assertEqual(verdict["reason"], "candidate_agent_error")

    def test_excess_invalid_rate_voids_rather_than_rejects(self) -> None:
        verdict = iut_promotion_gate(
            self._strata(300, 200), invalid_rates={"s0": 0.2, "s1": 0.0}
        )
        self.assertEqual(verdict["decision"], "inconclusive")
        self.assertEqual(verdict["reason"], "evaluation_invalid_rate_exceeded")
        self.assertEqual(verdict["invalid_rate_breaches"], ["s0"])

    def test_build_strata_drops_infrastructure_games_from_both_arms(self) -> None:
        candidate = [row() for _ in range(6)] + [row(legal=False) for _ in range(2)]
        baseline = [row(rewards=(-1, 1)) for _ in range(5)]
        strata = build_strata(candidate, baseline)
        self.assertEqual(len(strata), 1)
        self.assertEqual(strata[0].candidate_games, 6)
        self.assertEqual(strata[0].candidate_wins, 6)
        self.assertEqual(strata[0].baseline_games, 5)
        self.assertEqual(strata[0].baseline_wins, 0)

    def test_build_strata_requires_both_arms_present(self) -> None:
        candidate = [row(opponent="crustle")]
        baseline = [row(opponent="abomasnow")]
        self.assertEqual(build_strata(candidate, baseline), [])


class StatsTest(unittest.TestCase):
    def test_stratified_delta_weights_normalize(self) -> None:
        strata = [
            Stratum(
                name="a",
                weight=3.0,
                candidate_wins=60,
                candidate_games=100,
                baseline_wins=50,
                baseline_games=100,
            ),
            Stratum(
                name="b",
                weight=1.0,
                candidate_wins=60,
                candidate_games=100,
                baseline_wins=50,
                baseline_games=100,
            ),
        ]
        result = stratified_delta(strata)
        self.assertAlmostEqual(result.delta, 0.1, places=6)
        self.assertAlmostEqual(
            sum(entry["weight"] for entry in result.per_stratum), 1.0
        )

    def test_noninferiority_margin_behaviour(self) -> None:
        self.assertTrue(noninferiority_ok(500, 1000, 500, 1000, margin=0.05))
        self.assertFalse(noninferiority_ok(300, 1000, 500, 1000, margin=0.05))

    def test_stratified_bootstrap_is_deterministic_and_brackets_point(self) -> None:
        games = [{"s": "a", "v": 1.0} for _ in range(50)]
        games += [{"s": "b", "v": 0.0} for _ in range(50)]
        args = (
            games,
            lambda game: str(game["s"]),
            {"a": 1.0, "b": 1.0},
            lambda game: float(game["v"]),
        )
        first = stratified_bootstrap(*args, n_boot=200, seed=7)
        second = stratified_bootstrap(*args, n_boot=200, seed=7)
        self.assertEqual(first, second)
        point, low, high = first
        self.assertAlmostEqual(point, 0.5)
        self.assertLessEqual(low, point)
        self.assertLessEqual(point, high)

    def test_stratified_delta_rejects_empty_input(self) -> None:
        with self.assertRaises(ValueError):
            stratified_delta([])


class PowerTest(unittest.TestCase):
    def test_v1_defaults_are_preserved(self) -> None:
        self.assertEqual(DEFAULT_SIMULATIONS, 2000)
        self.assertEqual(DEFAULT_TARGET_POWER, 0.8)
        self.assertEqual(DEFAULT_MARGIN, 0.05)

    def _assumptions(self, scheduled: int):
        return [
            StratumAssumptions("abomasnow|seat0", 0.5, 1.0, scheduled),
            StratumAssumptions("abomasnow|seat1", 0.5, 1.0, scheduled),
        ]

    def test_power_rises_with_sample_size(self) -> None:
        small = simulate_power(self._assumptions(50), 0.10, simulations=300, seed=1)
        large = simulate_power(self._assumptions(800), 0.10, simulations=300, seed=1)
        self.assertLess(small["power"], large["power"])

    def test_null_effect_promotion_rate_is_near_alpha(self) -> None:
        """A no-difference candidate must almost never promote."""

        report = simulate_power(self._assumptions(400), 0.0, simulations=600, seed=3)
        self.assertLess(report["power"], 0.05)

    def test_required_schedule_meets_target(self) -> None:
        found = required_schedule(
            self._assumptions(100), 0.10, simulations=400, seed=5
        )
        self.assertTrue(found["affordable"])
        self.assertGreaterEqual(found["power_report"]["power"], DEFAULT_TARGET_POWER)

    def test_unaffordable_effect_reports_rather_than_shrinking(self) -> None:
        found = required_schedule(
            self._assumptions(2), 0.001, simulations=60, seed=5, max_factor=4.0
        )
        self.assertFalse(found["affordable"])
        self.assertIn("do not shrink the effect", found["verdict"])

    def test_history_extractor_reproduces_counts(self) -> None:
        rows = [row() for _ in range(7)] + [row(legal=False) for _ in range(3)]
        history = estimate_stratum_history(rows)["abomasnow|seat0"]
        self.assertEqual(history["scheduled"], 10)
        self.assertEqual(history["decidable"], 7)
        self.assertEqual(history["wins"], 7)
        self.assertAlmostEqual(history["decidable_yield"], 0.7)
        self.assertAlmostEqual(history["win_rate_decidable"], 1.0)


class LedgerTest(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def test_append_is_idempotent_on_identical_content(self) -> None:
        path = self.dir / "l.jsonl"
        entry = {"run_id": "r1", "decision": "inconclusive"}
        self.assertEqual(append_unique(path, entry), "appended")
        self.assertEqual(append_unique(path, dict(entry, at="later")), "duplicate")
        self.assertEqual(len(read_entries(path)), 1)

    def test_same_key_different_content_is_a_hard_error(self) -> None:
        path = self.dir / "l.jsonl"
        append_unique(path, {"run_id": "r1", "decision": "inconclusive"})
        with self.assertRaises(LedgerConflictError):
            append_unique(path, {"run_id": "r1", "decision": "promoted"})

    def test_missing_key_field_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            append_unique(self.dir / "l.jsonl", {"decision": "promoted"})

    def test_every_verdict_reaches_the_authoritative_ledger(self) -> None:
        for index, decision in enumerate(("promoted", "rejected", "inconclusive")):
            record_confirmation_attempt(
                {"run_id": f"r{index}", "decision": decision},
                records_dir=self.dir,
            )
        attempts = read_entries(self.dir / "confirmation_attempts.jsonl")
        promotions = read_entries(self.dir / "promotions.jsonl")
        self.assertEqual(len(attempts), 3)
        self.assertEqual([entry["run_id"] for entry in promotions], ["r0"])

    def test_reconcile_repairs_a_crash_between_the_two_appends(self) -> None:
        append_unique(
            self.dir / "confirmation_attempts.jsonl",
            {"run_id": "r9", "decision": "promoted"},
        )
        outcome = reconcile_promotions(records_dir=self.dir)
        self.assertEqual(outcome["appended"], ["r9"])
        self.assertEqual(
            reconcile_promotions(records_dir=self.dir)["appended"], []
        )

    def test_promotion_with_no_authoritative_source_is_corruption(self) -> None:
        append_unique(
            self.dir / "promotions.jsonl", {"run_id": "ghost", "decision": "promoted"}
        )
        with self.assertRaises(LedgerCorruptionError):
            reconcile_promotions(records_dir=self.dir)

    def test_entries_are_fsynced_and_readable_from_another_handle(self) -> None:
        path = self.dir / "l.jsonl"
        append_unique(path, {"run_id": "r1", "decision": "promoted"})
        with open(path, "rb") as handle:
            os.fsync(handle.fileno())
        self.assertEqual(read_entries(path)[0]["run_id"], "r1")


if __name__ == "__main__":
    unittest.main()
