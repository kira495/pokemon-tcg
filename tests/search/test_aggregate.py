from __future__ import annotations

import unittest

from pokemon_tcg_ai.search.aggregate import (
    CandidateWorldResult,
    OverrideGateConfig,
    OverrideStatus,
    WorldEvaluationRound,
    aggregate_candidate_estimates,
    choose_override,
    effective_sample_size,
)


def _result(
    candidate: str,
    world: str,
    weight: float,
    utility: float | None,
    *,
    failure: str | None = None,
    terminal: str | None = None,
    confidence: float = 0.9,
) -> CandidateWorldResult:
    return CandidateWorldResult(
        candidate_id=candidate,
        world_id=world,
        posterior_weight=weight,
        utility=utility,
        leaf_confidence=confidence,
        terminal_result=terminal,
        latency_seconds=0.001,
        failure_code=failure,
    )


class PairedAggregationTest(unittest.TestCase):
    def test_paired_gate_uses_intersections_coverage_and_ess(self) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"w{index}",
                posterior_weight=0.25,
                results=(
                    _result("baseline", f"w{index}", 0.25, 0.10),
                    _result("better", f"w{index}", 0.25, 0.30),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            practical_margin=0.05,
            minimum_paired_effective_sample_size=3.0,
            minimum_paired_posterior_coverage=0.75,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "better"),
            baseline_candidate_id="baseline",
            config=config,
        )
        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.chosen_candidate_id, "better")
        better = next(
            estimate
            for estimate in estimates
            if estimate.candidate_id == "better"
        )
        self.assertEqual(better.paired_worlds, 4)
        self.assertAlmostEqual(better.paired_effective_sample_size, 4.0)
        assert better.paired_delta is not None
        self.assertAlmostEqual(better.paired_delta.weighted_mean, 0.2)

    def test_candidate_failures_are_not_inserted_as_fake_delta_values(
        self,
    ) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="w0",
                posterior_weight=0.8,
                results=(
                    _result("baseline", "w0", 0.8, 0.1),
                    _result("candidate", "w0", 0.8, None, failure="native"),
                ),
                complete=True,
            ),
            WorldEvaluationRound(
                world_id="w1",
                posterior_weight=0.2,
                results=(
                    _result("baseline", "w1", 0.2, 0.1),
                    _result("candidate", "w1", 0.2, 0.9),
                ),
                complete=True,
            ),
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.5,
            minimum_paired_effective_sample_size=1.0,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "candidate"),
            baseline_candidate_id="baseline",
            config=config,
        )
        candidate = next(
            item for item in estimates if item.candidate_id == "candidate"
        )
        self.assertEqual(candidate.paired_worlds, 1)
        self.assertAlmostEqual(
            candidate.paired_posterior_weight_covered,
            0.2,
        )
        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )
        self.assertEqual(
            decision.status,
            OverrideStatus.RETAIN_BASELINE,
        )

    def test_incomplete_world_round_is_excluded_for_every_candidate(
        self,
    ) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="complete",
                posterior_weight=0.5,
                results=(
                    _result("a", "complete", 0.5, 0.0),
                    _result("b", "complete", 0.5, 0.2),
                ),
                complete=True,
            ),
            WorldEvaluationRound(
                world_id="timeout",
                posterior_weight=0.5,
                results=(
                    _result("a", "timeout", 0.5, -1.0),
                ),
                complete=False,
                diagnostics=("timeout",),
            ),
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("a", "b"),
            baseline_candidate_id="a",
            config=OverrideGateConfig(
                minimum_paired_effective_sample_size=1.0
            ),
        )
        self.assertTrue(
            all(estimate.completed_worlds == 1 for estimate in estimates)
        )

    def test_effective_sample_size_respects_unequal_weights(self) -> None:
        self.assertAlmostEqual(effective_sample_size((0.5, 0.5)), 2.0)
        self.assertLess(effective_sample_size((0.99, 0.01)), 1.1)

    def test_baseline_itself_must_meet_the_effective_sample_gate(
        self,
    ) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="dominant",
                posterior_weight=0.99,
                results=(
                    _result("baseline", "dominant", 0.99, 0.0),
                    _result("candidate", "dominant", 0.99, 0.8),
                ),
                complete=True,
            ),
            WorldEvaluationRound(
                world_id="sliver",
                posterior_weight=0.01,
                results=(
                    _result("baseline", "sliver", 0.01, 0.0),
                    _result("candidate", "sliver", 0.01, 0.8),
                ),
                complete=True,
            ),
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.9,
            minimum_paired_effective_sample_size=1.5,
            practical_margin=0.1,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "candidate"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.INCONCLUSIVE)
        self.assertEqual(
            decision.reason_codes,
            ("baseline_evaluation_coverage_or_ess_insufficient",),
        )

    def test_terminal_loss_gate_uses_same_paired_worlds(self) -> None:
        rounds: list[WorldEvaluationRound] = []
        for index in range(10):
            baseline_loses_unpaired = index < 4
            candidate_loses_paired = index == 4
            candidate = (
                _result(
                    "candidate",
                    f"w{index}",
                    0.1,
                    None,
                    failure="native",
                )
                if baseline_loses_unpaired
                else _result(
                    "candidate",
                    f"w{index}",
                    0.1,
                    0.99,
                    terminal=(
                        "loss" if candidate_loses_paired else None
                    ),
                )
            )
            rounds.append(
                WorldEvaluationRound(
                    world_id=f"w{index}",
                    posterior_weight=0.1,
                    results=(
                        _result(
                            "baseline",
                            f"w{index}",
                            0.1,
                            -1.0 if baseline_loses_unpaired else 0.0,
                            terminal=(
                                "loss"
                                if baseline_loses_unpaired
                                else None
                            ),
                        ),
                        candidate,
                    ),
                    complete=True,
                )
            )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.6,
            minimum_paired_effective_sample_size=6.0,
            practical_margin=0.1,
            maximum_additional_terminal_loss_rate=0.05,
        )
        estimates = aggregate_candidate_estimates(
            tuple(rounds),
            candidate_ids=("baseline", "candidate"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )
        candidate_estimate = next(
            estimate
            for estimate in estimates
            if estimate.candidate_id == "candidate"
        )

        self.assertEqual(
            decision.status,
            OverrideStatus.RETAIN_BASELINE,
        )
        self.assertIn(
            "terminal_loss_rate_increase",
            decision.reason_codes,
        )
        self.assertAlmostEqual(
            candidate_estimate.paired_terminal_loss_rate,
            1.0 / 6.0,
        )
        self.assertEqual(
            candidate_estimate.paired_baseline_terminal_loss_rate,
            0.0,
        )

    def test_leaf_confidence_gate_uses_paired_baseline_confidence(
        self,
    ) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"w{index}",
                posterior_weight=0.25,
                results=(
                    _result(
                        "baseline",
                        f"w{index}",
                        0.25,
                        0.0,
                        confidence=0.0,
                    ),
                    _result(
                        "candidate",
                        f"w{index}",
                        0.25,
                        0.9,
                        confidence=1.0,
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
            minimum_leaf_confidence=0.5,
            practical_margin=0.1,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "candidate"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(
            decision.status,
            OverrideStatus.RETAIN_BASELINE,
        )
        self.assertIn(
            "paired_leaf_confidence_insufficient",
            decision.reason_codes,
        )

    def _decision_for_utilities(
        self,
        utilities: tuple[float, ...],
        *,
        config: OverrideGateConfig,
        paired_worlds: int | None = None,
    ):
        world_count = len(utilities)
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"w{index}",
                posterior_weight=1.0 / world_count,
                results=(
                    _result(
                        "baseline",
                        f"w{index}",
                        1.0 / world_count,
                        0.0,
                    ),
                    _result(
                        "challenger",
                        f"w{index}",
                        1.0 / world_count,
                        (
                            utilities[index]
                            if paired_worlds is None
                            or index < paired_worlds
                            else None
                        ),
                        failure=(
                            None
                            if paired_worlds is None
                            or index < paired_worlds
                            else "candidate_rollout_failure:injected"
                        ),
                    ),
                ),
                complete=True,
            )
            for index in range(world_count)
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "challenger"),
            baseline_candidate_id="baseline",
            config=config,
        )
        return choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

    def test_high_variance_positive_mean_fails_the_uncertainty_bound(
        self,
    ) -> None:
        """Doc: a conservative uncertainty bound gates the override.

        The mean paired improvement is positive and above the practical
        margin, but the deltas swing so wildly that the lower confidence
        bound is negative — the override must be rejected on the
        uncertainty-bound leg specifically.
        """
        config = OverrideGateConfig(
            practical_margin=0.02,
            minimum_paired_effective_sample_size=3.0,
            minimum_paired_posterior_coverage=0.75,
            minimum_leaf_confidence=0.5,
        )
        decision = self._decision_for_utilities(
            (1.0, -0.8, 1.0, -0.7),
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertIn("uncertainty_bound_not_met", decision.reason_codes)

    def test_positive_mean_below_practical_margin_is_rejected(self) -> None:
        config = OverrideGateConfig(
            practical_margin=0.10,
            minimum_paired_effective_sample_size=3.0,
            minimum_paired_posterior_coverage=0.75,
            minimum_leaf_confidence=0.5,
        )
        decision = self._decision_for_utilities(
            (0.05, 0.05, 0.05, 0.05),
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertIn("practical_margin_not_met", decision.reason_codes)

    def test_candidate_paired_coverage_gate_rejects_sparse_pairing(
        self,
    ) -> None:
        config = OverrideGateConfig(
            practical_margin=0.02,
            minimum_paired_effective_sample_size=1.0,
            minimum_paired_posterior_coverage=0.75,
            minimum_leaf_confidence=0.5,
        )
        decision = self._decision_for_utilities(
            (0.5, 0.5, 0.5, 0.5),
            config=config,
            paired_worlds=2,
        )

        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertIn(
            "paired_coverage_insufficient",
            decision.reason_codes,
        )

    def test_candidate_paired_ess_gate_rejects_thin_evidence(self) -> None:
        config = OverrideGateConfig(
            practical_margin=0.02,
            minimum_paired_effective_sample_size=3.0,
            minimum_paired_posterior_coverage=0.40,
            minimum_leaf_confidence=0.5,
        )
        decision = self._decision_for_utilities(
            (0.5, 0.5, 0.5, 0.5),
            config=config,
            paired_worlds=2,
        )

        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertIn("paired_ess_insufficient", decision.reason_codes)


if __name__ == "__main__":
    unittest.main()
