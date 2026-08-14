from __future__ import annotations

import unittest

from pokemon_tcg_ai.search.aggregate import (
    CandidateWorldResult,
    ChanceEvidenceMethod,
    ChanceStatus,
    OpponentDependencyClass,
    OverrideBasis,
    OverrideGateConfig,
    OverrideStatus,
    SearchEvidenceClass,
    WorldEvaluationRound,
    aggregate_candidate_estimates,
    choose_override,
    effective_sample_size,
)
from pokemon_tcg_ai.heuristics.evaluator import (
    DeterministicMilestoneVector,
    DeterministicTerminalClass,
    LineOutcomeClass,
    MilestoneDominance,
)


def _milestone(
    *,
    attacks: int = 0,
    prize_clock: int | None = 3,
    catastrophic: bool | None = False,
    terminal_class: DeterministicTerminalClass = (
        DeterministicTerminalClass.LIVE
    ),
) -> DeterministicMilestoneVector:
    return DeterministicMilestoneVector(
        terminal_class=terminal_class,
        attacks_this_turn=attacks,
        next_attacker_readiness=None,
        prize_clock_lower_bound=prize_clock,
        survival_redundancy=None,
        viable_backup_plan_count=None,
        destroyed_critical_plan_count=None,
        critical_resource_consumption=None,
        remaining_mobility=None,
        catastrophic_failure=catastrophic,
        evidence=(
            "root_safe_predecessor",
            "root_safe_executed_successor",
        ),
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
    tactical_fact: str | None = None,
    random_events: int = 0,
    represented_mass: float | None = None,
    validation_mass: float | None = None,
    chance_status: ChanceStatus = ChanceStatus.DETERMINISTIC,
    chance_coverage: float | None = None,
    visible_tactical_proof: bool = False,
    public_outcome_certificate: bool | None = None,
    opponent_dependency: OpponentDependencyClass = (
        OpponentDependencyClass.EXACT_LIST
    ),
    chance_method: ChanceEvidenceMethod | None = None,
    chance_sample_count: int = 0,
    chance_uncertainty: float | None = None,
    deterministic_milestones: DeterministicMilestoneVector | None = None,
    milestone_opponent_dependency: OpponentDependencyClass = (
        OpponentDependencyClass.UNRESOLVED
    ),
    milestone_certificate: bool = False,
) -> CandidateWorldResult:
    explicit_represented_mass = (
        weight if represented_mass is None else represented_mass
    )
    explicit_validation_mass = (
        explicit_represented_mass
        if validation_mass is None
        else validation_mass
    )
    return CandidateWorldResult(
        candidate_id=candidate,
        world_id=world,
        posterior_weight=weight,
        utility=utility,
        leaf_confidence=confidence,
        terminal_result=terminal,
        latency_seconds=0.001,
        failure_code=failure,
        tactical_oracle_fact=tactical_fact,
        random_event_count=random_events,
        represented_mass=explicit_represented_mass,
        validation_mass=explicit_validation_mass,
        chance_status=chance_status,
        chance_coverage=chance_coverage,
        chance_method=chance_method,
        chance_sample_count=chance_sample_count,
        chance_uncertainty=chance_uncertainty,
        opponent_dependency=(
            OpponentDependencyClass.PUBLIC
            if visible_tactical_proof
            else opponent_dependency
        ),
        visible_tactical_proof=visible_tactical_proof,
        public_outcome_certificate=(
            visible_tactical_proof
            if public_outcome_certificate is None
            else public_outcome_certificate
        ),
        deterministic_milestones=deterministic_milestones,
        milestone_event_fingerprint=(
            "0" * 64 if deterministic_milestones is not None else None
        ),
        milestone_opponent_dependency=milestone_opponent_dependency,
        milestone_certificate=milestone_certificate,
    )


class PairedAggregationTest(unittest.TestCase):
    def _isolated_tactical_decision(
        self,
        *,
        candidate_terminal: str | None = "win",
        candidate_fact: str = "immediate_legal_winning_line",
        candidate_visible: bool = True,
        candidate_random_events: int = 0,
        candidate_utility: float = 0.0,
    ):
        rounds = (
            WorldEvaluationRound(
                world_id="plumbing-world",
                posterior_weight=1.0,
                represented_mass=0.1,
                validation_mass=0.0,
                results=(
                    _result(
                        "baseline",
                        "plumbing-world",
                        1.0,
                        0.0,
                        tactical_fact="root_successor_nonterminal",
                        represented_mass=0.1,
                        validation_mass=0.0,
                        public_outcome_certificate=True,
                    ),
                    _result(
                        "candidate",
                        "plumbing-world",
                        1.0,
                        candidate_utility,
                        terminal=candidate_terminal,
                        tactical_fact=candidate_fact,
                        random_events=candidate_random_events,
                        represented_mass=0.1,
                        validation_mass=0.0,
                        visible_tactical_proof=candidate_visible,
                    ),
                ),
                complete=True,
            ),
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.9,
            minimum_paired_effective_sample_size=3.0,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "candidate"),
            baseline_candidate_id="baseline",
            config=config,
        )
        return choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

    def test_visible_deterministic_terminal_proof_bypasses_list_coverage(
        self,
    ) -> None:
        decision = self._isolated_tactical_decision()

        self.assertEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.chosen_candidate_id, "candidate")
        self.assertEqual(
            decision.basis,
            OverrideBasis.VISIBLE_TACTICAL_PROOF,
        )
        self.assertEqual(
            decision.evidence_class,
            SearchEvidenceClass.PUBLIC_DETERMINISTIC,
        )
        self.assertEqual(
            decision.reason_codes,
            ("visible_deterministic_tactical_proof_bypassed_coverage",),
        )

    def test_hidden_or_stochastic_tactical_results_cannot_bypass_coverage(
        self,
    ) -> None:
        hidden = self._isolated_tactical_decision(candidate_visible=False)
        stochastic = self._isolated_tactical_decision(
            candidate_random_events=1,
            candidate_visible=False,
        )

        self.assertNotEqual(hidden.status, OverrideStatus.OVERRIDE)
        self.assertEqual(hidden.chosen_candidate_id, "baseline")
        self.assertNotEqual(stochastic.status, OverrideStatus.OVERRIDE)
        self.assertEqual(stochastic.chosen_candidate_id, "baseline")

    def test_visible_nonterminal_soft_improvement_still_requires_coverage(
        self,
    ) -> None:
        decision = self._isolated_tactical_decision(
            candidate_terminal=None,
            candidate_fact="root_successor_nonterminal",
            candidate_utility=10.0,
        )

        self.assertNotEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.chosen_candidate_id, "baseline")

    def test_missing_chance_certificate_defaults_to_unknown(self) -> None:
        result = CandidateWorldResult(
            candidate_id="candidate",
            world_id="world",
            posterior_weight=1.0,
            utility=1.0,
            leaf_confidence=1.0,
            terminal_result="win",
            latency_seconds=0.0,
        )

        self.assertEqual(result.chance_status, ChanceStatus.UNKNOWN)
        self.assertEqual(result.chance_coverage, 0.0)
        self.assertEqual(result.represented_mass, 0.0)
        self.assertEqual(result.validation_mass, 0.0)

    def test_milestone_result_requires_exact_event_stream_fingerprint(self) -> None:
        fields = dict(
            candidate_id="candidate",
            world_id="world",
            posterior_weight=1.0,
            utility=0.0,
            leaf_confidence=1.0,
            terminal_result=None,
            latency_seconds=0.0,
            deterministic_milestones=_milestone(),
        )

        with self.assertRaisesRegex(ValueError, "recorded together"):
            CandidateWorldResult(**fields)
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            CandidateWorldResult(
                **fields,
                milestone_event_fingerprint="not-a-digest",
            )

    def test_exact_root_win_outranks_soft_leaf_score(self) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"w{index}",
                posterior_weight=0.25,
                results=(
                    _result(
                        "baseline",
                        f"w{index}",
                        0.25,
                        0.9,
                        tactical_fact="root_successor_nonterminal",
                    ),
                    _result(
                        "win",
                        f"w{index}",
                        0.25,
                        -0.5,
                        terminal="win",
                        confidence=0.0,
                        tactical_fact="immediate_legal_winning_line",
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "win"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.chosen_candidate_id, "win")
        self.assertEqual(decision.basis, OverrideBasis.PAIRED_CATEGORICAL)
        self.assertEqual(
            decision.reason_codes,
            ("exact_root_outcome_outranks_baseline",),
        )
        winning = next(item for item in estimates if item.candidate_id == "win")
        self.assertEqual(
            winning.paired_root_outcome,
            LineOutcomeClass.PROVEN_TERMINAL_WIN,
        )
        self.assertEqual(
            winning.paired_baseline_root_outcome,
            LineOutcomeClass.UNRESOLVED,
        )

    def test_mixed_root_outcomes_do_not_become_a_hard_override(self) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"w{index}",
                posterior_weight=0.25,
                results=(
                    _result(
                        "baseline",
                        f"w{index}",
                        0.25,
                        0.5,
                        tactical_fact="root_successor_nonterminal",
                    ),
                    _result(
                        "candidate",
                        f"w{index}",
                        0.25,
                        -0.5,
                        tactical_fact=(
                            "immediate_legal_winning_line"
                            if index < 2
                            else "root_successor_nonterminal"
                        ),
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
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

        candidate = next(
            item for item in estimates if item.candidate_id == "candidate"
        )
        self.assertIsNone(candidate.paired_root_outcome)
        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)

    def test_terminal_draw_is_not_an_absolute_priority_over_live_line(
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
                        terminal="draw",
                    ),
                    _result(
                        "high-utility",
                        f"w{index}",
                        0.25,
                        0.99,
                        tactical_fact="root_successor_nonterminal",
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
            practical_margin=0.01,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "high-utility"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.chosen_candidate_id, "high-utility")

    def test_hard_exact_override_requires_every_intended_world_pair(
        self,
    ) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"w{index}",
                posterior_weight=0.125,
                results=(
                    _result(
                        "baseline",
                        f"w{index}",
                        0.125,
                        0.0,
                        tactical_fact="root_successor_nonterminal",
                    ),
                    (
                        _result(
                            "partial-win",
                            f"w{index}",
                            0.125,
                            -0.5,
                            terminal="win",
                        )
                        if index < 5
                        else _result(
                            "partial-win",
                            f"w{index}",
                            0.125,
                            None,
                            failure="candidate_rollout_failure:injected",
                        )
                    ),
                ),
                complete=True,
            )
            for index in range(8)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.60,
            minimum_paired_effective_sample_size=5.0,
            practical_margin=0.01,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "partial-win"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )
        partial = next(
            item for item in estimates if item.candidate_id == "partial-win"
        )

        self.assertEqual(partial.intended_worlds, 8)
        self.assertEqual(partial.paired_worlds, 5)
        self.assertEqual(len(partial.paired_root_rank_deltas), 5)
        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertNotIn(
            "exact_root_outcome_outranks_baseline",
            decision.reason_codes,
        )

    def test_complete_line_terminal_result_uses_fixed_root_perspective(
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
                        0.5,
                        tactical_fact="root_successor_nonterminal",
                    ),
                    _result(
                        "root-win",
                        f"w{index}",
                        0.25,
                        -0.5,
                        terminal="win",
                        tactical_fact="complete_line_terminal_win",
                    ),
                    _result(
                        "root-loss",
                        f"w{index}",
                        0.25,
                        0.99,
                        terminal="loss",
                        tactical_fact="complete_line_terminal_loss",
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
            practical_margin=0.01,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "root-win", "root-loss"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )
        by_id = {item.candidate_id: item for item in estimates}

        self.assertEqual(
            by_id["root-win"].paired_root_outcome,
            LineOutcomeClass.PROVEN_TERMINAL_WIN,
        )
        self.assertEqual(
            by_id["root-loss"].paired_root_outcome,
            LineOutcomeClass.PROVEN_TERMINAL_LOSS,
        )
        self.assertEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.chosen_candidate_id, "root-win")
        self.assertEqual(decision.eligible_candidate_ids, ("root-win",))
        self.assertEqual(
            decision.reason_codes,
            ("exact_root_outcome_outranks_baseline",),
        )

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
        self.assertEqual(decision.basis, OverrideBasis.PAIRED_UTILITY)
        self.assertEqual(
            decision.evidence_class,
            SearchEvidenceClass.EXACT_LIST_DEPENDENT,
        )
        better = next(
            estimate
            for estimate in estimates
            if estimate.candidate_id == "better"
        )
        self.assertEqual(better.paired_worlds, 4)
        self.assertAlmostEqual(better.paired_effective_sample_size, 4.0)
        assert better.paired_delta is not None
        self.assertAlmostEqual(better.paired_delta.weighted_mean, 0.2)

    def test_uncontrolled_native_chance_cannot_drive_soft_override(self) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"w{index}",
                posterior_weight=0.25,
                results=(
                    _result("baseline", f"w{index}", 0.25, 0.0),
                    _result(
                        "lucky",
                        f"w{index}",
                        0.25,
                        0.9,
                        random_events=1,
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
            practical_margin=0.01,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "lucky"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertIn(
            "uncontrolled_native_randomness",
            decision.reason_codes,
        )

    def test_lucky_terminal_coin_cannot_drive_categorical_override(self) -> None:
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
                        tactical_fact="root_successor_nonterminal",
                    ),
                    _result(
                        "lucky-win",
                        f"w{index}",
                        0.25,
                        -0.5,
                        terminal="win",
                        random_events=1,
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "lucky-win"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        lucky = next(
            item for item in estimates if item.candidate_id == "lucky-win"
        )
        self.assertEqual(
            lucky.paired_chance_status,
            ChanceStatus.UNCONTROLLED,
        )
        self.assertEqual(lucky.paired_chance_coverage, 0.0)
        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertIn(
            "uncontrolled_native_randomness",
            decision.reason_codes,
        )

    def test_uncontrolled_chance_dominates_unresolved_paired_evidence(
        self,
    ) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="world",
                posterior_weight=1.0,
                results=(
                    _result(
                        "baseline",
                        "world",
                        1.0,
                        0.0,
                        chance_status=ChanceStatus.UNKNOWN,
                    ),
                    _result(
                        "candidate",
                        "world",
                        1.0,
                        0.5,
                        random_events=1,
                    ),
                ),
                complete=True,
            ),
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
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
        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(
            candidate.paired_chance_status,
            ChanceStatus.UNCONTROLLED,
        )
        self.assertEqual(
            candidate.paired_evidence_class,
            SearchEvidenceClass.INTRINSICALLY_STOCHASTIC,
        )
        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertIn(
            "uncontrolled_native_randomness",
            decision.reason_codes,
        )

    def test_unknown_chance_cannot_drive_categorical_override(self) -> None:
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
                        tactical_fact="root_successor_nonterminal",
                    ),
                    _result(
                        "unknown-win",
                        f"w{index}",
                        0.25,
                        -0.5,
                        terminal="win",
                        chance_status=ChanceStatus.UNKNOWN,
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "unknown-win"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.RETAIN_BASELINE)
        self.assertIn("chance_coverage_unknown", decision.reason_codes)

    def test_exhaustive_chance_coverage_can_support_hard_override(self) -> None:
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
                        tactical_fact="root_successor_nonterminal",
                    ),
                    _result(
                        "covered-win",
                        f"w{index}",
                        0.25,
                        -0.5,
                        terminal="win",
                        random_events=1,
                        chance_status=ChanceStatus.EXHAUSTIVELY_COVERED,
                        chance_coverage=1.0,
                        chance_method=ChanceEvidenceMethod.ENUMERATED,
                        chance_sample_count=2,
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
            minimum_paired_effective_sample_size=4.0,
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "covered-win"),
            baseline_candidate_id="baseline",
            config=config,
        )

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.chosen_candidate_id, "covered-win")

    def test_chance_methods_are_typed_and_bounded_sampling_is_not_exact(
        self,
    ) -> None:
        analytic = _result(
            "analytic",
            "world",
            1.0,
            0.0,
            chance_status=ChanceStatus.EXHAUSTIVELY_COVERED,
            chance_coverage=1.0,
            chance_method=ChanceEvidenceMethod.ANALYTIC_EXACT,
        )
        enumerated = _result(
            "enumerated",
            "world",
            1.0,
            0.0,
            random_events=1,
            chance_status=ChanceStatus.EXHAUSTIVELY_COVERED,
            chance_coverage=1.0,
            chance_method=ChanceEvidenceMethod.ENUMERATED,
            chance_sample_count=6,
        )
        bounded = _result(
            "bounded",
            "world",
            1.0,
            0.0,
            random_events=1,
            chance_status=ChanceStatus.UNKNOWN,
            chance_coverage=0.75,
            chance_method=ChanceEvidenceMethod.BOUNDED_SAMPLED,
            chance_sample_count=32,
            chance_uncertainty=0.08,
        )

        self.assertEqual(
            analytic.evidence_class,
            SearchEvidenceClass.INTRINSICALLY_STOCHASTIC,
        )
        self.assertEqual(enumerated.chance_sample_count, 6)
        self.assertEqual(bounded.chance_status, ChanceStatus.UNKNOWN)
        self.assertEqual(
            bounded.evidence_class,
            SearchEvidenceClass.INTRINSICALLY_STOCHASTIC,
        )
        with self.assertRaisesRegex(ValueError, "exact evidence method"):
            _result(
                "invalid",
                "world",
                1.0,
                0.0,
                chance_status=ChanceStatus.EXHAUSTIVELY_COVERED,
                chance_coverage=1.0,
            )

    def test_no_pairs_is_distinct_from_unknown_chance_certificate(self) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="world",
                posterior_weight=1.0,
                results=(
                    _result("baseline", "world", 1.0, 0.0),
                    _result(
                        "candidate",
                        "world",
                        1.0,
                        None,
                        failure="candidate_failed",
                    ),
                ),
                complete=True,
            ),
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=1.0,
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
        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(candidate.paired_worlds, 0)
        self.assertEqual(
            candidate.paired_chance_status,
            ChanceStatus.NO_PAIRED_EVIDENCE,
        )
        self.assertIn("chance_pairing_absent", decision.reason_codes)

    def test_profile_categorical_override_requires_every_shared_stratum(
        self,
    ) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"world-{index}",
                posterior_weight=0.5,
                represented_mass=0.5,
                validation_mass=0.0,
                stratum_id=stratum,
                required_for_profile_agreement=True,
                evaluation_schedule_group="shared-schedule",
                results=(
                    _result(
                        "baseline",
                        f"world-{index}",
                        0.5,
                        100.0,
                        tactical_fact="root_successor_nonterminal",
                        represented_mass=0.5,
                        validation_mass=0.0,
                        opponent_dependency=OpponentDependencyClass.PROFILE,
                    ),
                    _result(
                        "candidate",
                        f"world-{index}",
                        0.5,
                        -100.0,
                        terminal="win",
                        represented_mass=0.5,
                        validation_mass=0.0,
                        opponent_dependency=OpponentDependencyClass.PROFILE,
                    ),
                ),
                complete=True,
            )
            for index, stratum in enumerate(("profile-a", "profile-b"))
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.9,
            minimum_paired_effective_sample_size=2.0,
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
        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertEqual(candidate.paired_validated_mass, 0.0)
        self.assertEqual(candidate.agreement_mass, 0.0)
        self.assertEqual(
            candidate.required_strata,
            ("profile-a", "profile-b"),
        )
        self.assertEqual(
            candidate.paired_required_strata,
            candidate.required_strata,
        )
        self.assertEqual(candidate.missing_required_strata, ())
        self.assertEqual(candidate.losing_required_strata, ())
        self.assertEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.basis, OverrideBasis.PAIRED_CATEGORICAL)
        self.assertEqual(
            decision.evidence_class,
            SearchEvidenceClass.PROFILE_DEPENDENT,
        )

    def test_profile_evidence_fails_closed_on_loss_missing_or_mixed_schedule(
        self,
    ) -> None:
        def rounds_for(
            *,
            lose_second: bool = False,
            omit_second: bool = False,
            mixed_schedule: bool = False,
        ) -> tuple[WorldEvaluationRound, ...]:
            return tuple(
                WorldEvaluationRound(
                    world_id=f"world-{index}",
                    posterior_weight=0.5,
                    represented_mass=0.5,
                    validation_mass=0.0,
                    stratum_id=stratum,
                    required_for_profile_agreement=True,
                    evaluation_schedule_group=(
                        f"schedule-{index}"
                        if mixed_schedule
                        else "shared-schedule"
                    ),
                    results=(
                        _result(
                            "baseline",
                            f"world-{index}",
                            0.5,
                            0.0,
                            tactical_fact="root_successor_nonterminal",
                            represented_mass=0.5,
                            validation_mass=0.0,
                            opponent_dependency=(
                                OpponentDependencyClass.PROFILE
                            ),
                        ),
                        _result(
                            "candidate",
                            f"world-{index}",
                            0.5,
                            0.0,
                            terminal=(
                                "loss"
                                if lose_second and index == 1
                                else "win"
                            ),
                            represented_mass=0.5,
                            validation_mass=0.0,
                            opponent_dependency=(
                                OpponentDependencyClass.PROFILE
                            ),
                        ),
                    ),
                    complete=not (omit_second and index == 1),
                )
                for index, stratum in enumerate(("profile-a", "profile-b"))
            )

        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.9,
            minimum_paired_effective_sample_size=1.0,
        )

        def estimate_and_decision(rounds):
            estimates = aggregate_candidate_estimates(
                rounds,
                candidate_ids=("baseline", "candidate"),
                baseline_candidate_id="baseline",
                config=config,
            )
            return (
                next(
                    item
                    for item in estimates
                    if item.candidate_id == "candidate"
                ),
                choose_override(
                    estimates,
                    baseline_candidate_id="baseline",
                    config=config,
                ),
            )

        losing, losing_decision = estimate_and_decision(
            rounds_for(lose_second=True)
        )
        missing, missing_decision = estimate_and_decision(
            rounds_for(omit_second=True)
        )
        mixed, mixed_decision = estimate_and_decision(
            rounds_for(mixed_schedule=True)
        )

        self.assertEqual(losing.losing_required_strata, ("profile-b",))
        self.assertEqual(missing.missing_required_strata, ("profile-b",))
        self.assertFalse(mixed.profile_schedule_consistent)
        self.assertTrue(
            all(
                decision.status != OverrideStatus.OVERRIDE
                for decision in (
                    losing_decision,
                    missing_decision,
                    mixed_decision,
                )
            )
        )

    def test_high_validated_mass_cannot_bypass_losing_profile_stratum(
        self,
    ) -> None:
        utilities = (1.0, 1.0, -0.05)
        mass = 1.0 / len(utilities)
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"world-{index}",
                posterior_weight=mass,
                represented_mass=mass,
                validation_mass=mass,
                stratum_id=f"profile-{index}",
                required_for_profile_agreement=True,
                evaluation_schedule_group="shared-schedule",
                results=(
                    _result(
                        "baseline",
                        f"world-{index}",
                        mass,
                        0.0,
                        tactical_fact="root_successor_nonterminal",
                        represented_mass=mass,
                        validation_mass=mass,
                        opponent_dependency=OpponentDependencyClass.PROFILE,
                    ),
                    _result(
                        "candidate",
                        f"world-{index}",
                        mass,
                        utility,
                        tactical_fact="root_successor_nonterminal",
                        represented_mass=mass,
                        validation_mass=mass,
                        opponent_dependency=OpponentDependencyClass.PROFILE,
                    ),
                ),
                complete=True,
            )
            for index, utility in enumerate(utilities)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.6,
            minimum_paired_effective_sample_size=3.0,
            uncertainty_z=0.0,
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

        decision = choose_override(
            estimates,
            baseline_candidate_id="baseline",
            config=config,
        )

        self.assertAlmostEqual(candidate.paired_validated_mass, 1.0)
        self.assertEqual(candidate.losing_required_strata, ("profile-2",))
        self.assertNotEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertIn("cross_stratum_disagreement", decision.reason_codes)

    def test_high_validated_mass_cannot_bypass_profile_schedule_mismatch(
        self,
    ) -> None:
        mass = 0.5
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"world-{index}",
                posterior_weight=mass,
                represented_mass=mass,
                validation_mass=mass,
                stratum_id=f"profile-{index}",
                required_for_profile_agreement=True,
                evaluation_schedule_group=f"schedule-{index}",
                results=(
                    _result(
                        "baseline",
                        f"world-{index}",
                        mass,
                        0.0,
                        tactical_fact="root_successor_nonterminal",
                        represented_mass=mass,
                        validation_mass=mass,
                        opponent_dependency=OpponentDependencyClass.PROFILE,
                    ),
                    _result(
                        "candidate",
                        f"world-{index}",
                        mass,
                        0.0,
                        terminal="win",
                        represented_mass=mass,
                        validation_mass=mass,
                        opponent_dependency=OpponentDependencyClass.PROFILE,
                    ),
                ),
                complete=True,
            )
            for index in range(2)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.6,
            minimum_paired_effective_sample_size=2.0,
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

        self.assertNotEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertIn("profile_schedule_mismatch", decision.reason_codes)

    def test_mass_semantics_exclude_failed_and_incomplete_evaluations(
        self,
    ) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="validated",
                posterior_weight=0.5,
                sample_weight=0.5,
                represented_mass=0.2,
                results=(
                    _result(
                        "baseline",
                        "validated",
                        0.5,
                        0.0,
                        represented_mass=0.2,
                    ),
                    _result(
                        "candidate",
                        "validated",
                        0.5,
                        0.4,
                        represented_mass=0.2,
                    ),
                ),
                complete=True,
            ),
            WorldEvaluationRound(
                world_id="failed",
                posterior_weight=0.3,
                sample_weight=0.3,
                represented_mass=0.2,
                results=(
                    _result(
                        "baseline",
                        "failed",
                        0.3,
                        0.0,
                        represented_mass=0.2,
                    ),
                    _result(
                        "candidate",
                        "failed",
                        0.3,
                        None,
                        failure="native",
                        represented_mass=0.2,
                    ),
                ),
                complete=True,
            ),
            WorldEvaluationRound(
                world_id="incomplete",
                posterior_weight=0.2,
                sample_weight=0.2,
                represented_mass=0.1,
                results=(
                    _result(
                        "baseline",
                        "incomplete",
                        0.2,
                        0.0,
                        represented_mass=0.1,
                    ),
                ),
                complete=False,
            ),
        )
        estimates = aggregate_candidate_estimates(
            rounds,
            candidate_ids=("baseline", "candidate"),
            baseline_candidate_id="baseline",
            config=OverrideGateConfig(
                minimum_paired_effective_sample_size=1.0
            ),
        )
        by_id = {item.candidate_id: item for item in estimates}

        self.assertAlmostEqual(by_id["candidate"].sample_mass, 1.0)
        self.assertAlmostEqual(by_id["candidate"].represented_mass, 0.5)
        self.assertAlmostEqual(by_id["candidate"].completed_mass, 0.4)
        self.assertAlmostEqual(by_id["baseline"].validated_mass, 0.4)
        self.assertAlmostEqual(by_id["candidate"].validated_mass, 0.2)
        self.assertAlmostEqual(
            by_id["candidate"].paired_validated_mass,
            0.2,
        )
        self.assertAlmostEqual(by_id["candidate"].agreement_mass, 0.2)
        self.assertEqual(
            by_id["candidate"].posterior_weight_covered,
            by_id["candidate"].validated_mass,
        )
        self.assertEqual(
            by_id["candidate"].paired_posterior_weight_covered,
            by_id["candidate"].paired_validated_mass,
        )

    def test_represented_mass_does_not_count_as_validated_coverage(
        self,
    ) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"w{index}",
                posterior_weight=0.25,
                sample_weight=0.25,
                represented_mass=0.25,
                validation_mass=0.125,
                results=(
                    _result(
                        "baseline",
                        f"w{index}",
                        0.25,
                        0.0,
                        represented_mass=0.25,
                        validation_mass=0.125,
                    ),
                    _result(
                        "candidate",
                        f"w{index}",
                        0.25,
                        1.0,
                        represented_mass=0.25,
                        validation_mass=0.125,
                    ),
                ),
                complete=True,
            )
            for index in range(4)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.6,
            minimum_paired_effective_sample_size=4.0,
            practical_margin=0.01,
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
        candidate = next(
            item for item in estimates if item.candidate_id == "candidate"
        )

        self.assertEqual(candidate.represented_mass, 1.0)
        self.assertEqual(candidate.completed_mass, 1.0)
        self.assertEqual(candidate.validated_mass, 0.5)
        self.assertEqual(candidate.paired_validated_mass, 0.5)
        self.assertNotEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertIn(
            "baseline_validated_mass_insufficient",
            decision.reason_codes,
        )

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
        self.assertIn(
            "baseline_paired_ess_insufficient_for_utility",
            decision.reason_codes,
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

    def test_forged_public_and_exact_chance_metadata_fail_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "visible tactical proof"):
            _result(
                "candidate",
                "world",
                1.0,
                0.0,
                tactical_fact="root_successor_nonterminal",
                opponent_dependency=OpponentDependencyClass.PUBLIC,
            )
        with self.assertRaisesRegex(ValueError, "categorical fact"):
            _result(
                "candidate",
                "world",
                1.0,
                0.0,
                public_outcome_certificate=True,
            )
        with self.assertRaisesRegex(ValueError, "multiple covered branches"):
            _result(
                "candidate",
                "world",
                1.0,
                0.0,
                random_events=1,
                chance_status=ChanceStatus.EXHAUSTIVELY_COVERED,
                chance_coverage=1.0,
                chance_method=ChanceEvidenceMethod.ENUMERATED,
                chance_sample_count=1,
            )

    def test_profile_metadata_cannot_select_only_favorable_rounds(self) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="required",
                posterior_weight=0.5,
                stratum_id="profile-a",
                required_for_profile_agreement=True,
                evaluation_schedule_group="common",
                results=(
                    _result(
                        "baseline",
                        "required",
                        0.5,
                        0.0,
                        opponent_dependency=OpponentDependencyClass.PROFILE,
                    ),
                    _result(
                        "candidate",
                        "required",
                        0.5,
                        1.0,
                        opponent_dependency=OpponentDependencyClass.PROFILE,
                    ),
                ),
                complete=True,
            ),
            WorldEvaluationRound(
                world_id="omitted",
                posterior_weight=0.5,
                stratum_id="profile-b",
                evaluation_schedule_group="common",
                results=(
                    _result("baseline", "omitted", 0.5, 0.0),
                    _result("candidate", "omitted", 0.5, -1.0),
                ),
                complete=True,
            ),
        )

        with self.assertRaisesRegex(ValueError, "every scheduled round"):
            aggregate_candidate_estimates(
                rounds,
                candidate_ids=("baseline", "candidate"),
                baseline_candidate_id="baseline",
                config=OverrideGateConfig(
                    minimum_paired_effective_sample_size=1.0
                ),
            )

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

    def test_public_milestone_proof_bypasses_unexecuted_worlds_and_mass(
        self,
    ) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="certified",
                posterior_weight=0.5,
                represented_mass=0.1,
                validation_mass=0.0,
                results=(
                    _result(
                        "baseline",
                        "certified",
                        0.5,
                        0.8,
                        represented_mass=0.1,
                        validation_mass=0.0,
                        tactical_fact="root_successor_nonterminal",
                        deterministic_milestones=_milestone(attacks=0),
                        milestone_opponent_dependency=(
                            OpponentDependencyClass.PUBLIC
                        ),
                        milestone_certificate=True,
                    ),
                    _result(
                        "candidate",
                        "certified",
                        0.5,
                        -0.8,
                        represented_mass=0.1,
                        validation_mass=0.0,
                        tactical_fact="root_successor_nonterminal",
                        deterministic_milestones=_milestone(attacks=1),
                        milestone_opponent_dependency=(
                            OpponentDependencyClass.PUBLIC
                        ),
                        milestone_certificate=True,
                    ),
                ),
                complete=True,
            ),
            WorldEvaluationRound(
                world_id="not-executed",
                posterior_weight=0.5,
                represented_mass=0.9,
                validation_mass=0.0,
                results=(),
                complete=False,
            ),
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.9,
            minimum_paired_effective_sample_size=3.0,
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

        self.assertEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertEqual(decision.basis, OverrideBasis.PAIRED_MILESTONE)
        self.assertEqual(
            decision.evidence_class,
            SearchEvidenceClass.PUBLIC_DETERMINISTIC,
        )
        candidate = next(
            item for item in estimates if item.candidate_id == "candidate"
        )
        self.assertEqual(
            candidate.paired_milestone_relations,
            (MilestoneDominance.FIRST_DOMINATES,),
        )
        self.assertEqual(candidate.paired_worlds, 1)
        self.assertEqual(candidate.intended_worlds, 2)

    def test_profile_milestones_require_complete_common_nonlosing_strata(
        self,
    ) -> None:
        def decision_for(second_attacks: int):
            rounds = tuple(
                WorldEvaluationRound(
                    world_id=f"w{index}",
                    posterior_weight=0.5,
                    represented_mass=0.5,
                    validation_mass=0.5,
                    stratum_id=f"profile-{index}",
                    required_for_profile_agreement=True,
                    evaluation_schedule_group="common",
                    results=(
                        _result(
                            "baseline",
                            f"w{index}",
                            0.5,
                            0.8,
                            represented_mass=0.5,
                            validation_mass=0.5,
                            tactical_fact="root_successor_nonterminal",
                            deterministic_milestones=_milestone(attacks=1),
                            milestone_opponent_dependency=(
                                OpponentDependencyClass.PROFILE
                            ),
                            milestone_certificate=True,
                        ),
                        _result(
                            "candidate",
                            f"w{index}",
                            0.5,
                            -0.8,
                            represented_mass=0.5,
                            validation_mass=0.5,
                            tactical_fact="root_successor_nonterminal",
                            deterministic_milestones=_milestone(
                                attacks=(2 if index == 0 else second_attacks)
                            ),
                            milestone_opponent_dependency=(
                                OpponentDependencyClass.PROFILE
                            ),
                            milestone_certificate=True,
                        ),
                    ),
                    complete=True,
                )
                for index in range(2)
            )
            config = OverrideGateConfig(
                minimum_paired_posterior_coverage=0.9,
                minimum_paired_effective_sample_size=2.0,
            )
            estimates = aggregate_candidate_estimates(
                rounds,
                candidate_ids=("baseline", "candidate"),
                baseline_candidate_id="baseline",
                config=config,
            )
            return estimates, choose_override(
                estimates,
                baseline_candidate_id="baseline",
                config=config,
            )

        passing_estimates, passing = decision_for(1)
        failing_estimates, failing = decision_for(0)

        self.assertEqual(passing.status, OverrideStatus.OVERRIDE)
        self.assertEqual(passing.basis, OverrideBasis.PAIRED_MILESTONE)
        self.assertEqual(
            passing.evidence_class,
            SearchEvidenceClass.PROFILE_DEPENDENT,
        )
        passing_candidate = next(
            item
            for item in passing_estimates
            if item.candidate_id == "candidate"
        )
        self.assertFalse(
            passing_candidate.milestone_losing_required_strata
        )
        failing_candidate = next(
            item
            for item in failing_estimates
            if item.candidate_id == "candidate"
        )
        self.assertEqual(
            failing_candidate.milestone_losing_required_strata,
            ("profile-1",),
        )
        self.assertNotEqual(failing.status, OverrideStatus.OVERRIDE)
        self.assertIn(
            "cross_stratum_milestone_disagreement",
            failing.reason_codes,
        )

    def test_high_validated_mass_cannot_bypass_milestone_schedule_mismatch(
        self,
    ) -> None:
        rounds = tuple(
            WorldEvaluationRound(
                world_id=f"world-{index}",
                posterior_weight=0.5,
                represented_mass=0.5,
                validation_mass=0.5,
                stratum_id=f"profile-{index}",
                required_for_profile_agreement=True,
                evaluation_schedule_group=f"schedule-{index}",
                results=(
                    _result(
                        "baseline",
                        f"world-{index}",
                        0.5,
                        0.0,
                        tactical_fact="root_successor_nonterminal",
                        represented_mass=0.5,
                        validation_mass=0.5,
                        opponent_dependency=OpponentDependencyClass.EXACT_LIST,
                        deterministic_milestones=_milestone(attacks=0),
                        milestone_opponent_dependency=(
                            OpponentDependencyClass.PROFILE
                        ),
                        milestone_certificate=True,
                    ),
                    _result(
                        "candidate",
                        f"world-{index}",
                        0.5,
                        0.0,
                        tactical_fact="root_successor_nonterminal",
                        represented_mass=0.5,
                        validation_mass=0.5,
                        opponent_dependency=OpponentDependencyClass.EXACT_LIST,
                        deterministic_milestones=_milestone(attacks=1),
                        milestone_opponent_dependency=(
                            OpponentDependencyClass.PROFILE
                        ),
                        milestone_certificate=True,
                    ),
                ),
                complete=True,
            )
            for index in range(2)
        )
        config = OverrideGateConfig(
            minimum_paired_posterior_coverage=0.9,
            minimum_paired_effective_sample_size=2.0,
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

        self.assertNotEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertIn("profile_schedule_mismatch", decision.reason_codes)

    def test_exact_list_milestones_use_existing_validated_mass_threshold(
        self,
    ) -> None:
        def decision_for(validation_mass: float):
            rounds = tuple(
                WorldEvaluationRound(
                    world_id=f"w{index}",
                    posterior_weight=0.5,
                    represented_mass=0.5,
                    validation_mass=validation_mass,
                    results=(
                        _result(
                            "baseline",
                            f"w{index}",
                            0.5,
                            0.8,
                            represented_mass=0.5,
                            validation_mass=validation_mass,
                            tactical_fact="root_successor_nonterminal",
                            deterministic_milestones=_milestone(attacks=0),
                            milestone_opponent_dependency=(
                                OpponentDependencyClass.EXACT_LIST
                            ),
                            milestone_certificate=True,
                        ),
                        _result(
                            "candidate",
                            f"w{index}",
                            0.5,
                            -0.8,
                            represented_mass=0.5,
                            validation_mass=validation_mass,
                            tactical_fact="root_successor_nonterminal",
                            deterministic_milestones=_milestone(attacks=1),
                            milestone_opponent_dependency=(
                                OpponentDependencyClass.EXACT_LIST
                            ),
                            milestone_certificate=True,
                        ),
                    ),
                    complete=True,
                )
                for index in range(2)
            )
            config = OverrideGateConfig(
                minimum_paired_posterior_coverage=0.9,
                minimum_paired_effective_sample_size=3.0,
            )
            estimates = aggregate_candidate_estimates(
                rounds,
                candidate_ids=("baseline", "candidate"),
                baseline_candidate_id="baseline",
                config=config,
            )
            return choose_override(
                estimates,
                baseline_candidate_id="baseline",
                config=config,
            )

        covered = decision_for(0.5)
        sparse = decision_for(0.2)

        self.assertEqual(covered.status, OverrideStatus.OVERRIDE)
        self.assertEqual(covered.basis, OverrideBasis.PAIRED_MILESTONE)
        self.assertEqual(
            covered.evidence_class,
            SearchEvidenceClass.EXACT_LIST_DEPENDENT,
        )
        self.assertNotEqual(sparse.status, OverrideStatus.OVERRIDE)

    def test_post_chance_vector_never_drives_deterministic_milestone_path(
        self,
    ) -> None:
        rounds = (
            WorldEvaluationRound(
                world_id="chance",
                posterior_weight=1.0,
                results=(
                    _result(
                        "baseline",
                        "chance",
                        1.0,
                        0.8,
                        tactical_fact="root_successor_nonterminal",
                        chance_status=ChanceStatus.EXHAUSTIVELY_COVERED,
                        chance_coverage=1.0,
                        chance_method=ChanceEvidenceMethod.ENUMERATED,
                        chance_sample_count=2,
                        deterministic_milestones=_milestone(attacks=0),
                        milestone_opponent_dependency=(
                            OpponentDependencyClass.PUBLIC
                        ),
                        milestone_certificate=True,
                    ),
                    _result(
                        "candidate",
                        "chance",
                        1.0,
                        -0.8,
                        tactical_fact="root_successor_nonterminal",
                        chance_status=ChanceStatus.EXHAUSTIVELY_COVERED,
                        chance_coverage=1.0,
                        chance_method=ChanceEvidenceMethod.ENUMERATED,
                        chance_sample_count=2,
                        deterministic_milestones=_milestone(attacks=1),
                        milestone_opponent_dependency=(
                            OpponentDependencyClass.PUBLIC
                        ),
                        milestone_certificate=True,
                    ),
                ),
                complete=True,
            ),
        )
        config = OverrideGateConfig(
            minimum_paired_effective_sample_size=1.0,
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

        self.assertNotEqual(decision.status, OverrideStatus.OVERRIDE)
        self.assertIn(
            "milestone_requires_deterministic_no_chance_line",
            decision.reason_codes,
        )

    def test_forged_milestone_metadata_fails_closed(self) -> None:
        with self.assertRaisesRegex(ValueError, "contradicts terminal"):
            _result(
                "candidate",
                "world",
                1.0,
                -1.0,
                terminal="loss",
                deterministic_milestones=_milestone(
                    terminal_class=DeterministicTerminalClass.WIN,
                ),
                milestone_opponent_dependency=(
                    OpponentDependencyClass.PUBLIC
                ),
                milestone_certificate=True,
            )
        with self.assertRaisesRegex(ValueError, "root-safe typed vector"):
            _result(
                "candidate",
                "world",
                1.0,
                0.0,
                milestone_opponent_dependency=(
                    OpponentDependencyClass.PUBLIC
                ),
                milestone_certificate=True,
            )
        with self.assertRaisesRegex(ValueError, "root-safe typed vector"):
            _result(
                "candidate",
                "world",
                1.0,
                0.0,
                deterministic_milestones=DeterministicMilestoneVector(
                    terminal_class=DeterministicTerminalClass.LIVE,
                    attacks_this_turn=1,
                    next_attacker_readiness=None,
                    prize_clock_lower_bound=2,
                    survival_redundancy=None,
                    viable_backup_plan_count=None,
                    destroyed_critical_plan_count=None,
                    critical_resource_consumption=None,
                    remaining_mobility=None,
                    catastrophic_failure=False,
                ),
                milestone_opponent_dependency=(
                    OpponentDependencyClass.PUBLIC
                ),
                milestone_certificate=True,
            )


if __name__ == "__main__":
    unittest.main()
