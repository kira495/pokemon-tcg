from __future__ import annotations

import json
import unittest
from dataclasses import replace
from pathlib import Path

from pokemon_tcg_ai.heuristics.evaluator import (
    DeterministicMilestoneVector,
    DeterministicTerminalClass,
    MilestoneDominance,
)
from pokemon_tcg_ai.search.aggregate import (
    ChanceEvidenceMethod,
    ChanceStatus,
    OpponentDependencyClass,
    OverrideBasis,
    SearchEvidenceClass,
)
from pokemon_tcg_ai.search.chance import (
    STOCHASTIC_MILESTONE_VERSION,
    hidden_draw_comparison_scope_id,
)
from pokemon_tcg_ai.search.trace import (
    BudgetConfig,
    BudgetUsage,
    CandidateChanceAnalysisTrace,
    CandidateChanceTrace,
    CandidateDropTrace,
    CandidateRetentionTrace,
    CandidateSelectionStageTrace,
    CandidateTrace,
    EstimateTrace,
    LeafTrace,
    SampledWorldSummary,
    SearchOutcome,
    SearchDisposition,
    SearchReasonTrace,
    SearchTrace,
    TransitionTraceSummary,
    search_trace_from_json,
)


_LEGACY_TRACE_FIXTURES = (
    Path(__file__).resolve().parents[1]
    / "fixtures"
    / "search_trace_legacy_v6_v9.json"
)


def _candidate_evidence():
    retention = CandidateRetentionTrace(
        input_count=1,
        retained_candidate_ids=("candidate:a",),
        protected_candidate_ids=("candidate:a",),
        covered_roles=("attack",),
        dropped=(),
        requested_limit=3,
        effective_count=1,
    )
    selection = CandidateSelectionStageTrace(
        candidate_limit=3,
        input_candidate_ids=("candidate:a",),
        protected_candidate_ids=("candidate:a",),
        mandatory_candidate_ids=("candidate:a",),
        role_representative_candidate_ids=(),
        ranked_fill_candidate_ids=(),
        selected_candidate_ids=("candidate:a",),
        dropped_candidate_ids=(),
        overflow=False,
        retention_report=retention,
    )
    return retention, selection


def _trace() -> SearchTrace:
    retention, selection = _candidate_evidence()
    return SearchTrace(
        root_observation_fingerprint="observation",
        representation_fingerprints=(("protocol", "p1"),),
        deck_profile_fingerprint="deck",
        strategic_state_fingerprint="strategic-state",
        public_knowledge_fingerprint="knowledge",
        evaluator_and_ontology_versions=(
            ("evaluator", "e1"),
            ("ontology", "o1"),
        ),
        budget_config=BudgetConfig(
            wall_time_seconds=0.1,
            native_step_limit=10,
            world_limit=2,
            candidate_limit=3,
            prompt_depth_limit=5,
        ),
        aggregation_config=(("version", "a1"),),
        override_gate_config=(("margin", 0.02),),
        confidence_policy_version="confidence.v1",
        evaluation_schedule=("world-major",),
        heuristic_baseline="candidate:a",
        emergency_legal_fallback="candidate:a",
        incoming_resolution_intent=None,
        candidates=(
            CandidateTrace(
                candidate_id="candidate:a",
                selected_indices=(0,),
                role_tags=("attack",),
                heuristic_score=0.2,
                heuristic_confidence=1.0,
                unknown_semantics=False,
                reason_codes=("test",),
                joint_plan_graph_fingerprint="joint-plan-graph:test",
                joint_plan_routes_lost=("route:lost",),
                joint_plan_plans_disabled=("plan:disabled",),
                joint_plan_opportunity_cost_count=1,
                joint_plan_conflict_count=2,
                joint_plan_resource_slack_delta=-1,
                joint_plan_deadline_slack_delta=-2,
                joint_plan_categorical=True,
                transition=TransitionTraceSummary(
                    transition_id="transition:a",
                    template_ids=("template:a",),
                    binding_authorities=("cabt_legal",),
                    target_status="exact",
                    exact_targets=("card:1:serial:2",),
                    deferred_target_specs=(),
                    consumed_windows=("attack",),
                    closed_windows=("attack", "attachment"),
                    earliest_time="current_prompt",
                    latest_time="current_prompt",
                    outcome_nature="deterministic",
                    unresolved_fields=(),
                ),
            ),
        ),
        sampled_world_summaries=(),
        native_failures=(),
        random_event_summaries=(),
        leaf_evaluations=(),
        candidate_estimates=(),
        chosen_candidate="candidate:a",
        outgoing_resolution_intent=None,
        continuation_status=None,
        override_reason=("retained",),
        fallback_reason=(),
        outcome=SearchOutcome.HEURISTIC_RETAINED,
        budget_usage=BudgetUsage(
            wall_time_seconds=0.01,
            native_steps=2,
            worlds_started=1,
            worlds_completed=1,
            candidates_started=1,
            candidates_completed=1,
            peak_live_nodes=2,
            prompt_depth=1,
            resolution_segments=1,
            strategic_boundaries=1,
        ),
        elapsed_seconds=0.01,
        baseline_candidate_retention=retention,
        candidate_selection=selection,
    )


def _milestone(attacks: int) -> DeterministicMilestoneVector:
    return DeterministicMilestoneVector(
        terminal_class=DeterministicTerminalClass.LIVE,
        attacks_this_turn=attacks,
        next_attacker_readiness=None,
        prize_clock_lower_bound=3,
        survival_redundancy=None,
        viable_backup_plan_count=None,
        destroyed_critical_plan_count=None,
        critical_resource_consumption=None,
        remaining_mobility=None,
        catastrophic_failure=False,
        evidence=(
            "root_safe_predecessor",
            "root_safe_executed_successor",
        ),
    )


class SearchTraceTest(unittest.TestCase):
    def test_canonical_round_trip_preserves_fingerprint(self) -> None:
        trace = _trace()
        loaded = search_trace_from_json(trace.to_json())
        self.assertEqual(loaded, trace)
        self.assertEqual(loaded.fingerprint, trace.fingerprint)
        self.assertEqual(
            loaded.candidates[0].joint_plan_routes_lost,
            ("route:lost",),
        )

    def test_v11_round_trip_strips_v12_joint_plan_fields(self) -> None:
        legacy = replace(
            _trace(),
            trace_version="search-trace.v11",
            fingerprint="",
        )

        payload = json.loads(legacy.to_json())
        loaded = search_trace_from_json(legacy.to_json())

        self.assertNotIn(
            "joint_plan_graph_fingerprint",
            payload["candidates"][0],
        )
        self.assertEqual(loaded, legacy)
        self.assertEqual(
            loaded.candidates[0].joint_plan_graph_fingerprint,
            "",
        )

    def test_frozen_hand_authored_v6_v9_payloads_remain_loadable(self) -> None:
        fixture = json.loads(_LEGACY_TRACE_FIXTURES.read_text())
        payloads = fixture["traces"]
        self.assertEqual(
            set(payloads),
            {
                "search-trace.v6",
                "search-trace.v7",
                "search-trace.v8",
                "search-trace.v9",
            },
        )

        loaded = {
            version: search_trace_from_json(
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
            )
            for version, payload in payloads.items()
        }

        for version, trace in loaded.items():
            with self.subTest(version=version):
                self.assertEqual(trace.trace_version, version)
                self.assertEqual(json.loads(trace.to_json()), payloads[version])

        v9 = loaded["search-trace.v9"]
        self.assertTrue(v9.leaf_evaluations[0].milestone_certificate)
        self.assertEqual(
            v9.leaf_evaluations[0].deterministic_milestones.attacks_this_turn,
            1,
        )
        self.assertTrue(
            v9.candidate_estimates[0].paired_milestone_certificate
        )
        self.assertEqual(
            v9.candidate_estimates[0].paired_milestone_relations,
            (MilestoneDominance.FIRST_DOMINATES,),
        )

    def test_legacy_milestone_loader_does_not_coerce_forged_metadata(
        self,
    ) -> None:
        fixture = json.loads(_LEGACY_TRACE_FIXTURES.read_text())

        for field, value, message in (
            ("version", "forged-version", "version"),
            ("evidence", [1], "evidence"),
        ):
            payload = json.loads(
                json.dumps(fixture["traces"]["search-trace.v9"])
            )
            payload["leaf_evaluations"][0]["deterministic_milestones"][
                field
            ] = value
            with self.subTest(field=field), self.assertRaisesRegex(
                ValueError,
                message,
            ):
                search_trace_from_json(json.dumps(payload))

    def test_milestone_leaf_and_estimate_round_trip_losslessly(self) -> None:
        baseline = _milestone(0)
        candidate = _milestone(1)
        leaf = LeafTrace(
            world_id="world",
            candidate_id="candidate:a",
            utility=0.0,
            confidence=1.0,
            terminal_result=None,
            evaluator_version="evaluator",
            tactical_oracle_fact="root_successor_nonterminal",
            sample_weight=1.0,
            represented_mass=1.0,
            validation_mass=1.0,
            chance_status=ChanceStatus.DETERMINISTIC,
            chance_coverage=1.0,
            opponent_dependency=OpponentDependencyClass.EXACT_LIST,
            evidence_class=SearchEvidenceClass.EXACT_LIST_DEPENDENT,
            deterministic_milestones=candidate,
            milestone_event_fingerprint="a" * 64,
            milestone_opponent_dependency=OpponentDependencyClass.PUBLIC,
            milestone_certificate=True,
            root_outcome_class="unresolved",
        )
        estimate = EstimateTrace(
            candidate_id="candidate:a",
            paired_worlds=1,
            paired_weight_covered=1.0,
            paired_effective_sample_size=1.0,
            weighted_mean=0.0,
            lower_quantile=0.0,
            paired_delta_mean=0.0,
            uncertainty_lower_bound=0.0,
            paired_terminal_loss_rate=0.0,
            paired_baseline_terminal_loss_rate=0.0,
            paired_leaf_confidence=1.0,
            sample_mass=1.0,
            represented_mass=1.0,
            completed_mass=1.0,
            validated_mass=1.0,
            paired_validated_mass=1.0,
            agreement_mass=1.0,
            paired_chance_status=ChanceStatus.DETERMINISTIC,
            paired_chance_coverage=1.0,
            paired_dependency_class=OpponentDependencyClass.EXACT_LIST,
            paired_evidence_class=SearchEvidenceClass.EXACT_LIST_DEPENDENT,
            pairing_schedule_ids=("common:world",),
            paired_candidate_milestones=(candidate,),
            paired_baseline_milestones=(baseline,),
            paired_milestone_relations=(
                MilestoneDominance.FIRST_DOMINATES,
            ),
            paired_milestone_dependency_class=(
                OpponentDependencyClass.PUBLIC
            ),
            paired_milestone_certificate=True,
        )
        trace = replace(
            _trace(),
            sampled_world_summaries=(
                SampledWorldSummary(
                    world_id="world",
                    posterior_weight=1.0,
                    opponent_deck_fingerprint="deck",
                    zone_lengths=(),
                    evidence_fingerprint="evidence",
                    sampler_version="sampler",
                    evaluation_schedule_group="common",
                    sample_weight=1.0,
                    represented_mass=1.0,
                    validation_mass=1.0,
                ),
            ),
            random_event_summaries=(("world:candidate:a", 0),),
            leaf_evaluations=(leaf,),
            candidate_estimates=(estimate,),
            fingerprint="",
        )

        loaded = search_trace_from_json(trace.to_json())

        self.assertEqual(loaded, trace)
        self.assertEqual(
            loaded.leaf_evaluations[0].deterministic_milestones,
            candidate,
        )
        self.assertEqual(
            loaded.leaf_evaluations[0].milestone_event_fingerprint,
            "a" * 64,
        )
        self.assertEqual(
            loaded.candidate_estimates[0].paired_milestone_relations,
            (MilestoneDominance.FIRST_DOMINATES,),
        )

        unbound_leaf = replace(leaf, milestone_event_fingerprint=None)
        with self.assertRaisesRegex(ValueError, "evaluated event stream"):
            replace(
                trace,
                leaf_evaluations=(unbound_leaf,),
                fingerprint="",
            )

    def test_tamper_is_rejected(self) -> None:
        payload = json.loads(_trace().to_json())
        payload["chosen_candidate"] = "candidate:tampered"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            search_trace_from_json(
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
            )

    def test_serialized_empty_fingerprint_is_rejected(self) -> None:
        payload = json.loads(_trace().to_json())
        payload["continuation_status"] = "tampered"
        payload["fingerprint"] = ""

        with self.assertRaisesRegex(ValueError, "non-empty"):
            search_trace_from_json(
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
            )

    def test_fingerprint_excludes_observed_wall_clock(self) -> None:
        trace = _trace()
        retimed = replace(
            trace,
            elapsed_seconds=9.5,
            budget_usage=replace(
                trace.budget_usage,
                wall_time_seconds=9.25,
            ),
        )

        self.assertNotEqual(retimed.to_json(), trace.to_json())
        self.assertEqual(retimed.fingerprint, trace.fingerprint)

    def test_candidate_retention_and_selection_round_trip_losslessly(
        self,
    ) -> None:
        drop = CandidateDropTrace(
            candidate_id="candidate:b",
            selected_indices=(1,),
            reason="lower_rank_after_role_diverse_retention",
            role_tags=("end_turn",),
            unknown_semantics=False,
        )
        baseline_retention = CandidateRetentionTrace(
            input_count=2,
            retained_candidate_ids=("candidate:a",),
            protected_candidate_ids=("candidate:a",),
            covered_roles=("attack",),
            dropped=(drop,),
            requested_limit=1,
            effective_count=1,
        )
        engine_retention = CandidateRetentionTrace(
            input_count=2,
            retained_candidate_ids=("candidate:a",),
            protected_candidate_ids=("candidate:a",),
            covered_roles=("attack",),
            dropped=(drop,),
            requested_limit=1,
            effective_count=1,
        )
        selection = CandidateSelectionStageTrace(
            candidate_limit=1,
            input_candidate_ids=("candidate:a", "candidate:b"),
            protected_candidate_ids=("candidate:a",),
            mandatory_candidate_ids=("candidate:a",),
            role_representative_candidate_ids=(),
            ranked_fill_candidate_ids=(),
            selected_candidate_ids=("candidate:a",),
            dropped_candidate_ids=("candidate:b",),
            overflow=False,
            retention_report=engine_retention,
        )
        trace = replace(
            _trace(),
            baseline_candidate_retention=baseline_retention,
            candidate_selection=selection,
            fingerprint="",
        )

        loaded = search_trace_from_json(trace.to_json())

        self.assertEqual(loaded, trace)
        self.assertEqual(
            loaded.baseline_candidate_retention,
            baseline_retention,
        )
        self.assertEqual(loaded.candidate_selection, selection)
        self.assertEqual(
            loaded.candidate_selection.retention_report.dropped,
            (drop,),
        )

    def test_v6_trace_without_candidate_stage_remains_loadable(self) -> None:
        legacy = replace(
            _trace(),
            trace_version="search-trace.v6",
            baseline_candidate_retention=None,
            candidate_selection=None,
            fingerprint="",
        )

        loaded = search_trace_from_json(legacy.to_json())

        self.assertEqual(loaded, legacy)
        self.assertIsNone(loaded.baseline_candidate_retention)
        self.assertIsNone(loaded.candidate_selection)

    def test_v7_trace_remains_loadable_without_v8_evidence_fields(self) -> None:
        legacy = replace(
            _trace(),
            trace_version="search-trace.v7",
            fingerprint="",
        )

        loaded = search_trace_from_json(legacy.to_json())

        self.assertEqual(loaded, legacy)
        self.assertEqual(loaded.override_basis, OverrideBasis.NONE)
        self.assertEqual(
            loaded.override_evidence_class,
            SearchEvidenceClass.UNRESOLVED,
        )

    def test_v8_trace_remains_loadable_without_v9_milestones(self) -> None:
        legacy = replace(
            _trace(),
            trace_version="search-trace.v8",
            fingerprint="",
        )

        loaded = search_trace_from_json(legacy.to_json())

        self.assertEqual(loaded, legacy)
        self.assertEqual(loaded.trace_version, "search-trace.v8")

    def test_v7_requires_candidate_evidence_and_v6_forbids_it(self) -> None:
        with self.assertRaisesRegex(ValueError, r"v7\+ search traces require"):
            replace(
                _trace(),
                candidate_selection=None,
                fingerprint="",
            )
        with self.assertRaisesRegex(ValueError, "legacy search traces cannot"):
            replace(
                _trace(),
                trace_version="search-trace.v6",
                fingerprint="",
            )

    def test_candidate_selection_tiers_are_an_exact_disjoint_partition(
        self,
    ) -> None:
        selection = _trace().candidate_selection
        assert selection is not None
        with self.assertRaisesRegex(ValueError, "tiers must be disjoint"):
            replace(
                selection,
                role_representative_candidate_ids=("candidate:a",),
            )
        with self.assertRaisesRegex(ValueError, "limit disagrees"):
            replace(
                selection,
                retention_report=replace(
                    selection.retention_report,
                    requested_limit=2,
                ),
            )

    def test_round_trip_preserves_explicit_mass_and_chance_semantics(
        self,
    ) -> None:
        estimate = EstimateTrace(
            candidate_id="candidate:a",
            paired_worlds=2,
            paired_weight_covered=0.3,
            paired_effective_sample_size=2.0,
            weighted_mean=0.4,
            lower_quantile=0.2,
            paired_delta_mean=0.1,
            uncertainty_lower_bound=0.05,
            paired_terminal_loss_rate=0.0,
            paired_baseline_terminal_loss_rate=0.0,
            paired_leaf_confidence=0.9,
            sample_mass=1.0,
            represented_mass=0.6,
            completed_mass=0.5,
            validated_mass=0.4,
            paired_validated_mass=0.3,
            agreement_mass=0.2,
            paired_chance_status=ChanceStatus.UNKNOWN,
            paired_chance_coverage=0.0,
            paired_dependency_class=OpponentDependencyClass.EXACT_LIST,
            paired_evidence_class=SearchEvidenceClass.UNRESOLVED,
            pairing_schedule_ids=("group:world-1", "group:world-2"),
        )
        worlds = (
            SampledWorldSummary(
                world_id="world-1",
                posterior_weight=0.5,
                sample_weight=0.5,
                represented_mass=0.2,
                validation_mass=0.1,
                opponent_deck_fingerprint="opponent",
                zone_lengths=(("hand", 5),),
                evidence_fingerprint="evidence",
                sampler_version="sampler.v1",
                evaluation_schedule_group="group",
            ),
            SampledWorldSummary(
                world_id="world-2",
                posterior_weight=0.5,
                sample_weight=0.5,
                represented_mass=0.2,
                validation_mass=0.1,
                opponent_deck_fingerprint="opponent",
                zone_lengths=(("hand", 5),),
                evidence_fingerprint="evidence",
                sampler_version="sampler.v1",
                evaluation_schedule_group="group",
            ),
        )
        trace = replace(
            _trace(),
            sampled_world_summaries=worlds,
            candidate_estimates=(estimate,),
            fingerprint="",
        )

        loaded = search_trace_from_json(trace.to_json())

        self.assertEqual(loaded, trace)
        loaded_estimate = loaded.candidate_estimates[0]
        self.assertEqual(loaded_estimate.sample_mass, 1.0)
        self.assertEqual(loaded_estimate.represented_mass, 0.6)
        self.assertEqual(loaded_estimate.completed_mass, 0.5)
        self.assertEqual(loaded_estimate.validated_mass, 0.4)
        self.assertEqual(loaded_estimate.paired_validated_mass, 0.3)
        self.assertEqual(loaded_estimate.agreement_mass, 0.2)
        self.assertEqual(
            loaded_estimate.paired_chance_status,
            ChanceStatus.UNKNOWN,
        )
        self.assertEqual(
            loaded.sampled_world_summaries[0].represented_mass,
            0.2,
        )
        self.assertEqual(
            loaded.sampled_world_summaries[0].validation_mass,
            0.1,
        )

    def test_legacy_paired_weight_is_a_validated_mass_alias(self) -> None:
        estimate = EstimateTrace(
            candidate_id="candidate:a",
            paired_worlds=1,
            paired_weight_covered=0.25,
            paired_effective_sample_size=1.0,
            weighted_mean=0.1,
            lower_quantile=0.1,
            paired_delta_mean=0.0,
            uncertainty_lower_bound=0.0,
            paired_terminal_loss_rate=0.0,
            paired_baseline_terminal_loss_rate=0.0,
            paired_leaf_confidence=1.0,
        )

        self.assertEqual(estimate.paired_validated_mass, 0.25)
        self.assertEqual(estimate.paired_chance_status, ChanceStatus.UNKNOWN)
        self.assertEqual(estimate.paired_chance_coverage, 0.0)

    def test_legacy_world_weight_does_not_certify_coverage(self) -> None:
        world = SampledWorldSummary(
            world_id="legacy-world",
            posterior_weight=1.0,
            opponent_deck_fingerprint="opponent",
            zone_lengths=(("hand", 5),),
            evidence_fingerprint="evidence",
            sampler_version="legacy-sampler",
            evaluation_schedule_group="group",
        )

        self.assertEqual(world.sample_weight, 1.0)
        self.assertEqual(world.represented_mass, 0.0)
        self.assertEqual(world.validation_mass, 0.0)

    def test_v8_round_trip_preserves_typed_evidence_and_dispositions(
        self,
    ) -> None:
        leaf = LeafTrace(
            world_id="world",
            candidate_id="candidate:a",
            utility=0.5,
            confidence=0.9,
            terminal_result=None,
            evaluator_version="evaluator",
            sample_weight=1.0,
            represented_mass=0.4,
            validation_mass=0.2,
            chance_status=ChanceStatus.UNKNOWN,
            chance_coverage=0.75,
            chance_method=ChanceEvidenceMethod.BOUNDED_SAMPLED,
            chance_sample_count=32,
            chance_uncertainty=0.08,
            opponent_dependency=OpponentDependencyClass.PROFILE,
            evidence_class=SearchEvidenceClass.INTRINSICALLY_STOCHASTIC,
        )
        reason = SearchReasonTrace(
            stage="aggregation",
            code="paired_evidence_passed_override_gate",
            disposition=SearchDisposition.OVERRIDE,
        )
        trace = replace(
            _trace(),
            leaf_evaluations=(leaf,),
            random_event_summaries=(("world:candidate:a", 1),),
            structured_reasons=(reason,),
            outcome=SearchOutcome.SEARCH_OVERRIDE,
            override_basis=OverrideBasis.PAIRED_UTILITY,
            override_evidence_class=(
                SearchEvidenceClass.EXACT_LIST_DEPENDENT
            ),
            fingerprint="",
        )

        loaded = search_trace_from_json(trace.to_json())

        self.assertEqual(loaded, trace)
        self.assertEqual(
            loaded.structured_reasons[0].disposition,
            SearchDisposition.OVERRIDE,
        )
        self.assertEqual(
            loaded.leaf_evaluations[0].chance_method,
            ChanceEvidenceMethod.BOUNDED_SAMPLED,
        )
        with self.assertRaises(ValueError):
            SearchReasonTrace(
                stage="aggregation",
                code="bad",
                disposition="free_form_typo",
            )

    def test_v8_rejects_forged_cross_field_evidence(self) -> None:
        with self.assertRaisesRegex(ValueError, "public leaf dependency"):
            LeafTrace(
                world_id="world",
                candidate_id="candidate:a",
                utility=0.0,
                confidence=1.0,
                terminal_result=None,
                evaluator_version="evaluator",
                chance_status=ChanceStatus.DETERMINISTIC,
                chance_coverage=1.0,
                opponent_dependency=OpponentDependencyClass.PUBLIC,
                evidence_class=SearchEvidenceClass.PUBLIC_DETERMINISTIC,
            )
        with self.assertRaisesRegex(ValueError, "analytic leaf chance"):
            LeafTrace(
                world_id="world",
                candidate_id="candidate:a",
                utility=0.0,
                confidence=1.0,
                terminal_result=None,
                evaluator_version="evaluator",
                chance_status=ChanceStatus.UNKNOWN,
                chance_coverage=0.5,
                chance_method=ChanceEvidenceMethod.ANALYTIC_EXACT,
            )
        with self.assertRaisesRegex(ValueError, "override basis"):
            replace(
                _trace(),
                outcome=SearchOutcome.SEARCH_OVERRIDE,
                override_basis=OverrideBasis.PAIRED_UTILITY,
                override_evidence_class=(
                    SearchEvidenceClass.PUBLIC_DETERMINISTIC
                ),
                fingerprint="",
            )

    def test_v8_revalidates_random_and_pairing_schedules(self) -> None:
        unknown_leaf = LeafTrace(
            world_id="world",
            candidate_id="candidate:a",
            utility=0.0,
            confidence=1.0,
            terminal_result=None,
            evaluator_version="evaluator",
        )
        with self.assertRaisesRegex(ValueError, "native chance"):
            replace(
                _trace(),
                leaf_evaluations=(unknown_leaf,),
                random_event_summaries=(("world:candidate:a", 1),),
                fingerprint="",
            )

        estimate = EstimateTrace(
            candidate_id="candidate:a",
            paired_worlds=1,
            paired_weight_covered=0.1,
            paired_effective_sample_size=1.0,
            weighted_mean=0.1,
            lower_quantile=0.1,
            paired_delta_mean=0.0,
            uncertainty_lower_bound=0.0,
            paired_terminal_loss_rate=0.0,
            paired_baseline_terminal_loss_rate=0.0,
            paired_leaf_confidence=1.0,
            paired_chance_status=ChanceStatus.DETERMINISTIC,
            paired_chance_coverage=1.0,
            paired_dependency_class=OpponentDependencyClass.EXACT_LIST,
            paired_evidence_class=(
                SearchEvidenceClass.EXACT_LIST_DEPENDENT
            ),
            pairing_schedule_ids=("forged:world",),
        )
        with self.assertRaisesRegex(ValueError, "sampled worlds"):
            replace(
                _trace(),
                candidate_estimates=(estimate,),
                fingerprint="",
            )

    def test_v10_candidate_chance_round_trip_and_legacy_v9(self) -> None:
        scope = hidden_draw_comparison_scope_id(
            strategic_state_fingerprint="strategic-state",
            belief_fingerprint="belief",
            plan_id="plan:urgent",
            requirement_ids=("requirement:card",),
            deadline="before_current_attack",
        )
        candidate = CandidateChanceTrace(
            candidate_id="candidate:a",
            disposition=SearchDisposition.RECORD,
            reason_codes=("chance_candidate_certificate_built",),
            comparison_scope_id=scope.value,
            plan_id="plan:urgent",
            requirement_ids=("requirement:card",),
            deadline="before_current_attack",
            draws=2,
            attack_continuity_probability=0.4,
            method="analytic_exact",
            stochastic_version=STOCHASTIC_MILESTONE_VERSION,
            strategic_state_fingerprint="strategic-state",
            belief_fingerprint="belief",
            population=10,
            total_combination_weight=45,
            achievement_state_count=2,
            original_rank=0,
            chance_rank=0,
        )
        chance = CandidateChanceAnalysisTrace(
            candidates=(candidate,),
            attempted_count=1,
            certificate_count=1,
            rejected_count=0,
            reason_codes=(
                "candidate_chance_diagnostics_only",
                "candidate_chance_has_no_native_leaf_authority",
                "candidate_chance_has_no_override_authority",
            ),
        )
        trace = replace(
            _trace(),
            candidate_chance_analysis=chance,
            fingerprint="",
        )

        self.assertEqual(search_trace_from_json(trace.to_json()), trace)

        legacy = replace(
            _trace(),
            trace_version="search-trace.v9",
            fingerprint="",
        )
        loaded = search_trace_from_json(legacy.to_json())
        self.assertEqual(loaded.trace_version, "search-trace.v9")
        self.assertIsNone(loaded.candidate_chance_analysis)

        v10 = replace(
            _trace(),
            trace_version="search-trace.v10",
            fingerprint="",
        )
        loaded_v10 = search_trace_from_json(v10.to_json())
        self.assertEqual(loaded_v10.trace_version, "search-trace.v10")
        self.assertEqual(
            loaded_v10.candidates[0].transition.unresolved_fields,
            ("transition_evidence",),
        )
        self.assertFalse(
            loaded_v10.candidates[0].transition.binding_authorities
        )

    def test_v10_candidate_chance_scope_and_state_are_bound_to_trace(
        self,
    ) -> None:
        common = dict(
            candidate_id="candidate:a",
            disposition=SearchDisposition.RECORD,
            reason_codes=("built",),
            plan_id="plan",
            requirement_ids=("requirement",),
            deadline="deadline",
            draws=1,
            attack_continuity_probability=0.2,
            method="analytic_exact",
            stochastic_version=STOCHASTIC_MILESTONE_VERSION,
            belief_fingerprint="belief",
            population=5,
            total_combination_weight=5,
            achievement_state_count=1,
        )
        valid_scope = hidden_draw_comparison_scope_id(
            strategic_state_fingerprint="strategic-state",
            belief_fingerprint="belief",
            plan_id="plan",
            requirement_ids=("requirement",),
            deadline="deadline",
        )
        valid = CandidateChanceTrace(
            **common,
            comparison_scope_id=valid_scope.value,
            strategic_state_fingerprint="strategic-state",
        )

        for forged, message in (
            (replace(valid, comparison_scope_id="forged"), "scope"),
            (
                replace(
                    valid,
                    strategic_state_fingerprint="other-strategic-state",
                ),
                "strategic state",
            ),
        ):
            with self.subTest(message=message), self.assertRaisesRegex(
                ValueError,
                message,
            ):
                replace(
                    _trace(),
                    candidate_chance_analysis=CandidateChanceAnalysisTrace(
                        candidates=(forged,),
                        attempted_count=1,
                        certificate_count=1,
                    ),
                    fingerprint="",
                )

    def test_v10_candidate_chance_rejects_forged_types_and_authority(self) -> None:
        base = dict(
            candidate_id="candidate:a",
            disposition=SearchDisposition.RECORD,
            reason_codes=("built",),
            comparison_scope_id="scope",
            plan_id="plan",
            requirement_ids=("requirement",),
            deadline="deadline",
            draws=1,
            attack_continuity_probability=0.5,
            method="analytic_exact",
            stochastic_version=STOCHASTIC_MILESTONE_VERSION,
            strategic_state_fingerprint="strategic-state",
            belief_fingerprint="belief",
            population=10,
            total_combination_weight=10,
            achievement_state_count=2,
        )
        for field, value in (
            ("candidate_id", 7),
            ("reason_codes", (7,)),
            ("comparison_scope_id", True),
            ("plan_id", 3),
            ("requirement_ids", (False,)),
            ("deadline", 4),
            ("stochastic_version", "forged-version"),
            ("attack_continuity_probability", 0.41),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                CandidateChanceTrace(**{**base, field: value})

        with self.assertRaisesRegex(ValueError, "diagnostics-only"):
            CandidateChanceAnalysisTrace(
                native_leaf_evidence_authority=0,  # type: ignore[arg-type]
            )
        with self.assertRaisesRegex(ValueError, "diagnostics-only"):
            CandidateChanceAnalysisTrace(override_authority=True)

        first = CandidateChanceTrace(
            **base,
            original_rank=0,
            chance_rank=1,
        )
        second = CandidateChanceTrace(
            **{
                **base,
                "candidate_id": "candidate:b",
                "original_rank": 1,
                "chance_rank": 0,
            }
        )
        with self.assertRaisesRegex(ValueError, "diagnostics-only"):
            CandidateChanceAnalysisTrace(
                candidates=(first, second),
                attempted_count=2,
                certificate_count=2,
                rejected_count=0,
                reordered_candidate_count=2,
            )

    def test_v10_json_loader_does_not_coerce_forged_chance_types(self) -> None:
        candidate = CandidateChanceTrace(
            candidate_id="candidate:a",
            disposition=SearchDisposition.NOT_EVALUATED,
            reason_codes=("proof_gap",),
            original_rank=0,
            chance_rank=0,
        )
        trace = replace(
            _trace(),
            candidate_chance_analysis=CandidateChanceAnalysisTrace(
                candidates=(candidate,),
                attempted_count=1,
                rejected_count=1,
            ),
            fingerprint="",
        )
        payload = trace.to_payload()
        payload["candidate_chance_analysis"]["candidates"][0][
            "candidate_id"
        ] = 7
        with self.assertRaises(ValueError):
            search_trace_from_json(json.dumps(payload))

        payload = trace.to_payload()
        payload["candidate_chance_analysis"][
            "native_leaf_evidence_authority"
        ] = 0
        with self.assertRaises(ValueError):
            search_trace_from_json(json.dumps(payload))

        recorded_scope = hidden_draw_comparison_scope_id(
            strategic_state_fingerprint="strategic-state",
            belief_fingerprint="belief",
            plan_id="plan",
            requirement_ids=("requirement",),
            deadline="deadline",
        )
        recorded = CandidateChanceTrace(
            candidate_id="candidate:a",
            disposition=SearchDisposition.RECORD,
            reason_codes=("built",),
            comparison_scope_id=recorded_scope.value,
            plan_id="plan",
            requirement_ids=("requirement",),
            deadline="deadline",
            draws=1,
            attack_continuity_probability=0.5,
            method="analytic_exact",
            stochastic_version=STOCHASTIC_MILESTONE_VERSION,
            strategic_state_fingerprint="strategic-state",
            belief_fingerprint="belief",
            population=10,
            total_combination_weight=10,
            achievement_state_count=2,
            original_rank=0,
            chance_rank=0,
        )
        trace = replace(
            _trace(),
            candidate_chance_analysis=CandidateChanceAnalysisTrace(
                candidates=(recorded,),
                attempted_count=1,
                certificate_count=1,
            ),
            fingerprint="",
        )
        payload = trace.to_payload()
        payload["candidate_chance_analysis"]["candidates"][0][
            "attack_continuity_probability"
        ] = 0.41
        with self.assertRaisesRegex(ValueError, "exact outcome weight"):
            search_trace_from_json(json.dumps(payload))


if __name__ == "__main__":
    unittest.main()
