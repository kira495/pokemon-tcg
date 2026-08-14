from __future__ import annotations

import unittest
from dataclasses import replace
from functools import lru_cache

from pokemon_tcg_ai.heuristics.candidates import prompt_fingerprint
from pokemon_tcg_ai.heuristics.baseline import HEURISTIC_BASELINE_VERSION
from pokemon_tcg_ai.heuristics.deck_profile import (
    recompute_deck_profile_fingerprint,
)
from pokemon_tcg_ai.heuristics.evaluator import EVALUATOR_VERSION
from pokemon_tcg_ai.heuristics.knowledge import (
    RESOURCE_LEDGER_VERSION,
    KnownCardLocation,
)
from pokemon_tcg_ai.heuristics.oracles import ORACLE_VERSION
from pokemon_tcg_ai.heuristics.plans import PLANNER_VERSION
from pokemon_tcg_ai.heuristics.roles import MECHANIC_ONTOLOGY_VERSION
from pokemon_tcg_ai.heuristics.strategic_state import (
    STRATEGIC_STATE_VERSION,
    StrategicUncertainty,
    build_strategic_state,
)
from pokemon_tcg_ai.learning import (
    SparseFeatures,
    TraceDatasetError,
    encode_search_candidate,
    merge_trace_shards,
    search_trace_to_shard,
    validate_serving_context,
)
from pokemon_tcg_ai.models import CardReference, PlayerIndex, Zone
from pokemon_tcg_ai.search.aggregate import (
    ChanceStatus,
    OpponentDependencyClass,
    OverrideBasis,
    SearchEvidenceClass,
)
from pokemon_tcg_ai.search.posterior import BeliefSummary
from pokemon_tcg_ai.search.trace import (
    BudgetConfig,
    BudgetUsage,
    CandidateRetentionTrace,
    CandidateSelectionStageTrace,
    CandidateTrace,
    EstimateTrace,
    LeafTrace,
    SampledWorldSummary,
    SearchOutcome,
    SearchTrace,
)

from tests.learning.test_advisors import _baseline_inputs


def _authenticated_profile(profile):
    return replace(
        profile,
        profile_fingerprint=recompute_deck_profile_fingerprint(profile),
    )


@lru_cache(maxsize=1)
def _strategic_state():
    _, definitions, parsed, profile = _baseline_inputs()
    profile = _authenticated_profile(profile)
    return build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )


@lru_cache(maxsize=1)
def _strategic_state_with_learning_context():
    _, definitions, parsed, profile = _baseline_inputs()
    profile = _authenticated_profile(profile)
    return build_strategic_state(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        opponent_deck_profile=profile,
        belief_summary=BeliefSummary(
            evidence_fingerprint="private-evidence",
            prior_version="opponent-prior.v1",
            hypothesis_count=5,
            effective_hypothesis_count=2.5,
            unknown_component_weight=0.2,
            confidence=0.625,
            diagnostics=("unsupported_public_event",),
        ),
    )


def _trace(
    *,
    complete_estimates: bool = True,
    state=None,
) -> SearchTrace:
    strategic_state = state or _strategic_state()
    candidates = (
        CandidateTrace(
            candidate_id="attack",
            selected_indices=(0,),
            role_tags=("option:attack", "option_class:attack"),
            heuristic_score=0.5,
            heuristic_confidence=1.0,
            unknown_semantics=False,
            reason_codes=("ready",),
            joint_plan_graph_fingerprint=(
                strategic_state.plan_graph.fingerprint
            ),
        ),
        CandidateTrace(
            candidate_id="end",
            selected_indices=(),
            role_tags=("option:end", "option_class:end"),
            heuristic_score=-0.1,
            heuristic_confidence=0.9,
            unknown_semantics=False,
            reason_codes=("fallback",),
            joint_plan_graph_fingerprint=(
                strategic_state.plan_graph.fingerprint
            ),
        ),
    )
    estimates = (
        EstimateTrace(
            candidate_id="attack",
            paired_worlds=2,
            paired_weight_covered=1.0,
            paired_effective_sample_size=2.0,
            weighted_mean=0.8,
            lower_quantile=0.6,
            paired_delta_mean=0.7,
            uncertainty_lower_bound=0.5,
            paired_terminal_loss_rate=0.0,
            paired_baseline_terminal_loss_rate=0.0,
            paired_leaf_confidence=1.0,
            paired_chance_status=ChanceStatus.DETERMINISTIC,
            paired_chance_coverage=1.0,
            paired_dependency_class=OpponentDependencyClass.EXACT_LIST,
            paired_evidence_class=(
                SearchEvidenceClass.EXACT_LIST_DEPENDENT
            ),
            pairing_schedule_ids=("common:world-1", "common:world-2"),
        ),
        EstimateTrace(
            candidate_id="end",
            paired_worlds=2,
            paired_weight_covered=1.0,
            paired_effective_sample_size=2.0,
            weighted_mean=-0.2,
            lower_quantile=-0.3,
            paired_delta_mean=0.0,
            uncertainty_lower_bound=-0.4,
            paired_terminal_loss_rate=0.0,
            paired_baseline_terminal_loss_rate=0.0,
            paired_leaf_confidence=0.8,
            paired_chance_status=ChanceStatus.DETERMINISTIC,
            paired_chance_coverage=1.0,
            paired_dependency_class=OpponentDependencyClass.EXACT_LIST,
            paired_evidence_class=(
                SearchEvidenceClass.EXACT_LIST_DEPENDENT
            ),
            pairing_schedule_ids=("common:world-1", "common:world-2"),
        ),
    )
    if not complete_estimates:
        estimates = estimates[:1]
    leaves = (
        LeafTrace(
            world_id="world-1",
            candidate_id="attack",
            utility=0.8,
            confidence=1.0,
            terminal_result=None,
            evaluator_version=EVALUATOR_VERSION,
            chance_status=ChanceStatus.DETERMINISTIC,
            chance_coverage=1.0,
            opponent_dependency=OpponentDependencyClass.EXACT_LIST,
            evidence_class=SearchEvidenceClass.EXACT_LIST_DEPENDENT,
        ),
        LeafTrace(
            world_id="world-1",
            candidate_id="end",
            utility=-0.2,
            confidence=0.8,
            terminal_result=None,
            evaluator_version=EVALUATOR_VERSION,
            chance_status=ChanceStatus.DETERMINISTIC,
            chance_coverage=1.0,
            opponent_dependency=OpponentDependencyClass.EXACT_LIST,
            evidence_class=SearchEvidenceClass.EXACT_LIST_DEPENDENT,
        ),
        LeafTrace(
            world_id="world-2",
            candidate_id="attack",
            utility=0.8,
            confidence=1.0,
            terminal_result=None,
            evaluator_version=EVALUATOR_VERSION,
            chance_status=ChanceStatus.DETERMINISTIC,
            chance_coverage=1.0,
            opponent_dependency=OpponentDependencyClass.EXACT_LIST,
            evidence_class=SearchEvidenceClass.EXACT_LIST_DEPENDENT,
        ),
        LeafTrace(
            world_id="world-2",
            candidate_id="end",
            utility=-0.2,
            confidence=0.8,
            terminal_result=None,
            evaluator_version=EVALUATOR_VERSION,
            chance_status=ChanceStatus.DETERMINISTIC,
            chance_coverage=1.0,
            opponent_dependency=OpponentDependencyClass.EXACT_LIST,
            evidence_class=SearchEvidenceClass.EXACT_LIST_DEPENDENT,
        ),
    )
    retention = CandidateRetentionTrace(
        input_count=2,
        retained_candidate_ids=("attack", "end"),
        protected_candidate_ids=("attack", "end"),
        covered_roles=("attack", "end_turn"),
        dropped=(),
        requested_limit=2,
        effective_count=2,
    )
    selection = CandidateSelectionStageTrace(
        candidate_limit=2,
        input_candidate_ids=("attack", "end"),
        protected_candidate_ids=("attack", "end"),
        mandatory_candidate_ids=("attack", "end"),
        role_representative_candidate_ids=(),
        ranked_fill_candidate_ids=(),
        selected_candidate_ids=("attack", "end"),
        dropped_candidate_ids=(),
        overflow=False,
        retention_report=retention,
    )
    return SearchTrace(
        root_observation_fingerprint=prompt_fingerprint(
            strategic_state.observation
        ),
        strategic_state_fingerprint=strategic_state.fingerprint,
        representation_fingerprints=(("protocol", "p1"),),
        deck_profile_fingerprint=(
            strategic_state.controlled_deck_profile.profile_fingerprint
        ),
        public_knowledge_fingerprint=(
            strategic_state.public_knowledge.update_fingerprint
        ),
        evaluator_and_ontology_versions=(
            ("evaluator", EVALUATOR_VERSION),
            ("ontology", MECHANIC_ONTOLOGY_VERSION),
            ("oracle", ORACLE_VERSION),
            ("plans", PLANNER_VERSION),
            ("strategic_state", STRATEGIC_STATE_VERSION),
            ("resource_ledger", RESOURCE_LEDGER_VERSION),
            ("baseline", HEURISTIC_BASELINE_VERSION),
        ),
        budget_config=BudgetConfig(
            wall_time_seconds=0.1,
            native_step_limit=10,
            world_limit=2,
            candidate_limit=2,
            prompt_depth_limit=4,
        ),
        aggregation_config=(("version", "aggregate.v1"),),
        override_gate_config=(("margin", 0.02),),
        confidence_policy_version="confidence.v1",
        evaluation_schedule=("world-major",),
        heuristic_baseline="attack",
        emergency_legal_fallback="end",
        incoming_resolution_intent=None,
        candidates=candidates,
        sampled_world_summaries=(
            SampledWorldSummary(
                world_id="world-1",
                posterior_weight=0.5,
                opponent_deck_fingerprint="opponent-deck",
                zone_lengths=(("hand", 7),),
                evidence_fingerprint="evidence",
                sampler_version="sampler.v1",
                evaluation_schedule_group="common",
            ),
            SampledWorldSummary(
                world_id="world-2",
                posterior_weight=0.5,
                opponent_deck_fingerprint="opponent-deck",
                zone_lengths=(("hand", 7),),
                evidence_fingerprint="evidence",
                sampler_version="sampler.v1",
                evaluation_schedule_group="common",
            ),
        ),
        native_failures=(),
        random_event_summaries=(
            ("world-1:attack", 0),
            ("world-1:end", 0),
            ("world-2:attack", 0),
            ("world-2:end", 0),
        ),
        leaf_evaluations=leaves,
        candidate_estimates=estimates,
        chosen_candidate="attack",
        outgoing_resolution_intent=None,
        continuation_status=None,
        override_reason=("search",),
        fallback_reason=(),
        outcome=SearchOutcome.SEARCH_OVERRIDE,
        budget_usage=BudgetUsage(
            wall_time_seconds=0.05,
            native_steps=4,
            worlds_started=2,
            worlds_completed=2,
            candidates_started=4,
            candidates_completed=4,
            peak_live_nodes=2,
            prompt_depth=1,
            resolution_segments=2,
            strategic_boundaries=2,
        ),
        elapsed_seconds=0.05,
        baseline_candidate_retention=retention,
        candidate_selection=selection,
        override_basis=OverrideBasis.PAIRED_UTILITY,
        override_evidence_class=SearchEvidenceClass.EXACT_LIST_DEPENDENT,
    )


def _dataset(trace: SearchTrace, *, group_id: str = "match-1"):
    return search_trace_to_shard(
        trace,
        group_id=group_id,
        strategic_state=_strategic_state(),
    ).dataset


def _serving_context(state=None) -> SparseFeatures:
    strategic_state = state or _strategic_state()
    return search_trace_to_shard(
        _trace(state=strategic_state),
        group_id="serving-context-test",
        strategic_state=strategic_state,
    ).dataset.policy_examples[0].context


def _mutate_context(
    context: SparseFeatures,
    *,
    updates: dict[str, float] | None = None,
    remove_values: tuple[str, ...] = (),
    add_missing: tuple[str, ...] = (),
    remove_missing: tuple[str, ...] = (),
) -> SparseFeatures:
    values = dict(context.values)
    values.update(updates or {})
    for name in remove_values:
        values.pop(name, None)
    missing = set(context.missing)
    missing.update(add_missing)
    missing.difference_update(remove_missing)
    return SparseFeatures.from_mapping(
        values,
        missing=tuple(missing),
        schema_version=context.schema_version,
    )


class TraceDatasetBridgeTest(unittest.TestCase):
    def test_trace_yields_policy_targets_with_exact_serving_context(self) -> None:
        trace = _trace()

        dataset = _dataset(trace)

        self.assertEqual(len(dataset.policy_examples), 1)
        self.assertEqual(dataset.value_examples, ())
        targets = dataset.policy_examples[0].target_mapping()
        self.assertGreater(targets["attack"], targets["end"])
        self.assertTrue(
            all(
                example.trace_fingerprint == trace.fingerprint
                for example in (
                    *dataset.policy_examples,
                    *dataset.value_examples,
                )
            )
        )
        attack = next(
            candidate
            for candidate in dataset.policy_examples[0].candidates
            if candidate.candidate_id == "attack"
        )
        names = {name for name, _ in attack.features.values}
        context_names = {
            name
            for name, _ in dataset.policy_examples[0].context.values
        }
        self.assertIn("state.prompt_context.0", context_names)
        self.assertNotIn("candidate.generation_confidence", names)
        self.assertNotIn("candidate.obligations_completed", names)
        self.assertEqual(
            attack,
            encode_search_candidate(
                "attack",
                heuristic_score=0.5,
                heuristic_confidence=1.0,
                selection_count=1,
                unknown_semantics=False,
                roles=("option:attack", "option_class:attack"),
                context=dataset.policy_examples[0].context,
            ),
        )

    def test_opponent_profile_missing_masks_are_exact_and_known_core_is_observed(
        self,
    ) -> None:
        unavailable = _serving_context()
        injected_dynamic_mask = _mutate_context(
            unavailable,
            add_missing=(
                "opponent_belief.deck.category.future",
            ),
        )
        with self.assertRaisesRegex(
            TraceDatasetError,
            "exactly the frozen fixed masks",
        ):
            validate_serving_context(injected_dynamic_mask)

        known = _serving_context(
            _strategic_state_with_learning_context()
        )
        marked_dynamic_missing = _mutate_context(
            known,
            add_missing=(
                "opponent_belief.deck.category.future",
            ),
        )
        with self.assertRaisesRegex(
            TraceDatasetError,
            "cannot mark opponent-deck features missing",
        ):
            validate_serving_context(marked_dynamic_missing)

        absent_core_value = _mutate_context(
            known,
            remove_values=(
                "opponent_belief.deck.cards.total",
            ),
        )
        with self.assertRaisesRegex(
            TraceDatasetError,
            "missing observed core features",
        ):
            validate_serving_context(absent_core_value)

        core_marked_missing = _mutate_context(
            known,
            remove_values=(
                "opponent_belief.deck.cards.unique",
            ),
            add_missing=(
                "opponent_belief.deck.cards.unique",
            ),
        )
        with self.assertRaisesRegex(
            TraceDatasetError,
            "cannot mark opponent-deck features missing",
        ):
            validate_serving_context(core_marked_missing)

    def test_serving_context_numeric_domains_are_frozen(self) -> None:
        base = _serving_context()
        known = _serving_context(
            _strategic_state_with_learning_context()
        )
        cases = (
            (
                known,
                "opponent_belief.summary.confidence",
                1.01,
                r"\[0, 1\]",
            ),
            (
                known,
                "opponent_belief.summary.unknown_component_weight",
                -0.01,
                r"\[0, 1\]",
            ),
            (
                known,
                "opponent_belief.summary.hypothesis_count",
                -1.0,
                "nonnegative",
            ),
            (
                known,
                "opponent_belief.summary.hypothesis_count",
                1.5,
                "discrete",
            ),
            (
                known,
                "opponent_belief.summary.diagnostic_count",
                1.5,
                "discrete",
            ),
            (
                known,
                "opponent_belief.summary.effective_hypothesis_count",
                -0.5,
                "nonnegative",
            ),
            (
                base,
                "public_history.contradiction_count",
                -1.0,
                "nonnegative",
            ),
            (
                base,
                "public_history.event_count",
                0.5,
                "discrete",
            ),
            (
                base,
                "deck.attacks.count",
                -1.0,
                "nonnegative",
            ),
            (
                base,
                "deck.cards.total",
                60.5,
                "discrete",
            ),
            (
                base,
                "state.turn_action_count",
                0.5,
                "discrete",
            ),
        )
        for context, name, value, message in cases:
            with self.subTest(name=name, value=value):
                forged = _mutate_context(
                    context,
                    updates={name: value},
                )
                with self.assertRaisesRegex(
                    TraceDatasetError,
                    message,
                ):
                    validate_serving_context(forged)

        excessive_effective_count = _mutate_context(
            known,
            updates={
                "opponent_belief.summary.effective_hypothesis_count": 5.5,
            },
        )
        with self.assertRaisesRegex(
            TraceDatasetError,
            "cannot exceed hypothesis count",
        ):
            validate_serving_context(excessive_effective_count)

        excessive_history_subtotals = _mutate_context(
            base,
            updates={
                "public_history.known_location_count": 1.0,
                "public_history.own_known_location_count": 1.0,
                "public_history.opponent_known_location_count": 1.0,
            },
        )
        with self.assertRaisesRegex(
            TraceDatasetError,
            "subtotals cannot exceed",
        ):
            validate_serving_context(excessive_history_subtotals)

    def test_serving_context_markers_and_uncertainty_labels_are_frozen(
        self,
    ) -> None:
        known = _serving_context(
            _strategic_state_with_learning_context()
        )
        invalid_availability_marker = _mutate_context(
            known,
            updates={"opponent_belief.profile": 2.0},
        )
        with self.assertRaisesRegex(TraceDatasetError, "must equal one"):
            validate_serving_context(invalid_availability_marker)

        base = _serving_context()
        prompt_marker = next(
            name
            for name, _ in base.values
            if name.startswith("state.prompt_context.")
        )
        invalid_categorical_marker = _mutate_context(
            base,
            updates={prompt_marker: 2.0},
        )
        with self.assertRaisesRegex(TraceDatasetError, "must equal one"):
            validate_serving_context(invalid_categorical_marker)

        forged_uncertainty = _mutate_context(
            base,
            updates={
                "state.uncertainty_codes.arbitrary_injected_label": 1.0,
            },
            remove_missing=("state.uncertainty_codes",),
        )
        with self.assertRaisesRegex(
            TraceDatasetError,
            "outside the serving schema",
        ):
            validate_serving_context(forged_uncertainty)

        parser_uncertainty = _mutate_context(
            base,
            updates={
                "state.uncertainty_codes."
                "snapshot_missing_required_field": 1.0,
            },
            remove_missing=("state.uncertainty_codes",),
        )
        validate_serving_context(parser_uncertainty)

    def test_context_is_recomputed_from_authenticated_strategic_state(
        self,
    ) -> None:
        state = _strategic_state()
        trace = _trace()
        wrong_trace = replace(
            trace,
            root_observation_fingerprint="different-observation",
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "does not authenticate"
        ):
            search_trace_to_shard(
                wrong_trace,
                group_id="match-1",
                strategic_state=state,
            )
        forged_state = replace(
            state,
            fingerprint="f" * 64,
        )
        forged_trace = replace(
            trace,
            strategic_state_fingerprint=forged_state.fingerprint,
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "does not authenticate"
        ):
            search_trace_to_shard(
                forged_trace,
                group_id="match-1",
                strategic_state=forged_state,
            )
        forged_context_state = replace(
            state,
            uncertainty=(
                *state.uncertainty,
                StrategicUncertainty(
                    code="forged_context",
                    detail="not part of the traced state",
                    confidence=1.0,
                ),
            ),
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "does not authenticate"
        ):
            search_trace_to_shard(
                trace,
                group_id="match-1",
                strategic_state=forged_context_state,
            )

    def test_player_one_rooted_state_authenticates_through_recompute(
        self,
    ) -> None:
        """The fingerprint recompute maps ledgers root-relatively.

        resource_ledgers slots are observer-indexed, so the recompute
        must pass resource_ledgers[root] as the root ledger and the
        other slot as the opponent ledger; hardcoded [0]/[1] indices
        would reject every PLAYER_1-rooted trace (the engine
        continuation path and seat-1 self-play produce such roots).
        """

        _, definitions, parsed, profile = _baseline_inputs()
        profile = _authenticated_profile(profile)
        state = build_strategic_state(
            parsed,
            definitions=definitions,
            controlled_deck_profile=profile,
            root_player=PlayerIndex.PLAYER_1,
            # The observation's decision player is PLAYER_0, so the
            # non-root decision actor needs its own profile, exactly as
            # the engine continuation path supplies one.
            actor_deck_profile=profile,
        )
        self.assertEqual(state.root_player, PlayerIndex.PLAYER_1)
        shard = search_trace_to_shard(
            _trace(state=state),
            group_id="p1-root-authentication",
            strategic_state=state,
        )
        self.assertTrue(shard.dataset.policy_examples)

    def test_all_encoded_belief_summary_fields_are_authenticated(
        self,
    ) -> None:
        state = _strategic_state_with_learning_context()
        trace = _trace(state=state)
        replacements = (
            {"confidence": 0.75},
            {"hypothesis_count": 6},
            {"effective_hypothesis_count": 3.0},
            {"unknown_component_weight": 0.3},
            {
                "diagnostics": (
                    "unsupported_public_event",
                    "another_diagnostic",
                )
            },
        )

        for changes in replacements:
            with self.subTest(changes=changes):
                forged_state = replace(
                    state,
                    belief_summary=replace(
                        state.belief_summary,
                        **changes,
                    ),
                )
                with self.assertRaisesRegex(
                    TraceDatasetError,
                    "does not authenticate",
                ):
                    search_trace_to_shard(
                        trace,
                        group_id="match-1",
                        strategic_state=forged_state,
                    )

    def test_opponent_profile_structure_must_match_its_fingerprint(
        self,
    ) -> None:
        state = _strategic_state_with_learning_context()
        trace = _trace(state=state)
        profile = state.opponent_deck_profile
        self.assertIsNotNone(profile)
        assert profile is not None
        card_counts = dict(profile.card_counts)
        card_id = next(iter(card_counts))
        card_counts[card_id] += 1
        forged_state = replace(
            state,
            opponent_deck_profile=replace(
                profile,
                card_counts=card_counts,
            ),
        )

        with self.assertRaisesRegex(
            TraceDatasetError,
            "opponent deck profile does not authenticate",
        ):
            search_trace_to_shard(
                trace,
                group_id="match-1",
                strategic_state=forged_state,
            )

    def test_public_history_structure_must_match_its_fingerprint(
        self,
    ) -> None:
        state = _strategic_state_with_learning_context()
        trace = _trace(state=state)
        forged_knowledge = replace(
            state.public_knowledge,
            known_search_results=(
                *state.public_knowledge.known_search_results,
                KnownCardLocation(
                    reference=CardReference(card_id=300, serial=999),
                    owner=PlayerIndex.PLAYER_1,
                    zone=Zone.DECK,
                    shuffle_epoch=0,
                    evidence_code="forged_search_result",
                ),
            ),
        )
        forged_state = replace(
            state,
            public_knowledge=forged_knowledge,
        )

        with self.assertRaisesRegex(
            TraceDatasetError,
            "public knowledge does not authenticate",
        ):
            search_trace_to_shard(
                trace,
                group_id="match-1",
                strategic_state=forged_state,
            )

    def test_incomplete_estimates_and_partial_leaf_bindings_are_rejected(
        self,
    ) -> None:
        with self.assertRaisesRegex(
            TraceDatasetError, "exactly cover all candidates"
        ):
            _dataset(_trace(complete_estimates=False))

    def test_timeout_low_coverage_and_target_features_are_rejected(
        self,
    ) -> None:
        timed_out = replace(
            _trace(),
            outcome=SearchOutcome.SEARCH_TIMEOUT,
            override_basis=OverrideBasis.NONE,
            override_evidence_class=SearchEvidenceClass.UNRESOLVED,
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "not distillation-safe"
        ):
            _dataset(timed_out)

        low_coverage = replace(
            _trace(),
            candidate_estimates=tuple(
                replace(
                    estimate,
                    paired_worlds=1,
                    paired_weight_covered=0.0,
                    paired_effective_sample_size=0.0,
                    pairing_schedule_ids=("common:world-1",),
                )
                for estimate in _trace().candidate_estimates
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "too few paired worlds"
        ):
            _dataset(low_coverage)

        leaked_role = replace(
            _trace(),
            candidates=(
                replace(
                    _trace().candidates[0],
                    role_tags=("card:charizard",),
                ),
                _trace().candidates[1],
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "outside the frozen semantic vocabulary"
        ):
            _dataset(leaked_role)

    def test_numeric_domains_and_direct_version_tuple_are_enforced(
        self,
    ) -> None:
        base = _trace()
        out_of_range_candidate = replace(
            base,
            candidates=(
                replace(
                    base.candidates[0],
                    heuristic_confidence=999.0,
                ),
                base.candidates[1],
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(TraceDatasetError, "serving domains"):
            _dataset(out_of_range_candidate)

        out_of_range_leaf = replace(
            base,
            leaf_evaluations=tuple(
                replace(leaf, utility=100.0)
                if leaf.candidate_id == "attack"
                else leaf
                for leaf in base.leaf_evaluations
            ),
            candidate_estimates=tuple(
                replace(estimate, weighted_mean=100.0)
                if estimate.candidate_id == "attack"
                else estimate
                for estimate in base.candidate_estimates
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(TraceDatasetError, "in-domain leaf"):
            _dataset(out_of_range_leaf)

        mismatched_evaluator = replace(
            base,
            leaf_evaluations=(
                replace(
                    base.leaf_evaluations[0],
                    evaluator_version="different-evaluator",
                ),
                *base.leaf_evaluations[1:],
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "committed evaluator"
        ):
            _dataset(mismatched_evaluator)

        invalid_terminal_label = replace(
            base,
            leaf_evaluations=(
                replace(
                    base.leaf_evaluations[0],
                    terminal_result="defeat",
                ),
                *base.leaf_evaluations[1:],
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "win/draw/loss"
        ):
            _dataset(invalid_terminal_label)

        erased_terminal_label = replace(
            base,
            leaf_evaluations=(
                replace(
                    base.leaf_evaluations[0],
                    utility=-1.0,
                    terminal_result=None,
                ),
                *base.leaf_evaluations[1:],
            ),
            candidate_estimates=(
                replace(
                    base.candidate_estimates[0],
                    weighted_mean=-0.1,
                ),
                base.candidate_estimates[1],
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "win/draw/loss"
        ):
            _dataset(erased_terminal_label)

        invalid_safety_rate = replace(
            base,
            candidate_estimates=(
                replace(
                    base.candidate_estimates[0],
                    paired_terminal_loss_rate=1.5,
                ),
                base.candidate_estimates[1],
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(TraceDatasetError, r"\[0, 1\]"):
            _dataset(invalid_safety_rate)

        forged_safety_rate = replace(
            base,
            candidate_estimates=(
                replace(
                    base.candidate_estimates[0],
                    paired_terminal_loss_rate=0.5,
                ),
                base.candidate_estimates[1],
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "differs from sampled-world leaf evidence"
        ):
            _dataset(forged_safety_rate)

        incomplete_versions = replace(
            base,
            evaluator_and_ontology_versions=(
                ("evaluator", EVALUATOR_VERSION),
                ("ontology", MECHANIC_ONTOLOGY_VERSION),
            ),
            fingerprint="",
        )
        with self.assertRaisesRegex(
            TraceDatasetError, "complete evaluator stack"
        ):
            _dataset(incomplete_versions)

    def test_shard_merge_rejects_incompatible_evaluator_versions(
        self,
    ) -> None:
        first = search_trace_to_shard(
            _trace(),
            group_id="match-1",
            strategic_state=_strategic_state(),
        )
        changed_trace = replace(
            _trace(),
            evaluator_and_ontology_versions=tuple(
                (key, "different") if key == "evaluator" else (key, value)
                for key, value in _trace().evaluator_and_ontology_versions
            ),
            leaf_evaluations=tuple(
                replace(leaf, evaluator_version="different")
                for leaf in _trace().leaf_evaluations
            ),
            fingerprint="",
        )
        changed = search_trace_to_shard(
            changed_trace,
            group_id="match-2",
            strategic_state=_strategic_state(),
        )

        with self.assertRaisesRegex(
            TraceDatasetError, "incompatible"
        ):
            merge_trace_shards((first, changed))


if __name__ == "__main__":
    unittest.main()
