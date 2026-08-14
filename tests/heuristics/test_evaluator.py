from __future__ import annotations

import unittest
from dataclasses import replace
from types import SimpleNamespace

from pokemon_tcg_ai.heuristics.evaluator import (
    EVALUATOR_SYMMETRY_TOLERANCE,
    GoalRelation,
    HardClassification,
    HeuristicAssessment,
    LineOutcomeAvailability,
    LineOutcomeClass,
    PolicyDecisionLevel,
    RiskPosture,
    RiskPostureDecision,
    WithinClassEvaluation,
    assessment_preference_key,
    classify_goal_transition,
    classify_line_outcome,
    decide_risk_posture,
    evaluate_leaf,
    explain_assessment_preference,
    line_preference_key,
)
from pokemon_tcg_ai.heuristics.knowledge import CardSetQuery
from pokemon_tcg_ai.heuristics.oracles import OracleResult, OracleStatus
from pokemon_tcg_ai.heuristics.plans import (
    Consumption,
    GoalProofAuthority,
    Plan,
    PlanKind,
    PlanStatus,
    ReachabilityStatus,
    Requirement,
    RequirementReachability,
    SemanticDeadline,
    create_goal_certificate,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.models import PlayerIndex, Zone

import tests.heuristics.test_strategic_phase2 as phase2


class TransparentEvaluatorTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        phase2.StrategicPhaseTwoTest.setUpClass()
        cls.card_index = phase2.StrategicPhaseTwoTest.card_index
        cls.link_index = phase2.StrategicPhaseTwoTest.link_index
        cls.profile = phase2.StrategicPhaseTwoTest.profile

    def _parse(self, raw: dict):
        from pokemon_tcg_ai.observation import parse_observation

        return parse_observation(raw, definition_index=self.link_index)

    def test_opposite_root_seats_negate_within_documented_tolerance(
        self,
    ) -> None:
        """Doc contract: seat-swapped evaluation negates the utility.

        The state is fully known with identical deck knowledge supplied for
        both seats, so every difference feature must be antisymmetric and
        the two heuristic utilities must negate within the documented
        tolerance, with identical per-feature masks.
        """
        parsed = self._parse(phase2._raw_observation())
        leaves = {}
        for root in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1):
            state = build_strategic_state(
                parsed,
                definitions=self.card_index,
                controlled_deck_profile=self.profile,
                root_player=root,
                opponent_deck_profile=self.profile,
            )
            leaves[root] = evaluate_leaf(state, boundary="complete_own_turn")

        first = leaves[PlayerIndex.PLAYER_0]
        second = leaves[PlayerIndex.PLAYER_1]
        self.assertAlmostEqual(
            first.heuristic_utility + second.heuristic_utility,
            0.0,
            delta=EVALUATOR_SYMMETRY_TOLERANCE,
        )
        self.assertEqual(set(first.feature_values), set(second.feature_values))
        self.assertEqual(first.feature_mask, second.feature_mask)
        for name, value in first.feature_values.items():
            other = second.feature_values[name]
            if value is None or other is None:
                self.assertEqual(value, other)
                continue
            self.assertAlmostEqual(
                value + other,
                0.0,
                delta=EVALUATOR_SYMMETRY_TOLERANCE,
                msg=f"feature {name} is not antisymmetric",
            )

    def test_nonterminal_features_have_masks_confidence_and_bounded_utility(
        self,
    ) -> None:
        parsed = self._parse(phase2._raw_observation())
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        leaf = evaluate_leaf(state, boundary="complete_own_turn")

        self.assertEqual(
            set(leaf.feature_values),
            set(leaf.feature_mask),
        )
        self.assertEqual(
            set(leaf.feature_values),
            set(leaf.feature_confidence),
        )
        self.assertGreater(len(leaf.feature_values), 5)
        self.assertLess(abs(leaf.heuristic_utility), 1.0)
        self.assertEqual(leaf.selected_utility_source, "heuristic")
        self.assertEqual(
            leaf.feature_confidence["prize_route_distance"],
            0.5,
        )
        self.assertEqual(
            leaf.feature_confidence["prize_liability"],
            0.5,
        )
        self.assertEqual(
            leaf.feature_confidence["current_attack_readiness"],
            0.5,
        )
        self.assertEqual(
            leaf.feature_confidence["next_attacker_readiness"],
            0.5,
        )
        self.assertLess(leaf.overall_confidence, 1.0)

    def test_terminal_result_overrides_all_nonterminal_features(self) -> None:
        parsed = self._parse(phase2._raw_observation(result=0))
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        leaf = evaluate_leaf(state, boundary="terminal")

        self.assertEqual(leaf.utility, 1.0)
        self.assertEqual(leaf.selected_utility_source, "terminal")
        self.assertEqual(leaf.feature_values, {})
        self.assertEqual(leaf.overall_confidence, 1.0)

    def test_opponent_to_act_leaf_keeps_both_obligation_perspectives(
        self,
    ) -> None:
        raw = phase2._raw_observation()
        raw["current"]["turn"] = 2
        raw["current"]["yourIndex"] = 1
        parsed = self._parse(raw)
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
            actor_deck_profile=self.profile,
        )

        leaf = evaluate_leaf(state, boundary="complete_own_turn")

        self.assertTrue(
            leaf.feature_mask["resource_obligation_coverage"]
        )
        self.assertTrue(
            all(
                attack.timing == "next"
                for attack in state.attack_states
                if attack.actor == PlayerIndex.PLAYER_0
            )
        )

    def test_leaf_evaluator_prefers_optional_state_aware_advisor(self) -> None:
        parsed = self._parse(phase2._raw_observation())
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        class StateAwareAdvisor:
            received_state = None
            used_legacy_method = False

            def evaluate(self, feature_values, feature_mask):
                self.used_legacy_method = True
                raise AssertionError("legacy method must not be selected")

            def evaluate_state(
                self,
                leaf_state,
                feature_values,
                feature_mask,
            ):
                self.received_state = leaf_state
                return SimpleNamespace(
                    raw_utility=0.4,
                    confidence=0.8,
                    diagnostics=("state_aware",),
                )

        advisor = StateAwareAdvisor()
        leaf = evaluate_leaf(
            state,
            boundary="complete_own_turn",
            learned_model=advisor,
            prefer_learned=True,
        )

        self.assertIs(advisor.received_state, state)
        self.assertFalse(advisor.used_legacy_method)
        self.assertEqual(leaf.learned_utility, 0.4)
        self.assertEqual(leaf.selected_utility_source, "learned")
        self.assertIn("state_aware", leaf.diagnostics)

    def test_leaf_evaluator_preserves_two_argument_advisors(self) -> None:
        parsed = self._parse(phase2._raw_observation())
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        class LegacyAdvisor:
            calls = 0

            def evaluate(self, feature_values, feature_mask):
                self.calls += 1
                return SimpleNamespace(
                    raw_utility=0.25,
                    confidence=0.75,
                )

        advisor = LegacyAdvisor()
        leaf = evaluate_leaf(
            state,
            boundary="complete_own_turn",
            learned_model=advisor,
            prefer_learned=True,
        )

        self.assertEqual(advisor.calls, 1)
        self.assertEqual(leaf.learned_utility, 0.25)
        self.assertEqual(leaf.selected_utility_source, "learned")


class DynamicRiskPostureTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        phase2.StrategicPhaseTwoTest.setUpClass()
        cls.card_index = phase2.StrategicPhaseTwoTest.card_index
        cls.link_index = phase2.StrategicPhaseTwoTest.link_index
        cls.profile = phase2.StrategicPhaseTwoTest.profile

    def _state(self):
        from pokemon_tcg_ai.observation import parse_observation

        parsed = parse_observation(
            phase2._raw_observation(),
            definition_index=self.link_index,
        )
        return build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
            opponent_deck_profile=self.profile,
        )

    @staticmethod
    def _with_exact_clocks(state, *, own: int, opponent: int):
        clocks = {
            PlayerIndex.PLAYER_0: own,
            PlayerIndex.PLAYER_1: opponent,
        }
        return replace(
            state,
            prize_routes=tuple(
                replace(
                    route,
                    steps=tuple(
                        replace(
                            step,
                            attacks_required_lower_bound=clocks[route.actor],
                        )
                        for step in route.steps
                    ),
                    attack_count_lower_bound=clocks[route.actor],
                    complete_over_visible_targets=True,
                    confidence=1.0,
                    evidence=(
                        f"test_exact_prize_clock:{clocks[route.actor]}",
                    ),
                )
                for route in state.prize_routes
            ),
        )

    @staticmethod
    def _with_root_survival(
        state,
        *,
        status: PlanStatus,
        confidence=1.0,
        requirements: tuple[Requirement, ...] = (),
    ):
        return replace(
            state,
            plans=tuple(
                replace(
                    plan,
                    status=status,
                    requirements=requirements,
                    confidence=confidence,
                    evidence=(f"test_root_survival:{status.value}",),
                )
                if plan.actor == PlayerIndex.PLAYER_0
                and plan.kind == PlanKind.SURVIVE_OPPONENT_REPLY
                else plan
                for plan in state.plans
            ),
        )

    @staticmethod
    def _with_exact_opponent_closing_attack(state):
        replaced = False
        attacks = []
        for attack in state.attack_states:
            if attack.actor == PlayerIndex.PLAYER_1 and not replaced:
                attack = replace(
                    attack,
                    printed_ready=True,
                    productive=True,
                    missing_energy_units=0,
                    confidence=1.0,
                )
                replaced = True
            attacks.append(attack)
        if not replaced:
            raise AssertionError("fixture needs an opponent attack route")
        return replace(state, attack_states=tuple(attacks))

    def test_inexact_prize_routes_keep_default_posture_balanced(self):
        decision = decide_risk_posture(self._state())

        self.assertEqual(decision.posture, RiskPosture.BALANCED)
        self.assertFalse(decision.explicit_override)
        self.assertIsNone(decision.own_prize_clock)
        self.assertIsNone(decision.opponent_prize_clock)
        self.assertIsNone(decision.clock_delta)
        self.assertIn("own_prize_clock_not_exact", decision.proof_gaps)
        self.assertIn("opponent_prize_clock_not_exact", decision.proof_gaps)

    def test_independent_attack_and_survival_routes_do_not_prove_safe_line(self):
        state = self._with_exact_clocks(
            self._state(),
            own=1,
            opponent=2,
        )

        decision = decide_risk_posture(state)

        self.assertEqual(decision.posture, RiskPosture.BALANCED)
        self.assertEqual(decision.clock_delta, -1)
        self.assertIsNone(decision.low_risk_route_viable)
        self.assertIsNone(
            decision.conservative_routes_preserve_plausible_win
        )
        self.assertIn(
            "joint_attack_survival_compatibility_unproven",
            decision.proof_gaps,
        )

    def test_exact_joint_attack_and_survival_certificate_allows_conservative(self):
        from pokemon_tcg_ai.heuristics.plan_graphs import (
            build_allocation_frontier,
            create_compatibility_certificate,
            project_plans,
        )
        from tests.heuristics.test_joint_plan_graphs import _graph, _pool

        state = self._with_exact_clocks(self._state(), own=1, opponent=2)
        attack_id = next(
            plan.plan_id
            for plan in state.plans
            if plan.actor == state.root_player
            and plan.kind == PlanKind.ATTACK_THIS_TURN
        )
        survival_id = next(
            plan.plan_id
            for plan in state.plans
            if plan.actor == state.root_player
            and plan.kind == PlanKind.SURVIVE_OPPONENT_REPLY
        )
        graph = _graph(
            (
                (attack_id, "route:certified-attack", ("resource:attack",)),
                (
                    survival_id,
                    "route:certified-survival",
                    ("resource:survival",),
                ),
            ),
            (
                _pool("resource:attack", serial=10),
                _pool("resource:survival", serial=11),
            ),
            goal_kinds={
                attack_id: PlanKind.ATTACK_THIS_TURN,
                survival_id: PlanKind.SURVIVE_OPPONENT_REPLY,
            },
        )
        allocations, pairs, truncated = build_allocation_frontier(graph)
        graph = replace(
            graph,
            allocations=allocations,
            compatibility_certificates=tuple(
                certificate
                for allocation in allocations
                if (
                    certificate := create_compatibility_certificate(
                        graph,
                        allocation,
                    )
                )
                is not None
            ),
            mutually_exclusive_plan_pairs=pairs,
            truncated=truncated,
        )
        projected = project_plans(graph)
        state = replace(
            state,
            plan_graphs=(graph, state.plan_graphs[1]),
            plans=(
                *projected,
                *(plan for plan in state.plans if plan.actor != state.root_player),
            ),
        )

        decision = decide_risk_posture(state)

        self.assertEqual(decision.posture, RiskPosture.CONSERVATIVE)
        self.assertIs(decision.low_risk_route_viable, True)
        self.assertTrue(
            any(
                item.startswith("joint_plan_compatibility:")
                for item in decision.evidence
            )
        )

    def test_exact_lead_fails_closed_when_safe_route_is_not_categorical(self):
        state = self._with_exact_clocks(
            self._state(),
            own=1,
            opponent=2,
        )
        state = self._with_root_survival(
            state,
            status=PlanStatus.SATISFIED,
            confidence=0.75,
        )

        decision = decide_risk_posture(state)

        self.assertEqual(decision.posture, RiskPosture.BALANCED)
        self.assertIsNone(decision.low_risk_route_viable)
        self.assertIn(
            "plan_not_categorical:own:survive_opponent_reply",
            decision.proof_gaps,
        )
        self.assertIn(
            "categorical_low_risk_route_unproven",
            decision.proof_gaps,
        )

    def test_feasible_route_counts_only_with_categorical_requirements(self):
        state = self._with_exact_clocks(
            self._state(),
            own=1,
            opponent=2,
        )
        template = next(
            requirement
            for plan in state.plans
            if plan.actor == PlayerIndex.PLAYER_0
            and plan.kind == PlanKind.ATTACK_THIS_TURN
            for requirement in plan.requirements
        )
        categorical_requirement = replace(
            template,
            reachability=RequirementReachability(
                status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                deadline=template.deadline,
                required_quantity=template.quantity,
                guaranteed_quantity=template.quantity,
                possible_quantity=template.quantity,
                evidence=("test_exact_requirement_route",),
            ),
        )

        def replace_satisfied(requirement):
            return replace(
                state,
                plans=tuple(
                    replace(
                        plan,
                        status=PlanStatus.FEASIBLE,
                        requirements=(requirement,),
                        evidence=("test_feasible_attack_route",),
                    )
                    if plan.actor == PlayerIndex.PLAYER_0
                    and plan.kind == PlanKind.ATTACK_THIS_TURN
                    and plan.status == PlanStatus.SATISFIED
                    else plan
                    for plan in state.plans
                ),
            )

        exact_decision = decide_risk_posture(
            replace_satisfied(categorical_requirement)
        )
        uncertain_requirement = replace(
            categorical_requirement,
            reachability=RequirementReachability(
                status=ReachabilityStatus.POSSIBLY_EXISTS,
                deadline=template.deadline,
                required_quantity=template.quantity,
                guaranteed_quantity=0,
                possible_quantity=template.quantity,
                evidence=("test_unrouted_possible_requirement",),
            ),
        )
        uncertain_decision = decide_risk_posture(
            replace_satisfied(uncertain_requirement)
        )

        self.assertEqual(
            exact_decision.posture,
            RiskPosture.BALANCED,
        )
        self.assertIsNone(exact_decision.low_risk_route_viable)
        self.assertIn(
            "joint_attack_survival_compatibility_unproven",
            exact_decision.proof_gaps,
        )
        self.assertEqual(
            uncertain_decision.posture,
            RiskPosture.BALANCED,
        )
        self.assertIsNone(uncertain_decision.low_risk_route_viable)

    def test_exact_deficit_presses_only_after_route_failure_is_proven(self):
        state = self._with_exact_clocks(
            self._state(),
            own=2,
            opponent=1,
        )

        unproven = decide_risk_posture(state)
        self.assertEqual(unproven.posture, RiskPosture.BALANCED)
        self.assertIsNone(
            unproven.conservative_routes_preserve_plausible_win
        )

        state = self._with_root_survival(
            state,
            status=PlanStatus.IMPOSSIBLE,
        )
        state = self._with_exact_opponent_closing_attack(state)
        unsupported = decide_risk_posture(state)

        self.assertEqual(unsupported.posture, RiskPosture.BALANCED)
        self.assertIn(
            "plan_not_categorical:own:survive_opponent_reply",
            unsupported.proof_gaps,
        )

        template = next(
            requirement
            for plan in self._state().plans
            for requirement in plan.requirements
            if requirement.quantity > 0
        )
        unreachable = replace(
            template,
            reachability=RequirementReachability(
                status=ReachabilityStatus.UNREACHABLE_BY_DEADLINE,
                deadline=template.deadline,
                required_quantity=template.quantity,
                guaranteed_quantity=0,
                possible_quantity=0,
                evidence=("test_exact_unreachable_survival_requirement",),
            ),
        )
        proven_state = self._with_root_survival(
            state,
            status=PlanStatus.IMPOSSIBLE,
            requirements=(unreachable,),
        )
        proven = decide_risk_posture(proven_state)

        self.assertEqual(proven.posture, RiskPosture.PRESSING)
        self.assertEqual(proven.clock_delta, 1)
        self.assertIs(proven.low_risk_route_viable, False)
        self.assertIs(
            proven.conservative_routes_preserve_plausible_win,
            False,
        )
        self.assertFalse(proven.proof_gaps)

    def test_explicit_override_skips_all_runtime_derivation(self):
        decision = decide_risk_posture(
            self._state(),
            explicit_override=RiskPosture.PRESSING,
        )

        self.assertEqual(decision.posture, RiskPosture.PRESSING)
        self.assertTrue(decision.explicit_override)
        self.assertIsNone(decision.own_prize_clock)
        self.assertIsNone(decision.low_risk_route_viable)
        self.assertFalse(decision.proof_gaps)
        self.assertEqual(
            decision.reason_codes,
            ("risk_posture_explicit_override:pressing",),
        )

    def test_risk_posture_decision_contract_rejects_type_confusion(self):
        fields = dict(
            posture=RiskPosture.BALANCED,
            explicit_override=False,
            own_prize_clock=None,
            opponent_prize_clock=None,
            clock_delta=None,
            low_risk_route_viable=None,
            conservative_routes_preserve_plausible_win=None,
            reason_codes=("test_balanced",),
            proof_gaps=(),
        )
        invalid = (
            {**fields, "own_prize_clock": True},
            {**fields, "low_risk_route_viable": 1},
            {**fields, "reason_codes": (1,)},
            {**fields, "version": "risk-posture-policy.old"},
        )

        for values in invalid:
            with self.subTest(values=values):
                with self.assertRaises(ValueError):
                    RiskPostureDecision(**values)


class GoalPreservingLineEvaluationTest(unittest.TestCase):
    @staticmethod
    def _plan(
        *,
        plan_id: str = "plan:attack",
        requirements: tuple[Requirement, ...] = (),
    ) -> Plan:
        return Plan(
            plan_id=plan_id,
            kind=PlanKind.ATTACK_THIS_TURN,
            actor=PlayerIndex.PLAYER_0,
            target_entities=("card:1:serial:10", "attack:100"),
            goal_predicate="take a proven knockout this turn",
            deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
            requirements=requirements,
            alternative_groups=(),
            expected_prizes=1,
            failure_consequence="miss proven knockout",
            confidence=0.5,
            evidence=("printed_hypothesis_only",),
            status=PlanStatus.SATISFIED,
        )

    def _certificate(
        self,
        *,
        actions: int,
        confidence: float = 1.0,
        plan_id: str = "plan:attack",
        achieved: bool = False,
        world_ids: tuple[str, ...] = (),
        represented_world_mass: float | None = None,
        requirements: tuple[Requirement, ...] = (),
        slack_by_requirement: dict[str, int] | None = None,
        consumed_requirement_ids: tuple[str, ...] = (),
        reserved_resource_ids: tuple[str, ...] = (),
    ):
        return create_goal_certificate(
            self._plan(plan_id=plan_id, requirements=requirements),
            (),
            authority=GoalProofAuthority.CABT_COMPLETE_LINE,
            semantic_actions_remaining=actions,
            achieved=achieved,
            evidence=("cabt_complete_line_preserves_knockout",),
            confidence=confidence,
            world_ids=world_ids,
            represented_world_mass=represented_world_mass,
            slack_by_requirement=slack_by_requirement,
            consumed_requirement_ids=consumed_requirement_ids,
            reserved_resource_ids=reserved_resource_ids,
        )

    @staticmethod
    def _requirement(
        reachability: RequirementReachability,
        *,
        requirement_id: str = "requirement:energy",
        quantity: int = 1,
    ) -> Requirement:
        return Requirement(
            requirement_id=requirement_id,
            resource_query=CardSetQuery(
                card_ids=frozenset({300}),
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.HAND}),
            ),
            quantity=quantity,
            location_or_state_constraint="retain attack Energy",
            deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
            reusable_or_consumed=Consumption.CONSUMED,
            reachability=reachability,
        )

    @staticmethod
    def _value(value: float = 0.0) -> WithinClassEvaluation:
        return WithinClassEvaluation(
            floor_value=value,
            likely_value=value,
            ceiling_value=value,
            confidence=1.0,
        )

    def test_rebuilt_certificate_preserves_stable_goal_across_plan_ids(self):
        before = self._certificate(actions=2, plan_id="plan:before")
        after = self._certificate(actions=1, plan_id="plan:after")

        transition = classify_goal_transition(before, after=after)

        self.assertEqual(before.goal_id, after.goal_id)
        self.assertEqual(transition.relation, GoalRelation.IMPROVES)
        self.assertTrue(transition.categorical)

    def test_missing_successor_proof_never_fabricates_destruction(self):
        transition = classify_goal_transition(
            self._certificate(actions=1),
        )

        self.assertEqual(transition.relation, GoalRelation.UNKNOWN)
        self.assertFalse(transition.categorical)
        self.assertIn("successor_goal_proof_missing", transition.diagnostics)

    def test_partial_world_certificate_stays_soft(self):
        before = self._certificate(actions=2)
        after = self._certificate(
            actions=1,
            represented_world_mass=0.75,
        )
        transition = classify_goal_transition(before, after=after)
        outcome = classify_line_outcome(
            "partial-world-line",
            within_class=self._value(2.0),
            semantic_action_count=1,
            goal_transition=transition,
        )

        self.assertEqual(transition.relation, GoalRelation.IMPROVES)
        self.assertFalse(transition.categorical)
        self.assertEqual(outcome.outcome_class, LineOutcomeClass.UNRESOLVED)

        unnamed_mass = self._certificate(
            actions=1,
            world_ids=("sampled-world",),
        )
        self.assertFalse(unnamed_mass.is_categorical)

    def test_exact_invalidation_is_categorical_goal_destruction(self):
        before = self._certificate(actions=1)
        invalidation = OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="certified_goal_invalidated",
            value={"reason": "reserved_energy_consumed"},
            evidence=("cabt_successor_attack_unavailable",),
        )
        transition = classify_goal_transition(
            before,
            invalidation=invalidation,
        )
        outcome = classify_line_outcome(
            "spend-reserved-energy",
            within_class=self._value(100.0),
            semantic_action_count=1,
            goal_transition=transition,
        )

        self.assertEqual(transition.relation, GoalRelation.DESTROYS)
        self.assertTrue(transition.categorical)
        self.assertEqual(
            outcome.outcome_class,
            LineOutcomeClass.CERTIFIED_GOAL_DESTROYED,
        )

    def test_reachability_and_slack_downgrade_weakens_goal(self):
        before_requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.AVAILABLE_NOW,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=2,
                possible_quantity=2,
                evidence=("two_visible_energy",),
            )
        )
        after_requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=1,
                possible_quantity=1,
                evidence=("one_exact_attachment_route",),
            )
        )
        before = self._certificate(
            actions=1,
            requirements=(before_requirement,),
            slack_by_requirement={before_requirement.requirement_id: 1},
        )
        after = self._certificate(
            actions=1,
            requirements=(after_requirement,),
            slack_by_requirement={after_requirement.requirement_id: 0},
        )

        transition = classify_goal_transition(before, after=after)

        self.assertEqual(transition.relation, GoalRelation.WEAKENS)
        self.assertTrue(transition.categorical)

    def test_probabilistic_reachability_downgrade_stays_soft(self):
        before_requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=1,
                possible_quantity=1,
                evidence=("exact_tutor_route",),
            )
        )
        after_requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.PROBABILISTIC_BY_DEADLINE,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=0,
                possible_quantity=1,
                probability=(0.5, 0.5),
                evidence=("exact_hidden_population",),
            )
        )
        before = self._certificate(
            actions=1,
            requirements=(before_requirement,),
        )
        after = self._certificate(
            actions=1,
            requirements=(after_requirement,),
        )

        transition = classify_goal_transition(before, after=after)

        self.assertEqual(transition.relation, GoalRelation.WEAKENS)
        self.assertFalse(transition.categorical)
        self.assertIn(
            "goal_preservation_not_proven_across_full_scope",
            transition.diagnostics,
        )

    def test_new_exact_requirement_weakens_instead_of_preserving_by_omission(
        self,
    ):
        requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=1,
                possible_quantity=1,
                evidence=("new_exact_requirement",),
            )
        )
        before = self._certificate(actions=1)
        after = self._certificate(actions=1, requirements=(requirement,))

        transition = classify_goal_transition(before, after=after)

        self.assertEqual(transition.relation, GoalRelation.WEAKENS)
        self.assertTrue(transition.categorical)

    def test_removed_requirement_improves_only_softly_without_execution(self):
        requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.AVAILABLE_NOW,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=1,
                possible_quantity=1,
                evidence=("available_is_not_execution",),
            )
        )
        before = self._certificate(actions=1, requirements=(requirement,))
        after = self._certificate(actions=1)

        transition = classify_goal_transition(before, after=after)

        self.assertEqual(transition.relation, GoalRelation.IMPROVES)
        self.assertFalse(transition.categorical)
        self.assertIn(
            "prior_goal_requirement_removed_without_satisfaction_proof:"
            f"{requirement.requirement_id}",
            transition.diagnostics,
        )

    def test_removed_consumed_requirement_is_categorical_progress(self):
        requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.AVAILABLE_NOW,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=1,
                possible_quantity=1,
                evidence=("executed_requirement",),
            )
        )
        before = self._certificate(
            actions=1,
            requirements=(requirement,),
            consumed_requirement_ids=(requirement.requirement_id,),
        )
        after = self._certificate(actions=1)

        transition = classify_goal_transition(before, after=after)

        self.assertEqual(transition.relation, GoalRelation.IMPROVES)
        self.assertTrue(transition.categorical)

    def test_structural_quantity_decrease_matches_generated_requirement_shape(
        self,
    ):
        before_requirement = replace(
            self._requirement(
                RequirementReachability(
                    status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                    deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                    required_quantity=2,
                    guaranteed_quantity=2,
                    possible_quantity=2,
                    evidence=("two_exact_units",),
                ),
                requirement_id="requirement:quantity-two",
                quantity=2,
            ),
            location_or_state_constraint="attach 2 Fire units",
        )
        after_requirement = replace(
            self._requirement(
                RequirementReachability(
                    status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                    deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                    required_quantity=1,
                    guaranteed_quantity=1,
                    possible_quantity=1,
                    evidence=("one_exact_unit",),
                ),
                requirement_id="requirement:quantity-one",
                quantity=1,
            ),
            location_or_state_constraint="attach 1 Fire unit",
        )
        before = self._certificate(
            actions=1,
            requirements=(before_requirement,),
        )
        after = self._certificate(
            actions=1,
            requirements=(after_requirement,),
        )

        transition = classify_goal_transition(before, after=after)

        self.assertEqual(transition.relation, GoalRelation.IMPROVES)
        self.assertTrue(transition.categorical)

    def test_stronger_status_dominates_smaller_possible_upper_bound(self):
        before_requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.GUARANTEED_BY_DEADLINE,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=1,
                possible_quantity=4,
                evidence=("guaranteed_later",),
            )
        )
        after_requirement = self._requirement(
            RequirementReachability(
                status=ReachabilityStatus.AVAILABLE_NOW,
                deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
                required_quantity=1,
                guaranteed_quantity=1,
                possible_quantity=1,
                evidence=("available_now",),
            )
        )
        before = self._certificate(actions=1, requirements=(before_requirement,))
        after = self._certificate(actions=1, requirements=(after_requirement,))

        transition = classify_goal_transition(before, after=after)

        self.assertEqual(transition.relation, GoalRelation.IMPROVES)
        self.assertTrue(transition.categorical)

    def test_generic_goal_certificate_is_not_global_absolute_priority(self):
        before = self._certificate(actions=1)
        after = self._certificate(actions=1)
        transition = classify_goal_transition(before, after=after)
        preserved_short = classify_line_outcome(
            "attack-now",
            within_class=self._value(-10.0),
            semantic_action_count=1,
            goal_transition=transition,
        )
        preserved_long = classify_line_outcome(
            "neutral-extra-actions",
            within_class=self._value(-10.0),
            semantic_action_count=3,
            goal_transition=transition,
        )
        unresolved = classify_line_outcome(
            "unverified-high-score",
            within_class=self._value(100.0),
            semantic_action_count=1,
        )

        ordered = sorted(
            (unresolved, preserved_long, preserved_short),
            key=line_preference_key,
        )

        self.assertEqual(ordered[0].line_id, "unverified-high-score")
        self.assertEqual(ordered[1].line_id, "attack-now")
        self.assertEqual(ordered[2].line_id, "neutral-extra-actions")

    def test_line_outcome_availability_is_explicit(self):
        candidate = SimpleNamespace(
            candidate_id="candidate",
            selected_indices=(0,),
        )
        without_outcome = HeuristicAssessment(
            candidate=candidate,
            hard_classification=HardClassification.NONE,
            total_score=0.0,
            score_scale="test",
            components=(),
            confidence=1.0,
            reason_codes=(),
            role_tags=(),
        )
        with_outcome = HeuristicAssessment(
            candidate=candidate,
            hard_classification=HardClassification.NONE,
            total_score=0.0,
            score_scale="test",
            components=(),
            confidence=1.0,
            reason_codes=(),
            role_tags=(),
            line_outcome=classify_line_outcome(
                "candidate",
                within_class=self._value(),
                semantic_action_count=1,
            ),
        )

        self.assertEqual(
            without_outcome.line_outcome_availability,
            LineOutcomeAvailability.NOT_EVALUATED,
        )
        self.assertEqual(
            with_outcome.line_outcome_availability,
            LineOutcomeAvailability.AVAILABLE,
        )

    def test_terminal_line_beats_higher_soft_score_at_deterministic_level(self):
        terminal = OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="terminal_result",
            value={"terminal": True, "outcome": "win", "utility": 1.0},
            evidence=("cabt_successor_terminal_win",),
        )

        def assessment(line_id: str, score: float, *, proven=False):
            candidate = SimpleNamespace(
                candidate_id=line_id,
                selected_indices=((0,) if proven else (1,)),
            )
            return HeuristicAssessment(
                candidate=candidate,
                hard_classification=HardClassification.NONE,
                total_score=score,
                score_scale="test",
                components=(),
                confidence=1.0,
                reason_codes=(),
                role_tags=(),
                line_outcome=(
                    classify_line_outcome(
                        line_id,
                        within_class=self._value(-1.0),
                        semantic_action_count=1,
                        terminal=terminal,
                    )
                    if proven
                    else None
                ),
            )

        winning = assessment("proven-win", -100.0, proven=True)
        soft = assessment("high-soft-score", 100.0)
        for posture in RiskPosture:
            with self.subTest(posture=posture):
                ordered = sorted(
                    (soft, winning),
                    key=lambda item: assessment_preference_key(
                        item,
                        posture=posture,
                    ),
                )
                explanation = explain_assessment_preference(
                    soft,
                    winning,
                    posture=posture,
                )

                self.assertIs(ordered[0], winning)
                self.assertEqual(
                    explanation.preferred_candidate_id,
                    "proven-win",
                )
                self.assertEqual(
                    explanation.deciding_level,
                    PolicyDecisionLevel.DETERMINISTIC_OUTCOME,
                )

    def test_proven_draw_uses_within_class_value_against_live_line(self):
        terminal_draw = OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="terminal_result",
            value={"terminal": True, "outcome": "draw", "utility": 0.0},
            evidence=("cabt_successor_terminal_draw",),
        )
        draw = classify_line_outcome(
            "lock-draw",
            within_class=self._value(0.0),
            semantic_action_count=1,
            terminal=terminal_draw,
        )
        favorable_live_line = classify_line_outcome(
            "play-for-win",
            within_class=self._value(0.5),
            semantic_action_count=1,
        )

        ordered = sorted(
            (draw, favorable_live_line),
            key=line_preference_key,
        )

        self.assertEqual(ordered[0].line_id, "play-for-win")

    def test_within_class_posture_keeps_confidence_and_catastrophe_separate(self):
        uncertain = WithinClassEvaluation(
            floor_value=-1.0,
            likely_value=0.5,
            ceiling_value=1.0,
            confidence=0.25,
            catastrophic_risk=0.2,
        )

        conservative = uncertain.comparison_value(RiskPosture.CONSERVATIVE)
        balanced = uncertain.comparison_value(RiskPosture.BALANCED)
        pressing = uncertain.comparison_value(RiskPosture.PRESSING)

        self.assertLess(conservative, balanced)
        self.assertLess(balanced, pressing)

    def test_posture_can_change_order_only_inside_one_tactical_class(self):
        def assessment(
            line_id: str,
            value: WithinClassEvaluation,
        ) -> HeuristicAssessment:
            return HeuristicAssessment(
                candidate=SimpleNamespace(
                    candidate_id=line_id,
                    selected_indices=(0,),
                ),
                hard_classification=HardClassification.NONE,
                total_score=0.0,
                score_scale="test",
                components=(),
                confidence=1.0,
                reason_codes=(),
                role_tags=(),
                line_outcome=classify_line_outcome(
                    line_id,
                    within_class=value,
                    semantic_action_count=1,
                ),
            )

        uncertain_upside = assessment(
            "uncertain-upside",
            WithinClassEvaluation(
                floor_value=-1.0,
                likely_value=0.0,
                ceiling_value=1.0,
                confidence=0.0,
            ),
        )
        steady = assessment(
            "steady",
            WithinClassEvaluation(
                floor_value=0.2,
                likely_value=0.2,
                ceiling_value=0.2,
                confidence=1.0,
            ),
        )

        conservative = min(
            (uncertain_upside, steady),
            key=lambda item: assessment_preference_key(
                item,
                posture=RiskPosture.CONSERVATIVE,
            ),
        )
        pressing = min(
            (uncertain_upside, steady),
            key=lambda item: assessment_preference_key(
                item,
                posture=RiskPosture.PRESSING,
            ),
        )

        self.assertIs(conservative, steady)
        self.assertIs(pressing, uncertain_upside)

    def test_unresolved_assessment_uses_risk_adjusted_value_for_every_posture(
        self,
    ):
        def assessment(
            line_id: str,
            value: WithinClassEvaluation,
        ) -> HeuristicAssessment:
            candidate = SimpleNamespace(
                candidate_id=line_id,
                selected_indices=(0,),
            )
            return HeuristicAssessment(
                candidate=candidate,
                hard_classification=HardClassification.NONE,
                total_score=0.0,
                score_scale="test",
                components=(),
                confidence=1.0,
                reason_codes=(),
                role_tags=(),
                line_outcome=classify_line_outcome(
                    line_id,
                    within_class=value,
                    semantic_action_count=1,
                ),
            )

        risky = assessment(
            "risky-high-likely",
            WithinClassEvaluation(
                floor_value=-1.0,
                likely_value=0.8,
                ceiling_value=0.8,
                confidence=1.0,
                catastrophic_risk=1.0,
            ),
        )
        safe = assessment(
            "safe-lower-likely",
            WithinClassEvaluation(
                floor_value=0.7,
                likely_value=0.7,
                ceiling_value=0.7,
                confidence=1.0,
            ),
        )

        for posture in RiskPosture:
            with self.subTest(posture=posture):
                selected = min(
                    (risky, safe),
                    key=lambda item: assessment_preference_key(
                        item,
                        posture=posture,
                    ),
                )
                self.assertIs(selected, safe)

    def test_achieved_goal_reversal_weakens_without_invalidation_oracle(self):
        before = self._certificate(actions=0, achieved=True)
        after = self._certificate(actions=0, achieved=False)

        transition = classify_goal_transition(before, after=after)
        outcome = classify_line_outcome(
            "achievement-reversed",
            within_class=self._value(1.0),
            semantic_action_count=1,
            goal_transition=transition,
        )

        self.assertEqual(transition.relation, GoalRelation.WEAKENS)
        self.assertTrue(transition.categorical)
        self.assertEqual(
            outcome.outcome_class,
            LineOutcomeClass.CERTIFIED_GOAL_PRESERVED,
        )

    def test_terminal_cabt_result_controls_outer_class(self):
        terminal = OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="terminal_result",
            value={"terminal": True, "outcome": "win", "utility": 1.0},
            evidence=("cabt_successor_terminal_win",),
        )
        outcome = classify_line_outcome(
            "winning-line",
            within_class=self._value(-100.0),
            semantic_action_count=1,
            terminal=terminal,
        )

        self.assertEqual(
            outcome.outcome_class,
            LineOutcomeClass.PROVEN_TERMINAL_WIN,
        )


if __name__ == "__main__":
    unittest.main()
