from __future__ import annotations

import unittest
from unittest.mock import patch

from pokemon_tcg_ai.heuristics.candidates import generate_candidates
from pokemon_tcg_ai.heuristics.evaluator import (
    HardClassification,
    HeuristicAssessment,
    WithinClassEvaluation,
    classify_line_outcome,
)
from pokemon_tcg_ai.heuristics.oracles import OracleResult, OracleStatus
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.search.boundaries import (
    BoundaryKind,
    BoundaryTracker,
    SearchHorizon,
)
from pokemon_tcg_ai.search.rollout import (
    ContinuationPolicyKind,
    OpponentMixtureConfig,
    choose_continuation,
)

import tests.heuristics.test_candidates as candidate_fixtures


def _assessment(
    candidate,
    score: float,
    hard=HardClassification.NONE,
    *,
    line_outcome=None,
):
    return HeuristicAssessment(
        candidate=candidate,
        hard_classification=hard,
        total_score=score,
        score_scale="test",
        components=(),
        confidence=1.0,
        reason_codes=("test",),
        role_tags=candidate.role_tags,
        line_outcome=line_outcome,
    )


class BoundaryAndRolloutTest(unittest.TestCase):
    def test_own_turn_boundary_is_semantic_not_raw_prompt_depth(self) -> None:
        root = candidate_fixtures._discard_prompt()
        assert root.snapshot is not None
        assert root.snapshot.turn_player_index is not None
        tracker = BoundaryTracker(
            root=root,
            root_player=root.snapshot.turn_player_index,
            horizon=SearchHorizon.COMPLETE_OWN_TURN,
        )
        dependent = candidate_fixtures._discard_prompt(action_count=1)
        self.assertFalse(tracker.observe(dependent).reached)

        raw = candidate_fixtures._observation(
            select_type=1,
            context=8,
            minimum=0,
            maximum=1,
            options=[],
            action_count=2,
        )
        raw["current"]["turn"] = 3
        raw["current"]["firstPlayer"] = 0
        opponent_turn = candidate_fixtures._parse(raw)
        reached = tracker.observe(opponent_turn)
        self.assertTrue(reached.reached)
        self.assertEqual(reached.kind, BoundaryKind.OWN_TURN_COMPLETE)

    def test_unknown_turn_player_never_invents_own_turn_completion(
        self,
    ) -> None:
        """Insufficient evidence returns not-reached, never completion."""
        root = candidate_fixtures._discard_prompt()
        assert root.snapshot is not None
        assert root.snapshot.turn_player_index is not None
        tracker = BoundaryTracker(
            root=root,
            root_player=root.snapshot.turn_player_index,
            horizon=SearchHorizon.COMPLETE_OWN_TURN,
        )
        attacked = candidate_fixtures._observation(
            select_type=1,
            context=8,
            minimum=0,
            maximum=1,
            options=[],
            action_count=1,
        )
        attacked["logs"] = [
            {"type": 15, "playerIndex": 0, "attackId": 1000}
        ]
        self.assertFalse(
            tracker.observe(candidate_fixtures._parse(attacked)).reached
        )

        unknown_turn = candidate_fixtures._observation(
            select_type=1,
            context=8,
            minimum=0,
            maximum=1,
            options=[],
            action_count=2,
        )
        del unknown_turn["current"]["firstPlayer"]
        parsed_unknown = candidate_fixtures._parse(unknown_turn)
        assert parsed_unknown.snapshot is not None
        assert parsed_unknown.snapshot.turn_player_index is None
        result = tracker.observe(parsed_unknown)
        self.assertFalse(result.reached)
        self.assertNotEqual(result.kind, BoundaryKind.OWN_TURN_COMPLETE)

    def test_forced_and_heuristic_continuations_are_deterministic(self) -> None:
        parsed = candidate_fixtures._discard_prompt(count=2)
        generated = generate_candidates(parsed)
        candidates = generated.candidates
        assessments = tuple(
            _assessment(candidate, float(index))
            for index, candidate in enumerate(candidates)
        )
        heuristic = choose_continuation(
            parsed,
            candidates,
            assessments,
            fallback_candidate_id=generated.report.fallback_candidate_id,
            policy_kind=ContinuationPolicyKind.HEURISTIC,
        )
        self.assertEqual(heuristic.candidate, candidates[-1])

        forced_assessments = (
            _assessment(
                candidates[0],
                -1.0,
                hard=HardClassification.FORCED,
            ),
            *assessments[1:],
        )
        forced = choose_continuation(
            parsed,
            candidates,
            forced_assessments,
            fallback_candidate_id=generated.report.fallback_candidate_id,
            policy_kind=ContinuationPolicyKind.TACTICAL,
        )
        self.assertEqual(forced.candidate, candidates[0])

    def test_forced_candidate_outranked_by_terminal_line_is_diagnosed(
        self,
    ) -> None:
        parsed = candidate_fixtures._discard_prompt(count=2)
        generated = generate_candidates(parsed)
        candidates = generated.candidates
        terminal = OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="terminal_result",
            value={"terminal": True, "outcome": "win", "utility": 1.0},
            evidence=("cabt_continuation_terminal_win",),
        )
        winning_outcome = classify_line_outcome(
            candidates[1].candidate_id,
            within_class=WithinClassEvaluation(
                floor_value=-1.0,
                likely_value=-1.0,
                ceiling_value=-1.0,
                confidence=1.0,
            ),
            semantic_action_count=1,
            terminal=terminal,
        )
        assessments = (
            _assessment(
                candidates[0],
                100.0,
                hard=HardClassification.FORCED,
            ),
            _assessment(
                candidates[1],
                -100.0,
                line_outcome=winning_outcome,
            ),
            *(
                _assessment(candidate, -200.0)
                for candidate in candidates[2:]
            ),
        )

        decision = choose_continuation(
            parsed,
            candidates,
            assessments,
            fallback_candidate_id=generated.report.fallback_candidate_id,
            policy_kind=ContinuationPolicyKind.TACTICAL,
        )

        self.assertEqual(decision.candidate, candidates[1])
        self.assertIn(
            "forced_line_outranked_by_line_outcome",
            decision.reason_codes,
        )
        self.assertEqual(
            decision.diagnostics,
            (
                "outranked_forced_candidate_id:"
                f"{candidates[0].candidate_id}",
            ),
        )

    def test_continuation_uses_terminal_class_before_soft_score(self) -> None:
        parsed = candidate_fixtures._discard_prompt(count=2)
        generated = generate_candidates(parsed)
        candidates = generated.candidates
        terminal = OracleResult(
            status=OracleStatus.PROVEN_TRUE,
            fact="terminal_result",
            value={"terminal": True, "outcome": "win", "utility": 1.0},
            evidence=("cabt_continuation_terminal_win",),
        )
        proven = classify_line_outcome(
            candidates[0].candidate_id,
            within_class=WithinClassEvaluation(
                floor_value=-1.0,
                likely_value=-1.0,
                ceiling_value=-1.0,
                confidence=1.0,
            ),
            semantic_action_count=1,
            terminal=terminal,
        )
        assessments = (
            _assessment(candidates[0], -100.0, line_outcome=proven),
            *(
                _assessment(candidate, 100.0 + index)
                for index, candidate in enumerate(candidates[1:])
            ),
        )

        decision = choose_continuation(
            parsed,
            candidates,
            assessments,
            fallback_candidate_id=generated.report.fallback_candidate_id,
            policy_kind=ContinuationPolicyKind.HEURISTIC,
        )

        self.assertIs(decision.candidate, candidates[0])
        self.assertIn(
            "policy_deciding_level:deterministic_outcome",
            decision.reason_codes,
        )
        self.assertIn(
            "line_outcome_availability:available",
            decision.reason_codes,
        )

    def test_one_opponent_reply_waits_until_control_returns_to_root(self) -> None:
        def at_turn(turn: int):
            raw = candidate_fixtures._observation(
                select_type=1,
                context=8,
                minimum=0,
                maximum=1,
                options=[],
                action_count=0,
            )
            raw["current"]["turn"] = turn
            raw["current"]["firstPlayer"] = 0
            return candidate_fixtures._parse(raw)

        root = at_turn(1)
        tracker = BoundaryTracker(
            root=root,
            root_player=PlayerIndex.PLAYER_0,
            horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
        )

        opponent_turn = tracker.observe(at_turn(2))
        returned = tracker.observe(at_turn(3))

        self.assertFalse(opponent_turn.reached)
        self.assertTrue(returned.reached)
        self.assertEqual(
            returned.kind,
            BoundaryKind.OPPONENT_REPLY_COMPLETE,
        )

    def test_opponent_mixture_uses_seed_but_not_world_identity(self) -> None:
        parsed = candidate_fixtures._discard_prompt(count=3)
        generated = generate_candidates(parsed)
        assessments = tuple(
            _assessment(candidate, float(index))
            for index, candidate in enumerate(generated.candidates)
        )
        first = choose_continuation(
            parsed,
            generated.candidates,
            assessments,
            fallback_candidate_id=generated.report.fallback_candidate_id,
            policy_kind=ContinuationPolicyKind.OPPONENT_MIXTURE,
            seed=19,
        )
        second = choose_continuation(
            parsed,
            tuple(reversed(generated.candidates)),
            tuple(reversed(assessments)),
            fallback_candidate_id=generated.report.fallback_candidate_id,
            policy_kind=ContinuationPolicyKind.OPPONENT_MIXTURE,
            seed=19,
        )
        assert first.candidate is not None and second.candidate is not None
        self.assertEqual(
            first.candidate.candidate_id,
            second.candidate.candidate_id,
        )

    def test_opponent_mixture_assigns_tactical_and_best_mass_to_top_line(
        self,
    ) -> None:
        parsed = candidate_fixtures._discard_prompt(count=3)
        generated = generate_candidates(parsed)
        assessments = tuple(
            _assessment(candidate, float(index))
            for index, candidate in enumerate(generated.candidates)
        )
        ranked = tuple(
            reversed(generated.candidates)
        )

        class FixedRandom:
            value = 0.0

            def __init__(self, _seed):
                pass

            def random(self):
                return self.value

        chosen_ids: list[str] = []
        with patch(
            "pokemon_tcg_ai.search.rollout.Random",
            FixedRandom,
        ):
            for draw in (0.89, 0.91, 0.96):
                FixedRandom.value = draw
                decision = choose_continuation(
                    parsed,
                    generated.candidates,
                    assessments,
                    fallback_candidate_id=(
                        generated.report.fallback_candidate_id
                    ),
                    policy_kind=(
                        ContinuationPolicyKind.OPPONENT_MIXTURE
                    ),
                    opponent_mixture=OpponentMixtureConfig(
                        tactical_weight=0.60,
                        best_heuristic_weight=0.30,
                        alternative_weight=0.10,
                        top_alternatives=3,
                    ),
                )
                assert decision.candidate is not None
                chosen_ids.append(decision.candidate.candidate_id)

        self.assertEqual(
            chosen_ids,
            [
                ranked[0].candidate_id,
                ranked[1].candidate_id,
                ranked[2].candidate_id,
            ],
        )


if __name__ == "__main__":
    unittest.main()
