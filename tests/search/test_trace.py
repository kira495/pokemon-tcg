from __future__ import annotations

import json
import unittest

from pokemon_tcg_ai.search.trace import (
    BudgetConfig,
    BudgetUsage,
    CandidateTrace,
    SearchOutcome,
    SearchTrace,
    search_trace_from_json,
)


def _trace() -> SearchTrace:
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
    )


class SearchTraceTest(unittest.TestCase):
    def test_canonical_round_trip_preserves_fingerprint(self) -> None:
        trace = _trace()
        loaded = search_trace_from_json(trace.to_json())
        self.assertEqual(loaded, trace)
        self.assertEqual(loaded.fingerprint, trace.fingerprint)

    def test_tamper_is_rejected(self) -> None:
        payload = json.loads(_trace().to_json())
        payload["chosen_candidate"] = "candidate:tampered"
        with self.assertRaisesRegex(ValueError, "fingerprint"):
            search_trace_from_json(
                json.dumps(payload, sort_keys=True, separators=(",", ":"))
            )


if __name__ == "__main__":
    unittest.main()
