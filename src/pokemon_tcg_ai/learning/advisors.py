"""Adapters that plug shared learning artifacts into heuristic/search APIs."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from ..heuristics.candidates import CandidateSelection
from ..heuristics.evaluator import HeuristicAssessment
from ..heuristics.strategic_state import StrategicState
from .contracts import CandidateFeatures, ValuePrediction
from .encoding import (
    encode_context,
    encode_leaf_features,
    encode_ranker_candidate,
    encode_ranker_context,
    encode_search_candidate,
)
from .prior import SparseLinearPolicyPrior
from .value import SparseLinearLeafValue


LEARNING_ADVISOR_VERSION = "shared-learning-advisors.v5"


@dataclass(frozen=True, kw_only=True)
class SharedCandidatePriorAdvisor:
    """Encode one strategic prompt and score its complete legal candidates."""

    model: SparseLinearPolicyPrior
    version: str = LEARNING_ADVISOR_VERSION

    @staticmethod
    def encode_context(state: StrategicState):
        """Return the exact context schema used for online prior scoring."""

        snapshot = state.observation.snapshot
        actor = state.decision_player
        player = snapshot.player(actor) if snapshot is not None else None
        opponent = (
            snapshot.player(type(actor)(1 - int(actor)))
            if snapshot is not None
            else None
        )
        prompt = state.observation.actionable_prompt
        actor_plans = tuple(
            plan for plan in state.plans if plan.actor == actor
        )
        actor_plan_ids = {
            plan.plan_id for plan in actor_plans
        }
        actor_obligations = tuple(
            obligation
            for obligation in state.obligations
            if obligation.plan_id in actor_plan_ids
        )
        actor_uncertainty = tuple(
            item
            for item in state.uncertainty
            if (
                item.code != "controlled_profile_unknown_semantics"
                or actor == state.root_player
            )
        )
        graph = state.plan_graphs[int(actor)]
        viable_allocations = tuple(
            allocation
            for allocation in graph.allocations
            if allocation.status.value in {"exact", "possible"}
        )
        resource_slack = tuple(
            allocation.minimum_resource_slack
            for allocation in viable_allocations
            if allocation.minimum_resource_slack is not None
        )
        deadline_slack = tuple(
            allocation.minimum_deadline_phase_slack
            for allocation in viable_allocations
            if allocation.minimum_deadline_phase_slack is not None
        )
        numeric = {
            "turn": snapshot.turn if snapshot is not None else None,
            "turn_action_count": (
                snapshot.turn_usage.turn_action_count
                if snapshot is not None
                else None
            ),
            "own_prizes_left": (
                player.prizes_left if player is not None else None
            ),
            "opponent_prizes_left": (
                opponent.prizes_left if opponent is not None else None
            ),
            "own_deck_count": (
                player.deck_count if player is not None else None
            ),
            "opponent_deck_count": (
                opponent.deck_count if opponent is not None else None
            ),
            "active_plan_count": len(actor_plans),
            "obligation_count": len(actor_obligations),
            "uncertainty_count": len(actor_uncertainty),
            "joint_goal_count": len(graph.goals),
            "joint_route_count": len(graph.routes),
            "compatible_allocation_count": len(viable_allocations),
            "mutually_exclusive_plan_pair_count": len(
                graph.mutually_exclusive_plan_pairs
            ),
            "minimum_joint_resource_slack": (
                min(resource_slack) if resource_slack else None
            ),
            "minimum_joint_deadline_slack": (
                min(deadline_slack) if deadline_slack else None
            ),
            "joint_graph_truncated": float(graph.truncated),
        }
        categorical = {
            "prompt_context": (
                prompt.context if prompt is not None else None
            ),
            "prompt_type": (
                prompt.select_type if prompt is not None else None
            ),
            "plan_kinds": (
                plan.kind for plan in actor_plans
            ),
            "uncertainty_codes": (
                item.code for item in actor_uncertainty
            ),
        }
        profile = state.actor_deck_profile
        if profile is None:
            if state.decision_player != state.root_player:
                # Falling back to the root's hidden deck profile would
                # condition an opponent-decision context on information the
                # opponent cannot have (a wrong-perspective D_self).
                raise ValueError(
                    "candidate prior requires an actor deck profile for a "
                    "non-root decision player"
                )
            profile = state.controlled_deck_profile
        actor_is_root_observer = actor == state.root_player
        return encode_context(
            profile,
            # ``StrategicState.opponent_deck_profile`` is the root's
            # opponent profile.  On a non-root decision it is the actor's own
            # profile, not an actor-visible belief about the root deck.
            opponent_deck_profile=(
                state.opponent_deck_profile
                if actor_is_root_observer
                else None
            ),
            # Belief and knowledge are observer-scoped.  Continuation states
            # rebuild with the actor as root; a mismatched decision/root state
            # must not expose the root observer's private posterior/history.
            belief_summary=(
                state.belief_summary if actor_is_root_observer else None
            ),
            public_knowledge=(
                state.public_knowledge if actor_is_root_observer else None
            ),
            perspective_player=(
                actor if actor_is_root_observer else None
            ),
            numeric=numeric,
            categorical=categorical,
        )

    def score_candidates(
        self,
        state: StrategicState,
        candidates: Sequence[CandidateSelection],
        assessments: Sequence[HeuristicAssessment],
    ) -> Mapping[str, float]:
        assessment_by_id = {
            item.candidate.candidate_id: item for item in assessments
        }
        context = self.encode_context(state)
        # trace_dataset imports this adapter to reconstruct authenticated
        # training contexts, so this stays local until the frozen serving
        # validator moves to a dependency-neutral module.
        from .trace_dataset import validate_serving_context

        validate_serving_context(context)
        encoded: list[CandidateFeatures] = []
        for candidate in candidates:
            assessment = assessment_by_id.get(candidate.candidate_id)
            impact = assessment.plan_impact if assessment is not None else None
            encoded.append(
                encode_search_candidate(
                    candidate.candidate_id,
                    heuristic_score=(
                        assessment.total_score
                        if assessment is not None
                        else 0.0
                    ),
                    heuristic_confidence=(
                        assessment.confidence
                        if assessment is not None
                        else candidate.generation_confidence
                    ),
                    selection_count=len(candidate.selected_indices),
                    unknown_semantics=candidate.unknown_semantics,
                    roles=candidate.role_tags,
                    context=context,
                    joint_routes_lost=(
                        len(impact.routes_lost) if impact is not None else 0
                    ),
                    joint_plans_disabled=(
                        len(impact.plans_disabled) if impact is not None else 0
                    ),
                    joint_opportunity_cost_count=(
                        len(impact.opportunity_costs) if impact is not None else 0
                    ),
                    joint_conflict_count=(
                        len(impact.conflicts) if impact is not None else 0
                    ),
                    joint_resource_slack_delta=(
                        impact.resource_slack_delta if impact is not None else None
                    ),
                    joint_deadline_slack_delta=(
                        impact.deadline_slack_delta if impact is not None else None
                    ),
                    joint_categorical=(
                        impact.categorical if impact is not None else False
                    ),
                )
            )
        prediction = self.model.predict(context, encoded)
        return {
            score.candidate_id: score.logit
            for score in prediction.scores
        }


@dataclass(frozen=True, kw_only=True)
class SharedLeafValueAdvisor:
    """Translate transparent leaf features into the frozen value schema."""

    model: SparseLinearLeafValue
    deck_profile: object
    # This is an explicitly configured public aggregate, never a sampled
    # rollout world's exact opponent profile.
    opponent_deck_profile: object | None = None
    belief_summary: object | None = None
    public_knowledge: object | None = None
    perspective_player: object | None = None
    version: str = LEARNING_ADVISOR_VERSION

    def _evaluate_with_context(
        self,
        feature_values: Mapping[str, float],
        feature_mask: Mapping[str, bool],
        *,
        deck_profile: object,
        opponent_deck_profile: object | None,
        belief_summary: object | None,
        public_knowledge: object | None,
        perspective_player: object | None,
    ) -> ValuePrediction:
        missing = tuple(
            name
            for name, present in feature_mask.items()
            if not present
        )
        encoded = encode_leaf_features(
            deck_profile,
            opponent_deck_profile=opponent_deck_profile,
            belief_summary=belief_summary,
            public_knowledge=public_knowledge,
            perspective_player=perspective_player,
            numeric={
                name: value if feature_mask.get(name, False) else None
                for name, value in feature_values.items()
            },
            missing=missing,
        )
        return self.model.evaluate(encoded)

    def evaluate(
        self,
        feature_values: Mapping[str, float],
        feature_mask: Mapping[str, bool],
    ) -> ValuePrediction:
        """Evaluate with the configured context for legacy two-arg callers."""

        return self._evaluate_with_context(
            feature_values,
            feature_mask,
            deck_profile=self.deck_profile,
            opponent_deck_profile=self.opponent_deck_profile,
            belief_summary=self.belief_summary,
            public_knowledge=self.public_knowledge,
            perspective_player=self.perspective_player,
        )

    def evaluate_state(
        self,
        state: StrategicState,
        feature_values: Mapping[str, float],
        feature_mask: Mapping[str, bool],
    ) -> ValuePrediction:
        """Evaluate one leaf using its root-observer context.

        ``state.opponent_deck_profile`` may be an exact sampled search world,
        so it must never become a behavioral encoding of the root's public
        opponent belief.  Only the advisor's explicitly configured aggregate
        opponent profile is safe for that feature family.
        """

        return self._evaluate_with_context(
            feature_values,
            feature_mask,
            deck_profile=state.controlled_deck_profile,
            opponent_deck_profile=self.opponent_deck_profile,
            belief_summary=state.belief_summary,
            public_knowledge=state.public_knowledge,
            perspective_player=state.root_player,
        )


@dataclass(frozen=True, kw_only=True)
class RankerCandidatePriorAdvisor:
    """Serve the strong-play candidate ranker over live heuristic assessments.

    Satisfies ``heuristics.baseline.CandidatePriorAdvisor``.  The shadow corpus
    established that candidate *generation* is not the bottleneck -- retention
    recall is 0.988 against 0.366 semantic agreement -- so this advisor only
    reorders candidates the heuristic already produced.  It cannot introduce an
    action, and ``candidate_prior_weight`` bounds how far it can move one.

    Every feature comes from :func:`encode_ranker_candidate`, the same function
    offline distillation uses, so the served vector matches the trained one.
    """

    model: SparseLinearPolicyPrior
    version: str = LEARNING_ADVISOR_VERSION

    @staticmethod
    def _components(
        assessment: HeuristicAssessment,
    ) -> dict[str, dict[str, float]]:
        return {
            component.code: {
                "normalized_value": float(component.normalized_value),
                "confidence": float(component.confidence),
                "contribution": float(component.contribution),
                "missing": 1.0 if component.missing_inputs else 0.0,
            }
            for component in assessment.components
        }

    def score_candidates(
        self,
        state: StrategicState,
        candidates: Sequence[CandidateSelection],
        assessments: Sequence[HeuristicAssessment],
    ) -> Mapping[str, float]:
        if not candidates or not assessments:
            return {}

        by_id = {
            assessment.candidate.candidate_id: assessment
            for assessment in assessments
        }
        scored = [
            candidate
            for candidate in candidates
            if candidate.candidate_id in by_id
        ]
        if not scored:
            return {}

        top_score = max(
            by_id[candidate.candidate_id].total_score for candidate in scored
        )
        top_id = next(
            candidate.candidate_id
            for candidate in scored
            if by_id[candidate.candidate_id].total_score == top_score
        )

        prompt = getattr(state.observation, "actionable_prompt", None)
        context = encode_ranker_context(
            select_context=getattr(prompt, "context", None),
            select_type=getattr(prompt, "select_type", None),
            candidate_count=len(scored),
        )

        results: dict[str, float] = {}
        for candidate in scored:
            assessment = by_id[candidate.candidate_id]
            encoded = encode_ranker_candidate(
                candidate.candidate_id,
                roles=assessment.role_tags,
                generation_reasons=candidate.generation_reasons,
                components=self._components(assessment),
                total_score=assessment.total_score,
                assessment_confidence=assessment.confidence,
                generation_confidence=candidate.generation_confidence,
                unknown_semantics=candidate.unknown_semantics,
                is_heuristic_top=candidate.candidate_id == top_id,
                score_gap_to_top=assessment.total_score - top_score,
                context=context,
            )
            results[candidate.candidate_id] = self.model.score(
                context, encoded
            )
        return results


__all__ = [
    "LEARNING_ADVISOR_VERSION",
    "RankerCandidatePriorAdvisor",
    "SharedCandidatePriorAdvisor",
    "SharedLeafValueAdvisor",
]
