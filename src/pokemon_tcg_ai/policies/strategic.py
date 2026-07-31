"""Policy adapter for the reusable deck-conditioned heuristic baseline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

from ..card_db import build_card_definition_index
from ..heuristics.baseline import (
    CandidatePriorAdvisor,
    HeuristicBaselineConfig,
    HeuristicBaselineResult,
    run_heuristic_baseline,
)
from ..heuristics.deck_profile import build_deck_profile
from ..heuristics.intent import IntentResolutionStatus, ResolutionIntent
from ..heuristics.knowledge import PublicKnowledgeState
from ..models import CardDefinition, PlayerIndex
from ..observation import ParsedObservation
from .base import (
    Decision,
    Policy,
    PolicyError,
    RankedOption,
    legal_fallback,
)


class StrategicHeuristicPolicy(Policy):
    """Stateful policy with persistent public knowledge and resolution intent."""

    name = "strategic"
    provenance = "project"

    def __init__(
        self,
        *,
        deck: Sequence[int],
        cards: Mapping[int, CardDefinition],
        seed: int,
        seat: int,
        config: HeuristicBaselineConfig | None = None,
        candidate_prior: CandidatePriorAdvisor | None = None,
    ) -> None:
        super().__init__(
            deck=deck,
            cards=cards,
            seed=seed,
            seat=seat,
        )
        if seat not in (0, 1):
            raise ValueError("seat must be 0 or 1")
        self.definition_index = build_card_definition_index(cards)
        self.deck_profile = build_deck_profile(
            self.deck,
            self.definition_index,
        )
        self.config = config or HeuristicBaselineConfig()
        self.candidate_prior = candidate_prior
        self.public_knowledge = PublicKnowledgeState.empty(
            (
                f"policy:{self.name}:seat:{seat}:seed:{seed}:"
                f"{self.deck_profile.deck_fingerprint[:16]}"
            )
        )
        self.resolution_intent: ResolutionIntent | None = None
        self.decision_count = 0
        self.last_result: HeuristicBaselineResult | None = None

    @staticmethod
    def _ranked_options(
        result: HeuristicBaselineResult,
    ) -> tuple[RankedOption, ...]:
        by_index: dict[int, tuple[float, str]] = {}
        for assessment in result.assessments:
            candidate = assessment.candidate
            for index in candidate.selected_indices:
                current = by_index.get(index)
                proposal = (
                    assessment.total_score,
                    candidate.candidate_id,
                )
                if current is None or proposal > current:
                    by_index[index] = proposal
        return tuple(
            RankedOption(
                choice_index=index,
                score=score,
                reason=f"best_complete_candidate:{candidate_id}",
            )
            for index, (score, candidate_id) in sorted(
                by_index.items(),
                key=lambda item: (
                    -item[1][0],
                    item[0],
                    item[1][1],
                ),
            )
        )

    def _remember_intent(
        self,
        result: HeuristicBaselineResult,
    ) -> None:
        resolution = result.incoming_intent_resolution
        if resolution is not None and resolution.active_intent is not None:
            self.resolution_intent = resolution.active_intent
            return
        self.resolution_intent = result.outgoing_intent

    def _fallback(
        self,
        parsed: ParsedObservation,
        exc: Exception,
    ) -> Decision:
        prompt = parsed.actionable_prompt
        if prompt is None:
            return Decision(
                selected_indices=(),
                diagnostics={
                    "policy": self.name,
                    "fallback": "missing_actionable_prompt",
                    "error_type": type(exc).__name__,
                },
            )
        selected = legal_fallback(prompt)
        issues = prompt.validate_selection(selected)
        if issues:
            raise PolicyError(
                "strategic policy and emergency fallback both failed: "
                + ", ".join(issue.code for issue in issues)
            ) from exc
        return Decision(
            selected_indices=selected,
            diagnostics={
                "policy": self.name,
                "fallback": "heuristic_pipeline_failure",
                "error_type": type(exc).__name__,
                "error": str(exc),
            },
        )

    def _decide_heuristic(self, parsed: ParsedObservation) -> Decision:
        """Run the heuristic path for the already-counted real decision."""

        # Persist public evidence even when a later heuristic layer fails.
        self.public_knowledge = self.public_knowledge.update(parsed)
        try:
            result = run_heuristic_baseline(
                parsed,
                definitions=self.definition_index,
                controlled_deck_profile=self.deck_profile,
                root_player=PlayerIndex(self.seat),
                public_knowledge=self.public_knowledge,
                incoming_intent=self.resolution_intent,
                candidate_prior=self.candidate_prior,
                trace_id=(
                    f"real:{self.seat}:{self.decision_count}:"
                    f"{self.deck_profile.deck_fingerprint[:12]}"
                ),
                config=self.config,
            )
        except Exception as exc:
            self.resolution_intent = None
            self.last_result = None
            return self._fallback(parsed, exc)

        self.public_knowledge = result.strategic_state.public_knowledge
        self._remember_intent(result)
        self.last_result = result
        resolution = result.incoming_intent_resolution
        return Decision(
            selected_indices=result.selected_indices,
            ranked_options=self._ranked_options(result),
            diagnostics={
                "policy": self.name,
                "version": result.version,
                "selected_candidate_id": (
                    result.selected_candidate.candidate_id
                ),
                "selected_score": result.selected_assessment.total_score,
                "selected_confidence": (
                    result.selected_assessment.confidence
                ),
                "reason_codes": result.reason_codes,
                "generated_candidates": len(result.generated_candidates),
                "retained_candidates": len(result.retained_candidates),
                "knowledge_fingerprint": (
                    result.strategic_state.public_knowledge.update_fingerprint
                ),
                "intent_status": (
                    resolution.status.value
                    if resolution is not None
                    else None
                ),
                "intent_followed": (
                    resolution is not None
                    and resolution.status
                    == IntentResolutionStatus.FOLLOWED
                ),
            },
        )

    def decide(self, parsed: ParsedObservation) -> Decision:
        self.decision_count += 1
        return self._decide_heuristic(parsed)


__all__ = ["StrategicHeuristicPolicy"]
