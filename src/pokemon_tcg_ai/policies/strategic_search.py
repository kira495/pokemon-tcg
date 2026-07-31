"""Runnable policy adapter for belief-conditioned bounded search."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ..heuristics.baseline import (
    CandidatePriorAdvisor,
    HeuristicBaselineConfig,
)
from ..heuristics.evaluator import LeafValueAdvisor
from ..models import CardDefinition, PlayerIndex
from ..observation import ParsedObservation
from ..search.engine import SearchEngineConfig
from ..search.native import CtypesNativeSearchBackend, NativeSearchArena
from ..heuristics.candidates import prompt_fingerprint
from ..search.pipeline import SearchPipelineResult, run_search_pipeline
from ..search.trace import FallbackTraceRecord, SearchOutcome
from ..search.posterior import (
    OpponentPrior,
    build_opponent_prior,
    load_validated_deck_library,
)
from .base import Decision, PolicyError
from .strategic import StrategicHeuristicPolicy


_DEFAULT_TOURNAMENT_LIBRARY = (
    Path(__file__).resolve().parents[3]
    / "configs"
    / "decks"
    / "tournaments"
)


class StrategicSearchPolicy(StrategicHeuristicPolicy):
    """Search-advised strategic policy with a legal heuristic fallback.

    The default opponent prior is intentionally a broad reservoir of validated
    tournament lists.  It is not tied to the controlled deck or to one named
    matchup.  Tests and downstream runners may inject a prior, arena, and
    budgets without replacing the policy adapter.
    """

    name = "strategic_search"

    def __init__(
        self,
        *,
        deck: Sequence[int],
        cards: Mapping[int, CardDefinition],
        seed: int,
        seat: int,
        config: HeuristicBaselineConfig | None = None,
        candidate_prior: CandidatePriorAdvisor | None = None,
        opponent_prior: OpponentPrior | None = None,
        arena_factory: Callable[[], NativeSearchArena] | None = None,
        search_config: SearchEngineConfig | None = None,
        learned_value_advisor: LeafValueAdvisor | None = None,
        opponent_library_path: str | Path | None = None,
    ) -> None:
        super().__init__(
            deck=deck,
            cards=cards,
            seed=seed,
            seat=seat,
            config=config,
            candidate_prior=candidate_prior,
        )
        self.opponent_prior = (
            opponent_prior
            if opponent_prior is not None
            else self._build_default_opponent_prior(
                cards,
                library_path=opponent_library_path,
            )
        )
        if arena_factory is None:
            backend = CtypesNativeSearchBackend()
            self.arena_factory = lambda: NativeSearchArena(
                backend=backend,
                cards=self.cards,
            )
        else:
            self.arena_factory = arena_factory
        self.search_config = search_config or SearchEngineConfig(seed=seed)
        self.learned_value_advisor = learned_value_advisor
        self.last_pipeline_result: SearchPipelineResult | None = None
        self.last_fallback_trace: FallbackTraceRecord | None = None

    @staticmethod
    def _build_default_opponent_prior(
        cards: Mapping[int, CardDefinition],
        *,
        library_path: str | Path | None,
    ) -> OpponentPrior:
        path = (
            _DEFAULT_TOURNAMENT_LIBRARY
            if library_path is None
            else Path(library_path)
        )
        library = load_validated_deck_library(path, cards)
        if not library:
            raise ValueError(
                "strategic search requires at least one validated tournament "
                f"deck in {path}"
            )
        return build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
        )

    def _heuristic_after_search_fault(
        self,
        parsed: ParsedObservation,
        exc: Exception,
    ) -> Decision:
        try:
            observation_fingerprint = prompt_fingerprint(parsed)
        except Exception:
            observation_fingerprint = "unavailable"
        self.last_fallback_trace = FallbackTraceRecord(
            root_observation_fingerprint=observation_fingerprint,
            fallback_reason=("pipeline_failure",),
            error_type=type(exc).__name__,
            error=str(exc),
        )
        heuristic = super()._decide_heuristic(parsed)
        diagnostics = dict(heuristic.diagnostics)
        diagnostics.update(
            {
                "policy": self.name,
                "search_fallback": "pipeline_failure",
                "search_outcome": SearchOutcome.FALLBACK.value,
                "search_error_type": type(exc).__name__,
                "search_error": str(exc),
            }
        )
        return Decision(
            selected_indices=heuristic.selected_indices,
            ranked_options=heuristic.ranked_options,
            diagnostics=diagnostics,
        )

    def _remember_search_intent(
        self,
        result: SearchPipelineResult,
    ) -> None:
        resolution = result.baseline.incoming_intent_resolution
        if resolution is not None and resolution.active_intent is not None:
            self.resolution_intent = resolution.active_intent
            return
        self.resolution_intent = result.outgoing_intent

    def decide(self, parsed: ParsedObservation) -> Decision:
        self.decision_count += 1
        try:
            result = run_search_pipeline(
                parsed,
                definitions=self.definition_index,
                own_deck=self.deck,
                controlled_deck_profile=self.deck_profile,
                root_player=PlayerIndex(self.seat),
                opponent_prior=self.opponent_prior,
                arena_factory=self.arena_factory,
                public_knowledge=self.public_knowledge,
                incoming_intent=self.resolution_intent,
                baseline_config=self.config,
                search_config=self.search_config,
                candidate_prior=self.candidate_prior,
                learned_value_advisor=self.learned_value_advisor,
                world_seed=(
                    self.seed * 2
                    + self.seat
                    + self.decision_count * 104_729
                ),
                trace_id=(
                    f"search:{self.seat}:{self.decision_count}:"
                    f"{self.deck_profile.deck_fingerprint[:12]}"
                ),
            )
            prompt = parsed.actionable_prompt
            if prompt is None:
                raise PolicyError(
                    "strategic search requires an actionable prompt"
                )
            issues = prompt.validate_selection(result.selected_indices)
            if issues:
                raise PolicyError(
                    "strategic search returned an invalid selection: "
                    + ", ".join(issue.code for issue in issues)
                )
        except Exception as exc:
            self.last_pipeline_result = None
            return self._heuristic_after_search_fault(parsed, exc)

        self.public_knowledge = result.public_knowledge
        self._remember_search_intent(result)
        self.last_result = result.baseline
        self.last_pipeline_result = result
        self.last_fallback_trace = None
        baseline = result.baseline
        search = result.search
        resolution = baseline.incoming_intent_resolution
        return Decision(
            selected_indices=result.selected_indices,
            ranked_options=self._ranked_options(baseline),
            diagnostics={
                "policy": self.name,
                "version": result.version,
                "baseline_version": baseline.version,
                "selected_candidate_id": (
                    search.selected_candidate.candidate_id
                ),
                "heuristic_candidate_id": (
                    search.heuristic_baseline.candidate_id
                ),
                "search_outcome": search.trace.outcome.value,
                "search_override": (
                    search.selected_candidate.candidate_id
                    != search.heuristic_baseline.candidate_id
                ),
                "search_gate_reasons": search.gate.reason_codes,
                "search_trace_fingerprint": search.trace.fingerprint,
                "belief_supported": result.belief.is_supported,
                "belief_confidence": result.belief.summary.confidence,
                "sampled_worlds": len(result.worlds.worlds),
                "knowledge_fingerprint": (
                    result.public_knowledge.update_fingerprint
                ),
                "intent_status": (
                    resolution.status.value
                    if resolution is not None
                    else None
                ),
                "reason_codes": baseline.reason_codes,
            },
        )


__all__ = ["StrategicSearchPolicy"]
