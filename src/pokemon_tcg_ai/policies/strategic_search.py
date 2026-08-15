"""Runnable policy adapter for belief-conditioned bounded search."""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path

from ..heuristics.baseline import (
    CandidatePriorAdvisor,
    HeuristicBaselineConfig,
)
from ..heuristics.evaluator import LeafValueAdvisor
from ..heuristics.contracts import DeckProfile
from ..models import CardDefinition, PlayerIndex
from ..observation import ParsedObservation
from ..search.engine import SearchEngineConfig
from ..search.native import CtypesNativeSearchBackend, NativeSearchArena
from ..heuristics.candidates import prompt_fingerprint
from ..search.pipeline import SearchPipelineResult, run_search_pipeline
from ..search.trace import (
    FallbackTraceRecord,
    SearchDisposition,
    SearchOutcome,
)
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
    # Runtime search is on.  The gate remains so the search path can be taken
    # out of play without unwiring it: an instance may still set it False, and
    # the heuristic fallback below is then the behaviour.
    search_enabled = True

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
        # DeckProfile compilation dominates repeated world sampling.  This
        # cache is scoped to the policy's immutable definition index and is
        # never shared across matches or card catalogs.
        self.opponent_profile_cache: dict[
            str,
            tuple[DeckProfile | None, tuple[str, ...]],
        ] = {}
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
            definitions=cards,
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
        if not self.search_enabled:
            self.last_pipeline_result = None
            self.last_fallback_trace = None
            heuristic = super()._decide_heuristic(parsed)
            diagnostics = dict(heuristic.diagnostics)
            diagnostics["search_enabled"] = False
            return Decision(
                selected_indices=heuristic.selected_indices,
                ranked_options=heuristic.ranked_options,
                diagnostics=diagnostics,
            )
        try:
            return self._decide_with_search(parsed)
        except Exception as exc:
            self.last_pipeline_result = None
            return self._heuristic_after_search_fault(parsed, exc)

    def _decide_with_search(self, parsed: ParsedObservation) -> Decision:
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
            opponent_profile_cache=self.opponent_profile_cache,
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
            raise PolicyError("strategic search requires an actionable prompt")
        issues = prompt.validate_selection(result.selected_indices)
        if issues:
            raise PolicyError(
                "strategic search returned an invalid selection: "
                + ", ".join(issue.code for issue in issues)
            )

        baseline = result.baseline
        search = result.search
        chance = search.trace.candidate_chance_analysis
        if chance is None:
            raise PolicyError(
                "strategic search trace omitted candidate chance analysis"
            )
        belief_summary = result.belief.summary
        resolution = baseline.incoming_intent_resolution
        decision = Decision(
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
                "search_requested_horizon": (
                    search.route.requested_horizon.value
                ),
                "search_effective_horizon": (
                    search.route.effective_horizon.value
                ),
                "search_mode": search.route.mode.value,
                "search_route_reasons": search.route.reason_codes,
                "search_trace_fingerprint": search.trace.fingerprint,
                "analytic_chance_attempted": chance.attempted_count,
                "analytic_chance_succeeded": chance.certificate_count,
                "analytic_chance_rejected": chance.rejected_count,
                "analytic_chance_reordered_candidates": (
                    chance.reordered_candidate_count
                ),
                "analytic_chance_comparable_pairs": (
                    chance.comparable_pair_count
                ),
                "analytic_chance_dominance_pairs": (
                    chance.dominance_pair_count
                ),
                "analytic_chance_missing_certificate_barriers": (
                    chance.missing_certificate_barrier_count
                ),
                "analytic_chance_scope_mismatch_barriers": (
                    chance.scope_mismatch_barrier_count
                ),
                "analytic_chance_reason_codes": chance.reason_codes,
                "analytic_chance_rejection_reasons": tuple(
                    code
                    for candidate in chance.candidates
                    if candidate.disposition == SearchDisposition.NOT_EVALUATED
                    for code in candidate.reason_codes
                ),
                "analytic_chance_native_leaf_authority": (
                    chance.native_leaf_evidence_authority
                ),
                "analytic_chance_override_authority": (
                    chance.override_authority
                ),
                "belief_supported": result.belief.is_supported,
                "belief_confidence": belief_summary.confidence,
                "belief_health": belief_summary.belief_health,
                "belief_open_world_probability": (
                    belief_summary.open_world_probability
                ),
                "belief_exact_list_concentration": (
                    belief_summary.exact_list_concentration
                ),
                "belief_family_concentration": (
                    belief_summary.family_concentration
                ),
                "belief_archetype_concentration": (
                    belief_summary.archetype_concentration
                ),
                "belief_unresolved_open_world_probability": (
                    belief_summary.unresolved_open_world_probability
                ),
                "belief_normalized_entropy": (
                    belief_summary.normalized_entropy
                ),
                "sampled_worlds": len(result.worlds.worlds),
                "world_sample_weight": result.worlds.sample_weight,
                "world_represented_mass": result.worlds.represented_mass,
                "world_completed_mass": result.worlds.completed_mass,
                "world_validatable_mass": sum(
                    world.validation_mass for world in result.worlds.worlds
                ),
                "sampled_capability_concentration": (
                    result.worlds.capability_concentration
                ),
                "world_profile_validated_mass": (
                    result.worlds.opponent_profile_validated_mass
                ),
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
        self.public_knowledge = result.public_knowledge
        self._remember_search_intent(result)
        self.last_result = baseline
        self.last_pipeline_result = result
        self.last_fallback_trace = None
        return decision


__all__ = ["StrategicSearchPolicy"]
