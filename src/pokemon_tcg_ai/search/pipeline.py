"""End-to-end composition of heuristic, belief, worlds, and bounded search.

The lower-level modules deliberately remain independently testable.  This
module is the small runtime seam that makes their ordering explicit:

1. ingest the current public evidence exactly once;
2. condition the opponent-list posterior;
3. build the heuristic baseline with only a redacted belief summary;
4. sample one common world batch; and
5. let bounded search advise, never replace, the validated fallback path.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from ..heuristics.baseline import (
    CandidatePriorAdvisor,
    HeuristicBaselineConfig,
    HeuristicBaselineResult,
    run_heuristic_baseline,
)
from ..heuristics.contracts import DeckProfile
from ..heuristics.evaluator import LeafValueAdvisor
from ..heuristics.intent import ResolutionIntent
from ..heuristics.knowledge import PublicKnowledgeState
from ..models import CardDefinitionIndex, PlayerIndex
from ..observation import ParsedObservation
from .engine import (
    SearchEngine,
    SearchEngineConfig,
    SearchResult,
)
from .native import NativeSearchArena
from .posterior import BeliefState, OpponentPrior, condition_belief
from .worlds import WorldBatch, sample_determinized_worlds


SEARCH_PIPELINE_VERSION = "search-decision-pipeline.v1"


@dataclass(frozen=True, kw_only=True)
class SearchPipelineResult:
    """All inspectable products of one real root decision."""

    baseline: HeuristicBaselineResult
    belief: BeliefState
    worlds: WorldBatch
    search: SearchResult
    version: str = SEARCH_PIPELINE_VERSION

    @property
    def selected_indices(self) -> tuple[int, ...]:
        return self.search.selected_indices

    @property
    def public_knowledge(self) -> PublicKnowledgeState:
        return self.baseline.strategic_state.public_knowledge

    @property
    def outgoing_intent(self) -> ResolutionIntent | None:
        return self.search.outgoing_intent


def _validate_controlled_deck(
    own_deck: Sequence[int],
    profile: DeckProfile,
) -> tuple[int, ...]:
    materialized = tuple(own_deck)
    if Counter(materialized) != Counter(profile.card_counts):
        raise ValueError(
            "controlled deck does not match the supplied DeckProfile"
        )
    return materialized


def run_search_pipeline(
    parsed: ParsedObservation,
    *,
    definitions: CardDefinitionIndex,
    own_deck: Sequence[int],
    controlled_deck_profile: DeckProfile,
    root_player: PlayerIndex,
    opponent_prior: OpponentPrior,
    arena_factory: Callable[[], NativeSearchArena],
    public_knowledge: PublicKnowledgeState | None = None,
    incoming_intent: ResolutionIntent | None = None,
    baseline_config: HeuristicBaselineConfig | None = None,
    search_config: SearchEngineConfig | None = None,
    candidate_prior: CandidatePriorAdvisor | None = None,
    learned_value_advisor: LeafValueAdvisor | None = None,
    world_seed: int | None = None,
    trace_id: str | None = None,
) -> SearchPipelineResult:
    """Run one search-advised decision without exposing particles upstream.

    Unsupported evidence is represented by an unusable ``WorldBatch``.  The
    search gate then returns the already-validated heuristic selection.  This
    function raises only for malformed contracts or unexpected implementation
    failures; a policy adapter can catch those and retain its ordinary legal
    fallback.
    """

    snapshot = parsed.snapshot
    if snapshot is None:
        raise ValueError("search pipeline requires a parsed snapshot")
    if snapshot.decision_player_index != root_player:
        raise ValueError(
            "search pipeline root player must be the decision player"
        )
    deck = _validate_controlled_deck(
        own_deck,
        controlled_deck_profile,
    )
    settings = search_config or SearchEngineConfig()
    knowledge = (
        public_knowledge
        if public_knowledge is not None
        else PublicKnowledgeState.empty(
            "search-pipeline:"
            f"{int(root_player)}:"
            f"{controlled_deck_profile.deck_fingerprint[:16]}"
        )
    )
    updated_knowledge = knowledge.update(parsed)
    belief = condition_belief(
        snapshot=snapshot,
        own_deck=deck,
        own_player=root_player,
        prior=opponent_prior,
        public_knowledge=updated_knowledge,
    )
    baseline = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=controlled_deck_profile,
        root_player=root_player,
        public_knowledge=updated_knowledge,
        belief_summary=belief.summary,
        incoming_intent=incoming_intent,
        candidate_prior=candidate_prior,
        trace_id=trace_id,
        config=baseline_config,
    )
    worlds = sample_determinized_worlds(
        parsed,
        belief=belief,
        controlled_player=root_player,
        world_count=settings.budget.world_limit,
        seed=settings.seed if world_seed is None else world_seed,
        definitions=definitions.cards,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=controlled_deck_profile,
        root_player=root_player,
        arena_factory=arena_factory,
        config=settings,
        candidate_prior=candidate_prior,
        learned_value_advisor=learned_value_advisor,
    )
    search = engine.search(
        parsed,
        baseline=baseline,
        worlds=worlds,
    )
    return SearchPipelineResult(
        baseline=baseline,
        belief=belief,
        worlds=worlds,
        search=search,
    )


__all__ = [
    "SEARCH_PIPELINE_VERSION",
    "SearchPipelineResult",
    "run_search_pipeline",
]
