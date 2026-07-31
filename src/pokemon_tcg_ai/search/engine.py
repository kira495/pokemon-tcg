"""World-major bounded search over the reusable heuristic baseline."""

from __future__ import annotations

import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, replace

from ..events import CoinEvent
from ..heuristics.baseline import (
    CandidatePriorAdvisor,
    HEURISTIC_BASELINE_VERSION,
    HeuristicBaselineConfig,
    HeuristicBaselineResult,
    run_heuristic_baseline,
)
from ..heuristics.candidates import (
    CandidateSelection,
    retain_role_diverse,
)
from ..heuristics.contracts import (
    CONFIDENCE_POLICY_VERSION,
    DeckProfile,
)
from ..heuristics.evaluator import (
    EVALUATOR_VERSION,
    LeafValueAdvisor,
    evaluate_leaf,
)
from ..heuristics.intent import (
    ContingentRecommendation,
    ResolutionIntent,
    create_resolution_intent,
)
from ..heuristics.knowledge import (
    RESOURCE_LEDGER_VERSION,
    PublicKnowledgeState,
)
from ..heuristics.oracles import (
    ORACLE_VERSION,
    OracleStatus,
    successor_wins_oracle,
    terminal_result_oracle,
)
from ..heuristics.plans import PLANNER_VERSION
from ..heuristics.roles import MECHANIC_ONTOLOGY_VERSION
from ..heuristics.strategic_state import (
    STRATEGIC_STATE_VERSION,
    build_strategic_state,
)
from ..models import CardDefinitionIndex, PlayerIndex
from ..observation import ObservationIssueSeverity, ParsedObservation
from .aggregate import (
    AGGREGATION_VERSION,
    CandidateWorldResult,
    OverrideDecision,
    OverrideGateConfig,
    OverrideStatus,
    WorldEvaluationRound,
    aggregate_candidate_estimates,
    choose_override,
)
from .boundaries import BoundaryKind, BoundaryTracker, SearchHorizon
from .native import (
    NativeSearchArena,
    NativeSearchError,
    NativeSearchErrorCategory,
    NativeSearchNode,
)
from .rollout import (
    ROLLOUT_POLICY_VERSION,
    ContinuationPolicyKind,
    OpponentMixtureConfig,
    choose_continuation,
)
from .trace import (
    BudgetConfig,
    BudgetUsage,
    CandidateTrace,
    EstimateTrace,
    LeafTrace,
    NativeFailureTrace,
    SearchOutcome,
    SearchTrace,
    world_summary,
)
from .worlds import DeterminizedWorld, WorldBatch


SEARCH_ENGINE_VERSION = "world-major-search.v3"
SEARCH_GATE_VERSION = "search-gate.v1"


class SearchBudgetExceeded(RuntimeError):
    """Raised only between native calls when a bounded budget is exhausted."""


class _CandidateDepthExhausted(RuntimeError):
    """One rollout hit its prompt-depth cap.

    This is a candidate-scoped fault handled by the paired intersections; it
    must never abort the remaining candidates or worlds.
    """


# Native error categories raised by wrapper-local validation before any CABT
# call; the arena remains open, so the failure is candidate/world-scoped and
# is recorded and excluded rather than aborting the search.
_CANDIDATE_SCOPED_NATIVE_CATEGORIES = frozenset(
    {
        NativeSearchErrorCategory.INVALID_SELECTION,
        NativeSearchErrorCategory.TERMINAL_PARENT,
    }
)
_WORLD_SCOPED_NATIVE_CATEGORIES = frozenset(
    {
        NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
    }
)


@dataclass(frozen=True, kw_only=True)
class SearchGateDecision:
    should_search: bool
    reason_codes: tuple[str, ...]
    version: str = SEARCH_GATE_VERSION


@dataclass(frozen=True, kw_only=True)
class SearchEngineConfig:
    budget: BudgetConfig = BudgetConfig(
        wall_time_seconds=1.0,
        native_step_limit=256,
        world_limit=8,
        candidate_limit=8,
        prompt_depth_limit=32,
    )
    horizon: SearchHorizon = SearchHorizon.COMPLETE_OWN_TURN
    override_gate: OverrideGateConfig = OverrideGateConfig()
    continuation_baseline: HeuristicBaselineConfig = (
        HeuristicBaselineConfig(retention_limit=12)
    )
    own_continuation: ContinuationPolicyKind = (
        ContinuationPolicyKind.HEURISTIC
    )
    opponent_continuation: ContinuationPolicyKind = (
        ContinuationPolicyKind.OPPONENT_MIXTURE
    )
    opponent_mixture: OpponentMixtureConfig = OpponentMixtureConfig()
    manual_coin: bool = False
    prefer_learned_value: bool = False
    seed: int = 0
    minimum_representation_confidence: float = 0.50
    protected_fallback_seconds: float = 0.01
    version: str = SEARCH_ENGINE_VERSION

    def __post_init__(self) -> None:
        budget = self.budget
        if budget.wall_time_seconds <= 0:
            raise ValueError("search wall-time budget must be positive")
        for name in (
            "native_step_limit",
            "world_limit",
            "candidate_limit",
            "prompt_depth_limit",
        ):
            value = getattr(budget, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{name} must be a positive integer")
        if not 0.0 <= self.minimum_representation_confidence <= 1.0:
            raise ValueError(
                "minimum_representation_confidence must be in [0, 1]"
            )
        if not 0.0 <= self.protected_fallback_seconds < budget.wall_time_seconds:
            raise ValueError(
                "protected_fallback_seconds must be nonnegative and below "
                "the wall-time budget"
            )
        if self.manual_coin:
            # Chance-node branching for coin prompts is not implemented:
            # every rollout reaching a coin prompt would fail in every
            # world, silently degrading search.  Reject the flag until the
            # documented chance-branching experiment exists.
            raise ValueError(
                "manual_coin=True requires explicit chance-node branching, "
                "which is not implemented; use manual_coin=False"
            )


@dataclass(frozen=True, kw_only=True)
class ContinuationRecord:
    world_id: str
    root_candidate_id: str
    depth: int
    actor: PlayerIndex
    candidate: CandidateSelection


@dataclass(frozen=True, kw_only=True)
class SearchResult:
    selected_candidate: CandidateSelection
    heuristic_baseline: CandidateSelection
    emergency_fallback: CandidateSelection
    gate: SearchGateDecision
    rounds: tuple[WorldEvaluationRound, ...]
    override_decision: OverrideDecision | None
    outgoing_intent: ResolutionIntent | None
    trace: SearchTrace
    version: str = SEARCH_ENGINE_VERSION

    @property
    def selected_indices(self) -> tuple[int, ...]:
        return self.selected_candidate.selected_indices


@dataclass
class _MutableUsage:
    native_steps: int = 0
    worlds_started: int = 0
    worlds_completed: int = 0
    candidates_started: int = 0
    candidates_completed: int = 0
    peak_live_nodes: int = 0
    prompt_depth: int = 0
    resolution_segments: int = 0
    strategic_boundaries: int = 0


@dataclass(frozen=True, kw_only=True)
class _RolloutEvaluation:
    result: CandidateWorldResult
    continuations: tuple[ContinuationRecord, ...] = ()


class SearchEngine:
    """One dependency-injected search executor for one controlled deck."""

    def __init__(
        self,
        *,
        definitions: CardDefinitionIndex,
        controlled_deck_profile: DeckProfile,
        root_player: PlayerIndex,
        arena_factory: Callable[[], NativeSearchArena],
        config: SearchEngineConfig | None = None,
        candidate_prior: CandidatePriorAdvisor | None = None,
        learned_value_advisor: LeafValueAdvisor | None = None,
    ) -> None:
        self.definitions = definitions
        self.controlled_deck_profile = controlled_deck_profile
        self.root_player = root_player
        self.arena_factory = arena_factory
        self.config = config or SearchEngineConfig()
        self.candidate_prior = candidate_prior
        self.learned_value_advisor = learned_value_advisor

    def gate(
        self,
        baseline: HeuristicBaselineResult,
        worlds: WorldBatch,
    ) -> SearchGateDecision:
        reasons: list[str] = []
        if len(baseline.retained_candidates) < 2:
            reasons.append("single_legal_candidate")
        if (
            baseline.selected_assessment.hard_classification.value
            == "forced"
        ):
            reasons.append("heuristic_or_intent_forced")
        if not worlds.is_usable:
            reasons.append("world_batch_unusable")
        if not worlds.worlds:
            reasons.append("world_batch_empty")
        if any(
            issue.severity == ObservationIssueSeverity.ERROR
            for issue in baseline.strategic_state.observation.issues
        ):
            reasons.append("representation_error")
        representation_confidences = tuple(
            candidate.generation_confidence
            for candidate in baseline.retained_candidates
        )
        representation_confidence = (
            min(representation_confidences)
            if representation_confidences
            else 0.0
        )
        if (
            representation_confidence
            < self.config.minimum_representation_confidence
        ):
            reasons.append("representation_confidence_below_gate")
        return SearchGateDecision(
            should_search=not reasons,
            reason_codes=tuple(sorted(set(reasons)))
            if reasons
            else ("search_impact_and_health_gate_passed",),
        )

    def _candidate_subset(
        self,
        baseline: HeuristicBaselineResult,
    ) -> tuple[CandidateSelection, ...]:
        candidates = baseline.retained_candidates
        if len(candidates) <= self.config.budget.candidate_limit:
            return candidates
        scores = {
            assessment.candidate.candidate_id: assessment.total_score
            for assessment in baseline.assessments
        }
        protected = {
            baseline.selected_candidate.candidate_id,
            baseline.emergency_fallback.candidate_id,
            *(
                candidate.candidate_id
                for candidate in candidates
                if candidate.unknown_semantics
            ),
        }
        retained, _ = retain_role_diverse(
            candidates,
            limit=self.config.budget.candidate_limit,
            fallback_candidate_id=baseline.emergency_fallback.candidate_id,
            score_by_candidate_id=scores,
            protected_candidate_ids=protected,
        )
        if len(retained) > self.config.budget.candidate_limit:
            return ()
        return retained

    def _check_budget(
        self,
        *,
        started: float,
        usage: _MutableUsage,
    ) -> None:
        elapsed = time.monotonic() - started
        if (
            elapsed
            >= self.config.budget.wall_time_seconds
            - self.config.protected_fallback_seconds
        ):
            raise SearchBudgetExceeded("wall_time_budget_exhausted")
        if usage.native_steps >= self.config.budget.native_step_limit:
            raise SearchBudgetExceeded("native_step_budget_exhausted")

    @staticmethod
    def _track_peak(
        arena: NativeSearchArena,
        usage: _MutableUsage,
    ) -> None:
        usage.peak_live_nodes = max(
            usage.peak_live_nodes,
            arena.live_node_count,
        )

    def _native_begin(
        self,
        arena: NativeSearchArena,
        parsed: ParsedObservation,
        world: DeterminizedWorld,
        *,
        started: float,
        usage: _MutableUsage,
    ) -> NativeSearchNode:
        self._check_budget(started=started, usage=usage)
        usage.native_steps += 1
        node = arena.begin(
            parsed,
            world,
            manual_coin=self.config.manual_coin,
        )
        self._track_peak(arena, usage)
        return node

    def _native_step(
        self,
        arena: NativeSearchArena,
        parent: NativeSearchNode,
        selected_indices: Sequence[int],
        *,
        started: float,
        usage: _MutableUsage,
    ) -> NativeSearchNode:
        self._check_budget(started=started, usage=usage)
        usage.native_steps += 1
        node = arena.step(parent, selected_indices)
        self._track_peak(arena, usage)
        return node

    def _actor_profile(
        self,
        parsed: ParsedObservation,
        world: DeterminizedWorld,
    ) -> DeckProfile | None:
        snapshot = parsed.snapshot
        if snapshot is None or snapshot.decision_player_index is None:
            return None
        if snapshot.decision_player_index == self.root_player:
            return self.controlled_deck_profile
        return world.opponent_deck_profile

    def _evaluate_candidate(
        self,
        arena: NativeSearchArena,
        root: NativeSearchNode,
        candidate: CandidateSelection,
        world: DeterminizedWorld,
        baseline: HeuristicBaselineResult,
        *,
        started: float,
        usage: _MutableUsage,
        execution_ordinal: int,
    ) -> _RolloutEvaluation:
        candidate_started = time.monotonic()
        usage.candidates_started += 1
        child: NativeSearchNode | None = None
        current: NativeSearchNode | None = None
        continuations: list[ContinuationRecord] = []
        branch_knowledge_by_actor = {
            self.root_player: baseline.strategic_state.public_knowledge,
        }

        def knowledge_for(actor: PlayerIndex) -> PublicKnowledgeState:
            existing = branch_knowledge_by_actor.get(actor)
            if existing is not None:
                return existing
            created = PublicKnowledgeState.empty(
                (
                    f"{baseline.strategic_state.public_knowledge.match_identity}"
                    f":search:{world.world_id}:observer:{int(actor)}"
                )
            )
            branch_knowledge_by_actor[actor] = created
            return created

        random_events = 0
        tracker = BoundaryTracker(
            root=root.parsed_observation,
            root_player=self.root_player,
            horizon=self.config.horizon,
            prompt_cap=min(
                self.config.budget.prompt_depth_limit,
                32,
            ),
        )
        try:
            child = self._native_step(
                arena,
                root,
                candidate.selected_indices,
                started=started,
                usage=usage,
            )
            current = child
            immediate_win = successor_wins_oracle(
                child.parsed_observation,
                root_player=self.root_player,
            )
            immediate_terminal = terminal_result_oracle(
                child.parsed_observation,
                root_player=self.root_player,
            )
            tactical_oracle_fact: str | None = None
            if immediate_win.status == OracleStatus.PROVEN_TRUE:
                tactical_oracle_fact = immediate_win.fact
            elif immediate_terminal.status == OracleStatus.PROVEN_TRUE:
                payload = immediate_terminal.value
                outcome = (
                    payload.get("outcome")
                    if isinstance(payload, Mapping)
                    else None
                )
                tactical_oracle_fact = (
                    f"immediate_terminal_{outcome}"
                    if outcome is not None
                    else "immediate_terminal_result"
                )
            depth = 1
            while True:
                usage.prompt_depth = max(usage.prompt_depth, depth)
                random_events += sum(
                    isinstance(event, CoinEvent)
                    for event in current.parsed_observation.events
                )
                boundary = tracker.observe(current.parsed_observation)
                if boundary.kind == BoundaryKind.PROMPT_CAP:
                    raise _CandidateDepthExhausted(
                        "candidate_prompt_depth_exhausted"
                    )
                if boundary.reached:
                    usage.strategic_boundaries += 1
                    leaf_snapshot = current.parsed_observation.snapshot
                    leaf_observer = (
                        leaf_snapshot.view_player_index
                        if leaf_snapshot is not None
                        else self.root_player
                    )
                    actor_profile = self._actor_profile(
                        current.parsed_observation,
                        world,
                    )
                    state = build_strategic_state(
                        current.parsed_observation,
                        definitions=self.definitions,
                        controlled_deck_profile=(
                            self.controlled_deck_profile
                        ),
                        root_player=self.root_player,
                        public_knowledge=knowledge_for(leaf_observer),
                        actor_deck_profile=actor_profile,
                        opponent_deck_profile=(
                            world.opponent_deck_profile
                        ),
                        belief_summary=(
                            baseline.strategic_state.belief_summary
                        ),
                    )
                    leaf = evaluate_leaf(
                        state,
                        boundary=boundary.kind.value,
                        learned_model=self.learned_value_advisor,
                        prefer_learned=(
                            self.config.prefer_learned_value
                        ),
                    )
                    usage.candidates_completed += 1
                    return _RolloutEvaluation(
                        result=CandidateWorldResult(
                            candidate_id=candidate.candidate_id,
                            world_id=world.world_id,
                            posterior_weight=world.posterior_weight,
                            utility=leaf.utility,
                            leaf_confidence=leaf.overall_confidence,
                            terminal_result=leaf.terminal_result,
                            latency_seconds=(
                                time.monotonic() - candidate_started
                            ),
                            random_event_count=random_events,
                            tactical_oracle_fact=tactical_oracle_fact,
                        ),
                        continuations=tuple(continuations),
                    )

                if depth >= self.config.budget.prompt_depth_limit:
                    raise _CandidateDepthExhausted(
                        "candidate_prompt_depth_exhausted"
                    )
                snapshot = current.parsed_observation.snapshot
                actor = (
                    snapshot.decision_player_index
                    if snapshot is not None
                    else None
                )
                if actor is None:
                    raise ValueError(
                        "continuation decision player is unknown"
                    )
                actor_knowledge = knowledge_for(actor)
                actor_profile = self._actor_profile(
                    current.parsed_observation,
                    world,
                )
                if actor_profile is None:
                    raise ValueError(
                        "continuation actor deck profile is unknown"
                    )
                continuation = run_heuristic_baseline(
                    current.parsed_observation,
                    definitions=self.definitions,
                    controlled_deck_profile=actor_profile,
                    root_player=actor,
                    public_knowledge=actor_knowledge,
                    actor_deck_profile=actor_profile,
                    opponent_deck_profile=None,
                    belief_summary=(
                        baseline.strategic_state.belief_summary
                        if actor == self.root_player
                        else None
                    ),
                    config=self.config.continuation_baseline,
                    candidate_prior=self.candidate_prior,
                )
                branch_knowledge_by_actor[actor] = (
                    continuation.strategic_state.public_knowledge
                )
                policy_kind = (
                    self.config.own_continuation
                    if actor == self.root_player
                    else self.config.opponent_continuation
                )
                decision = choose_continuation(
                    current.parsed_observation,
                    continuation.retained_candidates,
                    continuation.assessments,
                    fallback_candidate_id=(
                        continuation.emergency_fallback.candidate_id
                    ),
                    policy_kind=policy_kind,
                    seed=(
                        self.config.seed
                        + execution_ordinal * 104729
                        + depth
                    ),
                    opponent_mixture=self.config.opponent_mixture,
                )
                if decision.is_chance_prompt or decision.candidate is None:
                    raise ValueError(
                        "manual_coin_chance_node_requires_explicit_branching"
                    )
                if actor == self.root_player:
                    continuations.append(
                        ContinuationRecord(
                            world_id=world.world_id,
                            root_candidate_id=candidate.candidate_id,
                            depth=depth,
                            actor=actor,
                            candidate=decision.candidate,
                        )
                    )
                usage.resolution_segments += 1
                next_node = self._native_step(
                    arena,
                    current,
                    decision.candidate.selected_indices,
                    started=started,
                    usage=usage,
                )
                arena.release(current)
                current = next_node
                depth += 1
        finally:
            if (
                current is not None
                and current is not root
                and not current.released
                and not arena.closed
            ):
                arena.release(current)

    @staticmethod
    def _rotated(
        candidates: tuple[CandidateSelection, ...],
        world_index: int,
    ) -> tuple[CandidateSelection, ...]:
        if not candidates:
            return ()
        offset = world_index % len(candidates)
        return candidates[offset:] + candidates[:offset]

    @staticmethod
    def _intent_for_chosen_root(
        parsed: ParsedObservation,
        baseline: HeuristicBaselineResult,
        chosen: CandidateSelection,
    ) -> ResolutionIntent | None:
        if (
            chosen.candidate_id
            == baseline.selected_candidate.candidate_id
        ):
            return baseline.outgoing_intent
        annotation = next(
            (
                item
                for item in baseline.annotations
                if item.candidate_id == chosen.candidate_id
            ),
            None,
        )
        assessment = next(
            (
                item
                for item in baseline.assessments
                if item.candidate.candidate_id == chosen.candidate_id
            ),
            None,
        )
        if annotation is None:
            return None
        return create_resolution_intent(
            parsed,
            chosen,
            root_trace_id=f"search-root:{chosen.candidate_id}",
            chosen_plan_ids=annotation.plans_enabled,
            obligations_to_complete=annotation.obligations_completed,
            obligations_to_preserve=annotation.obligations_preserved,
            role_targets=annotation.role_tags,
            confidence=min(
                chosen.generation_confidence,
                assessment.confidence
                if assessment is not None
                else annotation.confidence,
            ),
        )

    @staticmethod
    def _strategy_safe_intent(
        intent: ResolutionIntent | None,
        *,
        chosen_candidate_id: str,
        records: Sequence[ContinuationRecord],
        required_world_ids: frozenset[str],
        valid_world_ids: frozenset[str],
    ) -> ResolutionIntent | None:
        if (
            intent is None
            or not required_world_ids
            or valid_world_ids != required_world_ids
        ):
            return intent
        first_by_world: dict[str, ContinuationRecord] = {}
        for record in records:
            if (
                record.root_candidate_id == chosen_candidate_id
                and record.world_id in required_world_ids
            ):
                existing = first_by_world.get(record.world_id)
                if existing is None or record.depth < existing.depth:
                    first_by_world[record.world_id] = record
        if set(first_by_world) != set(required_world_ids):
            return intent
        choices = tuple(first_by_world[world_id] for world_id in sorted(first_by_world))
        signatures = {
            (
                choice.candidate.role_tags,
                choice.candidate.subject_references,
                choice.candidate.target_references,
                choice.candidate.source_components,
            )
            for choice in choices
        }
        if len(signatures) != 1:
            return intent
        candidate = choices[0].candidate
        if intent.source_component not in candidate.source_components:
            return intent
        recommendation = ContingentRecommendation(
            source_component=intent.source_component,
            role_tags=candidate.role_tags,
            subject_references=candidate.subject_references,
            target_references=candidate.target_references,
            branch_consensus=True,
            confidence=min(
                intent.confidence,
                candidate.generation_confidence,
            ),
            evidence=(
                "all_valid_common_worlds_agree",
                f"worlds={len(required_world_ids)}",
            ),
        )
        return replace(
            intent,
            contingent_recommendations=(recommendation,),
            confidence=min(intent.confidence, recommendation.confidence),
        )

    def _trace(
        self,
        *,
        baseline: HeuristicBaselineResult,
        worlds: WorldBatch,
        candidates: tuple[CandidateSelection, ...],
        gate: SearchGateDecision,
        rounds: tuple[WorldEvaluationRound, ...],
        override: OverrideDecision | None,
        chosen: CandidateSelection,
        outgoing_intent: ResolutionIntent | None,
        failures: tuple[NativeFailureTrace, ...],
        schedule: tuple[str, ...],
        usage: _MutableUsage,
        elapsed: float,
        outcome: SearchOutcome,
        fallback_reason: tuple[str, ...] = (),
    ) -> SearchTrace:
        assessment_by_id = {
            assessment.candidate.candidate_id: assessment
            for assessment in baseline.assessments
        }
        results = tuple(
            result for round_ in rounds for result in round_.results
        )
        estimates = (
            override.estimates if override is not None else ()
        )
        prompt = baseline.strategic_state.observation.actionable_prompt
        links = baseline.strategic_state.observation.definition_links
        representation = (
            ("catalog", str(links.catalog_fingerprint)),
            ("definitions", str(links.definition_fingerprint)),
            ("links", str(links.link_fingerprint)),
            (
                "protocol",
                str(prompt.protocol_fingerprint) if prompt is not None else "",
            ),
        )
        override_config = tuple(
            sorted(asdict(self.config.override_gate).items())
        )
        return SearchTrace(
            root_observation_fingerprint=(
                baseline.generation_report.prompt_fingerprint
            ),
            representation_fingerprints=representation,
            deck_profile_fingerprint=(
                self.controlled_deck_profile.profile_fingerprint
            ),
            strategic_state_fingerprint=(
                baseline.strategic_state.fingerprint
            ),
            public_knowledge_fingerprint=(
                baseline.strategic_state.public_knowledge.update_fingerprint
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
            budget_config=self.config.budget,
            aggregation_config=(
                ("aggregation_version", AGGREGATION_VERSION),
                ("engine_version", self.config.version),
                ("horizon", self.config.horizon.value),
                ("manual_coin", self.config.manual_coin),
                (
                    "prefer_learned_value",
                    self.config.prefer_learned_value,
                ),
                ("own_continuation", self.config.own_continuation.value),
                (
                    "opponent_continuation",
                    self.config.opponent_continuation.value,
                ),
                ("rollout_policy_version", ROLLOUT_POLICY_VERSION),
                (
                    "opponent_mixture_version",
                    self.config.opponent_mixture.version,
                ),
                (
                    "opponent_tactical_weight",
                    self.config.opponent_mixture.tactical_weight,
                ),
                (
                    "opponent_best_heuristic_weight",
                    self.config.opponent_mixture.best_heuristic_weight,
                ),
                (
                    "opponent_alternative_weight",
                    self.config.opponent_mixture.alternative_weight,
                ),
                (
                    "opponent_top_alternatives",
                    self.config.opponent_mixture.top_alternatives,
                ),
            ),
            override_gate_config=override_config,
            confidence_policy_version=CONFIDENCE_POLICY_VERSION,
            evaluation_schedule=schedule,
            heuristic_baseline=baseline.selected_candidate.candidate_id,
            emergency_legal_fallback=(
                baseline.emergency_fallback.candidate_id
            ),
            incoming_resolution_intent=(
                baseline.incoming_intent_resolution.active_intent.segment_id
                if baseline.incoming_intent_resolution is not None
                and baseline.incoming_intent_resolution.active_intent
                is not None
                else None
            ),
            candidates=tuple(
                CandidateTrace(
                    candidate_id=candidate.candidate_id,
                    selected_indices=candidate.selected_indices,
                    role_tags=candidate.role_tags,
                    heuristic_score=assessment_by_id[
                        candidate.candidate_id
                    ].total_score,
                    heuristic_confidence=assessment_by_id[
                        candidate.candidate_id
                    ].confidence,
                    unknown_semantics=candidate.unknown_semantics,
                    reason_codes=assessment_by_id[
                        candidate.candidate_id
                    ].reason_codes,
                )
                for candidate in candidates
            ),
            sampled_world_summaries=tuple(
                world_summary(world)
                for world in worlds.worlds[
                    : self.config.budget.world_limit
                ]
            ),
            native_failures=failures,
            random_event_summaries=tuple(
                (
                    f"{result.world_id}:{result.candidate_id}",
                    result.random_event_count,
                )
                for result in results
            ),
            leaf_evaluations=tuple(
                LeafTrace(
                    world_id=result.world_id,
                    candidate_id=result.candidate_id,
                    utility=result.utility,
                    confidence=result.leaf_confidence,
                    terminal_result=result.terminal_result,
                    evaluator_version=EVALUATOR_VERSION,
                    failure_code=result.failure_code,
                    tactical_oracle_fact=result.tactical_oracle_fact,
                )
                for result in results
            ),
            candidate_estimates=tuple(
                EstimateTrace(
                    candidate_id=estimate.candidate_id,
                    paired_worlds=estimate.paired_worlds,
                    paired_weight_covered=(
                        estimate.paired_posterior_weight_covered
                    ),
                    paired_effective_sample_size=(
                        estimate.paired_effective_sample_size
                    ),
                    weighted_mean=estimate.weighted_mean,
                    lower_quantile=estimate.lower_quantile,
                    paired_delta_mean=(
                        estimate.paired_delta.weighted_mean
                        if estimate.paired_delta is not None
                        else None
                    ),
                    uncertainty_lower_bound=(
                        estimate.paired_delta.uncertainty_lower_bound
                        if estimate.paired_delta is not None
                        else None
                    ),
                    paired_terminal_loss_rate=(
                        estimate.paired_terminal_loss_rate
                    ),
                    paired_baseline_terminal_loss_rate=(
                        estimate.paired_baseline_terminal_loss_rate
                    ),
                    paired_leaf_confidence=(
                        estimate.paired_leaf_confidence
                    ),
                )
                for estimate in estimates
            ),
            chosen_candidate=chosen.candidate_id,
            outgoing_resolution_intent=(
                outgoing_intent.segment_id
                if outgoing_intent is not None
                else None
            ),
            continuation_status=(
                baseline.incoming_intent_resolution.status.value
                if baseline.incoming_intent_resolution is not None
                else None
            ),
            override_reason=(
                override.reason_codes
                if override is not None
                else gate.reason_codes
            ),
            fallback_reason=fallback_reason,
            outcome=outcome,
            budget_usage=BudgetUsage(
                wall_time_seconds=elapsed,
                native_steps=usage.native_steps,
                worlds_started=usage.worlds_started,
                worlds_completed=usage.worlds_completed,
                candidates_started=usage.candidates_started,
                candidates_completed=usage.candidates_completed,
                peak_live_nodes=usage.peak_live_nodes,
                prompt_depth=usage.prompt_depth,
                resolution_segments=usage.resolution_segments,
                strategic_boundaries=usage.strategic_boundaries,
            ),
            elapsed_seconds=elapsed,
        )

    def search(
        self,
        parsed: ParsedObservation,
        *,
        baseline: HeuristicBaselineResult,
        worlds: WorldBatch,
    ) -> SearchResult:
        """Search common worlds and override only on paired evidence."""

        started = time.monotonic()
        usage = _MutableUsage()
        gate = self.gate(baseline, worlds)
        candidates = self._candidate_subset(baseline)
        if not candidates:
            gate = SearchGateDecision(
                should_search=False,
                reason_codes=("protected_candidate_set_exceeds_budget",),
            )
        baseline_id = baseline.selected_candidate.candidate_id
        if candidates and baseline_id not in {
            candidate.candidate_id for candidate in candidates
        }:
            raise ValueError("search candidate set omitted heuristic baseline")
        if not gate.should_search:
            elapsed = time.monotonic() - started
            skip_outcome = (
                SearchOutcome.ORACLE_FORCED
                if "heuristic_or_intent_forced" in gate.reason_codes
                else SearchOutcome.SEARCH_SKIPPED
            )
            trace = self._trace(
                baseline=baseline,
                worlds=worlds,
                candidates=candidates,
                gate=gate,
                rounds=(),
                override=None,
                chosen=baseline.selected_candidate,
                outgoing_intent=baseline.outgoing_intent,
                failures=(),
                schedule=(),
                usage=usage,
                elapsed=elapsed,
                outcome=skip_outcome,
            )
            return SearchResult(
                selected_candidate=baseline.selected_candidate,
                heuristic_baseline=baseline.selected_candidate,
                emergency_fallback=baseline.emergency_fallback,
                gate=gate,
                rounds=(),
                override_decision=None,
                outgoing_intent=baseline.outgoing_intent,
                trace=trace,
            )

        rounds: list[WorldEvaluationRound] = []
        failures: list[NativeFailureTrace] = []
        schedule: list[str] = []
        continuation_records: list[ContinuationRecord] = []
        systemic_fault = False
        timed_out = False
        arena: NativeSearchArena | None = None
        try:
            arena = self.arena_factory()
            for world_index, world in enumerate(
                worlds.worlds[: self.config.budget.world_limit]
            ):
                usage.worlds_started += 1
                results: list[CandidateWorldResult] = []
                round_diagnostics: list[str] = []
                root: NativeSearchNode | None = None
                try:
                    root = self._native_begin(
                        arena,
                        parsed,
                        world,
                        started=started,
                        usage=usage,
                    )
                    ordered = self._rotated(candidates, world_index)
                    for candidate_index, candidate in enumerate(ordered):
                        schedule.append(
                            f"{world.world_id}:{candidate.candidate_id}"
                        )
                        execution_ordinal = (
                            world_index * len(candidates) + candidate_index
                        )
                        try:
                            evaluated = self._evaluate_candidate(
                                arena,
                                root,
                                candidate,
                                world,
                                baseline,
                                started=started,
                                usage=usage,
                                execution_ordinal=execution_ordinal,
                            )
                            results.append(evaluated.result)
                            continuation_records.extend(
                                evaluated.continuations
                            )
                        except SearchBudgetExceeded:
                            timed_out = True
                            round_diagnostics.append(
                                "incomplete_round_budget_exhausted"
                            )
                            raise
                        except _CandidateDepthExhausted as exc:
                            usage.candidates_completed += 1
                            code = "candidate_prompt_depth_exhausted"
                            results.append(
                                CandidateWorldResult(
                                    candidate_id=candidate.candidate_id,
                                    world_id=world.world_id,
                                    posterior_weight=(
                                        world.posterior_weight
                                    ),
                                    utility=None,
                                    leaf_confidence=0.0,
                                    terminal_result=None,
                                    latency_seconds=0.0,
                                    failure_code=code,
                                )
                            )
                            failures.append(
                                NativeFailureTrace(
                                    category=code,
                                    world_id=world.world_id,
                                    candidate_id=candidate.candidate_id,
                                    native_code=None,
                                    diagnostic=str(exc),
                                )
                            )
                        except NativeSearchError as exc:
                            if (
                                arena.closed
                                or exc.category
                                not in _CANDIDATE_SCOPED_NATIVE_CATEGORIES
                            ):
                                raise
                            usage.candidates_completed += 1
                            code = (
                                "candidate_native_failure:"
                                f"{exc.category.value}"
                            )
                            results.append(
                                CandidateWorldResult(
                                    candidate_id=candidate.candidate_id,
                                    world_id=world.world_id,
                                    posterior_weight=(
                                        world.posterior_weight
                                    ),
                                    utility=None,
                                    leaf_confidence=0.0,
                                    terminal_result=None,
                                    latency_seconds=0.0,
                                    failure_code=code,
                                )
                            )
                            failures.append(
                                NativeFailureTrace(
                                    category=exc.category.value,
                                    world_id=world.world_id,
                                    candidate_id=candidate.candidate_id,
                                    native_code=exc.native_code,
                                    diagnostic=str(exc),
                                )
                            )
                        except Exception as exc:
                            usage.candidates_completed += 1
                            code = (
                                "candidate_rollout_failure:"
                                f"{type(exc).__name__}"
                            )
                            results.append(
                                CandidateWorldResult(
                                    candidate_id=candidate.candidate_id,
                                    world_id=world.world_id,
                                    posterior_weight=(
                                        world.posterior_weight
                                    ),
                                    utility=None,
                                    leaf_confidence=0.0,
                                    terminal_result=None,
                                    latency_seconds=0.0,
                                    failure_code=code,
                                )
                            )
                            failures.append(
                                NativeFailureTrace(
                                    category=code,
                                    world_id=world.world_id,
                                    candidate_id=candidate.candidate_id,
                                    native_code=None,
                                    diagnostic=str(exc),
                                )
                            )
                    complete = len(results) == len(candidates)
                    if complete:
                        usage.worlds_completed += 1
                    rounds.append(
                        WorldEvaluationRound(
                            world_id=world.world_id,
                            posterior_weight=world.posterior_weight,
                            results=tuple(results),
                            complete=complete,
                            diagnostics=tuple(round_diagnostics),
                        )
                    )
                except SearchBudgetExceeded:
                    rounds.append(
                        WorldEvaluationRound(
                            world_id=world.world_id,
                            posterior_weight=world.posterior_weight,
                            results=tuple(results),
                            complete=False,
                            diagnostics=tuple(round_diagnostics)
                            or ("incomplete_round_budget_exhausted",),
                        )
                    )
                    break
                except NativeSearchError as exc:
                    world_scoped = (
                        not arena.closed
                        and exc.category in _WORLD_SCOPED_NATIVE_CATEGORIES
                    )
                    failures.append(
                        NativeFailureTrace(
                            category=exc.category.value,
                            world_id=world.world_id,
                            candidate_id=None,
                            native_code=exc.native_code,
                            diagnostic=str(exc),
                        )
                    )
                    rounds.append(
                        WorldEvaluationRound(
                            world_id=world.world_id,
                            posterior_weight=world.posterior_weight,
                            results=tuple(results),
                            complete=False,
                            diagnostics=(
                                (f"world_excluded:{exc.category.value}",)
                                if world_scoped
                                else ("systemic_native_fault",)
                            ),
                        )
                    )
                    if world_scoped:
                        # One malformed sampled world is recorded and
                        # excluded; the arena is untouched, so the
                        # remaining worlds still evaluate.
                        continue
                    systemic_fault = True
                    break
                finally:
                    if (
                        root is not None
                        and not root.released
                        and not arena.closed
                    ):
                        arena.release(root)
        except Exception as exc:
            systemic_fault = True
            failures.append(
                NativeFailureTrace(
                    category="search_engine_exception",
                    world_id=None,
                    candidate_id=None,
                    native_code=None,
                    diagnostic=f"{type(exc).__name__}: {exc}",
                )
            )
        finally:
            if arena is not None and not arena.closed:
                try:
                    arena.close()
                except NativeSearchError as exc:
                    systemic_fault = True
                    failures.append(
                        NativeFailureTrace(
                            category=exc.category.value,
                            world_id=None,
                            candidate_id=None,
                            native_code=exc.native_code,
                            diagnostic=str(exc),
                        )
                    )

        estimates = aggregate_candidate_estimates(
            tuple(rounds),
            candidate_ids=tuple(
                candidate.candidate_id for candidate in candidates
            ),
            baseline_candidate_id=baseline_id,
            config=self.config.override_gate,
        )
        override = choose_override(
            estimates,
            baseline_candidate_id=baseline_id,
            config=self.config.override_gate,
            systemic_fault=systemic_fault,
        )
        candidate_by_id = {
            candidate.candidate_id: candidate for candidate in candidates
        }
        chosen = candidate_by_id.get(
            override.chosen_candidate_id,
            baseline.selected_candidate,
        )
        if systemic_fault:
            # A timeout only excludes its incomplete round (already handled
            # by aggregation); the override evidence from completed rounds
            # stands.  Only a systemic fault distrusts the whole search.
            chosen = baseline.selected_candidate
        valid_world_ids = frozenset(
            result.world_id
            for round_ in rounds
            if round_.complete
            for result in round_.results
            if result.candidate_id == chosen.candidate_id
            and result.is_valid
        )
        intended_world_ids = frozenset(
            world.world_id
            for world in worlds.worlds[: self.config.budget.world_limit]
        )
        outgoing_intent = self._strategy_safe_intent(
            self._intent_for_chosen_root(parsed, baseline, chosen),
            chosen_candidate_id=chosen.candidate_id,
            records=continuation_records,
            required_world_ids=intended_world_ids,
            valid_world_ids=(
                valid_world_ids
                if not systemic_fault
                else frozenset()
            ),
        )
        outcome = (
            SearchOutcome.SEARCH_ABORTED
            if systemic_fault
            else SearchOutcome.SEARCH_OVERRIDE
            if override.status == OverrideStatus.OVERRIDE
            else SearchOutcome.SEARCH_TIMEOUT
            if timed_out
            else SearchOutcome.HEURISTIC_RETAINED
        )
        elapsed = time.monotonic() - started
        trace = self._trace(
            baseline=baseline,
            worlds=worlds,
            candidates=candidates,
            gate=gate,
            rounds=tuple(rounds),
            override=override,
            chosen=chosen,
            outgoing_intent=outgoing_intent,
            failures=tuple(failures),
            schedule=tuple(schedule),
            usage=usage,
            elapsed=elapsed,
            outcome=outcome,
            fallback_reason=(
                ("systemic_search_fault_retained_baseline",)
                if systemic_fault
                else ("search_timeout_retained_baseline",)
                if timed_out
                else ()
            ),
        )
        return SearchResult(
            selected_candidate=chosen,
            heuristic_baseline=baseline.selected_candidate,
            emergency_fallback=baseline.emergency_fallback,
            gate=gate,
            rounds=tuple(rounds),
            override_decision=override,
            outgoing_intent=outgoing_intent,
            trace=trace,
        )


__all__ = [
    "SEARCH_ENGINE_VERSION",
    "SEARCH_GATE_VERSION",
    "ContinuationRecord",
    "SearchBudgetExceeded",
    "SearchEngine",
    "SearchEngineConfig",
    "SearchGateDecision",
    "SearchResult",
]
