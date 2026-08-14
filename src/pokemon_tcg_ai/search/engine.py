"""World-major bounded search over the reusable heuristic baseline."""

from __future__ import annotations

import hashlib
import math
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass, replace
from enum import Enum

from ..actions import AttackOption
from ..cabt_protocol import SelectContext
from ..component_identity import ComponentKind, ComponentReference
from ..events import (
    CoinEvent,
    DrawEvent,
    DrawRedactedEvent,
    MoveCardEvent,
    MoveCardRedactedEvent,
    RuntimeEvent,
    ShuffleEvent,
)
from ..effects.ir import (
    Chooser,
    CompilationStatus,
    EntityQuery,
    OpaqueEffectNode,
    OperationKind,
    PerformNode,
    SampleRandomNode,
    canonical_json,
    walk_nodes,
)
from ..heuristics.baseline import (
    CandidatePriorAdvisor,
    HEURISTIC_BASELINE_VERSION,
    HeuristicBaselineConfig,
    HeuristicBaselineResult,
    run_heuristic_baseline,
)
from ..heuristics.candidates import (
    CandidateSelection,
)
from ..heuristics.contracts import (
    CONFIDENCE_POLICY_VERSION,
    DECK_PROFILE_SCHEMA_VERSION,
    HEURISTIC_CONTRACTS_VERSION,
    DeckProfile,
    MechanicRole,
)
from ..heuristics.evaluator import (
    EVALUATOR_VERSION,
    LeafEvaluation,
    LeafValueAdvisor,
    LineOutcomeClass,
    evaluate_leaf,
    sort_assessments,
)
from ..heuristics.intent import (
    ContingentRecommendation,
    RESOLUTION_INTENT_VERSION,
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
from ..heuristics.plan_graphs import JOINT_PLAN_GRAPH_VERSION
from ..heuristics.plans import PLANNER_VERSION
from ..heuristics.planners.base import PLANNER_ANNOTATION_VERSION
from ..heuristics.redaction import (
    ROOT_SUCCESSOR_PROJECTION_VERSION,
    RootSuccessorProjectionError,
    project_successor_for_root,
)
from ..heuristics.roles import MECHANIC_ONTOLOGY_VERSION
from ..heuristics.strategic_state import (
    STRATEGIC_STATE_VERSION,
    build_strategic_state,
)
from ..heuristics.transitions import STRATEGIC_TRANSITION_VERSION
from ..models import CardDefinitionIndex, PlayerIndex, PrintedDamageKind
from ..models import TurnPlayerSource
from ..observation import ObservationIssueSeverity, ParsedObservation
from .aggregate import (
    AGGREGATION_VERSION,
    CandidateWorldResult,
    ChanceStatus,
    OpponentDependencyClass,
    OverrideDecision,
    OverrideGateConfig,
    OverrideStatus,
    WorldEvaluationRound,
    aggregate_candidate_estimates,
    choose_override,
)
from .boundaries import BoundaryKind, BoundaryTracker, SearchHorizon
from .chance import (
    CandidateChanceCertificate,
    StochasticDominance,
    compare_stochastic_milestones,
)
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
    CandidateChanceAnalysisTrace,
    CandidateChanceTrace,
    CandidateDropTrace,
    CandidateRetentionTrace,
    CandidateSelectionStageTrace,
    CandidateTrace,
    EstimateTrace,
    LeafTrace,
    NativeFailureTrace,
    SearchDisposition,
    SearchOutcome,
    SearchReasonTrace,
    SearchTrace,
    TransitionTraceSummary,
    world_summary,
)
from .worlds import DeterminizedWorld, WorldBatch


SEARCH_ENGINE_VERSION = "world-major-search.v16"
SEARCH_GATE_VERSION = "search-gate.v3"


class SearchMode(str, Enum):
    SKIP = "skip"
    TACTICAL = "tactical_current_effect"
    CURRENT_EFFECT = "current_effect"
    SAME_PLAYER_CHAIN = "same_player_chain"
    OPPONENT_REPLY = "opponent_reply_probe"


class SearchBudgetExceeded(RuntimeError):
    """Raised only between native calls when a bounded budget is exhausted."""


class _CandidateDepthExhausted(RuntimeError):
    """One rollout hit its prompt-depth cap.

    This is a candidate-scoped fault handled by the paired intersections; it
    must never abort the remaining candidates or worlds.
    """


class _CandidateRootProjectionUnavailable(RuntimeError):
    """A non-root successor could not be made safe for root evaluation."""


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
class SearchRouteDecision:
    """Requested versus evidence-supported semantic search horizon."""

    requested_horizon: SearchHorizon
    effective_horizon: SearchHorizon
    mode: SearchMode
    reason_codes: tuple[str, ...]
    belief_health: float
    capability_concentration: float
    open_world_probability: float
    represented_mass: float
    completed_mass: float
    validatable_mass: float
    opponent_profile_validated_mass: float
    heuristic_margin: float
    irreversible: bool
    prize_relevant: bool
    opponent_dependent: bool

    @property
    def world_coverage(self) -> float:
        """Compatibility name for completed represented mass."""

        return self.completed_mass

    @property
    def opponent_profile_coverage(self) -> float:
        """Compatibility alias for profile-backed validation mass."""

        return self.opponent_profile_validated_mass


@dataclass(frozen=True, kw_only=True)
class SearchEngineConfig:
    budget: BudgetConfig = BudgetConfig(
        wall_time_seconds=1.0,
        native_step_limit=256,
        world_limit=8,
        candidate_limit=8,
        prompt_depth_limit=32,
    )
    # Production CABT remains immutable and returns only the decision actor's
    # observation.  Opponent-boundary leaves are therefore admitted only
    # through the root-safe projection contract; deeper reply search remains
    # opt-in and evidence-gated.
    horizon: SearchHorizon = SearchHorizon.COMPLETE_CURRENT_EFFECT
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
    # Structural observation errors are the hard representation gate.  A
    # low semantic-link confidence is useful downstream uncertainty, but CABT
    # can still execute and judge the already-validated legal selection.
    minimum_representation_confidence: float = 0.0
    protected_fallback_seconds: float = 0.01
    tactical_probe_limit: int = 0
    adaptive_horizon: bool = True
    minimum_reply_belief_health: float = 0.75
    minimum_reply_capability_concentration: float = 0.60
    minimum_reply_completed_mass: float = 0.90
    minimum_reply_profile_validated_mass: float = 0.90
    minimum_reply_validatable_mass: float = 0.60
    maximum_reply_open_world_probability: float = 0.20
    skip_low_impact_margin: float = 0.50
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
        if (
            isinstance(self.tactical_probe_limit, bool)
            or not isinstance(self.tactical_probe_limit, int)
            or self.tactical_probe_limit < 0
        ):
            raise ValueError("tactical_probe_limit must be non-negative")
        if not 0.0 <= self.minimum_representation_confidence <= 1.0:
            raise ValueError(
                "minimum_representation_confidence must be in [0, 1]"
            )
        for name in (
            "minimum_reply_belief_health",
            "minimum_reply_capability_concentration",
            "minimum_reply_completed_mass",
            "minimum_reply_profile_validated_mass",
            "minimum_reply_validatable_mass",
            "maximum_reply_open_world_probability",
        ):
            value = getattr(self, name)
            if not 0.0 <= value <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if (
            not math.isfinite(self.skip_low_impact_margin)
            or self.skip_low_impact_margin < 0
        ):
            raise ValueError(
                "skip_low_impact_margin must be finite and non-negative"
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
    route: SearchRouteDecision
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


@dataclass(frozen=True, kw_only=True)
class _CandidateSubset:
    candidates: tuple[CandidateSelection, ...]
    trace: CandidateSelectionStageTrace


def _typed_public_event_key(event: RuntimeEvent) -> str:
    """Return one observer-independent key for a public event occurrence.

    Draw and hidden-zone move identities are deliberately omitted: CABT may
    expose the identity to the acting observer and emit the redacted twin to
    the root.  Occurrence ordinals distinguish repeated events with otherwise
    identical public semantics.
    """

    if isinstance(event, (DrawEvent, DrawRedactedEvent)):
        payload: object = {
            "event_family": "draw",
            "player_index": event.player_index,
        }
    elif isinstance(event, (MoveCardEvent, MoveCardRedactedEvent)):
        payload = {
            "event_family": "move_card",
            "player_index": event.player_index,
            "from_area": event.from_area,
            "to_area": event.to_area,
        }
    else:
        payload = {
            "event_type": type(event).__name__,
            **{
                item.name: getattr(event, item.name)
                for item in fields(event)
                if item.name
                not in {
                    "sequence_index",
                    "raw",
                    "issues",
                    "evidence",
                    "visibility",
                }
            },
        }
    return hashlib.sha256(
        canonical_json(payload).encode("utf-8")
    ).hexdigest()


@dataclass
class _PublicEventKeyCache:
    """Candidate-local identity cache for immutable parsed event objects."""

    entries: dict[int, tuple[RuntimeEvent, str]] = field(default_factory=dict)

    def key(self, event: RuntimeEvent) -> str:
        identity = id(event)
        cached = self.entries.get(identity)
        if cached is not None and cached[0] is event:
            return cached[1]
        key = _typed_public_event_key(event)
        # Retaining the event prevents an object-id reuse from aliasing a
        # different event later in this candidate evaluation.
        self.entries[identity] = (event, key)
        return key


@dataclass
class _RootKnowledgeEventLedger:
    """Suppress public-event replays across CABT observer cursors."""

    root_player: PlayerIndex
    event_key_cache: _PublicEventKeyCache = field(
        default_factory=_PublicEventKeyCache
    )
    occurrence_counts: dict[tuple[int, str], int] = field(default_factory=dict)
    root_seen_events: set[tuple[str, int]] = field(default_factory=set)
    pending_projection_flags: dict[str, list[bool]] = field(
        default_factory=dict
    )

    def observe(self, parsed: ParsedObservation) -> None:
        snapshot = parsed.snapshot
        observer = (
            snapshot.view_player_index if snapshot is not None else None
        )
        observer_key = int(observer) if observer is not None else -1
        for event in parsed.events:
            base_key = self.event_key_cache.key(event)
            count_key = (observer_key, base_key)
            occurrence = self.occurrence_counts.get(count_key, 0) + 1
            self.occurrence_counts[count_key] = occurrence
            token = (base_key, occurrence)
            if observer == self.root_player:
                self.root_seen_events.add(token)
            else:
                self.pending_projection_flags.setdefault(
                    base_key,
                    [],
                ).append(token not in self.root_seen_events)
        if observer == self.root_player:
            # The root cursor caught up.  Actor events observed before this
            # root delta must not be reconsidered at a later handoff.
            self.pending_projection_flags.clear()

    def filter_nonroot_events(
        self,
        events: Sequence[RuntimeEvent],
    ) -> tuple[RuntimeEvent, ...]:
        filtered: list[RuntimeEvent] = []
        for event in events:
            base_key = self.event_key_cache.key(event)
            flags = self.pending_projection_flags.get(base_key)
            # An event without a matching actor token is retained fail-closed:
            # dropping genuinely new evidence could preserve stale root
            # hidden identities, while retaining it only weakens projection.
            include = flags.pop(0) if flags else True
            if include:
                # Observer-local sequence indices include replay prefixes.
                # Renumber the genuine delta so projection fingerprints and
                # downstream knowledge are invariant to those prefixes.
                filtered.append(
                    replace(event, sequence_index=len(filtered))
                )
        self.pending_projection_flags.clear()
        return tuple(filtered)


@dataclass
class _RootSafeLineEventLedger:
    """Accumulate one root-safe event stream for the executed rollout line.

    Actor-private events never enter this ledger.  A later root-cursor replay
    is accepted once; if a line ends in an actor view, only the explicit root
    projection is appended.  The resulting stream is used solely by the
    heuristic evaluator and is never sent back to the native simulator.
    """

    root_player: PlayerIndex
    event_key_cache: _PublicEventKeyCache = field(
        default_factory=_PublicEventKeyCache
    )
    root_occurrence_counts: dict[str, int] = field(default_factory=dict)
    preexisting_root_events: set[tuple[str, int]] = field(default_factory=set)
    emitted_root_events: set[tuple[str, int]] = field(default_factory=set)
    events: list[RuntimeEvent] = field(default_factory=list)

    def seed(self, parsed: ParsedObservation) -> None:
        snapshot = parsed.snapshot
        if (
            snapshot is None
            or snapshot.view_player_index != self.root_player
        ):
            return
        for event in parsed.events:
            base_key = self.event_key_cache.key(event)
            occurrence = self.root_occurrence_counts.get(base_key, 0) + 1
            self.root_occurrence_counts[base_key] = occurrence
            self.preexisting_root_events.add((base_key, occurrence))

    def observe_root(self, parsed: ParsedObservation) -> None:
        snapshot = parsed.snapshot
        if (
            snapshot is None
            or snapshot.view_player_index != self.root_player
        ):
            return
        for event in parsed.events:
            base_key = self.event_key_cache.key(event)
            occurrence = self.root_occurrence_counts.get(base_key, 0) + 1
            self.root_occurrence_counts[base_key] = occurrence
            token = (base_key, occurrence)
            if (
                token in self.preexisting_root_events
                or token in self.emitted_root_events
            ):
                continue
            self.emitted_root_events.add(token)
            self.events.append(
                replace(event, sequence_index=len(self.events))
            )

    def append_projection(
        self,
        projected_events: Sequence[RuntimeEvent],
    ) -> None:
        for event in projected_events:
            self.events.append(
                replace(event, sequence_index=len(self.events))
            )

    def snapshot(self) -> tuple[RuntimeEvent, ...]:
        return tuple(self.events)


@dataclass
class _ChanceEventLedger:
    """Count public native chance once across observer-cursor handoffs.

    CABT advances the root and opponent log cursors independently.  A public
    coin flip, shuffle, or hidden-zone draw can consequently appear first in the acting
    player's observation and then be replayed to the root.  Occurrence
    ordinals are tracked independently per observer and paired with a stable
    event payload key, so the replay is one event rather than two while two
    genuinely repeated identical flips remain two events.
    """

    root_player: PlayerIndex
    event_key_cache: _PublicEventKeyCache = field(
        default_factory=_PublicEventKeyCache
    )
    occurrence_counts: dict[tuple[int, str], int] = field(default_factory=dict)
    preexisting_root_events: set[tuple[str, int]] = field(default_factory=set)
    counted_root_events: set[tuple[str, int]] = field(default_factory=set)
    pending_nonroot_events: set[tuple[str, int]] = field(default_factory=set)

    def _base_key(
        self,
        event: CoinEvent | ShuffleEvent | DrawEvent | DrawRedactedEvent,
    ) -> str:
        return self.event_key_cache.key(event)

    def seed(self, parsed: ParsedObservation) -> None:
        """Record root events which occurred before this candidate branch."""

        snapshot = parsed.snapshot
        if (
            snapshot is None
            or snapshot.view_player_index != self.root_player
        ):
            return
        observer_key = int(self.root_player)
        for event in parsed.events:
            if not isinstance(
                event,
                (CoinEvent, ShuffleEvent, DrawEvent, DrawRedactedEvent),
            ):
                continue
            base_key = self._base_key(event)
            occurrence_key = (observer_key, base_key)
            occurrence = self.occurrence_counts.get(occurrence_key, 0) + 1
            self.occurrence_counts[occurrence_key] = occurrence
            self.preexisting_root_events.add((base_key, occurrence))

    def observe(self, parsed: ParsedObservation) -> None:
        snapshot = parsed.snapshot
        observer = (
            snapshot.view_player_index if snapshot is not None else None
        )
        observer_key = int(observer) if observer is not None else -1
        tokens: list[tuple[str, int]] = []
        for event in parsed.events:
            if not isinstance(
                event,
                (CoinEvent, ShuffleEvent, DrawEvent, DrawRedactedEvent),
            ):
                continue
            base_key = self._base_key(event)
            occurrence_key = (observer_key, base_key)
            occurrence = self.occurrence_counts.get(occurrence_key, 0) + 1
            self.occurrence_counts[occurrence_key] = occurrence
            tokens.append((base_key, occurrence))

        if observer == self.root_player:
            self.counted_root_events.update(
                token
                for token in tokens
                if token not in self.preexisting_root_events
            )
            # A root observation advances the root's independent event
            # cursor through the public replay.  Pending actor-view events
            # are now represented by that root delta and must not survive to
            # a later leaf as duplicate chance.
            self.pending_nonroot_events.clear()
            return
        # An observer-local occurrence can collide with a seeded root event:
        # CABT exposes no global event identity proving whether it is an old
        # replay or a genuinely new identical event.  Keep that ambiguity as
        # uncontrolled chance at an actor-only boundary.  A later root view
        # clears it if no new root event occurred.
        self.pending_nonroot_events.update(
            token
            for token in tokens
            if token not in self.counted_root_events
        )

    def count_at_boundary(self, observer: PlayerIndex | None) -> int:
        pending = (
            len(self.pending_nonroot_events)
            if observer != self.root_player
            else 0
        )
        return len(self.counted_root_events) + pending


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
        self._semantic_effects_by_id = {
            effect.effect_id: effect
            for card in self.definitions.cards.values()
            for effect in (
                *card.semantic_effects,
                *(
                    effect
                    for skill in card.skills
                    for effect in skill.semantic_effects
                ),
                *(
                    effect
                    for attack in card.attacks
                    for effect in attack.semantic_effects
                ),
            )
        }
        self._attack_effect_ids_by_component = {
            (
                attack.component_reference
                or ComponentReference(
                    card_id=card.card_id,
                    kind=ComponentKind.ATTACK,
                    component_index=attack.component_index,
                    attack_id=attack.attack_id,
                )
            ): tuple(
                sorted(effect.effect_id for effect in attack.semantic_effects)
            )
            for card in self.definitions.cards.values()
            for attack in card.attacks
        }
        self._attacks_by_component = {
            (
                attack.component_reference
                or ComponentReference(
                    card_id=card.card_id,
                    kind=ComponentKind.ATTACK,
                    component_index=attack.component_index,
                    attack_id=attack.attack_id,
                )
            ): attack
            for card in self.definitions.cards.values()
            for attack in card.attacks
        }

    def _candidate_chance_status(
        self,
        candidate: CandidateSelection,
    ) -> ChanceStatus:
        """Return a conservative static certificate for native RNG safety."""

        if candidate.unknown_semantics or "unknown_semantics" in candidate.role_tags:
            return ChanceStatus.UNKNOWN
        effects = []
        for effect_id in candidate.semantic_effect_ids:
            effect = self._semantic_effects_by_id.get(effect_id)
            if effect is None:
                return ChanceStatus.UNKNOWN
            effects.append(effect)
        for effect in effects:
            if self._semantic_value_uses_random_chooser(effect.body):
                return ChanceStatus.UNCONTROLLED
            for node in walk_nodes(effect.body):
                if isinstance(node, SampleRandomNode):
                    return ChanceStatus.UNCONTROLLED
                if isinstance(node, OpaqueEffectNode):
                    return ChanceStatus.UNKNOWN
                if (
                    isinstance(node, PerformNode)
                    and node.operation.kind
                    in {
                        OperationKind.DRAW_CARDS,
                        OperationKind.SHUFFLE_ZONE,
                        OperationKind.REORDER_ZONE,
                    }
                ):
                    # CABT's immutable ABI exposes neither branch RNG state
                    # nor a proof that a draw/hidden ordering was chosen
                    # without intrinsic chance from the root perspective.
                    return ChanceStatus.UNCONTROLLED
        return ChanceStatus.DETERMINISTIC

    @staticmethod
    def _semantic_value_uses_random_chooser(value: object) -> bool:
        """Find random selection represented outside ``SampleRandomNode``."""

        if isinstance(value, Chooser):
            return value == Chooser.RANDOM
        if isinstance(value, Mapping):
            return any(
                SearchEngine._semantic_value_uses_random_chooser(item)
                for item in value.values()
            )
        if isinstance(value, (tuple, list, set, frozenset)):
            return any(
                SearchEngine._semantic_value_uses_random_chooser(item)
                for item in value
            )
        if is_dataclass(value) and not isinstance(value, type):
            return any(
                SearchEngine._semantic_value_uses_random_chooser(
                    getattr(value, field.name)
                )
                for field in fields(value)
            )
        return False

    @staticmethod
    def _semantic_value_references_hidden_zone(value: object) -> bool:
        """Conservatively find typed hidden-zone dependencies in effect IR."""

        if isinstance(value, EntityQuery):
            hidden = {"hand", "deck", "prize", "prizes"}
            if hidden.intersection(zone.casefold() for zone in value.zones):
                return True
        if isinstance(value, Mapping):
            return any(
                SearchEngine._semantic_value_references_hidden_zone(item)
                for item in value.values()
            )
        if isinstance(value, (tuple, list, set, frozenset)):
            return any(
                SearchEngine._semantic_value_references_hidden_zone(item)
                for item in value
            )
        if is_dataclass(value) and not isinstance(value, type):
            return any(
                SearchEngine._semantic_value_references_hidden_zone(
                    getattr(value, field.name)
                )
                for field in fields(value)
            )
        return False

    @staticmethod
    def _trusted_root_view_fingerprint(parsed: ParsedObservation) -> str:
        """Identify the exact trusted root snapshot used for projection."""

        return hashlib.sha256(
            canonical_json(parsed.raw).encode("utf-8")
        ).hexdigest()

    def _candidate_has_visible_tactical_scope(
        self,
        candidate: CandidateSelection,
    ) -> bool:
        """Issue a narrow static hidden-dependency certificate.

        Only known deterministic attacks/direct-KO actions are considered.
        Typed queries into either player's hidden zones and role-level hidden
        resource operations fail closed.  The native result still has to be
        root-visible and categorical before aggregation can use the flag.
        """

        roles = frozenset(candidate.role_tags)
        if (
            candidate.unknown_semantics
            or "unknown_semantics" in roles
            or self._candidate_chance_status(candidate)
            != ChanceStatus.DETERMINISTIC
            or not roles.intersection({"option:attack", "direct_knockout"})
        ):
            return False
        if roles.intersection(
            {
                "attack_scaling",
                "draw",
                "tutor",
                "look_or_reorder",
                "hand_disruption",
                "deck_disruption",
                "prize_modification",
                "energy_recovery",
                "pokemon_recovery",
                "general_recovery",
                "bench_development",
                "evolution_support",
            }
        ):
            return False
        if len(candidate.source_components) != 1:
            return False
        source_component = candidate.source_components[0]
        matching_blueprints = tuple(
            blueprint
            for blueprint in self.controlled_deck_profile.attack_blueprints
            if blueprint.source_component == source_component
        )
        if len(matching_blueprints) != 1:
            return False
        blueprint = matching_blueprints[0]
        expected_effect_ids = self._attack_effect_ids_by_component.get(
            source_component
        )
        source_attack = self._attacks_by_component.get(source_component)
        if (
            expected_effect_ids is None
            or source_attack is None
            or blueprint.has_unknown_semantics
            or blueprint.semantic_confidence < 1.0
            or blueprint.printed_damage.kind != PrintedDamageKind.FIXED
            or blueprint.printed_damage.amount is None
            or blueprint.printed_damage.amount <= 0
            or MechanicRole.ATTACK_SCALING in blueprint.mechanic_roles
        ):
            return False
        # An empty effect set is positive completeness only for genuinely
        # vanilla printed attack text.  Nonempty text with no compiled IR is
        # missing semantics, not evidence of hidden-zone independence.
        if not expected_effect_ids and source_attack.effect.strip():
            return False
        if any(
            effect.quality.status != CompilationStatus.EXACT
            or effect.quality.has_opaque_fragments
            for effect in source_attack.semantic_effects
        ):
            return False
        linked_effect_ids = frozenset(candidate.semantic_effect_ids)
        if not frozenset(expected_effect_ids) <= linked_effect_ids:
            return False
        for effect_id in sorted(
            linked_effect_ids | frozenset(expected_effect_ids)
        ):
            effect = self._semantic_effects_by_id.get(effect_id)
            if effect is None or self._semantic_value_references_hidden_zone(
                effect
            ):
                return False
        return True

    def _candidate_dependency_class(
        self,
        candidate: CandidateSelection,
        *,
        opponent_dependent: bool,
        visible_tactical_proof: bool,
    ) -> OpponentDependencyClass:
        """Return a fail-closed opponent-uncertainty certificate."""

        if visible_tactical_proof:
            return OpponentDependencyClass.PUBLIC
        roles = frozenset(candidate.role_tags)
        if candidate.unknown_semantics or "unknown_semantics" in roles:
            return OpponentDependencyClass.UNRESOLVED
        for effect_id in candidate.semantic_effect_ids:
            effect = self._semantic_effects_by_id.get(effect_id)
            if (
                effect is None
                or effect.quality.status != CompilationStatus.EXACT
                or effect.quality.has_opaque_fragments
            ):
                return OpponentDependencyClass.UNRESOLVED
        if roles.intersection({"option:attack", "direct_knockout"}):
            if len(candidate.source_components) != 1:
                return OpponentDependencyClass.UNRESOLVED
            source_component = candidate.source_components[0]
            matching = tuple(
                blueprint
                for blueprint in self.controlled_deck_profile.attack_blueprints
                if blueprint.source_component == source_component
            )
            expected_effect_ids = self._attack_effect_ids_by_component.get(
                source_component
            )
            source_attack = self._attacks_by_component.get(source_component)
            if (
                len(matching) != 1
                or matching[0].has_unknown_semantics
                or matching[0].semantic_confidence < 1.0
                or expected_effect_ids is None
                or source_attack is None
                or (
                    not expected_effect_ids
                    and bool(source_attack.effect.strip())
                )
                or any(
                    effect.quality.status != CompilationStatus.EXACT
                    or effect.quality.has_opaque_fragments
                    for effect in source_attack.semantic_effects
                )
                or not frozenset(expected_effect_ids).issubset(
                    candidate.semantic_effect_ids
                )
            ):
                return OpponentDependencyClass.UNRESOLVED
        return (
            OpponentDependencyClass.PROFILE
            if opponent_dependent
            else OpponentDependencyClass.EXACT_LIST
        )

    def _candidate_milestone_dependency_class(
        self,
        candidate: CandidateSelection,
        *,
        opponent_dependent: bool,
        deck_profile: DeckProfile | None = None,
    ) -> OpponentDependencyClass:
        """Certify only opponent information used by milestone evidence.

        Exact compiled actions without typed hidden-zone queries are public
        with respect to opponent uncertainty.  A route explicitly depending
        on the opponent profile remains profile-scoped.  Exact hidden-zone
        queries require exact-list validation, while any missing semantics
        fails closed.
        """

        roles = frozenset(candidate.role_tags)
        if candidate.unknown_semantics or "unknown_semantics" in roles:
            return OpponentDependencyClass.UNRESOLVED
        semantic_effect_ids = set(candidate.semantic_effect_ids)
        if roles.intersection({"option:attack", "direct_knockout"}):
            if len(candidate.source_components) != 1:
                return OpponentDependencyClass.UNRESOLVED
            source_component = candidate.source_components[0]
            semantic_profile = deck_profile or self.controlled_deck_profile
            matching = tuple(
                blueprint
                for blueprint in semantic_profile.attack_blueprints
                if blueprint.source_component == source_component
            )
            expected_effect_ids = self._attack_effect_ids_by_component.get(
                source_component
            )
            source_attack = self._attacks_by_component.get(source_component)
            if (
                len(matching) != 1
                or matching[0].has_unknown_semantics
                or matching[0].semantic_confidence < 1.0
                or expected_effect_ids is None
                or source_attack is None
                or (
                    not expected_effect_ids
                    and bool(source_attack.effect.strip())
                )
                or any(
                    effect.quality.status != CompilationStatus.EXACT
                    or effect.quality.has_opaque_fragments
                    for effect in source_attack.semantic_effects
                )
                or not frozenset(expected_effect_ids).issubset(
                    candidate.semantic_effect_ids
                )
            ):
                return OpponentDependencyClass.UNRESOLVED
            semantic_effect_ids.update(expected_effect_ids)
        hidden_zone_reference = False
        for effect_id in semantic_effect_ids:
            effect = self._semantic_effects_by_id.get(effect_id)
            if (
                effect is None
                or effect.quality.status != CompilationStatus.EXACT
                or effect.quality.has_opaque_fragments
            ):
                return OpponentDependencyClass.UNRESOLVED
            hidden_zone_reference = (
                hidden_zone_reference
                or self._semantic_value_references_hidden_zone(effect)
            )
        hidden_zone_reference = hidden_zone_reference or bool(
            roles.intersection(
                {
                    "draw",
                    "tutor",
                    "look_or_reorder",
                    "hand_disruption",
                    "deck_disruption",
                    "prize_modification",
                    "energy_recovery",
                    "pokemon_recovery",
                    "general_recovery",
                }
            )
        )
        if hidden_zone_reference:
            return OpponentDependencyClass.EXACT_LIST
        if opponent_dependent:
            return OpponentDependencyClass.PROFILE
        return OpponentDependencyClass.PUBLIC

    @staticmethod
    def _combine_dependency_class(
        current: OpponentDependencyClass,
        additional: OpponentDependencyClass,
    ) -> OpponentDependencyClass:
        priority = {
            OpponentDependencyClass.PUBLIC: 0,
            OpponentDependencyClass.PROFILE: 1,
            OpponentDependencyClass.EXACT_LIST: 2,
            OpponentDependencyClass.UNRESOLVED: 3,
        }
        return max((current, additional), key=priority.__getitem__)

    @staticmethod
    def _combine_chance_status(
        current: ChanceStatus,
        additional: ChanceStatus,
    ) -> ChanceStatus:
        if ChanceStatus.UNCONTROLLED in {current, additional}:
            return ChanceStatus.UNCONTROLLED
        if ChanceStatus.UNKNOWN in {current, additional}:
            return ChanceStatus.UNKNOWN
        if ChanceStatus.EXHAUSTIVELY_COVERED in {current, additional}:
            return ChanceStatus.EXHAUSTIVELY_COVERED
        return ChanceStatus.DETERMINISTIC

    @staticmethod
    def _typed_root_outcome(
        terminal_result: str | None,
        tactical_oracle_fact: str | None,
    ) -> LineOutcomeClass | None:
        if terminal_result == "win":
            return LineOutcomeClass.PROVEN_TERMINAL_WIN
        if terminal_result == "draw":
            return LineOutcomeClass.PROVEN_TERMINAL_DRAW
        if terminal_result == "loss":
            return LineOutcomeClass.PROVEN_TERMINAL_LOSS
        return {
            "immediate_legal_winning_line": (
                LineOutcomeClass.PROVEN_TERMINAL_WIN
            ),
            "complete_line_terminal_win": (
                LineOutcomeClass.PROVEN_TERMINAL_WIN
            ),
            "immediate_terminal_draw": (
                LineOutcomeClass.PROVEN_TERMINAL_DRAW
            ),
            "immediate_terminal_loss": (
                LineOutcomeClass.PROVEN_TERMINAL_LOSS
            ),
            "complete_line_terminal_loss": (
                LineOutcomeClass.PROVEN_TERMINAL_LOSS
            ),
            "root_successor_nonterminal": LineOutcomeClass.UNRESOLVED,
        }.get(tactical_oracle_fact)

    def _evaluate_terminal_direct(
        self,
        parsed: ParsedObservation,
        *,
        boundary: str,
    ) -> LeafEvaluation:
        """Read an exact terminal result without ingesting an actor view.

        A terminal result is public and categorical, so CABT remains the
        direct source of utility.  In particular, an opponent-observer
        terminal observation is never passed through root public knowledge or
        the nonterminal feature builder merely to recover that result.
        """

        terminal = terminal_result_oracle(
            parsed,
            root_player=self.root_player,
        )
        if terminal.status != OracleStatus.PROVEN_TRUE:
            raise ValueError("terminal_result_oracle_unavailable")
        payload = terminal.value if isinstance(terminal.value, Mapping) else {}
        return LeafEvaluation(
            root_player=self.root_player,
            boundary=boundary,
            terminal_result=str(payload.get("outcome", "terminal")),
            feature_values={},
            feature_mask={},
            feature_confidence={},
            heuristic_utility=float(payload.get("utility", 0.0)),
            learned_utility=None,
            selected_utility_source="terminal",
            overall_confidence=1.0,
            diagnostics=("terminal_utility_read_directly_from_cabt",),
        )

    @staticmethod
    def _decision_characteristics(
        baseline: HeuristicBaselineResult,
    ) -> tuple[float, bool, bool, bool, bool]:
        ordered = sort_assessments(
            baseline.assessments,
            posture=baseline.risk_posture,
        )
        margin = (
            max(0.0, ordered[0].total_score - ordered[1].total_score)
            if len(ordered) > 1
            else math.inf
        )
        selected = baseline.selected_assessment
        selected_roles = frozenset(selected.role_tags)
        all_roles = frozenset(
            role for item in baseline.assessments for role in item.role_tags
        )
        irreversible = bool(
            selected.obligations_damaged
            or selected.plans_disabled
            or selected_roles
            & {
                "option:attack",
                "option:end",
                "discard_cost",
                "joint_discard_set",
                "energy_attachment",
                "evolution_support",
                "stadium_support",
                "tool_support",
            }
        )
        prize_relevant = bool(
            selected_roles
            & {
                "option:attack",
                "gust",
                "direct_knockout",
                "prize_modification",
            }
        )
        opponent_dependent = bool(
            all_roles
            & {
                "option:attack",
                "gust",
                "spread_damage",
                "damage_counter_placement",
                "status",
                "hand_disruption",
                "deck_disruption",
                "resource_denial",
            }
        )
        tactical = bool(
            all_roles
            & {
                "option:attack",
                "gust",
                "switch_self",
                "damage_prevention",
                "direct_knockout",
            }
        )
        return (
            margin,
            irreversible,
            prize_relevant,
            opponent_dependent,
            tactical,
        )

    def gate(
        self,
        baseline: HeuristicBaselineResult,
        worlds: WorldBatch,
    ) -> SearchGateDecision:
        reasons: list[str] = []
        (
            heuristic_margin,
            irreversible,
            prize_relevant,
            opponent_dependent,
            _tactical,
        ) = self._decision_characteristics(baseline)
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
        # One conservatively represented alternative must not disable exact
        # CABT search for every well-formed candidate.  The executable safety
        # path is the chosen baseline plus its emergency legal fallback; low-
        # confidence alternatives are handled by paired candidate failures
        # and the override gate instead of becoming a global veto.
        representation_confidence = min(
            baseline.selected_candidate.generation_confidence,
            baseline.emergency_fallback.generation_confidence,
        )
        if (
            representation_confidence
            < self.config.minimum_representation_confidence
        ):
            reasons.append("representation_confidence_below_gate")
        if (
            heuristic_margin >= self.config.skip_low_impact_margin
            and not irreversible
            and not prize_relevant
            and not opponent_dependent
        ):
            reasons.append("wide_margin_low_impact_decision")
        return SearchGateDecision(
            should_search=not reasons,
            reason_codes=tuple(sorted(set(reasons)))
            if reasons
            else ("search_impact_and_health_gate_passed",),
        )

    def route(
        self,
        baseline: HeuristicBaselineResult,
        worlds: WorldBatch,
    ) -> SearchRouteDecision:
        requested = self.config.horizon
        summary = baseline.strategic_state.belief_summary
        health = float(getattr(summary, "belief_health", 0.0) or 0.0)
        open_world = float(
            getattr(summary, "open_world_probability", 0.0) or 0.0
        )
        capability = worlds.capability_concentration
        represented_mass = worlds.represented_mass
        completed_mass = worlds.completed_mass
        validatable_mass = sum(world.validation_mass for world in worlds.worlds)
        profile_validated_mass = worlds.opponent_profile_validated_mass
        (
            heuristic_margin,
            irreversible,
            prize_relevant,
            opponent_dependent,
            tactical,
        ) = self._decision_characteristics(baseline)

        def decision(
            effective: SearchHorizon,
            mode: SearchMode,
            *reasons: str,
        ) -> SearchRouteDecision:
            return SearchRouteDecision(
                requested_horizon=requested,
                effective_horizon=effective,
                mode=mode,
                reason_codes=tuple(reasons),
                belief_health=health,
                capability_concentration=capability,
                open_world_probability=open_world,
                represented_mass=represented_mass,
                completed_mass=completed_mass,
                validatable_mass=validatable_mass,
                opponent_profile_validated_mass=profile_validated_mass,
                heuristic_margin=heuristic_margin,
                irreversible=irreversible,
                prize_relevant=prize_relevant,
                opponent_dependent=opponent_dependent,
            )

        snapshot = baseline.strategic_state.observation.snapshot
        root_turn_horizon_is_well_formed = bool(
            snapshot is not None
            and snapshot.turn_player_index is not None
            and snapshot.decision_player_index is not None
            and snapshot.turn_player_source != TurnPlayerSource.SETUP
            and snapshot.decision_player_index == snapshot.turn_player_index
            and snapshot.turn_player_index == self.root_player
        )
        if (
            requested == SearchHorizon.COMPLETE_OWN_TURN
            and not root_turn_horizon_is_well_formed
        ):
            return decision(
                SearchHorizon.COMPLETE_CURRENT_EFFECT,
                SearchMode.CURRENT_EFFECT,
                "own_turn_requires_root_main_turn",
                "own_turn_downgraded_to_current_effect",
            )

        if not self.config.adaptive_horizon:
            mode = {
                SearchHorizon.COMPLETE_CURRENT_EFFECT: (
                    SearchMode.CURRENT_EFFECT
                ),
                SearchHorizon.COMPLETE_OWN_TURN: SearchMode.SAME_PLAYER_CHAIN,
                SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY: (
                    SearchMode.OPPONENT_REPLY
                ),
                SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE: (
                    SearchMode.TACTICAL
                ),
            }[requested]
            reasons = ["adaptive_horizon_disabled"]
            if requested == SearchHorizon.COMPLETE_OWN_TURN:
                reasons.append("own_turn_root_successor_projection_enabled")
            return decision(
                requested,
                mode,
                *reasons,
            )
        if requested == SearchHorizon.COMPLETE_CURRENT_EFFECT:
            return decision(
                requested,
                SearchMode.TACTICAL if tactical else SearchMode.CURRENT_EFFECT,
                "adaptive_tactical_mode"
                if tactical
                else "adaptive_current_effect_mode",
            )
        if requested == SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE:
            return decision(
                requested,
                SearchMode.TACTICAL,
                "explicit_tactical_horizon",
            )

        if (
            snapshot is None
            or snapshot.turn_player_index is None
            or snapshot.decision_player_index is None
            or snapshot.turn_player_source == TurnPlayerSource.SETUP
            or snapshot.decision_player_index != snapshot.turn_player_index
        ):
            return decision(
                SearchHorizon.COMPLETE_CURRENT_EFFECT,
                SearchMode.CURRENT_EFFECT,
                "off_turn_setup_or_unknown_turn_effect_only",
            )

        if requested == SearchHorizon.COMPLETE_OWN_TURN:
            return decision(
                SearchHorizon.COMPLETE_OWN_TURN,
                SearchMode.SAME_PLAYER_CHAIN,
                "own_turn_root_successor_projection_enabled",
                "same_player_chain_ends_at_first_opponent_prompt",
            )

        failed: list[str] = []
        if health < self.config.minimum_reply_belief_health:
            failed.append("reply_belief_health_below_gate")
        if (
            capability
            < self.config.minimum_reply_capability_concentration
        ):
            failed.append("reply_capability_concentration_below_gate")
        if completed_mass < self.config.minimum_reply_completed_mass:
            failed.append("reply_completed_mass_below_gate")
        if (
            profile_validated_mass
            < self.config.minimum_reply_profile_validated_mass
        ):
            failed.append("reply_profile_validated_mass_below_gate")
        if validatable_mass < self.config.minimum_reply_validatable_mass:
            failed.append("reply_validatable_mass_below_gate")
        if open_world > self.config.maximum_reply_open_world_probability:
            failed.append("reply_open_world_probability_above_gate")
        if not irreversible and not prize_relevant:
            failed.append("reply_decision_not_irreversible_or_prize_relevant")
        if not opponent_dependent:
            failed.append("reply_decision_not_opponent_dependent")
        if failed:
            return decision(
                SearchHorizon.COMPLETE_CURRENT_EFFECT,
                SearchMode.TACTICAL if tactical else SearchMode.CURRENT_EFFECT,
                *failed,
                "opponent_reply_downgraded_to_current_effect",
            )
        return decision(
            SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
            SearchMode.OPPONENT_REPLY,
            "opponent_reply_presearch_gate_passed",
            "reply_is_policy_rollout_not_minimax_proof",
        )

    @staticmethod
    def _chance_outer_tactical_class(assessment: object) -> tuple[object, ...]:
        """Return a deliberately strict class above analytic ordering."""

        hard = getattr(assessment, "hard_classification").value
        outcome = getattr(assessment, "line_outcome", None)
        if outcome is None:
            return (hard, "line_not_evaluated", "milestones_not_evaluated")
        milestones = outcome.deterministic_milestones
        return (
            hard,
            outcome.outcome_class.value,
            milestones,
        )

    @staticmethod
    def _chance_not_run(reason: str) -> CandidateChanceAnalysisTrace:
        """Record why optional analytic diagnostics were not attempted."""

        return CandidateChanceAnalysisTrace(
            reason_codes=(
                reason,
                "candidate_chance_has_no_native_leaf_authority",
                "candidate_chance_has_no_override_authority",
            ),
        )

    @staticmethod
    def _chance_input_is_valid(
        ordered_assessments: Sequence[object],
        *,
        baseline: HeuristicBaselineResult,
        certificates: Sequence[CandidateChanceCertificate],
        candidate_traces: Sequence[CandidateChanceTrace],
        belief_fingerprint: str | None,
    ) -> bool:
        if (
            not candidate_traces
            or any(
                not isinstance(trace, CandidateChanceTrace)
                for trace in candidate_traces
            )
            or any(
                not isinstance(certificate, CandidateChanceCertificate)
                for certificate in certificates
            )
        ):
            return False
        candidate_ids = tuple(
            assessment.candidate.candidate_id
            for assessment in ordered_assessments
        )
        trace_ids = tuple(trace.candidate_id for trace in candidate_traces)
        certificate_ids = tuple(
            certificate.candidate_id for certificate in certificates
        )
        if (
            len(trace_ids) != len(set(trace_ids))
            or set(trace_ids) != set(candidate_ids)
            or len(certificate_ids) != len(set(certificate_ids))
        ):
            return False
        traced_certificates = {
            trace.candidate_id
            for trace in candidate_traces
            if trace.disposition == SearchDisposition.RECORD
        }
        if traced_certificates != set(certificate_ids):
            return False
        if certificates and (
            not belief_fingerprint
            or any(
                not isinstance(certificate, CandidateChanceCertificate)
                or certificate.strategic_state_fingerprint
                != baseline.strategic_state.fingerprint
                or certificate.belief_fingerprint != belief_fingerprint
                for certificate in certificates
            )
        ):
            return False
        traces_by_id = {
            trace.candidate_id: trace for trace in candidate_traces
        }
        return all(
            traces_by_id[certificate.candidate_id].comparison_scope_id
            == certificate.comparison_scope_id.value
            and traces_by_id[certificate.candidate_id].plan_id
            == certificate.plan_id
            and traces_by_id[certificate.candidate_id].requirement_ids
            == certificate.requirement_ids
            and traces_by_id[certificate.candidate_id].deadline
            == certificate.deadline
            and traces_by_id[certificate.candidate_id].draws
            == certificate.draws
            and traces_by_id[certificate.candidate_id].method
            == certificate.analysis.method.value
            and traces_by_id[
                certificate.candidate_id
            ].stochastic_version
            == certificate.version
            and traces_by_id[
                certificate.candidate_id
            ].strategic_state_fingerprint
            == certificate.strategic_state_fingerprint
            and traces_by_id[
                certificate.candidate_id
            ].belief_fingerprint
            == certificate.belief_fingerprint
            and traces_by_id[certificate.candidate_id].population
            == certificate.analysis.population
            and traces_by_id[
                certificate.candidate_id
            ].total_combination_weight
            == certificate.analysis.total_combination_weight
            and traces_by_id[
                certificate.candidate_id
            ].achievement_state_count
            == certificate.analysis.achievement_state_count
            and math.isclose(
                float(
                    traces_by_id[
                        certificate.candidate_id
                    ].attack_continuity_probability
                ),
                certificate.analysis.all_requirements.lower,
                rel_tol=0.0,
                abs_tol=1e-15,
            )
            for certificate in certificates
        )

    def _chance_diagnosed_assessments(
        self,
        ordered_assessments: Sequence[object],
        *,
        baseline: HeuristicBaselineResult,
        certificates: Sequence[CandidateChanceCertificate],
        candidate_traces: Sequence[CandidateChanceTrace],
        belief_fingerprint: str | None,
    ) -> tuple[tuple[object, ...], CandidateChanceAnalysisTrace]:
        """Compare safe runs diagnostically without changing policy rank.

        A missing certificate, mismatched scope, or outer-class boundary is a
        positional barrier.  Even within a safe run, current evidence does
        not prove identical implicit action costs/windows, so analytic draw
        probability is recorded but never changes the bounded candidate set.
        """

        original = tuple(ordered_assessments)
        if not candidate_traces and not certificates:
            return original, CandidateChanceAnalysisTrace()
        if not self._chance_input_is_valid(
            original,
            baseline=baseline,
            certificates=certificates,
            candidate_traces=candidate_traces,
            belief_fingerprint=belief_fingerprint,
        ):
            rejected = tuple(
                CandidateChanceTrace(
                    candidate_id=assessment.candidate.candidate_id,
                    disposition=SearchDisposition.NOT_EVALUATED,
                    reason_codes=("candidate_chance_input_contract_mismatch",),
                    original_rank=index,
                    chance_rank=index,
                )
                for index, assessment in enumerate(original)
            )
            return original, CandidateChanceAnalysisTrace(
                candidates=rejected,
                attempted_count=len(rejected),
                rejected_count=len(rejected),
                reason_codes=(
                    "candidate_chance_input_contract_mismatch",
                    "candidate_chance_has_no_native_leaf_authority",
                    "candidate_chance_has_no_override_authority",
                ),
            )

        certificate_by_id = {
            certificate.candidate_id: certificate
            for certificate in certificates
        }
        original_rank = {
            assessment.candidate.candidate_id: index
            for index, assessment in enumerate(original)
        }
        missing_barriers = 0
        scope_barriers = 0
        for first, second in zip(original, original[1:]):
            if self._chance_outer_tactical_class(
                first
            ) != self._chance_outer_tactical_class(second):
                continue
            first_certificate = certificate_by_id.get(
                first.candidate.candidate_id
            )
            second_certificate = certificate_by_id.get(
                second.candidate.candidate_id
            )
            if first_certificate is None or second_certificate is None:
                missing_barriers += 1
            elif (
                first_certificate.comparison_scope_id
                != second_certificate.comparison_scope_id
            ):
                scope_barriers += 1

        comparable_pairs = 0
        dominance_pairs = 0
        start = 0
        while start < len(original):
            first = original[start]
            certificate = certificate_by_id.get(
                first.candidate.candidate_id
            )
            if certificate is None:
                start += 1
                continue
            run_key = (
                self._chance_outer_tactical_class(first),
                certificate.comparison_scope_id,
            )
            end = start + 1
            while end < len(original):
                following = original[end]
                following_certificate = certificate_by_id.get(
                    following.candidate.candidate_id
                )
                if following_certificate is None or (
                    self._chance_outer_tactical_class(following),
                    following_certificate.comparison_scope_id,
                ) != run_key:
                    break
                end += 1
            run = original[start:end]
            for index, candidate in enumerate(run):
                for other in run[index + 1 :]:
                    first_id = candidate.candidate.candidate_id
                    second_id = other.candidate.candidate_id
                    relation = compare_stochastic_milestones(
                        certificate_by_id[first_id].vector,
                        certificate_by_id[second_id].vector,
                    )
                    if relation != StochasticDominance.UNKNOWN:
                        comparable_pairs += 1
                    if relation in {
                        StochasticDominance.FIRST_DOMINATES,
                        StochasticDominance.SECOND_DOMINATES,
                    }:
                        dominance_pairs += 1

            start = end

        ranked_traces = tuple(
            replace(
                trace,
                original_rank=original_rank[trace.candidate_id],
                chance_rank=original_rank[trace.candidate_id],
            )
            for trace in candidate_traces
        )
        reasons = [
            "candidate_chance_has_no_native_leaf_authority",
            "candidate_chance_has_no_override_authority",
            "candidate_chance_diagnostics_only",
            "candidate_action_cost_footprint_not_proven_equivalent",
        ]
        if missing_barriers:
            reasons.append("candidate_chance_missing_certificate_barrier")
        if scope_barriers:
            reasons.append("candidate_chance_scope_mismatch_barrier")
        return original, CandidateChanceAnalysisTrace(
            candidates=ranked_traces,
            attempted_count=len(ranked_traces),
            certificate_count=len(certificates),
            rejected_count=len(ranked_traces) - len(certificates),
            comparable_pair_count=comparable_pairs,
            dominance_pair_count=dominance_pairs,
            reordered_candidate_count=0,
            missing_certificate_barrier_count=missing_barriers,
            scope_mismatch_barrier_count=scope_barriers,
            reason_codes=tuple(reasons),
        )

    def _candidate_subset(
        self,
        baseline: HeuristicBaselineResult,
    ) -> _CandidateSubset:
        """Apply the one hard search budget without losing safety retention.

        Baseline retention is authoritative about which generated candidates
        are protected.  Search may add protection for the selected baseline,
        emergency fallback, or an old producer's unknown-semantics candidate,
        but it never removes baseline protection.  The generator/proposers
        remain the recall boundary: this method cannot protect a candidate
        which was never generated.
        """

        candidates = baseline.retained_candidates
        limit = self.config.budget.candidate_limit
        by_id = {
            candidate.candidate_id: candidate for candidate in candidates
        }
        if len(by_id) != len(candidates):
            raise ValueError("search candidate IDs must be unique")
        reported_retained_ids = set(
            baseline.retention_report.retained_candidate_ids
        )
        if (
            len(reported_retained_ids)
            != len(baseline.retention_report.retained_candidate_ids)
            or reported_retained_ids != set(by_id)
        ):
            raise ValueError(
                "baseline retention report and retained candidates disagree"
            )
        input_ids = tuple(sorted(by_id))
        ordered_assessments = sort_assessments(
            baseline.assessments,
            posture=baseline.risk_posture,
        )
        assessment_id_sequence = tuple(
            assessment.candidate.candidate_id
            for assessment in ordered_assessments
        )
        assessment_ids = set(assessment_id_sequence)
        if (
            len(assessment_ids) != len(assessment_id_sequence)
            or assessment_ids != set(by_id)
        ):
            raise ValueError(
                "search candidates and heuristic assessments disagree"
            )
        ranked = tuple(
            by_id[assessment.candidate.candidate_id]
            for assessment in ordered_assessments
        )
        mandatory_ids = {
            baseline.selected_candidate.candidate_id,
            baseline.emergency_fallback.candidate_id,
            *baseline.retention_report.protected_candidate_ids,
            *(
                candidate.candidate_id
                for candidate in candidates
                if candidate.unknown_semantics
            ),
        }
        absent_mandatory = mandatory_ids.difference(by_id)
        if absent_mandatory:
            raise ValueError(
                "protected search candidates are absent: "
                + ", ".join(sorted(absent_mandatory))
            )
        ranked_mandatory = tuple(
            candidate.candidate_id
            for candidate in ranked
            if candidate.candidate_id in mandatory_ids
        )
        if len(mandatory_ids) > limit:
            overflow_drops = tuple(
                CandidateDropTrace(
                    candidate_id=candidate.candidate_id,
                    selected_indices=candidate.selected_indices,
                    reason="protected_candidate_set_exceeds_budget",
                    role_tags=candidate.role_tags,
                    unknown_semantics=candidate.unknown_semantics,
                )
                for candidate in ranked
            )
            return _CandidateSubset(
                candidates=(),
                trace=CandidateSelectionStageTrace(
                    candidate_limit=limit,
                    input_candidate_ids=input_ids,
                    protected_candidate_ids=ranked_mandatory,
                    mandatory_candidate_ids=(),
                    role_representative_candidate_ids=(),
                    ranked_fill_candidate_ids=(),
                    selected_candidate_ids=(),
                    dropped_candidate_ids=tuple(
                        candidate.candidate_id for candidate in ranked
                    ),
                    overflow=True,
                    retention_report=CandidateRetentionTrace(
                        input_count=len(candidates),
                        retained_candidate_ids=(),
                        protected_candidate_ids=ranked_mandatory,
                        covered_roles=(),
                        dropped=overflow_drops,
                        requested_limit=limit,
                        effective_count=0,
                    ),
                    reason_codes=(
                        "protected_candidate_set_exceeds_budget",
                    ),
                ),
            )

        selected_ids = set(mandatory_ids)
        covered_roles = {
            role
            for candidate in ranked
            if candidate.candidate_id in selected_ids
            for role in candidate.role_tags
            if not role.startswith("context:")
            and role != "unknown_semantics"
        }
        role_representative_ids: list[str] = []
        for candidate in ranked:
            if len(selected_ids) >= limit:
                break
            if candidate.candidate_id in selected_ids:
                continue
            roles = {
                role
                for role in candidate.role_tags
                if not role.startswith("context:")
                and role != "unknown_semantics"
            }
            if roles.difference(covered_roles):
                selected_ids.add(candidate.candidate_id)
                role_representative_ids.append(candidate.candidate_id)
                covered_roles.update(roles)

        ranked_fill_ids: list[str] = []
        for candidate in ranked:
            if len(selected_ids) >= limit:
                break
            if candidate.candidate_id in selected_ids:
                continue
            selected_ids.add(candidate.candidate_id)
            ranked_fill_ids.append(candidate.candidate_id)

        selected = tuple(
            candidate
            for candidate in ranked
            if candidate.candidate_id in selected_ids
        )
        dropped_ids = tuple(
            candidate.candidate_id
            for candidate in ranked
            if candidate.candidate_id not in selected_ids
        )
        selected_roles = tuple(
            sorted(
                {
                    role
                    for candidate in selected
                    for role in candidate.role_tags
                    if not role.startswith("context:")
                    and role != "unknown_semantics"
                }
            )
        )
        selection_drops = tuple(
            CandidateDropTrace(
                candidate_id=candidate.candidate_id,
                selected_indices=candidate.selected_indices,
                reason="lower_rank_after_role_diverse_retention",
                role_tags=candidate.role_tags,
                unknown_semantics=candidate.unknown_semantics,
            )
            for candidate in ranked
            if candidate.candidate_id not in selected_ids
        )
        return _CandidateSubset(
            candidates=selected,
            trace=CandidateSelectionStageTrace(
                candidate_limit=limit,
                input_candidate_ids=input_ids,
                protected_candidate_ids=ranked_mandatory,
                mandatory_candidate_ids=ranked_mandatory,
                role_representative_candidate_ids=tuple(
                    role_representative_ids
                ),
                ranked_fill_candidate_ids=tuple(ranked_fill_ids),
                selected_candidate_ids=tuple(
                    candidate.candidate_id for candidate in selected
                ),
                dropped_candidate_ids=dropped_ids,
                overflow=False,
                retention_report=CandidateRetentionTrace(
                    input_count=len(candidates),
                    retained_candidate_ids=tuple(
                        candidate.candidate_id for candidate in selected
                    ),
                    protected_candidate_ids=ranked_mandatory,
                    covered_roles=selected_roles,
                    dropped=selection_drops,
                    requested_limit=limit,
                    effective_count=len(selected),
                ),
            ),
        )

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

    def _probe_immediate_winning_continuation(
        self,
        arena: NativeSearchArena,
        parent: NativeSearchNode,
        baseline: HeuristicBaselineResult,
        *,
        actor: PlayerIndex,
        started: float,
        usage: _MutableUsage,
    ) -> tuple[CandidateSelection, NativeSearchNode] | None:
        """Retain the shortest exact attack-win fallback at a MAIN prompt.

        Root actions are still compared as complete turn continuations.  This
        probe is used only *inside* one such continuation, after the searched
        root action has resolved, so a safe setup action can precede the win.
        The next real decision replans from the observed state rather than
        committing to a speculative fixed sequence.
        """

        if self.config.tactical_probe_limit == 0:
            return None
        prompt = parent.parsed_observation.actionable_prompt
        if prompt is None or prompt.context != SelectContext.MAIN:
            return None
        assessment_by_id = {
            item.candidate.candidate_id: item
            for item in baseline.assessments
        }
        attack_by_id = {
            candidate.candidate_id: candidate
            for candidate in baseline.retained_candidates
            if any(
                isinstance(prompt.options[index], AttackOption)
                for index in candidate.selected_indices
            )
        }
        attacks = tuple(
            attack_by_id[assessment.candidate.candidate_id]
            for assessment in sort_assessments(
                tuple(
                    assessment_by_id[candidate_id]
                    for candidate_id in attack_by_id
                ),
                posture=baseline.risk_posture,
            )
        )[: self.config.tactical_probe_limit]
        for candidate in attacks:
            if (
                self._candidate_chance_status(candidate)
                != ChanceStatus.DETERMINISTIC
            ):
                continue
            probe = self._native_step(
                arena,
                parent,
                candidate.selected_indices,
                started=started,
                usage=usage,
            )
            result = successor_wins_oracle(
                probe.parsed_observation,
                root_player=actor,
            )
            if result.status == OracleStatus.PROVEN_TRUE:
                return candidate, probe
            arena.release(probe)
        return None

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
        horizon: SearchHorizon,
        opponent_dependent: bool,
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

        event_key_cache = _PublicEventKeyCache()
        chance_events = _ChanceEventLedger(
            root_player=self.root_player,
            event_key_cache=event_key_cache,
        )
        chance_events.seed(root.parsed_observation)
        root_knowledge_events = _RootKnowledgeEventLedger(
            root_player=self.root_player,
            event_key_cache=event_key_cache,
        )
        root_knowledge_events.observe(root.parsed_observation)
        root_safe_line_events = _RootSafeLineEventLedger(
            root_player=self.root_player,
            event_key_cache=event_key_cache,
        )
        root_safe_line_events.seed(root.parsed_observation)
        latest_trusted_root_view = root.parsed_observation
        latest_trusted_root_fingerprint = (
            self._trusted_root_view_fingerprint(latest_trusted_root_view)
        )
        actor_events_since_trusted_root = []
        chance_status = self._candidate_chance_status(candidate)
        milestone_dependency = (
            self._candidate_milestone_dependency_class(
                candidate,
                opponent_dependent=opponent_dependent,
            )
        )
        if (
            world.open_world_witness
            and milestone_dependency != OpponentDependencyClass.PUBLIC
        ):
            # A residual/open-world witness is simulator plumbing, not a
            # certified opponent profile or exact list.  Only a genuinely
            # hidden-independent PUBLIC milestone may cross that boundary.
            milestone_dependency = OpponentDependencyClass.UNRESOLVED
        tracker = BoundaryTracker(
            root=root.parsed_observation,
            root_player=self.root_player,
            horizon=horizon,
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
            elif (
                immediate_win.status == OracleStatus.PROVEN_FALSE
                and immediate_terminal.status == OracleStatus.PROVEN_FALSE
            ):
                tactical_oracle_fact = "root_successor_nonterminal"
            initial_tactical_oracle_fact = tactical_oracle_fact
            initial_visible_tactical_scope = (
                self._candidate_has_visible_tactical_scope(candidate)
            )
            depth = 1
            while True:
                usage.prompt_depth = max(usage.prompt_depth, depth)
                leaf_view = current.parsed_observation
                current_snapshot = leaf_view.snapshot
                current_actor = (
                    current_snapshot.decision_player_index
                    if current_snapshot is not None
                    else None
                )
                current_observer = (
                    current_snapshot.view_player_index
                    if current_snapshot is not None
                    else None
                )
                chance_events.observe(leaf_view)
                root_knowledge_events.observe(leaf_view)
                root_safe_line_events.observe_root(leaf_view)
                if current_observer == self.root_player:
                    latest_trusted_root_view = leaf_view
                    latest_trusted_root_fingerprint = (
                        self._trusted_root_view_fingerprint(leaf_view)
                    )
                    actor_events_since_trusted_root.clear()
                else:
                    # Native observations contain per-observer event deltas.
                    # Projection needs the whole public transition since the
                    # most recent trusted root snapshot, including hidden-zone
                    # invalidation evidence from intermediate forced prompts.
                    actor_events_since_trusted_root.extend(leaf_view.events)
                boundary = tracker.observe(leaf_view)
                if boundary.kind == BoundaryKind.PROMPT_CAP:
                    raise _CandidateDepthExhausted(
                        "candidate_prompt_depth_exhausted"
                    )
                if boundary.reached:
                    usage.strategic_boundaries += 1
                    is_terminal = bool(
                        current_snapshot is not None
                        and current_snapshot.is_finished
                    )
                    evaluation_view = leaf_view
                    used_root_projection = False
                    milestone_event_fingerprint: str | None = None
                    if is_terminal:
                        # CABT's typed result is public and exact.  Read it
                        # directly so an actor-private terminal observation
                        # never enters root-scoped knowledge or features.
                        leaf = self._evaluate_terminal_direct(
                            leaf_view,
                            boundary=boundary.kind.value,
                        )
                    else:
                        if current_observer != self.root_player:
                            try:
                                evaluation_view = project_successor_for_root(
                                    latest_trusted_root_view,
                                    replace(
                                        leaf_view,
                                        events=(
                                            root_knowledge_events.filter_nonroot_events(
                                                actor_events_since_trusted_root
                                            )
                                        ),
                                    ),
                                    root_player=self.root_player,
                                    root_observation_fingerprint=(
                                        latest_trusted_root_fingerprint
                                    ),
                                    candidate_id=candidate.candidate_id,
                                    boundary=boundary.kind.value,
                                    depth=depth,
                                )
                            except RootSuccessorProjectionError as exc:
                                raise _CandidateRootProjectionUnavailable(
                                    f"{exc.code}:{exc.message}"
                                ) from exc
                            used_root_projection = True
                            root_safe_line_events.append_projection(
                                evaluation_view.events
                            )
                        evaluation_snapshot = evaluation_view.snapshot
                        if (
                            evaluation_snapshot is None
                            or evaluation_snapshot.view_player_index
                            != self.root_player
                        ):
                            raise _CandidateRootProjectionUnavailable(
                                "projected successor is not a root view"
                            )
                        branch_knowledge_by_actor[self.root_player] = (
                            knowledge_for(self.root_player).update(
                                evaluation_view
                            )
                        )
                        actor_profile = (
                            None
                            if used_root_projection
                            else self._actor_profile(evaluation_view, world)
                        )
                        state = build_strategic_state(
                            evaluation_view,
                            definitions=self.definitions,
                            controlled_deck_profile=(
                                self.controlled_deck_profile
                            ),
                            root_player=self.root_player,
                            public_knowledge=knowledge_for(self.root_player),
                            actor_deck_profile=actor_profile,
                            opponent_deck_profile=(
                                None
                                if used_root_projection
                                else world.opponent_deck_profile
                            ),
                            belief_summary=(
                                baseline.strategic_state.belief_summary
                            ),
                        )
                        # The native/projection observation stays an ordinary
                        # per-cursor delta for knowledge ingestion.  Only the
                        # evaluator sees this synthetic cumulative root-safe
                        # line stream, and no synthetic observation is ever
                        # submitted to CABT.
                        milestone_state = replace(
                            state,
                            observation=replace(
                                state.observation,
                                events=root_safe_line_events.snapshot(),
                            ),
                        )
                        milestone_event_fingerprint = hashlib.sha256(
                            canonical_json(
                                milestone_state.observation.events
                            ).encode("utf-8")
                        ).hexdigest()
                        leaf = evaluate_leaf(
                            milestone_state,
                            boundary=boundary.kind.value,
                            baseline_state=baseline.strategic_state,
                            learned_model=self.learned_value_advisor,
                            prefer_learned=(
                                self.config.prefer_learned_value
                            ),
                        )
                    usage.candidates_completed += 1
                    random_events = chance_events.count_at_boundary(
                        current_observer
                    )
                    evaluation_snapshot = evaluation_view.snapshot
                    evaluation_is_root_safe = bool(
                        is_terminal
                        or (
                            evaluation_snapshot is not None
                            and evaluation_snapshot.view_player_index
                            == self.root_player
                        )
                    )
                    public_outcome_certificate = bool(
                        evaluation_is_root_safe
                        and chance_status == ChanceStatus.DETERMINISTIC
                        and random_events == 0
                        and tactical_oracle_fact
                        == initial_tactical_oracle_fact
                        and (
                            initial_tactical_oracle_fact
                            in {
                                "immediate_legal_winning_line",
                                "immediate_terminal_draw",
                                "immediate_terminal_loss",
                            }
                            or (
                                initial_tactical_oracle_fact
                                == "root_successor_nonterminal"
                                and leaf.terminal_result is None
                            )
                        )
                    )
                    visible_tactical_proof = bool(
                        initial_visible_tactical_scope
                        and public_outcome_certificate
                    )
                    opponent_dependency = self._candidate_dependency_class(
                        candidate,
                        opponent_dependent=opponent_dependent,
                        visible_tactical_proof=visible_tactical_proof,
                    )
                    if (
                        world.open_world_witness
                        and opponent_dependency
                        != OpponentDependencyClass.PUBLIC
                    ):
                        opponent_dependency = (
                            OpponentDependencyClass.UNRESOLVED
                        )
                    milestone_certificate = bool(
                        not is_terminal
                        and evaluation_is_root_safe
                        and leaf.deterministic_milestones is not None
                        and milestone_dependency
                        != OpponentDependencyClass.UNRESOLVED
                    )
                    return _RolloutEvaluation(
                        result=CandidateWorldResult(
                            candidate_id=candidate.candidate_id,
                            world_id=world.world_id,
                            posterior_weight=world.sample_weight,
                            sample_weight=world.sample_weight,
                            represented_mass=world.represented_mass,
                            validation_mass=world.validation_mass,
                            utility=leaf.utility,
                            leaf_confidence=leaf.overall_confidence,
                            terminal_result=leaf.terminal_result,
                            latency_seconds=(
                                time.monotonic() - candidate_started
                            ),
                            random_event_count=random_events,
                            chance_status=chance_status,
                            tactical_oracle_fact=tactical_oracle_fact,
                            root_outcome_class=self._typed_root_outcome(
                                leaf.terminal_result,
                                tactical_oracle_fact,
                            ),
                            opponent_dependency=opponent_dependency,
                            visible_tactical_proof=visible_tactical_proof,
                            public_outcome_certificate=(
                                public_outcome_certificate
                            ),
                            deterministic_milestones=(
                                leaf.deterministic_milestones
                            ),
                            milestone_event_fingerprint=(
                                milestone_event_fingerprint
                                if leaf.deterministic_milestones is not None
                                else None
                            ),
                            milestone_opponent_dependency=(
                                milestone_dependency
                                if milestone_certificate
                                else OpponentDependencyClass.UNRESOLVED
                            ),
                            milestone_certificate=milestone_certificate,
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
                    # A stable common variate makes opponent-mixture choices
                    # independent of candidate execution order.  Do not use
                    # loop ordinals here: world-major rotation is a scheduling
                    # detail, not part of the counterfactual state.
                    seed=self._continuation_seed(
                        self.config.seed,
                        world.world_id,
                        actor,
                        depth,
                    ),
                    opponent_mixture=self.config.opponent_mixture,
                    risk_posture=continuation.risk_posture,
                )
                if decision.is_chance_prompt or decision.candidate is None:
                    raise ValueError(
                        "manual_coin_chance_node_requires_explicit_branching"
                    )
                probed_win = self._probe_immediate_winning_continuation(
                    arena,
                    current,
                    continuation,
                    actor=actor,
                    started=started,
                    usage=usage,
                )
                chosen_continuation = (
                    probed_win[0]
                    if probed_win is not None
                    else decision.candidate
                )
                chance_status = self._combine_chance_status(
                    chance_status,
                    self._candidate_chance_status(chosen_continuation),
                )
                continuation_milestone_dependency = (
                    self._candidate_milestone_dependency_class(
                        chosen_continuation,
                        opponent_dependent=opponent_dependent,
                        deck_profile=actor_profile,
                    )
                )
                if (
                    actor != self.root_player
                    and not opponent_dependent
                    and continuation_milestone_dependency
                    == OpponentDependencyClass.PUBLIC
                ):
                    # Choosing the opponent's public action still depended on
                    # a concrete hidden world when no profile-stratified
                    # schedule was requested.
                    continuation_milestone_dependency = (
                        OpponentDependencyClass.EXACT_LIST
                    )
                if (
                    world.open_world_witness
                    and continuation_milestone_dependency
                    != OpponentDependencyClass.PUBLIC
                ):
                    continuation_milestone_dependency = (
                        OpponentDependencyClass.UNRESOLVED
                    )
                milestone_dependency = self._combine_dependency_class(
                    milestone_dependency,
                    continuation_milestone_dependency,
                )
                if probed_win is not None:
                    tactical_oracle_fact = (
                        "complete_line_terminal_win"
                        if actor == self.root_player
                        else "complete_line_terminal_loss"
                    )
                if actor == self.root_player:
                    continuations.append(
                        ContinuationRecord(
                            world_id=world.world_id,
                            root_candidate_id=candidate.candidate_id,
                            depth=depth,
                            actor=actor,
                            candidate=chosen_continuation,
                        )
                    )
                usage.resolution_segments += 1
                next_node = (
                    probed_win[1]
                    if probed_win is not None
                    else self._native_step(
                        arena,
                        current,
                        chosen_continuation.selected_indices,
                        started=started,
                        usage=usage,
                    )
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
    def _continuation_seed(
        base_seed: int,
        world_id: str,
        actor: PlayerIndex,
        depth: int,
    ) -> int:
        """Return a common variate unaffected by evaluation scheduling."""

        return int.from_bytes(
            hashlib.sha256(
                (
                    f"{base_seed}:{world_id}:{int(actor)}:{depth}"
                ).encode("utf-8")
            ).digest()[:8],
            "big",
        )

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
        transition = next(
            (
                item
                for item in baseline.transitions
                if item.candidate_id == chosen.candidate_id
            ),
            None,
        )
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
            root_transition=transition,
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
        candidate_selection: CandidateSelectionStageTrace,
        candidate_chance_analysis: CandidateChanceAnalysisTrace,
        gate: SearchGateDecision,
        route: SearchRouteDecision,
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
        route_evidence = (
            ("mode", route.mode.value),
            ("represented_mass", f"{route.represented_mass:.12g}"),
            ("completed_mass", f"{route.completed_mass:.12g}"),
            ("validatable_mass", f"{route.validatable_mass:.12g}"),
            (
                "open_world_probability",
                f"{route.open_world_probability:.12g}",
            ),
        )
        retention = baseline.retention_report
        retention_trace = CandidateRetentionTrace(
            input_count=retention.input_count,
            retained_candidate_ids=retention.retained_candidate_ids,
            protected_candidate_ids=retention.protected_candidate_ids,
            covered_roles=retention.covered_roles,
            dropped=tuple(
                CandidateDropTrace(
                    candidate_id=drop.candidate_id,
                    selected_indices=drop.selected_indices,
                    reason=drop.reason,
                    role_tags=drop.role_tags,
                    unknown_semantics=drop.unknown_semantics,
                )
                for drop in retention.dropped
            ),
            requested_limit=retention.requested_limit,
            effective_count=retention.effective_count,
        )
        candidate_selection_evidence = (
            ("candidate_limit", str(candidate_selection.candidate_limit)),
            (
                "input_count",
                str(len(candidate_selection.input_candidate_ids)),
            ),
            (
                "protected_count",
                str(len(candidate_selection.protected_candidate_ids)),
            ),
            (
                "retained_mandatory_count",
                str(len(candidate_selection.mandatory_candidate_ids)),
            ),
            (
                "selected_count",
                str(len(candidate_selection.selected_candidate_ids)),
            ),
        )
        protected_candidate_ids = frozenset(
            candidate_selection.protected_candidate_ids
        )
        structured_reasons = (
            SearchReasonTrace(
                stage="candidate_selection",
                code=(
                    "protected_candidate_set_exceeds_budget"
                    if candidate_selection.overflow
                    else "candidate_budget_applied"
                ),
                disposition=(
                    SearchDisposition.REJECT
                    if candidate_selection.overflow
                    else SearchDisposition.ADMIT
                ),
                evidence=candidate_selection_evidence,
            ),
            *(
                SearchReasonTrace(
                    stage="candidate_selection",
                    code=(
                        "protected_candidate_not_evaluated"
                        if candidate_selection.overflow
                        else "baseline_protected_candidate_retained"
                    ),
                    disposition=(
                        SearchDisposition.PROTECTED_NOT_EVALUATED
                        if candidate_selection.overflow
                        else SearchDisposition.RETAIN_MANDATORY
                    ),
                    candidate_id=candidate_id,
                )
                for candidate_id in (
                    candidate_selection.protected_candidate_ids
                    if candidate_selection.overflow
                    else candidate_selection.mandatory_candidate_ids
                )
            ),
            *(
                SearchReasonTrace(
                    stage="candidate_selection",
                    code="role_representative_retained",
                    disposition=SearchDisposition.RETAIN_ROLE_REPRESENTATIVE,
                    candidate_id=candidate_id,
                )
                for candidate_id in (
                    candidate_selection.role_representative_candidate_ids
                )
            ),
            *(
                SearchReasonTrace(
                    stage="candidate_selection",
                    code="policy_ranking_fill_retained",
                    disposition=SearchDisposition.RETAIN_RANKED_FILL,
                    candidate_id=candidate_id,
                )
                for candidate_id in (
                    candidate_selection.ranked_fill_candidate_ids
                )
            ),
            *(
                SearchReasonTrace(
                    stage="candidate_selection",
                    code="candidate_budget_excluded",
                    disposition=SearchDisposition.EXCLUDE,
                    candidate_id=candidate_id,
                )
                for candidate_id in (
                    candidate_selection.dropped_candidate_ids
                    if not candidate_selection.overflow
                    else ()
                )
            ),
            *(
                SearchReasonTrace(
                    stage="candidate_selection",
                    code="candidate_not_evaluated_after_protected_overflow",
                    disposition=SearchDisposition.NOT_EVALUATED,
                    candidate_id=candidate_id,
                )
                for candidate_id in (
                    candidate_selection.dropped_candidate_ids
                    if candidate_selection.overflow
                    else ()
                )
                if candidate_id
                not in protected_candidate_ids
            ),
            *(
                SearchReasonTrace(
                    stage="candidate_chance_analysis",
                    code=code,
                    disposition=candidate.disposition,
                    candidate_id=candidate.candidate_id,
                    evidence=tuple(
                        (key, value)
                        for key, value in (
                            (
                                "comparison_scope_id",
                                candidate.comparison_scope_id,
                            ),
                            (
                                "original_rank",
                                None
                                if candidate.original_rank is None
                                else str(candidate.original_rank),
                            ),
                            (
                                "chance_rank",
                                None
                                if candidate.chance_rank is None
                                else str(candidate.chance_rank),
                            ),
                        )
                        if value is not None
                    ),
                )
                for candidate in candidate_chance_analysis.candidates
                for code in candidate.reason_codes
            ),
            *(
                SearchReasonTrace(
                    stage="candidate_chance_diagnostics",
                    code=code,
                    disposition=SearchDisposition.RECORD,
                )
                for code in candidate_chance_analysis.reason_codes
            ),
            *(
                SearchReasonTrace(
                    stage="gate",
                    code=code,
                    disposition=(
                        SearchDisposition.ADMIT
                        if gate.should_search
                        else SearchDisposition.REJECT
                    ),
                )
                for code in gate.reason_codes
            ),
            *(
                SearchReasonTrace(
                    stage="route",
                    code=code,
                    disposition=(
                        SearchDisposition.DOWNGRADE
                        if route.effective_horizon != route.requested_horizon
                        else SearchDisposition.ADMIT
                    ),
                    evidence=route_evidence,
                )
                for code in route.reason_codes
            ),
            *(
                SearchReasonTrace(
                    stage="aggregation",
                    code=code,
                    disposition=(
                        SearchDisposition(override.status.value)
                        if override is not None
                        else SearchDisposition.NOT_RUN
                    ),
                    candidate_id=(
                        override.chosen_candidate_id
                        if override is not None
                        else None
                    ),
                )
                for code in (
                    override.reason_codes if override is not None else ()
                )
            ),
            *(
                SearchReasonTrace(
                    stage="native_rollout",
                    code=failure.category,
                    disposition=SearchDisposition.EXCLUDE,
                    candidate_id=failure.candidate_id,
                    world_id=failure.world_id,
                    evidence=(("diagnostic", failure.diagnostic),),
                )
                for failure in failures
            ),
            *(
                SearchReasonTrace(
                    stage="candidate_rollout",
                    code=result.failure_code,
                    disposition=SearchDisposition.EXCLUDE,
                    candidate_id=result.candidate_id,
                    world_id=result.world_id,
                )
                for result in results
                if result.failure_code is not None
            ),
            *(
                SearchReasonTrace(
                    stage="world_round",
                    code=diagnostic,
                    disposition=(
                        SearchDisposition.RECORD
                        if round_.complete
                        else SearchDisposition.EXCLUDE
                    ),
                    world_id=round_.world_id,
                )
                for round_ in rounds
                for diagnostic in round_.diagnostics
            ),
            *(
                SearchReasonTrace(
                    stage="fallback",
                    code=code,
                    disposition=SearchDisposition.RETAIN_BASELINE,
                )
                for code in fallback_reason
            ),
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
                ("joint_plan_graph", JOINT_PLAN_GRAPH_VERSION),
                ("strategic_state", STRATEGIC_STATE_VERSION),
                ("resource_ledger", RESOURCE_LEDGER_VERSION),
                ("baseline", HEURISTIC_BASELINE_VERSION),
                ("contracts", HEURISTIC_CONTRACTS_VERSION),
                ("deck_profile", DECK_PROFILE_SCHEMA_VERSION),
                ("planner_annotation", PLANNER_ANNOTATION_VERSION),
                ("resolution_intent", RESOLUTION_INTENT_VERSION),
                ("strategic_transition", STRATEGIC_TRANSITION_VERSION),
                (
                    "root_successor_projection",
                    ROOT_SUCCESSOR_PROJECTION_VERSION,
                ),
            ),
            budget_config=self.config.budget,
            aggregation_config=(
                ("aggregation_version", AGGREGATION_VERSION),
                ("engine_version", self.config.version),
                ("configured_horizon", route.requested_horizon.value),
                ("effective_horizon", route.effective_horizon.value),
                ("search_mode", route.mode.value),
                (
                    "horizon_route_reasons",
                    "|".join(route.reason_codes),
                ),
                ("route_belief_health", route.belief_health),
                (
                    "route_capability_concentration",
                    route.capability_concentration,
                ),
                ("route_represented_mass", route.represented_mass),
                ("route_completed_mass", route.completed_mass),
                ("route_validatable_mass", route.validatable_mass),
                (
                    "route_open_world_probability",
                    route.open_world_probability,
                ),
                (
                    "route_opponent_profile_validated_mass",
                    route.opponent_profile_validated_mass,
                ),
                ("route_heuristic_margin", route.heuristic_margin),
                ("route_irreversible", route.irreversible),
                ("route_prize_relevant", route.prize_relevant),
                ("route_opponent_dependent", route.opponent_dependent),
                ("risk_posture", baseline.risk_posture.value),
                (
                    "risk_posture_policy_version",
                    baseline.risk_posture_decision.version,
                ),
                (
                    "risk_posture_reason_codes",
                    "|".join(
                        baseline.risk_posture_decision.reason_codes
                    ),
                ),
                (
                    "risk_posture_proof_gaps",
                    "|".join(baseline.risk_posture_decision.proof_gaps),
                ),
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
                    transition=TransitionTraceSummary.from_transition(
                        next(
                            transition
                            for transition in baseline.transitions
                            if transition.candidate_id
                            == candidate.candidate_id
                        )
                    ),
                    joint_plan_graph_fingerprint=(
                        baseline.strategic_state.plan_graph.fingerprint
                    ),
                    joint_plan_routes_lost=(
                        assessment_by_id[candidate.candidate_id]
                        .plan_impact.routes_lost
                        if assessment_by_id[candidate.candidate_id].plan_impact
                        is not None
                        else ()
                    ),
                    joint_plan_plans_disabled=(
                        assessment_by_id[candidate.candidate_id]
                        .plan_impact.plans_disabled
                        if assessment_by_id[candidate.candidate_id].plan_impact
                        is not None
                        else ()
                    ),
                    joint_plan_opportunity_cost_count=(
                        len(
                            assessment_by_id[candidate.candidate_id]
                            .plan_impact.opportunity_costs
                        )
                        if assessment_by_id[candidate.candidate_id].plan_impact
                        is not None
                        else 0
                    ),
                    joint_plan_conflict_count=(
                        len(
                            assessment_by_id[candidate.candidate_id]
                            .plan_impact.conflicts
                        )
                        if assessment_by_id[candidate.candidate_id].plan_impact
                        is not None
                        else 0
                    ),
                    joint_plan_resource_slack_delta=(
                        assessment_by_id[candidate.candidate_id]
                        .plan_impact.resource_slack_delta
                        if assessment_by_id[candidate.candidate_id].plan_impact
                        is not None
                        else None
                    ),
                    joint_plan_deadline_slack_delta=(
                        assessment_by_id[candidate.candidate_id]
                        .plan_impact.deadline_slack_delta
                        if assessment_by_id[candidate.candidate_id].plan_impact
                        is not None
                        else None
                    ),
                    joint_plan_categorical=(
                        assessment_by_id[candidate.candidate_id]
                        .plan_impact.categorical
                        if assessment_by_id[candidate.candidate_id].plan_impact
                        is not None
                        else False
                    ),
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
                    sample_weight=float(result.sample_weight),
                    represented_mass=float(result.represented_mass),
                    validation_mass=float(result.validation_mass),
                    chance_status=result.chance_status,
                    chance_coverage=float(result.chance_coverage),
                    chance_method=result.chance_method,
                    chance_sample_count=result.chance_sample_count,
                    chance_uncertainty=result.chance_uncertainty,
                    opponent_dependency=result.opponent_dependency,
                    evidence_class=result.evidence_class,
                    visible_tactical_proof=result.visible_tactical_proof,
                    public_outcome_certificate=(
                        result.public_outcome_certificate
                    ),
                    root_outcome_class=(
                        result.root_outcome_class.value
                        if result.root_outcome_class is not None
                        else None
                    ),
                    deterministic_milestones=(
                        result.deterministic_milestones
                    ),
                    milestone_event_fingerprint=(
                        result.milestone_event_fingerprint
                    ),
                    milestone_opponent_dependency=(
                        result.milestone_opponent_dependency
                    ),
                    milestone_certificate=(
                        result.milestone_certificate
                    ),
                )
                for result in results
            ),
            candidate_estimates=tuple(
                EstimateTrace(
                    candidate_id=estimate.candidate_id,
                    paired_worlds=estimate.paired_worlds,
                    paired_weight_covered=(
                        estimate.paired_validated_mass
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
                    sample_mass=estimate.sample_mass,
                    represented_mass=estimate.represented_mass,
                    completed_mass=estimate.completed_mass,
                    validated_mass=estimate.validated_mass,
                    paired_validated_mass=(
                        estimate.paired_validated_mass
                    ),
                    agreement_mass=estimate.agreement_mass,
                    paired_chance_status=estimate.paired_chance_status,
                    paired_chance_coverage=(
                        estimate.paired_chance_coverage
                    ),
                    paired_chance_methods=(
                        estimate.paired_chance_methods
                    ),
                    paired_chance_sample_count=(
                        estimate.paired_chance_sample_count
                    ),
                    paired_chance_uncertainty=(
                        estimate.paired_chance_uncertainty
                    ),
                    paired_dependency_class=(
                        estimate.paired_dependency_class
                    ),
                    paired_evidence_class=estimate.paired_evidence_class,
                    required_strata=estimate.required_strata,
                    completed_required_strata=(
                        estimate.completed_required_strata
                    ),
                    paired_required_strata=(
                        estimate.paired_required_strata
                    ),
                    missing_required_strata=(
                        estimate.missing_required_strata
                    ),
                    losing_required_strata=(
                        estimate.losing_required_strata
                    ),
                    profile_schedule_consistent=(
                        estimate.profile_schedule_consistent
                    ),
                    profile_schedule_group=(
                        estimate.profile_schedule_group
                    ),
                    pairing_schedule_ids=estimate.pairing_schedule_ids,
                    paired_candidate_milestones=(
                        estimate.paired_candidate_milestones
                    ),
                    paired_baseline_milestones=(
                        estimate.paired_baseline_milestones
                    ),
                    paired_milestone_relations=(
                        estimate.paired_milestone_relations
                    ),
                    paired_milestone_dependency_class=(
                        estimate.paired_milestone_dependency_class
                    ),
                    paired_milestone_certificate=(
                        estimate.paired_milestone_certificate
                    ),
                    milestone_losing_required_strata=(
                        estimate.milestone_losing_required_strata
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
            baseline_candidate_retention=retention_trace,
            candidate_selection=candidate_selection,
            candidate_chance_analysis=candidate_chance_analysis,
            structured_reasons=structured_reasons,
            override_basis=(
                override.basis if override is not None else None
            ) or "none",
            override_evidence_class=(
                override.evidence_class if override is not None else None
            ) or "unresolved",
        )

    def search(
        self,
        parsed: ParsedObservation,
        *,
        baseline: HeuristicBaselineResult,
        worlds: WorldBatch,
        candidate_chance_certificates: Sequence[
            CandidateChanceCertificate
        ] = (),
        candidate_chance_candidates: Sequence[CandidateChanceTrace] = (),
        candidate_chance_belief_fingerprint: str | None = None,
        candidate_chance_builder: Callable[
            [tuple[CandidateSelection, ...]],
            tuple[
                Sequence[CandidateChanceCertificate],
                Sequence[CandidateChanceTrace],
            ],
        ]
        | None = None,
    ) -> SearchResult:
        """Search common worlds and override only on paired evidence."""

        if candidate_chance_builder is not None and (
            candidate_chance_certificates or candidate_chance_candidates
        ):
            raise ValueError(
                "candidate chance evidence must be supplied either eagerly "
                "or through the builder"
            )

        started = time.monotonic()
        usage = _MutableUsage()
        gate = self.gate(baseline, worlds)
        route = self.route(baseline, worlds)
        candidate_subset = self._candidate_subset(baseline)
        candidates = candidate_subset.candidates
        if candidate_subset.trace.overflow:
            overflow_reasons = set(gate.reason_codes)
            overflow_reasons.discard("search_impact_and_health_gate_passed")
            overflow_reasons.add("protected_candidate_set_exceeds_budget")
            gate = SearchGateDecision(
                should_search=False,
                reason_codes=tuple(sorted(overflow_reasons)),
            )
        baseline_id = baseline.selected_candidate.candidate_id
        if candidates and baseline_id not in {
            candidate.candidate_id for candidate in candidates
        }:
            raise ValueError("search candidate set omitted heuristic baseline")
        if not gate.should_search:
            chance_analysis = self._chance_not_run(
                "candidate_chance_not_run_protected_overflow"
                if candidate_subset.trace.overflow
                else "candidate_chance_not_run_search_gate_closed"
            )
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
                candidate_selection=candidate_subset.trace,
                candidate_chance_analysis=(
                    chance_analysis
                ),
                gate=gate,
                route=route,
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
                route=route,
                rounds=(),
                override_decision=None,
                outgoing_intent=baseline.outgoing_intent,
                trace=trace,
            )

        selected_ids = {
            candidate.candidate_id for candidate in candidates
        }
        assessments_by_id = {
            assessment.candidate.candidate_id: assessment
            for assessment in baseline.assessments
        }
        selected_assessments = tuple(
            assessments_by_id[candidate.candidate_id]
            for candidate in candidates
        )
        chance_builder_failed = False
        if candidate_chance_builder is not None:
            try:
                built = candidate_chance_builder(candidates)
                if not isinstance(built, tuple) or len(built) != 2:
                    raise TypeError(
                        "candidate chance builder must return two sequences"
                    )
                chance_certificates = tuple(built[0])
                chance_candidates = tuple(built[1])
                if candidates and not chance_candidates:
                    raise ValueError(
                        "candidate chance builder omitted selected candidate "
                        "diagnostics"
                    )
            except Exception:
                chance_builder_failed = True
                chance_certificates = ()
                chance_candidates = tuple(
                    CandidateChanceTrace(
                        candidate_id=candidate.candidate_id,
                        disposition=SearchDisposition.NOT_EVALUATED,
                        reason_codes=("candidate_chance_builder_failed",),
                    )
                    for candidate in candidates
                )
        else:
            chance_certificates = candidate_chance_certificates
            chance_candidates = candidate_chance_candidates
            if all(
                isinstance(item, CandidateChanceCertificate)
                for item in chance_certificates
            ):
                chance_certificates = tuple(
                    item
                    for item in chance_certificates
                    if item.candidate_id in selected_ids
                )
            if all(
                isinstance(item, CandidateChanceTrace)
                for item in chance_candidates
            ):
                chance_candidates = tuple(
                    item
                    for item in chance_candidates
                    if item.candidate_id in selected_ids
                )
        _, chance_analysis = self._chance_diagnosed_assessments(
            selected_assessments,
            baseline=baseline,
            certificates=chance_certificates,
            candidate_traces=chance_candidates,
            belief_fingerprint=candidate_chance_belief_fingerprint,
        )
        if chance_builder_failed:
            chance_analysis = replace(
                chance_analysis,
                reason_codes=(
                    "candidate_chance_builder_failed",
                    *chance_analysis.reason_codes,
                ),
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
                    for candidate in ordered:
                        schedule.append(
                            f"{world.world_id}:{candidate.candidate_id}"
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
                                horizon=route.effective_horizon,
                                opponent_dependent=route.opponent_dependent,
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
                                    posterior_weight=world.sample_weight,
                                    sample_weight=world.sample_weight,
                                    represented_mass=world.represented_mass,
                                    validation_mass=world.validation_mass,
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
                        except _CandidateRootProjectionUnavailable as exc:
                            usage.candidates_completed += 1
                            code = "candidate_root_projection_unavailable"
                            results.append(
                                CandidateWorldResult(
                                    candidate_id=candidate.candidate_id,
                                    world_id=world.world_id,
                                    posterior_weight=world.sample_weight,
                                    sample_weight=world.sample_weight,
                                    represented_mass=world.represented_mass,
                                    validation_mass=world.validation_mass,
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
                                    posterior_weight=world.sample_weight,
                                    sample_weight=world.sample_weight,
                                    represented_mass=world.represented_mass,
                                    validation_mass=world.validation_mass,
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
                                    posterior_weight=world.sample_weight,
                                    sample_weight=world.sample_weight,
                                    represented_mass=world.represented_mass,
                                    validation_mass=world.validation_mass,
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
                            posterior_weight=world.sample_weight,
                            sample_weight=world.sample_weight,
                            represented_mass=world.represented_mass,
                            validation_mass=world.validation_mass,
                            stratum_id=(world.stratum_id or world.world_id),
                            required_for_profile_agreement=(
                                route.opponent_dependent
                            ),
                            evaluation_schedule_group=(
                                world.evaluation_schedule_group
                            ),
                            results=tuple(results),
                            complete=complete,
                            diagnostics=tuple(round_diagnostics),
                        )
                    )
                except SearchBudgetExceeded:
                    timed_out = True
                    rounds.append(
                        WorldEvaluationRound(
                            world_id=world.world_id,
                            posterior_weight=world.sample_weight,
                            sample_weight=world.sample_weight,
                            represented_mass=world.represented_mass,
                            validation_mass=world.validation_mass,
                            stratum_id=(world.stratum_id or world.world_id),
                            required_for_profile_agreement=(
                                route.opponent_dependent
                            ),
                            evaluation_schedule_group=(
                                world.evaluation_schedule_group
                            ),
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
                            posterior_weight=world.sample_weight,
                            sample_weight=world.sample_weight,
                            represented_mass=world.represented_mass,
                            validation_mass=world.validation_mass,
                            stratum_id=(world.stratum_id or world.world_id),
                            required_for_profile_agreement=(
                                route.opponent_dependent
                            ),
                            evaluation_schedule_group=(
                                world.evaluation_schedule_group
                            ),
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
            candidate_selection=candidate_subset.trace,
            candidate_chance_analysis=chance_analysis,
            gate=gate,
            route=route,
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
                and chosen.candidate_id == baseline.selected_candidate.candidate_id
                else ()
            ),
        )
        return SearchResult(
            selected_candidate=chosen,
            heuristic_baseline=baseline.selected_candidate,
            emergency_fallback=baseline.emergency_fallback,
            gate=gate,
            route=route,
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
    "SearchMode",
    "SearchRouteDecision",
    "SearchResult",
]
