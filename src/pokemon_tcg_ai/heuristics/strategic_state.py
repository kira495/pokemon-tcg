"""Pure per-decision strategic-state composition."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from ..models import CardDefinitionIndex, PlayerIndex
from ..observation import ParsedObservation
from .contracts import DeckProfile
from .deck_probability import (
    ControlledDeckBelief,
    build_controlled_deck_belief,
)
from .facts import BoardSurvivalFacts, board_survival_facts
from .knowledge import (
    PublicKnowledgeState,
    ResourceLedger,
    build_resource_ledger,
)
from .oracles import (
    OracleResult,
    concrete_deck_out_oracle,
    immediate_no_board_loss_oracle,
    printed_attack_readiness_oracle,
    terminal_result_oracle,
)
from .opponent import (
    ControlProjection,
    OpponentScenarioSet,
    ThreatEnvelope,
    build_control_projection,
    build_opponent_scenario_set,
    build_threat_envelopes,
)
from .plans import (
    AttackState,
    Obligation,
    Plan,
    PrizeRoute,
    PlanKind,
    PlanStatus,
    build_attack_states,
    build_obligations,
    build_plans,
    build_prize_routes,
)
from .plan_graphs import (
    JointPlanGraph,
    build_joint_plan_graph,
    find_compatibility_certificate,
    project_obligations,
    project_plans,
)
from .redaction import redact_observation_for_opponent
from .transitions import TransitionSurface, build_transition_surface


STRATEGIC_STATE_VERSION = "strategic-state.v11"


@dataclass(frozen=True, kw_only=True)
class StrategicUncertainty:
    code: str
    detail: str
    confidence: float


@dataclass(frozen=True, kw_only=True)
class StrategicState:
    observation: ParsedObservation
    root_player: PlayerIndex
    decision_player: PlayerIndex
    controlled_deck_profile: DeckProfile
    controlled_deck_belief: ControlledDeckBelief | None
    actor_deck_profile: DeckProfile | None
    opponent_deck_profile: DeckProfile | None
    public_knowledge: PublicKnowledgeState
    belief_summary: Any
    opponent_scenarios: OpponentScenarioSet | None
    threat_envelopes: tuple[ThreatEnvelope, ...]
    control_projection: ControlProjection | None
    # Observer-scoped ledgers: slot i is player i's own evidence perspective.
    # The root slot is built over the full root observation plus the root's
    # exact DeckProfile.  The opponent slot is built over an opponent-
    # perspective redaction of the same observation (root-private hand/deck/
    # Prize identities hidden, root exact-deck residual withheld), so a
    # simulated opponent actor may consult its slot without reading
    # root-private identities.  Full actor-perspective reasoning still
    # rebuilds the state from that actor's own observation and knowledge
    # (see search.engine's continuation path).
    resource_ledgers: tuple[ResourceLedger, ResourceLedger]
    transition_surface: TransitionSurface | None
    attack_states: tuple[AttackState, ...]
    prize_routes: tuple[PrizeRoute, ...]
    survival_states: tuple[
        BoardSurvivalFacts | None,
        BoardSurvivalFacts | None,
    ]
    plan_graphs: tuple[JointPlanGraph, JointPlanGraph]
    plans: tuple[Plan, ...]
    obligations: tuple[Obligation, ...]
    oracles: tuple[OracleResult, ...]
    uncertainty: tuple[StrategicUncertainty, ...]
    fingerprint: str
    version: str = STRATEGIC_STATE_VERSION

    @property
    def resource_ledger(self) -> ResourceLedger:
        """The decision actor's own observer-scoped ledger.

        When the decision player is the root this is the full root-observer
        evidence; when the decision player is the opponent this is the
        redacted opponent-perspective ledger, which never proves a
        root-private hand/deck/Prize identity.
        """
        return self.resource_ledgers[int(self.decision_player)]

    @property
    def plan_graph(self) -> JointPlanGraph:
        """The decision actor's observer-scoped joint plan graph."""

        return self.plan_graphs[int(self.decision_player)]


def _jsonable(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {
            str(key): _jsonable(item)
            for key, item in sorted(
                value.items(),
                key=lambda pair: str(pair[0]),
            )
        }
    if isinstance(value, (tuple, list)):
        return [_jsonable(item) for item in value]
    if isinstance(value, (set, frozenset)):
        return sorted((_jsonable(item) for item in value), key=repr)
    if hasattr(value, "value"):
        return _jsonable(value.value)
    return value


def _belief_summary_fingerprint_payload(
    belief_summary: Any,
) -> dict[str, Any] | None:
    """Commit exactly the belief-summary fields exposed to learning."""

    if belief_summary is None:
        return None
    diagnostics = getattr(belief_summary, "diagnostics", None)
    return {
        "confidence": getattr(belief_summary, "confidence", None),
        "hypothesis_count": getattr(
            belief_summary,
            "hypothesis_count",
            None,
        ),
        "effective_hypothesis_count": getattr(
            belief_summary,
            "effective_hypothesis_count",
            None,
        ),
        "unknown_component_weight": getattr(
            belief_summary,
            "unknown_component_weight",
            None,
        ),
        "exact_list_concentration": getattr(
            belief_summary,
            "exact_list_concentration",
            None,
        ),
        "belief_health": getattr(
            belief_summary,
            "belief_health",
            None,
        ),
        "open_world_probability": getattr(
            belief_summary,
            "open_world_probability",
            None,
        ),
        "posterior_entropy": getattr(
            belief_summary,
            "posterior_entropy",
            None,
        ),
        "normalized_entropy": getattr(
            belief_summary,
            "normalized_entropy",
            None,
        ),
        "diagnostic_count": (
            None if diagnostics is None else len(tuple(diagnostics))
        ),
    }


def _fingerprint(
    parsed: ParsedObservation,
    *,
    root_player: PlayerIndex,
    decision_player: PlayerIndex,
    deck_profile: DeckProfile,
    controlled_deck_belief: ControlledDeckBelief | None,
    actor_deck_profile: DeckProfile | None,
    opponent_deck_profile: DeckProfile | None,
    public_knowledge: PublicKnowledgeState,
    belief_summary: Any,
    opponent_scenarios: OpponentScenarioSet | None,
    control_projection: ControlProjection | None,
    ledger: ResourceLedger,
    opponent_ledger: ResourceLedger,
    plans: tuple[Plan, ...],
    obligations: tuple[Obligation, ...],
    plan_graphs: tuple[JointPlanGraph, JointPlanGraph],
    uncertainty: tuple[StrategicUncertainty, ...],
    transition_surface: TransitionSurface | None = None,
) -> str:
    payload = {
        "version": STRATEGIC_STATE_VERSION,
        "observation": _jsonable(parsed.raw),
        "root_player": int(root_player),
        "decision_player": int(decision_player),
        "deck_profile": deck_profile.profile_fingerprint,
        "controlled_deck_belief": (
            controlled_deck_belief.fingerprint
            if controlled_deck_belief is not None
            else None
        ),
        "actor_deck_profile": (
            actor_deck_profile.profile_fingerprint
            if actor_deck_profile is not None
            else None
        ),
        "opponent_deck_profile": (
            opponent_deck_profile.profile_fingerprint
            if opponent_deck_profile is not None
            else None
        ),
        "knowledge": public_knowledge.update_fingerprint,
        "belief_summary": _belief_summary_fingerprint_payload(
            belief_summary
        ),
        "opponent_scenarios": (
            None
            if opponent_scenarios is None
            else {
                "selected": tuple(
                    item.scenario_id for item in opponent_scenarios.scenarios
                ),
                "selected_mass": opponent_scenarios.selected_mass,
                "omitted_mass": opponent_scenarios.omitted_mass,
                "open_world_mass": opponent_scenarios.open_world_mass,
            }
        ),
        "control_projection": (
            None
            if control_projection is None
            else {
                "lower_bound": control_projection.control_lower_bound,
                "confidence": control_projection.confidence,
                "categorical": control_projection.categorical,
            }
        ),
        "ledger": ledger.fingerprint,
        "opponent_ledger": opponent_ledger.fingerprint,
        "transition_surface": (
            transition_surface.fingerprint
            if transition_surface is not None
            else None
        ),
        "plans": [
            {
                "plan_id": plan.plan_id,
                "actor": int(plan.actor),
                "kind": plan.kind.value,
            }
            for plan in plans
        ],
        "obligations": [
            obligation.plan_id for obligation in obligations
        ],
        "plan_graphs": [graph.fingerprint for graph in plan_graphs],
        "uncertainty_codes": [
            item.code for item in uncertainty
        ],
    }
    return hashlib.sha256(
        json.dumps(payload, sort_keys=True, separators=(",", ":")).encode(
            "utf-8"
        )
    ).hexdigest()


def build_strategic_state(
    parsed: ParsedObservation,
    *,
    definitions: CardDefinitionIndex,
    controlled_deck_profile: DeckProfile,
    root_player: PlayerIndex,
    public_knowledge: PublicKnowledgeState | None = None,
    actor_deck_profile: DeckProfile | None = None,
    opponent_deck_profile: DeckProfile | None = None,
    belief_summary: Any = None,
    opponent_belief: Any = None,
) -> StrategicState:
    """Build one immutable strategic view without mutating canonical state."""

    snapshot = parsed.snapshot
    if snapshot is None:
        raise ValueError("StrategicState requires a parsed snapshot")
    decision_player = snapshot.decision_player_index
    if decision_player is None:
        raise ValueError(
            "StrategicState requires a known decision_player_index"
        )
    if public_knowledge is None:
        public_knowledge = PublicKnowledgeState.empty(
            f"observation:{controlled_deck_profile.deck_fingerprint[:16]}"
        )
    updated_knowledge = public_knowledge.update(parsed)
    deck_profiles = {root_player: controlled_deck_profile}
    opponent = PlayerIndex(1 - int(root_player))
    if opponent_deck_profile is not None:
        deck_profiles[opponent] = opponent_deck_profile
    if actor_deck_profile is not None:
        existing = deck_profiles.get(decision_player)
        if (
            existing is not None
            and existing.profile_fingerprint
            != actor_deck_profile.profile_fingerprint
        ):
            raise ValueError(
                "actor_deck_profile conflicts with the fixed player profile"
            )
        deck_profiles[decision_player] = actor_deck_profile
    actor_deck_profile = deck_profiles.get(decision_player)
    opponent_deck_profile = deck_profiles.get(opponent)
    controlled_deck_belief = (
        build_controlled_deck_belief(
            parsed,
            controlled_deck_profile,
            player=root_player,
        )
        if sum(controlled_deck_profile.card_counts.values()) == 60
        else None
    )
    transition_surface = (
        build_transition_surface(
            parsed,
            deck_profile=actor_deck_profile,
        )
        if parsed.actionable_prompt is not None
        else None
    )
    ledger = build_resource_ledger(
        parsed,
        definitions=definitions.cards,
        controlled_profile=controlled_deck_profile,
        controlled_player=root_player,
        deck_profiles=deck_profiles,
    )
    # The opponent slot must not inherit root-observer evidence: it is built
    # over an opponent-perspective redaction of the observation, and the
    # root's exact DeckProfile is withheld so the exact-deck residual never
    # reappears as opponent-readable possible-copy evidence.  The opponent's
    # own sampled/static profile stays legitimate self-knowledge.
    opponent_view = redact_observation_for_opponent(
        parsed,
        root_player=root_player,
    )
    opponent_ledger = build_resource_ledger(
        opponent_view,
        definitions=definitions.cards,
        controlled_player=opponent,
        deck_profiles=(
            {opponent: deck_profiles[opponent]}
            if opponent in deck_profiles
            else {}
        ),
    )
    observer_ledgers = {root_player: ledger, opponent: opponent_ledger}
    observer_views = {root_player: parsed, opponent: opponent_view}
    attack_states = tuple(
        state
        for player in (
            PlayerIndex.PLAYER_0,
            PlayerIndex.PLAYER_1,
        )
        for state in build_attack_states(
            parsed,
            definitions,
            deck_profile=deck_profiles.get(player),
            player_index=player,
            transition_surface=(
                transition_surface
                if transition_surface is not None
                and transition_surface.actor == player
                else None
            ),
        )
    )
    prize_routes = build_prize_routes(
        parsed,
        attack_states=attack_states,
        ledger=ledger,
    )
    seed_plans_by_actor = {
        player: build_plans(
            observer_views[player],
            attack_states=attack_states,
            prize_routes=prize_routes,
            ledger=observer_ledgers[player],
            actor=player,
            deck_profile=deck_profiles.get(player),
            definitions=definitions,
            transition_surface=(
                transition_surface
                if transition_surface is not None
                and transition_surface.actor == player
                else None
            ),
            controlled_deck_belief=(
                controlled_deck_belief if player == root_player else None
            ),
        )
        for player in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1)
    }
    seed_obligations_by_actor = {
        player: build_obligations(
            seed_plans_by_actor[player],
            observer_ledgers[player],
        )
        for player in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1)
    }
    graphs_by_actor = {
        player: build_joint_plan_graph(
            observer_views[player],
            plans=seed_plans_by_actor[player],
            obligations=seed_obligations_by_actor[player],
            ledger=observer_ledgers[player],
            actor=player,
            definitions=definitions.cards,
            deck_profile=deck_profiles.get(player),
            transition_surface=(
                transition_surface
                if transition_surface is not None
                and transition_surface.actor == player
                else None
            ),
        )
        for player in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1)
    }
    plan_graphs = (
        graphs_by_actor[PlayerIndex.PLAYER_0],
        graphs_by_actor[PlayerIndex.PLAYER_1],
    )
    plans_by_actor = {
        player: project_plans(graphs_by_actor[player])
        for player in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1)
    }
    obligations_by_actor = {
        player: project_obligations(
            graphs_by_actor[player],
            observer_ledgers[player],
        )
        for player in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1)
    }
    plans = tuple(
        plan
        for player in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1)
        for plan in plans_by_actor[player]
    )
    obligations = tuple(
        obligation
        for player in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1)
        for obligation in obligations_by_actor[player]
    )
    survival_states = (
        board_survival_facts(
            parsed,
            player_index=PlayerIndex.PLAYER_0,
        ),
        board_survival_facts(
            parsed,
            player_index=PlayerIndex.PLAYER_1,
        ),
    )
    opponent_scenarios: OpponentScenarioSet | None = None
    threat_envelopes: tuple[ThreatEnvelope, ...] = ()
    control_projection: ControlProjection | None = None
    if opponent_belief is not None and decision_player == root_player:
        opponent_scenarios = build_opponent_scenario_set(opponent_belief)
        opposing_player = PlayerIndex(1 - int(decision_player))
        visible_attack_route_ids = tuple(
            sorted(
                {
                    (
                        f"visible-attack:{int(state.actor)}:"
                        f"{state.route.board_pokemon.reference.card_id}:"
                        f"{state.route.board_pokemon.reference.serial}:"
                        f"{state.route.attack_id}:"
                        f"{state.route.attack_index}"
                    )
                    for state in attack_states
                    if state.actor == opposing_player and state.productive
                }
            )
        )
        opponent_cards_remaining = snapshot.players[
            int(opposing_player)
        ].deck_count
        threat_envelopes = build_threat_envelopes(
            opponent_scenarios,
            visible_attack_route_ids=visible_attack_route_ids,
            opponent_cards_remaining=opponent_cards_remaining,
        )
        actor_graph = graphs_by_actor[decision_player]
        own_survival_route = (
            True
            if any(
                goal.kind == PlanKind.SURVIVE_OPPONENT_REPLY
                and goal.status in {PlanStatus.FEASIBLE, PlanStatus.SATISFIED}
                and goal.confidence == 1.0
                for goal in actor_graph.goals
            )
            else None
        )
        control_bundle = find_compatibility_certificate(
            actor_graph,
            PlanKind.RESOURCE_EXHAUSTION,
            PlanKind.SURVIVE_OPPONENT_REPLY,
        )
        control_projection = build_control_projection(
            decision_player,
            opponent_scenarios,
            threat_envelopes,
            own_survival_route=own_survival_route,
            control_source_persists=(
                True if control_bundle is not None else None
            ),
        )
    oracles = (
        terminal_result_oracle(parsed, root_player=root_player),
        immediate_no_board_loss_oracle(
            parsed,
            player=decision_player,
        ),
        *(
            concrete_deck_out_oracle(
                parsed,
                player=player,
                required_draws=1,
            )
            for player in (
                PlayerIndex.PLAYER_0,
                PlayerIndex.PLAYER_1,
            )
        ),
        *(
            printed_attack_readiness_oracle(state)
            for state in attack_states
            if state.actor == decision_player
        ),
    )

    uncertainty: list[StrategicUncertainty] = []
    for issue in parsed.issues:
        uncertainty.append(
            StrategicUncertainty(
                code=f"{issue.layer}:{issue.code}",
                detail=issue.message,
                confidence=0.5,
            )
        )
    for contradiction in updated_knowledge.contradictions:
        uncertainty.append(
            StrategicUncertainty(
                code="public_knowledge_contradiction",
                detail=contradiction,
                confidence=0.0,
            )
        )
    if actor_deck_profile is None:
        uncertainty.append(
            StrategicUncertainty(
                code="actor_deck_profile_unknown",
                detail=(
                    "decision actor has no exact sampled/static DeckProfile"
                ),
                confidence=0.5,
            )
        )
    if controlled_deck_profile.has_unknown_capabilities:
        uncertainty.append(
            StrategicUncertainty(
                code="controlled_profile_unknown_semantics",
                detail=(
                    f"{len(controlled_deck_profile.unknown_capabilities)} "
                    "components have unknown mechanic roles"
                ),
                confidence=0.5,
            )
        )
    if controlled_deck_belief is None:
        uncertainty.append(
            StrategicUncertainty(
                code="controlled_deck_belief_unavailable",
                detail=(
                    "exact draw modeling requires a complete 60-card "
                    "controlled DeckProfile"
                ),
                confidence=0.0,
            )
        )

    fingerprint = _fingerprint(
        parsed,
        root_player=root_player,
        decision_player=decision_player,
        deck_profile=controlled_deck_profile,
        controlled_deck_belief=controlled_deck_belief,
        actor_deck_profile=actor_deck_profile,
        opponent_deck_profile=opponent_deck_profile,
        public_knowledge=updated_knowledge,
        belief_summary=belief_summary,
        opponent_scenarios=opponent_scenarios,
        control_projection=control_projection,
        ledger=ledger,
        opponent_ledger=opponent_ledger,
        plans=plans,
        obligations=obligations,
        plan_graphs=plan_graphs,
        uncertainty=tuple(uncertainty),
        transition_surface=transition_surface,
    )
    return StrategicState(
        observation=parsed,
        root_player=root_player,
        decision_player=decision_player,
        controlled_deck_profile=controlled_deck_profile,
        controlled_deck_belief=controlled_deck_belief,
        actor_deck_profile=actor_deck_profile,
        opponent_deck_profile=opponent_deck_profile,
        public_knowledge=updated_knowledge,
        belief_summary=belief_summary,
        opponent_scenarios=opponent_scenarios,
        threat_envelopes=threat_envelopes,
        control_projection=control_projection,
        resource_ledgers=(
            observer_ledgers[PlayerIndex.PLAYER_0],
            observer_ledgers[PlayerIndex.PLAYER_1],
        ),
        transition_surface=transition_surface,
        attack_states=attack_states,
        prize_routes=prize_routes,
        survival_states=survival_states,
        plan_graphs=plan_graphs,
        plans=plans,
        obligations=obligations,
        oracles=oracles,
        uncertainty=tuple(uncertainty),
        fingerprint=fingerprint,
    )


__all__ = [
    "STRATEGIC_STATE_VERSION",
    "StrategicState",
    "StrategicUncertainty",
    "build_strategic_state",
]
