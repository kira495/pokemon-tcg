"""End-to-end composition of heuristic, belief, worlds, and bounded search.

The lower-level modules deliberately remain independently testable.  This
module is the small runtime seam that makes their ordering explicit:

1. ingest the current public evidence exactly once;
2. condition the opponent-list posterior;
3. build the heuristic baseline with only a redacted belief summary;
4. select one common representative-world batch; and
5. let bounded search advise, never replace, the validated fallback path.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, MutableMapping, Sequence
from dataclasses import dataclass, replace

from ..effects.ir import (
    CompilationStatus,
    Literal,
    OperationKind,
    PerformNode,
    SemanticEffect,
    SequenceNode,
    SimultaneousNode,
    TriggerKind,
    ValueType,
)
from ..heuristics.baseline import (
    CandidatePriorAdvisor,
    HeuristicBaselineConfig,
    HeuristicBaselineResult,
    run_heuristic_baseline,
)
from ..heuristics.candidates import CandidateSelection
from ..heuristics.contracts import DeckProfile
from ..heuristics.evaluator import LeafValueAdvisor
from ..heuristics.intent import ResolutionIntent
from ..heuristics.knowledge import PublicKnowledgeState
from ..heuristics.knowledge import (
    ActionWindow,
    ActionWindowQuery,
    CardSetQuery,
    EnergyResourceQuery,
    EvolutionPathQuery,
    QuantityBasis,
    energy_type_satisfies,
)
from ..heuristics.plans import (
    Consumption,
    Plan,
    PlanKind,
    PlanStatus,
    ReachabilityStatus,
    Requirement,
    RequirementUse,
)
from ..heuristics.plan_graphs import AllocationStatus
from ..models import CardDefinitionIndex, CardKind, PlayerIndex, Zone
from ..observation import ParsedObservation
from .engine import (
    SearchEngine,
    SearchEngineConfig,
    SearchResult,
)
from .chance import (
    CandidateChanceCertificate,
    CardRequirement,
    StochasticMilestoneVector,
    exact_hidden_draw_requirement_analysis,
    hidden_draw_comparison_scope_id,
)
from .native import NativeSearchArena
from .posterior import BeliefState, OpponentPrior, condition_belief
from .trace import CandidateChanceTrace, SearchDisposition
from .worlds import (
    WorldBatch,
    WorldSelectionContext,
    sample_determinized_worlds,
)


SEARCH_PIPELINE_VERSION = "search-decision-pipeline.v6"

_IRREVERSIBLE_ROLE_MARKERS = frozenset(
    {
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
_OPPONENT_DEPENDENT_ROLE_MARKERS = frozenset(
    {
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
_HIDDEN_ROLE_TO_ZONE = {
    "draw": "hand",
    "tutor": "deck",
    "look_or_reorder": "deck_order",
    "hand_disruption": "opponent_hand",
    "deck_disruption": "opponent_deck",
    "prize_modification": "prize",
}

_UNRESOLVED_IDENTITY_REACHABILITY = frozenset(
    {
        ReachabilityStatus.POSSIBLY_EXISTS,
        ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
    }
)


@dataclass(frozen=True, kw_only=True)
class CandidateChanceEvidence:
    """Pipeline proof products, kept outside native rollout evidence."""

    certificates: tuple[CandidateChanceCertificate, ...]
    candidates: tuple[CandidateChanceTrace, ...]

    def __post_init__(self) -> None:
        certificate_ids = tuple(
            certificate.candidate_id for certificate in self.certificates
        )
        candidate_ids = tuple(candidate.candidate_id for candidate in self.candidates)
        recorded_ids = tuple(
            candidate.candidate_id
            for candidate in self.candidates
            if candidate.disposition == SearchDisposition.RECORD
        )
        if len(candidate_ids) != len(set(candidate_ids)):
            raise ValueError("candidate chance evidence IDs must be unique")
        if certificate_ids != recorded_ids:
            raise ValueError(
                "candidate chance certificates and diagnostics disagree"
            )


def _chance_not_evaluated(
    candidate_id: str,
    reason: str,
) -> CandidateChanceTrace:
    return CandidateChanceTrace(
        candidate_id=candidate_id,
        disposition=SearchDisposition.NOT_EVALUATED,
        reason_codes=(reason,),
    )


def _literal_value(value: object) -> object:
    return value.value if isinstance(value, Literal) else value


def _fixed_self_draw(operation: object) -> int | None:
    if not isinstance(operation, PerformNode):
        return None
    draw = operation.operation
    target = _literal_value(draw.target)
    amount = draw.amount
    if (
        draw.kind != OperationKind.DRAW_CARDS
        or target != "self_player"
        or not isinstance(amount, Literal)
        or amount.value_type != ValueType.INT
        or isinstance(amount.value, bool)
        or not isinstance(amount.value, int)
        or amount.value < 1
        or draw.source is not None
        or draw.destination is not None
    ):
        return None
    parameters = dict(draw.parameters)
    if len(parameters) != len(draw.parameters) or set(parameters).difference(
        {"destination", "mode"}
    ):
        return None
    if "destination" in parameters and _literal_value(
        parameters["destination"]
    ) != "self_hand":
        return None
    if "mode" in parameters and _literal_value(
        parameters["mode"]
    ) != "additional":
        return None
    return amount.value


def _fixed_unconditional_self_draws(node: object) -> int | None:
    direct = _fixed_self_draw(node)
    if direct is not None:
        return direct
    if isinstance(node, (SequenceNode, SimultaneousNode)) and node.children:
        child_draws = tuple(
            _fixed_unconditional_self_draws(child) for child in node.children
        )
        if any(value is None for value in child_draws):
            return None
        return sum(int(value) for value in child_draws)
    # Optional, conditional, choice, cost-gated, opaque, random, and every
    # non-draw operation intentionally fail closed here.
    return None


def _candidate_effects(
    candidate: object,
    definitions: CardDefinitionIndex,
) -> tuple[SemanticEffect, ...] | None:
    source_components = tuple(getattr(candidate, "source_components", ()))
    linked_ids = tuple(getattr(candidate, "semantic_effect_ids", ()))
    if len(source_components) != 1 or not linked_ids:
        return None
    accepted = frozenset(source_components)
    effects = tuple(
        effect
        for card in definitions.cards.values()
        for effect in (
            *card.semantic_effects,
            *(effect for skill in card.skills for effect in skill.semantic_effects),
            *(effect for attack in card.attacks for effect in attack.semantic_effects),
        )
        if effect.source.component_reference in accepted
    )
    by_id = {effect.effect_id: effect for effect in effects}
    if len(by_id) != len(effects) or frozenset(by_id) != frozenset(linked_ids):
        return None
    return tuple(by_id[effect_id] for effect_id in linked_ids)


def _candidate_draw_count(
    candidate: object,
    definitions: CardDefinitionIndex,
) -> tuple[int | None, str | None]:
    if bool(getattr(candidate, "unknown_semantics", True)):
        return None, "chance_candidate_unknown_semantics"
    generation_confidence = getattr(candidate, "generation_confidence", None)
    if (
        isinstance(generation_confidence, bool)
        or generation_confidence != 1.0
    ):
        return None, "chance_candidate_generation_not_exact"
    roles = frozenset(getattr(candidate, "role_tags", ()))
    if roles.intersection({"option:attack", "option:end"}):
        return None, "chance_draw_does_not_preserve_action_window"
    effects = _candidate_effects(candidate, definitions)
    if not effects:
        return None, "chance_candidate_effect_linkage_not_exact"
    draws = 0
    for effect in effects:
        quality = effect.quality
        if (
            quality is None
            or quality.status != CompilationStatus.EXACT
            or quality.has_opaque_fragments
        ):
            return None, "chance_candidate_effect_not_exact"
        if effect.activation.trigger not in {
            TriggerKind.IMMEDIATE,
            TriggerKind.ACTIVATED_DURING_OWN_TURN,
            TriggerKind.ON_PLAY,
        }:
            return None, "chance_candidate_activation_trigger_not_direct"
        if (
            effect.activation.prerequisites is not None
            or effect.activation.activation_costs
        ):
            return None, "chance_candidate_draw_not_unconditional"
        effect_draws = _fixed_unconditional_self_draws(effect.body)
        if effect_draws is None:
            return None, "chance_candidate_not_pure_fixed_self_draw"
        draws += effect_draws
    if draws < 1:
        return None, "chance_candidate_draw_count_not_positive"
    return draws, None


def _query_owner(query: object) -> PlayerIndex | None:
    owner = getattr(query, "owner", None)
    return owner if isinstance(owner, PlayerIndex) else None


def _target_is_exact_board_pokemon(
    requirement: Requirement,
    baseline: HeuristicBaselineResult,
) -> bool:
    target = requirement.target
    snapshot = baseline.strategic_state.observation.snapshot
    if (
        target is None
        or target.card_id is None
        or target.serial is None
        or target.player_index != int(baseline.strategic_state.root_player)
        or snapshot is None
    ):
        return False
    player = snapshot.player(baseline.strategic_state.root_player)
    matches = tuple(
        pokemon
        for pokemon in (*player.active_slots, *player.bench)
        if pokemon is not None
        and pokemon.card_id == target.card_id
        and pokemon.serial == target.serial
    )
    return len(matches) == 1


def _manual_attachment_is_proven(
    plan: Plan,
    requirement: Requirement,
    baseline: HeuristicBaselineResult,
) -> bool:
    if (
        requirement.quantity != 1
        or not isinstance(requirement.resource_query, EnergyResourceQuery)
        or not _target_is_exact_board_pokemon(requirement, baseline)
    ):
        return False
    matching_windows = tuple(
        other
        for other in plan.requirements
        if (
            isinstance(other.resource_query, ActionWindowQuery)
            and other.resource_query.window == ActionWindow.ATTACHMENT
            and other.resource_query.owner == plan.actor
            and other.deadline == requirement.deadline
            and other.quantity >= requirement.quantity
            and other.reachability is not None
            and other.reachability.confidence == 1.0
            and other.reachability.status
            == ReachabilityStatus.AVAILABLE_NOW
        )
    )
    return len(matching_windows) == 1


def _exact_target_ids(
    requirement: Requirement,
    baseline: HeuristicBaselineResult,
    definitions: CardDefinitionIndex,
) -> frozenset[int] | None:
    query = requirement.resource_query
    root = baseline.strategic_state.root_player
    profile = baseline.strategic_state.controlled_deck_profile
    if _query_owner(query) != root:
        return None
    allowed_zones = getattr(query, "allowed_zones", frozenset())
    if not {Zone.HAND, Zone.DECK}.issubset(allowed_zones):
        return None
    if isinstance(query, CardSetQuery):
        targets = query.card_ids
    elif isinstance(query, EvolutionPathQuery):
        targets = query.target_card_ids
    elif isinstance(query, EnergyResourceQuery):
        if query.quantity_basis != QuantityBasis.PHYSICAL_CARDS:
            return None
        energy_ids = {entry.card_id for entry in profile.energy_supply}
        profile_energy_ids = {
            card_id
            for card_id in profile.card_counts
            if card_id in definitions.cards
            and definitions.cards[card_id].kind == CardKind.ENERGY
        }
        if energy_ids != profile_energy_ids:
            return None
        targets_set: set[int] = set()
        for entry in profile.energy_supply:
            verdicts = {
                energy_type_satisfies(required, entry.energy_type)
                for required in query.energy_types
            }
            if True in verdicts:
                targets_set.add(entry.card_id)
            elif None in verdicts:
                return None
        targets = frozenset(targets_set)
    else:
        return None
    if (
        not targets
        or any(
            isinstance(card_id, bool)
            or not isinstance(card_id, int)
            or card_id < 1
            or card_id not in definitions.cards
            or card_id not in profile.card_counts
            for card_id in targets
        )
    ):
        return None
    return frozenset(targets)


def _card_requirement(
    plan: Plan,
    requirement: Requirement,
    baseline: HeuristicBaselineResult,
    definitions: CardDefinitionIndex,
) -> tuple[CardRequirement | None, str | None]:
    if (
        requirement.confidence != 1.0
        or requirement.alternatives
        or requirement.reusable_or_consumed != Consumption.CONSUMED
        or requirement.reachability is None
        or requirement.reachability.confidence != 1.0
        or not requirement.reachability.evidence
    ):
        return None, "chance_plan_requirement_not_exact"
    reachability = requirement.reachability
    if reachability.status == ReachabilityStatus.AVAILABLE_NOW:
        return None, None
    if reachability.status == ReachabilityStatus.GUARANTEED_BY_DEADLINE:
        return None, "chance_non_draw_requirement_not_available_now"
    if reachability.status not in _UNRESOLVED_IDENTITY_REACHABILITY:
        return None, "chance_plan_requirement_has_route_proof_gap"
    if requirement.use == RequirementUse.ATTACH_TO_POKEMON:
        if not _manual_attachment_is_proven(plan, requirement, baseline):
            return None, "chance_successor_attachment_not_proven"
    elif requirement.use != RequirementUse.ACQUIRE_TO_HAND:
        return None, "chance_card_transition_not_proven"
    targets = _exact_target_ids(requirement, baseline, definitions)
    if targets is None:
        return None, "chance_requirement_target_ids_not_exact"
    hand_query = replace(
        requirement.resource_query,
        allowed_zones=frozenset({Zone.HAND}),
    )
    hand = baseline.strategic_state.resource_ledger.query(hand_query)
    if hand.confidence != 1.0:
        return None, "chance_root_hand_identity_count_not_exact"
    minimum = max(0, requirement.quantity - hand.proven_available)
    if minimum < 1:
        return None, "chance_requirement_is_not_a_draw_out"
    return (
        CardRequirement(
            requirement_id=requirement.requirement_id,
            target_card_ids=targets,
            minimum=minimum,
            consumes_card=True,
        ),
        None,
    )


def _decompose_urgent_plan(
    plan: Plan,
    baseline: HeuristicBaselineResult,
    definitions: CardDefinitionIndex,
) -> tuple[tuple[CardRequirement, ...], str | None]:
    if (
        plan.confidence != 1.0
        or not plan.evidence
        or plan.alternative_groups
        or plan.status
        not in {
            PlanStatus.FEASIBLE,
            PlanStatus.AT_RISK,
            # This is accepted only locally: the requirement loop below must
            # prove that every UNKNOWN is one exact mapped draw identity and
            # every other requirement is categorically resolved.
            PlanStatus.UNKNOWN,
        }
    ):
        return (), "chance_urgent_root_plan_not_exact"
    requirements: list[CardRequirement] = []
    unresolved_attachments = sum(
        requirement.use == RequirementUse.ATTACH_TO_POKEMON
        and isinstance(requirement.resource_query, EnergyResourceQuery)
        and requirement.reachability is not None
        and requirement.reachability.status
        in _UNRESOLVED_IDENTITY_REACHABILITY
        for requirement in plan.requirements
    )
    if unresolved_attachments > 1:
        return (), "chance_attachment_window_would_be_reused"
    for requirement in plan.requirements:
        mapped, reason = _card_requirement(
            plan,
            requirement,
            baseline,
            definitions,
        )
        if reason is not None:
            return (), reason
        if mapped is not None:
            requirements.append(mapped)
    if not requirements:
        return (), "chance_urgent_root_plan_has_no_unresolved_draw_outs"
    for index, requirement in enumerate(requirements):
        if any(
            requirement.target_card_ids & other.target_card_ids
            for other in requirements[index + 1 :]
        ):
            return (), "chance_requirement_identity_overlap_rejected"
    return tuple(requirements), None


def _urgent_plan_requirements(
    baseline: HeuristicBaselineResult,
    definitions: CardDefinitionIndex,
) -> tuple[Plan | None, tuple[CardRequirement, ...], str | None]:
    root = baseline.strategic_state.root_player
    root_plans = tuple(
        plan
        for plan in baseline.strategic_state.plans
        if plan.actor == root
        and plan.kind in {
            PlanKind.ATTACK_THIS_TURN,
            PlanKind.PREPARE_NEXT_ATTACKER,
        }
    )
    if not root_plans:
        return None, (), "chance_no_qualifying_urgent_root_plan"
    tiers = (
        tuple(
            plan
            for plan in root_plans
            if plan.kind == PlanKind.ATTACK_THIS_TURN
        ),
        tuple(
            plan
            for plan in root_plans
            if plan.kind == PlanKind.PREPARE_NEXT_ATTACKER
        ),
    )
    first_single_plan_failure: str | None = None
    for tier in tiers:
        decomposed: list[
            tuple[Plan, tuple[CardRequirement, ...], str | None]
        ] = []
        for plan in tier:
            requirements, reason = _decompose_urgent_plan(
                plan,
                baseline,
                definitions,
            )
            if reason is None:
                reason = _allocation_fixed_urgent_route_reason(
                    plan,
                    requirements,
                    baseline,
                )
            decomposed.append((plan, requirements, reason))
        qualifying = tuple(
            (plan, requirements)
            for plan, requirements, reason in decomposed
            if reason is None
        )
        if len(qualifying) == 1:
            plan, requirements = qualifying[0]
            return plan, requirements, None
        if len(qualifying) > 1:
            return None, (), "chance_qualifying_urgent_root_plan_not_unique"
        if (
            len(decomposed) == 1
            and first_single_plan_failure is None
        ):
            first_single_plan_failure = decomposed[0][2]
    return (
        None,
        (),
        first_single_plan_failure
        or "chance_no_qualifying_urgent_root_plan",
    )


def _allocation_fixed_urgent_route_reason(
    plan: Plan,
    requirements: tuple[CardRequirement, ...],
    baseline: HeuristicBaselineResult,
) -> str | None:
    """Require one complete, allocation-fixed route for exact draw math.

    Draw identities may come from possible hidden supply. Every claim still
    needs a deterministic binding, and consumed bindings may not overlap.
    """

    graph = getattr(baseline.strategic_state, "plan_graph", None)
    if graph is None:
        # Compatibility for isolated legacy contract fixtures. Runtime
        # StrategicState objects always carry the canonical graph.
        return None
    if graph.truncated:
        return "chance_joint_plan_graph_truncated"
    goal = graph.goal_for_plan(plan.plan_id)
    if goal is None:
        return "chance_urgent_plan_missing_from_joint_graph"
    if len(goal.route_ids) != 1:
        return "chance_urgent_plan_route_not_unique"
    route_id = goal.route_ids[0]
    allocations = tuple(
        allocation
        for allocation in graph.allocations
        if allocation.plan_ids == (plan.plan_id,)
        and allocation.route_ids == (route_id,)
        and allocation.exhaustive
        and allocation.status in {
            AllocationStatus.EXACT,
            AllocationStatus.POSSIBLE,
        }
    )
    if len(allocations) != 1:
        return "chance_urgent_plan_allocation_not_unique"
    allocation = allocations[0]
    route = next(item for item in graph.routes if item.route_id == route_id)
    step_ids = set(route.step_ids)
    claims = tuple(
        claim
        for claim in graph.claims
        if claim.step_id in step_ids and claim.quantity > 0
    )
    bindings_by_claim = Counter(
        claim_id for claim_id, _ in allocation.bindings
    )
    if any(
        bindings_by_claim[claim.claim_id] != claim.quantity
        for claim in claims
    ):
        return "chance_urgent_plan_has_unresolved_bindings"
    pools = {pool.resource_id: pool for pool in graph.pools}
    claims_by_id = {claim.claim_id: claim for claim in claims}
    consumed_bindings = tuple(
        resource_id
        for claim_id, resource_id in allocation.bindings
        if claims_by_id[claim_id].consumption == Consumption.CONSUMED
        and not pools[resource_id].reusable
    )
    if len(consumed_bindings) != len(set(consumed_bindings)):
        return "chance_urgent_plan_has_overlapping_claims"
    mapped_requirement_ids = {
        requirement.requirement_id for requirement in requirements
    }
    route_requirement_ids = {
        requirement.requirement_id for requirement in route.requirements
    }
    if not mapped_requirement_ids or not all(
        requirement_id in route_requirement_ids
        for requirement_id in mapped_requirement_ids
    ):
        return "chance_draw_requirements_not_bound_to_joint_route"
    return None


def build_candidate_chance_evidence(
    baseline: HeuristicBaselineResult,
    belief: BeliefState,
    definitions: CardDefinitionIndex,
    *,
    candidates: Sequence[CandidateSelection] | None = None,
) -> CandidateChanceEvidence:
    """Build exact urgent-out certificates or typed fail-closed diagnostics."""

    retained_by_id = {
        candidate.candidate_id: candidate
        for candidate in baseline.retained_candidates
    }
    selected = (
        tuple(baseline.retained_candidates)
        if candidates is None
        else tuple(candidates)
    )
    selected_ids = tuple(candidate.candidate_id for candidate in selected)
    if len(selected_ids) != len(set(selected_ids)):
        raise ValueError("candidate chance subset IDs must be unique")
    if any(
        retained_by_id.get(candidate.candidate_id) != candidate
        for candidate in selected
    ):
        raise ValueError(
            "candidate chance subset must come from retained candidates"
        )

    plan, requirements, plan_reason = _urgent_plan_requirements(
        baseline,
        definitions,
    )
    hidden = belief.own_hidden_zone_constraints
    certificates: list[CandidateChanceCertificate] = []
    traces: list[CandidateChanceTrace] = []
    for candidate in selected:
        draws, draw_reason = _candidate_draw_count(candidate, definitions)
        reason = draw_reason or plan_reason
        if reason is None and hidden is None:
            reason = "chance_own_hidden_belief_unavailable"
        elif reason is None and not hidden.is_consistent:
            reason = "chance_own_hidden_belief_inconsistent"
        if reason is not None:
            traces.append(_chance_not_evaluated(candidate.candidate_id, reason))
            continue
        assert draws is not None and plan is not None and hidden is not None
        try:
            analysis = exact_hidden_draw_requirement_analysis(
                hidden,
                draws=draws,
                requirements=requirements,
            )
            if analysis is None:
                traces.append(
                    _chance_not_evaluated(
                        candidate.candidate_id,
                        "chance_exact_hidden_draw_analysis_unavailable",
                    )
                )
                continue
            requirement_ids = tuple(
                requirement.requirement_id for requirement in requirements
            )
            scope = hidden_draw_comparison_scope_id(
                strategic_state_fingerprint=(
                    baseline.strategic_state.fingerprint
                ),
                belief_fingerprint=belief.fingerprint,
                plan_id=plan.plan_id,
                requirement_ids=requirement_ids,
                deadline=plan.deadline.value,
            )
            vector = StochasticMilestoneVector(
                comparison_scope_id=scope,
                attack_continuity_probability=analysis.all_requirements,
                evidence=(
                    "exact_exchangeable_controlled_hidden_population",
                    "fixed_unconditional_self_draw_count",
                    "exact_urgent_plan_card_identity_requirements",
                ),
                diagnostics=(
                    "diagnostics_only_not_native_leaf_evidence",
                    "diagnostics_only_not_override_authority",
                ),
            )
            certificate = CandidateChanceCertificate(
                candidate_id=candidate.candidate_id,
                comparison_scope_id=scope,
                strategic_state_fingerprint=(
                    baseline.strategic_state.fingerprint
                ),
                belief_fingerprint=belief.fingerprint,
                plan_id=plan.plan_id,
                requirement_ids=requirement_ids,
                deadline=plan.deadline.value,
                draws=draws,
                analysis=analysis,
                vector=vector,
                evidence=(
                    "candidate_effect_ir_exact_and_unconditional",
                    "controlled_deck_hidden_belief_exact",
                    "urgent_plan_scope_exact",
                ),
                diagnostics=(
                    "candidate_chance_certificate_is_diagnostics_only",
                ),
            )
        except (TypeError, ValueError):
            traces.append(
                _chance_not_evaluated(
                    candidate.candidate_id,
                    "chance_certificate_contract_rejected",
                )
            )
            continue
        certificates.append(certificate)
        traces.append(
            CandidateChanceTrace(
                candidate_id=candidate.candidate_id,
                disposition=SearchDisposition.RECORD,
                reason_codes=("chance_candidate_certificate_built",),
                comparison_scope_id=scope.value,
                plan_id=plan.plan_id,
                requirement_ids=requirement_ids,
                deadline=plan.deadline.value,
                draws=draws,
                attack_continuity_probability=(
                    analysis.all_requirements.lower
                ),
                method=analysis.method.value,
                stochastic_version=certificate.version,
                strategic_state_fingerprint=(
                    certificate.strategic_state_fingerprint
                ),
                belief_fingerprint=certificate.belief_fingerprint,
                population=analysis.population,
                total_combination_weight=(
                    analysis.total_combination_weight
                ),
                achievement_state_count=analysis.achievement_state_count,
            )
        )
    return CandidateChanceEvidence(
        certificates=tuple(certificates),
        candidates=tuple(traces),
    )


def _world_selection_context(
    baseline: HeuristicBaselineResult,
) -> WorldSelectionContext:
    assessment = baseline.selected_assessment
    all_roles = frozenset(
        role
        for item in baseline.assessments
        for role in item.role_tags
    )
    selected_roles = frozenset(assessment.role_tags)
    irreversible = bool(
        selected_roles & _IRREVERSIBLE_ROLE_MARKERS
        or assessment.obligations_damaged
        or assessment.plans_disabled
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
        all_roles & _OPPONENT_DEPENDENT_ROLE_MARKERS
    )
    relevant_capabilities: set[str] = set()
    if all_roles & {"option:attack", "direct_knockout"}:
        relevant_capabilities.update(
            {"prevention", "mobility", "recovery", "spread"}
        )
    if all_roles & {"bench_development", "energy_attachment"}:
        relevant_capabilities.update({"spread", "mobility", "control"})
    if all_roles & {"gust", "switch_self", "retreat_support"}:
        relevant_capabilities.update({"mobility", "prevention"})
    if all_roles & {"hand_disruption", "deck_disruption", "resource_denial"}:
        relevant_capabilities.update({"draw_search", "recovery", "control"})
    hidden_dependencies = frozenset(
        zone
        for role, zone in _HIDDEN_ROLE_TO_ZONE.items()
        if role in all_roles
    )
    return WorldSelectionContext(
        baseline_candidate_id=baseline.selected_candidate.candidate_id,
        relevant_capabilities=frozenset(relevant_capabilities),
        hidden_zone_dependencies=hidden_dependencies,
        irreversible=irreversible,
        prize_relevant=prize_relevant,
        opponent_dependent=opponent_dependent,
    )


@dataclass(frozen=True, kw_only=True)
class SearchPipelineResult:
    """All inspectable products of one real root decision."""

    baseline: HeuristicBaselineResult
    belief: BeliefState
    candidate_chance_evidence: CandidateChanceEvidence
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
    opponent_profile_cache: MutableMapping[
        str,
        tuple[DeckProfile | None, tuple[str, ...]],
    ]
    | None = None,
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
        opponent_belief=belief,
        incoming_intent=incoming_intent,
        candidate_prior=candidate_prior,
        trace_id=trace_id,
        config=baseline_config,
    )
    candidate_chance_evidence = CandidateChanceEvidence(
        certificates=(),
        candidates=(),
    )
    worlds = sample_determinized_worlds(
        parsed,
        belief=belief,
        controlled_player=root_player,
        world_count=settings.budget.world_limit,
        seed=settings.seed if world_seed is None else world_seed,
        definitions=definitions.cards,
        opponent_profile_cache=opponent_profile_cache,
        selection_context=_world_selection_context(baseline),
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
    def build_selected_candidate_chance(
        candidates: tuple[CandidateSelection, ...],
    ) -> tuple[
        tuple[CandidateChanceCertificate, ...],
        tuple[CandidateChanceTrace, ...],
    ]:
        nonlocal candidate_chance_evidence
        candidate_chance_evidence = build_candidate_chance_evidence(
            baseline,
            belief,
            definitions,
            candidates=candidates,
        )
        return (
            candidate_chance_evidence.certificates,
            candidate_chance_evidence.candidates,
        )

    search = engine.search(
        parsed,
        baseline=baseline,
        worlds=worlds,
        candidate_chance_builder=build_selected_candidate_chance,
        candidate_chance_belief_fingerprint=belief.fingerprint,
    )
    return SearchPipelineResult(
        baseline=baseline,
        belief=belief,
        candidate_chance_evidence=candidate_chance_evidence,
        worlds=worlds,
        search=search,
    )


__all__ = [
    "SEARCH_PIPELINE_VERSION",
    "CandidateChanceEvidence",
    "SearchPipelineResult",
    "build_candidate_chance_evidence",
    "run_search_pipeline",
]
