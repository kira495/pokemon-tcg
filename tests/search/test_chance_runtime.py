from __future__ import annotations

import math
from dataclasses import replace
from types import SimpleNamespace

from pokemon_tcg_ai.component_identity import (
    ComponentKind,
    ComponentReference,
)
from pokemon_tcg_ai.effects.ir import (
    ActivationSpec,
    Chooser,
    CompilationStatus,
    EffectQuality,
    EffectSource,
    Literal,
    Operation,
    OperationKind,
    OptionalNode,
    PerformNode,
    SemanticEffect,
    SequenceNode,
    TriggerKind,
    ValueType,
)
from pokemon_tcg_ai.heuristics.candidates import CandidateSelection
from pokemon_tcg_ai.heuristics.knowledge import (
    ActionWindow,
    ActionWindowQuery,
    CardSetQuery,
    EnergyResourceQuery,
    QuantityBasis,
)
from pokemon_tcg_ai.heuristics.plans import (
    Plan,
    PlanKind,
    PlanStatus,
    ReachabilityStatus,
    Requirement,
    RequirementReachability,
    RequirementUse,
    SemanticDeadline,
)
from pokemon_tcg_ai.models import (
    CardReference,
    EnergyType,
    PlayerIndex,
    Zone,
)
from pokemon_tcg_ai.search.belief import HiddenZoneBelief
from pokemon_tcg_ai.search.pipeline import build_candidate_chance_evidence
from pokemon_tcg_ai.search.trace import SearchDisposition


class _ExactEmptyHandLedger:
    def query(self, _query):
        return SimpleNamespace(confidence=1.0, proven_available=0)


def _runtime_fixture(*, optional: bool = False):
    component = ComponentReference(
        card_id=100,
        kind=ComponentKind.PLAY_EFFECT,
        component_index=0,
    )
    draw = PerformNode(
        Operation(
            kind=OperationKind.DRAW_CARDS,
            target="self_player",
            amount=Literal(1, ValueType.INT),
            parameters=(
                ("destination", Literal("self_hand", ValueType.STRING)),
            ),
        )
    )
    body = OptionalNode(Chooser.SELF, draw) if optional else draw
    effect = SemanticEffect(
        source=EffectSource(
            card_id=100,
            card_name="Exact Draw",
            component_kind=ComponentKind.PLAY_EFFECT.value,
            component_name="Exact Draw",
            component_index=0,
        ),
        activation=ActivationSpec(trigger=TriggerKind.IMMEDIATE),
        body=body,
        raw_text="Draw a card.",
        quality=EffectQuality(
            status=CompilationStatus.EXACT,
            has_opaque_fragments=False,
        ),
    )
    definitions = SimpleNamespace(
        cards={
            100: SimpleNamespace(
                semantic_effects=(effect,),
                skills=(),
                attacks=(),
            ),
            200: SimpleNamespace(
                semantic_effects=(),
                skills=(),
                attacks=(),
            ),
        }
    )
    candidate = CandidateSelection(
        selected_indices=(0,),
        prompt_fingerprint="prompt",
        candidate_id="candidate:draw-one",
        role_tags=("draw",),
        subject_references=(),
        target_references=(),
        source_components=(component,),
        semantic_effect_ids=(effect.effect_id,),
        generation_reasons=("test",),
        generation_confidence=1.0,
        unknown_semantics=False,
    )
    reachability = RequirementReachability(
        status=ReachabilityStatus.EXISTS_WITHOUT_ROUTE,
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        required_quantity=1,
        guaranteed_quantity=0,
        possible_quantity=4,
        evidence=("exact_identity_exists_without_acquisition",),
        confidence=1.0,
    )
    requirement = Requirement(
        requirement_id="requirement:urgent-card",
        resource_query=CardSetQuery(
            card_ids=frozenset({200}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.HAND, Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="acquire exact urgent card",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        use=RequirementUse.ACQUIRE_TO_HAND,
        reachability=reachability,
    )
    plan = Plan(
        plan_id="plan:urgent-attack",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("attack:test",),
        goal_predicate="attack this turn",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        requirements=(requirement,),
        alternative_groups=(),
        expected_prizes=1,
        failure_consequence="miss attack",
        confidence=1.0,
        evidence=("exact_test_plan",),
        # Real plan construction labels exact unresolved draw identities
        # UNKNOWN.  Runtime eligibility must decompose requirements instead
        # of rejecting that global summary.
        status=PlanStatus.UNKNOWN,
    )
    profile = SimpleNamespace(
        card_counts={100: 1, 200: 4},
        energy_supply=(),
    )
    strategic_state = SimpleNamespace(
        root_player=PlayerIndex.PLAYER_0,
        plans=(plan,),
        controlled_deck_profile=profile,
        observation=SimpleNamespace(snapshot=None),
        resource_ledger=_ExactEmptyHandLedger(),
        fingerprint="strategic-state:fingerprint",
    )
    baseline = SimpleNamespace(
        retained_candidates=(candidate,),
        strategic_state=strategic_state,
    )
    hidden = HiddenZoneBelief(
        unassigned_counts={200: 4, 300: 56},
        unassigned_zone_sizes={"deck": 54, "prize": 6},
        known_cards_by_zone={},
    )
    belief = SimpleNamespace(
        own_hidden_zone_constraints=hidden,
        fingerprint="belief:fingerprint",
    )
    return baseline, belief, definitions


def _replace_draw_body(baseline, definitions, body) -> None:
    original = definitions.cards[100].semantic_effects[0]
    changed = replace(original, body=body)
    definitions.cards[100] = SimpleNamespace(
        semantic_effects=(changed,),
        skills=(),
        attacks=(),
    )
    candidate = replace(
        baseline.retained_candidates[0],
        semantic_effect_ids=(changed.effect_id,),
    )
    baseline.retained_candidates = (candidate,)


def _competing_requirement(
    requirement: Requirement,
    *,
    status: ReachabilityStatus,
) -> Requirement:
    guaranteed = 1 if status == ReachabilityStatus.GUARANTEED_BY_DEADLINE else 0
    return Requirement(
        requirement_id=f"requirement:competing:{status.value}",
        resource_query=CardSetQuery(
            card_ids=frozenset({100}),
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.HAND, Zone.DECK}),
        ),
        quantity=1,
        location_or_state_constraint="additional competing requirement",
        deadline=requirement.deadline,
        use=RequirementUse.PRESENT,
        reachability=RequirementReachability(
            status=status,
            deadline=requirement.deadline,
            required_quantity=1,
            guaranteed_quantity=guaranteed,
            possible_quantity=1,
            evidence=("competing_requirement_fixture",),
            confidence=1.0,
        ),
    )


def test_pipeline_builds_exact_certificate_for_structurally_exact_unknown_plan():
    baseline, belief, definitions = _runtime_fixture()

    evidence = build_candidate_chance_evidence(
        baseline,
        belief,
        definitions,
    )

    assert len(evidence.certificates) == 1
    certificate = evidence.certificates[0]
    assert certificate.draws == 1
    assert certificate.deadline == "by_end_of_current_turn"
    assert certificate.vector.branch_count == 0
    assert math.isclose(
        certificate.analysis.all_requirements.lower,
        4 / 60,
    )
    assert evidence.candidates[0].disposition == SearchDisposition.RECORD


def test_candidate_chance_builder_accepts_only_unique_retained_subset():
    import pytest

    baseline, belief, definitions = _runtime_fixture()
    first = baseline.retained_candidates[0]
    second = replace(
        first,
        selected_indices=(1,),
        candidate_id="candidate:draw-one-alternate",
    )
    baseline.retained_candidates = (first, second)

    evidence = build_candidate_chance_evidence(
        baseline,
        belief,
        definitions,
        candidates=(second,),
    )

    assert tuple(item.candidate_id for item in evidence.certificates) == (
        second.candidate_id,
    )
    assert tuple(item.candidate_id for item in evidence.candidates) == (
        second.candidate_id,
    )
    with pytest.raises(ValueError, match="subset IDs must be unique"):
        build_candidate_chance_evidence(
            baseline,
            belief,
            definitions,
            candidates=(first, first),
        )
    with pytest.raises(ValueError, match="must come from retained"):
        build_candidate_chance_evidence(
            baseline,
            belief,
            definitions,
            candidates=(replace(first, generation_confidence=0.5),),
        )
    with pytest.raises(ValueError, match="must come from retained"):
        build_candidate_chance_evidence(
            baseline,
            belief,
            definitions,
            candidates=(
                replace(first, candidate_id="candidate:not-retained"),
            ),
        )


def test_pipeline_rejects_optional_draw_without_fabricating_certificate():
    baseline, belief, definitions = _runtime_fixture(optional=True)

    evidence = build_candidate_chance_evidence(
        baseline,
        belief,
        definitions,
    )

    assert evidence.certificates == ()
    assert evidence.candidates[0].disposition == SearchDisposition.NOT_EVALUATED
    assert evidence.candidates[0].reason_codes == (
        "chance_candidate_not_pure_fixed_self_draw",
    )


def test_pipeline_rejects_mixed_move_and_draw_effect():
    baseline, belief, definitions = _runtime_fixture()
    draw = definitions.cards[100].semantic_effects[0].body
    move = PerformNode(Operation(kind=OperationKind.MOVE_CARDS))
    _replace_draw_body(baseline, definitions, SequenceNode((draw, move)))

    evidence = build_candidate_chance_evidence(baseline, belief, definitions)

    assert evidence.certificates == ()
    assert evidence.candidates[0].reason_codes == (
        "chance_candidate_not_pure_fixed_self_draw",
    )


def test_pipeline_rejects_inexact_candidate_generation():
    baseline, belief, definitions = _runtime_fixture()
    baseline.retained_candidates = (
        replace(
            baseline.retained_candidates[0],
            generation_confidence=0.99,
        ),
    )

    evidence = build_candidate_chance_evidence(baseline, belief, definitions)

    assert evidence.certificates == ()
    assert evidence.candidates[0].reason_codes == (
        "chance_candidate_generation_not_exact",
    )


def test_pipeline_rejects_fixed_deck_identity_or_position():
    baseline, belief, definitions = _runtime_fixture()
    beliefs = (
        HiddenZoneBelief(
            unassigned_counts={200: 4, 300: 55},
            unassigned_zone_sizes={"deck": 53, "prize": 6},
            known_cards_by_zone={"deck": (300,)},
        ),
        HiddenZoneBelief(
            unassigned_counts={200: 4, 300: 56},
            unassigned_zone_sizes={"deck": 54, "prize": 6},
            known_cards_by_zone={},
            known_positions_by_zone={"deck": {0: 300}},
        ),
    )

    for hidden in beliefs:
        belief.own_hidden_zone_constraints = hidden
        evidence = build_candidate_chance_evidence(
            baseline,
            belief,
            definitions,
        )
        assert evidence.certificates == ()
        assert evidence.candidates[0].reason_codes == (
            "chance_exact_hidden_draw_analysis_unavailable",
        )


def test_pipeline_rejects_competing_unknown_or_routed_requirement():
    baseline, belief, definitions = _runtime_fixture()
    original_plan = baseline.strategic_state.plans[0]
    original_requirement = original_plan.requirements[0]
    expectations = (
        (
            ReachabilityStatus.UNKNOWN,
            "chance_plan_requirement_has_route_proof_gap",
        ),
        (
            ReachabilityStatus.GUARANTEED_BY_DEADLINE,
            "chance_non_draw_requirement_not_available_now",
        ),
    )

    for status, reason in expectations:
        competing = _competing_requirement(
            original_requirement,
            status=status,
        )
        baseline.strategic_state.plans = (
            replace(
                original_plan,
                requirements=(original_requirement, competing),
            ),
        )
        evidence = build_candidate_chance_evidence(
            baseline,
            belief,
            definitions,
        )
        assert evidence.certificates == ()
        assert evidence.candidates[0].reason_codes == (reason,)


def test_pipeline_selects_one_qualifying_plan_among_nonqualifiers():
    baseline, belief, definitions = _runtime_fixture()
    qualifying = baseline.strategic_state.plans[0]
    nonqualifying = replace(
        qualifying,
        plan_id="plan:inexact",
        confidence=0.5,
    )
    baseline.strategic_state.plans = (nonqualifying, qualifying)

    evidence = build_candidate_chance_evidence(baseline, belief, definitions)

    assert len(evidence.certificates) == 1
    assert evidence.certificates[0].plan_id == qualifying.plan_id


def test_pipeline_rejects_ambiguous_qualifying_urgent_plans():
    baseline, belief, definitions = _runtime_fixture()
    first = baseline.strategic_state.plans[0]
    second = replace(first, plan_id="plan:also-qualifying")
    baseline.strategic_state.plans = (first, second)

    evidence = build_candidate_chance_evidence(baseline, belief, definitions)

    assert evidence.certificates == ()
    assert evidence.candidates[0].reason_codes == (
        "chance_qualifying_urgent_root_plan_not_unique",
    )


def test_pipeline_rejects_reusing_one_attachment_window():
    baseline, belief, definitions = _runtime_fixture()
    original_plan = baseline.strategic_state.plans[0]
    reachability = original_plan.requirements[0].reachability
    assert reachability is not None
    energy_query = EnergyResourceQuery(
        energy_types=frozenset({EnergyType.FIRE}),
        quantity_basis=QuantityBasis.PHYSICAL_CARDS,
        owner=PlayerIndex.PLAYER_0,
        allowed_zones=frozenset({Zone.HAND, Zone.DECK}),
    )
    attachments = tuple(
        Requirement(
            requirement_id=f"requirement:attach:{index}",
            resource_query=energy_query,
            quantity=1,
            location_or_state_constraint="attach drawn Energy",
            deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
            use=RequirementUse.ATTACH_TO_POKEMON,
            target=CardReference(
                card_id=100,
                serial=index,
                player_index=PlayerIndex.PLAYER_0,
            ),
            reachability=reachability,
        )
        for index in (1, 2)
    )
    window = Requirement(
        requirement_id="requirement:attachment-window",
        resource_query=ActionWindowQuery(
            window=ActionWindow.ATTACHMENT,
            owner=PlayerIndex.PLAYER_0,
        ),
        quantity=1,
        location_or_state_constraint="one manual attachment remains",
        deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
        reachability=RequirementReachability(
            status=ReachabilityStatus.AVAILABLE_NOW,
            deadline=SemanticDeadline.BEFORE_CURRENT_ATTACK,
            required_quantity=1,
            guaranteed_quantity=1,
            possible_quantity=1,
            evidence=("one_attachment_window",),
            confidence=1.0,
        ),
    )
    baseline.strategic_state.plans = (
        replace(original_plan, requirements=(*attachments, window)),
    )

    evidence = build_candidate_chance_evidence(baseline, belief, definitions)

    assert evidence.certificates == ()
    assert evidence.candidates[0].reason_codes == (
        "chance_attachment_window_would_be_reused",
    )
