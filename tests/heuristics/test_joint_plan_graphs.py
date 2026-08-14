from __future__ import annotations

from dataclasses import replace

import pytest

from pokemon_tcg_ai.heuristics.plan_graphs import (
    AllocationStatus,
    JointPlanGraph,
    JointPlanGraphConfig,
    PlanEdge,
    PlanEdgeRelation,
    PlanGoal,
    PlanRoute,
    PlanStep,
    PlanStepKind,
    ResourceClaim,
    ResourceKind,
    ResourcePool,
    allocate_joint_plans,
    build_allocation_frontier,
    create_compatibility_certificate,
    project_plans,
)
from pokemon_tcg_ai.heuristics.plans import (
    Consumption,
    PlanKind,
    PlanStatus,
    SemanticDeadline,
)
from pokemon_tcg_ai.heuristics.transitions import (
    SemanticTimepoint,
    TransitionAuthority,
)
from pokemon_tcg_ai.models import PlayerIndex, Zone


def _pool(
    identifier: str,
    *,
    guaranteed: int = 1,
    possible: int = 1,
    serial: int | None = None,
    reusable: bool = False,
) -> ResourcePool:
    return ResourcePool(
        resource_id=identifier,
        kind=(
            ResourceKind.PHYSICAL_CARD
            if serial is not None
            else ResourceKind.CARD_BUCKET
        ),
        actor=PlayerIndex.PLAYER_0,
        scope=identifier,
        guaranteed_capacity=guaranteed,
        possible_capacity=possible,
        reusable=reusable,
        available_from=SemanticTimepoint.CURRENT_PROMPT,
        expires_at=SemanticTimepoint.END_CURRENT_TURN,
        card_id=100,
        serial=serial,
        zone=Zone.HAND,
        confidence=1.0,
        evidence=("test_pool",),
    )


def _graph(
    route_specs: tuple[tuple[str, str, tuple[str, ...]], ...],
    pools: tuple[ResourcePool, ...],
    *,
    goal_routes: dict[str, tuple[str, ...]] | None = None,
    goal_kinds: dict[str, PlanKind] | None = None,
    config: JointPlanGraphConfig | None = None,
) -> JointPlanGraph:
    claims = []
    steps = []
    routes = []
    goals_by_plan: dict[str, list[str]] = {}
    for plan_id, route_id, acceptable in route_specs:
        step_id = f"step:{route_id}"
        claim = ResourceClaim(
            claim_id=f"claim:{route_id}",
            step_id=step_id,
            acceptable_pool_ids=acceptable,
            quantity=1,
            consumption=Consumption.CONSUMED,
            deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
            scope="test_claim",
            evidence=("test_claim",),
        )
        step = PlanStep(
            step_id=step_id,
            kind=PlanStepKind.ATTACH,
            actor=PlayerIndex.PLAYER_0,
            target=None,
            deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
            earliest=SemanticTimepoint.CURRENT_PROMPT,
            latest=SemanticTimepoint.BEFORE_CURRENT_ATTACK,
            claim_ids=(claim.claim_id,),
            authority=TransitionAuthority.CABT_LEGAL,
            confidence=1.0,
            evidence=("test_step",),
        )
        goal_id = f"goal:{plan_id}"
        route = PlanRoute(
            route_id=route_id,
            goal_id=goal_id,
            source_plan_id=plan_id,
            step_ids=(step_id,),
            terminal_step_id=step_id,
            requirements=(),
            status=PlanStatus.FEASIBLE,
            critical_path_length=1,
            semantic_actions_remaining=1,
            resource_slack=0,
            deadline_phase_slack=2,
            categorical=True,
            confidence=1.0,
            evidence=("test_route",),
        )
        claims.append(claim)
        steps.append(step)
        routes.append(route)
        goals_by_plan.setdefault(plan_id, []).append(route_id)
    if goal_routes:
        goals_by_plan.update({key: list(value) for key, value in goal_routes.items()})
    goals = tuple(
        PlanGoal(
            goal_id=f"goal:{plan_id}",
            source_plan_id=plan_id,
            kind=(goal_kinds or {}).get(
                plan_id,
                PlanKind.ATTACK_THIS_TURN,
            ),
            actor=PlayerIndex.PLAYER_0,
            target_entities=(plan_id,),
            goal_predicate=f"complete {plan_id}",
            deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
            route_ids=tuple(route_ids),
            expected_prizes=1,
            failure_consequence="miss attack",
            confidence=1.0,
            evidence=("test_goal",),
            status=PlanStatus.FEASIBLE,
        )
        for plan_id, route_ids in sorted(goals_by_plan.items())
    )
    return JointPlanGraph(
        actor=PlayerIndex.PLAYER_0,
        horizon=SemanticDeadline.BY_START_OF_OUR_NEXT_TURN,
        pools=pools,
        claims=tuple(claims),
        steps=tuple(steps),
        edges=(),
        routes=tuple(routes),
        goals=goals,
        obligations=(),
        allocations=(),
        compatibility_certificates=(),
        mutually_exclusive_plan_pairs=(),
        truncated=False,
        diagnostics=(),
        fingerprint="graph:test",
        config=config or JointPlanGraphConfig(),
    )


def test_two_plans_cannot_consume_the_same_exact_card():
    graph = _graph(
        (
            ("plan:current", "route:current", ("card:shared",)),
            ("plan:next", "route:next", ("card:shared",)),
        ),
        (_pool("card:shared", serial=10),),
    )

    allocation = allocate_joint_plans(
        graph,
        ("plan:current", "plan:next"),
    )[0]

    assert allocation.status == AllocationStatus.INCOMPATIBLE
    assert allocation.conflicts[0].categorical
    assert allocation.conflicts[0].resource_ids == ("card:shared",)


def test_different_physical_serials_allocate_independently():
    graph = _graph(
        (
            ("plan:current", "route:current", ("card:10",)),
            ("plan:next", "route:next", ("card:11",)),
        ),
        (
            _pool("card:10", serial=10),
            _pool("card:11", serial=11),
        ),
    )

    allocation = allocate_joint_plans(
        graph,
        ("plan:current", "plan:next"),
    )[0]

    assert allocation.status == AllocationStatus.EXACT
    certificate = create_compatibility_certificate(graph, allocation)
    assert certificate is not None
    assert certificate.categorical


def test_real_alternative_route_avoids_a_shared_resource_conflict():
    graph = _graph(
        (
            ("plan:current", "route:shared", ("card:shared",)),
            ("plan:current", "route:alternate", ("card:alternate",)),
            ("plan:next", "route:next", ("card:shared",)),
        ),
        (
            _pool("card:shared", serial=10),
            _pool("card:alternate", serial=11),
        ),
    )

    allocations = allocate_joint_plans(
        graph,
        ("plan:current", "plan:next"),
    )

    assert any(item.status == AllocationStatus.EXACT for item in allocations)
    exact = next(item for item in allocations if item.status == AllocationStatus.EXACT)
    assert "route:alternate" in exact.route_ids


def test_possible_supply_cannot_prove_exact_incompatibility():
    graph = _graph(
        (
            ("plan:current", "route:current", ("card:possible",)),
            ("plan:next", "route:next", ("card:possible",)),
        ),
        (_pool("card:possible", guaranteed=0, possible=1),),
    )

    allocation = allocate_joint_plans(
        graph,
        ("plan:current", "plan:next"),
    )[0]

    assert allocation.status == AllocationStatus.UNKNOWN
    assert not allocation.conflicts[0].categorical
    assert create_compatibility_certificate(graph, allocation) is None


def test_reusable_fact_can_be_shared_but_consumed_capacity_cannot():
    specs = (
        ("plan:one", "route:one", ("fact:shared",)),
        ("plan:two", "route:two", ("fact:shared",)),
    )
    reusable = _graph(
        specs,
        (_pool("fact:shared", reusable=True),),
    )
    consumed = _graph(specs, (_pool("fact:shared"),))

    assert allocate_joint_plans(
        reusable,
        ("plan:one", "plan:two"),
    )[0].status == AllocationStatus.EXACT
    assert allocate_joint_plans(
        consumed,
        ("plan:one", "plan:two"),
    )[0].status == AllocationStatus.INCOMPATIBLE


def test_typed_capacity_bucket_can_bind_multiple_units():
    graph = _graph(
        (("plan:bench", "route:bench", ("capacity:bench",)),),
        (_pool("capacity:bench", guaranteed=2, possible=2),),
    )
    graph = replace(
        graph,
        claims=(replace(graph.claims[0], quantity=2),),
    )

    allocation = allocate_joint_plans(graph, ("plan:bench",))[0]

    assert allocation.status == AllocationStatus.EXACT
    assert allocation.bindings == (
        ("claim:route:bench", "capacity:bench"),
        ("claim:route:bench", "capacity:bench"),
    )


def test_frontier_records_exact_mutual_exclusion_deterministically():
    graph = _graph(
        (
            ("plan:supporter-a", "route:a", ("window:supporter",)),
            ("plan:supporter-b", "route:b", ("window:supporter",)),
        ),
        (_pool("window:supporter"),),
    )

    allocations, pairs, truncated = build_allocation_frontier(graph)
    reversed_allocations, reversed_pairs, reversed_truncated = (
        build_allocation_frontier(replace(graph, goals=tuple(reversed(graph.goals))))
    )

    assert not truncated and not reversed_truncated
    assert pairs == (("plan:supporter-a", "plan:supporter-b"),)
    assert reversed_pairs == pairs
    assert {item.allocation_id for item in reversed_allocations} == {
        item.allocation_id for item in allocations
    }


def test_allocation_bound_marks_every_retained_route_unknown():
    route_specs = tuple(
        ("plan:bounded", f"route:{index}", (f"card:{index}",))
        for index in range(65)
    )
    graph = _graph(
        route_specs,
        tuple(_pool(f"card:{index}", serial=index) for index in range(65)),
        config=JointPlanGraphConfig(max_allocations=64),
    )

    allocations = allocate_joint_plans(graph, ("plan:bounded",))

    assert len(allocations) == 64
    assert all(item.status == AllocationStatus.UNKNOWN for item in allocations)
    assert all(not item.exhaustive for item in allocations)
    assert all(
        "allocation_bound_exhausted" in item.evidence
        for item in allocations
    )


def test_complete_route_dag_and_legacy_projection():
    kinds = (
        PlanStepKind.ACQUIRE,
        PlanStepKind.PAY_COST,
        PlanStepKind.EVOLVE,
        PlanStepKind.ATTACH,
        PlanStepKind.MOVE,
        PlanStepKind.ATTACK,
    )
    steps = tuple(
        PlanStep(
            step_id=f"step:{index}",
            kind=kind,
            actor=PlayerIndex.PLAYER_0,
            target=None,
            deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
            earliest=SemanticTimepoint.CURRENT_PROMPT,
            latest=SemanticTimepoint.BEFORE_CURRENT_ATTACK,
            claim_ids=(),
            authority=TransitionAuthority.CABT_LEGAL,
            evidence=("complete_route",),
        )
        for index, kind in enumerate(kinds)
    )
    edges = tuple(
        PlanEdge(
            edge_id=f"edge:{index}",
            before_step_id=steps[index].step_id,
            after_step_id=steps[index + 1].step_id,
            relation=PlanEdgeRelation.BEFORE,
        )
        for index in range(len(steps) - 1)
    )
    route = PlanRoute(
        route_id="route:complete",
        goal_id="goal:complete",
        source_plan_id="plan:complete",
        step_ids=tuple(step.step_id for step in steps),
        terminal_step_id=steps[-1].step_id,
        requirements=(),
        status=PlanStatus.FEASIBLE,
        critical_path_length=len(steps),
        semantic_actions_remaining=len(steps),
        resource_slack=0,
        deadline_phase_slack=0,
        categorical=True,
        confidence=1.0,
    )
    goal = PlanGoal(
        goal_id="goal:complete",
        source_plan_id="plan:complete",
        kind=PlanKind.ATTACK_THIS_TURN,
        actor=PlayerIndex.PLAYER_0,
        target_entities=("attacker",),
        goal_predicate="complete chained attack",
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        route_ids=(route.route_id,),
        expected_prizes=1,
        failure_consequence="miss attack",
        confidence=1.0,
        evidence=("complete_route",),
        status=PlanStatus.FEASIBLE,
    )
    graph = JointPlanGraph(
        actor=PlayerIndex.PLAYER_0,
        horizon=SemanticDeadline.BY_START_OF_OUR_NEXT_TURN,
        pools=(),
        claims=(),
        steps=steps,
        edges=edges,
        routes=(route,),
        goals=(goal,),
        obligations=(),
        allocations=(),
        compatibility_certificates=(),
        mutually_exclusive_plan_pairs=(),
        truncated=False,
        diagnostics=(),
        fingerprint="graph:complete",
    )

    assert tuple(step.kind for step in graph.steps) == kinds
    assert project_plans(graph)[0].plan_id == "plan:complete"

    with pytest.raises(ValueError, match="acyclic"):
        replace(
            graph,
            edges=(
                *edges,
                PlanEdge(
                    edge_id="edge:cycle",
                    before_step_id=steps[-1].step_id,
                    after_step_id=steps[0].step_id,
                    relation=PlanEdgeRelation.BEFORE,
                ),
            ),
        )

    late_first = replace(
        steps[0],
        earliest=SemanticTimepoint.END_CURRENT_TURN,
        latest=SemanticTimepoint.END_CURRENT_TURN,
    )
    early_second = replace(
        steps[1],
        earliest=SemanticTimepoint.CURRENT_PROMPT,
        latest=SemanticTimepoint.BEFORE_CURRENT_ATTACK,
    )
    with pytest.raises(ValueError, match="misses a step deadline"):
        replace(
            graph,
            steps=(late_first, early_second, *steps[2:]),
        )
