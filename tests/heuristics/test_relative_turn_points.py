from __future__ import annotations

from dataclasses import replace

from pokemon_tcg_ai.heuristics import (
    RelativeTurnActor,
    RelativeTurnPhase,
    RelativeTurnPoint,
    relative_turn_point_for_deadline,
)
from pokemon_tcg_ai.heuristics.plan_graphs import (
    PlanStep,
    PlanStepKind,
    ResourceKind,
    ResourcePool,
)
from pokemon_tcg_ai.heuristics.plans import SemanticDeadline
from pokemon_tcg_ai.heuristics.transitions import (
    SemanticTimepoint,
    TransitionAuthority,
)
from pokemon_tcg_ai.models import PlayerIndex


def test_relative_turn_points_order_the_full_control_horizon() -> None:
    points = (
        RelativeTurnPoint.actor_turn(0, RelativeTurnPhase.MAIN),
        RelativeTurnPoint.opponent_reply(1, RelativeTurnPhase.MAIN),
        RelativeTurnPoint.actor_turn(1, RelativeTurnPhase.MAIN),
        RelativeTurnPoint.opponent_reply(2, RelativeTurnPhase.MAIN),
        RelativeTurnPoint.actor_turn(2, RelativeTurnPhase.MAIN),
    )
    assert [point.rank for point in points] == sorted(
        point.rank for point in points
    )
    assert points[1].actor == RelativeTurnActor.OPPONENT
    assert points[3].turn_offset == 1


def test_legacy_deadlines_derive_actor_relative_epochs() -> None:
    opponent_attack = relative_turn_point_for_deadline(
        SemanticDeadline.BEFORE_OPPONENT_ATTACK
    )
    next_turn = relative_turn_point_for_deadline(
        SemanticDeadline.BY_START_OF_OUR_NEXT_TURN
    )
    terminal = relative_turn_point_for_deadline(
        SemanticDeadline.BEFORE_PLAN_TERMINAL
    )
    assert opponent_attack == RelativeTurnPoint.opponent_reply(
        1,
        RelativeTurnPhase.BEFORE_ATTACK,
    )
    assert next_turn == RelativeTurnPoint.actor_turn(
        1,
        RelativeTurnPhase.START,
    )
    assert terminal.rank > RelativeTurnPoint.opponent_reply(
        2,
        RelativeTurnPhase.ATTACK,
    ).rank


def test_plan_steps_and_resource_pools_keep_epochs_in_sync_on_replace() -> None:
    step = PlanStep(
        step_id="step:relative",
        kind=PlanStepKind.ATTACK,
        actor=PlayerIndex.PLAYER_0,
        target=None,
        deadline=SemanticDeadline.BY_END_OF_CURRENT_TURN,
        earliest=SemanticTimepoint.CURRENT_PROMPT,
        latest=SemanticTimepoint.BEFORE_CURRENT_ATTACK,
        claim_ids=(),
        authority=TransitionAuthority.CABT_LEGAL,
    )
    later = replace(
        step,
        earliest=SemanticTimepoint.END_CURRENT_TURN,
        latest=SemanticTimepoint.END_CURRENT_TURN,
    )
    assert later.earliest_turn_point.phase == RelativeTurnPhase.END
    assert later.latest_turn_point.phase == RelativeTurnPhase.END

    pool = ResourcePool(
        resource_id="pool:relative",
        kind=ResourceKind.ACTION_WINDOW,
        actor=PlayerIndex.PLAYER_0,
        scope="current_turn:attack",
        guaranteed_capacity=1,
        possible_capacity=1,
        reusable=False,
        available_from=SemanticTimepoint.CURRENT_PROMPT,
        expires_at=SemanticTimepoint.ATTACK_RESOLUTION,
    )
    assert pool.available_turn_point.phase == RelativeTurnPhase.MAIN
    assert pool.expires_turn_point.phase == RelativeTurnPhase.ATTACK
