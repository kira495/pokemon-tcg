from __future__ import annotations

from dataclasses import replace

from pokemon_tcg_ai.heuristics.agenda import (
    AgendaInvalidationReason,
    AgendaResolutionStatus,
    create_turn_agenda,
    resolve_turn_agenda,
)

from tests.heuristics.test_planners import _context, _raw_main


def _agenda_and_state():
    _parsed, context = _context(_raw_main([{"type": 14}]))
    state = context.strategic_state
    allocation = max(
        (
            item
            for item in state.plan_graph.allocations
            if item.status.value in {"exact", "possible"}
        ),
        key=lambda item: (len(item.plan_ids), item.allocation_id),
    )
    goal_ids = tuple(
        goal.goal_id
        for goal in state.plan_graph.goals
        if goal.source_plan_id in allocation.plan_ids
    )
    agenda = create_turn_agenda(
        state,
        selected_plan_ids=allocation.plan_ids,
        selected_goal_ids=goal_ids,
        selected_route_ids=allocation.route_ids,
        allocation=allocation,
        confidence=allocation.confidence,
    )
    assert agenda is not None
    return agenda, state


def test_turn_agenda_rebinds_across_same_turn_main_return() -> None:
    agenda, state = _agenda_and_state()
    resolution = resolve_turn_agenda(agenda, state)

    assert resolution.status == AgendaResolutionStatus.REBOUND
    assert resolution.active_agenda is not None
    assert resolution.active_agenda.agenda_id == agenda.agenda_id
    assert resolution.active_agenda.revision == agenda.revision + 1


def test_turn_agenda_rebinds_changed_allocation_and_reservations() -> None:
    agenda, state = _agenda_and_state()
    graph = state.plan_graph
    original = next(
        item for item in graph.allocations if item.allocation_id == agenda.allocation_id
    )
    rebound = replace(
        original,
        allocation_id=original.allocation_id + ":rebound",
    )
    changed_graph = replace(
        graph,
        allocations=tuple(
            rebound if item.allocation_id == original.allocation_id else item
            for item in graph.allocations
        ),
        fingerprint=graph.fingerprint + ":public-update",
    )
    graphs = list(state.plan_graphs)
    graphs[int(state.decision_player)] = changed_graph
    changed_state = replace(state, plan_graphs=tuple(graphs))

    resolution = resolve_turn_agenda(agenda, changed_state)

    assert resolution.status == AgendaResolutionStatus.REBOUND
    assert resolution.active_agenda is not None
    assert resolution.active_agenda.allocation_id == rebound.allocation_id
    assert resolution.active_agenda.reservation_bindings == rebound.bindings


def test_incompatible_public_graph_change_is_explicit() -> None:
    agenda, state = _agenda_and_state()
    incompatible = replace(
        agenda,
        selected_route_ids=(*agenda.selected_route_ids, "route:lost"),
        graph_fingerprint="prior-public-graph",
    )

    resolution = resolve_turn_agenda(incompatible, state)

    assert resolution.status == AgendaResolutionStatus.INVALIDATED
    assert AgendaInvalidationReason.LOST_LEGAL_TRANSITION in resolution.reasons
    assert (
        AgendaInvalidationReason.PUBLIC_EVIDENCE_INCOMPATIBLE
        in resolution.reasons
    )


def test_unrelated_route_truncation_does_not_invalidate_selected_route() -> None:
    agenda, state = _agenda_and_state()
    graph = state.plan_graph
    changed_graph = replace(
        graph,
        truncated=True,
        diagnostics=(*graph.diagnostics, "route_bound_exhausted:unrelated-plan"),
        fingerprint=graph.fingerprint + ":truncated-unrelated",
    )
    graphs = list(state.plan_graphs)
    graphs[int(state.decision_player)] = changed_graph

    resolution = resolve_turn_agenda(
        agenda,
        replace(state, plan_graphs=tuple(graphs)),
    )

    assert resolution.status == AgendaResolutionStatus.REBOUND
    assert AgendaInvalidationReason.GRAPH_TRUNCATED not in resolution.reasons


def test_turn_agenda_expires_on_turn_change() -> None:
    agenda, _state = _agenda_and_state()
    raw = _raw_main([{"type": 14}])
    raw["current"]["turn"] = 2
    _parsed, changed = _context(raw)

    resolution = resolve_turn_agenda(agenda, changed.strategic_state)

    assert resolution.status == AgendaResolutionStatus.INVALIDATED
    assert AgendaInvalidationReason.TURN_CHANGED in resolution.reasons


def test_turn_agenda_invalidates_exhausted_reservation() -> None:
    agenda, state = _agenda_and_state()
    exhausted = replace(
        agenda,
        reservation_bindings=(("claim:missing", "pool:missing"),),
    )

    resolution = resolve_turn_agenda(exhausted, state)

    assert resolution.status == AgendaResolutionStatus.INVALIDATED
    assert AgendaInvalidationReason.RESERVATION_EXHAUSTED in resolution.reasons


def test_higher_authority_fact_invalidates_without_forcing_agenda() -> None:
    agenda, state = _agenda_and_state()
    resolution = resolve_turn_agenda(
        agenda,
        state,
        higher_authority_fact=True,
    )

    assert resolution.status == AgendaResolutionStatus.INVALIDATED
    assert AgendaInvalidationReason.HIGHER_AUTHORITY_FACT in resolution.reasons
