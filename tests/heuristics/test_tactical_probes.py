from __future__ import annotations

from dataclasses import replace

from pokemon_tcg_ai.heuristics.candidates import generate_candidates
from pokemon_tcg_ai.heuristics.probes import (
    TacticalProbeDisposition,
    TacticalProbeResult,
    run_tactical_probes,
    tactical_probe_eligibility,
)
from pokemon_tcg_ai.heuristics.transitions import (
    ActionKind,
    OutcomeNature,
    bind_candidate_transitions,
)
from pokemon_tcg_ai.models import Zone

from tests.heuristics.test_planners import _context, _raw_main


def _exact_node(node):
    return replace(
        node,
        exact=True,
        unresolved_fields=(),
        children=tuple(_exact_node(child) for child in node.children),
        branches=tuple(
            replace(branch, body=_exact_node(branch.body))
            for branch in node.branches
        ),
    )


def _probe_fixture():
    raw = _raw_main([{"type": 13, "attackId": 1000}, {"type": 14}])
    raw["current"]["players"][0]["prize"] = [None, None]
    parsed, context = _context(raw)
    generated = generate_candidates(
        parsed,
        deck_profile=context.strategic_state.actor_deck_profile,
    )
    transitions = bind_candidate_transitions(
        context.strategic_state.transition_surface,
        generated.candidates,
    )
    attack = next(
        item for item in transitions if ActionKind.ATTACK in item.action_kinds
    )
    exact = replace(
        attack,
        confidence=1.0,
        unresolved_fields=(),
        program=replace(
            attack.program,
            root=_exact_node(attack.program.root),
            unresolved_fields=(),
        ),
    )
    candidate = next(
        item
        for item in generated.candidates
        if item.candidate_id == exact.candidate_id
    )
    return parsed, context.strategic_state, candidate, exact


def test_probe_eligibility_rejects_hidden_and_chance_dependencies() -> None:
    _parsed, state, _candidate, exact = _probe_fixture()
    hidden = replace(exact, source_zones=(Zone.DECK,))
    random = replace(
        exact,
        outcome=replace(exact.outcome, nature=OutcomeNature.STOCHASTIC),
    )

    hidden_ok, hidden_reasons, _ = tactical_probe_eligibility(state, hidden)
    random_ok, random_reasons, _ = tactical_probe_eligibility(state, random)

    assert not hidden_ok
    assert "hidden_zone_dependency" in hidden_reasons
    assert not random_ok
    assert "transition_outcome_not_deterministic" in random_reasons


def test_probe_accepts_exact_completed_attack_from_injected_advisor() -> None:
    _parsed, state, candidate, exact = _probe_fixture()

    class Advisor:
        def probe(self, request):
            assert request.max_native_steps == 16
            assert request.resolve_forced_single_choice_only
            return TacticalProbeResult(
                candidate_id=request.candidate.candidate_id,
                disposition=TacticalProbeDisposition.ACCEPTED,
                elapsed_ms=1.0,
                native_steps=3,
                completed_attack=True,
                knockouts=1,
                prizes_awarded=1,
                public_post_attack_fingerprint="public:after",
            )

    results = run_tactical_probes(
        Advisor(),
        state,
        (candidate,),
        (exact,),
        (),
    )

    assert len(results) == 1
    assert results[0].disposition == TacticalProbeDisposition.ACCEPTED
    assert results[0].completed_attack


def test_probe_timeout_and_cleanup_fault_leave_no_exact_result() -> None:
    _parsed, state, candidate, exact = _probe_fixture()

    class SlowAdvisor:
        def probe(self, request):
            return TacticalProbeResult(
                candidate_id=request.candidate.candidate_id,
                disposition=TacticalProbeDisposition.REJECTED,
                elapsed_ms=31.0,
                native_steps=1,
                rejection_reasons=("backend_stopped",),
            )

    slow = run_tactical_probes(
        SlowAdvisor(), state, (candidate,), (exact,), ()
    )[0]
    assert slow.disposition == TacticalProbeDisposition.TIMEOUT
    assert slow.line_outcome is None

    class CleanupAdvisor:
        def probe(self, request):
            return TacticalProbeResult(
                candidate_id=request.candidate.candidate_id,
                disposition=TacticalProbeDisposition.REJECTED,
                elapsed_ms=1.0,
                native_steps=1,
                cleanup_succeeded=False,
                rejection_reasons=("cleanup_failed",),
            )

    cleanup = run_tactical_probes(
        CleanupAdvisor(), state, (candidate,), (exact,), ()
    )[0]
    assert cleanup.disposition == TacticalProbeDisposition.CLEANUP_FAULT
    assert cleanup.line_outcome is None


def test_probe_requests_share_one_hundred_ms_aggregate_budget() -> None:
    _parsed, state, candidate, exact = _probe_fixture()
    candidates = tuple(
        replace(candidate, candidate_id=f"probe-candidate:{index}")
        for index in range(4)
    )
    transitions = tuple(
        replace(
            exact,
            candidate_id=item.candidate_id,
            transition_id=f"probe-transition:{index}",
        )
        for index, item in enumerate(candidates)
    )
    requested_timeouts = []

    class Advisor:
        def probe(self, request):
            requested_timeouts.append(request.timeout_ms)
            return TacticalProbeResult(
                candidate_id=request.candidate.candidate_id,
                disposition=TacticalProbeDisposition.ACCEPTED,
                elapsed_ms=29.0,
                native_steps=1,
                completed_attack=True,
            )

    results = run_tactical_probes(
        Advisor(),
        state,
        candidates,
        transitions,
        (),
    )

    assert requested_timeouts[:3] == [30.0, 30.0, 30.0]
    assert requested_timeouts[3] == 13.0
    assert sum(requested_timeouts[:3]) == 90.0
    assert any(
        item.disposition == TacticalProbeDisposition.TIMEOUT
        and "one_hundred_ms_decision_budget" in item.rejection_reasons
        for item in results
    )
