"""Resource, sequencing, and horizon scenarios from the design baseline."""

from __future__ import annotations

from pokemon_tcg_ai.actions import CardOption
from pokemon_tcg_ai.cabt_protocol import AreaType
from pokemon_tcg_ai.heuristics.baseline import run_heuristic_baseline
from pokemon_tcg_ai.heuristics.plans import PlanKind
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation

from tests.heuristics import test_phase6_planners as phase6_fixtures
from tests.heuristics import test_strategic_phase2 as phase2_fixtures

from .support import (
    ScriptedSelectionArena,
    real_catalog,
    real_profile,
    run_baseline,
    selection_prompt,
    terminal_raw,
    world_batch,
)


def test_tutor_target_and_joint_discard_preserve_the_same_route():
    cards, definitions, links = phase6_fixtures._definitions()
    profile = phase6_fixtures._profile(cards)
    looked_at = [
        phase6_fixtures._card(500, 100),
        phase6_fixtures._card(102, 101),
        phase6_fixtures._card(101, 102),
    ]
    tutor_raw = phase6_fixtures._observation(
        select_type=1,
        # This selection is explicitly TO_HAND.  A LOOK prompt alone does
        # not prove that the selected card is acquired rather than merely
        # revealed or reordered.
        context=7,
        hand=[],
        options=[
            {
                "type": 3,
                "area": 1,
                "index": index,
                "playerIndex": 0,
            }
            for index in range(3)
        ],
    )
    tutor_raw["select"]["deck"] = looked_at
    tutor_parsed = parse_observation(tutor_raw, definition_index=links)
    tutor = run_heuristic_baseline(
        tutor_parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )

    def transition(_world, history):
        if len(history) == 1:
            return phase6_fixtures._observation(
                select_type=1,
                context=8,
                minimum=2,
                maximum=2,
                hand=[
                    phase6_fixtures._card(102, 101),
                    phase6_fixtures._card(300, 201),
                    phase6_fixtures._card(300, 202),
                ],
                options=[
                    {
                        "type": 3,
                        "area": 2,
                        "index": index,
                        "playerIndex": 0,
                    }
                    for index in range(3)
                ],
            )
        return terminal_raw(0)

    arena = ScriptedSelectionArena(links, transition)
    root = arena.begin(tutor_parsed, world_batch(profile).worlds[0])
    discard_node = arena.step(root, tutor.selected_indices)
    discard = run_heuristic_baseline(
        discard_node.parsed_observation,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    terminal = arena.step(discard_node, discard.selected_indices)

    assert tutor.selected_indices == (1,)
    assert "obligation_tutor" in tutor.selected_assessment.role_tags
    assert "obligation_tutor_progress" in (
        tutor.selected_assessment.role_tags
    )
    assert tutor.selected_assessment.obligations_completed == ()
    prompt = tutor_parsed.actionable_prompt
    assert prompt is not None
    selected_target = prompt.options[tutor.selected_indices[0]]
    assert isinstance(selected_target, CardOption)
    assert selected_target.area == AreaType.DECK
    assert tutor.selected_candidate.target_references[0].card_id == 102
    assert set(discard.selected_indices) == {1, 2}
    assert "obligation_preserving_discard" in (
        discard.selected_assessment.role_tags
    )
    assert discard.selected_assessment.obligations_preserved
    # Both Energy cards are the remaining supply for a separate, uncertain
    # bench route.  Discarding them can damage that route, but must preserve
    # the already-satisfied evolution route selected by the tutor.
    assert discard.selected_assessment.obligations_damaged
    evolution_discard = next(
        assessment
        for assessment in discard.assessments
        if 0 in assessment.candidate.selected_indices
    )
    assert evolution_discard.plan_impact is not None
    assert evolution_discard.plan_impact.opportunity_costs
    assert evolution_discard.plan_impact.resource_slack_delta is not None
    assert evolution_discard.plan_impact.resource_slack_delta < 0
    assert any(
        conflict.code == "guaranteed_resource_slack_reduced"
        for conflict in evolution_discard.plan_impact.conflicts
    )
    assert arena.step_calls == [
        (root.world_id, (1,)),
        (root.world_id, discard.selected_indices),
    ]
    assert terminal.parsed_observation.snapshot is not None
    assert terminal.parsed_observation.snapshot.winner_index == (
        PlayerIndex.PLAYER_0
    )
    arena.close()
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_safe_draw_is_taken_before_specific_search():
    cards, definitions, links = real_catalog()
    raw = phase2_fixtures._raw_observation()
    raw["current"]["players"][0]["active"][0]["energies"] = []
    raw["current"]["players"][0]["active"][0]["energyCards"] = []
    raw["current"]["players"][0]["hand"] = [
        phase2_fixtures._card(1085, 103, 0),
        phase2_fixtures._card(1119, 104, 0),
    ]
    raw["current"]["players"][0]["handCount"] = 2
    raw["select"] = selection_prompt(
        [
            {"type": 7, "index": 0},
            {"type": 7, "index": 1},
        ]
    )
    parsed = parse_observation(raw, definition_index=links)
    profile = real_profile((2, 31, 46, 1085, 1119))
    baseline = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }

    assert baseline.selected_indices == (0,)
    assert "draw_action" in by_selection[(0,)].role_tags
    assert "tutor_target" in by_selection[(1,)].role_tags
    assert by_selection[(0,)].total_score > by_selection[(1,)].total_score
    assert profile.card_counts[1085] == 1

    def transition(_world, history):
        if len(history) == 1:
            search_raw = phase2_fixtures._raw_observation()
            search_own = search_raw["current"]["players"][0]
            search_own["active"][0]["energies"] = []
            search_own["active"][0]["energyCards"] = []
            search_own["hand"] = [
                phase2_fixtures._card(1119, 104, 0),
                phase2_fixtures._card(46, 105, 0),
            ]
            search_own["handCount"] = 2
            search_raw["select"] = selection_prompt(
                [
                    {"type": 7, "index": 0},
                    {"type": 14},
                ]
            )
            return search_raw
        if len(history) == 2:
            lookup_raw = phase2_fixtures._raw_observation()
            lookup_own = lookup_raw["current"]["players"][0]
            lookup_own["active"][0]["energies"] = []
            lookup_own["active"][0]["energyCards"] = []
            lookup_own["hand"] = []
            lookup_own["handCount"] = 0
            lookup_raw["current"]["looking"] = [
                phase2_fixtures._card(31, 200, 0),
                phase2_fixtures._card(2, 201, 0),
            ]
            lookup_raw["select"] = selection_prompt(
                [
                    {
                        "type": 3,
                        "area": 12,
                        "index": index,
                        "playerIndex": 0,
                    }
                    for index in range(2)
                ],
                select_type=1,
                # Selecting from the looked-at zone is only a routed
                # acquisition when CABT identifies the destination as hand.
                context=7,
            )
            return lookup_raw
        return terminal_raw(0)

    arena = ScriptedSelectionArena(links, transition)
    root = arena.begin(parsed, world_batch(profile).worlds[0])
    search_node = arena.step(root, baseline.selected_indices)
    search = run_heuristic_baseline(
        search_node.parsed_observation,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    lookup_node = arena.step(search_node, search.selected_indices)
    lookup = run_heuristic_baseline(
        lookup_node.parsed_observation,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    terminal = arena.step(lookup_node, lookup.selected_indices)

    assert search.selected_indices == (0,)
    assert "tutor_target" in search.selected_assessment.role_tags
    assert lookup.selected_indices == (1,)
    lookup_prompt = lookup_node.parsed_observation.actionable_prompt
    assert lookup_prompt is not None
    energy_target = lookup_prompt.options[lookup.selected_indices[0]]
    assert isinstance(energy_target, CardOption)
    assert energy_target.area == AreaType.LOOKING
    assert lookup.selected_candidate.target_references[0].card_id == 2
    assert "obligation_tutor" in lookup.selected_assessment.role_tags
    assert arena.step_calls == [
        (root.world_id, (0,)),
        (root.world_id, (0,)),
        (root.world_id, (1,)),
    ]
    assert terminal.parsed_observation.snapshot is not None
    assert terminal.parsed_observation.snapshot.winner_index == (
        PlayerIndex.PLAYER_0
    )
    arena.close()
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_final_bench_slot_is_preserved_for_a_future_requirement():
    raw = phase6_fixtures._observation(
        select_type=0,
        context=0,
        hand=[phase6_fixtures._card(100, 10)],
        options=[
            {"type": 7, "index": 0},
            {"type": 14},
        ],
    )
    own = raw["current"]["players"][0]
    own["active"][0]["energies"] = []
    own["active"][0]["energyCards"] = []
    own["bench"] = [
        phase6_fixtures._in_play(100, 20 + index)
        for index in range(4)
    ]
    _, baseline = run_baseline(
        raw,
        cards=phase6_fixtures._definitions()[0],
        definitions=phase6_fixtures._definitions()[1],
        links=phase6_fixtures._definitions()[2],
        profile=phase6_fixtures._profile(
            phase6_fixtures._definitions()[0]
        ),
    )
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }

    assert baseline.selected_indices == (1,)
    assert "last_bench_slot_at_risk" in by_selection[(0,)].role_tags
    assert "low_priority_basic_would_fill_last_bench_slot" in (
        by_selection[(0,)].reason_codes
    )
    assert by_selection[(1,)].total_score > by_selection[(0,)].total_score

    cards, definitions, links = phase6_fixtures._definitions()
    profile = phase6_fixtures._profile(cards)

    def transition(_world, history):
        if history[0] == (0,):
            return terminal_raw(1)
        if len(history) == 1:
            future_raw = phase6_fixtures._observation(
                select_type=0,
                context=0,
                hand=[phase6_fixtures._card(101, 50)],
                options=[{"type": 7, "index": 0}],
            )
            future_own = future_raw["current"]["players"][0]
            future_own["bench"] = [
                phase6_fixtures._in_play(100, 20 + index)
                for index in range(4)
            ]
            return future_raw
        return terminal_raw(0)

    arena = ScriptedSelectionArena(links, transition)
    root = arena.begin(
        baseline.strategic_state.observation,
        world_batch(profile).worlds[0],
    )
    future_node = arena.step(root, baseline.selected_indices)
    future = run_heuristic_baseline(
        future_node.parsed_observation,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    terminal = arena.step(future_node, future.selected_indices)
    consumed_root = arena.begin(
        baseline.strategic_state.observation,
        world_batch(profile).worlds[0],
    )
    consumed = arena.step(consumed_root, (0,))

    assert future.selected_indices == (0,)
    assert future.selected_candidate.subject_references[0].card_id == 101
    assert terminal.parsed_observation.snapshot is not None
    assert terminal.parsed_observation.snapshot.winner_index == (
        PlayerIndex.PLAYER_0
    )
    assert consumed.parsed_observation.snapshot is not None
    assert consumed.parsed_observation.snapshot.winner_index == (
        PlayerIndex.PLAYER_1
    )
    arena.close()
    assert arena.close_count == 1
    assert arena.live_node_count == 0

    control_raw = phase6_fixtures._observation(
        select_type=0,
        context=0,
        hand=[phase6_fixtures._card(100, 10)],
        options=[
            {"type": 7, "index": 0},
            {"type": 14},
        ],
    )
    control_own = control_raw["current"]["players"][0]
    control_own["active"][0]["energies"] = []
    control_own["active"][0]["energyCards"] = []
    control_own["bench"] = [
        phase6_fixtures._in_play(100, 20 + index)
        for index in range(3)
    ]
    _, control = run_baseline(
        control_raw,
        cards=cards,
        definitions=definitions,
        links=links,
        profile=profile,
    )
    assert control.selected_indices == (0,)
    assert "last_bench_slot_at_risk" not in (
        control.selected_assessment.role_tags
    )


def test_evolution_is_held_when_it_spends_the_only_competing_route():
    cards, definitions, links = phase6_fixtures._definitions()
    raw = phase6_fixtures._observation(
        select_type=0,
        context=0,
        hand=[phase6_fixtures._card(102, 10)],
        options=[
            {
                "type": 9,
                "area": 2,
                "index": 0,
                "inPlayArea": 4,
                "inPlayIndex": 0,
            },
            {"type": 14},
        ],
    )
    own = raw["current"]["players"][0]
    own["active"][0]["hp"] = 40
    own["active"][0]["maxHp"] = 160
    own["active"][0]["energies"] = []
    own["active"][0]["energyCards"] = []
    own["bench"] = [phase6_fixtures._in_play(100, 30)]
    _, baseline = run_baseline(
        raw,
        cards=cards,
        definitions=definitions,
        links=links,
        profile=phase6_fixtures._profile(cards),
    )
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }

    assert baseline.selected_indices == (1,)
    assert "scarce_evolution_route_at_risk" in (
        by_selection[(0,)].role_tags
    )
    assert by_selection[(1,)].total_score > by_selection[(0,)].total_score


def test_recovery_is_declined_when_it_cannot_restore_an_active_plan():
    cards, definitions, links = phase6_fixtures._definitions()
    raw = phase6_fixtures._observation(
        select_type=1,
        context=7,
        minimum=0,
        maximum=1,
        discard=[phase6_fixtures._card(500, 10)],
        options=[
            {
                "type": 3,
                "area": 3,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    )
    raw["current"]["turn"] = 1
    raw["current"]["players"][0]["prize"] = [None]
    raw["current"]["players"][1]["active"][0]["hp"] = 40
    _, baseline = run_baseline(
        raw,
        cards=cards,
        definitions=definitions,
        links=links,
        profile=phase6_fixtures._profile(cards),
    )
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }

    assert baseline.selected_indices == ()
    assert "defer_uncommitted_recovery" in by_selection[(0,)].role_tags
    assert by_selection[()].total_score > by_selection[(0,)].total_score
    assert any(
        plan.kind == PlanKind.WIN_NOW
        for plan in baseline.strategic_state.plans
    )

    useful_raw = phase6_fixtures._observation(
        select_type=1,
        context=7,
        minimum=0,
        maximum=1,
        discard=[phase6_fixtures._card(102, 11)],
        options=[
            {
                "type": 3,
                "area": 3,
                "index": 0,
                "playerIndex": 0,
            }
        ],
    )
    useful_raw["current"]["turn"] = 1
    useful_raw["current"]["players"][0]["prize"] = [None]
    useful_raw["current"]["players"][1]["active"][0]["hp"] = 140
    _, useful = run_baseline(
        useful_raw,
        cards=cards,
        definitions=definitions,
        links=links,
        profile=phase6_fixtures._profile(cards),
    )

    assert useful.selected_indices == (0,)
        # Recovery to hand advances the attack route; the separate evolution
        # transition is still required before the obligation is complete.
    assert "obligation_recovery_progress" in (
        useful.selected_assessment.role_tags
    )
    assert useful.selected_assessment.obligations_completed == ()
    assert useful.selected_assessment.plans_enabled == ()


def test_concrete_self_deck_out_draw_is_rejected():
    cards, definitions, links = real_catalog()
    raw = phase2_fixtures._raw_observation()
    raw["current"]["players"][0]["deckCount"] = 0
    raw["current"]["players"][0]["hand"] = [
        phase2_fixtures._card(1181, 103, 0)
    ]
    raw["current"]["players"][0]["handCount"] = 1
    raw["select"] = selection_prompt(
        [
            {"type": 7, "index": 0},
            {"type": 13, "attackId": 44},
        ]
    )
    parsed = parse_observation(raw, definition_index=links)
    profile = real_profile((2, 31, 46, 1181))
    baseline = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }

    assert baseline.selected_indices == (1,)
    assert "concrete_self_deck_out" in by_selection[(0,)].role_tags
    assert "mandatory_draw_exceeds_observed_deck" in (
        by_selection[(0,)].reason_codes
    )
    assert by_selection[(1,)].total_score > by_selection[(0,)].total_score
