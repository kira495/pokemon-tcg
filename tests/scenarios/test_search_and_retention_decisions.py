"""Hidden-world robustness and opaque-semantics scenario decisions."""

from __future__ import annotations

import hashlib
from dataclasses import replace

from pokemon_tcg_ai.heuristics.baseline import HeuristicBaselineConfig
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.search.engine import SearchEngine
from pokemon_tcg_ai.search.trace import SearchOutcome

from tests.heuristics import test_planners as planner_fixtures
from tests.search import test_engine as search_fixtures

from .support import SelectionOutcomeArena, run_baseline


def test_robust_choice_is_kept_over_higher_mean_brittle_world_line():
    definitions, links, parsed, profile, baseline, batch = (
        search_fixtures._fixture()
    )
    worlds = tuple(
        replace(
            world,
            opponent_hand=((101,) if index == 3 else (300,)),
        )
        for index, world in enumerate(batch.worlds)
    )
    batch = replace(
        batch,
        worlds=worlds,
        fingerprint=hashlib.sha256(
            repr(
                tuple(
                    (world.world_id, world.opponent_hand)
                    for world in worlds
                )
            ).encode()
        ).hexdigest(),
    )

    def outcome(world, selected: tuple[int, ...]) -> int:
        if selected == (0,):
            return 2
        if selected == (1,):
            return 1 if 101 in world.opponent_hand else 0
        return 1

    arena = SelectionOutcomeArena(links, outcome)
    base_config = search_fixtures._config()
    config = replace(
        base_config,
        override_gate=replace(
            base_config.override_gate,
            uncertainty_z=0.0,
            practical_margin=0.1,
            maximum_additional_terminal_loss_rate=0.05,
        ),
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=config,
    )
    searched = engine.search(parsed, baseline=baseline, worlds=batch)
    estimates = {
        estimate.candidate_id: estimate
        for estimate in searched.override_decision.estimates
    }
    brittle_id = next(
        candidate.candidate_id
        for candidate in baseline.retained_candidates
        if candidate.selected_indices == (1,)
    )
    robust = estimates[baseline.selected_candidate.candidate_id]
    brittle = estimates[brittle_id]
    terminal_by_world_and_candidate = {
        (leaf.world_id, leaf.candidate_id): leaf.terminal_result
        for leaf in searched.trace.leaf_evaluations
    }

    assert baseline.selected_indices == (0,)
    assert searched.selected_indices == (0,)
    assert searched.trace.outcome == SearchOutcome.HEURISTIC_RETAINED
    assert brittle.weighted_mean > robust.weighted_mean
    assert brittle.terminal_loss_rate == 0.25
    assert {
        world.opponent_hand for world in batch.worlds
    } == {(101,), (300,)}
    for world in batch.worlds:
        assert terminal_by_world_and_candidate[
            (world.world_id, baseline.selected_candidate.candidate_id)
        ] == "draw"
        assert terminal_by_world_and_candidate[
            (world.world_id, brittle_id)
        ] == ("loss" if 101 in world.opponent_hand else "win")
    assert "terminal_loss_rate_increase" in (
        searched.override_decision.reason_codes
    )
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_opaque_effect_candidate_survives_the_soft_retention_limit():
    raw = planner_fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {"type": 13, "attackId": 999999},
            {"type": 14},
        ]
    )
    _, baseline = run_baseline(
        raw,
        config=HeuristicBaselineConfig(retention_limit=1),
    )
    opaque = next(
        candidate
        for candidate in baseline.generated_candidates
        if candidate.selected_indices == (1,)
    )

    assert opaque.unknown_semantics
    assert opaque.candidate_id in {
        candidate.candidate_id
        for candidate in baseline.retained_candidates
    }
    assert opaque.candidate_id in (
        baseline.retention_report.protected_candidate_ids
    )
    assert baseline.retention_report.effective_count > 1
