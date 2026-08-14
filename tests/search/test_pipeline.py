from __future__ import annotations

import math

from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.search.aggregate import OverrideGateConfig
from pokemon_tcg_ai.search.engine import SearchEngineConfig
from pokemon_tcg_ai.search.native import NativeSearchNode
from pokemon_tcg_ai.search.pipeline import run_search_pipeline
from pokemon_tcg_ai.search.posterior import build_opponent_prior
from pokemon_tcg_ai.search.trace import BudgetConfig, SearchOutcome

from tests import ROOT
from tests.heuristics import test_strategic_phase2 as phase2


class _TerminalArena:
    def __init__(self, links) -> None:
        self.links = links
        self.closed = False
        self.generation = 1
        self._next_id = 0
        self.nodes: list[NativeSearchNode] = []

    @property
    def live_node_count(self) -> int:
        return sum(not node.released for node in self.nodes)

    def _node(self, parsed, world_id, parent=None, selection=()):
        node = NativeSearchNode(
            search_id=self._next_id,
            parsed_observation=parsed,
            world_id=world_id,
            arena_generation=self.generation,
            parent_search_id=(
                parent.search_id if parent is not None else None
            ),
            incoming_selection=selection,
        )
        self._next_id += 1
        self.nodes.append(node)
        return node

    def begin(self, parsed, world, *, manual_coin=False):
        assert not manual_coin
        return self._node(parsed, world.world_id)

    def step(self, parent, selected_indices):
        raw = phase2._raw_observation(
            result=0 if tuple(selected_indices) == (1,) else 1
        )
        terminal = parse_observation(raw, definition_index=self.links)
        return self._node(
            terminal,
            parent.world_id,
            parent=parent,
            selection=tuple(selected_indices),
        )

    def release(self, node):
        node._released = True

    def close(self):
        for node in self.nodes:
            node._released = True
        self.closed = True


def _actionable():
    phase2.StrategicPhaseTwoTest.setUpClass()
    raw = phase2._raw_observation()
    raw["current"]["players"][0]["deckCount"] = 54
    raw["current"]["players"][1]["deckCount"] = 53
    raw["select"] = {
        "type": 0,
        "context": 0,
        "minCount": 1,
        "maxCount": 1,
        "remainDamageCounter": 0,
        "remainEnergyCost": 0,
        "contextCard": None,
        "effect": None,
        "deck": None,
        "option": [
            {"type": 13, "attackId": 45},
            {"type": 14},
        ],
    }
    return parse_observation(
        raw,
        definition_index=phase2.StrategicPhaseTwoTest.link_index,
    )


def _config():
    return SearchEngineConfig(
        budget=BudgetConfig(
            wall_time_seconds=2.0,
            native_step_limit=32,
            world_limit=4,
            candidate_limit=2,
            prompt_depth_limit=8,
        ),
        override_gate=OverrideGateConfig(
            minimum_paired_posterior_coverage=0.75,
            minimum_paired_effective_sample_size=3.0,
            minimum_leaf_confidence=0.9,
            practical_margin=0.1,
        ),
        protected_fallback_seconds=0.01,
    )


def test_pipeline_composes_common_world_search_and_updates_knowledge_once():
    parsed = _actionable()
    fire = tuple(
        load_deck(ROOT / "configs" / "decks" / "fire_test.csv")
    )
    prior = build_opponent_prior(
        known_hypotheses=((fire, 1.0, "known", "fire"),),
        unknown_library=((fire, 1.0, "library", "fire"),),
        unknown_mass=0.25,
        open_world_prior_mass=0.0,
    )
    arena = _TerminalArena(phase2.StrategicPhaseTwoTest.link_index)

    result = run_search_pipeline(
        parsed,
        definitions=phase2.StrategicPhaseTwoTest.card_index,
        own_deck=fire,
        controlled_deck_profile=phase2.StrategicPhaseTwoTest.profile,
        root_player=PlayerIndex.PLAYER_0,
        opponent_prior=prior,
        arena_factory=lambda: arena,
        search_config=_config(),
        trace_id="pipeline-test",
    )

    assert result.baseline.selected_indices == (0,)
    assert result.selected_indices == (1,)
    assert result.search.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    assert result.worlds.is_usable
    # This board-only decision does not depend on hidden order, so one exact
    # representative is sufficient even though the budget permits four.
    assert len(result.worlds.worlds) == 1
    assert result.worlds.sample_weight == 1.0
    assert result.worlds.represented_mass == 1.0
    assert result.worlds.completed_mass == 1.0
    assert len(result.public_knowledge.processed_observation_fingerprints) == 1
    assert arena.closed
    assert arena.live_node_count == 0


def test_pipeline_residual_world_cannot_authorize_an_override():
    parsed = _actionable()
    fire = tuple(
        load_deck(ROOT / "configs" / "decks" / "fire_test.csv")
    )
    grass = tuple(
        load_deck(ROOT / "configs" / "decks" / "grass_test.csv")
    )
    prior = build_opponent_prior(
        unknown_library=((grass, 1.0, "library", "grass"),),
        unknown_mass=1.0,
    )

    arena = _TerminalArena(phase2.StrategicPhaseTwoTest.link_index)

    result = run_search_pipeline(
        parsed,
        definitions=phase2.StrategicPhaseTwoTest.card_index,
        own_deck=fire,
        controlled_deck_profile=phase2.StrategicPhaseTwoTest.profile,
        root_player=PlayerIndex.PLAYER_0,
        opponent_prior=prior,
        arena_factory=lambda: arena,
        search_config=_config(),
    )

    assert result.belief.is_supported
    assert math.isclose(
        result.belief.summary.open_world_probability,
        1.0,
        abs_tol=1e-12,
    )
    assert result.belief.summary.belief_health == 0.0
    assert result.worlds.is_usable
    assert result.worlds.represented_mass < 1.0
    assert result.worlds.completed_mass == result.worlds.represented_mass
    assert sum(world.validation_mass for world in result.worlds.worlds) == 0.0
    assert result.search.trace.outcome == SearchOutcome.HEURISTIC_RETAINED
    assert result.selected_indices == result.baseline.selected_indices
    assert arena.closed
