from __future__ import annotations

import hashlib
from dataclasses import replace
from unittest.mock import patch

from pokemon_tcg_ai.heuristics.baseline import run_heuristic_baseline
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.search.aggregate import OverrideGateConfig
from pokemon_tcg_ai.search.engine import (
    ContinuationRecord,
    SearchEngine,
    SearchEngineConfig,
)
from pokemon_tcg_ai.search.native import (
    NativeSearchError,
    NativeSearchErrorCategory,
    NativeSearchNode,
)
from pokemon_tcg_ai.search.trace import (
    BudgetConfig,
    SearchOutcome,
    search_trace_from_json,
)
from pokemon_tcg_ai.search.worlds import DeterminizedWorld, WorldBatch

from tests.heuristics import test_planners as fixtures


class FakeArena:
    def __init__(self, links, *, fail_first_step: bool = False) -> None:
        self.links = links
        self.fail_first_step = fail_first_step
        self.closed = False
        self.close_count = 0
        self.generation = 1
        self._next_id = 0
        self.nodes: list[NativeSearchNode] = []
        self.step_calls: list[tuple[str, tuple[int, ...]]] = []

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
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        if self.fail_first_step:
            self.fail_first_step = False
            for node in self.nodes:
                node._released = True
            self.closed = True
            raise NativeSearchError(
                NativeSearchErrorCategory.NATIVE_ERROR,
                "injected native failure",
                operation="step",
                native_code=17,
            )
        raw = fixtures._raw_main([])
        raw.pop("select", None)
        raw["current"]["result"] = 0 if selected == (1,) else 1
        terminal = parse_observation(raw, definition_index=self.links)
        return self._node(
            terminal,
            parent.world_id,
            parent=parent,
            selection=selected,
        )

    def release(self, node):
        node._released = True

    def close(self):
        self.close_count += 1
        for node in self.nodes:
            node._released = True
        self.closed = True


class TwoContinuationArena(FakeArena):
    """Expose two root-player prompts before a terminal boundary."""

    def __init__(self, links) -> None:
        super().__init__(links)
        self.depth_by_node: dict[int, int] = {}

    def begin(self, parsed, world, *, manual_coin=False):
        node = super().begin(parsed, world, manual_coin=manual_coin)
        self.depth_by_node[node.search_id] = 0
        return node

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        depth = self.depth_by_node[parent.search_id] + 1
        raw = fixtures._raw_main(
            [
                {"type": 13, "attackId": 1000},
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
                {"type": 14},
            ]
        )
        if depth == 1:
            raw["logs"] = [
                {
                    "type": 6,
                    "playerIndex": 1,
                    "cardId": 200,
                    "serial": 800 + depth,
                    "fromArea": 1,
                    "toArea": 2,
                }
            ]
        elif depth > 2:
            raw.pop("select", None)
            raw["current"]["result"] = 0
        parsed = parse_observation(raw, definition_index=self.links)
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.depth_by_node[node.search_id] = depth
        return node


class PerspectiveContinuationArena(TwoContinuationArena):
    """Alternate private opponent and root views before termination."""

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        depth = self.depth_by_node[parent.search_id] + 1
        raw = fixtures._raw_main(
            [
                {"type": 13, "attackId": 1000},
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
                {"type": 14},
            ]
        )
        if depth == 1:
            raw["current"]["yourIndex"] = 1
            raw["current"]["players"][0]["hand"] = None
            raw["current"]["players"][0]["handCount"] = 1
            raw["current"]["players"][1]["hand"] = [
                fixtures._card(300, 901, player=1)
            ]
            raw["current"]["players"][1]["handCount"] = 1
            raw["logs"] = [
                {
                    "type": 4,
                    "playerIndex": 1,
                    "cardId": 300,
                    "serial": 901,
                }
            ]
        elif depth > 2:
            raw.pop("select", None)
            raw["current"]["result"] = 0
        parsed = parse_observation(raw, definition_index=self.links)
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.depth_by_node[node.search_id] = depth
        return node


class LoopingArena(FakeArena):
    """Return dependent decisions forever without a semantic boundary."""

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        parsed = parse_observation(
            fixtures._raw_main(
                [
                    {"type": 13, "attackId": 1000},
                    {"type": 14},
                ]
            ),
            definition_index=self.links,
        )
        return self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )


def _fixture():
    cards, definitions, links = fixtures._definitions()
    parsed = parse_observation(
        fixtures._raw_main(
            [
                {"type": 13, "attackId": 1000},
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
                {"type": 14},
            ]
        ),
        definition_index=links,
    )
    profile = fixtures._profile(cards)
    baseline = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    worlds = tuple(
        DeterminizedWorld(
            world_id=f"world-{index}",
            posterior_weight=0.25,
            controlled_player=PlayerIndex.PLAYER_0,
            own_deck_order=(),
            own_prize_assignment=(),
            opponent_deck_profile=profile,
            opponent_deck_fingerprint=f"opponent-{index}",
            opponent_deck_order=(),
            opponent_prize_assignment=(),
            opponent_hand=(),
            opponent_hidden_active=(),
            evidence_fingerprint="evidence",
            sampler_version="test-sampler",
            evaluation_schedule_group="common-test-worlds",
        )
        for index in range(4)
    )
    batch = WorldBatch(
        worlds=worlds,
        requested_worlds=4,
        rejected_samples=0,
        posterior_weight_covered=1.0,
        evidence_fingerprint="evidence",
        sampler_version="test-sampler",
        fingerprint=hashlib.sha256(b"world-batch").hexdigest(),
    )
    return definitions, links, parsed, profile, baseline, batch


def _config(*, native_steps: int = 64, prompt_depth: int = 8):
    return SearchEngineConfig(
        budget=BudgetConfig(
            wall_time_seconds=2.0,
            native_step_limit=native_steps,
            world_limit=4,
            candidate_limit=3,
            prompt_depth_limit=prompt_depth,
        ),
        override_gate=OverrideGateConfig(
            minimum_paired_posterior_coverage=0.75,
            minimum_paired_effective_sample_size=3.0,
            minimum_leaf_confidence=0.9,
            practical_margin=0.1,
            uncertainty_z=1.645,
        ),
        protected_fallback_seconds=0.01,
    )


def test_world_major_search_overrides_only_after_paired_common_worlds():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert baseline.selected_indices == (0,)
    assert result.selected_indices == (1,)
    assert result.override_decision is not None
    assert result.override_decision.status.value == "override"
    assert all(round_.complete for round_ in result.rounds)
    assert len(result.rounds) == 4
    assert arena.close_count == 1
    assert arena.live_node_count == 0
    assert result.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    oracle_facts = {
        (
            leaf.candidate_id,
            leaf.tactical_oracle_fact,
        )
        for leaf in result.trace.leaf_evaluations
    }
    winning_id = next(
        candidate.candidate_id
        for candidate in baseline.retained_candidates
        if candidate.selected_indices == (1,)
    )
    assert (
        winning_id,
        "immediate_legal_winning_line",
    ) in oracle_facts
    # The retained attack intent must not leak across a search override to an
    # attachment candidate with no resolution source component.
    assert baseline.outgoing_intent is not None
    assert result.outgoing_intent is None
    assert search_trace_from_json(result.trace.to_json()) == result.trace

    # Candidate order rotates by world to counterbalance the shared RNG.
    per_world = [
        [selection for world_id, selection in arena.step_calls if world_id == f"world-{index}"]
        for index in range(4)
    ]
    assert per_world[0] == [(0,), (1,), (2,)]
    assert per_world[1] == [(1,), (2,), (0,)]


def test_timeout_excludes_the_partial_world_and_retains_baseline():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(native_steps=2),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.selected_indices == baseline.selected_indices
    assert result.trace.outcome == SearchOutcome.SEARCH_TIMEOUT
    assert len(result.rounds) == 1
    assert not result.rounds[0].complete
    assert result.trace.budget_usage.worlds_completed == 0
    assert arena.close_count == 1
    assert result.outgoing_intent is not None
    assert result.outgoing_intent.contingent_recommendations == ()


def test_systemic_native_fault_aborts_search_and_retains_baseline():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links, fail_first_step=True)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.selected_indices == baseline.selected_indices
    assert result.trace.outcome == SearchOutcome.SEARCH_ABORTED
    assert result.trace.native_failures[0].category == "native_error"
    assert result.override_decision is not None
    assert result.override_decision.chosen_candidate_id == (
        baseline.selected_candidate.candidate_id
    )
    assert result.outgoing_intent is not None
    assert result.outgoing_intent.contingent_recommendations == ()


def test_strategy_fusion_requires_every_intended_common_world():
    _, _, _, _, baseline, batch = _fixture()
    intent = baseline.outgoing_intent
    assert intent is not None
    candidate = baseline.selected_candidate
    required = frozenset(world.world_id for world in batch.worlds)
    records = tuple(
        ContinuationRecord(
            world_id=world.world_id,
            root_candidate_id=candidate.candidate_id,
            depth=1,
            actor=PlayerIndex.PLAYER_0,
            candidate=candidate,
        )
        for world in batch.worlds
    )

    incomplete = SearchEngine._strategy_safe_intent(
        intent,
        chosen_candidate_id=candidate.candidate_id,
        records=records,
        required_world_ids=required,
        valid_world_ids=frozenset(tuple(required)[:-1]),
    )
    assert incomplete is not None
    assert incomplete.contingent_recommendations == ()

    complete = SearchEngine._strategy_safe_intent(
        intent,
        chosen_candidate_id=candidate.candidate_id,
        records=records,
        required_world_ids=required,
        valid_world_ids=required,
    )
    assert complete is not None
    assert len(complete.contingent_recommendations) == 1
    assert complete.contingent_recommendations[0].branch_consensus


def test_root_continuations_are_world_blind_and_chain_public_knowledge():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = TwoContinuationArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )
    calls: list[dict] = []
    actual = run_heuristic_baseline

    def recording_baseline(*args, **kwargs):
        calls.append(dict(kwargs))
        return actual(*args, **kwargs)

    with patch(
        "pokemon_tcg_ai.search.engine.run_heuristic_baseline",
        side_effect=recording_baseline,
    ):
        engine.search(parsed, baseline=baseline, worlds=batch)

    assert calls
    assert all(
        call["opponent_deck_profile"] is None
        for call in calls
    )
    assert all(
        call["actor_deck_profile"] is profile
        for call in calls
    )
    event_counts = [
        len(call["public_knowledge"].processed_event_fingerprints)
        for call in calls
    ]
    assert max(event_counts) > min(event_counts)
    assert any(
        any(
            location.reference.serial == 801
            for location in call["public_knowledge"].known_card_locations
        )
        for call in calls
    )


def test_continuation_knowledge_is_isolated_by_observer():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = PerspectiveContinuationArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )
    calls: list[tuple[PlayerIndex, object, object, dict]] = []
    actual = run_heuristic_baseline

    def recording_baseline(*args, **kwargs):
        result = actual(*args, **kwargs)
        actor = args[0].snapshot.decision_player_index
        calls.append(
            (
                actor,
                kwargs["public_knowledge"],
                result.strategic_state.public_knowledge,
                dict(kwargs),
            )
        )
        return result

    with patch(
        "pokemon_tcg_ai.search.engine.run_heuristic_baseline",
        side_effect=recording_baseline,
    ):
        engine.search(parsed, baseline=baseline, worlds=batch)

    root_identity = (
        baseline.strategic_state.public_knowledge.match_identity
    )
    root_inputs = [
        knowledge
        for actor, knowledge, _, _ in calls
        if actor == PlayerIndex.PLAYER_0
    ]
    opponent_calls = [
        (before, after, kwargs)
        for actor, before, after, kwargs in calls
        if actor == PlayerIndex.PLAYER_1
    ]
    assert root_inputs
    assert opponent_calls
    assert all(
        knowledge.match_identity == root_identity
        for knowledge in root_inputs
    )
    assert all(
        (PlayerIndex.PLAYER_1, 300)
        not in knowledge.visible_copy_counts
        and all(
            not (
                location.owner == PlayerIndex.PLAYER_1
                and location.reference.serial == 901
            )
            for location in knowledge.known_card_locations
        )
        for knowledge in root_inputs
    )
    assert all(
        before.match_identity != root_identity
        for before, _, _ in opponent_calls
    )
    assert any(
        after.visible_copy_counts.get(
            (PlayerIndex.PLAYER_1, 300)
        )
        == 1
        and any(
            location.owner == PlayerIndex.PLAYER_1
            and location.reference.serial == 901
            for location in after.known_card_locations
        )
        for _, after, _ in opponent_calls
    )
    assert all(
        kwargs["root_player"] == PlayerIndex.PLAYER_1
        and kwargs["controlled_deck_profile"] is profile
        and kwargs["actor_deck_profile"] is profile
        and kwargs["opponent_deck_profile"] is None
        and kwargs["belief_summary"] is None
        for _, _, kwargs in opponent_calls
    )


class SelectionRejectingArena(FakeArena):
    """Reject one root candidate with wrapper-local validation only."""

    def step(self, parent, selected_indices):
        if tuple(selected_indices) == (2,):
            raise NativeSearchError(
                NativeSearchErrorCategory.INVALID_SELECTION,
                "injected local validation failure",
                operation="step",
            )
        return super().step(parent, selected_indices)


class WorldShapeRejectingArena(FakeArena):
    """Reject one sampled world before any native call."""

    def begin(self, parsed, world, *, manual_coin=False):
        if world.world_id == "world-1":
            raise NativeSearchError(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                "injected malformed sampled world",
                operation="begin",
            )
        return super().begin(parsed, world, manual_coin=manual_coin)


def test_mid_batch_timeout_keeps_override_from_completed_rounds():
    """A timeout excludes only its incomplete round; the override stands."""
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(native_steps=14),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    complete_rounds = [round_ for round_ in result.rounds if round_.complete]
    assert len(complete_rounds) == 3
    assert any(not round_.complete for round_ in result.rounds)
    assert result.override_decision is not None
    assert result.override_decision.status.value == "override"
    assert result.selected_indices == (1,)
    assert result.selected_indices != baseline.selected_indices
    assert result.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_local_invalid_selection_is_a_candidate_fault_not_systemic():
    """A wrapper-local selection rejection excludes one candidate only."""
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = SelectionRejectingArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert all(round_.complete for round_ in result.rounds)
    assert len(result.rounds) == 4
    rejected = [
        item
        for round_ in result.rounds
        for item in round_.results
        if item.failure_code == "candidate_native_failure:invalid_selection"
    ]
    assert len(rejected) == 4
    assert result.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    assert result.selected_indices == (1,)
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_malformed_world_is_excluded_and_remaining_worlds_run():
    """One malformed sampled world never aborts the whole search."""
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = WorldShapeRejectingArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert len(result.rounds) == 4
    excluded = [round_ for round_ in result.rounds if not round_.complete]
    assert len(excluded) == 1
    assert excluded[0].world_id == "world-1"
    assert excluded[0].diagnostics == (
        "world_excluded:world_shape_mismatch",
    )
    assert result.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    assert result.selected_indices == (1,)
    assert any(
        failure.category == "world_shape_mismatch"
        for failure in result.trace.native_failures
    )
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_manual_coin_is_rejected_until_chance_branching_exists():
    import pytest

    with pytest.raises(ValueError, match="manual_coin"):
        SearchEngineConfig(manual_coin=True)


def test_oracle_forced_choice_is_traced_as_oracle_forced():
    from pokemon_tcg_ai.heuristics.evaluator import HardClassification

    definitions, links, parsed, profile, baseline, batch = _fixture()
    selected_id = baseline.selected_candidate.candidate_id
    forced_baseline = replace(
        baseline,
        assessments=tuple(
            replace(item, hard_classification=HardClassification.FORCED)
            if item.candidate.candidate_id == selected_id
            else item
            for item in baseline.assessments
        ),
    )
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=forced_baseline, worlds=batch)

    assert result.selected_candidate == forced_baseline.selected_candidate
    assert "heuristic_or_intent_forced" in result.gate.reason_codes
    assert result.trace.outcome == SearchOutcome.ORACLE_FORCED


def test_prompt_cap_is_a_candidate_fault_not_a_valid_leaf():
    """Depth exhaustion is candidate-scoped: recorded, excluded, no abort.

    Every candidate loops past the cap here, so every result is an invalid
    excluded failure — but the rounds still complete, the remaining worlds
    still run, and the search ends inconclusive with the baseline retained
    rather than being reported as a global timeout.
    """
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = LoopingArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(prompt_depth=2),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.selected_candidate == baseline.selected_candidate
    assert result.trace.outcome == SearchOutcome.HEURISTIC_RETAINED
    assert result.rounds
    assert all(round_.complete for round_ in result.rounds)
    assert all(
        not result.is_valid
        and result.failure_code == "candidate_prompt_depth_exhausted"
        for round_ in result.rounds
        for result in round_.results
    )
    assert len(result.rounds) == len(batch.worlds)
