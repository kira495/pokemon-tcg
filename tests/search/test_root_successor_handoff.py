from __future__ import annotations

import hashlib
from dataclasses import replace
from unittest.mock import patch

from pokemon_tcg_ai.effects.ir import canonical_json
from pokemon_tcg_ai.heuristics.redaction import (
    RootSuccessorProjectionError,
    project_successor_for_root,
)
from pokemon_tcg_ai.heuristics.knowledge import PublicKnowledgeState
from pokemon_tcg_ai.events import AttackEvent, AttachEvent
from pokemon_tcg_ai.heuristics.evaluator import evaluate_leaf
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.models import PlayerIndex, Zone
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.search.aggregate import ChanceStatus, OverrideStatus
from pokemon_tcg_ai.search.boundaries import BoundaryTracker, SearchHorizon
from pokemon_tcg_ai.search.engine import (
    SearchEngine,
    SearchMode,
    _ChanceEventLedger,
    _PublicEventKeyCache,
    _RootKnowledgeEventLedger,
    _RootSafeLineEventLedger,
    _typed_public_event_key,
)

from tests.heuristics import test_planners as fixtures
from tests.search.test_engine import (
    ActorOnlyBoundaryArena,
    FakeArena,
    _config,
    _fixture,
)


_MAIN_OPTIONS = [
    {"type": 13, "attackId": 1000},
    {"type": 14},
]


def _actor_view(
    links,
    *,
    turn: int = 1,
    logs: list[dict] | None = None,
    result: int = -1,
):
    raw = fixtures._raw_main(_MAIN_OPTIONS)
    raw["current"]["turn"] = turn
    raw["current"]["yourIndex"] = 1
    raw["current"]["result"] = result
    raw["current"]["players"][0]["hand"] = None
    raw["current"]["players"][0]["handCount"] = 1
    raw["current"]["players"][1]["hand"] = [
        fixtures._card(300, 901, player=1)
    ]
    raw["current"]["players"][1]["handCount"] = 1
    raw["logs"] = list(logs or ())
    if result != -1:
        raw.pop("select", None)
    return parse_observation(raw, definition_index=links)


class ActorOnlyPublicBoundaryArena(FakeArena):
    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        if parent.parent_search_id is not None:
            raise AssertionError("actor-only tactical boundary must end rollout")
        actor = _actor_view(
            self.links,
            logs=[
                {
                    "type": 15,
                    "playerIndex": 0,
                    "cardId": 100,
                    "serial": 1,
                    "attackId": 1000,
                }
            ],
        )
        return self._node(
            actor,
            parent.world_id,
            parent=parent,
            selection=selected,
        )


class PrivateWorldActorBoundaryArena(FakeArena):
    """Vary only opponent-private fields by sampled world identity."""

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        world_index = int(parent.world_id.rsplit("-", 1)[1])
        raw = fixtures._raw_main(_MAIN_OPTIONS)
        raw["current"]["yourIndex"] = 1
        raw["current"]["players"][0]["hand"] = None
        raw["current"]["players"][0]["handCount"] = 1
        raw["current"]["players"][1]["hand"] = [
            fixtures._card(300, 910 + world_index, player=1)
        ]
        raw["current"]["players"][1]["handCount"] = 1
        raw["current"]["players"][1]["deck"] = [
            fixtures._card(300, 920 + world_index, player=1)
        ]
        raw["current"]["players"][1]["deckCount"] = 30
        raw["current"]["players"][1]["prize"][0] = fixtures._card(
            300,
            930 + world_index,
            player=1,
        )
        raw["logs"] = [
            {
                "type": 15,
                "playerIndex": 0,
                "cardId": 100,
                "serial": 1,
                "attackId": 1000,
            }
        ]
        actor = parse_observation(raw, definition_index=self.links)
        return self._node(
            actor,
            parent.world_id,
            parent=parent,
            selection=selected,
        )


class OwnTurnBoundaryArena(FakeArena):
    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        if parent.parent_search_id is not None:
            raise AssertionError("own-turn boundary must end rollout")
        actor = _actor_view(
            self.links,
            turn=2,
            logs=[{"type": 3, "playerIndex": 0}],
        )
        return self._node(
            actor,
            parent.world_id,
            parent=parent,
            selection=selected,
        )


class ChanceReplayArena(FakeArena):
    """Show one coin first to the actor, then replay it to the root."""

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
        if depth == 1:
            parsed = _actor_view(
                self.links,
                turn=2,
                logs=[
                    {
                        "type": 22,
                        "playerIndex": 1,
                        "head": True,
                        "viewEncoding": "actor-private-wire",
                    }
                ],
            )
        else:
            raw = fixtures._raw_main(_MAIN_OPTIONS)
            raw["current"]["turn"] = 3
            raw["logs"] = [
                {
                    "type": 22,
                    "playerIndex": 1,
                    "head": True,
                    "viewEncoding": "root-public-wire",
                }
            ]
            parsed = parse_observation(raw, definition_index=self.links)
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.depth_by_node[node.search_id] = depth
        return node


class DrawReplayArena(FakeArena):
    """Show one native draw to its actor, then its redacted root replay."""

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
        if depth == 1:
            parsed = _actor_view(
                self.links,
                turn=2,
                logs=[
                    {
                        "type": 4,
                        "playerIndex": 1,
                        "cardId": 300,
                        "serial": 901,
                    }
                ],
            )
        else:
            raw = fixtures._raw_main(_MAIN_OPTIONS)
            raw["current"]["turn"] = 3
            raw["logs"] = [{"type": 5, "playerIndex": 1}]
            parsed = parse_observation(raw, definition_index=self.links)
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.depth_by_node[node.search_id] = depth
        return node


class CumulativeRootReplayArena(FakeArena):
    """Emit one root event, then one actor event replayed to the root."""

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
        if depth == 1:
            raw = fixtures._raw_main(_MAIN_OPTIONS)
            raw["logs"] = [
                {
                    "type": 11,
                    "playerIndex": 0,
                    "cardId": 300,
                    "serial": 777,
                    "cardIdTarget": 100,
                    "serialTarget": 1,
                    "wire": "root-first",
                }
            ]
            parsed = parse_observation(raw, definition_index=self.links)
        elif depth == 2:
            parsed = _actor_view(
                self.links,
                turn=2,
                logs=[
                    {
                        "type": 15,
                        "playerIndex": 0,
                        "cardId": 100,
                        "serial": 1,
                        "attackId": 1000,
                        "wire": "actor-private-wire",
                    }
                ],
            )
        else:
            raw = fixtures._raw_main(_MAIN_OPTIONS)
            raw["current"]["turn"] = 3
            raw["logs"] = [
                {
                    "type": 15,
                    "playerIndex": 0,
                    "cardId": 100,
                    "serial": 1,
                    "attackId": 1000,
                    "wire": "root-public-wire",
                }
            ]
            parsed = parse_observation(raw, definition_index=self.links)
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.depth_by_node[node.search_id] = depth
        return node

class ActorOnlyTerminalArena(FakeArena):
    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        terminal = _actor_view(self.links, result=0)
        return self._node(
            terminal,
            parent.world_id,
            parent=parent,
            selection=selected,
        )


class UpdatedRootThenActorBoundaryArena(FakeArena):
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
        if depth == 1:
            raw = fixtures._raw_main(_MAIN_OPTIONS)
            raw["current"]["players"][0]["hand"] = [
                fixtures._card(300, 777)
            ]
            parsed = parse_observation(raw, definition_index=self.links)
        else:
            parsed = _actor_view(
                self.links,
                logs=[
                    {
                        "type": 15,
                        "playerIndex": 0,
                        "cardId": 100,
                        "serial": 1,
                        "attackId": 1000,
                    }
                ],
            )
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.depth_by_node[node.search_id] = depth
        return node


def _engine(definitions, profile, arena, *, config):
    return SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=config,
    )


def test_projection_failure_is_candidate_scoped_and_fails_closed():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = ActorOnlyPublicBoundaryArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE,
        ),
    )

    with patch(
        "pokemon_tcg_ai.search.engine.project_successor_for_root",
        side_effect=RootSuccessorProjectionError(
            "injected_projection_failure",
            "test projection is unavailable",
        ),
    ):
        result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.selected_candidate == baseline.selected_candidate
    assert {
        leaf.failure_code for leaf in result.trace.leaf_evaluations
    } == {"candidate_root_projection_unavailable"}
    assert {
        failure.category for failure in result.trace.native_failures
    } == {"candidate_root_projection_unavailable"}


def test_nonroot_boundary_counts_pending_chance_and_marks_it_uncontrolled():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = ActorOnlyBoundaryArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE,
        ),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    leaves = tuple(item for round_ in result.rounds for item in round_.results)
    assert leaves
    assert {leaf.random_event_count for leaf in leaves} == {1}
    assert {leaf.chance_status for leaf in leaves} == {
        ChanceStatus.UNCONTROLLED
    }
    assert all(not leaf.visible_tactical_proof for leaf in leaves)


def test_actor_first_root_replay_counts_same_typed_chance_once():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = ChanceReplayArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(native_steps=128),
            horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
            adaptive_horizon=False,
        ),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    leaves = tuple(item for round_ in result.rounds for item in round_.results)
    assert leaves
    assert {leaf.random_event_count for leaf in leaves} == {1}
    assert {leaf.chance_status for leaf in leaves} == {
        ChanceStatus.UNCONTROLLED
    }


def test_actor_draw_and_redacted_root_replay_count_once_and_block_override():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = DrawReplayArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(native_steps=128),
            horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
            adaptive_horizon=False,
        ),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    leaves = tuple(item for round_ in result.rounds for item in round_.results)
    assert leaves
    assert {leaf.random_event_count for leaf in leaves} == {1}
    assert {leaf.chance_status for leaf in leaves} == {
        ChanceStatus.UNCONTROLLED
    }
    assert all(not leaf.visible_tactical_proof for leaf in leaves)
    assert result.selected_candidate == baseline.selected_candidate
    assert result.override_decision is not None
    assert result.override_decision.status == OverrideStatus.RETAIN_BASELINE


def test_nonterminal_leaf_receives_cumulative_root_safe_line_events():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = CumulativeRootReplayArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(native_steps=256),
            horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
            adaptive_horizon=False,
        ),
    )
    captured: list[tuple[object, ...]] = []

    def recording_leaf(state, **kwargs):
        assert kwargs["baseline_state"] is baseline.strategic_state
        captured.append(tuple(state.observation.events))
        return evaluate_leaf(state, **kwargs)

    with patch(
        "pokemon_tcg_ai.search.engine.evaluate_leaf",
        side_effect=recording_leaf,
    ):
        result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert captured
    for events in captured:
        assert tuple(type(event) for event in events) == (
            AttachEvent,
            AttackEvent,
        )
        assert tuple(event.sequence_index for event in events) == (0, 1)
        assert "actor-private-wire" not in canonical_json(events)
    leaves = tuple(item for round_ in result.rounds for item in round_.results)
    assert leaves
    assert all(leaf.deterministic_milestones is not None for leaf in leaves)
    assert {
        leaf.deterministic_milestones.attacks_this_turn
        for leaf in leaves
        if leaf.deterministic_milestones is not None
    } == {1}


def test_candidate_event_key_cache_hashes_shared_identity_once():
    _, links, _, _, _, _ = _fixture()
    raw = fixtures._raw_main(_MAIN_OPTIONS)
    raw["logs"] = [
        {
            "type": 22,
            "playerIndex": 1,
            "head": True,
            "wire": "same-public-event",
        }
    ]
    parsed = parse_observation(raw, definition_index=links)
    event = parsed.events[0]
    cache = _PublicEventKeyCache()
    chance = _ChanceEventLedger(
        root_player=PlayerIndex.PLAYER_0,
        event_key_cache=cache,
    )
    knowledge = _RootKnowledgeEventLedger(
        root_player=PlayerIndex.PLAYER_0,
        event_key_cache=cache,
    )
    root_safe = _RootSafeLineEventLedger(
        root_player=PlayerIndex.PLAYER_0,
        event_key_cache=cache,
    )

    with patch(
        "pokemon_tcg_ai.search.engine._typed_public_event_key",
        wraps=_typed_public_event_key,
    ) as compute_key:
        chance.seed(parsed)
        knowledge.observe(parsed)
        root_safe.seed(parsed)

        assert compute_key.call_count == 1
        assert compute_key.call_args.args[0] is event

        replacement = replace(event)
        assert replacement is not event
        replacement_view = replace(parsed, events=(replacement,))
        chance.observe(replacement_view)
        knowledge.observe(replacement_view)
        root_safe.observe_root(replacement_view)

        assert compute_key.call_count == 2
        assert compute_key.call_args.args[0] is replacement

    original_entry = cache.entries[id(event)]
    replacement_entry = cache.entries[id(replacement)]
    assert original_entry[0] is event
    assert replacement_entry[0] is replacement
    assert original_entry[1] == replacement_entry[1]


def test_root_safe_snapshot_preserves_inserted_event_objects_and_indices():
    _, links, _, _, _, _ = _fixture()
    first_raw = fixtures._raw_main(_MAIN_OPTIONS)
    first_raw["logs"] = [
        {"type": 0, "playerIndex": 0},
        {
            "type": 22,
            "playerIndex": 1,
            "head": True,
        },
    ]
    first_view = parse_observation(first_raw, definition_index=links)
    next_raw = fixtures._raw_main(_MAIN_OPTIONS)
    next_raw["logs"] = [
        {"type": 0, "playerIndex": 1},
    ]
    next_view = parse_observation(next_raw, definition_index=links)
    ledger = _RootSafeLineEventLedger(
        root_player=PlayerIndex.PLAYER_0
    )

    ledger.append_projection(first_view.events)
    inserted = tuple(ledger.events)
    first_snapshot = ledger.snapshot()
    repeated_snapshot = ledger.snapshot()

    assert tuple(event.sequence_index for event in first_snapshot) == (0, 1)
    assert all(
        snapshotted is stored
        for snapshotted, stored in zip(
            first_snapshot,
            inserted,
            strict=True,
        )
    )
    assert all(
        first is repeated
        for first, repeated in zip(
            first_snapshot,
            repeated_snapshot,
            strict=True,
        )
    )

    ledger.append_projection(next_view.events)
    extended_snapshot = ledger.snapshot()

    assert tuple(event.sequence_index for event in extended_snapshot) == (
        0,
        1,
        2,
    )
    assert all(
        before is after
        for before, after in zip(
            first_snapshot,
            extended_snapshot[:2],
            strict=True,
        )
    )


def test_prebranch_root_chance_replay_clears_at_next_root_view():
    _, links, _, _, _, _ = _fixture()
    root_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_raw["logs"] = [
        {"type": 22, "playerIndex": 1, "head": True, "wire": "root"}
    ]
    root = parse_observation(root_raw, definition_index=links)
    actor = _actor_view(
        links,
        logs=[
            {
                "type": 22,
                "playerIndex": 1,
                "head": True,
                "wire": "actor-replay",
            }
        ],
    )
    ledger = _ChanceEventLedger(root_player=PlayerIndex.PLAYER_0)
    ledger.seed(root)
    ledger.observe(actor)
    # The actor-local ordinal cannot distinguish an old replay from a new,
    # identical event, so an actor-only boundary must fail closed.
    assert ledger.count_at_boundary(PlayerIndex.PLAYER_1) == 1

    root_without_new_events_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_without_new_events_raw["logs"] = []
    root_without_new_events = parse_observation(
        root_without_new_events_raw,
        definition_index=links,
    )
    ledger.observe(root_without_new_events)

    assert ledger.count_at_boundary(PlayerIndex.PLAYER_0) == 0


def test_prebranch_root_draw_replay_clears_at_next_root_view():
    _, links, _, _, _, _ = _fixture()
    root_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_raw["logs"] = [
        {
            "type": 4,
            "playerIndex": 0,
            "cardId": 300,
            "serial": 777,
        }
    ]
    root = parse_observation(root_raw, definition_index=links)
    actor = _actor_view(
        links,
        logs=[{"type": 5, "playerIndex": 0}],
    )
    ledger = _ChanceEventLedger(root_player=PlayerIndex.PLAYER_0)
    ledger.seed(root)
    ledger.observe(actor)
    assert ledger.count_at_boundary(PlayerIndex.PLAYER_1) == 1

    root_without_new_events_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_without_new_events_raw["logs"] = []
    root_without_new_events = parse_observation(
        root_without_new_events_raw,
        definition_index=links,
    )
    ledger.observe(root_without_new_events)

    assert ledger.count_at_boundary(PlayerIndex.PLAYER_0) == 0


def test_new_actor_draw_colliding_with_seeded_draw_fails_closed():
    _, links, _, _, _, _ = _fixture()
    root_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_raw["logs"] = [
        {
            "type": 4,
            "playerIndex": 0,
            "cardId": 300,
            "serial": 777,
        }
    ]
    root = parse_observation(root_raw, definition_index=links)
    new_actor_draw = _actor_view(
        links,
        logs=[{"type": 5, "playerIndex": 0}],
    )
    ledger = _ChanceEventLedger(root_player=PlayerIndex.PLAYER_0)
    ledger.seed(root)

    # CABT supplies observer-local cursors, not a global event identity.  The
    # same public key and ordinal therefore cannot safely be dismissed as the
    # seeded event at an actor-only boundary.
    ledger.observe(new_actor_draw)

    assert ledger.count_at_boundary(PlayerIndex.PLAYER_1) == 1


def test_new_root_visible_draw_is_counted():
    _, links, _, _, _, _ = _fixture()
    root_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_raw["logs"] = [
        {
            "type": 4,
            "playerIndex": 0,
            "cardId": 300,
            "serial": 778,
        }
    ]
    root = parse_observation(root_raw, definition_index=links)
    ledger = _ChanceEventLedger(root_player=PlayerIndex.PLAYER_0)
    ledger.observe(root)

    assert ledger.count_at_boundary(PlayerIndex.PLAYER_0) == 1


def test_actor_visible_draw_and_root_redacted_replay_are_counted_once():
    _, links, _, _, _, _ = _fixture()
    actor = _actor_view(
        links,
        logs=[
            {
                "type": 4,
                "playerIndex": 1,
                "cardId": 300,
                "serial": 901,
            }
        ],
    )
    root_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_raw["logs"] = [{"type": 5, "playerIndex": 1}]
    root = parse_observation(root_raw, definition_index=links)
    ledger = _ChanceEventLedger(root_player=PlayerIndex.PLAYER_0)
    ledger.observe(actor)
    assert ledger.count_at_boundary(PlayerIndex.PLAYER_1) == 1

    ledger.observe(root)

    assert ledger.count_at_boundary(PlayerIndex.PLAYER_0) == 1


def test_own_turn_horizon_reaches_actor_only_boundary_via_projection():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = OwnTurnBoundaryArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_OWN_TURN,
        ),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.route.effective_horizon == SearchHorizon.COMPLETE_OWN_TURN
    assert result.route.mode == SearchMode.SAME_PLAYER_CHAIN
    assert all(
        leaf.failure_code is None for leaf in result.trace.leaf_evaluations
    )


def test_nonadaptive_own_turn_mode_still_requires_a_root_turn():
    definitions, links, _, profile, baseline, batch = _fixture()
    observation = baseline.strategic_state.observation
    assert observation.snapshot is not None
    off_turn = replace(
        observation,
        snapshot=replace(
            observation.snapshot,
            turn=2,
            turn_player_index=PlayerIndex.PLAYER_1,
            decision_player_index=PlayerIndex.PLAYER_0,
        ),
    )
    off_turn_baseline = replace(
        baseline,
        strategic_state=replace(
            baseline.strategic_state,
            observation=off_turn,
        ),
    )
    engine = _engine(
        definitions,
        profile,
        FakeArena(links),
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_OWN_TURN,
            adaptive_horizon=False,
        ),
    )

    route = engine.route(off_turn_baseline, batch)

    assert route.effective_horizon == SearchHorizon.COMPLETE_CURRENT_EFFECT
    assert route.mode == SearchMode.CURRENT_EFFECT
    assert route.reason_codes == (
        "own_turn_requires_root_main_turn",
        "own_turn_downgraded_to_current_effect",
    )


def test_forced_opponent_actor_during_root_turn_is_not_own_turn_boundary():
    _, links, parsed, _, _, _ = _fixture()
    tracker = BoundaryTracker(
        root=parsed,
        root_player=PlayerIndex.PLAYER_0,
        horizon=SearchHorizon.COMPLETE_OWN_TURN,
    )
    forced_actor = _actor_view(links, turn=1)

    boundary = tracker.observe(forced_actor)

    assert not boundary.reached


def test_projected_nonterminal_attack_can_issue_visible_tactical_proof():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = ActorOnlyPublicBoundaryArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE,
        ),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    attack_id = next(
        candidate.candidate_id
        for candidate in baseline.retained_candidates
        if "option:attack" in candidate.role_tags
    )
    attack_leaves = tuple(
        leaf
        for round_ in result.rounds
        for leaf in round_.results
        if leaf.candidate_id == attack_id
    )
    assert attack_leaves
    assert all(leaf.visible_tactical_proof for leaf in attack_leaves)


def test_projected_leaf_is_invariant_to_sampled_profile_and_actor_privates():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    varied_batch = replace(
        batch,
        worlds=tuple(
            replace(
                world,
                opponent_deck_profile=replace(
                    profile,
                    profile_fingerprint=f"sampled-profile-{index}",
                ),
                opponent_deck_fingerprint=f"sampled-list-{index}",
            )
            for index, world in enumerate(batch.worlds)
        ),
    )
    arena = PrivateWorldActorBoundaryArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE,
        ),
    )
    actual_build_state = build_strategic_state
    signatures: dict[str, list[tuple[object, ...]]] = {}

    def recording_build_state(parsed_view, **kwargs):
        assert kwargs["actor_deck_profile"] is None
        assert kwargs["opponent_deck_profile"] is None
        return actual_build_state(parsed_view, **kwargs)

    def recording_leaf(state, **kwargs):
        leaf = evaluate_leaf(state, **kwargs)
        marker = state.observation.raw["root_successor_projection"]
        candidate_id = str(marker["candidate_id"])
        signatures.setdefault(candidate_id, []).append(
            (
                state.fingerprint,
                canonical_json(state.observation.events),
                tuple(leaf.feature_values.items()),
                tuple(leaf.feature_mask.items()),
                tuple(leaf.feature_confidence.items()),
                leaf.utility,
                leaf.overall_confidence,
                leaf.deterministic_milestones,
            )
        )
        return leaf

    with (
        patch(
            "pokemon_tcg_ai.search.engine.build_strategic_state",
            side_effect=recording_build_state,
        ),
        patch(
            "pokemon_tcg_ai.search.engine.evaluate_leaf",
            side_effect=recording_leaf,
        ),
    ):
        result = engine.search(
            parsed,
            baseline=baseline,
            worlds=varied_batch,
        )

    assert signatures
    assert all(len(items) == len(batch.worlds) for items in signatures.values())
    assert all(len(set(items)) == 1 for items in signatures.values())
    expected_event_fingerprints = {
        hashlib.sha256(items[0][1].encode("utf-8")).hexdigest()
        for items in signatures.values()
    }
    assert {
        leaf.milestone_event_fingerprint
        for leaf in result.trace.leaf_evaluations
        if leaf.deterministic_milestones is not None
    } == expected_event_fingerprints
    assert all(
        leaf.failure_code is None for leaf in result.trace.leaf_evaluations
    )


def test_actor_view_terminal_stays_direct_and_skips_projection_and_state():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = ActorOnlyTerminalArena(links)
    engine = _engine(definitions, profile, arena, config=_config())

    with (
        patch(
            "pokemon_tcg_ai.search.engine.project_successor_for_root",
            side_effect=AssertionError("terminal must not project"),
        ),
        patch(
            "pokemon_tcg_ai.search.engine.build_strategic_state",
            side_effect=AssertionError(
                "actor-private terminal must not build root knowledge"
            ),
        ),
    ):
        result = engine.search(parsed, baseline=baseline, worlds=batch)

    leaves = result.trace.leaf_evaluations
    assert leaves
    assert {leaf.terminal_result for leaf in leaves} == {"win"}
    assert {leaf.utility for leaf in leaves} == {1.0}
    assert all(leaf.failure_code is None for leaf in leaves)
    assert all(leaf.deterministic_milestones is None for leaf in leaves)
    assert all(not leaf.milestone_certificate for leaf in leaves)


def test_projection_uses_latest_trusted_root_descendant():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = UpdatedRootThenActorBoundaryArena(links)
    engine = _engine(
        definitions,
        profile,
        arena,
        config=replace(
            _config(native_steps=128),
            horizon=SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE,
        ),
    )
    trusted_serials: list[tuple[int | None, ...]] = []

    def recording_projection(trusted_root_view, actor_successor, **kwargs):
        snapshot = trusted_root_view.snapshot
        assert snapshot is not None
        hand = snapshot.player(PlayerIndex.PLAYER_0).hand or ()
        trusted_serials.append(tuple(card.serial for card in hand))
        return project_successor_for_root(
            trusted_root_view,
            actor_successor,
            **kwargs,
        )

    with patch(
        "pokemon_tcg_ai.search.engine.project_successor_for_root",
        side_effect=recording_projection,
    ):
        result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert trusted_serials
    assert set(trusted_serials) == {(777,)}
    assert all(
        leaf.failure_code is None for leaf in result.trace.leaf_evaluations
    )


def test_root_knowledge_filters_old_shuffle_and_redacted_move_replays():
    _, links, _, _, _, _ = _fixture()
    root_a_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_a_raw["logs"] = [
        {
            "type": 0,
            "playerIndex": 0,
            "rootWireOnly": "shuffle-a",
        }
    ]
    root_a = parse_observation(root_a_raw, definition_index=links)
    root_b_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_b_raw["current"]["players"][0]["deck"] = [
        fixtures._card(300, 990)
    ]
    root_b_raw["logs"] = [
        {
            "type": 7,
            "playerIndex": 1,
            "fromArea": 1,
            "toArea": 2,
            "rootWireOnly": "move-b",
        }
    ]
    root_b = parse_observation(root_b_raw, definition_index=links)
    actor = _actor_view(
        links,
        logs=[
            {
                "type": 0,
                "playerIndex": 0,
                "actorWireOnly": "same-shuffle-a",
            },
            {
                "type": 6,
                "playerIndex": 1,
                "cardId": 300,
                "serial": 910,
                "fromArea": 1,
                "toArea": 2,
                "actorWireOnly": "same-move-b",
            },
            {
                "type": 6,
                "playerIndex": 1,
                "cardId": 300,
                "serial": 911,
                "fromArea": 1,
                "toArea": 2,
                "actorWireOnly": "new-move-c",
            },
        ],
    )
    ledger = _RootKnowledgeEventLedger(
        root_player=PlayerIndex.PLAYER_0
    )
    ledger.observe(root_a)
    ledger.observe(root_b)
    ledger.observe(actor)
    genuinely_new = ledger.filter_nonroot_events(actor.events)
    projected = project_successor_for_root(
        root_b,
        replace(actor, events=genuinely_new),
        root_player=PlayerIndex.PLAYER_0,
        root_observation_fingerprint="latest-root-b",
        candidate_id="candidate-a",
        boundary="own_turn_complete",
        depth=3,
    )

    assert len(projected.events) == 1
    assert projected.events[0].sequence_index == 0
    knowledge = PublicKnowledgeState.empty("replay-test")
    knowledge = knowledge.update(root_a).update(root_b).update(projected)
    assert knowledge.shuffle_epochs == (1, 0)
    assert knowledge.redacted_zone_movements[
        (PlayerIndex.PLAYER_1, Zone.DECK, Zone.HAND)
    ] == 2


def test_projection_is_invariant_to_distinct_root_replay_prefix():
    _, links, _, _, _, _ = _fixture()
    root_a_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_a_raw["logs"] = [{"type": 0, "playerIndex": 0}]
    root_a = parse_observation(root_a_raw, definition_index=links)
    root_b_raw = fixtures._raw_main(_MAIN_OPTIONS)
    root_b_raw["current"]["players"][0]["deck"] = [
        fixtures._card(300, 990)
    ]
    root_b_raw["logs"] = [{"type": 0, "playerIndex": 1}]
    root_b = parse_observation(root_b_raw, definition_index=links)
    replay_and_new = _actor_view(
        links,
        logs=[
            {"type": 0, "playerIndex": 0, "wire": "actor-a"},
            {"type": 0, "playerIndex": 1, "wire": "actor-b"},
            {
                "type": 22,
                "playerIndex": 1,
                "head": True,
                "wire": "new-c",
            },
        ],
    )
    new_only = _actor_view(
        links,
        logs=[
            {
                "type": 22,
                "playerIndex": 1,
                "head": True,
                "wire": "new-c",
            }
        ],
    )

    def projected(actor_view):
        ledger = _RootKnowledgeEventLedger(
            root_player=PlayerIndex.PLAYER_0
        )
        ledger.observe(root_a)
        ledger.observe(root_b)
        ledger.observe(actor_view)
        new_events = ledger.filter_nonroot_events(actor_view.events)
        return project_successor_for_root(
            root_b,
            replace(actor_view, events=new_events),
            root_player=PlayerIndex.PLAYER_0,
            root_observation_fingerprint="latest-root-b",
            candidate_id="candidate-a",
            boundary="own_turn_complete",
            depth=3,
        )

    with_replay = projected(replay_and_new)
    without_replay = projected(new_only)

    assert with_replay == without_replay
    assert with_replay.snapshot is not None
    deck = with_replay.snapshot.player(PlayerIndex.PLAYER_0).deck
    assert deck is not None
    assert tuple(card.serial for card in deck) == (990,)
