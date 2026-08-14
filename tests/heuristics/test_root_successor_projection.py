"""Root-safe projection of CABT successors observed by the other actor."""

from __future__ import annotations

from copy import deepcopy
from dataclasses import replace

import pytest

from pokemon_tcg_ai.cabt_protocol import AreaType, LogType
from pokemon_tcg_ai.events import (
    DrawEvent,
    HpChangeEvent,
    MoveCardEvent,
    ShuffleEvent,
    UnknownEvent,
)
from pokemon_tcg_ai.heuristics.redaction import (
    ROOT_SUCCESSOR_PROJECTION_VERSION,
    RootSuccessorProjectionError,
    project_successor_for_root,
)
from pokemon_tcg_ai.heuristics.knowledge import PublicKnowledgeState
from pokemon_tcg_ai.models import CardReference, PlayerIndex, Zone
from pokemon_tcg_ai.observation import ParsedObservation, parse_observation
from pokemon_tcg_ai.search.native import (
    NativeSearchArena,
    NativeSearchError,
    NativeSearchErrorCategory,
)
from pokemon_tcg_ai.search.worlds import DeterminizedWorld


def _card(card_id: int, serial: int, player: int, **extra: object) -> dict:
    return {
        "id": card_id,
        "serial": serial,
        "playerIndex": player,
        **extra,
    }


def _pokemon(
    card_id: int,
    serial: int,
    player: int,
    *,
    hp: int,
    energies: list[int] | None = None,
    energy_cards: list[dict | None] | None = None,
    **extra: object,
) -> dict:
    return {
        **_card(card_id, serial, player),
        "hp": hp,
        "maxHp": 100,
        "appearThisTurn": False,
        "energies": energies or [],
        "energyCards": energy_cards or [],
        "tools": [],
        "preEvolution": [],
        **extra,
    }


def _player(
    *,
    active: list[dict | None],
    bench: list[dict | None] | None = None,
    hand: list[dict | None] | None,
    hand_count: int,
    deck: list[dict | None] | None,
    deck_count: int,
    prize: list[dict | None],
    discard: list[dict | None] | None = None,
    **extra: object,
) -> dict:
    return {
        "active": active,
        "bench": bench or [],
        "benchMax": 5,
        "hand": hand,
        "handCount": hand_count,
        "deck": deck,
        "deckCount": deck_count,
        "discard": discard or [],
        "prize": prize,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
        **extra,
    }


def _root_raw() -> dict:
    return {
        "logs": [],
        "search_begin_input": "trusted-root-token",
        "current": {
            "turn": 1,
            "turnActionCount": 1,
            "yourIndex": 0,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": -1,
            "stadium": [],
            "looking": None,
            "players": [
                _player(
                    active=[
                        _pokemon(
                            10,
                            100,
                            0,
                            hp=100,
                            energies=[2, 2],
                            energy_cards=[_card(20, 101, 0)],
                        )
                    ],
                    bench=[_pokemon(11, 102, 0, hp=100)],
                    hand=[_card(30, 103, 0), _card(31, 104, 0)],
                    hand_count=2,
                    deck=[_card(32, 105, 0), _card(33, 106, 0)],
                    deck_count=2,
                    prize=[_card(34, 107, 0)],
                ),
                _player(
                    active=[_pokemon(40, 200, 1, hp=100)],
                    hand=None,
                    hand_count=3,
                    deck=None,
                    deck_count=4,
                    prize=[None],
                ),
            ],
        },
    }


def _actor_raw(*, root_hp: int = 70, root_hand_count: int = 2) -> dict:
    return {
        "logs": [],
        "search_begin_input": "actor-private-token",
        "privateTopLevel": "must-not-survive",
        "current": {
            "turn": 2,
            "turnActionCount": 0,
            "yourIndex": 1,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": -1,
            "stadium": [_card(50, 300, 1, private="stadium-raw-extra")],
            "looking": [_card(43, 203, 1, private="looked-card")],
            "players": [
                _player(
                    active=[
                        _pokemon(
                            10,
                            100,
                            0,
                            hp=root_hp,
                            energies=[2, 2],
                            energy_cards=[
                                _card(20, 101, 0, private="energy-extra")
                            ],
                            private="pokemon-extra",
                        )
                    ],
                    bench=[_pokemon(11, 102, 0, hp=90)],
                    hand=None,
                    hand_count=root_hand_count,
                    deck=None,
                    deck_count=2,
                    prize=[None],
                    discard=[_card(51, 301, 0, private="discard-extra")],
                    private="root-player-wire-extra",
                ),
                _player(
                    active=[_pokemon(40, 200, 1, hp=80)],
                    hand=[
                        _card(41, 201, 1, private="opponent-hand-a"),
                        _card(42, 202, 1, private="opponent-hand-b"),
                    ],
                    hand_count=2,
                    deck=[_card(43, 203, 1), _card(44, 204, 1)],
                    deck_count=2,
                    prize=[_card(45, 205, 1)],
                    private="actor-player-wire-extra",
                ),
            ],
        },
    }


def _swap_seats(raw: dict) -> dict:
    swapped = deepcopy(raw)
    current = swapped["current"]
    current["players"] = list(reversed(current["players"]))
    current["yourIndex"] = 1 - current["yourIndex"]
    current["firstPlayer"] = 1 - current["firstPlayer"]

    def flip_player_indices(value: object) -> None:
        if isinstance(value, dict):
            if value.get("playerIndex") in (0, 1):
                value["playerIndex"] = 1 - value["playerIndex"]
            for item in value.values():
                flip_player_indices(item)
        elif isinstance(value, list):
            for item in value:
                flip_player_indices(item)

    flip_player_indices(swapped)
    return swapped


def _parsed_pair(
    *,
    root_player: PlayerIndex = PlayerIndex.PLAYER_0,
    **actor_kwargs: object,
) -> tuple[ParsedObservation, ParsedObservation]:
    root_raw = _root_raw()
    actor_raw = _actor_raw(**actor_kwargs)
    if root_player == PlayerIndex.PLAYER_1:
        root_raw = _swap_seats(root_raw)
        actor_raw = _swap_seats(actor_raw)
    return parse_observation(root_raw), parse_observation(actor_raw)


def _project(
    root: ParsedObservation,
    actor: ParsedObservation,
    *,
    candidate_id: str = "attack:0",
    boundary: object = "turn_handoff",
    depth: int = 1,
    root_player: PlayerIndex = PlayerIndex.PLAYER_0,
    root_observation_fingerprint: str = "trusted-root-fingerprint",
) -> ParsedObservation:
    return project_successor_for_root(
        root,
        actor,
        root_player=root_player,
        root_observation_fingerprint=root_observation_fingerprint,
        candidate_id=candidate_id,
        boundary=boundary,
        depth=depth,
    )


def test_projection_merges_only_stable_root_hidden_zones() -> None:
    root, actor = _parsed_pair()
    projected = _project(root, actor)

    assert projected.snapshot is not None
    root_before = root.snapshot.player(0)
    root_after = projected.snapshot.player(0)
    opponent = projected.snapshot.player(1)
    assert tuple(card.card_id for card in root_after.hand_cards) == (30, 31)
    assert tuple(card.card_id for card in root_after.deck if card) == (32, 33)
    assert tuple(card.card_id for card in root_after.prize_cards) == (34,)
    assert root_after.hand_count == 2
    assert root_after.deck_count == 2

    # Public successor facts win; the whole predecessor player was not copied.
    assert root_after.active is not None
    assert root_after.active.hp == 70
    assert root_after.visible_bench[0].hp == 90
    assert tuple(card.card_id for card in root_after.discard if card) == (51,)
    assert root_after is not root_before
    assert projected.snapshot.turn == 2
    assert projected.snapshot.stadium[0].card_id == 50
    assert projected.snapshot.view_player_index == PlayerIndex.PLAYER_0
    assert (
        projected.snapshot.decision_player_index
        == actor.snapshot.decision_player_index
    )

    # Opponent-private identities and all actor-origin raw surfaces are gone.
    assert opponent.hand is None
    assert opponent.deck is None
    assert opponent.prize == (None,)
    assert projected.snapshot.looking == (None,)
    projection_text = repr(projected)
    assert "must-not-survive" not in projection_text
    assert "wire-extra" not in projection_text
    assert "opponent-hand" not in projection_text
    assert "energy-extra" not in projection_text

    marker = projected.raw["root_successor_projection"]
    assert marker["version"] == ROOT_SUCCESSOR_PROJECTION_VERSION
    assert marker["candidate_id"] == "attack:0"
    assert marker["dropped_zones"] == ()


@pytest.mark.parametrize(
    "root_player",
    (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1),
)
def test_projection_privacy_and_stable_zones_are_seat_symmetric(
    root_player: PlayerIndex,
) -> None:
    root, actor = _parsed_pair(root_player=root_player)
    projected = _project(
        root,
        actor,
        root_player=root_player,
    )

    assert projected.snapshot is not None
    own = projected.snapshot.player(root_player)
    opponent = projected.snapshot.player(PlayerIndex(1 - int(root_player)))
    assert tuple(card.card_id for card in own.hand_cards) == (30, 31)
    assert tuple(card.card_id for card in own.deck if card) == (32, 33)
    assert tuple(card.card_id for card in own.prize_cards) == (34,)
    assert opponent.hand is None
    assert opponent.deck is None
    assert opponent.prize == (None,)
    assert projected.snapshot.view_player_index == root_player
    assert projected.raw["root_successor_projection"]["root_player"] == int(
        root_player
    )


def test_projection_preserves_physical_and_effective_energy_separately() -> None:
    root, actor = _parsed_pair()
    active = _project(root, actor).snapshot.player(0).active
    assert active is not None
    assert active.energy_count == 2
    assert active.energy_card_count == 1
    assert len(active.energy_units) == 2
    assert len(active.known_energy_cards) == 1


@pytest.mark.parametrize(
    ("events", "actor_kwargs", "public_serial", "lost", "kept"),
    [
        ((), {"root_hand_count": 1}, None, "hand", ("deck", "prize")),
        (
            (
                DrawEvent(
                    sequence_index=0,
                    log_type=LogType.DRAW,
                    raw={"private": "root draw"},
                    player_index=0,
                    card=CardReference(30, 103, 0),
                ),
            ),
            {},
            None,
            "hand_deck",
            ("prize",),
        ),
        (
            (
                ShuffleEvent(
                    sequence_index=0,
                    log_type=LogType.SHUFFLE,
                    raw={"shuffle": True},
                    player_index=0,
                ),
            ),
            {},
            None,
            "deck",
            ("hand", "prize"),
        ),
        (
            (
                MoveCardEvent(
                    sequence_index=0,
                    log_type=LogType.MOVE_CARD,
                    raw={"private": "same-count hidden move"},
                    player_index=1,
                    card=CardReference(41, 201, 1),
                    from_area=AreaType.HAND,
                    to_area=AreaType.DECK,
                ),
            ),
            {},
            None,
            "hand_deck",
            ("prize",),
        ),
        ((), {}, 103, "hand", ("deck", "prize")),
        (
            (
                UnknownEvent(
                    sequence_index=0,
                    log_type=999,
                    raw={"private": "unknown event payload"},
                    reason="future event",
                ),
            ),
            {},
            None,
            "hand_deck_prize",
            (),
        ),
    ],
)
def test_projection_invalidates_only_unstable_root_zones(
    events: tuple,
    actor_kwargs: dict[str, object],
    public_serial: int | None,
    lost: str,
    kept: tuple[str, ...],
) -> None:
    root, actor = _parsed_pair(**actor_kwargs)
    if events:
        actor = replace(actor, events=events)
    if public_serial is not None:
        assert actor.snapshot is not None
        player = actor.snapshot.player(0)
        exposed = replace(
            player.discard[0],
            card_id=30,
            serial=public_serial,
            player_index=PlayerIndex.PLAYER_0,
        )
        players = list(actor.snapshot.players)
        players[0] = replace(player, discard=(exposed,))
        actor = replace(
            actor,
            snapshot=replace(actor.snapshot, players=(players[0], players[1])),
        )

    projected = _project(root, actor)
    player = projected.snapshot.player(0)
    expected_dropped = {
        zone
        for zone in ("hand", "deck", "prize")
        if zone in lost
    }
    marker = projected.raw["root_successor_projection"]
    assert set(marker["dropped_zones"]) == expected_dropped
    projection_issues = tuple(
        issue
        for issue in projected.issues
        if issue.code == "root_hidden_zone_identity_dropped"
    )
    assert {issue.path[-1] for issue in projection_issues} == expected_dropped
    if "hand" in lost:
        assert player.hand is None
        assert player.hand_count == actor.snapshot.player(0).hand_count
    if "deck" in lost:
        assert player.deck is None
        assert player.deck_count == actor.snapshot.player(0).deck_count
    if "prize" in lost:
        assert player.prize == (None,)
    for zone in kept:
        if zone == "hand":
            assert tuple(card.card_id for card in player.hand_cards) == (30, 31)
        elif zone == "deck":
            assert tuple(card.card_id for card in player.deck if card) == (32, 33)
        else:
            assert tuple(card.card_id for card in player.prize_cards) == (34,)


def test_private_actor_mutations_do_not_change_projection_or_marker() -> None:
    root, actor_a = _parsed_pair()
    raw_b = _actor_raw()
    opponent = raw_b["current"]["players"][1]
    opponent["hand"] = [
        _card(999, 9991, 1, private="different-private-hand"),
        _card(998, 9992, 1),
    ]
    opponent["deck"] = [_card(997, 9993, 1), _card(996, 9994, 1)]
    opponent["prize"] = [_card(995, 9995, 1)]
    raw_b["current"]["looking"] = [_card(994, 9996, 1)]
    raw_b["search_begin_input"] = "different-private-token"
    raw_b["privateTopLevel"] = "different-extra"
    actor_b = parse_observation(raw_b)

    private_draw_a = DrawEvent(
        sequence_index=3,
        log_type=LogType.DRAW,
        raw={"secret": "actor-card-a"},
        player_index=1,
        card=CardReference(41, 201, 1),
    )
    private_draw_b = replace(
        private_draw_a,
        raw={"secret": "actor-card-b", "arbitrary": object().__class__.__name__},
        card=CardReference(999, 9991, 1),
    )
    actor_a = replace(actor_a, events=(private_draw_a,))
    actor_b = replace(actor_b, events=(private_draw_b,))

    projection_a = _project(root, actor_a)
    projection_b = _project(root, actor_b)
    assert projection_a == projection_b
    assert projection_a.raw == projection_b.raw


def test_arbitrary_raw_extras_on_public_event_do_not_perturb_projection() -> None:
    root, actor = _parsed_pair()
    event = HpChangeEvent(
        sequence_index=0,
        log_type=LogType.HP_CHANGE,
        raw={"wireExtra": "actor-private-a"},
        player_index=0,
        card=CardReference(10, 100, 0),
        value=-30,
        put_damage_counter=False,
    )
    projection_a = _project(root, replace(actor, events=(event,)))
    projection_b = _project(
        root,
        replace(
            actor,
            events=(
                replace(event, raw={"wireExtra": "actor-private-b"}),
            ),
        ),
    )

    assert projection_a == projection_b
    assert "actor-private" not in repr(projection_a.events)


def test_private_malformed_field_diagnostics_do_not_cross_projection() -> None:
    root, actor_a = _parsed_pair()
    raw_b = _actor_raw()
    raw_b["current"]["players"][1]["hand"][0]["id"] = "private-invalid-id"
    actor_b = parse_observation(raw_b)
    assert actor_b.issues

    projection_a = _project(root, actor_a)
    projection_b = _project(root, actor_b)
    assert projection_a == projection_b
    assert projection_b.issues == ()
    assert projection_b.snapshot.issues == ()


def test_public_structural_error_fails_projection_closed() -> None:
    root = parse_observation(_root_raw())
    raw = _actor_raw()
    raw["current"]["players"][0]["active"].append(
        _pokemon(12, 108, 0, hp=100)
    )
    actor = parse_observation(raw)
    assert any(issue.code == "invalid_active_slot_count" for issue in actor.issues)

    with pytest.raises(RootSuccessorProjectionError) as raised:
        _project(root, actor)
    assert raised.value.code == "unsafe_public_successor_issue"


def test_marker_is_public_sensitive_and_coordinate_unique() -> None:
    root, actor = _parsed_pair()
    base = _project(root, actor)
    hp_changed = _project(root, _parsed_pair(root_hp=69)[1])
    event_changed = _project(
        root,
        replace(
            actor,
            events=(
                HpChangeEvent(
                    sequence_index=0,
                    log_type=LogType.HP_CHANGE,
                    raw={"arbitrary": "ignored in favor of typed payload"},
                    player_index=0,
                    card=CardReference(10, 100, 0),
                    value=-30,
                    put_damage_counter=False,
                ),
            ),
        ),
    )
    other_candidate = _project(root, actor, candidate_id="attack:1")
    other_depth = _project(root, actor, depth=2)
    other_boundary = _project(root, actor, boundary="effect_complete")
    other_root = _project(
        root,
        actor,
        root_observation_fingerprint="different-trusted-root",
    )

    for changed in (
        hp_changed,
        event_changed,
        other_candidate,
        other_depth,
        other_boundary,
        other_root,
    ):
        assert changed.raw != base.raw


def test_distinct_projected_successors_do_not_collide_in_public_knowledge(
) -> None:
    root, actor = _parsed_pair()
    first_event = MoveCardEvent(
        sequence_index=7,
        log_type=LogType.MOVE_CARD,
        raw={"wire": "first"},
        player_index=0,
        card=CardReference(30, 103, 0),
        from_area=AreaType.HAND,
        to_area=AreaType.DISCARD,
    )
    second_event = replace(
        first_event,
        raw={"wire": "second"},
        card=CardReference(31, 104, 0),
    )
    first = _project(root, replace(actor, events=(first_event,)))
    second = _project(root, replace(actor, events=(second_event,)))

    embedded = first.events[0].raw["root_successor_public_event"]["event"]
    assert "sequence_index" not in embedded
    knowledge = PublicKnowledgeState.empty("projection-bookkeeping")
    knowledge = knowledge.update(first).update(second)

    assert len(knowledge.processed_observation_fingerprints) == 2
    discard_serials = {
        location.reference.serial
        for location in knowledge.known_card_locations
        if location.zone == Zone.DISCARD
    }
    assert {103, 104} <= discard_serials


class _NeverBeginBackend:
    def __init__(self) -> None:
        self.begin_called = False

    def create_agent(self) -> object:
        return object()

    def begin(self, agent: object, **kwargs: object) -> bytes:
        self.begin_called = True
        raise AssertionError("projection reached native backend")

    def step(self, agent: object, **kwargs: object) -> bytes:
        raise AssertionError("unused")

    def release(self, agent: object, **kwargs: object) -> None:
        return None

    def end(self, agent: object) -> None:
        return None

    def destroy_agent(self, agent: object) -> None:
        return None


def _dummy_world() -> DeterminizedWorld:
    return DeterminizedWorld(
        world_id="test-world",
        sample_weight=1.0,
        represented_mass=1.0,
        validation_mass=1.0,
        atomic_hypothesis_mass=1.0,
        controlled_player=PlayerIndex.PLAYER_0,
        own_deck_order=(),
        own_prize_assignment=(),
        opponent_deck_profile=None,
        opponent_deck_fingerprint="test",
        opponent_deck_order=(),
        opponent_prize_assignment=(),
        opponent_hand=(),
        opponent_hidden_active=(),
        evidence_fingerprint="test",
        sampler_version="test",
        evaluation_schedule_group="test",
        representation_is_certified=True,
    )


def test_projection_is_unbeginable_before_any_native_call() -> None:
    root, actor = _parsed_pair()
    projection = _project(root, actor)
    assert projection.prompt is None
    assert projection.search_begin_input is None
    assert projection.actionable_prompt is None

    backend = _NeverBeginBackend()
    arena = NativeSearchArena(
        backend=backend,
        valid_card_ids={10},
        valid_hidden_active_ids={10},
    )
    with pytest.raises(NativeSearchError) as raised:
        arena.begin(projection, _dummy_world())
    assert (
        raised.value.category
        == NativeSearchErrorCategory.MALFORMED_SEARCH_OBSERVATION
    )
    assert not backend.begin_called
    arena.close()


def test_projection_rejects_wrong_observer_orientation() -> None:
    root, actor = _parsed_pair()
    assert actor.snapshot is not None
    actor = replace(
        actor,
        snapshot=replace(
            actor.snapshot,
            view_player_index=PlayerIndex.PLAYER_0,
        ),
    )
    with pytest.raises(RootSuccessorProjectionError) as raised:
        _project(root, actor)
    assert raised.value.code == "actor_successor_orientation_mismatch"
