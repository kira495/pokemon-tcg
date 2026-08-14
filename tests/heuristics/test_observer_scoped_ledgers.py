"""Observer-scoping contract: the opponent slot never reads root privates.

``StrategicState.resource_ledgers`` slot ``i`` is player ``i``'s own evidence
perspective.  These tests prove the redaction contract end to end: a
simulated opponent actor consulting ``state.resource_ledger`` can never read
a root-private hand/deck/Prize identity at confidence 1.0, while the root
slot keeps the full root-observer evidence base unchanged.
"""

from __future__ import annotations

import unittest
from dataclasses import replace

from pokemon_tcg_ai.cabt_protocol import AreaType, LogType
from pokemon_tcg_ai.card_db import (
    build_card_definition_index,
    load_card_db,
)
from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.events import (
    DrawEvent,
    DrawRedactedEvent,
    EventVisibility,
    MoveCardEvent,
    MoveCardRedactedEvent,
)
from pokemon_tcg_ai.heuristics.contracts import MechanicRole
from pokemon_tcg_ai.heuristics.deck_profile import build_deck_profile
from pokemon_tcg_ai.heuristics.knowledge import (
    BoardPresenceQuery,
    CardSetQuery,
    EnergyResourceQuery,
    EvolutionPathQuery,
    MechanicRoleQuery,
    QuantityBasis,
)
from pokemon_tcg_ai.heuristics.redaction import (
    redact_observation_for_opponent,
)
from pokemon_tcg_ai.heuristics.strategic_state import (
    build_strategic_state,
)
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.models import (
    CardReference,
    EnergyType,
    PlayerIndex,
    Zone,
)
from pokemon_tcg_ai.observation import parse_observation

from tests import ROOT


_HIDDEN_QUERY_ZONES = frozenset(
    {Zone.HAND, Zone.DECK, Zone.PRIZE, Zone.UNKNOWN}
)
_PUBLIC_ZONES = frozenset(
    {
        Zone.ACTIVE,
        Zone.BENCH,
        Zone.DISCARD,
        Zone.STADIUM,
        Zone.ENERGY,
        Zone.TOOL,
        Zone.PRE_EVOLUTION,
    }
)

# Root-private identities planted in the fixture observation.
_ROOT_HAND_CARD_IDS = (2, 76)
_ROOT_DECK_CARD_ID = 2
_ROOT_PRIZE_CARD_ID = 76


def _card(card_id: int, serial: int, player: int) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _pokemon(
    card_id: int,
    serial: int,
    player: int,
    *,
    hp: int,
    max_hp: int,
    energies: list[int] | None = None,
    energy_cards: list[dict | None] | None = None,
) -> dict:
    return {
        **_card(card_id, serial, player),
        "hp": hp,
        "maxHp": max_hp,
        "appearThisTurn": False,
        "energies": energies or [],
        "energyCards": energy_cards or [],
        "tools": [],
        "preEvolution": [],
    }


def _player(
    *,
    active: list[dict | None] | None = None,
    bench: list[dict | None] | None = None,
    hand: list[dict | None] | None = None,
    hand_count: int | None = None,
    deck: list[dict | None] | None = None,
    deck_count: int = 40,
    prize: list[dict | None] | None = None,
    prize_count: int = 1,
) -> dict:
    return {
        "active": active or [],
        "bench": bench or [],
        "benchMax": 5,
        "hand": hand,
        "handCount": (
            len(hand or ()) if hand_count is None else hand_count
        ),
        "deck": deck,
        "deckCount": deck_count,
        "discard": [],
        "prize": prize if prize is not None else [None] * prize_count,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _raw_observation(*, your_index: int = 0) -> dict:
    """A root(P0)-observer view leaking every kind of P0-private identity."""

    return {
        "logs": [],
        "search_begin_input": "opaque-test-token",
        "current": {
            "turn": 1,
            "turnActionCount": 0,
            "yourIndex": your_index,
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
                            46,
                            100,
                            0,
                            hp=230,
                            max_hp=230,
                            energies=[2, 2],
                            energy_cards=[_card(2, 101, 0)],
                        )
                    ],
                    bench=[
                        _pokemon(31, 102, 0, hp=110, max_hp=110)
                    ],
                    hand=[_card(2, 103, 0), _card(76, 104, 0)],
                    deck=[_card(_ROOT_DECK_CARD_ID, 106, 0)],
                    deck_count=52,
                    prize=[_card(_ROOT_PRIZE_CARD_ID, 105, 0)],
                ),
                _player(
                    active=[
                        _pokemon(46, 200, 1, hp=120, max_hp=230)
                    ],
                    hand=None,
                    hand_count=5,
                    deck_count=40,
                    prize_count=1,
                ),
            ],
        },
    }


def _hidden_zone_query(card_id: int, owner: PlayerIndex) -> CardSetQuery:
    return CardSetQuery(
        card_ids=frozenset({card_id}),
        owner=owner,
        allowed_zones=_HIDDEN_QUERY_ZONES,
    )


class ObserverScopedLedgerTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        cls.card_index = build_card_definition_index(cls.cards)
        cls.link_index = build_definition_link_index(cls.cards)
        cls.deck = load_deck(ROOT / "configs" / "decks" / "fire_test.csv")
        cls.profile = build_deck_profile(cls.deck, cls.link_index)

    def _parse(self, raw: dict):
        return parse_observation(raw, definition_index=self.link_index)

    def _state(self, raw: dict, **kwargs):
        return build_strategic_state(
            self._parse(raw),
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
            **kwargs,
        )

    # ------------------------------------------------------------------
    # Redaction step
    # ------------------------------------------------------------------

    def test_redaction_hides_root_zone_identities_but_keeps_occupancy(
        self,
    ) -> None:
        parsed = self._parse(_raw_observation())
        view = redact_observation_for_opponent(
            parsed,
            root_player=PlayerIndex.PLAYER_0,
        )
        redacted_root = view.snapshot.player(PlayerIndex.PLAYER_0)
        self.assertIsNone(redacted_root.hand)
        self.assertEqual(redacted_root.hand_count, 2)
        self.assertIsNone(redacted_root.deck)
        self.assertEqual(redacted_root.deck_count, 52)
        self.assertEqual(redacted_root.prize, (None,))
        self.assertEqual(redacted_root.prize_cards, ())
        # The opponent's own snapshot half is that observer's legitimate
        # self-knowledge and passes through untouched.
        self.assertIs(
            view.snapshot.player(PlayerIndex.PLAYER_1),
            parsed.snapshot.player(PlayerIndex.PLAYER_1),
        )
        # Board-public identity survives.
        self.assertEqual(redacted_root.active.card_id, 46)
        self.assertEqual(redacted_root.visible_bench[0].card_id, 31)
        self.assertEqual(
            view.snapshot.view_player_index,
            PlayerIndex.PLAYER_1,
        )
        self.assertEqual(
            view.snapshot.decision_player_index,
            parsed.snapshot.decision_player_index,
        )
        # Root-private observation surfaces are gone entirely.
        self.assertIsNone(view.prompt)
        self.assertIsNone(view.search_begin_input)
        self.assertEqual(view.derived_facts, ())
        self.assertEqual(view.definition_links.options, ())
        self.assertIn("redacted_observer_view", view.raw)
        self.assertNotIn("current", view.raw)
        self.assertIn("redacted_observer_view", view.snapshot.raw)
        self.assertIn("redacted_observer_view", redacted_root.raw)

    def test_redaction_scrubs_diagnostic_raw_values(self) -> None:
        """Issue payloads can quote the very zone being hidden."""

        raw = _raw_observation()
        # A malformed hand entry is reported as a diagnostic whose
        # raw_value quotes the offending (private) payload.
        raw["current"]["players"][0]["hand"].append(
            {"id": "not-an-int", "secret": "root-hand-payload"}
        )
        parsed = self._parse(raw)
        view = redact_observation_for_opponent(
            parsed,
            root_player=PlayerIndex.PLAYER_0,
        )
        for issue in view.issues:
            self.assertIsNone(issue.raw_value)
        for issue in view.snapshot.issues:
            self.assertIsNone(issue.raw_value)

    def test_redaction_source_fingerprint_distinguishes_observations(
        self,
    ) -> None:
        base = self._parse(_raw_observation())
        other_raw = _raw_observation()
        other_raw["current"]["players"][0]["hand"] = [_card(76, 103, 0)]
        other = self._parse(other_raw)
        view_a = redact_observation_for_opponent(
            base, root_player=PlayerIndex.PLAYER_0
        )
        view_b = redact_observation_for_opponent(
            other, root_player=PlayerIndex.PLAYER_0
        )
        # Different private contents must not collapse to one identity,
        # but the differing marker must not expose what changed.
        self.assertNotEqual(view_a.raw, view_b.raw)

    def test_joint_graph_hides_irrelevant_private_identity_changes(self) -> None:
        first = self._state(_raw_observation())
        changed = _raw_observation()
        changed["current"]["players"][0]["hand"][0].update(
            {"id": 76, "serial": 9999}
        )
        second = self._state(changed)

        opponent_graph = first.plan_graphs[int(PlayerIndex.PLAYER_1)]
        self.assertTrue(
            all(pool.actor == PlayerIndex.PLAYER_1 for pool in opponent_graph.pools)
        )
        self.assertEqual(
            opponent_graph.fingerprint,
            second.plan_graphs[int(PlayerIndex.PLAYER_1)].fingerprint,
        )

    def test_joint_graph_fingerprint_ignores_physical_serial_renumbering(
        self,
    ) -> None:
        first = self._state(_raw_observation())
        renumbered = _raw_observation()
        players = renumbered["current"]["players"]
        references = (
            players[0]["active"][0],
            players[0]["active"][0]["energyCards"][0],
            players[0]["bench"][0],
            *players[0]["hand"],
            *players[0]["deck"],
            *players[0]["prize"],
            players[1]["active"][0],
        )
        for reference in references:
            reference["serial"] += 1000
        second = self._state(renumbered)

        self.assertEqual(
            first.plan_graph.fingerprint,
            second.plan_graph.fingerprint,
        )
        self.assertEqual(
            tuple(goal.goal_id for goal in first.plan_graph.goals),
            tuple(goal.goal_id for goal in second.plan_graph.goals),
        )
        self.assertEqual(
            tuple(route.route_id for route in first.plan_graph.routes),
            tuple(route.route_id for route in second.plan_graph.routes),
        )
        self.assertEqual(
            tuple(item.allocation_id for item in first.plan_graph.allocations),
            tuple(item.allocation_id for item in second.plan_graph.allocations),
        )
        self.assertEqual(
            first.plan_graphs[int(PlayerIndex.PLAYER_1)].fingerprint,
            second.plan_graphs[int(PlayerIndex.PLAYER_1)].fingerprint,
        )

    def test_redaction_downgrades_root_identity_events(self) -> None:
        parsed = self._parse(_raw_observation())
        root_draw = DrawEvent(
            sequence_index=0,
            log_type=LogType.DRAW,
            raw={"private": "root-draw"},
            player_index=0,
            card=CardReference(card_id=2, serial=103, player_index=0),
        )
        opponent_draw = DrawEvent(
            sequence_index=1,
            log_type=LogType.DRAW,
            raw={"public-to-them": "opponent-draw"},
            player_index=1,
            card=CardReference(card_id=46, serial=201, player_index=1),
        )
        root_tuck = MoveCardEvent(
            sequence_index=2,
            log_type=LogType.MOVE_CARD,
            raw={"private": "hand-to-deck"},
            player_index=0,
            card=CardReference(card_id=76, serial=104, player_index=0),
            from_area=AreaType.HAND,
            to_area=AreaType.DECK,
        )
        root_discard = MoveCardEvent(
            sequence_index=3,
            log_type=LogType.MOVE_CARD,
            raw={"public": "deck-to-discard"},
            player_index=0,
            card=CardReference(card_id=2, serial=106, player_index=0),
            from_area=AreaType.DECK,
            to_area=AreaType.DISCARD,
        )
        unowned_draw = DrawEvent(
            sequence_index=4,
            log_type=LogType.DRAW,
            raw={"ambiguous": True},
            player_index=None,
            card=CardReference(card_id=76, serial=107, player_index=None),
        )
        # CABT's player_index is the owner whose zone changes.  Projection
        # still redacts every hidden destination because the cross-observer
        # payload may not retain enough reference ownership to transport an
        # identity safely.
        opponent_tucks_root_card = MoveCardEvent(
            sequence_index=5,
            log_type=LogType.MOVE_CARD,
            raw={"private": "root-card-via-opponent-effect"},
            player_index=1,
            card=CardReference(card_id=2, serial=103, player_index=None),
            from_area=AreaType.HAND,
            to_area=AreaType.DECK,
        )
        parsed = replace(
            parsed,
            events=(
                root_draw,
                opponent_draw,
                root_tuck,
                root_discard,
                unowned_draw,
                opponent_tucks_root_card,
            ),
        )
        view = redact_observation_for_opponent(
            parsed,
            root_player=PlayerIndex.PLAYER_0,
        )
        kinds = [type(event).__name__ for event in view.events]
        self.assertEqual(
            kinds,
            [
                "DrawRedactedEvent",
                "DrawEvent",
                "MoveCardRedactedEvent",
                "MoveCardEvent",
                "DrawRedactedEvent",
                "MoveCardRedactedEvent",
            ],
        )
        self.assertNotIn("private", dict(view.events[5].raw))
        redacted_draw = view.events[0]
        self.assertIsInstance(redacted_draw, DrawRedactedEvent)
        self.assertEqual(redacted_draw.sequence_index, 0)
        self.assertEqual(
            redacted_draw.visibility, EventVisibility.REDACTED
        )
        self.assertNotIn("private", dict(redacted_draw.raw))
        redacted_tuck = view.events[2]
        self.assertIsInstance(redacted_tuck, MoveCardRedactedEvent)
        self.assertEqual(redacted_tuck.from_area, AreaType.HAND)
        self.assertEqual(redacted_tuck.to_area, AreaType.DECK)
        self.assertNotIn("private", dict(redacted_tuck.raw))
        # The opponent's own draw and the public mill keep their identity.
        self.assertIs(view.events[1], opponent_draw)
        self.assertIs(view.events[3], root_discard)

    def test_redaction_hides_all_looking_identities(self) -> None:
        """LOOKING holds what the ROOT is looking at; ownership of a
        looked-at card does not prove the opponent saw it."""

        raw = _raw_observation()
        raw["current"]["looking"] = [
            _card(2, 108, 0),
            _card(46, 209, 1),
            None,
        ]
        parsed = self._parse(raw)
        view = redact_observation_for_opponent(
            parsed,
            root_player=PlayerIndex.PLAYER_0,
        )
        self.assertEqual(view.snapshot.looking, (None, None, None))

    def test_redaction_never_fabricates_deck_occupancy(self) -> None:
        """A missing deck count must stay unknown, not become the number
        of revealed deck cards (which is only a partial subset)."""

        raw = _raw_observation()
        del raw["current"]["players"][0]["deckCount"]
        raw["current"]["players"][0]["deck"] = []
        state = self._state(raw)
        opponent_ledger = state.resource_ledgers[
            int(PlayerIndex.PLAYER_1)
        ]
        self.assertIsNone(
            opponent_ledger.unknown_hidden_slots[
                (PlayerIndex.PLAYER_0, Zone.DECK)
            ]
        )
        count = opponent_ledger.query(
            CardSetQuery(
                card_ids=frozenset({_ROOT_DECK_CARD_ID}),
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.DECK}),
            )
        )
        self.assertEqual(count.proven_available, 0)
        self.assertGreater(count.possible_hidden, 0)
        self.assertEqual(count.confidence, 0.0)

    def test_redaction_occupancy_survives_partial_visibility(self) -> None:
        """Anonymous occupancy is preserved for partially hidden zones and
        never under-reported when a wire count contradicts the array."""

        raw = _raw_observation()
        root = raw["current"]["players"][0]
        root["hand"] = [_card(2, 103, 0), None, _card(76, 104, 0)]
        root["handCount"] = 1  # contradicted by three physical slots
        root["prize"] = [_card(76, 105, 0), None]
        parsed = self._parse(raw)
        view = redact_observation_for_opponent(
            parsed,
            root_player=PlayerIndex.PLAYER_0,
        )
        redacted_root = view.snapshot.player(PlayerIndex.PLAYER_0)
        self.assertEqual(redacted_root.hand_count, 3)
        self.assertEqual(redacted_root.prize, (None, None))

    # ------------------------------------------------------------------
    # Observer-scoped slots
    # ------------------------------------------------------------------

    def test_root_slot_keeps_full_root_observer_evidence(self) -> None:
        state = self._state(_raw_observation())
        root_ledger = state.resource_ledgers[int(PlayerIndex.PLAYER_0)]
        self.assertIn(
            PlayerIndex.PLAYER_0, root_ledger.exact_deck_owners
        )
        for card_id, zone in (
            (_ROOT_HAND_CARD_IDS[0], Zone.HAND),
            (_ROOT_HAND_CARD_IDS[1], Zone.HAND),
            (_ROOT_DECK_CARD_ID, Zone.DECK),
            (_ROOT_PRIZE_CARD_ID, Zone.PRIZE),
        ):
            count = root_ledger.query(
                CardSetQuery(
                    card_ids=frozenset({card_id}),
                    owner=PlayerIndex.PLAYER_0,
                    allowed_zones=frozenset({zone}),
                )
            )
            self.assertGreaterEqual(
                count.visible_now,
                1,
                f"root must see own {zone.value} card {card_id}",
            )

    def _assert_no_root_hidden_identity(self, opponent_ledger) -> None:
        """Structural sweep: every root-owned key in every identity-bearing
        map must sit in a public zone, and no root residual evidence
        survives anywhere."""

        keyed_maps = (
            ("card_counts", opponent_ledger.card_counts),
            ("role_counts", opponent_ledger.role_counts),
            ("energy_counts", opponent_ledger.energy_counts),
            (
                "untyped_energy_counts",
                opponent_ledger.untyped_energy_counts,
            ),
        )
        for name, mapping in keyed_maps:
            for key in mapping:
                owner, zone = key[0], key[1]
                if owner != PlayerIndex.PLAYER_0:
                    continue
                self.assertIn(
                    zone,
                    _PUBLIC_ZONES,
                    f"opponent slot leaked root entry {key!r} in "
                    f"{name} (non-public zone {zone.value})",
                )
        self.assertNotIn(
            PlayerIndex.PLAYER_0, opponent_ledger.exact_deck_owners
        )
        for _, mapping in keyed_maps:
            for count in mapping.values():
                for evidence in count.evidence:
                    if evidence.owner != PlayerIndex.PLAYER_0:
                        continue
                    self.assertNotEqual(
                        evidence.code,
                        "exact_deck_residual",
                        "the root's exact-deck residual must not "
                        "reach the opponent slot",
                    )

    def test_opponent_slot_contains_no_root_hidden_zone_identity(
        self,
    ) -> None:
        # The engine leaf configuration always supplies an opponent
        # profile; redaction must hold in both configurations.
        for label, profile in (
            ("without_opponent_profile", None),
            ("with_opponent_profile", self.profile),
        ):
            with self.subTest(label):
                state = self._state(
                    _raw_observation(),
                    opponent_deck_profile=profile,
                )
                self._assert_no_root_hidden_identity(
                    state.resource_ledgers[int(PlayerIndex.PLAYER_1)]
                )

    def test_opponent_slot_never_proves_root_hidden_resources_via_any_query(
        self,
    ) -> None:
        """Requirements quantify over every query type, not CardSetQuery
        alone: energy, mechanic-role, and evolution paths must also keep
        root hidden zones anonymous (possible, never proven, never a
        confident zero)."""

        state = self._state(_raw_observation())
        opponent_ledger = state.resource_ledgers[
            int(PlayerIndex.PLAYER_1)
        ]
        queries = (
            EnergyResourceQuery(
                energy_types=frozenset({EnergyType.FIRE}),
                quantity_basis=QuantityBasis.PHYSICAL_CARDS,
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset(
                    {Zone.HAND, Zone.DECK, Zone.PRIZE}
                ),
            ),
            MechanicRoleQuery(
                role=MechanicRole.DRAW,
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset(
                    {Zone.HAND, Zone.DECK, Zone.PRIZE}
                ),
            ),
            EvolutionPathQuery(
                target_card_ids=frozenset({31}),
                compatible_stage=None,
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset(
                    {Zone.HAND, Zone.DECK, Zone.PRIZE}
                ),
            ),
        )
        for query in queries:
            with self.subTest(type(query).__name__):
                count = opponent_ledger.query(query)
                self.assertEqual(count.proven_available, 0)
                self.assertGreater(count.possible_hidden, 0)
                self.assertLess(count.confidence, 1.0)

    def test_board_public_evidence_is_identical_across_slots(self) -> None:
        """Engine leaf parity: evaluate_leaf reads only board-public ledger
        facts, which must survive redaction bit-for-bit."""

        state = self._state(_raw_observation())
        root_ledger = state.resource_ledgers[int(PlayerIndex.PLAYER_0)]
        opponent_ledger = state.resource_ledgers[
            int(PlayerIndex.PLAYER_1)
        ]
        self.assertEqual(
            opponent_ledger.prize_targets, root_ledger.prize_targets
        )
        for owner in (PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1):
            query = BoardPresenceQuery(
                owner=owner,
                allowed_zones=frozenset({Zone.ACTIVE, Zone.BENCH}),
            )
            root_count = root_ledger.query(query)
            opponent_count = opponent_ledger.query(query)
            self.assertEqual(
                opponent_count.visible_now, root_count.visible_now
            )
            self.assertEqual(opponent_count.confidence, 1.0)

    def test_opponent_slot_preserves_anonymous_hidden_occupancy(
        self,
    ) -> None:
        """Redaction hides identity, never converts unknown to zero."""

        state = self._state(_raw_observation())
        opponent_ledger = state.resource_ledgers[
            int(PlayerIndex.PLAYER_1)
        ]
        count = opponent_ledger.query(
            _hidden_zone_query(
                _ROOT_HAND_CARD_IDS[0], PlayerIndex.PLAYER_0
            )
        )
        # hand(2) + deck(52) + prize(1) anonymous slots survive redaction.
        self.assertEqual(count.possible_hidden, 55)
        self.assertEqual(count.proven_available, 0)
        self.assertEqual(count.confidence, 0.0)

    def test_opponent_slot_keeps_opponent_self_knowledge(self) -> None:
        state = self._state(
            _raw_observation(),
            opponent_deck_profile=self.profile,
        )
        opponent_ledger = state.resource_ledgers[
            int(PlayerIndex.PLAYER_1)
        ]
        self.assertEqual(
            opponent_ledger.exact_deck_owners,
            frozenset({PlayerIndex.PLAYER_1}),
        )
        residual = opponent_ledger.query(
            _hidden_zone_query(2, PlayerIndex.PLAYER_1)
        )
        # A real opponent knows its own list: residual copies stay exact
        # self-knowledge inside that observer's slot.
        self.assertGreater(residual.possible_hidden, 0)
        self.assertEqual(residual.confidence, 1.0)

    # ------------------------------------------------------------------
    # Decision routing through state.resource_ledger
    # ------------------------------------------------------------------

    def test_root_decision_routes_to_root_slot(self) -> None:
        state = self._state(_raw_observation(your_index=0))
        self.assertEqual(state.decision_player, PlayerIndex.PLAYER_0)
        self.assertIs(
            state.resource_ledger,
            state.resource_ledgers[int(PlayerIndex.PLAYER_0)],
        )
        own_hand = state.resource_ledger.query(
            CardSetQuery(
                card_ids=frozenset({_ROOT_HAND_CARD_IDS[0]}),
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.HAND}),
            )
        )
        self.assertGreaterEqual(own_hand.visible_now, 1)
        self.assertEqual(own_hand.confidence, 1.0)

    def test_simulated_opponent_actor_cannot_read_root_privates(
        self,
    ) -> None:
        """The headline contract for state.resource_ledger routing.

        A root(P0)-rooted state whose decision actor is the opponent must
        hand that simulated actor only redacted evidence: no root-private
        hand/deck/Prize identity is readable at confidence 1.0.
        """

        private_ids = {
            *_ROOT_HAND_CARD_IDS,
            _ROOT_DECK_CARD_ID,
            _ROOT_PRIZE_CARD_ID,
        }
        # The engine leaf configuration always supplies the sampled
        # opponent profile; the contract must hold either way.
        for label, profile in (
            ("without_opponent_profile", None),
            ("with_opponent_profile", self.profile),
        ):
            with self.subTest(label):
                state = self._state(
                    _raw_observation(your_index=1),
                    opponent_deck_profile=profile,
                )
                self.assertEqual(
                    state.root_player, PlayerIndex.PLAYER_0
                )
                self.assertEqual(
                    state.decision_player, PlayerIndex.PLAYER_1
                )
                self.assertIs(
                    state.resource_ledger,
                    state.resource_ledgers[int(PlayerIndex.PLAYER_1)],
                )
                for card_id in sorted(private_ids):
                    count = state.resource_ledger.query(
                        _hidden_zone_query(
                            card_id, PlayerIndex.PLAYER_0
                        )
                    )
                    self.assertEqual(
                        count.proven_available,
                        0,
                        "opponent actor proved root private card "
                        f"{card_id}",
                    )
                    self.assertLess(
                        count.confidence,
                        1.0,
                        f"opponent actor read root private card "
                        f"{card_id} at full confidence",
                    )
        # Contrast: the same identities stay fully readable in the root
        # observer's own slot.
        root_ledger = state.resource_ledgers[int(PlayerIndex.PLAYER_0)]
        readable = root_ledger.query(
            CardSetQuery(
                card_ids=frozenset({_ROOT_HAND_CARD_IDS[0]}),
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.HAND}),
            )
        )
        self.assertGreaterEqual(readable.visible_now, 1)
        self.assertEqual(readable.confidence, 1.0)

    def test_slot_mapping_is_correct_when_root_is_player_one(self) -> None:
        """Slot semantics must not silently assume the root is PLAYER_0."""

        raw = _raw_observation(your_index=1)
        # Mirror the fixture: make P1 the leaking root observer.
        players = raw["current"]["players"]
        players[0], players[1] = players[1], players[0]
        for player in players[0]["active"]:
            player["playerIndex"] = 0
        players[0]["active"][0]["serial"] = 200
        for entry in (
            *players[1]["active"],
            *players[1]["bench"],
            *(players[1]["hand"] or ()),
            *(players[1]["deck"] or ()),
            *(players[1]["prize"] or ()),
        ):
            if entry is not None:
                entry["playerIndex"] = 1
        parsed = parse_observation(
            raw, definition_index=self.link_index
        )
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_1,
        )
        self.assertEqual(state.decision_player, PlayerIndex.PLAYER_1)
        root_ledger = state.resource_ledgers[int(PlayerIndex.PLAYER_1)]
        opponent_ledger = state.resource_ledgers[
            int(PlayerIndex.PLAYER_0)
        ]
        own_hand = root_ledger.query(
            CardSetQuery(
                card_ids=frozenset({_ROOT_HAND_CARD_IDS[0]}),
                owner=PlayerIndex.PLAYER_1,
                allowed_zones=frozenset({Zone.HAND}),
            )
        )
        self.assertGreaterEqual(own_hand.visible_now, 1)
        self.assertIn(
            PlayerIndex.PLAYER_1, root_ledger.exact_deck_owners
        )
        self.assertNotIn(
            PlayerIndex.PLAYER_1, opponent_ledger.exact_deck_owners
        )
        for (owner, zone, card_id) in opponent_ledger.card_counts:
            if owner != PlayerIndex.PLAYER_1:
                continue
            self.assertIn(
                zone,
                _PUBLIC_ZONES,
                f"opponent slot leaked root(P1) card {card_id} in "
                f"non-public zone {zone.value}",
            )
        hidden = opponent_ledger.query(
            _hidden_zone_query(
                _ROOT_HAND_CARD_IDS[0], PlayerIndex.PLAYER_1
            )
        )
        self.assertEqual(hidden.proven_available, 0)
        self.assertLess(hidden.confidence, 1.0)


if __name__ == "__main__":
    unittest.main()
