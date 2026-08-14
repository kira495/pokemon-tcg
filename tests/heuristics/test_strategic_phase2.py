from __future__ import annotations

import unittest
from types import SimpleNamespace

from pokemon_tcg_ai.card_db import (
    build_card_definition_index,
    load_card_db,
)
from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.heuristics.deck_profile import build_deck_profile
from pokemon_tcg_ai.heuristics.knowledge import (
    ActionWindow,
    ActionWindowQuery,
    BoardPresenceQuery,
    CardSetQuery,
    EnergyResourceQuery,
    PrizeTargetQuery,
    PublicKnowledgeState,
    QuantityBasis,
    build_resource_ledger,
)
from pokemon_tcg_ai.heuristics.oracles import (
    OracleStatus,
    concrete_deck_out_oracle,
    exact_resource_count_oracle,
    known_prize_award_oracle,
    terminal_result_oracle,
)
from pokemon_tcg_ai.heuristics.plans import (
    ObligationStatus,
    PlanKind,
    PlanStatus,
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
    deck_count: int = 40,
    prize_count: int = 1,
) -> dict:
    actual_hand = hand
    return {
        "active": active or [],
        "bench": bench or [],
        "benchMax": 5,
        "hand": actual_hand,
        "handCount": (
            len(actual_hand or ())
            if hand_count is None
            else hand_count
        ),
        "deckCount": deck_count,
        "discard": [],
        "prize": [None] * prize_count,
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }


def _raw_observation(
    *,
    logs: list[dict] | None = None,
    action_count: int = 0,
    result: int = -1,
) -> dict:
    return {
        "logs": logs or [],
        "search_begin_input": "opaque-test-token",
        "current": {
            "turn": 1,
            "turnActionCount": action_count,
            "yourIndex": 0,
            "firstPlayer": 0,
            "supporterPlayed": False,
            "stadiumPlayed": False,
            "energyAttached": False,
            "retreated": False,
            "result": result,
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
                        _pokemon(
                            31,
                            102,
                            0,
                            hp=110,
                            max_hp=110,
                        )
                    ],
                    hand=[_card(2, 103, 0), _card(76, 104, 0)],
                    deck_count=52,
                    prize_count=1,
                ),
                _player(
                    active=[
                        _pokemon(
                            46,
                            200,
                            1,
                            hp=120,
                            max_hp=230,
                        )
                    ],
                    hand=None,
                    hand_count=5,
                    deck_count=40,
                    prize_count=1,
                ),
            ],
        },
    }


class StrategicPhaseTwoTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        cls.card_index = build_card_definition_index(cls.cards)
        cls.link_index = build_definition_link_index(cls.cards)
        cls.deck = load_deck(ROOT / "configs" / "decks" / "fire_test.csv")
        cls.profile = build_deck_profile(cls.deck, cls.link_index)

    def _parse(self, raw: dict):
        return parse_observation(raw, definition_index=self.link_index)

    def test_belief_health_fields_participate_in_state_fingerprint(self) -> None:
        parsed = self._parse(_raw_observation())
        common = dict(
            confidence=0.2,
            hypothesis_count=8,
            effective_hypothesis_count=6.0,
            unknown_component_weight=0.5,
            exact_list_concentration=0.2,
            posterior_entropy=1.0,
            normalized_entropy=0.5,
            diagnostics=(),
        )
        healthy = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
            belief_summary=SimpleNamespace(
                **common,
                belief_health=0.9,
                open_world_probability=0.1,
            ),
        )
        residual = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
            belief_summary=SimpleNamespace(
                **common,
                belief_health=0.1,
                open_world_probability=0.9,
            ),
        )

        self.assertNotEqual(healthy.fingerprint, residual.fingerprint)

    def test_colorless_requirement_is_satisfiable_by_any_energy(self) -> None:
        """A Colorless cost accepts any Energy; it must not count zero."""
        parsed = self._parse(_raw_observation())
        ledger = build_resource_ledger(
            parsed,
            definitions=self.cards,
            controlled_profile=self.profile,
            controlled_player=PlayerIndex.PLAYER_0,
        )
        count = ledger.query(
            EnergyResourceQuery(
                energy_types=frozenset({EnergyType.COLORLESS}),
                quantity_basis=QuantityBasis.PHYSICAL_CARDS,
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset(
                    {Zone.HAND, Zone.DECK, Zone.PRIZE, Zone.UNKNOWN}
                ),
            )
        )
        self.assertGreaterEqual(count.proven_available, 1)

    def test_multi_type_energy_unit_satisfies_typed_queries(self) -> None:
        """An attached ANY unit proves a typed effective-unit requirement."""
        raw = _raw_observation()
        raw["current"]["players"][0]["active"][0]["energies"] = [10]
        parsed = self._parse(raw)
        ledger = build_resource_ledger(
            parsed,
            definitions=self.cards,
            controlled_profile=self.profile,
            controlled_player=PlayerIndex.PLAYER_0,
        )
        query = EnergyResourceQuery(
            energy_types=frozenset({EnergyType.FIRE}),
            quantity_basis=QuantityBasis.EFFECTIVE_UNITS,
            owner=PlayerIndex.PLAYER_0,
            allowed_zones=frozenset({Zone.ACTIVE}),
        )
        count = ledger.query(query)
        self.assertGreaterEqual(count.proven_available, 1)
        oracle = exact_resource_count_oracle(ledger, query=query, minimum=1)
        self.assertEqual(oracle.status, OracleStatus.PROVEN_TRUE)

    def test_unknown_hand_count_is_not_proven_zero(self) -> None:
        """A missing zone count must stay unknown through the ledger."""
        raw = _raw_observation()
        raw["current"]["players"][1]["handCount"] = None
        parsed = self._parse(raw)
        ledger = build_resource_ledger(
            parsed,
            definitions=self.cards,
            controlled_profile=self.profile,
            controlled_player=PlayerIndex.PLAYER_0,
        )
        query = CardSetQuery(
            card_ids=frozenset({99}),
            owner=PlayerIndex.PLAYER_1,
            allowed_zones=frozenset({Zone.HAND}),
        )
        count = ledger.query(query)
        self.assertEqual(count.proven_available, 0)
        self.assertGreater(count.possibly_available, 0)
        self.assertEqual(count.confidence, 0.0)
        oracle = exact_resource_count_oracle(ledger, query=query, minimum=1)
        self.assertEqual(oracle.status, OracleStatus.UNKNOWN)

    def test_ledger_separates_physical_cards_effective_units_and_unknowns(
        self,
    ) -> None:
        parsed = self._parse(_raw_observation())
        ledger = build_resource_ledger(
            parsed,
            definitions=self.cards,
            controlled_profile=self.profile,
            controlled_player=PlayerIndex.PLAYER_0,
        )

        physical = ledger.query(
            EnergyResourceQuery(
                energy_types=frozenset({EnergyType.FIRE}),
                quantity_basis=QuantityBasis.PHYSICAL_CARDS,
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.ENERGY}),
            )
        )
        effective = ledger.query(
            EnergyResourceQuery(
                energy_types=frozenset({EnergyType.FIRE}),
                quantity_basis=QuantityBasis.EFFECTIVE_UNITS,
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.ACTIVE}),
            )
        )
        self.assertEqual(physical.visible_now, 1)
        self.assertEqual(effective.visible_now, 2)

        hidden_fire = ledger.query(
            CardSetQuery(
                card_ids=frozenset({2}),
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset(
                    {Zone.HAND, Zone.DECK, Zone.PRIZE}
                ),
            )
        )
        self.assertGreater(hidden_fire.possible_hidden, 0)
        self.assertEqual(hidden_fire.confidence, 1.0)

        unknown_opponent_card = ledger.query(
            CardSetQuery(
                card_ids=frozenset({99}),
                owner=PlayerIndex.PLAYER_1,
                allowed_zones=frozenset({Zone.HAND, Zone.DECK}),
            )
        )
        self.assertGreater(unknown_opponent_card.possible_hidden, 0)
        self.assertEqual(unknown_opponent_card.confidence, 0.0)

        for zones, expected in (
            (frozenset({Zone.HAND}), 5),
            (frozenset({Zone.DECK}), 40),
            (frozenset({Zone.PRIZE}), 1),
            (frozenset({Zone.HAND, Zone.DECK}), 45),
        ):
            with self.subTest(zones=zones):
                zone_limited_unknown = ledger.query(
                    CardSetQuery(
                        card_ids=frozenset({99}),
                        owner=PlayerIndex.PLAYER_1,
                        allowed_zones=zones,
                    )
                )
                self.assertEqual(
                    zone_limited_unknown.possible_hidden,
                    expected,
                )

        attachment = ledger.query(
            ActionWindowQuery(
                window=ActionWindow.ATTACHMENT,
                owner=PlayerIndex.PLAYER_0,
            )
        )
        # An unused quota outside an authoritative MAIN prompt does not prove
        # that CABT would currently offer a legal attachment.
        self.assertEqual(attachment.proven_available, 0)
        self.assertEqual(attachment.possibly_available, 1)

    def test_sampled_actor_profile_conditions_both_players_ledgers(
        self,
    ) -> None:
        parsed = self._parse(_raw_observation())
        ledger = build_resource_ledger(
            parsed,
            definitions=self.cards,
            controlled_profile=self.profile,
            controlled_player=PlayerIndex.PLAYER_0,
            deck_profiles={
                PlayerIndex.PLAYER_0: self.profile,
                PlayerIndex.PLAYER_1: self.profile,
            },
        )

        opponent_hidden_fire = ledger.query(
            CardSetQuery(
                card_ids=frozenset({2}),
                owner=PlayerIndex.PLAYER_1,
                allowed_zones=frozenset(
                    {Zone.HAND, Zone.DECK, Zone.PRIZE}
                ),
            )
        )

        self.assertEqual(
            ledger.exact_deck_owners,
            frozenset(
                {PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1}
            ),
        )
        self.assertGreater(opponent_hidden_fire.possible_hidden, 0)
        self.assertEqual(opponent_hidden_fire.confidence, 1.0)

    def test_state_exposes_attack_prize_plans_obligations_and_oracles(
        self,
    ) -> None:
        parsed = self._parse(_raw_observation())
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        current = [
            attack
            for attack in state.attack_states
            if attack.actor == PlayerIndex.PLAYER_0
            and attack.timing == "current"
        ]
        self.assertTrue(any(attack.printed_ready is True for attack in current))
        route = next(
            route
            for route in state.prize_routes
            if route.actor == PlayerIndex.PLAYER_0
        )
        self.assertEqual(route.attack_count_lower_bound, 1)
        self.assertTrue(route.complete_over_visible_targets)
        # The general Prize route may use the strongest printed attack even
        # when that attack is not ready.  It must never become a static
        # WIN_NOW proof; only an executed CABT successor can establish that.
        self.assertNotIn(
            PlanKind.WIN_NOW,
            {
                plan.kind
                for plan in state.plans
                if plan.actor == PlayerIndex.PLAYER_0
            },
        )
        self.assertTrue(state.obligations)
        self.assertTrue(state.fingerprint)
        self.assertEqual(
            sum(
                oracle.fact == "concrete_self_deck_out"
                for oracle in state.oracles
            ),
            2,
        )

        terminal = terminal_result_oracle(
            parsed,
            root_player=PlayerIndex.PLAYER_0,
        )
        self.assertEqual(terminal.status, OracleStatus.PROVEN_FALSE)
        deck_out = concrete_deck_out_oracle(
            parsed,
            player=PlayerIndex.PLAYER_1,
            required_draws=41,
        )
        self.assertEqual(deck_out.status, OracleStatus.PROVEN_TRUE)

    def test_printed_lethal_is_not_promoted_to_a_win_now_proof(
        self,
    ) -> None:
        raw = _raw_observation()
        raw["current"]["players"][1]["active"][0]["hp"] = 60
        parsed = self._parse(raw)
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        win_now = tuple(
            plan
            for plan in state.plans
            if plan.actor == PlayerIndex.PLAYER_0
            and plan.kind == PlanKind.WIN_NOW
        )
        # A printed-lethal line may be represented as a WIN_NOW plan, but
        # only as an explicitly uncertain hypothesis: printed damage and
        # printed Prize worth never become a proof, which stays reserved for
        # the immediate-win oracle over an executed CABT successor.
        self.assertTrue(win_now)
        for plan in win_now:
            self.assertLessEqual(plan.confidence, 0.5)
            self.assertIn("printed_only_hypothesis", plan.evidence)

    def test_off_turn_decision_never_plans_attack_this_turn(self) -> None:
        """An off-turn decision (e.g. KO promotion) cannot attack this turn."""
        raw = _raw_observation()
        raw["current"]["turn"] = 2  # firstPlayer 0 -> PLAYER_1 is turn player
        parsed = self._parse(raw)
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        own_attacks = [
            attack
            for attack in state.attack_states
            if attack.actor == PlayerIndex.PLAYER_0
        ]
        self.assertTrue(own_attacks)
        self.assertTrue(
            all(attack.timing == "next" for attack in own_attacks)
        )
        self.assertNotIn(
            PlanKind.ATTACK_THIS_TURN,
            {
                plan.kind
                for plan in state.plans
                if plan.actor == PlayerIndex.PLAYER_0
            },
        )

    def test_survival_requires_a_bench_pokemon_not_two_prizes_of_value(
        self,
    ) -> None:
        raw = _raw_observation()
        raw["current"]["players"][0]["bench"] = []
        parsed = self._parse(raw)
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )

        survival = next(
            plan
            for plan in state.plans
            if plan.actor == PlayerIndex.PLAYER_0
            and plan.kind == PlanKind.SURVIVE_OPPONENT_REPLY
        )
        self.assertEqual(survival.status, PlanStatus.UNKNOWN)
        obligation = next(
            item
            for item in state.obligations
            if item.plan_id == survival.plan_id
        )
        self.assertEqual(obligation.status, ObligationStatus.UNKNOWN)
        self.assertIsInstance(
            survival.requirements[0].resource_query,
            BoardPresenceQuery,
        )

    def test_unknown_effective_energy_does_not_make_attack_impossible(
        self,
    ) -> None:
        raw = _raw_observation()
        raw["current"]["players"][0]["active"][0]["energies"] = [99, 99]
        parsed = self._parse(raw)
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
        )
        uncertain_attack = next(
            attack
            for attack in state.attack_states
            if attack.actor == PlayerIndex.PLAYER_0
            and attack.timing == "current"
            and attack.route.attack_name == "Heat Blast"
        )
        self.assertIsNone(uncertain_attack.printed_ready)
        energy_count = state.resource_ledger.query(
            EnergyResourceQuery(
                energy_types=frozenset({EnergyType.FIRE}),
                quantity_basis=QuantityBasis.EFFECTIVE_UNITS,
                owner=PlayerIndex.PLAYER_0,
                allowed_zones=frozenset({Zone.ACTIVE}),
            )
        )
        self.assertEqual(energy_count.proven_available, 0)
        self.assertEqual(energy_count.possibly_available, 2)
        plan = next(
            plan
            for plan in state.plans
            if plan.actor == PlayerIndex.PLAYER_0
            and f"attack:{uncertain_attack.route.attack_id}"
            in plan.target_entities
        )
        self.assertEqual(plan.status, PlanStatus.UNKNOWN)
        obligation = next(
            item
            for item in state.obligations
            if item.plan_id == plan.plan_id
        )
        self.assertEqual(obligation.status, ObligationStatus.UNKNOWN)

    def test_leaf_state_builds_plans_for_both_players(self) -> None:
        raw = _raw_observation()
        raw["current"]["turn"] = 2
        raw["current"]["yourIndex"] = 1
        parsed = self._parse(raw)
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
            actor_deck_profile=self.profile,
        )

        self.assertEqual(
            {plan.actor for plan in state.plans},
            {PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1},
        )

    def test_sampled_opponent_profile_survives_when_root_selects(
        self,
    ) -> None:
        parsed = self._parse(_raw_observation())
        state = build_strategic_state(
            parsed,
            definitions=self.card_index,
            controlled_deck_profile=self.profile,
            root_player=PlayerIndex.PLAYER_0,
            opponent_deck_profile=self.profile,
        )

        self.assertIs(state.actor_deck_profile, self.profile)
        self.assertIs(state.opponent_deck_profile, self.profile)
        self.assertEqual(
            state.resource_ledger.exact_deck_owners,
            frozenset(
                {PlayerIndex.PLAYER_0, PlayerIndex.PLAYER_1}
            ),
        )

    def test_printed_prize_worth_is_not_an_exact_live_award(self) -> None:
        result = known_prize_award_oracle(
            CardReference(
                card_id=46,
                serial=200,
                player_index=PlayerIndex.PLAYER_1,
            ),
            self.card_index.cards,
        )

        self.assertEqual(result.status, OracleStatus.UNKNOWN)
        self.assertEqual(
            result.value["printed_prizes"],
            self.card_index.cards[46].prize_worth,
        )
        self.assertIn(
            "cabt_successor_required_for_exact_prize_award",
            result.diagnostics,
        )

        parsed = self._parse(_raw_observation())
        ledger = build_resource_ledger(
            parsed,
            definitions=self.cards,
            controlled_profile=self.profile,
            controlled_player=PlayerIndex.PLAYER_0,
        )
        count_result = exact_resource_count_oracle(
            ledger,
            PrizeTargetQuery(
                target_constraints=("visible_board",),
                prizes_required=1,
                owner=PlayerIndex.PLAYER_1,
            ),
            minimum=1,
        )
        self.assertEqual(count_result.status, OracleStatus.UNKNOWN)

    def test_public_knowledge_is_idempotent_and_sequence_reset_safe(
        self,
    ) -> None:
        first = self._parse(
            _raw_observation(
                logs=[
                    {
                        "type": 6,
                        "playerIndex": 1,
                        "cardId": 99,
                        "serial": 900,
                        "fromArea": 1,
                        "toArea": 2,
                    }
                ],
                action_count=1,
            )
        )
        second = self._parse(
            _raw_observation(
                logs=[
                    {
                        "type": 7,
                        "playerIndex": 1,
                        "fromArea": 1,
                        "toArea": 2,
                    }
                ],
                action_count=2,
            )
        )
        knowledge = PublicKnowledgeState.empty("match-1")
        after_first = knowledge.update(first, observation_id="obs-1")
        repeated = after_first.update(first, observation_id="obs-1")
        self.assertIs(repeated, after_first)
        after_second = repeated.update(second, observation_id="obs-2")

        self.assertEqual(
            len(after_second.processed_event_fingerprints),
            2,
        )
        self.assertEqual(
            after_second.known_card_locations[0].reference.card_id,
            99,
        )
        self.assertEqual(
            sum(after_second.redacted_zone_movements.values()),
            1,
        )


if __name__ == "__main__":
    unittest.main()
