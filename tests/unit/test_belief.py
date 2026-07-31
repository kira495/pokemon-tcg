from __future__ import annotations

import unittest
from collections import Counter
from math import comb
from random import Random

from pokemon_tcg_ai.search.belief import (
    build_hidden_zone_belief,
    build_snapshot_belief,
    condition_known_cards_in_zone,
    hidden_zone_sizes,
    hypergeometric_distribution,
    known_card_counts,
)
from pokemon_tcg_ai.models import CardReference
from pokemon_tcg_ai.state import parse_snapshot


def _card(card_id: int, serial: int, player: int) -> dict:
    return {"id": card_id, "serial": serial, "playerIndex": player}


def _pokemon(
    card_id: int,
    serial: int,
    player: int,
    *,
    energy_cards: list[dict | None] | None = None,
    tools: list[dict | None] | None = None,
    pre_evolution: list[dict | None] | None = None,
) -> dict:
    return {
        "id": card_id,
        "serial": serial,
        "playerIndex": player,
        "hp": 100,
        "maxHp": 100,
        "appearThisTurn": False,
        "energies": [],
        "energyCards": energy_cards or [],
        "tools": tools or [],
        "preEvolution": pre_evolution or [],
    }


def _player(
    *,
    active: list[dict | None] | None = None,
    bench: list[dict | None] | None = None,
    hand: list[dict | None] | None = None,
    hand_count: int = 0,
    deck: list[dict | None] | None = None,
    deck_count: int = 0,
    discard: list[dict | None] | None = None,
    prize: list[dict | None] | None = None,
) -> dict:
    raw = {
        "active": active or [],
        "bench": bench or [],
        "benchMax": 5,
        "hand": hand,
        "handCount": hand_count,
        "deckCount": deck_count,
        "discard": discard or [],
        "prize": prize or [],
        "poisoned": False,
        "burned": False,
        "asleep": False,
        "paralyzed": False,
        "confused": False,
    }
    if deck is not None:
        raw["deck"] = deck
    return raw


def _snapshot(players: list[dict]) -> object:
    snapshot = parse_snapshot(
        {
            "current": {
                "turn": 1,
                "turnActionCount": 0,
                "yourIndex": 0,
                "firstPlayer": 0,
                "supporterPlayed": False,
                "stadiumPlayed": False,
                "energyAttached": False,
                "retreated": False,
                "result": -1,
                "stadium": [],
                "looking": None,
                "players": players,
            }
        }
    )
    assert snapshot is not None
    return snapshot


class HypergeometricHelpersTest(unittest.TestCase):
    def test_distribution_is_exact_and_normalized(self) -> None:
        distribution = hypergeometric_distribution(
            population=10,
            successes=4,
            draws=2,
        )
        assert distribution is not None

        self.assertAlmostEqual(sum(distribution), 1.0)
        self.assertAlmostEqual(
            1.0 - distribution[0],
            1.0 - comb(6, 2) / comb(10, 2),
        )

    def test_invalid_shapes_do_not_produce_probabilities(self) -> None:
        self.assertIsNone(
            hypergeometric_distribution(
                population=3,
                successes=4,
                draws=1,
            )
        )
        self.assertIsNone(
            hypergeometric_distribution(
                population=3,
                successes=1,
                draws=4,
            )
        )


class HiddenZoneBeliefTest(unittest.TestCase):
    def test_zone_marginals_answer_resource_questions(self) -> None:
        belief = build_hidden_zone_belief(
            [1] * 4 + [2] * 6,
            known_cards=[1],
            zone_sizes={"hand": 3, "deck": 6},
        )

        self.assertTrue(belief.is_consistent)
        self.assertAlmostEqual(belief.expected_count("hand", {1}), 1.0)
        self.assertAlmostEqual(
            belief.probability_at_least("hand", {1}),
            1.0 - comb(6, 3) / comb(9, 3),
        )

    def test_known_hidden_card_becomes_a_hard_lower_bound(self) -> None:
        belief = build_hidden_zone_belief(
            [1, 1, 2, 2],
            zone_sizes={"hand": 2, "deck": 2},
            known_hidden_cards={"hand": [1]},
        )

        self.assertTrue(belief.is_consistent)
        distribution = belief.count_distribution("hand", {1})
        assert distribution is not None
        self.assertEqual(distribution[0], 0.0)
        self.assertEqual(belief.probability_at_least("hand", {1}), 1.0)

    def test_next_draw_probability_marginalizes_prize_allocation(self) -> None:
        belief = build_hidden_zone_belief(
            [1, 1] + [2] * 8,
            zone_sizes={"deck": 6, "prize": 4},
        )

        self.assertAlmostEqual(
            belief.probability_in_next_draws({1}, 2),
            1.0 - comb(8, 2) / comb(10, 2),
        )

    def test_contradictions_disable_estimates_and_sampling(self) -> None:
        belief = build_hidden_zone_belief(
            [1, 2],
            known_cards=[1, 1],
            zone_sizes={"deck": 1},
        )

        self.assertFalse(belief.is_consistent)
        self.assertIn(
            "known_copies_exceed_deck",
            {diagnostic.code for diagnostic in belief.diagnostics},
        )
        self.assertIsNone(belief.probability_at_least("deck", {1}))
        self.assertIsNone(belief.sample(rng=Random(1)))

    def test_malformed_counts_become_diagnostics_instead_of_crashes(self) -> None:
        belief = build_hidden_zone_belief(
            {1: "two"},  # type: ignore[dict-item]
            zone_sizes={"deck": 1.5},  # type: ignore[dict-item]
        )

        self.assertFalse(belief.is_consistent)
        self.assertEqual(
            {diagnostic.code for diagnostic in belief.diagnostics},
            {
                "invalid_deck_count",
                "invalid_zone_size",
            },
        )

    def test_joint_sample_conserves_multiset_and_known_locations(self) -> None:
        belief = build_hidden_zone_belief(
            [1, 1, 2, 2, 3],
            zone_sizes={"hand": 2, "deck": 3},
            known_hidden_cards={"hand": [3]},
        )
        world = belief.sample(rng=Random(7))
        assert world is not None

        self.assertEqual(len(world.cards_by_zone["hand"]), 2)
        self.assertEqual(len(world.cards_by_zone["deck"]), 3)
        self.assertIn(3, world.cards_by_zone["hand"])
        self.assertEqual(
            Counter(
                card_id
                for cards in world.cards_by_zone.values()
                for card_id in cards
            ),
            Counter([1, 1, 2, 2, 3]),
        )

    def test_zone_conditioning_moves_cards_without_changing_zone_size(
        self,
    ) -> None:
        belief = build_hidden_zone_belief(
            [1, 1, 2, 2],
            zone_sizes={"deck": 3, "prize": 1},
        )
        conditioned = condition_known_cards_in_zone(
            belief,
            zone="deck",
            card_ids=(1, 1),
        )
        world = conditioned.sample(rng=Random(2))
        assert world is not None

        self.assertTrue(conditioned.is_consistent)
        self.assertEqual(len(world.cards_by_zone["deck"]), 3)
        self.assertEqual(world.cards_by_zone["deck"].count(1), 2)
        self.assertNotEqual(world.cards_by_zone["prize"], (1,))


class SnapshotBeliefHelpersTest(unittest.TestCase):
    def test_snapshot_counts_physical_cards_and_anonymous_slots(self) -> None:
        player_zero = _player(
            active=[
                _pokemon(
                    10,
                    100,
                    0,
                    energy_cards=[_card(1, 101, 0), None],
                    tools=[_card(20, 102, 0)],
                    pre_evolution=[_card(9, 103, 0)],
                )
            ],
            bench=[None],
            hand=[_card(30, 104, 0), None],
            hand_count=2,
            deck=None,
            deck_count=2,
            discard=[_card(40, 105, 0)],
            prize=[None],
        )
        snapshot = _snapshot(
            [
                player_zero,
                _player(hand=None, hand_count=0, deck=None, deck_count=0),
            ]
        )

        self.assertEqual(
            known_card_counts(snapshot, 0),
            Counter({10: 1, 1: 1, 20: 1, 9: 1, 30: 1, 40: 1}),
        )
        self.assertEqual(
            dict(hidden_zone_sizes(snapshot, 0)),
            {
                "bench": 1,
                "hand": 1,
                "deck": 2,
                "prize": 1,
                "attachments": 1,
            },
        )

        deck = [10, 1, 20, 9, 30, 40, 50, 51, 52, 53, 54, 55]
        belief = build_snapshot_belief(deck, snapshot, 0)
        self.assertFalse(belief.is_consistent)
        self.assertEqual(belief.unassigned_count, 6)
        self.assertIn(
            "restricted_hidden_zone_unsupported",
            {diagnostic.code for diagnostic in belief.diagnostics},
        )

    def test_snapshot_belief_accepts_unrestricted_hidden_zones(self) -> None:
        snapshot = _snapshot(
            [
                _player(
                    hand=[_card(1, 10, 0)],
                    hand_count=1,
                    deck=None,
                    deck_count=2,
                    prize=[None],
                ),
                _player(hand=None, deck=None),
            ]
        )

        belief = build_snapshot_belief([1, 2, 2, 3], snapshot, 0)

        self.assertTrue(belief.is_consistent)
        self.assertAlmostEqual(
            belief.probability_at_least("deck", {2}),
            1.0 - comb(1, 2) / comb(3, 2),
        )

    def test_duplicate_serial_is_counted_once_across_exposed_views(self) -> None:
        snapshot = _snapshot(
            [
                _player(
                    hand=[_card(30, 104, 0)],
                    hand_count=1,
                    deck=[_card(30, 104, 0)],
                    deck_count=1,
                ),
                _player(hand=None, deck=None),
            ]
        )

        self.assertEqual(known_card_counts(snapshot, 0), Counter({30: 1}))

    def test_current_identified_hidden_cards_remain_in_sampled_arrays(
        self,
    ) -> None:
        snapshot = _snapshot(
            [
                _player(
                    hand=[_card(1, 10, 0), None],
                    hand_count=2,
                    deck=[_card(2, 11, 0), None],
                    deck_count=2,
                    prize=[_card(3, 12, 0)],
                ),
                _player(hand=None, deck=None),
            ]
        )
        belief = build_snapshot_belief(
            [1, 2, 3, 4, 5],
            snapshot,
            0,
        )
        world = belief.sample(rng=Random(4))
        assert world is not None

        self.assertTrue(belief.is_consistent)
        self.assertEqual(len(world.cards_by_zone["hand"]), 2)
        self.assertEqual(len(world.cards_by_zone["deck"]), 2)
        self.assertEqual(len(world.cards_by_zone["prize"]), 1)
        self.assertEqual(world.cards_by_zone["hand"][0], 1)
        self.assertEqual(world.cards_by_zone["deck"][0], 2)
        self.assertEqual(world.cards_by_zone["prize"], (3,))

    def test_public_serial_constraint_does_not_duplicate_current_copy(
        self,
    ) -> None:
        snapshot = _snapshot(
            [
                _player(
                    hand=[_card(1, 10, 0)],
                    hand_count=1,
                    deck=None,
                    deck_count=2,
                    prize=[None],
                ),
                _player(hand=None, deck=None),
            ]
        )
        belief = build_snapshot_belief(
            [1, 2, 2, 3],
            snapshot,
            0,
            known_hidden_cards={
                "hand": (
                    CardReference(
                        card_id=1,
                        serial=10,
                        player_index=0,
                    ),
                )
            },
        )
        world = belief.sample(rng=Random(3))
        assert world is not None

        self.assertTrue(belief.is_consistent)
        self.assertEqual(world.cards_by_zone["hand"], (1,))
        self.assertEqual(
            Counter(
                card_id
                for cards in world.cards_by_zone.values()
                for card_id in cards
            ),
            Counter([1, 2, 2, 3]),
        )

    def test_conflicting_serial_location_invalidates_belief(self) -> None:
        snapshot = _snapshot(
            [
                _player(
                    hand=[_card(1, 10, 0)],
                    hand_count=1,
                    deck=None,
                    deck_count=2,
                    prize=[None],
                ),
                _player(hand=None, deck=None),
            ]
        )
        belief = build_snapshot_belief(
            [1, 2, 2, 3],
            snapshot,
            0,
            known_hidden_cards={
                "deck": (
                    CardReference(
                        card_id=1,
                        serial=10,
                        player_index=0,
                    ),
                )
            },
        )

        self.assertFalse(belief.is_consistent)
        self.assertIn(
            "serial_location_conflict",
            {item.code for item in belief.diagnostics},
        )


if __name__ == "__main__":
    unittest.main()
