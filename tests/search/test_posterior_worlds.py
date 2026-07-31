from __future__ import annotations

import unittest
from collections import Counter

from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.heuristics.knowledge import (
    KnownCardLocation,
    PublicKnowledgeState,
)
from pokemon_tcg_ai.models import CardReference, PlayerIndex, Zone
from pokemon_tcg_ai.search.posterior import (
    build_opponent_prior,
    condition_belief,
    load_validated_deck_library,
)
from pokemon_tcg_ai.search.worlds import sample_determinized_worlds

import tests.heuristics.test_strategic_phase2 as phase2
from tests import ROOT


class PosteriorAndWorldTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        phase2.StrategicPhaseTwoTest.setUpClass()
        cls.cards = phase2.StrategicPhaseTwoTest.cards
        cls.link_index = phase2.StrategicPhaseTwoTest.link_index
        cls.fire = tuple(
            load_deck(ROOT / "configs" / "decks" / "fire_test.csv")
        )
        cls.grass = tuple(
            load_deck(ROOT / "configs" / "decks" / "grass_test.csv")
        )

    def _parsed(self):
        from pokemon_tcg_ai.observation import parse_observation

        raw = phase2._raw_observation()
        raw["current"]["players"][0]["deckCount"] = 54
        raw["current"]["players"][1]["deckCount"] = 53
        return parse_observation(raw, definition_index=self.link_index)

    def test_posterior_normalizes_preserves_unknown_mass_and_reports_ess(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            known_hypotheses=((self.fire, 1.0, "known", "known-fire"),),
            unknown_library=((self.fire, 1.0, "library", "unknown-fire"),),
            unknown_mass=0.25,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("match-posterior"),
        )

        self.assertTrue(belief.is_supported)
        self.assertAlmostEqual(sum(belief.posterior_weights.values()), 1.0)
        self.assertAlmostEqual(
            belief.summary.unknown_component_weight,
            0.25,
        )
        self.assertGreater(belief.effective_hypothesis_count, 1.0)
        self.assertTrue(belief.fingerprint)

    def test_incompatible_validated_lists_are_rejected_without_fabrication(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.grass, 1.0, "library", "grass"),),
            unknown_mass=1.0,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("match-reject"),
        )

        self.assertFalse(belief.is_supported)
        self.assertEqual(belief.opponent_list_hypotheses, ())
        self.assertIn(
            "no_validated_list_supports_public_evidence",
            belief.unsupported_evidence,
        )
        self.assertTrue(belief.rejected_hypotheses)

    def test_world_batch_is_reproducible_exact_shape_and_conserves_decks(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            known_hypotheses=((self.fire, 1.0, "known", "known-fire"),),
            unknown_library=((self.fire, 1.0, "library", "unknown-fire"),),
            unknown_mass=0.25,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("match-worlds"),
        )

        first = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=8,
            seed=73,
        )
        second = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=8,
            seed=73,
        )

        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(
            [world.world_id for world in first.worlds],
            [world.world_id for world in second.worlds],
        )
        self.assertEqual(len(first.worlds), 8)
        self.assertAlmostEqual(first.posterior_weight_covered, 1.0)
        for world in first.worlds:
            with self.subTest(world=world.world_id):
                self.assertEqual(len(world.own_deck_order or ()), 54)
                self.assertEqual(len(world.own_prize_assignment), 1)
                self.assertEqual(len(world.opponent_deck_order), 53)
                self.assertEqual(len(world.opponent_prize_assignment), 1)
                self.assertEqual(len(world.opponent_hand), 5)
                self.assertEqual(len(world.opponent_hidden_active), 0)

                own_hidden = Counter(
                    (
                        *(world.own_deck_order or ()),
                        *world.own_prize_assignment,
                    )
                )
                own_visible = Counter(self.fire) - own_hidden
                self.assertEqual(sum(own_visible.values()), 5)

                opponent_hidden = Counter(
                    (
                        *world.opponent_deck_order,
                        *world.opponent_prize_assignment,
                        *world.opponent_hand,
                    )
                )
                opponent_visible = Counter(self.fire) - opponent_hidden
                self.assertEqual(opponent_visible, Counter({46: 1}))

    def test_tournament_library_is_complete_and_validated(self) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        self.assertEqual(len(library), 126)
        self.assertTrue(all(len(deck) == 60 for deck, *_ in library))

    def test_duplicate_multisets_merge_independent_of_csv_order(self) -> None:
        prior = build_opponent_prior(
            unknown_library=(
                (self.fire, 1.0, "one.csv", "one"),
                (tuple(reversed(self.fire)), 3.0, "two.csv", "two"),
            ),
            unknown_mass=1.0,
        )

        self.assertEqual(len(prior.hypotheses), 1)
        self.assertAlmostEqual(prior.hypotheses[0].prior_weight, 1.0)
        self.assertEqual(prior.hypotheses[0].source, "one.csv|two.csv")

    def test_losing_unknown_component_makes_belief_unsupported(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            known_hypotheses=((self.fire, 1.0, "known", "fire"),),
            unknown_library=((self.grass, 1.0, "library", "grass"),),
            unknown_mass=0.25,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-no-unknown-support"
            ),
        )

        self.assertEqual(len(belief.opponent_list_hypotheses), 1)
        self.assertFalse(belief.is_supported)
        self.assertIn(
            "unknown_component_has_no_evidence_consistent_list",
            belief.unsupported_evidence,
        )
        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=2,
        )
        self.assertFalse(batch.is_usable)
        self.assertIn("systemic:belief_unsupported", batch.diagnostics)

    def test_known_hidden_location_is_satisfied_in_every_world(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        knowledge = PublicKnowledgeState(
            match_identity="match-known-location",
            known_card_locations=(
                KnownCardLocation(
                    reference=CardReference(
                        card_id=99,
                        serial=900,
                        player_index=1,
                    ),
                    owner=PlayerIndex.PLAYER_1,
                    zone=Zone.HAND,
                    shuffle_epoch=0,
                    evidence_code="test_reveal",
                ),
            ),
            update_fingerprint="known-location",
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=knowledge,
        )
        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=6,
            seed=19,
        )

        self.assertTrue(batch.is_usable)
        self.assertTrue(
            all(99 in world.opponent_hand for world in batch.worlds)
        )

    def test_identified_opponent_hand_card_is_kept_in_native_array(self) -> None:
        from pokemon_tcg_ai.observation import parse_observation

        raw = phase2._raw_observation()
        raw["current"]["players"][0]["deckCount"] = 54
        raw["current"]["players"][1]["hand"] = [
            phase2._card(2, 201, 1),
            None,
            None,
            None,
            None,
        ]
        raw["current"]["players"][1]["handCount"] = 5
        raw["current"]["players"][1]["deckCount"] = 53
        parsed = parse_observation(raw, definition_index=self.link_index)
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-visible-hand"
            ),
        )
        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=31,
        )

        self.assertTrue(batch.is_usable)
        self.assertTrue(
            all(
                len(world.opponent_hand) == 5
                and 2 in world.opponent_hand
                for world in batch.worlds
            )
        )

    def test_exposed_own_deck_cards_cannot_be_sampled_as_prizes(self) -> None:
        from pokemon_tcg_ai.observation import parse_observation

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
            "option": [{"type": 14}],
            "deck": [
                phase2._card(257, 300 + index, 0)
                for index in range(4)
            ],
            "contextCard": None,
            "effect": None,
        }
        parsed = parse_observation(raw, definition_index=self.link_index)
        self.assertIsNotNone(parsed.actionable_prompt)
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-exposed-deck"
            ),
        )
        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=12,
            seed=47,
        )

        self.assertTrue(batch.is_usable)
        self.assertTrue(
            all(world.own_deck_order is None for world in batch.worlds)
        )
        self.assertTrue(
            all(257 not in world.own_prize_assignment for world in batch.worlds)
        )

    def test_hidden_active_sampling_is_restricted_to_pokemon(self) -> None:
        from pokemon_tcg_ai.observation import parse_observation

        raw = phase2._raw_observation()
        raw["current"]["players"][0]["deckCount"] = 54
        raw["current"]["players"][1]["active"] = [None]
        raw["current"]["players"][1]["deckCount"] = 53
        parsed = parse_observation(raw, definition_index=self.link_index)
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-hidden-active"
            ),
        )

        without_definitions = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=59,
        )
        self.assertIn(
            "systemic:hidden_active_requires_definitions",
            without_definitions.diagnostics,
        )

        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=12,
            seed=59,
            definitions=self.cards,
        )
        self.assertTrue(batch.is_usable)
        for world in batch.worlds:
            self.assertEqual(len(world.opponent_hidden_active), 1)
            self.assertTrue(
                self.cards[
                    world.opponent_hidden_active[0]
                ].can_be_pokemon_in_play
            )

    def test_shuffle_keeps_deck_multiset_evidence_but_no_order(self) -> None:
        from pokemon_tcg_ai.observation import parse_observation

        moved_raw = phase2._raw_observation(
            logs=[
                {
                    "type": 6,
                    "playerIndex": 1,
                    "cardId": 99,
                    "serial": 900,
                    "fromArea": 2,
                    "toArea": 1,
                }
            ]
        )
        shuffled_raw = phase2._raw_observation(
            logs=[{"type": 0, "playerIndex": 1}]
        )
        moved = parse_observation(
            moved_raw,
            definition_index=self.link_index,
        )
        shuffled = parse_observation(
            shuffled_raw,
            definition_index=self.link_index,
        )
        knowledge = PublicKnowledgeState.empty("match-shuffle-order")
        knowledge = knowledge.update(moved, observation_id="move")
        knowledge = knowledge.update(shuffled, observation_id="shuffle")

        self.assertEqual(knowledge.shuffle_epochs[1], 1)
        deck_location = next(
            item
            for item in knowledge.known_card_locations
            if item.reference.serial == 900
        )
        self.assertEqual(deck_location.zone, Zone.DECK)
        self.assertEqual(deck_location.shuffle_epoch, 0)

        shuffled_raw["current"]["players"][0]["deckCount"] = 54
        shuffled_raw["current"]["players"][1]["deckCount"] = 53
        parsed = parse_observation(
            shuffled_raw,
            definition_index=self.link_index,
        )
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=knowledge,
        )
        opponent_constraint = next(
            iter(belief.opponent_hidden_zone_constraints.values())
        )

        self.assertIn(
            99,
            opponent_constraint.known_cards_by_zone["deck"],
        )
        self.assertNotIn(
            "deck",
            opponent_constraint.known_positions_by_zone,
        )

    def test_exposed_deck_reconciles_with_known_deck_identities(self) -> None:
        """A known-in-deck identity is among the exposed copies, not extra.

        With four printed copies, one publicly known in the deck and four
        physically exposed by a tutor prompt, the exposed list must be
        reconciled against the fixed copy instead of demanding five copies
        and rejecting the whole world batch.
        """
        from pokemon_tcg_ai.observation import parse_observation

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
            "option": [{"type": 14}],
            "deck": [
                phase2._card(257, 300 + index, 0)
                for index in range(4)
            ],
            "contextCard": None,
            "effect": None,
        }
        parsed = parse_observation(raw, definition_index=self.link_index)
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        knowledge = PublicKnowledgeState(
            match_identity="match-exposed-known",
            known_card_locations=(
                KnownCardLocation(
                    reference=CardReference(
                        card_id=257,
                        serial=300,
                        player_index=0,
                    ),
                    owner=PlayerIndex.PLAYER_0,
                    zone=Zone.DECK,
                    shuffle_epoch=0,
                    evidence_code="revealed_search_result",
                ),
            ),
            update_fingerprint="exposed-known",
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=knowledge,
        )
        self.assertTrue(belief.is_supported)
        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=8,
            seed=47,
        )
        self.assertTrue(batch.is_usable)
        self.assertNotIn(
            "systemic:exposed_deck:known_copies_exceed_deck",
            batch.diagnostics,
        )

    def test_reveal_then_play_keeps_belief_supported(self) -> None:
        """A revealed hand card that is later played must not poison belief.

        Playing a known card removes its stale hidden-zone location instead of
        manufacturing a serial-location conflict that would reject every
        hypothesis and disable determinized search for the rest of the match.
        """
        from pokemon_tcg_ai.observation import parse_observation

        revealed_raw = phase2._raw_observation(
            logs=[
                {
                    "type": 6,
                    "playerIndex": 1,
                    "cardId": 99,
                    "serial": 900,
                    "fromArea": 1,
                    "toArea": 2,
                }
            ]
        )
        played_raw = phase2._raw_observation(
            logs=[
                {
                    "type": 10,
                    "playerIndex": 1,
                    "cardId": 99,
                    "serial": 900,
                }
            ]
        )
        played_raw["current"]["players"][1]["bench"] = [
            phase2._pokemon(99, 900, 1, hp=100, max_hp=100)
        ]
        played_raw["current"]["players"][0]["deckCount"] = 54
        played_raw["current"]["players"][1]["deckCount"] = 53
        played_raw["current"]["players"][1]["handCount"] = 4

        knowledge = PublicKnowledgeState.empty("match-reveal-play")
        knowledge = knowledge.update(
            parse_observation(revealed_raw, definition_index=self.link_index),
            observation_id="reveal",
        )
        self.assertEqual(
            [
                (item.reference.serial, item.zone)
                for item in knowledge.known_card_locations
            ],
            [(900, Zone.HAND)],
        )
        parsed_played = parse_observation(
            played_raw,
            definition_index=self.link_index,
        )
        knowledge = knowledge.update(parsed_played, observation_id="play")

        self.assertEqual(knowledge.known_card_locations, ())
        self.assertEqual(knowledge.contradictions, ())
        self.assertEqual(knowledge.unsupported_evidence, ())

        assert parsed_played.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        belief = condition_belief(
            snapshot=parsed_played.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=knowledge,
        )
        self.assertTrue(belief.is_supported)
        batch = sample_determinized_worlds(
            parsed_played,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=7,
            definitions=self.cards,
        )
        self.assertTrue(batch.is_usable)

    def test_redacted_draw_releases_stale_deck_identity(self) -> None:
        """A redacted draw is a count-only deck->hand movement.

        The posterior's redacted-movement guard must fire so a card known to
        have returned to the deck is not pinned there after the opponent may
        have drawn that very copy.
        """
        from pokemon_tcg_ai.observation import parse_observation

        returned_raw = phase2._raw_observation(
            logs=[
                {
                    "type": 6,
                    "playerIndex": 1,
                    "cardId": 99,
                    "serial": 900,
                    "fromArea": 2,
                    "toArea": 1,
                }
            ]
        )
        redacted_draw_raw = phase2._raw_observation(
            logs=[{"type": 5, "playerIndex": 1}]
        )
        knowledge = PublicKnowledgeState.empty("match-redacted-draw")
        knowledge = knowledge.update(
            parse_observation(returned_raw, definition_index=self.link_index),
            observation_id="returned",
        )
        knowledge = knowledge.update(
            parse_observation(
                redacted_draw_raw,
                definition_index=self.link_index,
            ),
            observation_id="redacted-draw",
        )
        self.assertEqual(
            knowledge.redacted_zone_movements.get(
                (PlayerIndex.PLAYER_1, Zone.DECK, Zone.HAND)
            ),
            1,
        )

        returned_raw["current"]["players"][0]["deckCount"] = 54
        returned_raw["current"]["players"][1]["deckCount"] = 53
        parsed = parse_observation(
            returned_raw,
            definition_index=self.link_index,
        )
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=knowledge,
        )
        constraint = next(
            iter(belief.opponent_hidden_zone_constraints.values())
        )
        self.assertNotIn(
            99,
            constraint.known_cards_by_zone.get("deck", ()),
        )

    def test_redacted_source_move_drops_stale_exact_identity(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
        )
        knowledge = PublicKnowledgeState(
            match_identity="match-redacted-move",
            known_card_locations=(
                KnownCardLocation(
                    reference=CardReference(
                        card_id=99,
                        serial=900,
                        player_index=1,
                    ),
                    owner=PlayerIndex.PLAYER_1,
                    zone=Zone.HAND,
                    shuffle_epoch=0,
                    evidence_code="revealed_search_result",
                ),
            ),
            redacted_zone_movements={
                (
                    PlayerIndex.PLAYER_1,
                    Zone.HAND,
                    Zone.DECK,
                ): 1
            },
            update_fingerprint="redacted-after-reveal",
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=knowledge,
        )
        opponent_constraint = next(
            iter(belief.opponent_hidden_zone_constraints.values())
        )

        self.assertNotIn(
            99,
            opponent_constraint.known_cards_by_zone.get("hand", ()),
        )
        self.assertTrue(
            any(
                item.startswith(
                    "known_location_uncertain_after_redacted_movement"
                )
                for item in belief.diagnostics
            )
        )


if __name__ == "__main__":
    unittest.main()
