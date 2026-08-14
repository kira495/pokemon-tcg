from __future__ import annotations

import re
import unittest
from collections import Counter
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.heuristics.deck_profile import (
    DeckProfileBuildError,
    build_deck_profile,
)
from pokemon_tcg_ai.heuristics.knowledge import (
    KnownCardLocation,
    PublicKnowledgeState,
)
from pokemon_tcg_ai.models import (
    AttackDefinition,
    CardReference,
    EnergyType,
    PlayerIndex,
    TurnPlayerSource,
    Zone,
)
from pokemon_tcg_ai.search.deck_profiles import (
    DECK_CAPABILITY_LABELS,
    _attack_energy_is_supplied,
    _physical_energy_sources,
    build_deck_variant_profile,
    capability_profile_distance,
)
from pokemon_tcg_ai.search.posterior import (
    GENERIC_CARD_DOCUMENT_FREQUENCY,
    LIKELIHOOD_MODEL_VERSION,
    OPEN_WORLD_PRIOR_MASS,
    UNCLASSIFIED_ARCHETYPE_ID,
    UNCLASSIFIED_FAMILY_ID,
    build_opponent_prior,
    condition_belief,
    load_validated_deck_library,
)
from pokemon_tcg_ai.search.worlds import (
    WorldSelectionContext,
    WorldSelectionKind,
    _response_profile_key,
    sample_determinized_worlds,
)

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

    def _parsed_with_opponent_discards(self, *card_ids: int):
        from pokemon_tcg_ai.observation import parse_observation

        raw = phase2._raw_observation()
        raw["current"]["players"][0]["deckCount"] = 54
        opponent = raw["current"]["players"][1]
        opponent["active"] = []
        opponent["discard"] = [
            phase2._card(card_id, 900 + index, 1)
            for index, card_id in enumerate(card_ids)
        ]
        opponent["deckCount"] = 54 - len(card_ids)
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
            open_world_prior_mass=0.0,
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
            0.0,
        )
        self.assertGreater(belief.effective_hypothesis_count, 1.0)
        self.assertAlmostEqual(
            belief.summary.exact_list_concentration,
            1.0,
        )
        self.assertAlmostEqual(belief.summary.belief_health, 1.0)
        self.assertAlmostEqual(belief.summary.open_world_probability, 0.0)
        self.assertGreater(belief.summary.posterior_entropy, 0.0)
        self.assertGreater(belief.summary.normalized_entropy, 0.0)
        self.assertAlmostEqual(belief.summary.confidence, 1.0)
        self.assertTrue(belief.fingerprint)

    def test_compatible_catalog_evidence_retains_out_of_catalog_reserve(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "library", "fire"),),
            unknown_mass=1.0,
            definitions=self.cards,
        )

        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "compatible-open-world-reserve"
            ),
        )
        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=17,
            definitions=self.cards,
        )

        self.assertAlmostEqual(
            prior.open_world_prior_mass,
            OPEN_WORLD_PRIOR_MASS,
        )
        self.assertAlmostEqual(
            sum(item.prior_weight for item in prior.hypotheses),
            1.0 - OPEN_WORLD_PRIOR_MASS,
        )
        self.assertAlmostEqual(
            belief.unresolved_open_world_probability,
            OPEN_WORLD_PRIOR_MASS,
        )
        self.assertAlmostEqual(
            belief.summary.open_world_probability,
            OPEN_WORLD_PRIOR_MASS,
        )
        self.assertAlmostEqual(
            belief.summary.belief_health,
            1.0 - OPEN_WORLD_PRIOR_MASS,
        )
        self.assertFalse(
            any(
                item.is_open_world_residual
                for item in belief.opponent_list_hypotheses
            )
        )
        self.assertEqual(belief.repair_assessments, ())
        self.assertAlmostEqual(
            batch.represented_mass,
            1.0 - OPEN_WORLD_PRIOR_MASS,
        )
        self.assertAlmostEqual(
            batch.opponent_profile_validated_mass,
            1.0 - OPEN_WORLD_PRIOR_MASS,
        )

    def test_out_of_library_evidence_uses_degraded_open_world_residual(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.grass, 1.0, "library", "grass"),),
            unknown_mass=1.0,
            open_world_prior_mass=OPEN_WORLD_PRIOR_MASS,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("match-reject"),
        )

        self.assertTrue(belief.is_supported)
        self.assertEqual(len(belief.opponent_list_hypotheses), 1)
        residual = belief.opponent_list_hypotheses[0]
        self.assertTrue(residual.hypothesis_id.startswith("unknown-residual:"))
        self.assertNotIn(
            residual.deck_fingerprint,
            {item.deck_fingerprint for item in prior.hypotheses},
        )
        self.assertGreaterEqual(Counter(residual.deck)[46], 1)
        self.assertEqual(belief.unsupported_evidence, ())
        self.assertAlmostEqual(belief.summary.open_world_probability, 1.0)
        self.assertAlmostEqual(belief.summary.belief_health, 0.0)
        self.assertAlmostEqual(
            belief.summary.exact_list_concentration,
            0.0,
        )
        self.assertAlmostEqual(belief.summary.confidence, 0.0)
        self.assertTrue(
            any(
                item.startswith("open_world_residual_synthesized:")
                for item in belief.diagnostics
            )
        )
        self.assertTrue(belief.rejected_hypotheses)

        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=2,
            definitions=self.cards,
        )
        self.assertTrue(batch.is_usable)
        self.assertAlmostEqual(batch.sample_weight, 1.0)
        self.assertAlmostEqual(batch.represented_mass, 0.72)
        self.assertAlmostEqual(batch.completed_mass, 0.72)
        self.assertTrue(
            all(world.validation_mass == 0.0 for world in batch.worlds)
        )

    def test_rejected_catalog_mass_is_not_transferred_to_open_world(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=(
                (self.fire, 1.0, "library", "compatible-fire"),
                (self.grass, 1.0, "library", "incompatible-grass"),
            ),
            unknown_mass=1.0,
            open_world_prior_mass=OPEN_WORLD_PRIOR_MASS,
            definitions=self.cards,
        )

        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-partial-open-world"
            ),
        )

        residual_mass = sum(
            belief.posterior_weights[item.hypothesis_id]
            for item in belief.opponent_list_hypotheses
            if item.is_open_world_residual
        )
        self.assertTrue(belief.is_supported)
        self.assertEqual(
            sum(
                item.is_catalog_exact_list
                for item in belief.opponent_list_hypotheses
            ),
            1,
        )
        self.assertAlmostEqual(
            residual_mass + belief.unresolved_open_world_probability,
            belief.summary.open_world_probability,
        )
        self.assertLess(belief.summary.open_world_probability, 0.20)
        self.assertGreater(belief.summary.exact_list_concentration, 0.80)

    def test_catalog_profiles_cluster_near_variants_deterministically(
        self,
    ) -> None:
        near_variant = list(self.fire)
        near_variant[near_variant.index(31)] = 39
        library = (
            (self.fire, 1.0, "fire", "fire"),
            (tuple(near_variant), 1.0, "near", "near"),
            (self.grass, 1.0, "grass", "grass"),
        )
        prior = build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
            definitions=self.cards,
        )
        reversed_prior = build_opponent_prior(
            unknown_library=tuple(reversed(library)),
            unknown_mass=1.0,
            definitions=self.cards,
        )
        single_prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "fire", "fire"),),
            unknown_mass=1.0,
            definitions=self.cards,
        )
        assert prior.catalog_profiles is not None
        assert reversed_prior.catalog_profiles is not None
        assert single_prior.catalog_profiles is not None
        profiles = {
            item.label: prior.catalog_profiles.profile_for(
                item.deck_fingerprint
            )
            for item in prior.hypotheses
        }
        fire_profile = profiles["fire"]
        near_profile = profiles["near"]
        grass_profile = profiles["grass"]
        assert fire_profile is not None
        assert near_profile is not None
        assert grass_profile is not None
        single_fire_profile = single_prior.catalog_profiles.profile_for(
            single_prior.hypotheses[0].deck_fingerprint
        )
        assert single_fire_profile is not None

        self.assertEqual(prior.fingerprint, reversed_prior.fingerprint)
        self.assertEqual(
            prior.catalog_profiles.fingerprint,
            reversed_prior.catalog_profiles.fingerprint,
        )
        self.assertEqual(
            fire_profile.fingerprint,
            single_fire_profile.fingerprint,
        )
        self.assertEqual(
            prior.catalog_profiles.deck_count,
            len(prior.hypotheses),
        )
        self.assertEqual(fire_profile.family_id, near_profile.family_id)
        self.assertEqual(fire_profile.archetype_id, near_profile.archetype_id)
        self.assertNotEqual(fire_profile.family_id, grass_profile.family_id)
        self.assertLess(
            capability_profile_distance(fire_profile, near_profile),
            capability_profile_distance(fire_profile, grass_profile),
        )
        self.assertTrue(fire_profile.secondary_affinities)
        self.assertTrue(fire_profile.package_ids)

    def test_catalog_profile_build_keeps_full_deck_profile_lazy(self) -> None:
        with patch(
            "pokemon_tcg_ai.heuristics.deck_profile.build_deck_profile"
        ) as full_builder:
            prior = build_opponent_prior(
                unknown_library=((self.fire, 1.0, "fire", "fire"),),
                unknown_mass=1.0,
                definitions=self.cards,
            )

        self.assertIsNotNone(prior.catalog_profiles)
        full_builder.assert_not_called()

    def test_belief_summary_exposes_hierarchy_and_capability_intervals(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        near_variant = list(self.fire)
        near_variant[near_variant.index(31)] = 39
        prior = build_opponent_prior(
            unknown_library=(
                (self.fire, 1.0, "fire", "fire"),
                (tuple(near_variant), 1.0, "near", "near"),
            ),
            unknown_mass=1.0,
            open_world_prior_mass=0.0,
            definitions=self.cards,
        )

        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "hierarchical-summary"
            ),
        )
        summary = belief.summary

        self.assertEqual(len(belief.hypothesis_profiles), 2)
        self.assertAlmostEqual(sum(summary.family_posterior_weights.values()), 1.0)
        self.assertAlmostEqual(
            sum(summary.archetype_posterior_weights.values()),
            1.0,
        )
        self.assertAlmostEqual(summary.family_concentration, 1.0)
        self.assertAlmostEqual(summary.archetype_concentration, 1.0)
        self.assertAlmostEqual(summary.exact_list_concentration, 0.5)
        self.assertAlmostEqual(summary.open_world_probability, 0.0)
        self.assertAlmostEqual(summary.belief_health, 1.0)
        self.assertTrue(summary.capability_probabilities)
        for probability in summary.capability_probabilities.values():
            self.assertAlmostEqual(probability.lower_probability, 1.0)
            self.assertAlmostEqual(probability.upper_probability, 1.0)

    def test_signature_reveal_is_tempered_and_exact_absence_is_hard(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        low_copy = list(self.fire)
        for _ in range(3):
            low_copy[low_copy.index(46)] = 1
        background = list(self.grass)
        background[0] = 3
        prior = build_opponent_prior(
            unknown_library=(
                (self.fire, 1.0, "high", "high-copy"),
                (tuple(low_copy), 1.0, "low", "low-copy"),
                (self.grass, 1.0, "grass", "grass"),
                (tuple(background), 1.0, "background", "background"),
            ),
            unknown_mass=1.0,
            open_world_prior_mass=0.0,
            definitions=self.cards,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "signature-reveal"
            ),
        )
        by_label = {
            item.label: item
            for item in belief.opponent_list_hypotheses
            if not item.is_open_world_residual
        }
        high = by_label["high-copy"]
        low = by_label["low-copy"]
        rejected_ids = {
            item.hypothesis_id: item.reason_codes
            for item in belief.rejected_hypotheses
        }
        absent_ids = {
            item.hypothesis_id
            for item in prior.hypotheses
            if item.label in {"grass", "background"}
        }

        self.assertGreater(
            belief.hypothesis_likelihood_factors[high.hypothesis_id],
            belief.hypothesis_likelihood_factors[low.hypothesis_id],
        )
        self.assertGreater(
            belief.posterior_weights[high.hypothesis_id],
            belief.posterior_weights[low.hypothesis_id],
        )
        self.assertEqual(
            {
                term.name
                for term in belief.hypothesis_likelihood_terms[
                    high.hypothesis_id
                ]
            },
            {"signature_reveal_copy_count"},
        )
        self.assertTrue(absent_ids <= rejected_ids.keys())
        for hypothesis_id in absent_ids:
            self.assertTrue(
                any(
                    reason.startswith("revealed_copies_exceed_hypothesis:46:")
                    for reason in rejected_ids[hypothesis_id]
                )
            )
        self.assertTrue(
            any(
                diagnostic.startswith(
                    f"observable_likelihood_model:{LIKELIHOOD_MODEL_VERSION}:"
                )
                and "action_absence_ability_evidence=deferred" in diagnostic
                for diagnostic in belief.diagnostics
            )
        )

    def test_generic_reveal_remains_likelihood_neutral(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        low_copy = list(self.fire)
        for _ in range(3):
            low_copy[low_copy.index(46)] = 1
        prior = build_opponent_prior(
            unknown_library=(
                (self.fire, 1.0, "high", "high-copy"),
                (tuple(low_copy), 1.0, "low", "low-copy"),
            ),
            unknown_mass=1.0,
            open_world_prior_mass=0.0,
            definitions=self.cards,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("generic-reveal"),
        )

        self.assertEqual(
            set(belief.hypothesis_likelihood_factors.values()),
            {1.0},
        )
        self.assertEqual(
            {
                term.name
                for terms in belief.hypothesis_likelihood_terms.values()
                for term in terms
            },
            {"generic_reveal_neutral"},
        )
        self.assertEqual(set(belief.posterior_weights.values()), {0.5})

    def test_weighted_multi_signature_evidence_only_redistributes_catalog_mass(
        self,
    ) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        misty = next(
            entry
            for entry in library
            if entry[3] == "088_misty-gyarados"
        )
        prior = build_opponent_prior(
            known_hypotheses=(misty,),
            unknown_library=library,
            unknown_mass=0.01,
            open_world_prior_mass=0.10,
            definitions=self.cards,
        )
        parsed = self._parsed_with_opponent_discards(362, 363, 364)
        assert parsed.snapshot is not None
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "weighted-multi-signature"
            ),
        )
        catalog_hypotheses = tuple(
            hypothesis
            for hypothesis in belief.opponent_list_hypotheses
            if hypothesis.is_catalog_exact_list
        )
        surviving_catalog_prior = sum(
            hypothesis.prior_weight
            for hypothesis in catalog_hypotheses
        )
        open_world_raw = (
            prior.open_world_prior_mass
            * belief.open_world_likelihood_factor
        )
        expected_open_world = open_world_raw / (
            surviving_catalog_prior + open_world_raw
        )

        self.assertEqual(len(catalog_hypotheses), 2)
        self.assertTrue(
            all(
                belief.hypothesis_likelihood_factors[
                    hypothesis.hypothesis_id
                ]
                > 5.0
                for hypothesis in catalog_hypotheses
            )
        )
        self.assertAlmostEqual(
            belief.summary.open_world_probability,
            expected_open_world,
        )
        self.assertAlmostEqual(
            sum(
                belief.posterior_weights[hypothesis.hypothesis_id]
                for hypothesis in catalog_hypotheses
            ),
            surviving_catalog_prior
            / (surviving_catalog_prior + open_world_raw),
        )
        self.assertTrue(
            any(
                diagnostic.startswith(
                    "catalog_likelihood_tempering_normalized:"
                )
                for diagnostic in belief.diagnostics
            )
        )

    def test_open_world_likelihood_is_neutral_for_staged_generic_reveals(
        self,
    ) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        prior = build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
            definitions=self.cards,
        )
        assert prior.catalog_profiles is not None
        profiles = prior.catalog_profiles
        generic_cards = tuple(
            card_id
            for card_id, frequency in sorted(
                profiles.card_document_frequency.items(),
                key=lambda item: (-item[1], item[0]),
            )
            if frequency / profiles.deck_count
            >= GENERIC_CARD_DOCUMENT_FREQUENCY
        )
        self.assertGreaterEqual(len(generic_cards), 3)

        def conditioned(*card_ids: int):
            parsed = self._parsed_with_opponent_discards(*card_ids)
            assert parsed.snapshot is not None
            return condition_belief(
                snapshot=parsed.snapshot,
                own_deck=self.fire,
                own_player=PlayerIndex.PLAYER_0,
                prior=prior,
                public_knowledge=PublicKnowledgeState.empty(
                    "staged-open-world-likelihood"
                ),
            )

        empty = conditioned()
        one = conditioned(generic_cards[0])
        several = conditioned(*generic_cards[:3])

        self.assertEqual(empty.open_world_likelihood_factor, 1.0)
        for belief, expected_terms in ((one, 1), (several, 3)):
            self.assertEqual(belief.open_world_likelihood_factor, 1.0)
            self.assertEqual(
                [term.name for term in belief.open_world_likelihood_terms],
                ["open_world_generic_card_neutral"] * expected_terms,
            )
            self.assertGreaterEqual(
                belief.summary.open_world_probability,
                OPEN_WORLD_PRIOR_MASS,
            )
            self.assertAlmostEqual(
                sum(belief.posterior_weights.values())
                + belief.unresolved_open_world_probability,
                1.0,
            )

        correlated_pair = next(
            (parent_id, child_id)
            for child_id in sorted(profiles.card_document_frequency)
            for parent_id in sorted(profiles.card_document_frequency)
            if self.cards[child_id].evolves_from
            and self.cards[parent_id].name
            == self.cards[child_id].evolves_from
            and profiles.card_document_frequency[parent_id]
            / profiles.deck_count
            < GENERIC_CARD_DOCUMENT_FREQUENCY
            and profiles.card_document_frequency[child_id]
            / profiles.deck_count
            < GENERIC_CARD_DOCUMENT_FREQUENCY
            and any(
                parent_id in hypothesis.deck and child_id in hypothesis.deck
                for hypothesis in prior.hypotheses
            )
        )
        pair = conditioned(*correlated_pair)
        self.assertEqual(
            [term.name for term in pair.open_world_likelihood_terms],
            ["open_world_card_document_frequency"] * 2,
        )
        self.assertAlmostEqual(
            pair.open_world_likelihood_factor,
            min(
                pair.open_world_likelihood_terms[0].factor,
                pair.open_world_likelihood_terms[1].factor,
            ),
        )
        self.assertGreater(
            pair.open_world_likelihood_factor,
            pair.open_world_likelihood_terms[0].factor
            * pair.open_world_likelihood_terms[1].factor,
        )
        self.assertAlmostEqual(
            sum(pair.posterior_weights.values())
            + pair.unresolved_open_world_probability,
            1.0,
        )

    def test_setup_active_likelihood_uses_basic_starter_share(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        setup_snapshot = replace(
            parsed.snapshot,
            turn_player_source=TurnPlayerSource.SETUP,
        )
        low_copy = list(self.fire)
        for _ in range(3):
            low_copy[low_copy.index(46)] = 1
        prior = build_opponent_prior(
            unknown_library=(
                (self.fire, 1.0, "high", "high-copy"),
                (tuple(low_copy), 1.0, "low", "low-copy"),
            ),
            unknown_mass=1.0,
            definitions=self.cards,
        )
        belief = condition_belief(
            snapshot=setup_snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("setup-active"),
        )
        by_label = {
            item.label: item for item in belief.opponent_list_hypotheses
        }
        high = by_label["high-copy"]
        low = by_label["low-copy"]

        self.assertGreater(
            belief.hypothesis_likelihood_factors[high.hypothesis_id],
            belief.hypothesis_likelihood_factors[low.hypothesis_id],
        )
        self.assertTrue(
            all(
                any(term.name == "setup_active_basic_share" for term in terms)
                for hypothesis_id, terms
                in belief.hypothesis_likelihood_terms.items()
                if not hypothesis_id.startswith("unknown-residual:")
            )
        )

    def test_hierarchical_conditioning_is_idempotent(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            known_hypotheses=((self.fire, 1.0, "known", "known-fire"),),
            unknown_library=((self.grass, 1.0, "held-out", "grass"),),
            unknown_mass=0.25,
            definitions=self.cards,
        )
        arguments = {
            "snapshot": parsed.snapshot,
            "own_deck": self.fire,
            "own_player": PlayerIndex.PLAYER_0,
            "prior": prior,
            "public_knowledge": PublicKnowledgeState.empty(
                "hierarchy-idempotence"
            ),
        }

        first = condition_belief(**arguments)
        second = condition_belief(**arguments)

        self.assertEqual(first.fingerprint, second.fingerprint)
        self.assertEqual(first.posterior_weights, second.posterior_weights)
        self.assertEqual(
            first.hypothesis_likelihood_factors,
            second.hypothesis_likelihood_factors,
        )
        self.assertEqual(
            first.hypothesis_likelihood_terms,
            second.hypothesis_likelihood_terms,
        )
        self.assertEqual(
            first.family_posterior_weights,
            second.family_posterior_weights,
        )
        self.assertEqual(first.repair_assessments, second.repair_assessments)

    def test_held_out_repair_keeps_unresolved_open_world_mass(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.grass, 1.0, "held-out", "grass"),),
            unknown_mass=1.0,
            definitions=self.cards,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("held-out-repair"),
        )
        residual = belief.opponent_list_hypotheses[0]
        assessment = belief.repair_assessments[0]

        self.assertTrue(residual.is_open_world_residual)
        self.assertIn(residual.hypothesis_id, belief.hypothesis_profiles)
        self.assertGreater(belief.posterior_weights[residual.hypothesis_id], 0.0)
        self.assertGreater(belief.unresolved_open_world_probability, 0.0)
        self.assertAlmostEqual(
            belief.posterior_weights[residual.hypothesis_id]
            + belief.unresolved_open_world_probability,
            1.0,
        )
        self.assertLess(assessment.materialization_quality, 1.0)
        self.assertGreater(assessment.unresolved_prior_mass, 0.0)
        self.assertAlmostEqual(belief.summary.open_world_probability, 1.0)
        self.assertAlmostEqual(belief.summary.belief_health, 0.0)
        self.assertAlmostEqual(
            sum(belief.family_posterior_weights.values()),
            1.0,
        )
        self.assertAlmostEqual(
            sum(belief.archetype_posterior_weights.values()),
            1.0,
        )
        self.assertAlmostEqual(
            belief.family_posterior_weights[UNCLASSIFIED_FAMILY_ID],
            belief.unresolved_open_world_probability,
        )
        self.assertAlmostEqual(
            belief.archetype_posterior_weights[UNCLASSIFIED_ARCHETYPE_ID],
            belief.unresolved_open_world_probability,
        )
        self.assertAlmostEqual(
            belief.summary.family_concentration,
            belief.posterior_weights[residual.hypothesis_id],
        )
        self.assertAlmostEqual(
            belief.summary.archetype_concentration,
            belief.posterior_weights[residual.hypothesis_id],
        )
        self.assertEqual(
            set(belief.capability_probabilities),
            DECK_CAPABILITY_LABELS,
        )
        for probability in belief.capability_probabilities.values():
            self.assertAlmostEqual(probability.lower_probability, 0.0)
            self.assertAlmostEqual(probability.upper_probability, 1.0)

    def test_residual_only_worlds_have_no_typed_capability_strata(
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
            public_knowledge=PublicKnowledgeState.empty(
                "match-residual-capabilities"
            ),
        )

        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=7,
            definitions=self.cards,
        )

        self.assertTrue(batch.is_usable)
        self.assertEqual(batch.capability_posterior_masses, ())
        self.assertEqual(batch.capability_concentration, 0.0)
        self.assertEqual(batch.represented_capability_strata, frozenset())
        self.assertTrue(
            all(world.capability_stratum is None for world in batch.worlds)
        )
        self.assertIn("capability_strata_available=0", batch.diagnostics)
        self.assertIn("capability_strata_selected=0", batch.diagnostics)
        self.assertIn("capability_strata_completed=0", batch.diagnostics)
        self.assertTrue(
            all(
                "capability_stratum=open_world_unclassified"
                in world.diagnostics
                for world in batch.worlds
            )
        )

    def test_world_batch_is_reproducible_exact_shape_and_conserves_decks(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            known_hypotheses=((self.fire, 1.0, "known", "known-fire"),),
            unknown_library=((self.fire, 1.0, "library", "unknown-fire"),),
            unknown_mass=0.25,
            open_world_prior_mass=0.0,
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
        self.assertAlmostEqual(first.sample_weight, 1.0)
        self.assertAlmostEqual(first.represented_mass, 1.0)
        self.assertAlmostEqual(first.completed_mass, 1.0)
        self.assertAlmostEqual(
            sum(world.sample_weight for world in first.worlds),
            1.0,
        )
        self.assertEqual(
            {round(world.sample_weight, 4) for world in first.worlds},
            {0.0625, 0.1875},
        )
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

    def test_profile_cache_reuses_compilation_across_decisions(self) -> None:
        parsed = self._parsed()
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
            public_knowledge=PublicKnowledgeState.empty("profile-cache"),
        )
        cache = {}

        with patch(
            "pokemon_tcg_ai.search.worlds.build_deck_profile",
            wraps=build_deck_profile,
        ) as builder:
            for seed in (3, 5):
                sample_determinized_worlds(
                    parsed,
                    belief=belief,
                    controlled_player=PlayerIndex.PLAYER_0,
                    world_count=4,
                    seed=seed,
                    definitions=self.cards,
                    opponent_profile_cache=cache,
                )

        self.assertEqual(builder.call_count, 1)
        self.assertEqual(len(cache), 1)

    def test_profile_cache_invalidates_when_definition_catalog_changes(
        self,
    ) -> None:
        parsed = self._parsed()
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
                "profile-cache-catalog-change"
            ),
        )
        definitions = dict(self.cards)
        changed_card_id = self.fire[0]
        cache = {}

        with patch(
            "pokemon_tcg_ai.search.worlds.build_deck_profile",
            wraps=build_deck_profile,
        ) as builder:
            first = sample_determinized_worlds(
                parsed,
                belief=belief,
                controlled_player=PlayerIndex.PLAYER_0,
                world_count=1,
                seed=3,
                definitions=definitions,
                opponent_profile_cache=cache,
            )
            definitions[changed_card_id] = replace(
                definitions[changed_card_id],
                expansion=definitions[changed_card_id].expansion + "-changed",
            )
            second = sample_determinized_worlds(
                parsed,
                belief=belief,
                controlled_player=PlayerIndex.PLAYER_0,
                world_count=1,
                seed=5,
                definitions=definitions,
                opponent_profile_cache=cache,
            )

        first_profile = first.worlds[0].opponent_deck_profile
        second_profile = second.worlds[0].opponent_deck_profile
        self.assertIsNotNone(first_profile)
        self.assertIsNotNone(second_profile)
        assert first_profile is not None and second_profile is not None
        self.assertEqual(builder.call_count, 2)
        self.assertEqual(len(cache), 2)
        self.assertNotEqual(
            first_profile.definition_fingerprint,
            second_profile.definition_fingerprint,
        )

    def test_tournament_library_is_complete_and_validated(self) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        self.assertEqual(len(library), 126)
        self.assertEqual(library.discovered_csv_count, 126)
        self.assertEqual(library.loaded_count, 126)
        self.assertEqual(library.skipped_count, 0)
        self.assertEqual(library.skipped, ())
        self.assertTrue(all(len(deck) == 60 for deck, *_ in library))

    def test_deck_library_reports_parse_and_validation_skips(self) -> None:
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / "valid.csv").write_text(
                "\n".join(str(card_id) for card_id in self.fire) + "\n",
                encoding="utf-8",
            )
            (root / "invalid.csv").write_text(
                "\n".join(str(card_id) for card_id in self.fire[:-1]) + "\n",
                encoding="utf-8",
            )
            (root / "malformed.csv").write_text(
                "not-a-card-id\n",
                encoding="utf-8",
            )

            library = load_validated_deck_library(root, self.cards)

        self.assertEqual(library.discovered_csv_count, 3)
        self.assertEqual(library.loaded_count, 1)
        self.assertEqual(library.skipped_count, 2)
        self.assertEqual(library[0][3], "valid")
        diagnostics = {
            Path(item.path).stem: item
            for item in library.skipped
        }
        self.assertEqual(diagnostics["malformed"].stage, "parse")
        self.assertEqual(
            diagnostics["malformed"].reason_codes,
            ("deck_csv_parse_error",),
        )
        self.assertEqual(diagnostics["invalid"].stage, "validation")
        self.assertEqual(
            diagnostics["invalid"].reason_codes,
            ("wrong_card_count",),
        )

    def test_real_catalog_rare_reveal_concentrates_exact_lists(self) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        prior = build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
            definitions=self.cards,
        )
        assert prior.catalog_profiles is not None
        frequencies = prior.catalog_profiles.card_document_frequency
        rare_card = min(
            card_id
            for card_id, frequency in frequencies.items()
            if 2 <= frequency <= 4 and self.cards[card_id].is_pokemon
        )
        common_card = max(frequencies, key=frequencies.get)
        parsed = self._parsed_with_opponent_discards(common_card, rare_card)
        assert parsed.snapshot is not None

        compatible_prior = sum(
            item.prior_weight
            for item in prior.hypotheses
            if common_card in item.deck and rare_card in item.deck
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "real-catalog-staged-reveal"
            ),
        )
        compatible_posterior = sum(
            belief.posterior_weights[item.hypothesis_id]
            for item in belief.opponent_list_hypotheses
            if item.is_catalog_exact_list
        )
        materialized_open = sum(
            belief.posterior_weights[item.hypothesis_id]
            for item in belief.opponent_list_hypotheses
            if item.is_open_world_residual
        )

        self.assertLess(compatible_prior, 0.05)
        self.assertGreater(compatible_posterior, 0.75)
        self.assertGreater(compatible_posterior, compatible_prior * 10)
        self.assertLess(belief.summary.open_world_probability, 0.25)
        self.assertAlmostEqual(
            materialized_open + belief.unresolved_open_world_probability,
            belief.summary.open_world_probability,
        )
        self.assertAlmostEqual(
            sum(belief.posterior_weights.values())
            + belief.unresolved_open_world_probability,
            1.0,
        )

    def test_real_catalog_open_world_likelihood_handles_common_tech_and_absent(
        self,
    ) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        prior = build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
            definitions=self.cards,
        )
        assert prior.catalog_profiles is not None
        frequencies = prior.catalog_profiles.card_document_frequency
        common_card = max(frequencies, key=frequencies.get)
        tech_card = min(
            card_id for card_id, frequency in frequencies.items()
            if frequency == 1
        )
        absent_card = min(
            card_id
            for card_id in self.cards
            if card_id not in frequencies
        )

        def conditioned(card_id: int):
            parsed = self._parsed_with_opponent_discards(card_id)
            assert parsed.snapshot is not None
            return condition_belief(
                snapshot=parsed.snapshot,
                own_deck=self.fire,
                own_player=PlayerIndex.PLAYER_0,
                prior=prior,
                public_knowledge=PublicKnowledgeState.empty(
                    f"real-catalog-reveal-{card_id}"
                ),
            )

        common = conditioned(common_card)
        tech = conditioned(tech_card)
        absent = conditioned(absent_card)

        self.assertLess(
            abs(common.summary.open_world_probability - OPEN_WORLD_PRIOR_MASS),
            0.025,
        )
        self.assertGreater(
            tech.summary.open_world_probability,
            OPEN_WORLD_PRIOR_MASS,
        )
        self.assertLess(tech.summary.open_world_probability, 0.75)
        self.assertAlmostEqual(absent.summary.open_world_probability, 1.0)
        self.assertFalse(
            any(
                item.is_catalog_exact_list
                for item in absent.opponent_list_hypotheses
            )
        )
        for belief in (common, tech, absent):
            materialized = sum(
                belief.posterior_weights[item.hypothesis_id]
                for item in belief.opponent_list_hypotheses
                if item.is_open_world_residual
            )
            self.assertAlmostEqual(
                materialized + belief.unresolved_open_world_probability,
                belief.summary.open_world_probability,
            )
            self.assertTrue(belief.open_world_likelihood_terms)
        self.assertEqual(
            {term.name for term in common.open_world_likelihood_terms},
            {"open_world_generic_card_neutral"},
        )
        for belief in (tech, absent):
            self.assertEqual(
                {term.name for term in belief.open_world_likelihood_terms},
                {"open_world_card_document_frequency"},
            )

    def test_repaired_open_world_profile_is_rebuilt_from_repaired_contents(
        self,
    ) -> None:
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "catalog", "fire"),),
            unknown_mass=1.0,
            definitions=self.cards,
        )
        assert prior.catalog_profiles is not None
        donor = prior.hypotheses[0]
        donor_profile = prior.catalog_profiles.profile_for(
            donor.deck_fingerprint
        )
        assert donor_profile is not None
        donor_cards = set(donor.deck)
        replacements = tuple(
            card_id
            for card_id in sorted(self.cards)
            if card_id not in donor_cards
        )[:54]
        self.assertEqual(len(replacements), 54)
        parsed = self._parsed_with_opponent_discards(*replacements)
        assert parsed.snapshot is not None

        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "repaired-profile-content-derived"
            ),
        )
        residual = next(
            item
            for item in belief.opponent_list_hypotheses
            if item.is_open_world_residual
        )
        repaired_profile = belief.hypothesis_profiles[residual.hypothesis_id]

        self.assertEqual(
            repaired_profile.deck_fingerprint,
            residual.deck_fingerprint,
        )
        self.assertNotEqual(
            repaired_profile.archetype_id,
            donor_profile.archetype_id,
        )
        self.assertTrue(residual.unknown_component)
        self.assertEqual(
            sum(
                belief.posterior_weights[item.hypothesis_id]
                for item in belief.opponent_list_hypotheses
                if item.is_catalog_exact_list
            ),
            0.0,
        )

    def test_tournament_profiles_cluster_hand_checked_core_variants(self) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        prior = build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
            definitions=self.cards,
        )
        assert prior.catalog_profiles is not None
        profiles_by_label = {
            hypothesis.label: prior.catalog_profiles.profile_for(
                hypothesis.deck_fingerprint
            )
            for hypothesis in prior.hypotheses
        }
        self.assertTrue(all(profiles_by_label.values()))
        dragapult = tuple(
            profile
            for label, profile in profiles_by_label.items()
            if "dragapult" in label
        )
        archaludon = tuple(
            profile
            for label, profile in profiles_by_label.items()
            if "archaludon" in label
        )
        alakazam = tuple(
            profile
            for label, profile in profiles_by_label.items()
            if "alakazam" in label
        )
        farigiraf_milotic = profiles_by_label["110_farigiraf-milotic"]
        farigiraf_variant = profiles_by_label["085_farigiraf-ex"]
        basic_box = profiles_by_label["022_basic-box-m"]

        self.assertEqual(len(dragapult), 7)
        self.assertEqual(
            {profile.family_id for profile in dragapult},
            {"family:spread-pressure"},
        )
        self.assertEqual(len({profile.archetype_id for profile in dragapult}), 1)
        self.assertGreater(len({profile.package_ids for profile in dragapult}), 1)
        self.assertTrue(
            all(
                any(
                    package.startswith("package:trainer:")
                    for package in profile.package_ids
                )
                for profile in dragapult
            )
        )
        self.assertTrue(
            all(
                any(
                    package.startswith("package:energy:")
                    for package in profile.package_ids
                )
                for profile in dragapult
            )
        )
        self.assertEqual(len(archaludon), 3)
        self.assertEqual(len({profile.archetype_id for profile in archaludon}), 1)
        self.assertNotEqual(
            dragapult[0].archetype_id,
            archaludon[0].archetype_id,
        )
        self.assertEqual(len(alakazam), 2)
        self.assertEqual(
            {profile.primary_attacker_ids[0] for profile in alakazam},
            {743},
        )
        # These two lists both contain Alakazam but expose different committed
        # secondary cores.  Conservatively keeping them separate is safer than
        # collapsing unrelated lists around one shared attacker.
        self.assertEqual(len({profile.archetype_id for profile in alakazam}), 2)
        self.assertIn(
            "farigiraf-ex-milotic-ex",
            farigiraf_milotic.archetype_id,
        )
        self.assertNotEqual(
            farigiraf_milotic.archetype_id,
            farigiraf_variant.archetype_id,
        )
        # The supported core is 2-prize Teal Mask Ogerpon ex.  Singleton
        # 3-prize Mega Kangaskhan ex remains in the whole-deck signature but
        # must not redefine the attacker-scoped family prize plan.
        self.assertEqual(basic_box.family_id, "family:multi-prize-basic")
        self.assertIn("mixed-energy-supply", basic_box.secondary_affinities)
        self.assertFalse(
            any(package.endswith("-engine") for package in basic_box.package_ids)
        )
        self.assertGreater(
            len(
                {
                    profile.archetype_id
                    for profile in profiles_by_label.values()
                }
            ),
            1,
        )

    def test_tournament_profiles_do_not_merge_generic_attacker_shells(self) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )

        def profiles_for(entries):
            prior = build_opponent_prior(
                unknown_library=entries,
                unknown_mass=1.0,
                definitions=self.cards,
            )
            assert prior.catalog_profiles is not None
            return {
                hypothesis.label: prior.catalog_profiles.profile_for(
                    hypothesis.deck_fingerprint
                )
                for hypothesis in prior.hypotheses
            }

        profiles = profiles_for(library)
        generic_shell_groups = (
            (
                "022_basic-box-m",
                "028_clefairy-ogerpon",
                "061_dudunsparce-control",
                "115_okidogi-ex",
                "127_raging-bolt-ex",
            ),
            (
                "048_froslass-munkidori",
                "084_mega-lopunny-ex",
                "103_milotic-ex",
                "117_scovillain-ex",
            ),
            (
                "005_alakazam-dudunsparce",
                "076_lillie-clefairy",
                "129_seaking-pre",
            ),
            (
                "020_slowking-scr",
                "041_mega-froslass-ex",
                "085_farigiraf-ex",
                "121_flygon-ex-ssp",
            ),
        )
        for labels in generic_shell_groups:
            archetypes = {profiles[label].archetype_id for label in labels}
            self.assertEqual(len(archetypes), len(labels))

        reordered = profiles_for(tuple(reversed(library)))
        self.assertEqual(
            {
                label: profile.archetype_id
                for label, profile in profiles.items()
            },
            {
                label: profile.archetype_id
                for label, profile in reordered.items()
            },
        )

    def test_tournament_core_audit_filters_support_and_keeps_scaling(self) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        prior = build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
            definitions=self.cards,
        )
        assert prior.catalog_profiles is not None
        profiles = {
            hypothesis.label: prior.catalog_profiles.profile_for(
                hypothesis.deck_fingerprint
            )
            for hypothesis in prior.hypotheses
        }

        def primary_names(label: str) -> tuple[str, ...]:
            return tuple(
                self.cards[card_id].name
                for card_id in profiles[label].primary_attacker_ids
            )

        self.assertNotEqual(primary_names("038_tera-box")[0], "Noctowl")
        self.assertEqual(
            primary_names("105_hydrapple-ogerpon")[:2],
            ("Hydrapple ex", "Teal Mask Ogerpon ex"),
        )
        self.assertEqual(
            primary_names("071_blaziken-ex-jtg")[0],
            "Blaziken ex",
        )
        self.assertEqual(
            primary_names("078_heatran-metang")[0],
            "Heatran",
        )
        self.assertIn(
            "Raging Bolt ex",
            primary_names("127_raging-bolt-ex"),
        )
        self.assertIn(
            "Raging Bolt ex",
            tuple(
                self.cards[card_id].name
                for card_id in profiles[
                    "127_raging-bolt-ex"
                ].strategic_core_attacker_ids
            ),
        )

        # A repeated high-damage anchor must not erase an independently
        # supported second plan, while an incomplete evolution line cannot
        # become the shared core from copy count alone.
        distinct_archetype_pairs = (
            ("043_yanmega-ex", "127_raging-bolt-ex"),
            ("064_iono-bellibolt", "083_reging-bolt-bellibolt"),
            ("036_mega-starmie-ex", "100_mega-manectric-ex-meg"),
            ("071_blaziken-ex-jtg", "056_mega-dragonite-ex"),
            ("071_blaziken-ex-jtg", "108_greninja-blaziken"),
            ("071_blaziken-ex-jtg", "094_slaking-ex"),
            ("051_hydreigon-ex", "097_tyranitar-jtg"),
        )
        for left, right in distinct_archetype_pairs:
            self.assertNotEqual(
                profiles[left].archetype_id,
                profiles[right].archetype_id,
            )

        # Parent archetypes may be shared, but committed engines cannot be
        # treated as one representative response stratum.
        self.assertNotEqual(
            _response_profile_key(
                profiles["109_dragapult-iron-thorns"],
                definitions=self.cards,
            ),
            _response_profile_key(
                profiles["126_dragapult-zoroark"],
                definitions=self.cards,
            ),
        )
        self.assertNotEqual(
            _response_profile_key(
                profiles["014_grimmsnarl-froslass"],
                definitions=self.cards,
            ),
            _response_profile_key(
                profiles["089_blissey-ex"],
                definitions=self.cards,
            ),
        )

    def test_attack_energy_matching_consumes_physical_sources(self) -> None:
        mixed_cost = AttackDefinition(
            name="Mixed",
            cost="{R}{W}{C}",
            damage="180",
            effect="",
            cost_types=(
                EnergyType.FIRE,
                EnergyType.WATER,
                EnergyType.COLORLESS,
            ),
        )
        repeated_cost = replace(
            mixed_cost,
            name="Repeated",
            cost="{R}{R}",
            cost_types=(EnergyType.FIRE, EnergyType.FIRE),
        )

        self.assertFalse(
            _attack_energy_is_supplied(
                mixed_cost,
                (EnergyType.FIRE, EnergyType.FIRE, EnergyType.COLORLESS),
            )
        )
        self.assertTrue(
            _attack_energy_is_supplied(
                mixed_cost,
                (EnergyType.FIRE, EnergyType.WATER, EnergyType.COLORLESS),
            )
        )
        self.assertFalse(
            _attack_energy_is_supplied(
                repeated_cost,
                (EnergyType.FIRE, EnergyType.COLORLESS),
            )
        )
        self.assertTrue(
            _attack_energy_is_supplied(
                repeated_cost,
                (EnergyType.FIRE, EnergyType.ANY),
            )
        )

        conditional_special_ids = tuple(
            card_id
            for card_id, card in self.cards.items()
            if card.is_special_energy
            and card.energy_type
            in {EnergyType.ANY, EnergyType.PSYCHIC_DARKNESS}
        )
        self.assertTrue(conditional_special_ids)
        self.assertEqual(
            _physical_energy_sources(
                Counter(conditional_special_ids),
                self.cards,
            ),
            (EnergyType.COLORLESS,) * len(conditional_special_ids),
        )

    def test_open_world_witness_cap_leaves_omitted_donor_mass_unresolved(
        self,
    ) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )[:12]
        catalog_cards = {
            card_id for deck, *_ in library for card_id in deck
        }
        absent_card_id = next(
            card_id
            for card_id, card in sorted(self.cards.items())
            if card.can_be_pokemon_in_play and card_id not in catalog_cards
        )
        parsed = self._parsed_with_opponent_discards(absent_card_id)
        assert parsed.snapshot is not None

        def conditioned(entries):
            prior = build_opponent_prior(
                unknown_library=entries,
                unknown_mass=1.0,
                definitions=self.cards,
            )
            return condition_belief(
                snapshot=parsed.snapshot,
                own_deck=self.fire,
                own_player=PlayerIndex.PLAYER_0,
                prior=prior,
                public_knowledge=PublicKnowledgeState.empty(
                    "many-open-world-donors"
                ),
            )

        belief = conditioned(library)
        reordered = conditioned(tuple(reversed(library)))
        exact_fingerprints = {
            hypothesis.deck_fingerprint
            for hypothesis in build_opponent_prior(
                unknown_library=library,
                unknown_mass=1.0,
                definitions=self.cards,
            ).hypotheses
        }
        residuals = tuple(
            item
            for item in belief.opponent_list_hypotheses
            if item.is_open_world_residual
        )
        materialized = sum(
            belief.posterior_weights[item.hypothesis_id]
            for item in residuals
        )

        self.assertEqual(len(residuals), 4)
        self.assertTrue(
            {
                item.deck_fingerprint for item in residuals
            }.isdisjoint(exact_fingerprints)
        )
        self.assertLessEqual(materialized, 4 / 12 + 1e-12)
        self.assertGreaterEqual(
            belief.unresolved_open_world_probability,
            8 / 12 - 1e-12,
        )
        self.assertAlmostEqual(
            materialized + belief.unresolved_open_world_probability,
            belief.summary.open_world_probability,
        )
        self.assertEqual(
            {
                item.deck_fingerprint
                for item in residuals
            },
            {
                item.deck_fingerprint
                for item in reordered.opponent_list_hypotheses
                if item.is_open_world_residual
            },
        )
        self.assertAlmostEqual(
            belief.unresolved_open_world_probability,
            reordered.unresolved_open_world_probability,
        )

    def test_energy_packages_distinguish_supply_from_an_engine(self) -> None:
        library = load_validated_deck_library(
            ROOT / "configs" / "decks" / "tournaments",
            self.cards,
        )
        prior = build_opponent_prior(
            unknown_library=library,
            unknown_mass=1.0,
            definitions=self.cards,
        )
        assert prior.catalog_profiles is not None
        profiles = {
            hypothesis.label: prior.catalog_profiles.profile_for(
                hypothesis.deck_fingerprint
            )
            for hypothesis in prior.hypotheses
        }
        ordinary = build_deck_variant_profile(
            self.fire,
            self.cards,
            deck_fingerprint="ordinary-basic-energy",
        )
        acceleration = profiles["127_raging-bolt-ex"]
        special = profiles["110_farigiraf-milotic"]
        mixed_without_acceleration = profiles[
            "063_mega-froslass-dudunsparce"
        ]
        opponent_energy_movement = profiles["061_dudunsparce-control"]
        attack_cost_reducer = profiles["049_hop-zacian"]

        self.assertIn("energy:R", ordinary.secondary_affinities)
        self.assertFalse(
            any(
                package.startswith("package:energy:")
                for package in ordinary.package_ids
            )
        )
        self.assertTrue(
            any(
                package.startswith("package:energy:acceleration:")
                for package in acceleration.package_ids
            )
        )
        self.assertTrue(
            any(
                package.startswith("package:energy:special:")
                for package in special.package_ids
            )
        )
        self.assertIn(
            "mixed-energy-supply",
            mixed_without_acceleration.secondary_affinities,
        )
        self.assertFalse(
            any(
                package.startswith("package:energy:acceleration:")
                for package in mixed_without_acceleration.package_ids
            )
        )
        package_schema = re.compile(
            r"package:(?:pokemon|trainer):[a-z_]+:[0-9a-f]{10}"
            r"|package:energy:(?:acceleration|special):[0-9a-f]{10}"
        )
        self.assertTrue(
            all(
                package_schema.fullmatch(package)
                for profile in profiles.values()
                for package in profile.package_ids
            )
        )
        for non_engine in (
            opponent_energy_movement,
            attack_cost_reducer,
        ):
            self.assertFalse(
                any(
                    "energy_acceleration" in package
                    or package.startswith(
                        "package:energy:acceleration:"
                    )
                    for package in non_engine.package_ids
                )
            )

    def test_duplicate_multisets_merge_independent_of_csv_order(self) -> None:
        prior = build_opponent_prior(
            unknown_library=(
                (self.fire, 1.0, "one.csv", "one"),
                (tuple(reversed(self.fire)), 3.0, "two.csv", "two"),
            ),
            unknown_mass=1.0,
            open_world_prior_mass=0.0,
        )

        self.assertEqual(len(prior.hypotheses), 1)
        self.assertAlmostEqual(prior.hypotheses[0].prior_weight, 1.0)
        self.assertEqual(prior.hypotheses[0].source, "one.csv|two.csv")

    def test_catalog_reservoir_is_exact_and_rejected_mass_is_normalized_away(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            known_hypotheses=((self.fire, 1.0, "known", "fire"),),
            unknown_library=((self.grass, 1.0, "library", "grass"),),
            unknown_mass=0.25,
            open_world_prior_mass=0.0,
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

        self.assertTrue(
            all(not item.unknown_component for item in prior.hypotheses)
        )
        self.assertEqual(len(belief.opponent_list_hypotheses), 1)
        self.assertTrue(belief.is_supported)
        self.assertEqual(belief.unsupported_evidence, ())
        self.assertAlmostEqual(
            belief.summary.open_world_probability,
            0.0,
        )
        self.assertAlmostEqual(belief.summary.belief_health, 1.0)
        self.assertAlmostEqual(
            belief.summary.exact_list_concentration,
            1.0,
        )
        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=2,
        )
        self.assertTrue(batch.is_usable)
        self.assertAlmostEqual(batch.sample_weight, 1.0)
        self.assertAlmostEqual(batch.represented_mass, 1.0)
        self.assertAlmostEqual(batch.completed_mass, 1.0)
        self.assertAlmostEqual(
            sum(world.validation_mass for world in batch.worlds),
            1.0,
        )

    def test_eight_worlds_represent_a_broad_uniform_posterior(self) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        replacement_index = next(
            index
            for index, card_id in enumerate(self.fire)
            if card_id != 46
        )
        variants = []
        for index in range(16):
            deck = list(self.fire)
            deck[replacement_index] = 10_000 + index
            variants.append(
                (tuple(deck), 1.0, f"variant-{index}", f"variant-{index}")
            )
        prior = build_opponent_prior(
            unknown_library=tuple(variants),
            unknown_mass=1.0,
            open_world_prior_mass=0.0,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-broad-posterior"
            ),
        )

        self.assertEqual(len(belief.opponent_list_hypotheses), 16)
        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=8,
            seed=101,
        )

        self.assertTrue(batch.is_usable)
        self.assertEqual(len(batch.worlds), 8)
        self.assertEqual(
            len(
                {
                    world.opponent_deck_fingerprint
                    for world in batch.worlds
                }
            ),
            8,
        )
        self.assertTrue(
            all(
                abs(world.posterior_weight - 0.125) < 1e-12
                for world in batch.worlds
            )
        )
        self.assertAlmostEqual(batch.sample_weight, 1.0)
        self.assertAlmostEqual(batch.represented_mass, 0.5)
        self.assertAlmostEqual(batch.completed_mass, 0.5)
        self.assertAlmostEqual(
            sum(world.validation_mass for world in batch.worlds),
            0.5,
        )

    def test_capability_strata_preserve_material_posterior_families(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        # These swaps retain the same broad strategic signature: one Basic,
        # single-Prize Fire attacker with the same printed damage band.
        fire_variants = []
        for replacement in (39, 157, 169, 174):
            deck = list(self.fire)
            deck[deck.index(31)] = replacement
            fire_variants.append(tuple(deck))
        # Retain the publicly visible card while introducing a materially
        # different Grass package at one quarter of posterior mass.
        grass_variant = list(self.grass)
        grass_variant[
            next(
                index
                for index, card_id in enumerate(grass_variant)
                if card_id != 46
            )
        ] = 46
        prior = build_opponent_prior(
            unknown_library=(
                *(
                    (deck, 3.0, f"fire-{index}", f"fire-{index}")
                    for index, deck in enumerate(fire_variants)
                ),
                (tuple(grass_variant), 4.0, "grass", "grass"),
            ),
            unknown_mass=1.0,
            open_world_prior_mass=0.0,
            definitions=self.cards,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-capability-strata"
            ),
        )
        grass_fingerprint = next(
            item.deck_fingerprint
            for item in belief.opponent_list_hypotheses
            if item.label == "grass"
        )

        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=109,
            definitions=self.cards,
        )

        self.assertTrue(batch.is_usable)
        self.assertEqual(len(batch.worlds), 4)
        self.assertIn(grass_fingerprint, {
            world.opponent_deck_fingerprint for world in batch.worlds
        })
        capability_strata = batch.represented_capability_strata
        self.assertEqual(len(capability_strata), 2)
        self.assertEqual(
            {round(mass, 2) for _, mass in batch.capability_posterior_masses},
            {0.25, 0.75},
        )
        self.assertAlmostEqual(batch.capability_concentration, 0.75)
        self.assertAlmostEqual(batch.represented_mass, 1.0)
        self.assertAlmostEqual(batch.completed_mass, 1.0)
        self.assertAlmostEqual(
            batch.opponent_profile_validated_mass,
            0.4375,
        )
        self.assertTrue(
            all(world.capability_stratum for world in batch.worlds)
        )
        self.assertIn("capability_strata_available=2", batch.diagnostics)
        self.assertIn("capability_strata_selected=2", batch.diagnostics)
        self.assertIn("capability_strata_completed=2", batch.diagnostics)

    def test_selection_reserves_major_open_and_capability_stress_strata(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        grass_variant = list(self.grass)
        grass_variant[
            next(
                index
                for index, card_id in enumerate(grass_variant)
                if card_id != 46
            )
        ] = 46
        prior = build_opponent_prior(
            unknown_library=(
                (self.fire, 6.0, "fire", "fire"),
                (tuple(grass_variant), 3.0, "grass-tech", "grass-tech"),
                (self.grass, 1.0, "held-out", "held-out"),
            ),
            unknown_mass=1.0,
            definitions=self.cards,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("selection-reserves"),
        )
        context = WorldSelectionContext(
            baseline_candidate_id="baseline",
            relevant_capabilities=frozenset({"prevention", "mobility"}),
            irreversible=True,
            prize_relevant=True,
            opponent_dependent=True,
        )

        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=4,
            seed=211,
            definitions=self.cards,
            selection_context=context,
            major_archetype_threshold=0.4,
            open_world_threshold=0.05,
        )

        kinds = {world.selection_kind for world in batch.worlds}
        self.assertIn(WorldSelectionKind.MAJOR_ARCHETYPE, kinds)
        self.assertNotIn(WorldSelectionKind.OPEN_WORLD_WITNESS, kinds)
        self.assertIn(WorldSelectionKind.CAPABILITY_STRESS_TAIL, kinds)
        self.assertGreater(belief.unresolved_open_world_probability, 0.0)
        self.assertTrue(all(world.stratum_id for world in batch.worlds))
        self.assertTrue(all(world.selection_reason for world in batch.worlds))
        self.assertLess(batch.represented_mass, 1.0)
        self.assertLessEqual(
            sum(world.validation_mass for world in batch.worlds),
            batch.completed_mass,
        )

    def test_hidden_worlds_repeat_only_for_decision_relevant_zones(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            known_hypotheses=((self.fire, 3.0, "known", "known"),),
            unknown_library=((self.fire, 1.0, "library", "library"),),
            unknown_mass=0.25,
            open_world_prior_mass=0.0,
            definitions=self.cards,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("hidden-dependency"),
        )
        board_only = WorldSelectionContext(
            baseline_candidate_id="board-only",
        )
        deck_order = WorldSelectionContext(
            baseline_candidate_id="deck-order",
            hidden_zone_dependencies=frozenset({"deck_order"}),
        )

        collapsed = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=8,
            seed=223,
            definitions=self.cards,
            selection_context=board_only,
        )
        varied = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=8,
            seed=223,
            definitions=self.cards,
            selection_context=deck_order,
        )

        self.assertEqual(len(collapsed.worlds), 1)
        self.assertEqual(len(varied.worlds), 8)
        self.assertAlmostEqual(collapsed.represented_mass, 1.0)
        self.assertAlmostEqual(varied.represented_mass, 1.0)
        self.assertAlmostEqual(varied.sample_weight, 1.0)
        self.assertTrue(
            any(
                world.selection_kind
                == WorldSelectionKind.HIDDEN_STATE_VARIANT
                for world in varied.worlds
            )
        )

    def test_invalid_residual_strata_are_excluded_without_aborting_batch(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        invalid = list(self.grass)
        counts = Counter(invalid)
        over_limit = next(
            card_id
            for card_id, count in counts.items()
            if count == 4 and not self.cards[card_id].is_basic_energy
        )
        for _ in range(2):
            replaced = next(
                index
                for index, card_id in enumerate(invalid)
                if card_id != over_limit
                and not self.cards[card_id].is_basic_energy
            )
            invalid[replaced] = over_limit
        prior = build_opponent_prior(
            unknown_library=(
                (self.grass, 1.0, "valid", "valid"),
                (tuple(invalid), 1.0, "invalid", "invalid"),
            ),
            unknown_mass=1.0,
            open_world_prior_mass=OPEN_WORLD_PRIOR_MASS,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-invalid-residual"
            ),
        )

        batch = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=8,
            seed=1,
            definitions=self.cards,
        )

        self.assertTrue(batch.is_usable)
        self.assertEqual(len(batch.worlds), 4)
        self.assertEqual(batch.rejected_samples, 4)
        self.assertAlmostEqual(batch.represented_mass, 0.72)
        self.assertAlmostEqual(batch.completed_mass, 0.36)
        self.assertAlmostEqual(batch.sample_weight, 0.5)
        self.assertEqual(
            sum(
                item.startswith("open_world_residual_deck_invalid:")
                for item in batch.diagnostics
            ),
            1,
        )

    def test_residual_world_survives_profile_compilation_failure(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.grass, 1.0, "library", "grass"),),
            unknown_mass=1.0,
            open_world_prior_mass=OPEN_WORLD_PRIOR_MASS,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty(
                "match-profile-failure"
            ),
        )

        with patch(
            "pokemon_tcg_ai.search.worlds.build_deck_profile",
            side_effect=DeckProfileBuildError(("injected profile failure",)),
        ):
            batch = sample_determinized_worlds(
                parsed,
                belief=belief,
                controlled_player=PlayerIndex.PLAYER_0,
                world_count=4,
                seed=13,
                definitions=self.cards,
            )

        self.assertTrue(batch.is_usable)
        self.assertEqual(len(batch.worlds), 4)
        self.assertAlmostEqual(batch.sample_weight, 1.0)
        self.assertAlmostEqual(batch.represented_mass, 0.72)
        self.assertAlmostEqual(batch.completed_mass, 0.72)
        self.assertTrue(
            all(world.opponent_deck_profile is None for world in batch.worlds)
        )
        self.assertTrue(
            all(
                "open_world_residual_profile_unavailable:"
                "injected profile failure" in world.diagnostics
                for world in batch.worlds
            )
        )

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
