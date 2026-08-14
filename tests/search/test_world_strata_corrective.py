from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.heuristics.knowledge import PublicKnowledgeState
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.search.deck_profiles import DeckVariantProfile
from pokemon_tcg_ai.search.posterior import (
    BeliefState,
    DeckHypothesis,
    build_opponent_prior,
    condition_belief,
)
from pokemon_tcg_ai.search.worlds import (
    WorldSelectionContext,
    _build_world_strata,
    _coarse_capability_payload,
    _response_profile_key,
    _selection_context_fingerprint,
    sample_determinized_worlds,
)
import pokemon_tcg_ai.search.worlds as worlds_module

import tests.heuristics.test_strategic_phase2 as phase2
from tests import ROOT


def _hypothesis(
    hypothesis_id: str,
    *,
    card_id: int,
) -> DeckHypothesis:
    return DeckHypothesis(
        hypothesis_id=hypothesis_id,
        deck=(card_id,) * 60,
        prior_weight=0.0,
        source=hypothesis_id,
        label=hypothesis_id,
        unknown_component=hypothesis_id.startswith("unknown-residual:"),
    )


def _profile(
    deck_fingerprint: str,
    *,
    archetype_id: str = "archetype:shared",
    packages: tuple[str, ...] = (),
    strengths: dict[str, float] | None = None,
    committed_evolution_line_ids: tuple[int, ...] = (1,),
) -> DeckVariantProfile:
    return DeckVariantProfile(
        deck_fingerprint=deck_fingerprint,
        family_id="family:shared",
        archetype_id=archetype_id,
        secondary_affinities=(),
        package_ids=tuple(sorted(packages)),
        primary_attacker_ids=(1,),
        backup_attacker_ids=(),
        strategic_core_attacker_ids=(1,),
        committed_evolution_line_ids=committed_evolution_line_ids,
        core_card_ids=(1,),
        energy_card_ids=(),
        evolution_card_ids=(),
        basic_pokemon_ids=(1,),
        role_capabilities=frozenset(),
        energy_types=frozenset(),
        primary_energy_types=frozenset(),
        prize_values=(1,),
        maximum_stage=0,
        primary_stage=0,
        damage_band=2,
        setup_turn_floor=1,
        capability_strengths=strengths or {},
        fingerprint=f"profile:{deck_fingerprint}",
    )


def _belief(
    hypotheses: tuple[DeckHypothesis, ...],
    *,
    weights: dict[str, float],
    profiles: dict[str, DeckVariantProfile],
) -> BeliefState:
    return BeliefState(
        evidence_fingerprint="evidence",
        prior_version="prior",
        opponent_list_hypotheses=hypotheses,
        rejected_hypotheses=(),
        posterior_weights=weights,
        own_hidden_zone_constraints=None,
        opponent_hidden_zone_constraints={},
        unsupported_evidence=(),
        effective_hypothesis_count=float(len(hypotheses)),
        total_component_effective_sample_size=float(len(hypotheses)),
        sampler_version="sampler",
        diagnostics=(),
        fingerprint="belief",
        hypothesis_profiles=profiles,
    )


def _strata_snapshot(belief: BeliefState, context: WorldSelectionContext | None):
    return tuple(
        (
            stratum.stratum_id,
            tuple(item.hypothesis_id for item in stratum.members),
            stratum.representative.hypothesis_id,
            stratum.represented_mass,
            stratum.validation_mass,
        )
        for stratum in _build_world_strata(
            belief,
            None,
            context=context,
        )
    )


class CorrectiveWorldStrataTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")

    def test_coarse_strata_reuse_filtered_energy_engine_semantics(
        self,
    ) -> None:
        tournament_decks = ROOT / "configs" / "decks" / "tournaments"

        def role_groups(label: str) -> frozenset[str]:
            deck = load_deck(tournament_decks / f"{label}.csv")
            self.assertEqual(len(deck), 60)
            payload = _coarse_capability_payload(deck, self.cards)
            self.assertIsInstance(payload, dict)
            return frozenset(payload["role_groups"])

        # Dudunsparce and Hop contain raw ontology matches from ordinary
        # Energy supply, opponent movement, or attack-cost discounts.  Coarse
        # unprofiled-world strata must reject those false engine signals.
        self.assertNotIn(
            "energy_acceleration",
            role_groups("061_dudunsparce-control"),
        )
        self.assertNotIn(
            "energy_acceleration",
            role_groups("049_hop-zacian"),
        )
        # Raging Bolt retains Yanmega ex, Teal Mask Ogerpon ex, Crispin, and
        # Energy Switch as genuine self-owned supply/movement mechanisms.
        self.assertIn(
            "energy_acceleration",
            role_groups("127_raging-bolt-ex"),
        )

    def test_structural_engines_split_without_generic_support_splitting(
        self,
    ) -> None:
        left = _hypothesis("left", card_id=1)
        support_variant = _hypothesis(
            "support-variant",
            card_id=2,
        )
        different_engine = _hypothesis(
            "different-engine",
            card_id=3,
        )
        left_profile = _profile(
            "deck-left",
            committed_evolution_line_ids=(1,),
        )
        profiles = {
            "left": left_profile,
            "support-variant": replace(
                _profile("deck-support"),
                committed_evolution_line_ids=(1, 99),
            ),
            "different-engine": replace(
                _profile(
                    "deck-engine",
                    committed_evolution_line_ids=(2,),
                ),
                primary_attacker_ids=(2,),
                strategic_core_attacker_ids=(2,),
                core_card_ids=(2,),
            ),
        }
        belief = _belief(
            (left, support_variant, different_engine),
            weights={
                "left": 0.4,
                "support-variant": 0.3,
                "different-engine": 0.3,
            },
            profiles=profiles,
        )

        strata = _build_world_strata(belief, None)

        self.assertEqual(len(strata), 2)
        self.assertIn(
            ("left", "support-variant"),
            tuple(
                tuple(item.hypothesis_id for item in stratum.members)
                for stratum in strata
            ),
        )

    def test_ordinary_response_packages_split_only_when_context_relevant(
        self,
    ) -> None:
        left = _hypothesis("left", card_id=1)
        right = _hypothesis("right", card_id=2)
        shared_high_impact = "package:trainer:control:shared0000"
        profiles = {
            "left": _profile(
                "deck-left",
                packages=(
                    shared_high_impact,
                    "package:trainer:recovery:left000000",
                ),
                strengths={"control": 0.75, "recovery": 0.5},
            ),
            "right": _profile(
                "deck-right",
                packages=(
                    shared_high_impact,
                    "package:trainer:recovery:right00000",
                ),
                strengths={"control": 0.75, "recovery": 0.5},
            ),
        }
        belief = _belief(
            (left, right),
            weights={"left": 0.5, "right": 0.5},
            profiles=profiles,
        )
        mobility_context = WorldSelectionContext(
            baseline_candidate_id="mobility-choice",
            relevant_capabilities=frozenset({"mobility"}),
        )
        recovery_context = WorldSelectionContext(
            baseline_candidate_id="recovery-choice",
            relevant_capabilities=frozenset({"recovery"}),
        )

        self.assertEqual(len(_build_world_strata(belief, None)), 1)
        self.assertEqual(
            len(_build_world_strata(belief, None, context=mobility_context)),
            1,
        )
        self.assertEqual(
            len(_build_world_strata(belief, None, context=recovery_context)),
            2,
        )

    def test_contextual_strength_band_separates_without_package_identity(
        self,
    ) -> None:
        left = _hypothesis("left", card_id=1)
        right = _hypothesis("right", card_id=2)
        profiles = {
            "left": _profile("deck-left", strengths={"recovery": 0.5}),
            "right": _profile("deck-right", strengths={"recovery": 0.75}),
        }
        belief = _belief(
            (left, right),
            weights={"left": 0.5, "right": 0.5},
            profiles=profiles,
        )
        context = WorldSelectionContext(
            baseline_candidate_id="recovery-choice",
            relevant_capabilities=frozenset({"recovery"}),
        )

        self.assertEqual(len(_build_world_strata(belief, None)), 1)
        self.assertEqual(
            len(_build_world_strata(belief, None, context=context)),
            2,
        )

    def test_high_impact_bands_and_committed_packages_are_static(
        self,
    ) -> None:
        left = _hypothesis("left", card_id=1)
        right = _hypothesis("right", card_id=2)

        band_belief = _belief(
            (left, right),
            weights={"left": 0.5, "right": 0.5},
            profiles={
                "left": _profile("deck-left", strengths={"control": 0.5}),
                "right": _profile(
                    "deck-right",
                    strengths={"control": 0.75},
                ),
            },
        )
        package_belief = _belief(
            (left, right),
            weights={"left": 0.5, "right": 0.5},
            profiles={
                "left": _profile(
                    "deck-left",
                    packages=("package:pokemon:control:left000000",),
                    strengths={"control": 0.75},
                ),
                "right": _profile(
                    "deck-right",
                    packages=("package:pokemon:control:right00000",),
                    strengths={"control": 0.75},
                ),
            },
        )

        self.assertEqual(len(_build_world_strata(band_belief, None)), 2)
        self.assertEqual(len(_build_world_strata(package_belief, None)), 2)
        self.assertEqual(
            len(
                _build_world_strata(
                    package_belief,
                    None,
                    context=WorldSelectionContext(
                        baseline_candidate_id="control-choice",
                        relevant_capabilities=frozenset({"control"}),
                    ),
                )
            ),
            2,
        )

    def test_profile_keys_are_computed_once_per_shared_profile(self) -> None:
        first = _hypothesis("first", card_id=1)
        duplicate = _hypothesis(
            "duplicate",
            card_id=1,
        )
        shared_profile = _profile(first.deck_fingerprint)
        belief = _belief(
            (first, duplicate),
            weights={"first": 0.6, "duplicate": 0.4},
            profiles={
                "first": shared_profile,
                "duplicate": shared_profile,
            },
        )

        with (
            patch.object(
                worlds_module,
                "capability_profile_key",
                wraps=worlds_module.capability_profile_key,
            ) as capability_key,
            patch.object(
                worlds_module,
                "_response_profile_key",
                wraps=worlds_module._response_profile_key,
            ) as response_key,
        ):
            (stratum,) = _build_world_strata(belief, None)

        self.assertEqual(capability_key.call_count, 1)
        self.assertEqual(response_key.call_count, 1)
        self.assertEqual(
            tuple(item.hypothesis_id for item in stratum.members),
            ("duplicate", "first"),
        )

    def test_response_key_canonicalizes_package_order(self) -> None:
        context = WorldSelectionContext(
            baseline_candidate_id="response-choice",
            relevant_capabilities=frozenset({"control", "recovery"}),
        )
        packages = (
            "package:trainer:control:control0000",
            "package:pokemon:recovery:recovery00",
            "package:trainer:draw_search:ignored000",
        )
        forward = _profile("deck-forward", packages=packages)
        reversed_profile = replace(
            forward,
            package_ids=tuple(reversed(packages)),
        )

        self.assertEqual(
            _response_profile_key(forward, context),
            _response_profile_key(reversed_profile, context),
        )

    def test_grouped_mass_validates_only_representative_fingerprint(self) -> None:
        first = _hypothesis("first", card_id=1)
        second = _hypothesis("second", card_id=2)
        duplicate = _hypothesis("duplicate", card_id=1)
        profiles = {
            item.hypothesis_id: _profile(item.deck_fingerprint)
            for item in (first, second, duplicate)
        }
        belief = _belief(
            (first, second, duplicate),
            weights={"first": 0.6, "second": 0.3, "duplicate": 0.1},
            profiles=profiles,
        )

        (stratum,) = _build_world_strata(belief, None)

        self.assertEqual(stratum.representative.hypothesis_id, "first")
        self.assertAlmostEqual(stratum.represented_mass, 1.0)
        self.assertAlmostEqual(stratum.validation_mass, 0.7)

    def test_open_world_atoms_and_unprofiled_fingerprints_stay_isolated(
        self,
    ) -> None:
        exact = _hypothesis("exact", card_id=1)
        residual_a = _hypothesis(
            "unknown-residual:a",
            card_id=1,
        )
        residual_b = _hypothesis(
            "unknown-residual:b",
            card_id=1,
        )
        profiled = _belief(
            (exact, residual_a, residual_b),
            weights={
                "exact": 0.8,
                "unknown-residual:a": 0.1,
                "unknown-residual:b": 0.1,
            },
            profiles={
                item.hypothesis_id: _profile(item.deck_fingerprint)
                for item in (exact, residual_a, residual_b)
            },
        )

        profiled_strata = _build_world_strata(profiled, None)
        residual_strata = tuple(
            item
            for item in profiled_strata
            if item.representative.is_open_world_residual
        )
        self.assertEqual(len(profiled_strata), 3)
        self.assertEqual(len(residual_strata), 2)
        self.assertTrue(
            all(item.validation_mass == 0.0 for item in residual_strata)
        )

        duplicate = _hypothesis(
            "duplicate",
            card_id=1,
        )
        distinct = _hypothesis(
            "distinct",
            card_id=2,
        )
        unprofiled = _belief(
            (exact, duplicate, distinct),
            weights={"exact": 0.4, "duplicate": 0.2, "distinct": 0.4},
            profiles={},
        )
        strata_without_definitions = _build_world_strata(unprofiled, None)
        self.assertEqual(len(strata_without_definitions), 3)
        self.assertTrue(
            all(len(item.members) == 1 for item in strata_without_definitions)
        )

    def test_context_identity_and_hypothesis_permutation_are_deterministic(
        self,
    ) -> None:
        left = _hypothesis("left", card_id=1)
        right = _hypothesis("right", card_id=2)
        profiles = {
            "left": _profile("deck-left"),
            "right": _profile("deck-right"),
        }
        weights = {"left": 0.5, "right": 0.5}
        context = WorldSelectionContext(baseline_candidate_id="candidate-a")
        other_context = WorldSelectionContext(
            baseline_candidate_id="candidate-b"
        )
        forward = _belief(
            (left, right),
            weights=weights,
            profiles=profiles,
        )
        reversed_belief = _belief(
            (right, left),
            weights=weights,
            profiles=profiles,
        )

        self.assertEqual(
            _strata_snapshot(forward, context),
            _strata_snapshot(reversed_belief, context),
        )
        self.assertNotEqual(
            _strata_snapshot(forward, context)[0][0],
            _strata_snapshot(forward, other_context)[0][0],
        )


class CorrectiveWorldBatchIdentityTest(unittest.TestCase):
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

    def test_unprofiled_lists_group_only_by_identical_fingerprint(self) -> None:
        first = DeckHypothesis(
            hypothesis_id="first",
            deck=self.fire,
            prior_weight=0.0,
            source="first",
            label="first",
            unknown_component=False,
        )
        duplicate = DeckHypothesis(
            hypothesis_id="duplicate",
            deck=self.fire,
            prior_weight=0.0,
            source="duplicate",
            label="duplicate",
            unknown_component=False,
        )
        distinct = DeckHypothesis(
            hypothesis_id="distinct",
            deck=self.grass,
            prior_weight=0.0,
            source="distinct",
            label="distinct",
            unknown_component=False,
        )
        belief = _belief(
            (first, duplicate, distinct),
            weights={"first": 0.4, "duplicate": 0.2, "distinct": 0.4},
            profiles={},
        )

        strata = _build_world_strata(belief, self.cards)

        self.assertEqual(len(strata), 2)
        grouped = next(item for item in strata if len(item.members) == 2)
        self.assertAlmostEqual(grouped.represented_mass, 0.6)
        self.assertAlmostEqual(grouped.validation_mass, 0.6)

    def test_deck_hypothesis_derives_blank_fingerprint_and_rejects_mismatch(
        self,
    ) -> None:
        derived = DeckHypothesis(
            hypothesis_id="derived",
            deck=self.fire,
            prior_weight=1.0,
            source="test",
            label="derived",
            unknown_component=False,
        )
        duplicate = DeckHypothesis(
            hypothesis_id="duplicate",
            deck=tuple(reversed(self.fire)),
            prior_weight=1.0,
            source="test",
            label="duplicate",
            unknown_component=False,
        )

        self.assertTrue(derived.deck_fingerprint)
        self.assertEqual(derived.deck_fingerprint, duplicate.deck_fingerprint)
        with self.assertRaisesRegex(ValueError, "does not match"):
            DeckHypothesis(
                hypothesis_id="mismatch",
                deck=self.fire,
                prior_weight=1.0,
                source="test",
                label="mismatch",
                unknown_component=False,
                deck_fingerprint="not-the-deck-hash",
            )

    def test_context_is_part_of_batch_and_evaluation_schedule_identity(
        self,
    ) -> None:
        parsed = self._parsed()
        assert parsed.snapshot is not None
        prior = build_opponent_prior(
            unknown_library=((self.fire, 1.0, "fire", "fire"),),
            unknown_mass=1.0,
            open_world_prior_mass=0.0,
            definitions=self.cards,
        )
        belief = condition_belief(
            snapshot=parsed.snapshot,
            own_deck=self.fire,
            own_player=PlayerIndex.PLAYER_0,
            prior=prior,
            public_knowledge=PublicKnowledgeState.empty("context-identity"),
        )
        first_context = WorldSelectionContext(
            baseline_candidate_id="candidate-a"
        )
        second_context = WorldSelectionContext(
            baseline_candidate_id="candidate-b"
        )

        first = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=1,
            seed=31,
            definitions=self.cards,
            selection_context=first_context,
        )
        repeated = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=1,
            seed=31,
            definitions=self.cards,
            selection_context=first_context,
        )
        second = sample_determinized_worlds(
            parsed,
            belief=belief,
            controlled_player=PlayerIndex.PLAYER_0,
            world_count=1,
            seed=31,
            definitions=self.cards,
            selection_context=second_context,
        )

        self.assertEqual(first.fingerprint, repeated.fingerprint)
        self.assertEqual(first.worlds, repeated.worlds)
        self.assertNotEqual(first.fingerprint, second.fingerprint)
        self.assertNotEqual(
            first.worlds[0].stratum_id,
            second.worlds[0].stratum_id,
        )
        self.assertNotEqual(
            first.worlds[0].evaluation_schedule_group,
            second.worlds[0].evaluation_schedule_group,
        )
        self.assertIn(
            "selection_context="
            + _selection_context_fingerprint(first_context),
            first.diagnostics,
        )


if __name__ == "__main__":
    unittest.main()
