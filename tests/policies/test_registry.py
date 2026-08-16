from __future__ import annotations

import unittest

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck, validate_deck
from pokemon_tcg_ai.policies.registry import (
    POLICY_REGISTRY,
    PROMOTED_POLICIES,
)


from tests import ROOT


class PolicyRegistryTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")

    def test_registry_contains_only_explicit_baselines_and_promotions(self) -> None:
        self.assertEqual(
            set(POLICY_REGISTRY),
            {
                "alakazam",
                "archaludon",
                "crustle",
                "dragapult",
                "first",
                "garchomp",
                "generic",
                "iono",
                "kiyotah_dragapult",
                "kiyotah_lucario",
                "library_out",
                "lucario",
                "abomasnow",
                "profiled",
                "random",
                "strategic",
                "strategic_ranker",
                "strategic_search",
                "v1_lexicographic",
            },
        )
        self.assertEqual(len(PROMOTED_POLICIES), 12)
        self.assertNotIn(
            "teacher_reference",
            {registration.status for registration in POLICY_REGISTRY.values()},
        )

    def test_every_promoted_source_exists(self) -> None:
        for registration in PROMOTED_POLICIES.values():
            with self.subTest(registration.key):
                self.assertTrue((ROOT / registration.source).is_dir())
                self.assertIn(
                    registration.fidelity,
                    {"full_canonical_port", "reviewed_strategy_port"},
                )

    def test_promoted_policies_have_valid_default_decks(self) -> None:
        for registration in PROMOTED_POLICIES.values():
            if registration.default_deck is None:
                self.assertEqual(registration.key, "generic")
                continue
            with self.subTest(registration.key):
                default_path = ROOT / registration.default_deck
                deck = load_deck(default_path)
                self.assertEqual(validate_deck(deck, self.cards), [])
                self.assertTrue(default_path.is_file())

    def test_strategy_profiles_only_reference_their_deck_and_attacks(self) -> None:
        for registration in PROMOTED_POLICIES.values():
            profile = getattr(registration.policy_type, "profile", None)
            if profile is None:
                continue
            assert registration.default_deck is not None
            with self.subTest(registration.key):
                deck_ids = set(load_deck(ROOT / registration.default_deck))
                configured_card_ids = (
                    set(profile.preferred_active)
                    | set(profile.preferred_bench)
                    | set(profile.card_priority)
                    | set(profile.play_priority)
                    | set(profile.attach_priority)
                    | set(profile.keep_priority)
                    | set(profile.attacker_ids)
                    | set(profile.setup_ids)
                    | set(profile.energy_card_ids)
                )
                self.assertLessEqual(configured_card_ids, deck_ids)
                attacker_attack_ids = {
                    attack.attack_id
                    for card_id in profile.attacker_ids
                    for attack in self.cards[card_id].attacks
                }
                self.assertLessEqual(
                    set(profile.attack_priority),
                    attacker_attack_ids,
                )

    def test_v1_comparator_is_registered_once_and_not_promoted(self) -> None:
        """One key for both branches, and never a promotion candidate.

        The frozen predictor is the same blob on ``v0-architecture-reset``, so
        a second alias would be the same agent under two names — two rows in
        every standings table and a skewed Bradley-Terry fit.  It also stays
        out of ``PROMOTED_POLICIES``: it is evidence to measure against, not a
        port of a reviewed notebook.
        """

        registration = POLICY_REGISTRY["v1_lexicographic"]
        self.assertEqual(registration.status, "comparator")
        self.assertEqual(registration.fidelity, "frozen_branch_agent")
        self.assertNotIn(registration.key, PROMOTED_POLICIES)
        self.assertEqual(
            registration.policy_type.__module__,
            "pokemon_tcg_ai.policies.v1_lexicographic",
        )
        aliases = [
            key
            for key, other in POLICY_REGISTRY.items()
            if other.policy_type is registration.policy_type
        ]
        self.assertEqual(aliases, ["v1_lexicographic"])

    def test_kiyotah_agents_are_ordinary_canonical_ports(self) -> None:
        expected = {
            "abomasnow",
            "iono",
            "kiyotah_dragapult",
            "kiyotah_lucario",
        }
        for key in expected:
            with self.subTest(key):
                registration = POLICY_REGISTRY[key]
                self.assertEqual(registration.status, "promoted")
                self.assertEqual(
                    registration.fidelity,
                    "reviewed_strategy_port",
                )
                self.assertEqual(
                    registration.policy_type.__module__,
                    "pokemon_tcg_ai.policies.archetype_notebooks",
                )
                self.assertTrue(
                    registration.source.startswith("notebook_splits/")
                )


if __name__ == "__main__":
    unittest.main()
