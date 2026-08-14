from __future__ import annotations

import unittest
from collections import Counter
from dataclasses import replace

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck
from pokemon_tcg_ai.heuristics.contracts import MechanicRole
from pokemon_tcg_ai.search.deck_profiles import (
    _attack_roles,
    _best_compatible_attack,
    _has_energy_engine_semantics,
    _physical_energy_sources,
    _positive_roles,
    build_deck_variant_profile,
    catalog_capability_roles,
    capability_profile_distance,
    capability_profile_key,
)

from tests import ROOT


TOURNAMENT_DECKS = ROOT / "configs" / "decks" / "tournaments"


def _replace_cards(
    deck: list[int],
    *,
    remove: tuple[int, ...],
    add: tuple[int, ...],
) -> list[int]:
    if len(remove) != len(add):
        raise ValueError("deck perturbations must preserve card count")
    changed = list(deck)
    for card_id in remove:
        changed.remove(card_id)
    changed.extend(add)
    if len(changed) != 60:
        raise AssertionError("corrective profile fixtures must remain 60 cards")
    return changed


class DeckProfileCorrectiveTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")

    def _deck(self, label: str) -> list[int]:
        deck = load_deck(TOURNAMENT_DECKS / f"{label}.csv")
        self.assertEqual(len(deck), 60)
        return deck

    def _profile(self, label: str, deck: list[int] | None = None):
        return build_deck_variant_profile(
            self._deck(label) if deck is None else deck,
            self.cards,
            deck_fingerprint=label,
        )

    def _acceleration_copy_count(
        self,
        deck: list[int],
        *,
        filtered: bool,
    ) -> int:
        roles_for = catalog_capability_roles if filtered else _positive_roles
        return sum(
            copies
            for card_id, copies in Counter(deck).items()
            if MechanicRole.ENERGY_ACCELERATION
            in roles_for(self.cards[card_id])
        )

    def test_energy_acceleration_uses_one_semantic_filter_everywhere(
        self,
    ) -> None:
        dudunsparce = self._deck("061_dudunsparce-control")
        hop = self._deck("049_hop-zacian")
        raging_bolt = self._deck("127_raging-bolt-ex")

        # The raw ontology deliberately remains unchanged.  Catalog profiles
        # reject Energy cards, opponent movement, and attack-cost discounts.
        self.assertEqual(
            self._acceleration_copy_count(dudunsparce, filtered=False),
            10,
        )
        self.assertEqual(
            self._acceleration_copy_count(hop, filtered=False),
            8,
        )
        self.assertEqual(
            self._acceleration_copy_count(raging_bolt, filtered=False),
            9,
        )
        self.assertEqual(
            self._acceleration_copy_count(dudunsparce, filtered=True),
            0,
        )
        self.assertEqual(
            self._acceleration_copy_count(hop, filtered=True),
            0,
        )
        # Yanmega ex (2), Teal Mask Ogerpon ex (1), Crispin (3), and
        # Energy Switch (2) are four genuine mechanisms totaling eight copies.
        self.assertEqual(
            self._acceleration_copy_count(raging_bolt, filtered=True),
            8,
        )

        for rejected_id in (19, 44, 1161, 1168):
            self.assertFalse(
                _has_energy_engine_semantics(self.cards[rejected_id])
            )
        for retained_id in (96, 340, 710, 1116, 1198):
            self.assertTrue(
                _has_energy_engine_semantics(self.cards[retained_id])
            )
        self.assertIn(
            MechanicRole.ATTACK_DAMAGE,
            catalog_capability_roles(self.cards[44]),
        )
        self.assertNotIn(
            MechanicRole.ENERGY_ACCELERATION,
            catalog_capability_roles(self.cards[44]),
        )

        profiles = {
            label: self._profile(label)
            for label in (
                "061_dudunsparce-control",
                "049_hop-zacian",
                "127_raging-bolt-ex",
            )
        }
        for label in ("061_dudunsparce-control", "049_hop-zacian"):
            profile = profiles[label]
            self.assertNotIn(
                "energy_acceleration",
                profile.role_capabilities,
            )
            self.assertEqual(
                profile.capability_strengths.get(
                    "energy_acceleration",
                    0.0,
                ),
                0.0,
            )
            self.assertFalse(
                any(
                    "energy_acceleration" in package
                    for package in profile.package_ids
                )
            )

        genuine = profiles["127_raging-bolt-ex"]
        self.assertIn("energy_acceleration", genuine.role_capabilities)
        self.assertEqual(
            genuine.capability_strengths["energy_acceleration"],
            1.0,
        )
        self.assertTrue(
            any(
                "energy_acceleration" in package
                for package in genuine.package_ids
            )
        )

    def test_attack_scoped_roles_use_the_catalog_acceleration_filter(self) -> None:
        for card_id in (115, 686, 747):
            card = self.cards[card_id]
            self.assertNotIn(
                MechanicRole.ENERGY_ACCELERATION,
                catalog_capability_roles(card),
            )
            self.assertFalse(
                any(
                    MechanicRole.ENERGY_ACCELERATION
                    in _attack_roles(card, attack)
                    for attack in card.attacks
                ),
                card.name,
            )

        genuine = self.cards[340]
        self.assertTrue(
            any(
                MechanicRole.ENERGY_ACCELERATION
                in _attack_roles(genuine, attack)
                for attack in genuine.attacks
            )
        )

    def test_filtered_acceleration_propagates_to_keys_and_distance(self) -> None:
        profile = self._profile("061_dudunsparce-control")
        false_positive = replace(
            profile,
            capability_strengths={
                **dict(profile.capability_strengths),
                "energy_acceleration": 1.0,
            },
            fingerprint="synthetic-false-positive",
        )

        self.assertNotEqual(
            capability_profile_key(profile),
            capability_profile_key(false_positive),
        )
        # Energy acceleration is one of five threats, and threat distance is
        # one of four equally weighted profile-distance terms.
        self.assertAlmostEqual(
            capability_profile_distance(profile, false_positive),
            1.0 / 20.0,
        )

        genuine = self._profile("127_raging-bolt-ex")
        without_engine = replace(
            genuine,
            capability_strengths={
                **dict(genuine.capability_strengths),
                "energy_acceleration": 0.0,
            },
            fingerprint="synthetic-missing-engine",
        )
        self.assertNotEqual(
            capability_profile_key(genuine),
            capability_profile_key(without_engine),
        )
        self.assertAlmostEqual(
            capability_profile_distance(genuine, without_engine),
            1.0 / 20.0,
        )

    def test_singleton_high_damage_does_not_redefine_control_family(
        self,
    ) -> None:
        base_deck = self._deck("048_froslass-munkidori")
        with_ursaluna = _replace_cards(
            base_deck,
            remove=(1086,),  # one non-core Buddy-Buddy Poffin
            add=(44,),  # one 240-damage Bloodmoon Ursaluna ex
        )
        base = self._profile("froslass-base", base_deck)
        perturbed = self._profile("froslass-with-ursaluna", with_ursaluna)

        self.assertEqual(len(with_ursaluna), 60)
        self.assertEqual(base.family_id, "family:control")
        self.assertEqual(perturbed.family_id, base.family_id)
        # Whole-deck catalog facts still record the tech; only family inputs
        # are protected from its one-copy damage and prize contamination.
        self.assertGreater(perturbed.damage_band, base.damage_band)
        self.assertNotEqual(perturbed.prize_values, base.prize_values)

    def test_unsupported_evolution_does_not_redefine_basic_family(self) -> None:
        base_deck = self._deck("022_basic-box-m")
        with_blaziken = _replace_cards(
            base_deck,
            remove=(1094,),  # one non-core Bug Catching Set
            add=(326,),  # Blaziken ex requires Fire Energy
        )
        sources = _physical_energy_sources(
            Counter(with_blaziken),
            self.cards,
        )
        self.assertIsNone(
            _best_compatible_attack(
                card_id=326,
                card=self.cards[326],
                energy_sources=sources,
            )
        )

        base = self._profile("basic-box-base", base_deck)
        perturbed = self._profile("basic-box-with-blaziken", with_blaziken)
        self.assertEqual(len(with_blaziken), 60)
        self.assertEqual(perturbed.family_id, base.family_id)
        self.assertEqual(perturbed.archetype_id, base.archetype_id)
        self.assertTrue(base.family_id.endswith("-basic"))
        self.assertEqual(base.maximum_stage, 0)
        self.assertEqual(perturbed.maximum_stage, 2)

    def test_supported_two_two_line_can_change_family_and_core(self) -> None:
        base_deck = self._deck("022_basic-box-m")
        with_yanmega = _replace_cards(
            base_deck,
            remove=(1094, 1094, 1094, 1094),
            add=(339, 339, 340, 340),
        )
        sources = _physical_energy_sources(
            Counter(with_yanmega),
            self.cards,
        )
        self.assertIsNotNone(
            _best_compatible_attack(
                card_id=340,
                card=self.cards[340],
                energy_sources=sources,
            )
        )

        base = self._profile("basic-box-base", base_deck)
        perturbed = self._profile("basic-box-with-yanmega", with_yanmega)
        self.assertEqual(len(with_yanmega), 60)
        self.assertNotEqual(perturbed.family_id, base.family_id)
        self.assertNotEqual(perturbed.archetype_id, base.archetype_id)
        self.assertIn(340, perturbed.strategic_core_attacker_ids)
        self.assertTrue(perturbed.family_id.endswith("-evolution"))

    def test_whole_deck_control_threshold_uses_family_damage_guard(self) -> None:
        base_deck = self._deck("022_basic-box-m")
        control_shell = _replace_cards(
            base_deck,
            remove=(1094, 1094, 1094, 1094, 1116, 1116, 1116, 1116),
            add=(1081, 1081, 1081, 1081, 1120, 1120, 1120, 1120),
        )
        with_high_damage_tech = _replace_cards(
            control_shell,
            remove=(1182,),
            add=(44,),
        )
        hard_control_roles = frozenset(
            {
                MechanicRole.RESOURCE_DENIAL,
                MechanicRole.ATTACK_LOCK,
                MechanicRole.ABILITY_LOCK,
                MechanicRole.MOVEMENT_LOCK,
            }
        )
        hard_control_copies = sum(
            copies
            for card_id, copies in Counter(with_high_damage_tech).items()
            if (
                catalog_capability_roles(self.cards[card_id])
                & hard_control_roles
            )
        )

        profile = self._profile(
            "basic-box-control-shell",
            with_high_damage_tech,
        )
        self.assertEqual(len(with_high_damage_tech), 60)
        self.assertGreaterEqual(hard_control_copies, 8)
        self.assertEqual(profile.family_id, "family:control")
        self.assertEqual(profile.damage_band, 4)


if __name__ == "__main__":
    unittest.main()
