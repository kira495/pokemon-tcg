from __future__ import annotations

import unittest

from pokemon_tcg_ai.cabt_protocol import AreaType
from pokemon_tcg_ai.models import (
    BadStatus,
    decode_player_index,
    EnergyType,
    PlayerIndex,
    SpecialConditions,
    StatusCondition,
    Zone,
    decode_dense_energy,
)


class SharedVocabularyTest(unittest.TestCase):
    def test_known_player_owners_are_typed_and_future_values_survive(
        self,
    ) -> None:
        self.assertEqual(
            decode_player_index(0),
            PlayerIndex.PLAYER_0,
        )
        self.assertEqual(
            decode_player_index(1),
            PlayerIndex.PLAYER_1,
        )
        self.assertEqual(decode_player_index(7), 7)

    def test_energy_round_trips_all_three_cabt_vocabularies(self) -> None:
        expected = (
            (EnergyType.COLORLESS, 0, 0),
            (EnergyType.GRASS, 1, 1),
            (EnergyType.FIRE, 2, 2),
            (EnergyType.WATER, 3, 4),
            (EnergyType.LIGHTNING, 4, 8),
            (EnergyType.PSYCHIC, 5, 16),
            (EnergyType.FIGHTING, 6, 32),
            (EnergyType.DARKNESS, 7, 64),
            (EnergyType.METAL, 8, 128),
            (EnergyType.DRAGON, 9, 256),
            (EnergyType.ANY, 10, 511),
            (EnergyType.PSYCHIC_DARKNESS, 11, 80),
        )
        for energy, dense_index, engine_mask in expected:
            with self.subTest(energy=energy):
                self.assertEqual(
                    EnergyType.from_symbol(energy.value),
                    energy,
                )
                self.assertEqual(
                    EnergyType.from_dense_index(dense_index),
                    energy,
                )
                self.assertEqual(
                    EnergyType.from_engine_mask(engine_mask),
                    energy,
                )
                self.assertEqual(energy.dense_index, dense_index)
                self.assertEqual(energy.engine_mask, engine_mask)

    def test_future_dense_energy_is_not_collapsed_to_unknown(self) -> None:
        self.assertEqual(EnergyType.from_dense_index(99), EnergyType.UNKNOWN)
        self.assertEqual(decode_dense_energy(99), 99)

    def test_zone_is_physical_and_does_not_contain_query_aggregates(self) -> None:
        mapping = {
            AreaType.DECK: Zone.DECK,
            AreaType.HAND: Zone.HAND,
            AreaType.DISCARD: Zone.DISCARD,
            AreaType.ACTIVE: Zone.ACTIVE,
            AreaType.BENCH: Zone.BENCH,
            AreaType.PRIZE: Zone.PRIZE,
            AreaType.STADIUM: Zone.STADIUM,
            AreaType.ENERGY: Zone.ENERGY,
            AreaType.TOOL: Zone.TOOL,
            AreaType.PRE_EVOLUTION: Zone.PRE_EVOLUTION,
            AreaType.LOOKING: Zone.LOOKING,
        }
        for area, zone in mapping.items():
            self.assertEqual(Zone.from_area(area), zone)
        self.assertEqual(Zone.from_area(AreaType.PLAYER), Zone.UNKNOWN)
        self.assertNotIn("in_play", {zone.value for zone in Zone})
        self.assertNotIn("lost", {zone.value for zone in Zone})

    def test_special_conditions_encode_the_legal_product_shape(self) -> None:
        conditions = SpecialConditions(
            bad_status=BadStatus.CONFUSED,
            poisoned=True,
            burned=True,
        )
        self.assertEqual(
            conditions.all,
            {
                StatusCondition.CONFUSED,
                StatusCondition.POISONED,
                StatusCondition.BURNED,
            },
        )


if __name__ == "__main__":
    unittest.main()
