"""Split assignment + leakage tests (ADR-0010, addendum §5)."""

from __future__ import annotations

import unittest

from research.datasets.splits import (
    SplitConfig,
    assign_splits,
    check_leakage,
    split_dataset_rows,
    split_for_game,
)


def _game(game_id: str, p0=("v1", "configs/decks/fire_test.csv"),
          p1=("mega_lucario_ex", "kaggle_agents/mega_lucario_ex/deck.csv")) -> dict:
    return {
        "game_id": game_id,
        "seats": {
            "0": {"policy": p0[0], "deck_source": p0[1]},
            "1": {"policy": p1[0], "deck_source": p1[1]},
        },
    }


CONFIG = SplitConfig(
    val_fraction=0.2,
    locked_opponents=frozenset({"iono"}),
    validation_opponents=frozenset({"dragapult_ex"}),
    reserved_deck_families=frozenset({"water_vaporeon_ex_stage1_attacker"}),
)


class SplitRulesTest(unittest.TestCase):
    def test_locked_opponent_goes_to_test(self) -> None:
        game = _game("r:b1", p1=("iono", "kaggle_agents/iono/deck.csv"))
        self.assertEqual(split_for_game(game, CONFIG), "test")

    def test_reserved_deck_family_goes_to_test(self) -> None:
        game = _game(
            "r:b2",
            p0=("v1", "research/configs/decks/generated/quality/quality_08_water_vaporeon_ex_stage1_attacker.json"),
        )
        self.assertEqual(split_for_game(game, CONFIG), "test")

    def test_validation_opponent_goes_to_val(self) -> None:
        game = _game("r:b3", p1=("dragapult_ex", "kaggle_agents/dragapult_ex/deck.csv"))
        self.assertEqual(split_for_game(game, CONFIG), "val")

    def test_hash_split_is_deterministic_and_grouped(self) -> None:
        games = [_game(f"r:b{i}") for i in range(200)]
        assignment_a = assign_splits(games, CONFIG)
        assignment_b = assign_splits(games, CONFIG)
        self.assertEqual(assignment_a.by_game, assignment_b.by_game)
        fractions = sum(1 for split in assignment_a.by_game.values() if split == "val") / 200
        self.assertGreater(fractions, 0.10)
        self.assertLess(fractions, 0.35)

    def test_salt_changes_assignment(self) -> None:
        games = [_game(f"r:b{i}") for i in range(100)]
        alt = SplitConfig(
            val_fraction=0.2,
            locked_opponents=CONFIG.locked_opponents,
            validation_opponents=CONFIG.validation_opponents,
            reserved_deck_families=CONFIG.reserved_deck_families,
            salt="different",
        )
        a = assign_splits(games, CONFIG).by_game
        b = assign_splits(games, alt).by_game
        self.assertNotEqual(a, b)


class LeakageTest(unittest.TestCase):
    def test_clean_assignment_passes(self) -> None:
        games = [
            _game("r:b1"),
            _game("r:b2", p1=("iono", "kaggle_agents/iono/deck.csv")),
            _game("r:b3", p1=("dragapult_ex", "kaggle_agents/dragapult_ex/deck.csv")),
        ]
        assignment = assign_splits(games, CONFIG)
        check_leakage(games, assignment, CONFIG)  # must not raise

    def test_locked_opponent_in_train_is_caught(self) -> None:
        games = [_game("r:b1", p1=("iono", "kaggle_agents/iono/deck.csv"))]
        assignment = assign_splits(games, CONFIG)
        assignment.by_game["r:b1"] = "train"  # simulate a broken assignment
        with self.assertRaises(ValueError):
            check_leakage(games, assignment, CONFIG)

    def test_reserved_family_in_val_is_caught(self) -> None:
        games = [
            _game(
                "r:b1",
                p0=("v1", "research/configs/decks/generated/quality/quality_08_water_vaporeon_ex_stage1_attacker.json"),
            )
        ]
        assignment = assign_splits(games, CONFIG)
        assignment.by_game["r:b1"] = "val"
        with self.assertRaises(ValueError):
            check_leakage(games, assignment, CONFIG)

    def test_rows_follow_their_game(self) -> None:
        games = [_game("r:b1"), _game("r:b2", p1=("iono", "kaggle_agents/iono/deck.csv"))]
        assignment = assign_splits(games, CONFIG)
        rows = [
            {"decision_id": "r:b1:0:0", "game_id": "r:b1"},
            {"decision_id": "r:b1:1:0", "game_id": "r:b1"},
            {"decision_id": "r:b2:0:0", "game_id": "r:b2"},
        ]
        buckets = split_dataset_rows(rows, assignment)
        split_of_b1 = assignment.by_game["r:b1"]
        self.assertEqual(len(buckets[split_of_b1]), 2)
        self.assertEqual(len(buckets["test"]), 1)

    def test_unassigned_row_is_an_error(self) -> None:
        assignment = assign_splits([_game("r:b1")], CONFIG)
        with self.assertRaises(ValueError):
            split_dataset_rows([{"decision_id": "x", "game_id": "r:unknown"}], assignment)


class GridTest(unittest.TestCase):
    def test_generalization_grid_cells(self) -> None:
        games = [_game(f"r:b{i}") for i in range(50)]
        games.append(_game("r:locked", p1=("iono", "kaggle_agents/iono/deck.csv")))
        games.append(
            _game(
                "r:newdeck",
                p0=("v1", "research/configs/decks/generated/quality/quality_08_water_vaporeon_ex_stage1_attacker.json"),
            )
        )
        assignment = assign_splits(games, CONFIG)
        locked_cell = assignment.grid_cell(games[-2])
        newdeck_cell = assignment.grid_cell(games[-1])
        self.assertIn("unseen_opponents", locked_cell)
        self.assertIn("unseen_decks", newdeck_cell)
        # A train-composition game is known/known.
        train_game = next(
            game for game in games[:50]
            if assignment.by_game[game["game_id"]] == "train"
        )
        self.assertEqual(assignment.grid_cell(train_game), "known_decks/known_opponents")


if __name__ == "__main__":
    unittest.main()
