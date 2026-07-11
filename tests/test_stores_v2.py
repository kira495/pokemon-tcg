"""Trace v2 + game store tests: immutable records, join integrity (ADR-0008)."""

from __future__ import annotations

import shutil
import tempfile
import unittest
from pathlib import Path

from pokemon_tcg_ai.actions import ActionKind, ActionOption
from pokemon_tcg_ai.features_registry import FeatureVector
from pokemon_tcg_ai.policies import (
    ActionSelection,
    EncodedDecision,
    GameMetadata,
    SamplerInfo,
)

from research.stores.game_store import GameRecordV2, append_game, games_by_id, read_games
from research.stores.trace_v2 import TraceV2Writer, read_decisions, read_trace_v2


def _decision() -> EncodedDecision:
    options = tuple(
        ActionOption(index=i, kind=ActionKind.PLAY_CARD, raw={"cardId": i}, select_type=0, context=0, raw_type=7)
        for i in range(2)
    )
    vec = FeatureVector(("f1", "f2"), (1.0, 2.0))
    return EncodedDecision(
        state=vec,
        actions=(vec, vec),
        options=options,
        identity_digests=("aaaa", "bbbb"),
        context_key="main",
        max_count=1,
        min_count=0,
        seat=0,
        turn=5,
        active_player=0,
    )


def _selection() -> ActionSelection:
    return ActionSelection(
        indices=(1,),
        scores=(0.0, 1.0),
        probabilities=None,
        sampler=SamplerInfo(mode="stable", tie_group_size=1),
    )


class TraceV2Test(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.dir, ignore_errors=True))

    def test_writer_roundtrip(self) -> None:
        path = self.dir / "p0_trace_v2.jsonl.gz"
        writer = TraceV2Writer(path, "run:battle_0001", {"name": "lex", "version": "1"}, "fs-1")
        writer.on_game_start(GameMetadata(game_id="run:battle_0001", deck=(1, 2, 3)))
        writer.on_decision(_decision(), _selection(), {"type": 0, "context": 0, "max_count": 1}, 0, 1.5)
        writer.on_fallback("unparseable_observation")
        writer.close()

        records = list(read_trace_v2(path))
        self.assertEqual([r["record"] for r in records], ["game_start", "decision", "fallback"])
        self.assertEqual(writer.write_errors, 0)

        decisions = list(read_decisions(path))
        self.assertEqual(len(decisions), 1)
        decision = decisions[0]
        self.assertEqual(decision["state_features"], {"f1": 1.0, "f2": 2.0})
        self.assertEqual(len(decision["options"]), 2)
        self.assertEqual(decision["options"][1]["chosen"], True)
        self.assertEqual(decision["options"][0]["chosen"], False)
        self.assertEqual(decision["options"][0]["identity_digest"], "aaaa")
        self.assertEqual(decision["selection"]["sampler"]["mode"], "stable")
        self.assertEqual(decision["feature_set_id"], "fs-1")

    def test_writer_never_raises(self) -> None:
        # Point at an unwritable path: errors must be swallowed and counted.
        path = self.dir / "not_a_dir_file"
        path.write_text("occupied", encoding="utf-8")
        writer = TraceV2Writer(path / "trace.jsonl.gz", "g", {})
        writer.on_decision(_decision(), _selection(), {}, 0, 0.0)
        self.assertGreaterEqual(writer.write_errors, 1)


class GameStoreTest(unittest.TestCase):
    def setUp(self) -> None:
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(lambda: shutil.rmtree(self.dir, ignore_errors=True))

    def _record(self, game_id: str) -> GameRecordV2:
        return GameRecordV2(
            game_id=game_id,
            run_id="run",
            seats={"0": {"policy": "v1"}, "1": {"policy": "iono"}},
            rewards=(1, -1),
            winner="p0",
            winner_reason="reward",
        )

    def test_append_and_join(self) -> None:
        path = self.dir / "games.jsonl"
        append_game(path, self._record("run:battle_0001"))
        append_game(path, self._record("run:battle_0002"))
        games = list(read_games(path))
        self.assertEqual(len(games), 2)
        table = games_by_id(path)
        self.assertIn("run:battle_0001", table)
        self.assertEqual(table["run:battle_0002"]["winner"], "p0")

    def test_duplicate_game_id_rejected_at_join(self) -> None:
        path = self.dir / "games.jsonl"
        append_game(path, self._record("run:battle_0001"))
        append_game(path, self._record("run:battle_0001"))
        with self.assertRaises(ValueError):
            games_by_id(path)


if __name__ == "__main__":
    unittest.main()
