"""Agent lifecycle: reset at deck selection, no cross-game state leakage
(addendum §10), fallback behavior, and trace hook wiring."""

from __future__ import annotations

import unittest
from pathlib import Path

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.features_registry import load_vector_spec
from pokemon_tcg_ai.policies import (
    ActionSelection,
    DecisionEncoder,
    GameMetadata,
    SamplerInfo,
    make_agent,
)

from .fixture_utils import all_fixture_decisions


ROOT = Path(__file__).resolve().parents[1]


class StatefulStubPolicy:
    """AgentPolicy stub that counts decisions and records resets."""

    def __init__(self) -> None:
        self.decision_ordinal = 0
        self.resets: list[GameMetadata] = []

    def reset(self, game_metadata: GameMetadata) -> None:
        self.decision_ordinal = 0
        self.resets.append(game_metadata)

    def act(self, enc) -> ActionSelection:
        self.decision_ordinal += 1
        return ActionSelection(
            indices=(enc.options[0].index,),
            scores=tuple(0.0 for _ in enc.options),
            probabilities=None,
            sampler=SamplerInfo(mode="stub"),
        )


class RecordingHook:
    def __init__(self) -> None:
        self.game_starts: list[GameMetadata] = []
        self.decisions: list[int] = []
        self.fallbacks: list[str] = []

    def on_game_start(self, metadata: GameMetadata) -> None:
        self.game_starts.append(metadata)

    def on_decision(self, enc, selection, select_header, decision_ordinal, timing_ms) -> None:
        self.decisions.append(decision_ordinal)

    def on_fallback(self, reason: str) -> None:
        self.fallbacks.append(reason)


class AgentLifecycleTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        vector_spec = load_vector_spec(
            ROOT / "configs" / "features" / "v1_state.txt",
            ROOT / "configs" / "features" / "v1_action.txt",
        )
        cls.encoder = DecisionEncoder(vector_spec, cards)
        cls.sample_obs = [dict(record["obs"]) for _, record in all_fixture_decisions()][:3]

    def test_state_cleared_at_second_deck_selection(self) -> None:
        policy = StatefulStubPolicy()
        hook = RecordingHook()
        deck = list(range(60))
        agent = make_agent(policy, self.encoder, deck, hook, game_id="g")

        self.assertEqual(agent({"select": None}), deck)   # game 1 start
        for obs in self.sample_obs:
            agent(obs)
        self.assertEqual(policy.decision_ordinal, len(self.sample_obs))

        self.assertEqual(agent({"select": None}), deck)   # game 2 start
        self.assertEqual(policy.decision_ordinal, 0, "state leaked across games")
        self.assertEqual(len(policy.resets), 2)
        self.assertEqual(len(hook.game_starts), 2)
        self.assertEqual(hook.game_starts[0].deck, tuple(deck))

    def test_decision_ordinals_restart_per_game(self) -> None:
        policy = StatefulStubPolicy()
        hook = RecordingHook()
        agent = make_agent(policy, self.encoder, [1] * 60, hook)

        agent({"select": None})
        for obs in self.sample_obs:
            agent(obs)
        agent({"select": None})
        for obs in self.sample_obs:
            agent(obs)
        self.assertEqual(hook.decisions, [0, 1, 2, 0, 1, 2])

    def test_fallback_on_unparseable_observation(self) -> None:
        policy = StatefulStubPolicy()
        hook = RecordingHook()
        agent = make_agent(policy, self.encoder, [1] * 60, hook)
        chosen = agent({"select": {"maxCount": 2, "option": [{}, {}, {}]}})
        self.assertEqual(chosen, [0, 1])
        self.assertEqual(hook.fallbacks, ["unparseable_observation"])

    def test_max_count_zero_returns_empty(self) -> None:
        policy = StatefulStubPolicy()
        agent = make_agent(policy, self.encoder, [1] * 60)
        self.assertEqual(agent({"select": {"maxCount": 0, "option": [{}]}}), [])


if __name__ == "__main__":
    unittest.main()
