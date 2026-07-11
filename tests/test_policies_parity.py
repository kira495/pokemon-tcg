"""Bit-exact parity: the new policies pipeline must reproduce the legacy v1
agent on every committed real decision (ADR-0003).

The legacy path is ``score_actions`` + ``LexicographicPriorityPredictor`` with
``sorted(key=(score, -index), reverse=True)`` and top-``maxCount`` selection.
The new path is DecisionEncoder -> LexicographicScoringPolicy ->
ActionSelector("cabt_index") via make_agent.
"""

from __future__ import annotations

import unittest
from pathlib import Path

from pokemon_tcg_ai.actions import parse_action_options
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.features_registry import load_vector_spec
from pokemon_tcg_ai.policies import (
    ActionSelector,
    DecisionEncoder,
    GameMetadata,
    LexicographicScoringPolicy,
    ScoredAgentPolicy,
    TIE_BREAK_CABT_INDEX,
    make_agent,
)
from pokemon_tcg_ai.policy import LexicographicPriorityPredictor, score_actions
from pokemon_tcg_ai.state import parse_snapshot

from .fixture_utils import all_fixture_decisions, fixture_paths


ROOT = Path(__file__).resolve().parents[1]


def _legacy_choice(obs: dict, cards, vector_spec, predictor) -> list[int] | None:
    """Replica of the legacy _builtin_v1_agent decision path (pre-policies)."""
    select = obs["select"]
    max_count = int(select["maxCount"])
    fallback = list(range(min(max_count, len(select.get("option") or ()))))
    snapshot = parse_snapshot(obs, cards)
    actions = parse_action_options(obs)
    if snapshot is None or not actions or max_count <= 0:
        return fallback
    rows = score_actions(snapshot, actions, cards, vector_spec, predictor)
    return [row.action.index for row in rows[:max_count]]


class PolicyParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        cls.vector_spec = load_vector_spec(
            ROOT / "configs" / "features" / "v1_state.txt",
            ROOT / "configs" / "features" / "v1_action.txt",
        )
        cls.predictor = LexicographicPriorityPredictor()
        cls.encoder = DecisionEncoder(cls.vector_spec, cls.cards)

    def test_fixtures_exist(self) -> None:
        self.assertGreaterEqual(len(fixture_paths()), 2, "committed decision fixtures missing")

    def test_new_path_matches_legacy_on_all_fixture_decisions(self) -> None:
        agent_policy = ScoredAgentPolicy(
            LexicographicScoringPolicy(self.predictor),
            ActionSelector(tie_break=TIE_BREAK_CABT_INDEX),
        )
        agent = make_agent(agent_policy, self.encoder, deck=[])

        checked = 0
        for fixture_name, record in all_fixture_decisions():
            obs = record["obs"]
            with self.subTest(fixture=fixture_name, step=record["step"], agent=record["agent_index"]):
                legacy = _legacy_choice(obs, self.cards, self.vector_spec, self.predictor)
                new = agent(dict(obs))
                self.assertEqual(new, legacy)
                checked += 1
        self.assertGreater(checked, 500)

    def test_full_ranking_matches_legacy_order(self) -> None:
        """Beyond top-k: the complete ranking must match, via maxCount=len."""
        agent_policy = ScoredAgentPolicy(
            LexicographicScoringPolicy(self.predictor),
            ActionSelector(tie_break=TIE_BREAK_CABT_INDEX),
        )
        agent = make_agent(agent_policy, self.encoder, deck=[])

        for fixture_name, record in all_fixture_decisions():
            obs = record["obs"]
            select = dict(obs["select"])
            option_count = len(select.get("option") or ())
            if option_count < 2:
                continue
            select["maxCount"] = option_count
            widened = {"current": obs["current"], "select": select}
            with self.subTest(fixture=fixture_name, step=record["step"], agent=record["agent_index"]):
                legacy = _legacy_choice(widened, self.cards, self.vector_spec, self.predictor)
                new = agent(dict(widened))
                self.assertEqual(new, legacy)

    def test_reset_does_not_change_choices(self) -> None:
        """Lifecycle resets between games must not affect per-decision output."""
        agent_policy = ScoredAgentPolicy(
            LexicographicScoringPolicy(self.predictor),
            ActionSelector(tie_break=TIE_BREAK_CABT_INDEX),
        )
        agent = make_agent(agent_policy, self.encoder, deck=[1] * 60)
        decisions = [record for _, record in all_fixture_decisions()][:20]
        first_pass = [agent(dict(record["obs"])) for record in decisions]
        agent_policy.reset(GameMetadata())
        second_pass = [agent(dict(record["obs"])) for record in decisions]
        self.assertEqual(first_pass, second_pass)


if __name__ == "__main__":
    unittest.main()
