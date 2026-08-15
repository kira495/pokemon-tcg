"""Bit-exact parity for the vendored ``v1`` comparator.

The reference is branch ``v1``'s own legacy decision path — ``score_actions``
plus ``LexicographicPriorityPredictor``, sorted ``(score, -index)`` descending
and truncated to ``maxCount``.  It is deliberately *not* the ``action`` field
recorded in the fixtures: those were played by differently-tuned v1 variants
(the source replays are named ``v1_policy_convert`` and ``v1_policy_tuned``),
so the recorded choice is evidence of a real decision point, not of what the
frozen predictor would do there.

What this pins is the thing that can actually break: that routing main's
``ParsedObservation.raw`` through the adapter reproduces the historical agent
exactly, over every committed decision.
"""

from __future__ import annotations

import gzip
import json
import unittest
from pathlib import Path
from typing import Any, Iterator

from pokemon_tcg_ai.compat.v1.actions import parse_action_options
from pokemon_tcg_ai.compat.v1.card_db import load_card_db
from pokemon_tcg_ai.compat.v1.features_registry import load_vector_spec
from pokemon_tcg_ai.compat.v1.policy import LexicographicPriorityPredictor, score_actions
from pokemon_tcg_ai.compat.v1.state import parse_snapshot
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.policies.v1_lexicographic import (
    ACTION_FEATURES,
    PARITY_CARD_DB_SHA256,
    STATE_FEATURES,
    V1LexicographicPolicy,
    card_db_fingerprint,
    card_db_path,
)


FIXTURES = Path(__file__).resolve().parent / "fixtures"

#: Committed decision counts, asserted so a truncated fixture cannot quietly
#: shrink the evidence base.
EXPECTED_DECISIONS = {
    "v1_vs_dragapult_g2": 234,
    "v1_vs_mega_lucario_g1": 118,
}
EXPECTED_TOTAL = 352


def iter_fixture_decisions(path: Path) -> Iterator[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        for line in handle:
            record = json.loads(line)
            if "fixture_header" in record:
                continue
            yield record


def all_fixture_decisions() -> Iterator[tuple[str, dict[str, Any]]]:
    for path in sorted(FIXTURES.glob("*.jsonl.gz")):
        for record in iter_fixture_decisions(path):
            yield (path.name.split(".")[0], record)


class V1ParityTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls.path = card_db_path()
        cls.cards = load_card_db(cls.path)
        cls.vector_spec = load_vector_spec(STATE_FEATURES, ACTION_FEATURES)
        cls.predictor = LexicographicPriorityPredictor()

    def _policy(self) -> V1LexicographicPolicy:
        return V1LexicographicPolicy(deck=(), cards={}, seed=0, seat=0)

    def _legacy(self, obs: dict[str, Any]) -> list[int]:
        """Branch ``v1``'s pre-policies decision path, reproduced verbatim."""

        select = obs["select"]
        max_count = int(select["maxCount"])
        fallback = list(range(min(max_count, len(select.get("option") or ()))))
        snapshot = parse_snapshot(obs, self.cards)
        actions = parse_action_options(obs)
        if snapshot is None or not actions or max_count <= 0:
            return fallback
        rows = score_actions(
            snapshot, actions, self.cards, self.vector_spec, self.predictor
        )
        return [row.action.index for row in rows[:max_count]]

    def test_fixture_inventory(self) -> None:
        counts = {
            path.name.split(".")[0]: sum(1 for _ in iter_fixture_decisions(path))
            for path in sorted(FIXTURES.glob("*.jsonl.gz"))
        }
        self.assertEqual(counts, EXPECTED_DECISIONS)
        self.assertEqual(sum(counts.values()), EXPECTED_TOTAL)

    def test_card_db_fingerprint_is_the_pinned_one(self) -> None:
        self.assertEqual(card_db_fingerprint(self.path), PARITY_CARD_DB_SHA256)

    def test_selection_matches_legacy_on_every_decision(self) -> None:
        policy = self._policy()
        checked = 0
        for name, record in all_fixture_decisions():
            obs = record["obs"]
            with self.subTest(fixture=name, step=record.get("step")):
                parsed = parse_observation(obs)
                decision = policy.decide(parsed)
                self.assertFalse(
                    decision.diagnostics["fallback"],
                    f"comparator fell back: {decision.diagnostics.get('fallback_reason')}",
                )
                self.assertEqual(list(decision.selected_indices), self._legacy(obs))
            checked += 1
        self.assertEqual(checked, EXPECTED_TOTAL)

    def test_full_ranking_matches_legacy_order(self) -> None:
        """Beyond top-k: widen ``maxCount`` so the whole ordering is compared."""

        policy = self._policy()
        compared = 0
        for name, record in all_fixture_decisions():
            obs = record["obs"]
            select = dict(obs["select"])
            option_count = len(select.get("option") or ())
            if option_count < 2:
                continue
            select["maxCount"] = option_count
            widened = {"current": obs["current"], "select": select}
            with self.subTest(fixture=name, step=record.get("step")):
                decision = policy.decide(parse_observation(widened))
                self.assertEqual(
                    list(decision.selected_indices), self._legacy(widened)
                )
                # ranked_options is the same order, over every option.
                self.assertEqual(
                    [option.choice_index for option in decision.ranked_options],
                    list(decision.selected_indices),
                )
            compared += 1
        self.assertGreater(compared, 300)

    def test_ranking_prefix_is_the_selection(self) -> None:
        """The exposed ranking and the selector must not disagree."""

        policy = self._policy()
        for name, record in all_fixture_decisions():
            with self.subTest(fixture=name, step=record.get("step")):
                decision = policy.decide(parse_observation(record["obs"]))
                ranked = [option.choice_index for option in decision.ranked_options]
                self.assertEqual(
                    ranked[: len(decision.selected_indices)],
                    list(decision.selected_indices),
                )

    def test_fresh_instance_reproduces_choices(self) -> None:
        """Per-match instances must not carry state that changes decisions."""

        records = [record for _, record in all_fixture_decisions()][:40]
        first = [
            self._policy().decide(parse_observation(record["obs"])).selected_indices
            for record in records
        ]
        shared = self._policy()
        second = [
            shared.decide(parse_observation(record["obs"])).selected_indices
            for record in records
        ]
        self.assertEqual(first, second)


if __name__ == "__main__":
    unittest.main()
