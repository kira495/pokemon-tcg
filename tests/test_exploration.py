"""Epsilon-exploration wrapper tests (flywheel_gen1)."""

from __future__ import annotations

import unittest

from pokemon_tcg_ai.actions import ActionKind, ActionOption
from pokemon_tcg_ai.features_registry import FeatureVector
from pokemon_tcg_ai.policies import EncodedDecision, GameMetadata
from pokemon_tcg_ai.policies.exploration import EpsilonExplorationPolicy
from pokemon_tcg_ai.policies.selection import ActionSelector, TIE_BREAK_CABT_INDEX


class _DescendingScorer:
    """Scores option i as (n-i): option 0 is always greedy-best."""

    name = "desc"
    version = "1.0.0"

    def score(self, enc: EncodedDecision) -> tuple[float, ...]:
        n = len(enc.options)
        return tuple(float(n - i) for i in range(n))


def _decision(n: int, context: str = "main", max_count: int = 1) -> EncodedDecision:
    options = tuple(
        ActionOption(index=i, kind=ActionKind.PLAY_CARD, raw={"i": i},
                     select_type=0, context=0, raw_type=7)
        for i in range(n)
    )
    fv = FeatureVector(("f",), (0.0,))
    return EncodedDecision(
        state=fv, actions=tuple(fv for _ in range(n)), options=options,
        identity_digests=tuple(f"d{i}" for i in range(n)),
        context_key=context, max_count=max_count, min_count=0, seat=0, turn=1,
    )


def _policy(eps: float, contexts=frozenset({"main"}), game="g") -> EpsilonExplorationPolicy:
    return EpsilonExplorationPolicy(
        _DescendingScorer(), ActionSelector(tie_break=TIE_BREAK_CABT_INDEX, seed_key=game),
        contexts, eps, game,
    )


class ExplorationTest(unittest.TestCase):
    def test_epsilon_zero_is_pure_greedy(self) -> None:
        p = _policy(0.0)
        for _ in range(20):
            sel = p.act(_decision(4))
            self.assertEqual(sel.indices, (0,))  # option 0 is greedy-best
            self.assertFalse(sel.annotations["explored"])
            self.assertEqual(sel.annotations["propensity"], 1.0)

    def test_epsilon_one_always_deviates_to_nongreedy(self) -> None:
        p = _policy(1.0)
        for _ in range(20):
            sel = p.act(_decision(4))
            self.assertNotEqual(sel.indices[0], 0)
            self.assertTrue(sel.annotations["explored"])
            self.assertEqual(sel.annotations["greedy_counterfactual_index"], 0)
            # Uniform over 3 non-greedy options.
            self.assertAlmostEqual(sel.annotations["propensity"], 1.0 / 3)

    def test_never_explores_forced_or_unrouted_or_multiselect(self) -> None:
        p = _policy(1.0, contexts=frozenset({"main"}))
        # Forced (n=1)
        self.assertFalse(p.act(_decision(1)).annotations["explored"])
        # Unrouted context
        self.assertFalse(p.act(_decision(4, context="choose_prize")).annotations["explored"])
        # Multi-select
        self.assertFalse(p.act(_decision(4, max_count=2)).annotations["explored"])

    def test_reproducible_per_game_seed(self) -> None:
        a = _policy(0.5, game="game_42")
        b = _policy(0.5, game="game_42")
        seq_a = [a.act(_decision(4)).indices[0] for _ in range(30)]
        seq_b = [b.act(_decision(4)).indices[0] for _ in range(30)]
        self.assertEqual(seq_a, seq_b)
        c = _policy(0.5, game="game_43")
        seq_c = [c.act(_decision(4)).indices[0] for _ in range(30)]
        self.assertNotEqual(seq_a, seq_c)

    def test_reset_reseeds_from_metadata_game_id(self) -> None:
        p = _policy(0.5, game="orig")
        first = [p.act(_decision(4)).indices[0] for _ in range(15)]
        p.reset(GameMetadata(game_id="orig", deck=()))
        again = [p.act(_decision(4)).indices[0] for _ in range(15)]
        self.assertEqual(first, again)

    def test_greedy_propensity_reflects_epsilon(self) -> None:
        p = _policy(0.25)
        # Force a greedy pick by exhausting exploration draws is nondeterministic;
        # instead check that whenever greedy, propensity = (1-eps)+eps/n.
        seen_greedy = False
        for _ in range(50):
            sel = p.act(_decision(4))
            if not sel.annotations["explored"]:
                seen_greedy = True
                self.assertAlmostEqual(sel.annotations["propensity"], 0.75 + 0.25 / 4)
        self.assertTrue(seen_greedy)


if __name__ == "__main__":
    unittest.main()
