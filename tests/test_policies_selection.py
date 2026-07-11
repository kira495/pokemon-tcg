"""Selection, tie-breaking, and canonical identity tests (ADR-0004).

Includes a cross-process determinism check: ``"stable"`` and ``"seeded"``
orders must be identical in a fresh interpreter (Python's ``hash()`` is
process-salted for strings, which is exactly the bug class this pins down).
"""

from __future__ import annotations

import json
import subprocess
import sys
import unittest
from pathlib import Path

from pokemon_tcg_ai.actions import ActionKind, ActionOption
from pokemon_tcg_ai.features_registry import FeatureVector
from pokemon_tcg_ai.policies import (
    ActionSelector,
    EncodedDecision,
    TIE_BREAK_CABT_INDEX,
    TIE_BREAK_SEEDED,
    TIE_BREAK_STABLE,
    canonical_action_identity,
    identity_digest,
)


ROOT = Path(__file__).resolve().parents[1]


def _option(opt_index: int, kind: ActionKind = ActionKind.PLAY_CARD, **raw) -> ActionOption:
    return ActionOption(index=opt_index, kind=kind, raw=raw, select_type=0, context=0, raw_type=7)


def _empty_vector() -> FeatureVector:
    return FeatureVector(("f",), (0.0,))


def _decision(options, digests, max_count: int = 1) -> EncodedDecision:
    return EncodedDecision(
        state=_empty_vector(),
        actions=tuple(_empty_vector() for _ in options),
        options=tuple(options),
        identity_digests=tuple(digests),
        context_key="main",
        max_count=max_count,
        min_count=0,
        seat=0,
        turn=3,
    )


def _tied_decision() -> EncodedDecision:
    options = [_option(i, **{"cardId": 100 + i}) for i in range(4)]
    digests = [
        identity_digest(canonical_action_identity(option, 100 + option.index))
        for option in options
    ]
    return _decision(options, digests, max_count=2)


class CanonicalIdentityTest(unittest.TestCase):
    def test_identity_excludes_option_position_and_hand_slot_when_card_known(self) -> None:
        left = _option(0, index=2, area=2)
        right = _option(9, index=5, area=2)
        self.assertEqual(
            canonical_action_identity(left, card_id=42),
            canonical_action_identity(right, card_id=42),
        )

    def test_identity_keeps_slot_when_card_unknown(self) -> None:
        left = _option(0, index=2, area=2)
        right = _option(1, index=5, area=2)
        self.assertNotEqual(
            canonical_action_identity(left, card_id=None),
            canonical_action_identity(right, card_id=None),
        )

    def test_identity_distinguishes_targets(self) -> None:
        bench_0 = _option(0, inPlayArea=5, inPlayIndex=0, playerIndex=1)
        bench_1 = _option(1, inPlayArea=5, inPlayIndex=1, playerIndex=1)
        self.assertNotEqual(
            canonical_action_identity(bench_0, card_id=7),
            canonical_action_identity(bench_1, card_id=7),
        )

    def test_digest_golden(self) -> None:
        """Pins the canonical serialization; changing it invalidates stored digests."""
        identity = canonical_action_identity(
            _option(3, area=2, index=1, attackId=2, playerIndex=0), card_id=42
        )
        self.assertEqual(
            identity,
            {
                "kind": "play_card",
                "raw_type": 7,
                "card_id": 42,
                "attack_id": 2,
                "target_player": 0,
                "area": 2,
            },
        )
        digest = identity_digest(identity)
        self.assertEqual(len(digest), 16)
        self.assertEqual(digest, identity_digest(dict(reversed(list(identity.items())))))


class ActionSelectorTest(unittest.TestCase):
    def test_cabt_index_mode_resolves_ties_to_lowest_index(self) -> None:
        enc = _tied_decision()
        selection = ActionSelector(TIE_BREAK_CABT_INDEX).select(enc, (1.0, 1.0, 1.0, 1.0), 0)
        self.assertEqual(selection.indices, (0, 1))
        self.assertEqual(selection.sampler.tie_group_size, 4)

    def test_scores_dominate_all_modes(self) -> None:
        enc = _tied_decision()
        for mode in (TIE_BREAK_CABT_INDEX, TIE_BREAK_STABLE, TIE_BREAK_SEEDED):
            selection = ActionSelector(mode, seed_key="g").select(enc, (0.0, 5.0, 1.0, 2.0), 0)
            self.assertEqual(selection.indices[0], 1, mode)

    def test_stable_mode_is_deterministic_and_not_index_ordered(self) -> None:
        enc = _tied_decision()
        selector = ActionSelector(TIE_BREAK_STABLE)
        first = selector.select(enc, (1.0,) * 4, 0)
        second = selector.select(enc, (1.0,) * 4, 0)
        self.assertEqual(first.indices, second.indices)
        expected = tuple(
            option.index
            for _, option in sorted(
                zip(enc.identity_digests, enc.options), key=lambda pair: pair[0]
            )
        )[:2]
        self.assertEqual(first.indices, expected)

    def test_seeded_mode_varies_with_ordinal_but_is_reproducible(self) -> None:
        enc = _tied_decision()
        selector = ActionSelector(TIE_BREAK_SEEDED, seed_key="game-1")
        picks = {selector.select(enc, (1.0,) * 4, ordinal).indices for ordinal in range(20)}
        self.assertGreater(len(picks), 1, "seeded ties never varied across ordinals")
        again = ActionSelector(TIE_BREAK_SEEDED, seed_key="game-1")
        for ordinal in range(20):
            self.assertEqual(
                selector.select(enc, (1.0,) * 4, ordinal).indices,
                again.select(enc, (1.0,) * 4, ordinal).indices,
            )

    def test_softmax_sampling_records_probabilities(self) -> None:
        enc = _tied_decision()
        selection = ActionSelector(
            TIE_BREAK_STABLE, temperature=1.0, seed_key="g"
        ).select(enc, (0.0, 1.0, 2.0, 3.0), 5)
        self.assertIsNotNone(selection.probabilities)
        self.assertAlmostEqual(sum(selection.probabilities), 1.0, places=9)
        self.assertEqual(selection.sampler.mode, "softmax")
        self.assertEqual(len(selection.indices), 2)

    def test_cross_process_determinism(self) -> None:
        """stable/seeded orders and seed digests must survive a fresh interpreter."""
        script = r"""
import json, sys
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[2])
from pokemon_tcg_ai.actions import ActionKind, ActionOption
from pokemon_tcg_ai.features_registry import FeatureVector
from pokemon_tcg_ai.policies import ActionSelector, EncodedDecision, canonical_action_identity, identity_digest

options = tuple(
    ActionOption(index=i, kind=ActionKind.PLAY_CARD, raw={"cardId": 100 + i}, select_type=0, context=0, raw_type=7)
    for i in range(4)
)
digests = tuple(identity_digest(canonical_action_identity(o, 100 + o.index)) for o in options)
vec = FeatureVector(("f",), (0.0,))
enc = EncodedDecision(
    state=vec, actions=tuple(vec for _ in options), options=options,
    identity_digests=digests, context_key="main", max_count=2, min_count=0, seat=0, turn=3,
)
stable = ActionSelector("stable").select(enc, (1.0,) * 4, 0)
seeded = ActionSelector("seeded", seed_key="game-1").select(enc, (1.0,) * 4, 7)
print(json.dumps({
    "digests": list(digests),
    "stable": list(stable.indices),
    "seeded": list(seeded.indices),
    "seed_digest": seeded.sampler.seed_digest,
}))
"""
        result = subprocess.run(
            [sys.executable, "-c", script, str(ROOT / "src"), str(ROOT)],
            capture_output=True,
            text=True,
            check=True,
        )
        remote = json.loads(result.stdout)

        enc = _tied_decision()
        self.assertEqual(tuple(remote["digests"]), enc.identity_digests)
        local_stable = ActionSelector(TIE_BREAK_STABLE).select(enc, (1.0,) * 4, 0)
        self.assertEqual(tuple(remote["stable"]), local_stable.indices)
        local_seeded = ActionSelector(TIE_BREAK_SEEDED, seed_key="game-1").select(
            enc, (1.0,) * 4, 7
        )
        self.assertEqual(tuple(remote["seeded"]), local_seeded.indices)
        self.assertEqual(remote["seed_digest"], local_seeded.sampler.seed_digest)


if __name__ == "__main__":
    unittest.main()
