"""HybridAgentPolicy tests (Amendment 2 + final safeguards).

The load-bearing guarantee: fallback-routed contexts reproduce the COMPLETE
frozen-v1 behavior surface — v1 scoring over the v1 feature view AND
cabt_index tie selection — bit-for-bit, verified against standalone frozen
v1 on committed real decisions (full rankings and final indices).
"""

from __future__ import annotations

import unittest
from dataclasses import replace
from pathlib import Path

from pokemon_tcg_ai.actions import ActionKind, ActionOption
from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.feature_schema import load_manifest
from pokemon_tcg_ai.features_registry import FeatureVector, load_vector_spec
from pokemon_tcg_ai.policies import (
    ActionSelector,
    EncodedDecision,
    GameMetadata,
    HybridAgentPolicy,
    LexicographicScoringPolicy,
    LinearPolicy,
    ScoredAgentPolicy,
    TIE_BREAK_CABT_INDEX,
    TIE_BREAK_STABLE,
    decision_encoder_from_manifest,
)
from pokemon_tcg_ai.policies.hybrid import (
    REASON_ELIGIBLE,
    REASON_INTENTIONAL,
    REASON_NOT_ELIGIBLE,
)

from .fixture_utils import all_fixture_decisions


ROOT = Path(__file__).resolve().parents[1]


def _linear(contexts: dict) -> LinearPolicy:
    return LinearPolicy(contexts=contexts, feature_order=("f1", "f2"))


def _enc(context_key: str, with_fallback: bool = True, n: int = 3) -> EncodedDecision:
    options = tuple(
        ActionOption(index=i, kind=ActionKind.PLAY_CARD, raw={"cardId": i}, select_type=0, context=0, raw_type=7)
        for i in range(n)
    )
    vec = FeatureVector(("f1", "f2"), (1.0, float("nan") if False else 2.0))
    digests = tuple(f"d{i}" for i in range(n))
    shared = dict(
        options=options,
        identity_digests=digests,
        context_key=context_key,
        max_count=1,
        min_count=0,
        seat=0,
        turn=1,
    )
    fallback = (
        EncodedDecision(state=vec, actions=(vec,) * n, joint=None, **shared)
        if with_fallback
        else None
    )
    return EncodedDecision(
        state=vec,
        actions=(vec,) * n,
        joint=(vec,) * n,
        fallback=fallback,
        **shared,
    )


class StubScorer:
    name = "stub"
    version = "0"

    def __init__(self) -> None:
        self.calls = 0

    def has_head(self, context_key: str) -> bool:
        return True

    def score(self, enc) -> tuple[float, ...]:
        self.calls += 1
        return tuple(float(i) for i in range(len(enc.options)))

    def attribution(self, enc, pos):
        return ()


def _hybrid(eligible=frozenset({"main"}), intentional=frozenset({"choose_prize"}),
            primary_scorer=None):
    primary = primary_scorer or StubScorer()
    return HybridAgentPolicy(
        primary=(primary, ActionSelector(TIE_BREAK_STABLE, seed_key="g")),
        fallback=(LexicographicScoringPolicy(), ActionSelector(TIE_BREAK_CABT_INDEX)),
        eligible_contexts=eligible,
        intentional_fallback=intentional,
    )


class HybridInvariantsTest(unittest.TestCase):
    def test_eligible_and_intentional_must_be_disjoint(self) -> None:
        with self.assertRaises(ValueError):
            _hybrid(eligible=frozenset({"main"}), intentional=frozenset({"main"}))

    def test_eligible_context_requires_nonempty_head(self) -> None:
        headless = _linear({"main": {}})  # present but EMPTY head
        with self.assertRaises(ValueError):
            _hybrid(primary_scorer=headless)
        missing = _linear({})
        with self.assertRaises(ValueError):
            _hybrid(primary_scorer=missing)

    def test_primary_scorer_must_expose_has_head(self) -> None:
        class NoIntrospection:
            name = "x"
            version = "0"
            def score(self, enc): return ()
            def attribution(self, enc, pos): return ()

        with self.assertRaises(ValueError):
            _hybrid(primary_scorer=NoIntrospection())

    def test_unlisted_context_falls_back_with_reason(self) -> None:
        hybrid = _hybrid()
        # Use a real fixture-derived fallback so the v1 scorer can read it.
        selection = hybrid.act(_real_dual_view_decision("discard"))
        self.assertEqual(selection.annotations["policy_handled_by"], "fallback")
        self.assertEqual(selection.annotations["route_reason"], REASON_NOT_ELIGIBLE)
        self.assertEqual(selection.annotations["tie_break"], TIE_BREAK_CABT_INDEX)

    def test_intentional_context_falls_back_with_reason(self) -> None:
        hybrid = _hybrid()
        selection = hybrid.act(_real_dual_view_decision("choose_prize"))
        self.assertEqual(selection.annotations["route_reason"], REASON_INTENTIONAL)

    def test_primary_route_annotations(self) -> None:
        hybrid = _hybrid()
        selection = hybrid.act(_enc("main"))
        self.assertEqual(selection.annotations["policy_handled_by"], "primary")
        self.assertEqual(selection.annotations["route_reason"], REASON_ELIGIBLE)
        self.assertEqual(selection.annotations["tie_break"], TIE_BREAK_STABLE)

    def test_fallback_without_view_raises(self) -> None:
        hybrid = _hybrid()
        with self.assertRaises(ValueError):
            hybrid.act(_enc("discard", with_fallback=False))

    def test_view_integrity_enforced(self) -> None:
        """Mismatched views are rejected at construction (EncodedDecision
        validates), and the hybrid re-checks as defense-in-depth."""
        enc = _real_dual_view_decision("discard")
        reversed_digests = tuple(reversed(enc.identity_digests))
        self.assertNotEqual(enc.identity_digests, reversed_digests)
        with self.assertRaises(ValueError):
            replace(enc, fallback=replace(enc.fallback, identity_digests=reversed_digests))
        # Defense-in-depth check inside the hybrid (bypassing construction).
        tampered_view = replace(enc.fallback, identity_digests=reversed_digests)
        with self.assertRaises(ValueError):
            HybridAgentPolicy._check_view_integrity(enc, tampered_view)

    def test_ordinal_advances_exactly_once_per_decision(self) -> None:
        hybrid = _hybrid()
        hybrid.reset(GameMetadata())
        hybrid.act(_enc("main"))                                # primary
        self.assertEqual(hybrid.decision_ordinal, 1)
        hybrid.act(_real_dual_view_decision("discard"))         # fallback
        self.assertEqual(hybrid.decision_ordinal, 2)
        hybrid.reset(GameMetadata())
        self.assertEqual(hybrid.decision_ordinal, 0)


_ENCODER = None
_DUAL_CACHE: dict[str, EncodedDecision] = {}


def _dual_encoder():
    global _ENCODER
    if _ENCODER is None:
        cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
        manifest, _ = load_manifest(ROOT / "configs/features/manifests", "v2_learned")
        v1_spec = load_vector_spec(
            ROOT / "configs/features/v1_state.txt",
            ROOT / "configs/features/v1_action.txt",
        )
        _ENCODER = decision_encoder_from_manifest(cards=cards, manifest=manifest, fallback_spec=v1_spec)
    return _ENCODER


def _real_dual_view_decision(context_key: str) -> EncodedDecision:
    """A real fixture decision of the requested context, dual-view encoded."""
    if context_key in _DUAL_CACHE:
        return _DUAL_CACHE[context_key]
    encoder = _dual_encoder()
    for _, record in all_fixture_decisions():
        enc = encoder.encode(record["obs"])
        if enc is not None and enc.context_key == context_key and len(enc.options) > 1:
            _DUAL_CACHE[context_key] = enc
            return enc
    raise AssertionError(f"no fixture decision with context {context_key!r}")


class FallbackParityTest(unittest.TestCase):
    """Fallback routes must be bit-identical to standalone frozen v1:
    full rankings AND final selected indices (final safeguard #3)."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.encoder = _dual_encoder()
        cls.standalone_v1 = ScoredAgentPolicy(
            LexicographicScoringPolicy(), ActionSelector(TIE_BREAK_CABT_INDEX)
        )

    def _hybrid_everything_falls_back(self) -> HybridAgentPolicy:
        return HybridAgentPolicy(
            primary=(StubScorer(), ActionSelector(TIE_BREAK_STABLE, seed_key="g")),
            fallback=(LexicographicScoringPolicy(), ActionSelector(TIE_BREAK_CABT_INDEX)),
            eligible_contexts=frozenset(),          # nothing learned
            intentional_fallback=frozenset({"choose_prize"}),
        )

    def test_full_ranking_and_selection_parity_on_all_fixture_decisions(self) -> None:
        hybrid = self._hybrid_everything_falls_back()
        checked = 0
        for fixture_name, record in all_fixture_decisions():
            enc = self.encoder.encode(record["obs"])
            if enc is None:
                continue
            with self.subTest(fixture=fixture_name, step=record["step"], seat=record["agent_index"]):
                # Full ranking: widen max_count to the whole option list.
                widened = replace(
                    enc,
                    max_count=len(enc.options),
                    fallback=replace(enc.fallback, max_count=len(enc.options)),
                )
                hybrid.reset(GameMetadata())
                self.standalone_v1.reset(GameMetadata())
                hybrid_ranking = hybrid.act(widened)
                v1_ranking = self.standalone_v1.act(widened.fallback)
                self.assertEqual(hybrid_ranking.indices, v1_ranking.indices)

                # Final selection at the real max_count.
                hybrid.reset(GameMetadata())
                self.standalone_v1.reset(GameMetadata())
                hybrid_pick = hybrid.act(enc)
                v1_pick = self.standalone_v1.act(enc.fallback)
                self.assertEqual(hybrid_pick.indices, v1_pick.indices)
                self.assertEqual(hybrid_pick.annotations["policy_handled_by"], "fallback")
                checked += 1
        self.assertGreater(checked, 300)


if __name__ == "__main__":
    unittest.main()
