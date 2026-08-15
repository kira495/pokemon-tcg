"""Shared decision encoder — the single online/offline encoding path.

The live agent, the trace writer, and the offline replay exporter all encode
observations through ``DecisionEncoder`` so online/offline parity holds by
construction (and is enforced by tests).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from ..actions import (
    CONTEXT_CARD_DISCARD_COST,
    CONTEXT_CHOOSE_NEW_ACTIVE,
    CONTEXT_CHOOSE_PRIZE,
    CONTEXT_DISCARD,
    CONTEXT_EVOLUTION_EFFECT_CARD,
    CONTEXT_EVOLUTION_EFFECT_SOURCE,
    CONTEXT_MAIN,
    CONTEXT_RECOVER_FROM_DISCARD,
    CONTEXT_SETUP_ACTIVE,
    CONTEXT_SETUP_BENCH,
    CONTEXT_SWITCH,
    CONTEXT_TO_BENCH,
    CONTEXT_TO_HAND,
    SELECT_DISCARD_ENERGY,
    parse_action_options,
)
from ..features import build_action_feature_values, build_state_feature_values, resolve_action_card
from ..features_registry import VectorSpec
from ..models import CardDefinition, GameSnapshot
from ..state import parse_snapshot
from .base import EncodedDecision, canonical_action_identity, identity_digest


CONTEXT_ATTACH_FROM = 31

CONTEXT_KEY_MAIN = "main"
CONTEXT_KEY_CHOOSE_PRIZE = "choose_prize"
CONTEXT_KEY_DISCARD = "discard"
CONTEXT_KEY_ENERGY_DISCARD = "energy_discard"
CONTEXT_KEY_PROMOTE = "promote"
CONTEXT_KEY_SETUP_ACTIVE = "setup_active"
CONTEXT_KEY_SETUP_BENCH = "setup_bench"
CONTEXT_KEY_SEARCH_PICK = "search_pick"
CONTEXT_KEY_OTHER = "other"

CONTEXT_KEYS = (
    CONTEXT_KEY_MAIN,
    CONTEXT_KEY_CHOOSE_PRIZE,
    CONTEXT_KEY_DISCARD,
    CONTEXT_KEY_ENERGY_DISCARD,
    CONTEXT_KEY_PROMOTE,
    CONTEXT_KEY_SETUP_ACTIVE,
    CONTEXT_KEY_SETUP_BENCH,
    CONTEXT_KEY_SEARCH_PICK,
    CONTEXT_KEY_OTHER,
)


def context_key_for(select_type: int | None, context: int | None) -> str:
    """Decision-level routing key from the select header.

    Mirrors the per-action predicates of the v1 lexicographic policy for the
    common case where all options in one select share a context. The
    lexicographic adapter still routes per action internally, so bit-exact v1
    parity never depends on this mapping.
    """
    if context == CONTEXT_CHOOSE_PRIZE:
        return CONTEXT_KEY_CHOOSE_PRIZE
    if select_type == SELECT_DISCARD_ENERGY:
        return CONTEXT_KEY_ENERGY_DISCARD
    if context in {CONTEXT_DISCARD, CONTEXT_CARD_DISCARD_COST}:
        return CONTEXT_KEY_DISCARD
    if context in {CONTEXT_CHOOSE_NEW_ACTIVE, CONTEXT_SWITCH}:
        return CONTEXT_KEY_PROMOTE
    if context == CONTEXT_SETUP_ACTIVE:
        return CONTEXT_KEY_SETUP_ACTIVE
    if context in {CONTEXT_SETUP_BENCH, CONTEXT_TO_BENCH}:
        return CONTEXT_KEY_SETUP_BENCH
    if context in {
        CONTEXT_TO_HAND,
        CONTEXT_ATTACH_FROM,
        CONTEXT_RECOVER_FROM_DISCARD,
        CONTEXT_EVOLUTION_EFFECT_SOURCE,
        CONTEXT_EVOLUTION_EFFECT_CARD,
    }:
        return CONTEXT_KEY_SEARCH_PICK
    if context == CONTEXT_MAIN:
        return CONTEXT_KEY_MAIN
    return CONTEXT_KEY_OTHER


class DecisionEncoder:
    """Encodes a raw CABT observation into an ``EncodedDecision``.

    With a ``joint_encoder`` (``features_joint.JointFeatureEncoder``), each
    option also gets its φ(s, a, context) vector — the input for learned
    rankers. Without one, ``joint`` stays None (the frozen v1 path).

    With a ``fallback_spec`` (dual-view encoding, Amendment 1/2), the same
    computed feature values are vectorized a second time under the frozen-v1
    feature subset and attached as ``EncodedDecision.fallback`` — the view a
    hybrid policy hands to the v1 scorer, which reads raw fields the learned
    schema deliberately excludes. No feature is computed twice.
    """

    def __init__(
        self,
        vector_spec: VectorSpec,
        cards: Mapping[int, CardDefinition],
        joint_encoder=None,
        fallback_spec: VectorSpec | None = None,
    ) -> None:
        self.vector_spec = vector_spec
        self.cards = cards
        self.joint_encoder = joint_encoder
        self.fallback_spec = fallback_spec

    def encode(self, obs: Mapping[str, Any]) -> EncodedDecision | None:
        select = obs.get("select")
        if not isinstance(select, Mapping):
            return None
        snapshot = parse_snapshot(obs, self.cards)
        options = parse_action_options(obs)
        if snapshot is None or not options:
            return None
        return self.encode_parsed(snapshot, options, select)

    def encode_parsed(
        self,
        snapshot: GameSnapshot,
        options: tuple,
        select: Mapping[str, Any],
    ) -> EncodedDecision:
        select_type = _optional_int(select.get("type"))
        context = _optional_int(select.get("context"))
        state_values = build_state_feature_values(snapshot, options, self.cards)
        state_vector = self.vector_spec.state_vector(state_values)

        action_vectors = []
        joint_vectors = []
        fallback_action_vectors = []
        digests = []
        for option in options:
            action_values = build_action_feature_values(snapshot, option, self.cards)
            action_vectors.append(self.vector_spec.action_vector(action_values))
            if self.joint_encoder is not None:
                joint_vectors.append(self.joint_encoder.encode(state_values, action_values))
            if self.fallback_spec is not None:
                fallback_action_vectors.append(self.fallback_spec.action_vector(action_values))
            card = resolve_action_card(self.cards, snapshot, option)
            identity = canonical_action_identity(option, card.card_id if card else None)
            digests.append(identity_digest(identity))

        shared = dict(
            options=options,
            identity_digests=tuple(digests),
            context_key=context_key_for(select_type, context),
            max_count=int(select.get("maxCount") or 0),
            min_count=int(select.get("minCount") or 0),
            seat=snapshot.us.index,
            turn=snapshot.turn,
            active_player=snapshot.active_player,
        )
        fallback_view = None
        if self.fallback_spec is not None:
            fallback_view = EncodedDecision(
                state=self.fallback_spec.state_vector(state_values),
                actions=tuple(fallback_action_vectors),
                joint=None,
                **shared,
            )
        return EncodedDecision(
            state=state_vector,
            actions=tuple(action_vectors),
            joint=tuple(joint_vectors) if self.joint_encoder is not None else None,
            fallback=fallback_view,
            **shared,
        )


def _optional_int(value: Any) -> int | None:
    return int(value) if value is not None else None


def decision_encoder_from_manifest(
    manifest: Mapping[str, Any],
    cards: Mapping[int, CardDefinition],
    fallback_spec: VectorSpec | None = None,
) -> DecisionEncoder:
    """The single manifest-driven encoder construction path (Amendment B2).

    Used identically by live inference (run_battles / Kaggle main.py) and the
    offline dataset exporter, so online/offline parity holds by construction.
    Pass ``fallback_spec`` (the frozen-v1 feature lists) to get dual-view
    decisions for hybrid routing.
    """
    from ..feature_schema import joint_encoder_from_manifest, vector_spec_from_manifest

    return DecisionEncoder(
        vector_spec_from_manifest(manifest),
        cards,
        joint_encoder=joint_encoder_from_manifest(manifest),
        fallback_spec=fallback_spec,
    )


__all__ = [
    "CONTEXT_KEYS",
    "DecisionEncoder",
    "context_key_for",
    "decision_encoder_from_manifest",
]
