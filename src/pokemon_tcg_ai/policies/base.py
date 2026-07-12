"""Core policy interfaces shared by heuristic, linear, and future learned policies.

Two levels (ADR-0002):

* ``ScoringPolicy`` scores individual legal options — one scalar per option.
* ``AgentPolicy`` owns episode lifecycle and returns an ``ActionSelection``.

CABT's ``select.option`` list is the sole legality authority: policies only
ever score the options the engine exposed; nothing here filters or vetoes
them.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Mapping, Protocol

from ..actions import ActionOption
from ..features_registry import FeatureVector


IDENTITY_DIGEST_LENGTH = 16


@dataclass(frozen=True)
class GameMetadata:
    """Battle-start information available at the deck-selection observation."""

    game_id: str = ""
    deck: tuple[int, ...] = ()


@dataclass(frozen=True)
class EncodedDecision:
    """One decision point: state vector plus per-option action vectors.

    ``options``/``actions``/``identity_digests`` are parallel, in CABT option
    order. ``context_key`` is the decision-level routing key derived from the
    select header (see ``encoding.context_key_for``).
    """

    state: FeatureVector
    actions: tuple[FeatureVector, ...]
    options: tuple[ActionOption, ...]
    identity_digests: tuple[str, ...]
    context_key: str
    max_count: int
    min_count: int
    seat: int
    turn: int
    active_player: int = -1
    joint: tuple[FeatureVector, ...] | None = None  # φ(s, a, ctx) per option

    def __post_init__(self) -> None:
        if not (len(self.actions) == len(self.options) == len(self.identity_digests)):
            raise ValueError(
                "options, actions, and identity_digests must be parallel: "
                f"{len(self.options)}/{len(self.actions)}/{len(self.identity_digests)}"
            )
        if self.joint is not None and len(self.joint) != len(self.options):
            raise ValueError(
                f"joint vectors must parallel options: {len(self.joint)}/{len(self.options)}"
            )


@dataclass(frozen=True)
class SamplerInfo:
    """How a selection was made; recorded so traces support off-policy use."""

    mode: str
    temperature: float = 0.0
    seed_digest: str | None = None
    tie_group_size: int = 1


@dataclass(frozen=True)
class ActionSelection:
    """Chosen option indices plus the evidence needed to reuse the decision."""

    indices: tuple[int, ...]
    scores: tuple[float, ...]
    probabilities: tuple[float, ...] | None
    sampler: SamplerInfo


class ScoringPolicy(Protocol):
    """Scores each legal option with one scalar; higher is better."""

    name: str
    version: str

    def score(self, enc: EncodedDecision) -> tuple[float, ...]:
        ...

    def attribution(self, enc: EncodedDecision, pos: int) -> tuple[tuple[str, float], ...]:
        """Model-attribution pairs for the option at ``pos`` (debugging only)."""
        ...


class AgentPolicy(Protocol):
    """Episode-scoped policy. ``reset`` is called at every deck-selection
    observation so no state leaks between games."""

    def reset(self, game_metadata: GameMetadata) -> None:
        ...

    def act(self, enc: EncodedDecision) -> ActionSelection:
        ...


def canonical_action_identity(
    option: ActionOption,
    card_id: int | None,
) -> dict[str, Any]:
    """Rule-relevant identity of a legal option (ADR: canonical semantic identity).

    Excludes CABT option position. Duplicate copies of the same card producing
    the same semantic action share one identity; when the card cannot be
    resolved, the source slot is retained so distinct cards never collapse.
    """
    raw: Mapping[str, Any] = option.raw
    identity: dict[str, Any] = {
        "kind": option.kind.value,
        "raw_type": option.raw_type,
    }
    if card_id is not None:
        identity["card_id"] = int(card_id)
    if raw.get("attackId") is not None:
        identity["attack_id"] = int(raw["attackId"])
    if raw.get("number") is not None:
        identity["number"] = int(raw["number"])
    if raw.get("playerIndex") is not None:
        identity["target_player"] = int(raw["playerIndex"])
    if raw.get("inPlayArea") is not None:
        identity["target_area"] = int(raw["inPlayArea"])
    if raw.get("inPlayIndex") is not None:
        identity["target_slot"] = int(raw["inPlayIndex"])
    if raw.get("area") is not None:
        identity["area"] = int(raw["area"])
    if card_id is None and raw.get("index") is not None:
        # Unresolved card: keep the source slot so different cards stay distinct.
        identity["slot"] = int(raw["index"])
    return identity


def identity_digest(identity: Mapping[str, Any]) -> str:
    """Stable digest of a canonical identity. Never uses ``hash()`` (ADR-0004)."""
    canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:IDENTITY_DIGEST_LENGTH]


__all__ = [
    "ActionSelection",
    "AgentPolicy",
    "EncodedDecision",
    "GameMetadata",
    "IDENTITY_DIGEST_LENGTH",
    "SamplerInfo",
    "ScoringPolicy",
    "canonical_action_identity",
    "identity_digest",
]
