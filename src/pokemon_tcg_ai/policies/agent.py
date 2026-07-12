"""Agent construction: one implementation for local evals and Kaggle.

Lifecycle rule (addendum §10): the deck-selection observation
(``select is None``) is the battle-start signal — ``AgentPolicy.reset`` is
called there, so no state leaks between games even when one agent callable
plays several battles in-process.

Trace hooks are Protocols so the core package never imports the research
layer; ``research/stores`` provides concrete writers.
"""

from __future__ import annotations

import time
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any, Callable, Protocol

from .base import ActionSelection, AgentPolicy, EncodedDecision, GameMetadata, ScoringPolicy
from .encoding import DecisionEncoder
from .selection import ActionSelector


AgentFn = Callable[[dict[str, Any]], list[int]]


class DecisionTraceHook(Protocol):
    """Receives every decision; implementations must never raise into the agent."""

    def on_game_start(self, metadata: GameMetadata) -> None:
        ...

    def on_decision(
        self,
        enc: EncodedDecision,
        selection: ActionSelection,
        select_header: Mapping[str, Any],
        decision_ordinal: int,
        timing_ms: float,
    ) -> None:
        ...

    def on_fallback(self, reason: str) -> None:
        ...


class ScoredAgentPolicy:
    """Stateless default AgentPolicy: a ScoringPolicy plus an ActionSelector."""

    def __init__(self, scoring: ScoringPolicy, selector: ActionSelector) -> None:
        self.scoring = scoring
        self.selector = selector
        self.decision_ordinal = 0

    def reset(self, game_metadata: GameMetadata) -> None:
        self.decision_ordinal = 0

    def act(self, enc: EncodedDecision) -> ActionSelection:
        scores = self.scoring.score(enc)
        selection = self.selector.select(enc, scores, self.decision_ordinal)
        self.decision_ordinal += 1
        return replace(
            selection,
            annotations={
                "policy_handled_by": "single",
                "scorer": self.scoring.name,
                "scorer_version": self.scoring.version,
                "tie_break": self.selector.tie_break,
            },
        )


def _fallback_choice(select: Mapping[str, Any]) -> list[int]:
    options = select.get("option") or ()
    max_count = int(select.get("maxCount") or 0)
    return list(range(min(max_count, len(options))))


def make_agent(
    agent_policy: AgentPolicy,
    encoder: DecisionEncoder,
    deck: Sequence[int],
    trace_hook: DecisionTraceHook | None = None,
    game_id: str = "",
) -> AgentFn:
    """Build the ``dict -> list[int]`` callable the CABT runner expects.

    Behavior matches the legacy v1 agent exactly when given the frozen
    lexicographic policy with ``"cabt_index"`` ties (pinned by parity tests):
    deck list at deck selection, top-``maxCount`` ranked indices otherwise,
    first-k fallback when parsing fails or ``maxCount <= 0``.
    """
    deck_list = [int(card_id) for card_id in deck]

    def agent(obs: dict[str, Any]) -> list[int]:
        select = obs.get("select")
        if select is None:
            metadata = GameMetadata(game_id=game_id, deck=tuple(deck_list))
            agent_policy.reset(metadata)
            if trace_hook is not None:
                trace_hook.on_game_start(metadata)
            return list(deck_list)
        if not isinstance(select, Mapping):
            return []

        fallback = _fallback_choice(select)
        max_count = int(select.get("maxCount") or 0)
        if max_count <= 0:
            return fallback

        start = time.perf_counter()
        enc = encoder.encode(obs)
        if enc is None:
            if trace_hook is not None:
                trace_hook.on_fallback("unparseable_observation")
            return fallback

        ordinal = getattr(agent_policy, "decision_ordinal", None)
        selection = agent_policy.act(enc)
        chosen = list(selection.indices)
        if len(chosen) < max_count:
            seen = set(chosen)
            chosen.extend(index for index in fallback if index not in seen)
        chosen = chosen[:max_count]

        if trace_hook is not None:
            trace_hook.on_decision(
                enc,
                selection,
                {
                    "type": select.get("type"),
                    "context": select.get("context"),
                    "max_count": max_count,
                    "min_count": int(select.get("minCount") or 0),
                },
                ordinal if isinstance(ordinal, int) else -1,
                (time.perf_counter() - start) * 1000.0,
            )
        return chosen

    return agent


__all__ = [
    "AgentFn",
    "DecisionTraceHook",
    "ScoredAgentPolicy",
    "make_agent",
]
