"""Epsilon-greedy exploration wrapper for the self-play flywheel (gen-1).

Wraps a scoring policy (frozen v1) and, on non-forced decisions in the
routed contexts, deviates from the greedy choice with probability epsilon.
Every decision's annotations carry the logged propensity and v1's greedy
counterfactual, so the exported corpus records both what was explored AND
what the anchor would have done — the deviation-pair training signal.

Deterministic per game: the RNG is seeded from the game id, so an
exploration run is exactly reproducible. This is a research/dev-tier agent;
it never ships in a Kaggle bundle.
"""

from __future__ import annotations

import hashlib
import random
from dataclasses import replace

from .base import ActionSelection, EncodedDecision, GameMetadata, ScoringPolicy
from .selection import ActionSelector


ROUTE_EXPLORED = "explored"
ROUTE_GREEDY = "greedy_anchor"


class EpsilonExplorationPolicy:
    """AgentPolicy: greedy v1 everywhere except epsilon-deviations in routed
    contexts. Single-select decisions only (max_count == 1); multi-select and
    forced decisions always take the greedy choice."""

    def __init__(
        self,
        scoring: ScoringPolicy,
        selector: ActionSelector,
        eligible_contexts: frozenset[str],
        epsilon: float,
        game_id: str,
    ) -> None:
        self.scoring = scoring
        self.selector = selector
        self.eligible_contexts = frozenset(eligible_contexts)
        self.epsilon = float(epsilon)
        self.game_id = game_id
        self.decision_ordinal = 0
        self._rng = random.Random(self._seed(game_id))

    @staticmethod
    def _seed(game_id: str) -> int:
        return int(hashlib.sha256(game_id.encode("utf-8")).hexdigest()[:16], 16)

    def reset(self, game_metadata: GameMetadata) -> None:
        self.decision_ordinal = 0
        self._rng = random.Random(self._seed(game_metadata.game_id or self.game_id))

    def act(self, enc: EncodedDecision) -> ActionSelection:
        scores = self.scoring.score(enc)
        greedy = self.selector.select(enc, scores, self.decision_ordinal)
        greedy_index = greedy.indices[0] if greedy.indices else None
        n = len(enc.options)

        explore = (
            enc.context_key in self.eligible_contexts
            and enc.max_count == 1
            and n > 1
            and self._rng.random() < self.epsilon
        )
        if explore:
            # Uniform over the NON-greedy options.
            candidates = [opt.index for opt in enc.options if opt.index != greedy_index]
            chosen_index = self._rng.choice(candidates)
            propensity = self.epsilon / len(candidates)
            route, chosen = ROUTE_EXPLORED, chosen_index
            selection = replace(greedy, indices=(chosen_index,))
        else:
            propensity = (
                (1.0 - self.epsilon) + self.epsilon / n
                if (enc.context_key in self.eligible_contexts and enc.max_count == 1 and n > 1)
                else 1.0
            )
            route, chosen, selection = ROUTE_GREEDY, greedy_index, greedy

        self.decision_ordinal += 1
        return replace(
            selection,
            annotations={
                "policy_handled_by": route,
                "explored": route == ROUTE_EXPLORED,
                "propensity": propensity,
                "greedy_counterfactual_index": greedy_index,
                "chosen_index": chosen,
                "epsilon": self.epsilon,
                "scorer": self.scoring.name,
                "scorer_version": self.scoring.version,
                "tie_break": self.selector.tie_break,
            },
        )


__all__ = ["EpsilonExplorationPolicy", "ROUTE_EXPLORED", "ROUTE_GREEDY"]
