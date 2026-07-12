"""Hybrid learned/frozen-v1 agent policy (Amendment 2, Option 2).

Routing is a decision-level concern spanning BOTH scoring and tie selection,
so ``HybridAgentPolicy`` owns two complete (scorer, selector) pairs:

* primary   — the learned scorer over the learned feature view, with the
              stable identity-digest tie selector;
* fallback  — the frozen ``LexicographicScoringPolicy`` over the v1 feature
              view (``enc.fallback``), with the legacy ``cabt_index`` tie
              selector — reproducing the complete frozen-v1 behavior surface
              bit-for-bit (pinned by parity tests).

Invariants enforced here (final safeguards):
* eligible and intentional-fallback context sets are disjoint;
* every eligible context has a non-empty learned head;
* unlisted contexts fall back with reason ``not_routing_eligible``;
* the fallback view must be present whenever fallback is selected;
* learned and fallback views carry identical options, order, indices, and
  identity digests;
* the decision ordinal advances exactly once per decision, whichever route.

"Routing eligibility" is a data-sufficiency statement ("safe to route this
context to the learned head"), explicitly NOT evidence of strength.
"""

from __future__ import annotations

from dataclasses import replace

from .base import ActionSelection, EncodedDecision, GameMetadata, ScoringPolicy
from .selection import ActionSelector


ROUTE_PRIMARY = "primary"
ROUTE_FALLBACK = "fallback"

REASON_ELIGIBLE = "routing_eligible"
REASON_INTENTIONAL = "intentional_fallback"
REASON_NOT_ELIGIBLE = "not_routing_eligible"


class HybridAgentPolicy:
    def __init__(
        self,
        primary: tuple[ScoringPolicy, ActionSelector],
        fallback: tuple[ScoringPolicy, ActionSelector],
        eligible_contexts: frozenset[str],
        intentional_fallback: frozenset[str] = frozenset(),
    ) -> None:
        overlap = eligible_contexts & intentional_fallback
        if overlap:
            raise ValueError(
                f"contexts cannot be both eligible and intentional-fallback: {sorted(overlap)}"
            )
        primary_scorer = primary[0]
        has_head = getattr(primary_scorer, "has_head", None)
        if not callable(has_head):
            raise ValueError(
                "primary scorer must expose has_head(context_key) so eligibility "
                "can be validated against actual learned heads"
            )
        headless = sorted(ctx for ctx in eligible_contexts if not has_head(ctx))
        if headless:
            raise ValueError(
                f"eligible contexts without a usable learned head: {headless}"
            )
        self.primary = primary
        self.fallback = fallback
        self.eligible_contexts = frozenset(eligible_contexts)
        self.intentional_fallback = frozenset(intentional_fallback)
        self.decision_ordinal = 0

    def reset(self, game_metadata: GameMetadata) -> None:
        self.decision_ordinal = 0

    def _route(self, context_key: str) -> tuple[str, str]:
        if context_key in self.eligible_contexts:
            return ROUTE_PRIMARY, REASON_ELIGIBLE
        if context_key in self.intentional_fallback:
            return ROUTE_FALLBACK, REASON_INTENTIONAL
        return ROUTE_FALLBACK, REASON_NOT_ELIGIBLE

    def act(self, enc: EncodedDecision) -> ActionSelection:
        route, reason = self._route(enc.context_key)
        if route == ROUTE_PRIMARY:
            scorer, selector = self.primary
            view = enc
        else:
            scorer, selector = self.fallback
            if enc.fallback is None:
                raise ValueError(
                    f"context {enc.context_key!r} routed to fallback but the decision "
                    f"carries no fallback view — encode with a fallback_spec"
                )
            view = enc.fallback
            self._check_view_integrity(enc, view)

        ordinal = self.decision_ordinal
        self.decision_ordinal += 1  # exactly once, whichever route
        selection = selector.select(view, scorer.score(view), ordinal)
        return replace(
            selection,
            annotations={
                "policy_handled_by": route,
                "route_reason": reason,
                "scorer": scorer.name,
                "scorer_version": scorer.version,
                "tie_break": selector.tie_break,
            },
        )

    @staticmethod
    def _check_view_integrity(enc: EncodedDecision, view: EncodedDecision) -> None:
        if view.options != enc.options:
            raise ValueError("fallback view options differ from the learned view")
        if view.identity_digests != enc.identity_digests:
            raise ValueError("fallback view identity digests differ from the learned view")
        if [option.index for option in view.options] != [
            option.index for option in enc.options
        ]:
            raise ValueError("fallback view option indices differ from the learned view")


__all__ = [
    "HybridAgentPolicy",
    "REASON_ELIGIBLE",
    "REASON_INTENTIONAL",
    "REASON_NOT_ELIGIBLE",
    "ROUTE_FALLBACK",
    "ROUTE_PRIMARY",
]
