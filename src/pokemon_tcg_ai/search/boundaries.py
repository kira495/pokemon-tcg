"""Semantic rollout boundary detection from canonical observations."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum

from ..cabt_protocol import SelectContext
from ..events import AttackEvent, TurnEndEvent, TurnStartEvent
from ..models import PlayerIndex
from ..observation import ParsedObservation


BOUNDARY_DETECTOR_VERSION = "search-boundaries.v1"


class SearchHorizon(str, Enum):
    COMPLETE_CURRENT_EFFECT = "complete_current_effect"
    COMPLETE_OWN_TURN = "complete_own_turn"
    COMPLETE_ONE_OPPONENT_REPLY = "complete_one_opponent_reply"
    COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE = (
        "complete_next_forced_tactical_response"
    )


class BoundaryKind(str, Enum):
    NOT_REACHED = "not_reached"
    EFFECT_COMPLETE = "effect_complete"
    OWN_TURN_COMPLETE = "own_turn_complete"
    OPPONENT_REPLY_COMPLETE = "opponent_reply_complete"
    TACTICAL_RESPONSE_COMPLETE = "tactical_response_complete"
    TERMINAL = "terminal"
    UNKNOWN = "unknown"
    PROMPT_CAP = "prompt_cap"


@dataclass(frozen=True, kw_only=True)
class BoundaryResult:
    kind: BoundaryKind
    reached: bool
    evidence: tuple[str, ...]
    confidence: float
    diagnostics: tuple[str, ...] = ()


@dataclass
class BoundaryTracker:
    root: ParsedObservation
    root_player: PlayerIndex
    horizon: SearchHorizon
    prompt_cap: int = 32
    version: str = BOUNDARY_DETECTOR_VERSION

    def __post_init__(self) -> None:
        snapshot = self.root.snapshot
        self._root_turn = snapshot.turn if snapshot is not None else None
        self._root_turn_player = (
            snapshot.turn_player_index if snapshot is not None else None
        )
        self._root_action_count = (
            snapshot.turn_usage.turn_action_count
            if snapshot is not None
            else None
        )
        self._root_context = (
            self.root.actionable_prompt.context
            if self.root.actionable_prompt is not None
            else None
        )
        self._saw_dependent_prompt = self._root_context != SelectContext.MAIN
        self._saw_opponent_turn = False
        self._saw_attack_or_turn_end = False
        self._prompt_count = 0

    def observe(self, current: ParsedObservation) -> BoundaryResult:
        self._prompt_count += 1
        snapshot = current.snapshot
        if snapshot is None:
            return BoundaryResult(
                kind=BoundaryKind.UNKNOWN,
                reached=False,
                evidence=(),
                confidence=0.0,
                diagnostics=("snapshot_missing",),
            )
        if snapshot.is_finished:
            return BoundaryResult(
                kind=BoundaryKind.TERMINAL,
                reached=True,
                evidence=("current.result=finished",),
                confidence=1.0,
            )
        if self._prompt_count >= self.prompt_cap:
            return BoundaryResult(
                kind=BoundaryKind.PROMPT_CAP,
                reached=True,
                evidence=(f"prompt_cap={self.prompt_cap}",),
                confidence=1.0,
                diagnostics=("semantic_boundary_not_observed_before_cap",),
            )

        prompt = current.actionable_prompt
        context = prompt.context if prompt is not None else None
        if context != SelectContext.MAIN:
            self._saw_dependent_prompt = True
        if any(
            isinstance(event, (AttackEvent, TurnEndEvent))
            for event in current.events
        ):
            self._saw_attack_or_turn_end = True
        if any(isinstance(event, TurnStartEvent) for event in current.events):
            if (
                snapshot.turn_player_index is not None
                and snapshot.turn_player_index != self.root_player
            ):
                self._saw_opponent_turn = True

        turn_changed = (
            self._root_turn is not None
            and snapshot.turn is not None
            and snapshot.turn != self._root_turn
        )
        player_changed = (
            self._root_turn_player is not None
            and snapshot.turn_player_index is not None
            and snapshot.turn_player_index != self._root_turn_player
        )
        # An unknown turn player is insufficient evidence for any turn-scoped
        # boundary; it must not read as "not the root player".
        if (
            snapshot.turn_player_index is not None
            and snapshot.turn_player_index != self.root_player
        ):
            self._saw_opponent_turn = True

        if self.horizon == SearchHorizon.COMPLETE_CURRENT_EFFECT:
            action_advanced = (
                self._root_action_count is not None
                and snapshot.turn_usage.turn_action_count is not None
                and snapshot.turn_usage.turn_action_count
                > self._root_action_count
            )
            if (
                context == SelectContext.MAIN
                and (self._saw_dependent_prompt or action_advanced)
            ) or turn_changed or player_changed:
                return BoundaryResult(
                    kind=BoundaryKind.EFFECT_COMPLETE,
                    reached=True,
                    evidence=(
                        f"context={getattr(context, 'name', context)}",
                        f"action_advanced={action_advanced}",
                    ),
                    confidence=1.0,
                )

        if self.horizon == SearchHorizon.COMPLETE_OWN_TURN:
            if (
                snapshot.turn_player_index is not None
                and snapshot.turn_player_index != self.root_player
                and (turn_changed or player_changed or self._saw_attack_or_turn_end)
            ):
                return BoundaryResult(
                    kind=BoundaryKind.OWN_TURN_COMPLETE,
                    reached=True,
                    evidence=(
                        f"turn={snapshot.turn}",
                        f"turn_player={snapshot.turn_player_index}",
                    ),
                    confidence=1.0,
                )

        if self.horizon == SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY:
            if (
                self._saw_opponent_turn
                and snapshot.turn_player_index == self.root_player
                and turn_changed
            ):
                return BoundaryResult(
                    kind=BoundaryKind.OPPONENT_REPLY_COMPLETE,
                    reached=True,
                    evidence=(
                        "observed_opponent_turn",
                        f"returned_to_root_player={int(self.root_player)}",
                    ),
                    confidence=1.0,
                )

        if (
            self.horizon
            == SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE
            and self._saw_attack_or_turn_end
            and context == SelectContext.MAIN
        ):
            return BoundaryResult(
                kind=BoundaryKind.TACTICAL_RESPONSE_COMPLETE,
                reached=True,
                evidence=("attack_or_turn_end_then_main",),
                confidence=0.8,
            )

        return BoundaryResult(
            kind=BoundaryKind.NOT_REACHED,
            reached=False,
            evidence=(),
            confidence=1.0,
        )


__all__ = [
    "BOUNDARY_DETECTOR_VERSION",
    "BoundaryKind",
    "BoundaryResult",
    "BoundaryTracker",
    "SearchHorizon",
]
