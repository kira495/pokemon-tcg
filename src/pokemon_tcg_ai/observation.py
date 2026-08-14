"""One composed representation for a complete CABT agent observation."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from enum import Enum
from typing import Any

from .actions import (
    PromptState,
    ProtocolIssue,
    SelectionPrompt,
    parse_selection_prompt,
)
from .events import (
    EvidenceKind,
    EventIssue,
    EventVisibility,
    ObservedEvent,
    ResultEvent,
    TurnStartEvent,
    parse_events,
)
from .frozen_json import freeze_json
from .links import (
    DefinitionLinkIndex,
    LinkIssue,
    ObservationLinks,
    build_definition_link_index,
    resolve_observation_links,
)
from .models import (
    CardDefinition,
    GameResultState,
    GameSnapshot,
    SnapshotIssue,
    TurnPlayerSource,
)
from .state import parse_snapshot


class ObservationIssueSeverity(str, Enum):
    INFO = "info"
    WARNING = "warning"
    ERROR = "error"


# Only structural contradictions that make a search token, player orientation,
# or terminal result unsafe are fatal.  Unknown card semantics and ordinary
# forward-compatibility diagnostics deliberately remain warnings so the legal
# heuristic fallback can still operate.
_SEARCH_FATAL_ISSUES = frozenset(
    {
        ("snapshot", "invalid_player_count"),
        ("snapshot", "invalid_player_index"),
        ("snapshot", "invalid_player_shape"),
        ("snapshot", "invalid_active_slot_count"),
        ("snapshot", "invalid_turn_player_override"),
        ("snapshot", "turn_player_conflict"),
        ("snapshot", "unparseable_current"),
        ("observation", "invalid_search_begin_input"),
        ("observation", "result_conflict"),
    }
)


def _issue_severity(layer: str, code: str) -> ObservationIssueSeverity:
    if code == "internal_or_unobserved_area_on_wire":
        return ObservationIssueSeverity.INFO
    if (layer, code) in _SEARCH_FATAL_ISSUES:
        return ObservationIssueSeverity.ERROR
    return ObservationIssueSeverity.WARNING


@dataclass(frozen=True, kw_only=True)
class ObservationIssue:
    """A diagnostic with its representation layer made explicit."""

    layer: str
    code: str
    message: str
    path: tuple[str | int, ...]
    raw_value: Any = None
    severity: ObservationIssueSeverity = ObservationIssueSeverity.WARNING

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw_value", freeze_json(self.raw_value))


@dataclass(frozen=True, kw_only=True)
class DerivedFact:
    """A conservative inference kept separate from CABT-observed events."""

    kind: str
    value: Any
    source: str
    evidence: EvidenceKind = EvidenceKind.DERIVED

    def __post_init__(self) -> None:
        object.__setattr__(self, "value", freeze_json(self.value))


@dataclass(frozen=True, kw_only=True)
class ParsedObservation:
    snapshot: GameSnapshot | None
    prompt: SelectionPrompt | None
    events: tuple[ObservedEvent, ...]
    search_begin_input: str | None
    definition_links: ObservationLinks
    raw: Mapping[str, Any]
    derived_facts: tuple[DerivedFact, ...] = ()
    issues: tuple[ObservationIssue, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "raw", freeze_json(self.raw))

    @property
    def redacted_events(self) -> tuple[ObservedEvent, ...]:
        return tuple(
            event
            for event in self.events
            if event.visibility == EventVisibility.REDACTED
        )

    @property
    def visible_events(self) -> tuple[ObservedEvent, ...]:
        return tuple(
            event
            for event in self.events
            if event.visibility == EventVisibility.VISIBLE
        )

    @property
    def actionable_prompt(self) -> SelectionPrompt | None:
        """Return only a legal prompt that search may answer."""

        if self.prompt is None or not self.prompt.is_actionable:
            return None
        return self.prompt


def _lift_issue(
    issue: ProtocolIssue | SnapshotIssue | EventIssue | LinkIssue,
    layer: str,
) -> ObservationIssue:
    return ObservationIssue(
        layer=layer,
        code=issue.code,
        message=issue.message,
        path=issue.path,
        raw_value=issue.raw_value,
        severity=_issue_severity(layer, issue.code),
    )


def _latest_turn_start(
    events: tuple[ObservedEvent, ...],
) -> TurnStartEvent | None:
    return next(
        (
            event
            for event in reversed(events)
            if isinstance(event, TurnStartEvent)
            and event.player_index in (0, 1)
        ),
        None,
    )


def _cross_layer_issues(
    snapshot: GameSnapshot | None,
    events: tuple[ObservedEvent, ...],
) -> list[ObservationIssue]:
    issues: list[ObservationIssue] = []
    result_event = next(
        (
            event
            for event in reversed(events)
            if isinstance(event, ResultEvent)
        ),
        None,
    )
    if (
        snapshot is not None
        and result_event is not None
        and result_event.result is not None
        and snapshot.result is not None
        and result_event.result != snapshot.result
    ):
        issues.append(
            ObservationIssue(
                layer="observation",
                code="result_conflict",
                message="Result log conflicts with current.result",
                path=("logs", result_event.sequence_index),
                raw_value={
                    "event_result": (
                        int(result_event.result)
                        if result_event.result is not None
                        else None
                    ),
                    "snapshot_result": int(snapshot.result),
                },
                severity=_issue_severity("observation", "result_conflict"),
            )
        )
    return issues


def parse_observation(
    obs: Mapping[str, Any],
    cards: Mapping[int, CardDefinition] | None = None,
    *,
    definition_index: DefinitionLinkIndex | None = None,
) -> ParsedObservation:
    """Parse state, legal prompt, event delta, and opaque search token together."""

    if definition_index is None and cards is not None:
        definition_index = build_definition_link_index(cards)
    elif definition_index is not None:
        if cards is None:
            cards = definition_index.cards
        elif (
            set(cards) != set(definition_index.cards)
            or any(
                cards[card_id] != definition_index.cards[card_id]
                for card_id in cards
            )
        ):
            raise ValueError(
                "cards and definition_index contain different definitions"
            )

    raw = dict(obs)
    events = parse_events(raw.get("logs"))
    turn_start = _latest_turn_start(events)
    snapshot = parse_snapshot(
        raw,
        cards,
        turn_player_override=(
            turn_start.player_index if turn_start is not None else None
        ),
        turn_player_override_path=(
            ("logs", turn_start.sequence_index)
            if turn_start is not None
            else ("logs",)
        ),
    )
    prompt = parse_selection_prompt(raw)
    terminal_prompt_issue: ObservationIssue | None = None
    if (
        prompt is not None
        and snapshot is not None
        and snapshot.result_state == GameResultState.FINISHED
    ):
        prompt = replace(prompt, state=PromptState.GAME_FINISHED)
        if prompt.raw_type == 0:
            terminal_prompt_issue = ObservationIssue(
                layer="observation",
                code="finished_game_wire_zero_prompt",
                message=(
                    "CABT retained its wire-0 select sentinel after game end; "
                    "the prompt is preserved but is not actionable"
                ),
                path=("select",),
                raw_value=prompt.raw,
                severity=ObservationIssueSeverity.INFO,
            )
        else:
            terminal_prompt_issue = ObservationIssue(
                layer="observation",
                code="finished_game_nonzero_prompt",
                message=(
                    "CABT retained a nonzero select payload after game end; "
                    "the prompt is preserved but is not actionable"
                ),
                path=("select", "type"),
                raw_value=prompt.raw_type,
            )
    definition_links = resolve_observation_links(
        snapshot=snapshot,
        prompt=prompt,
        events=events,
        definition_index=definition_index,
    )

    issues: list[ObservationIssue] = []
    if terminal_prompt_issue is not None:
        issues.append(terminal_prompt_issue)
    if raw.get("current") is not None and snapshot is None:
        issues.append(
            ObservationIssue(
                layer="snapshot",
                code="unparseable_current",
                message=(
                    "non-null CABT current could not produce a two-player snapshot"
                ),
                path=("current",),
                raw_value=raw.get("current"),
                severity=_issue_severity("snapshot", "unparseable_current"),
            )
        )
    if prompt is not None:
        issues.extend(_lift_issue(issue, "prompt") for issue in prompt.issues)
    if snapshot is not None:
        issues.extend(
            _lift_issue(issue, "snapshot") for issue in snapshot.issues
        )
    for event in events:
        issues.extend(_lift_issue(issue, "event") for issue in event.issues)
    issues.extend(
        _lift_issue(issue, "link") for issue in definition_links.issues
    )

    search_token_value = raw.get("search_begin_input")
    search_token: str | None
    if search_token_value is None:
        search_token = None
    elif isinstance(search_token_value, str):
        search_token = search_token_value
    else:
        search_token = None
        issues.append(
            ObservationIssue(
                layer="observation",
                code="invalid_search_begin_input",
                message="CABT search_begin_input must be a string or null",
                path=("search_begin_input",),
                raw_value=search_token_value,
                severity=_issue_severity(
                    "observation",
                    "invalid_search_begin_input",
                ),
            )
        )

    derived_facts: list[DerivedFact] = []
    if (
        snapshot is not None
        and snapshot.turn_player_index is not None
        and snapshot.turn_player_source == TurnPlayerSource.TURN_FORMULA
    ):
        derived_facts.append(
            DerivedFact(
                kind="turn_player_index",
                value=snapshot.turn_player_index,
                source="current.firstPlayer + current.turn",
            )
        )

    issues.extend(_cross_layer_issues(snapshot, events))
    return ParsedObservation(
        snapshot=snapshot,
        prompt=prompt,
        events=events,
        search_begin_input=search_token,
        definition_links=definition_links,
        raw=raw,
        derived_facts=tuple(derived_facts),
        issues=tuple(issues),
    )


__all__ = [
    "DerivedFact",
    "DefinitionLinkIndex",
    "ObservationIssue",
    "ObservationIssueSeverity",
    "ParsedObservation",
    "build_definition_link_index",
    "parse_observation",
]
