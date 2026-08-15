"""Capture replayable search roots from live CABT games.

A counterfactual experiment needs a *root*: a real position we can re-enter and
branch from. Two facts make that harder than it sounds.

First, roots cannot be fabricated. ``search/native.py`` requires a genuine
``search_begin_input`` -- an opaque, engine-serialized ``State`` of at least
4 KiB produced by CABT itself. Hand-authored observation dicts (the kind
``tests/scenarios/support.py`` builds) can be scored by the heuristic evaluator
but cannot begin a native search. So roots must be *captured* from real play.

Second, nothing captured them. The seam already exists --
``arena/game.py::GameObserver.on_decision`` receives the full
``ParsedObservation``, which carries the token -- but it was only ever used for
trace capture, which stores fingerprints rather than replayable state.

This module fills that gap: an observer that watches live games and writes the
positions worth experimenting on to an append-only bank.

Storage follows the arena's results discipline: one JSON object per line,
appended, never rewritten in place, so a crashed or killed run leaves a
truncated final line rather than a corrupt file.
"""

from __future__ import annotations

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

from .fingerprint import canonical_fingerprint

ROOT_BANK_VERSION = "evidence-root-bank.v1"

#: Mirrors ``search.native._MIN_SERIALIZED_STATE_BYTES``. A token below this is
#: not a usable root, so there is no point banking it.
MIN_TOKEN_CHARS = 4096


class RootBankError(ValueError):
    """Raised when a captured root is unusable or a bank file is malformed."""


@dataclass(frozen=True, kw_only=True)
class CapturedRoot:
    """One position that a counterfactual experiment can be run from."""

    root_id: str
    #: The opaque CABT-serialized state. This is what makes the root replayable.
    search_begin_input: str
    #: The raw actor-visible observation, needed to reparse the position.
    raw_observation: Mapping[str, Any]
    seat: int
    policy_key: str
    #: Index of this decision within the capturing game, so a root can be tied
    #: back to the episode it came from.
    decision_index: int
    game_id: str
    #: Prompt identity, used to group roots into comparable cohorts.
    select_type: str = ""
    select_context: str = ""
    #: Number of legal options at this decision. A root with fewer than two is
    #: not a choice and cannot host a counterfactual.
    option_count: int = 0
    deck_fingerprints: tuple[str, ...] = ()
    turn: int | None = None
    metadata: Mapping[str, Any] = field(default_factory=dict)
    bank_version: str = ROOT_BANK_VERSION

    def __post_init__(self) -> None:
        if not self.search_begin_input:
            raise RootBankError(
                f"root {self.root_id} has no search_begin_input; it cannot begin "
                "a native search and is not a usable root"
            )
        if len(self.search_begin_input) < MIN_TOKEN_CHARS:
            raise RootBankError(
                f"root {self.root_id} token is {len(self.search_begin_input)} chars, "
                f"below the {MIN_TOKEN_CHARS} the native arena requires"
            )
        if self.option_count < 2:
            raise RootBankError(
                f"root {self.root_id} has {self.option_count} legal options; a "
                "counterfactual needs at least two to compare"
            )

    @property
    def cohort_key(self) -> str:
        """Prompt identity this root belongs to."""

        return f"{self.select_type}/{self.select_context}"

    def to_data(self) -> dict[str, Any]:
        return {
            "root_id": self.root_id,
            "search_begin_input": self.search_begin_input,
            "raw_observation": dict(self.raw_observation),
            "seat": self.seat,
            "policy_key": self.policy_key,
            "decision_index": self.decision_index,
            "game_id": self.game_id,
            "select_type": self.select_type,
            "select_context": self.select_context,
            "option_count": self.option_count,
            "deck_fingerprints": list(self.deck_fingerprints),
            "turn": self.turn,
            "metadata": dict(self.metadata),
            "bank_version": self.bank_version,
        }

    @classmethod
    def from_data(cls, data: Mapping[str, Any]) -> "CapturedRoot":
        return cls(
            root_id=str(data["root_id"]),
            search_begin_input=str(data["search_begin_input"]),
            raw_observation=data.get("raw_observation", {}),
            seat=int(data["seat"]),
            policy_key=str(data.get("policy_key", "")),
            decision_index=int(data.get("decision_index", 0)),
            game_id=str(data.get("game_id", "")),
            select_type=str(data.get("select_type", "")),
            select_context=str(data.get("select_context", "")),
            option_count=int(data.get("option_count", 0)),
            deck_fingerprints=tuple(data.get("deck_fingerprints", ()) or ()),
            turn=data.get("turn"),
            metadata=data.get("metadata", {}),
            bank_version=str(data.get("bank_version", ROOT_BANK_VERSION)),
        )

    @property
    def fingerprint(self) -> str:
        """Identity of the position, independent of where it was captured.

        Deliberately excludes ``game_id``, ``decision_index`` and metadata: the
        same position reached in two different games is the same root for
        experimental purposes, and this is how duplicates are recognised.
        """

        return canonical_fingerprint(
            {
                "search_begin_input": self.search_begin_input,
                "seat": self.seat,
                "select_type": self.select_type,
                "select_context": self.select_context,
                "option_count": self.option_count,
            }
        )


#: A predicate deciding whether a decision is worth banking.
RootFilter = Callable[["_DecisionView"], bool]


@dataclass(frozen=True, kw_only=True)
class _DecisionView:
    """The parts of a decision a filter is allowed to see."""

    seat: int
    policy_key: str
    select_type: str
    select_context: str
    option_count: int
    turn: int | None
    has_token: bool


def competitive_decisions(view: _DecisionView) -> bool:
    """Default filter: real choices with a usable root token.

    A forced decision -- one legal option -- teaches nothing about preference,
    and a decision without a token cannot be replayed, so neither is banked.
    """

    return view.has_token and view.option_count >= 2


def prompt_contexts(*contexts: str) -> RootFilter:
    """Filter to specific ``select_type/select_context`` prompt identities."""

    wanted = frozenset(contexts)

    def _filter(view: _DecisionView) -> bool:
        return (
            competitive_decisions(view)
            and f"{view.select_type}/{view.select_context}" in wanted
        )

    return _filter


class RootCaptureObserver:
    """A ``GameObserver`` that banks replayable roots as games are played.

    Attach via ``arena.game.play_game(..., observer=...)``. Capture never
    influences play: the observer only reads what the policy was handed.
    """

    def __init__(
        self,
        *,
        game_id: str,
        sink: "RootBankWriter",
        root_filter: RootFilter = competitive_decisions,
        deck_fingerprints: Sequence[str] = (),
        per_game_limit: int | None = None,
    ) -> None:
        self._game_id = game_id
        self._sink = sink
        self._filter = root_filter
        self._deck_fingerprints = tuple(deck_fingerprints)
        self._per_game_limit = per_game_limit
        self._decision_index = 0
        self.captured = 0
        self.skipped_no_token = 0
        self.skipped_filtered = 0
        self.skipped_unusable = 0

    # -- GameObserver ----------------------------------------------------
    def on_decision(
        self,
        *,
        seat: int,
        policy_key: str,
        parsed: Any,
        decision: Any,
        elapsed_seconds: float,
    ) -> None:
        index = self._decision_index
        self._decision_index += 1

        if self._per_game_limit is not None and self.captured >= self._per_game_limit:
            return

        token = getattr(parsed, "search_begin_input", None)
        prompt = getattr(parsed, "actionable_prompt", None)
        select_type, select_context, option_count = _prompt_identity(prompt)

        view = _DecisionView(
            seat=seat,
            policy_key=policy_key,
            select_type=select_type,
            select_context=select_context,
            option_count=option_count,
            turn=_turn_of(parsed),
            has_token=bool(token),
        )
        if not view.has_token:
            self.skipped_no_token += 1
            return
        if not self._filter(view):
            self.skipped_filtered += 1
            return

        try:
            root = CapturedRoot(
                root_id=f"{self._game_id}:{index}",
                search_begin_input=str(token),
                raw_observation=getattr(parsed, "raw", {}) or {},
                seat=seat,
                policy_key=policy_key,
                decision_index=index,
                game_id=self._game_id,
                select_type=select_type,
                select_context=select_context,
                option_count=option_count,
                deck_fingerprints=self._deck_fingerprints,
                turn=view.turn,
            )
        except RootBankError:
            # A root we cannot use is not an error in the game being played.
            self.skipped_unusable += 1
            return

        self._sink.append(root)
        self.captured += 1

    def on_complete(self, result: Mapping[str, Any]) -> None:
        return None

    # -- reporting -------------------------------------------------------
    def summary(self) -> dict[str, Any]:
        return {
            "game_id": self._game_id,
            "decisions_seen": self._decision_index,
            "captured": self.captured,
            "skipped_no_token": self.skipped_no_token,
            "skipped_filtered": self.skipped_filtered,
            "skipped_unusable": self.skipped_unusable,
        }


class RootBankWriter:
    """Append-only NDJSON sink, one file per writer.

    Each worker in a parallel capture run owns its own file, so no two
    processes ever append to the same handle.
    """

    def __init__(self, path: Path | str) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._written = 0

    def append(self, root: CapturedRoot) -> None:
        line = json.dumps(root.to_data(), sort_keys=True, ensure_ascii=False)
        with self.path.open("a", encoding="utf-8") as handle:
            handle.write(line + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        self._written += 1

    @property
    def written(self) -> int:
        return self._written


def read_root_bank(
    path: Path | str, *, tolerate_torn_final_line: bool = True
) -> Iterator[CapturedRoot]:
    """Stream roots from a bank file.

    A killed capture run can leave a partial final line. That single torn line
    is tolerated by default -- matching the arena's result-reconciliation rule --
    while any other malformed line is an error, because it means something
    corrupted the file rather than merely interrupting it.
    """

    source = Path(path)
    if not source.exists():
        return
    lines = source.read_text(encoding="utf-8").splitlines()
    for number, line in enumerate(lines, start=1):
        stripped = line.strip()
        if not stripped:
            continue
        try:
            data = json.loads(stripped)
        except json.JSONDecodeError as exc:
            is_final = number == len(lines)
            if is_final and tolerate_torn_final_line:
                return
            raise RootBankError(
                f"{source}:{number} is not valid JSON: {exc}"
            ) from exc
        yield CapturedRoot.from_data(data)


def load_root_bank(paths: Iterable[Path | str]) -> tuple[CapturedRoot, ...]:
    """Load and de-duplicate roots across several bank files.

    De-duplication is by position fingerprint, so the same board reached in two
    games is banked once. Experiments care about distinct positions, and
    duplicates would silently overweight whatever situation happens to recur.
    """

    seen: dict[str, CapturedRoot] = {}
    for path in paths:
        for root in read_root_bank(path):
            seen.setdefault(root.fingerprint, root)
    return tuple(seen.values())


def summarize_bank(roots: Sequence[CapturedRoot]) -> dict[str, Any]:
    """Coverage report over a set of captured roots."""

    by_cohort: dict[str, int] = {}
    by_seat: dict[str, int] = {}
    option_counts: list[int] = []
    for root in roots:
        by_cohort[root.cohort_key] = by_cohort.get(root.cohort_key, 0) + 1
        by_seat[str(root.seat)] = by_seat.get(str(root.seat), 0) + 1
        option_counts.append(root.option_count)
    option_counts.sort()
    return {
        "bank_version": ROOT_BANK_VERSION,
        "roots": len(roots),
        "distinct_games": len({root.game_id for root in roots}),
        "by_cohort": dict(sorted(by_cohort.items())),
        "by_seat": dict(sorted(by_seat.items())),
        "median_option_count": (
            option_counts[len(option_counts) // 2] if option_counts else 0
        ),
    }


def _prompt_identity(prompt: Any) -> tuple[str, str, int]:
    if prompt is None:
        return "", "", 0
    select_type = _enum_name(getattr(prompt, "select_type", ""))
    select_context = _enum_name(getattr(prompt, "select_context", ""))
    options = getattr(prompt, "options", ()) or ()
    return select_type, select_context, len(options)


def _enum_name(value: Any) -> str:
    if value is None:
        return ""
    return str(getattr(value, "name", None) or getattr(value, "value", None) or value)


def _turn_of(parsed: Any) -> int | None:
    snapshot = getattr(getattr(parsed, "observation", None), "snapshot", None)
    turn = getattr(snapshot, "turn", None)
    return int(turn) if isinstance(turn, int) else None


__all__ = [
    "MIN_TOKEN_CHARS",
    "ROOT_BANK_VERSION",
    "CapturedRoot",
    "RootBankError",
    "RootBankWriter",
    "RootCaptureObserver",
    "RootFilter",
    "competitive_decisions",
    "load_root_bank",
    "prompt_contexts",
    "read_root_bank",
    "summarize_bank",
]
