from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Sequence

import pytest

from pokemon_tcg_ai.evidence.root_bank import (
    MIN_TOKEN_CHARS,
    CapturedRoot,
    RootBankError,
    RootBankWriter,
    RootCaptureObserver,
    competitive_decisions,
    load_root_bank,
    prompt_contexts,
    read_root_bank,
    summarize_bank,
)

TOKEN = "A" * MIN_TOKEN_CHARS


# --- fakes standing in for the live engine objects -------------------------


@dataclass
class _FakePrompt:
    select_type: str
    select_context: str
    options: Sequence[object]


@dataclass
class _FakeSnapshot:
    turn: int


@dataclass
class _FakeObservation:
    snapshot: _FakeSnapshot


@dataclass
class _FakeParsed:
    search_begin_input: str | None
    actionable_prompt: _FakePrompt | None
    raw: dict[str, Any]
    observation: _FakeObservation | None = None


def _parsed(
    *,
    token: str | None = TOKEN,
    options: int = 3,
    select_type: str = "MAIN",
    select_context: str = "MAIN",
    turn: int = 4,
) -> _FakeParsed:
    return _FakeParsed(
        search_begin_input=token,
        actionable_prompt=_FakePrompt(
            select_type=select_type,
            select_context=select_context,
            options=[object()] * options,
        ),
        raw={"current": {"turn": turn}},
        observation=_FakeObservation(snapshot=_FakeSnapshot(turn=turn)),
    )


def _root(**overrides) -> CapturedRoot:
    kwargs = dict(
        root_id="game-1:0",
        search_begin_input=TOKEN,
        raw_observation={"a": 1},
        seat=0,
        policy_key="strategic",
        decision_index=0,
        game_id="game-1",
        select_type="MAIN",
        select_context="MAIN",
        option_count=3,
    )
    kwargs.update(overrides)
    return CapturedRoot(**kwargs)


# --- root validity ---------------------------------------------------------


def test_root_requires_a_token() -> None:
    with pytest.raises(RootBankError, match="no search_begin_input"):
        _root(search_begin_input="")


def test_root_rejects_a_token_below_the_native_minimum() -> None:
    """A short token cannot begin a native search, so banking it is pointless."""

    with pytest.raises(RootBankError, match="below the"):
        _root(search_begin_input="A" * (MIN_TOKEN_CHARS - 1))


def test_root_requires_a_real_choice() -> None:
    with pytest.raises(RootBankError, match="at least two"):
        _root(option_count=1)


def test_fingerprint_identifies_the_position_not_the_capture() -> None:
    """The same position from another game is the same root."""

    first = _root(root_id="g1:0", game_id="g1", decision_index=0)
    second = _root(root_id="g2:7", game_id="g2", decision_index=7)
    assert first.fingerprint == second.fingerprint

    different = _root(option_count=4)
    assert different.fingerprint != first.fingerprint


def test_round_trips_through_data() -> None:
    root = _root(deck_fingerprints=("deck-a", "deck-b"), turn=6)
    restored = CapturedRoot.from_data(root.to_data())
    assert restored == root
    assert restored.cohort_key == "MAIN/MAIN"


# --- capture ---------------------------------------------------------------


def test_observer_captures_a_competitive_decision(tmp_path) -> None:
    writer = RootBankWriter(tmp_path / "bank.jsonl")
    observer = RootCaptureObserver(game_id="game-1", sink=writer)

    observer.on_decision(
        seat=0, policy_key="strategic", parsed=_parsed(), decision=None,
        elapsed_seconds=0.1,
    )

    assert observer.captured == 1
    assert writer.written == 1
    roots = list(read_root_bank(writer.path))
    assert len(roots) == 1
    assert roots[0].seat == 0
    assert roots[0].turn == 4
    assert roots[0].option_count == 3


def test_observer_skips_decisions_without_a_token(tmp_path) -> None:
    """Descendant observations carry no token and cannot be roots."""

    writer = RootBankWriter(tmp_path / "bank.jsonl")
    observer = RootCaptureObserver(game_id="g", sink=writer)
    observer.on_decision(
        seat=0, policy_key="p", parsed=_parsed(token=None), decision=None,
        elapsed_seconds=0.0,
    )
    assert observer.captured == 0
    assert observer.skipped_no_token == 1


def test_observer_skips_forced_decisions(tmp_path) -> None:
    writer = RootBankWriter(tmp_path / "bank.jsonl")
    observer = RootCaptureObserver(game_id="g", sink=writer)
    observer.on_decision(
        seat=0, policy_key="p", parsed=_parsed(options=1), decision=None,
        elapsed_seconds=0.0,
    )
    assert observer.captured == 0
    assert observer.skipped_filtered == 1


def test_observer_skips_unusable_tokens_without_failing_the_game(tmp_path) -> None:
    """Capture must never turn a playable game into an error."""

    writer = RootBankWriter(tmp_path / "bank.jsonl")
    observer = RootCaptureObserver(game_id="g", sink=writer)
    observer.on_decision(
        seat=0, policy_key="p", parsed=_parsed(token="short"), decision=None,
        elapsed_seconds=0.0,
    )
    assert observer.captured == 0
    assert observer.skipped_unusable == 1


def test_decision_index_advances_even_when_skipped(tmp_path) -> None:
    """Root ids must stay tied to position within the game."""

    writer = RootBankWriter(tmp_path / "bank.jsonl")
    observer = RootCaptureObserver(game_id="g", sink=writer)
    observer.on_decision(
        seat=0, policy_key="p", parsed=_parsed(options=1), decision=None,
        elapsed_seconds=0.0,
    )
    observer.on_decision(
        seat=0, policy_key="p", parsed=_parsed(), decision=None, elapsed_seconds=0.0
    )
    root = list(read_root_bank(writer.path))[0]
    assert root.decision_index == 1
    assert root.root_id == "g:1"


def test_per_game_limit_is_respected(tmp_path) -> None:
    writer = RootBankWriter(tmp_path / "bank.jsonl")
    observer = RootCaptureObserver(game_id="g", sink=writer, per_game_limit=2)
    for _ in range(5):
        observer.on_decision(
            seat=0, policy_key="p", parsed=_parsed(), decision=None,
            elapsed_seconds=0.0,
        )
    assert observer.captured == 2


def test_prompt_context_filter(tmp_path) -> None:
    writer = RootBankWriter(tmp_path / "bank.jsonl")
    observer = RootCaptureObserver(
        game_id="g", sink=writer, root_filter=prompt_contexts("CARD/ATTACH_TO")
    )
    observer.on_decision(
        seat=0, policy_key="p", parsed=_parsed(), decision=None, elapsed_seconds=0.0
    )
    observer.on_decision(
        seat=0,
        policy_key="p",
        parsed=_parsed(select_type="CARD", select_context="ATTACH_TO"),
        decision=None,
        elapsed_seconds=0.0,
    )
    assert observer.captured == 1
    assert list(read_root_bank(writer.path))[0].cohort_key == "CARD/ATTACH_TO"


def test_observer_summary_reports_skips(tmp_path) -> None:
    writer = RootBankWriter(tmp_path / "bank.jsonl")
    observer = RootCaptureObserver(game_id="g", sink=writer)
    observer.on_decision(
        seat=0, policy_key="p", parsed=_parsed(token=None), decision=None,
        elapsed_seconds=0.0,
    )
    observer.on_decision(
        seat=0, policy_key="p", parsed=_parsed(), decision=None, elapsed_seconds=0.0
    )
    summary = observer.summary()
    assert summary["decisions_seen"] == 2
    assert summary["captured"] == 1
    assert summary["skipped_no_token"] == 1


def test_default_filter_requires_token_and_choice() -> None:
    from pokemon_tcg_ai.evidence.root_bank import _DecisionView

    usable = _DecisionView(
        seat=0, policy_key="p", select_type="MAIN", select_context="MAIN",
        option_count=2, turn=1, has_token=True,
    )
    assert competitive_decisions(usable)
    assert not competitive_decisions(
        _DecisionView(
            seat=0, policy_key="p", select_type="MAIN", select_context="MAIN",
            option_count=2, turn=1, has_token=False,
        )
    )


# --- persistence -----------------------------------------------------------


def test_missing_bank_reads_as_empty(tmp_path) -> None:
    assert list(read_root_bank(tmp_path / "absent.jsonl")) == []


def test_torn_final_line_is_tolerated(tmp_path) -> None:
    """A killed capture leaves a partial line; that must not lose the rest."""

    path = tmp_path / "bank.jsonl"
    writer = RootBankWriter(path)
    writer.append(_root(root_id="g:0", decision_index=0))
    writer.append(_root(root_id="g:1", decision_index=1, option_count=4))
    with path.open("a", encoding="utf-8") as handle:
        handle.write('{"root_id": "g:2", "search_beg')

    roots = list(read_root_bank(path))
    assert [root.root_id for root in roots] == ["g:0", "g:1"]


def test_corrupt_interior_line_is_an_error(tmp_path) -> None:
    path = tmp_path / "bank.jsonl"
    writer = RootBankWriter(path)
    writer.append(_root())
    lines = path.read_text(encoding="utf-8").splitlines()
    path.write_text("not json\n" + lines[0] + "\n", encoding="utf-8")
    with pytest.raises(RootBankError, match="not valid JSON"):
        list(read_root_bank(path))


def test_load_deduplicates_identical_positions(tmp_path) -> None:
    first = tmp_path / "a.jsonl"
    second = tmp_path / "b.jsonl"
    RootBankWriter(first).append(_root(root_id="g1:0", game_id="g1"))
    RootBankWriter(second).append(_root(root_id="g2:5", game_id="g2"))
    RootBankWriter(second).append(_root(root_id="g2:6", game_id="g2", option_count=5))

    roots = load_root_bank([first, second])
    assert len(roots) == 2


def test_summarize_bank_reports_coverage() -> None:
    roots = [
        _root(root_id="g1:0", game_id="g1", seat=0),
        _root(root_id="g1:1", game_id="g1", seat=1, option_count=5),
        _root(
            root_id="g2:0", game_id="g2", seat=0,
            select_type="CARD", select_context="ATTACH_TO", option_count=7,
        ),
    ]
    report = summarize_bank(roots)
    assert report["roots"] == 3
    assert report["distinct_games"] == 2
    assert report["by_cohort"] == {"CARD/ATTACH_TO": 1, "MAIN/MAIN": 2}
    assert report["by_seat"] == {"0": 2, "1": 1}
    assert report["median_option_count"] == 5
