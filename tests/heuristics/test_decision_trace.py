from __future__ import annotations

import hashlib
import json

import pytest

from pokemon_tcg_ai.heuristics.baseline import (
    build_heuristic_context,
    finalize_heuristic_decision,
    run_heuristic_baseline,
)
from pokemon_tcg_ai.heuristics.trace import (
    HeuristicDecisionTrace,
    HeuristicTraceError,
    LegacyHeuristicDecisionTrace,
    read_heuristic_decision_trace,
)
from pokemon_tcg_ai.models import PlayerIndex

from tests.heuristics.test_planners import (
    _definitions,
    _profile,
    _raw_main,
)
from pokemon_tcg_ai.observation import parse_observation


def _result():
    cards, index, links = _definitions()
    parsed = parse_observation(
        _raw_main([{"type": 13, "attackId": 1000}, {"type": 14}]),
        definition_index=links,
    )
    profile = _profile(cards)
    result = run_heuristic_baseline(
        parsed,
        definitions=index,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        trace_id="trace:test:full",
    )
    return parsed, index, profile, result


def test_trace_round_trip_preserves_every_retained_candidate() -> None:
    _parsed, _index, _profile_value, result = _result()
    trace = result.decision_trace
    assert trace is not None
    restored = read_heuristic_decision_trace(trace.to_json())

    assert isinstance(restored, HeuristicDecisionTrace)
    assert restored.trace_fingerprint == trace.trace_fingerprint
    assert restored.to_data() == trace.to_data()
    assert tuple(
        row["candidate_id"] for row in restored.retained_candidates
    ) == tuple(item.candidate_id for item in result.retained_candidates)
    assert all("transition" in row for row in restored.retained_candidates)
    assert all("assessment" in row for row in restored.retained_candidates)
    assert all("portfolio_vector" in row for row in restored.retained_candidates)


def test_trace_authentication_rejects_tampering() -> None:
    _parsed, _index, _profile_value, result = _result()
    raw = result.decision_trace.to_data()
    raw["selected_indices"] = [999]

    with pytest.raises(HeuristicTraceError, match="fingerprint"):
        read_heuristic_decision_trace(raw)


def test_legacy_trace_is_read_only_compatible() -> None:
    raw = {
        "schema_version": "heuristic-decision-trace.v1",
        "trace_id": "legacy:test",
        "selected_indices": [0],
        "trace_fingerprint": "",
    }
    unsigned = {
        key: value for key, value in raw.items() if key != "trace_fingerprint"
    }
    raw["trace_fingerprint"] = hashlib.sha256(
        json.dumps(
            unsigned,
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()

    restored = read_heuristic_decision_trace(raw)
    assert isinstance(restored, LegacyHeuristicDecisionTrace)
    assert restored.data["trace_id"] == "legacy:test"


def test_context_and_finalization_split_matches_compatibility_wrapper() -> None:
    parsed, index, profile, wrapper = _result()
    context = build_heuristic_context(
        parsed,
        definitions=index,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    split = finalize_heuristic_decision(
        context,
        trace_id="trace:test:full",
    )

    assert split.selected_indices == wrapper.selected_indices
    assert split.selected_candidate.candidate_id == wrapper.selected_candidate.candidate_id
    assert split.selection_deciding_level == wrapper.selection_deciding_level
    assert split.decision_trace.to_data() == wrapper.decision_trace.to_data()
