from __future__ import annotations

import pytest

from pokemon_tcg_ai.cabt_protocol import SelectContext, SelectType
from pokemon_tcg_ai.learning.encoding import (
    RANKER_COMPONENT_CODES,
    encode_ranker_candidate,
    encode_ranker_context,
    ranker_prompt_token,
)


def test_prompt_token_uses_enum_name_not_value() -> None:
    """The lake stores ``"MAIN"``; ``SelectContext.MAIN.value`` is ``0``.

    Encoding the enum directly would train on one token and serve another,
    silently, because both are valid feature tokens.
    """

    assert ranker_prompt_token(SelectContext.MAIN) == "MAIN"
    assert ranker_prompt_token(SelectType.MAIN) == "MAIN"
    assert ranker_prompt_token("MAIN") == "MAIN"
    assert ranker_prompt_token(None) == "unknown"


def test_context_from_enum_and_string_are_identical() -> None:
    from_enum = encode_ranker_context(
        select_context=SelectContext.MAIN,
        select_type=SelectType.MAIN,
        candidate_count=5,
    )
    from_string = encode_ranker_context(
        select_context="MAIN",
        select_type="MAIN",
        candidate_count=5,
    )
    assert dict(from_enum.as_mapping()) == dict(from_string.as_mapping())


def test_absent_component_is_distinct_from_zero_valued_component() -> None:
    """A component the evaluator never produced is the degeneracy the ranker
    exists to arbitrate, so it must not look like an observed zero."""

    context = encode_ranker_context(
        select_context="MAIN", select_type="MAIN", candidate_count=2
    )
    absent = encode_ranker_candidate(
        "candidate:a", components={}, context=context
    ).features.as_mapping()
    observed_zero = encode_ranker_candidate(
        "candidate:a",
        components={
            "immediate_prizes": {
                "normalized_value": 0.0,
                "confidence": 0.0,
                "contribution": 0.0,
                "missing": 0.0,
            }
        },
        context=context,
    ).features.as_mapping()

    assert absent["candidate.component.absent.immediate_prizes"] == 1.0
    assert "candidate.component.absent.immediate_prizes" not in observed_zero
    assert dict(absent) != dict(observed_zero)


def test_every_known_component_code_is_encodable() -> None:
    context = encode_ranker_context(
        select_context="MAIN", select_type="MAIN", candidate_count=2
    )
    components = {
        code: {
            "normalized_value": 0.5,
            "confidence": 0.5,
            "contribution": 0.25,
            "missing": 0.0,
        }
        for code in RANKER_COMPONENT_CODES
    }
    features = encode_ranker_candidate(
        "candidate:a", components=components, context=context
    ).features.as_mapping()
    for code in RANKER_COMPONENT_CODES:
        assert f"candidate.component.value.{code}" in features
        assert f"candidate.component.absent.{code}" not in features


@pytest.mark.parametrize("is_top", [True, False])
def test_heuristic_top_and_gap_are_encoded(is_top: bool) -> None:
    """These are what let a linear model express "follow the comparator
    except under these conditions" instead of relearning the evaluator."""

    context = encode_ranker_context(
        select_context="MAIN", select_type="MAIN", candidate_count=3
    )
    features = encode_ranker_candidate(
        "candidate:a",
        total_score=1.5,
        is_heuristic_top=is_top,
        score_gap_to_top=0.0 if is_top else -0.75,
        context=context,
    ).features.as_mapping()
    assert features.get("candidate.is_heuristic_top", 0.0) == float(is_top)
    if not is_top:
        assert features["candidate.score_gap_to_top"] == -0.75
