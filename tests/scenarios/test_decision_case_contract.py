"""Decision-first scenario contracts independent of CABT option ordering."""

from __future__ import annotations

import pytest

from tests.heuristics import test_planners as planner_fixtures

from .support import (
    ActionPreference,
    SemanticAction,
    SemanticDecisionCase,
    SearchDecisionDisposition,
    SearchFailureStage,
    SearchDecisionRecord,
    permute_prompt_options,
    run_baseline,
    run_semantic_decision_case,
    summarize_search_decisions,
)


def test_semantic_contract_survives_prompt_option_permutation():
    raw = planner_fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {"type": 14},
        ]
    )
    case = SemanticDecisionCase(
        case_id="productive-attack-before-end",
        actions=(
            SemanticAction(
                name="productive_attack",
                required_role_tags=frozenset(
                    {"option:attack", "productive_attack"}
                ),
            ),
            SemanticAction(
                name="end_turn",
                required_role_tags=frozenset({"option:end"}),
            ),
        ),
        acceptable_actions=frozenset({"productive_attack"}),
        forbidden_actions=frozenset({"end_turn"}),
        preferences=(
            ActionPreference(
                better="productive_attack",
                worse="end_turn",
            ),
        ),
        must_retain_actions=frozenset({"productive_attack"}),
        transforms=(
            permute_prompt_options(
                (1, 0),
                name="reverse-option-order",
            ),
        ),
    )

    outcomes = run_semantic_decision_case(
        case,
        raw,
        lambda observation: run_baseline(observation)[1],
    )

    assert tuple(outcome.variant for outcome in outcomes) == (
        "base",
        "reverse-option-order",
    )
    assert {outcome.chosen_action for outcome in outcomes} == {
        "productive_attack"
    }
    assert tuple(outcome.chosen_indices for outcome in outcomes) == (
        (0,),
        (1,),
    )
    assert all(
        outcome.score("productive_attack") > outcome.score("end_turn")
        for outcome in outcomes
    )
    assert raw["select"]["option"][0]["type"] == 13


def test_search_metrics_classify_quality_failures_and_denominators():
    records = (
        SearchDecisionRecord(
            case_id="baseline-correct",
            search_ran=False,
            search_overrode=False,
            fallback=False,
            baseline_acceptable=True,
            selected_acceptable=True,
        ),
        SearchDecisionRecord(
            case_id="preservation",
            search_ran=True,
            search_overrode=False,
            fallback=False,
            baseline_acceptable=True,
            selected_acceptable=True,
        ),
        SearchDecisionRecord(
            case_id="rescue",
            search_ran=True,
            search_overrode=True,
            fallback=False,
            baseline_acceptable=False,
            selected_acceptable=True,
        ),
        SearchDecisionRecord(
            case_id="neutral-override",
            search_ran=True,
            search_overrode=True,
            fallback=False,
            baseline_acceptable=True,
            selected_acceptable=True,
        ),
        SearchDecisionRecord(
            case_id="harm",
            search_ran=True,
            search_overrode=True,
            fallback=False,
            baseline_acceptable=True,
            selected_acceptable=False,
        ),
        SearchDecisionRecord(
            case_id="native-fallback",
            search_ran=True,
            search_overrode=False,
            fallback=True,
            baseline_acceptable=True,
            selected_acceptable=True,
            failure_stage=SearchFailureStage.NATIVE,
        ),
        SearchDecisionRecord(
            case_id="candidate-retention-fallback",
            search_ran=False,
            search_overrode=False,
            fallback=True,
            baseline_acceptable=False,
            selected_acceptable=False,
            failure_stage=SearchFailureStage.CANDIDATE_RETENTION,
        ),
        SearchDecisionRecord(
            case_id="root-projection-fallback",
            search_ran=True,
            search_overrode=False,
            fallback=True,
            baseline_acceptable=True,
            selected_acceptable=True,
            failure_stage=SearchFailureStage.ROOT_PROJECTION,
        ),
        SearchDecisionRecord(
            case_id="chance-certificate-fallback",
            search_ran=True,
            search_overrode=False,
            fallback=True,
            baseline_acceptable=True,
            selected_acceptable=True,
            failure_stage=SearchFailureStage.CHANCE_CERTIFICATE,
        ),
        SearchDecisionRecord(
            case_id="aggregation-fallback",
            search_ran=True,
            search_overrode=False,
            fallback=True,
            baseline_acceptable=False,
            selected_acceptable=False,
            failure_stage=SearchFailureStage.AGGREGATION,
        ),
    )

    assert tuple(record.disposition for record in records) == (
        SearchDecisionDisposition.BASELINE_CORRECT,
        SearchDecisionDisposition.PRESERVED,
        SearchDecisionDisposition.RESCUE,
        SearchDecisionDisposition.NEUTRAL_OVERRIDE,
        SearchDecisionDisposition.HARMFUL_OVERRIDE,
        SearchDecisionDisposition.INCONCLUSIVE_FALLBACK,
        SearchDecisionDisposition.INCONCLUSIVE_FALLBACK,
        SearchDecisionDisposition.INCONCLUSIVE_FALLBACK,
        SearchDecisionDisposition.INCONCLUSIVE_FALLBACK,
        SearchDecisionDisposition.INCONCLUSIVE_FALLBACK,
    )
    metrics = summarize_search_decisions(records)
    assert metrics.opportunities == 10
    assert metrics.baseline_correct == 7
    assert metrics.searches_run == 8
    assert metrics.overrides == 3
    assert metrics.rescue_opportunities == 2
    assert metrics.rescues == 1
    assert metrics.failed_rescues == 0
    assert metrics.preservation_opportunities == 6
    assert metrics.preserved == 1
    assert metrics.harmful_overrides == 1
    assert metrics.neutral_overrides == 1
    assert metrics.inconclusive_fallbacks == 5
    assert metrics.fallbacks == 5
    assert metrics.search_run_rate == 0.8
    assert metrics.override_rate == 3 / 8
    assert metrics.rescue_rate == 0.5
    assert metrics.preservation_rate == 1 / 3
    assert metrics.harmful_override_rate == 1 / 3
    assert metrics.fallback_rate == 0.5
    assert metrics.failure_stage_counts == (
        ("aggregation", 1),
        ("candidate_retention", 1),
        ("chance_certificate", 1),
        ("native", 1),
        ("root_projection", 1),
    )
    assert metrics.failure_rate(SearchFailureStage.ROOT_PROJECTION) == 0.1
    assert not metrics.meets_zero_harmful_override_target


def test_decision_lab_acceptance_target_is_zero_harmful_overrides():
    clean_records = (
        SearchDecisionRecord(
            case_id="baseline-correct",
            search_ran=True,
            search_overrode=False,
            fallback=False,
            baseline_acceptable=True,
            selected_acceptable=True,
        ),
        SearchDecisionRecord(
            case_id="rescue",
            search_ran=True,
            search_overrode=True,
            fallback=False,
            baseline_acceptable=False,
            selected_acceptable=True,
        ),
        SearchDecisionRecord(
            case_id="inconclusive",
            search_ran=True,
            search_overrode=False,
            fallback=True,
            baseline_acceptable=True,
            selected_acceptable=True,
            failure_stage=SearchFailureStage.CHANCE_CERTIFICATE,
        ),
    )

    metrics = summarize_search_decisions(clean_records)

    assert metrics.harmful_overrides == 0
    assert metrics.meets_zero_harmful_override_target


def test_failed_rescues_are_partitioned_from_preservation() -> None:
    records = (
        SearchDecisionRecord(
            case_id="failed-override-rescue",
            search_ran=True,
            search_overrode=True,
            fallback=False,
            baseline_acceptable=False,
            selected_acceptable=False,
        ),
        SearchDecisionRecord(
            case_id="declined-rescue",
            search_ran=True,
            search_overrode=False,
            fallback=False,
            baseline_acceptable=False,
            selected_acceptable=False,
        ),
    )

    assert {record.disposition for record in records} == {
        SearchDecisionDisposition.FAILED_RESCUE
    }
    metrics = summarize_search_decisions(records)
    assert metrics.failed_rescues == 2
    assert metrics.preserved == 0
    assert metrics.neutral_overrides == 0
    assert metrics.rescues == 0


def test_search_failure_stage_is_a_closed_vocabulary():
    with pytest.raises(ValueError):
        SearchDecisionRecord(
            case_id="unknown-stage",
            search_ran=True,
            search_overrode=False,
            fallback=True,
            baseline_acceptable=True,
            selected_acceptable=True,
            failure_stage="routing",
        )


@pytest.mark.parametrize(
    ("field_name", "invalid_value"),
    (
        ("search_ran", 1),
        ("search_overrode", 0),
        ("fallback", None),
        ("baseline_acceptable", "yes"),
        ("selected_acceptable", 1.0),
    ),
)
def test_search_decision_record_requires_strict_booleans(
    field_name,
    invalid_value,
):
    values = {
        "case_id": "strict-booleans",
        "search_ran": True,
        "search_overrode": False,
        "fallback": False,
        "baseline_acceptable": True,
        "selected_acceptable": True,
    }
    values[field_name] = invalid_value

    with pytest.raises(TypeError, match=field_name):
        SearchDecisionRecord(**values)


@pytest.mark.parametrize(
    "values",
    (
        {
            "search_ran": False,
            "search_overrode": True,
            "fallback": False,
            "baseline_acceptable": False,
            "selected_acceptable": True,
        },
        {
            "search_ran": True,
            "search_overrode": True,
            "fallback": True,
            "baseline_acceptable": False,
            "selected_acceptable": True,
        },
        {
            "search_ran": True,
            "search_overrode": False,
            "fallback": False,
            "baseline_acceptable": True,
            "selected_acceptable": False,
        },
        {
            "search_ran": False,
            "search_overrode": False,
            "fallback": False,
            "baseline_acceptable": False,
            "selected_acceptable": True,
        },
    ),
)
def test_search_decision_record_rejects_impossible_outcomes(values):
    with pytest.raises(ValueError):
        SearchDecisionRecord(case_id="impossible", **values)


@pytest.mark.parametrize(
    "values",
    (
        {
            "search_ran": True,
            "search_overrode": True,
            "fallback": False,
            "baseline_acceptable": False,
            "selected_acceptable": True,
            "failure_stage": SearchFailureStage.AGGREGATION,
        },
        {
            "search_ran": True,
            "search_overrode": False,
            "fallback": True,
            "baseline_acceptable": True,
            "selected_acceptable": True,
        },
    ),
)
def test_search_decision_failure_stage_exists_exactly_for_fallbacks(values):
    with pytest.raises(ValueError):
        SearchDecisionRecord(case_id="inconsistent-stage", **values)


@pytest.mark.parametrize(
    ("record", "expected"),
    (
        (
            SearchDecisionRecord(
                case_id="rescue",
                search_ran=True,
                search_overrode=True,
                fallback=False,
                baseline_acceptable=False,
                selected_acceptable=True,
            ),
            SearchDecisionDisposition.RESCUE,
        ),
        (
            SearchDecisionRecord(
                case_id="preservation",
                search_ran=True,
                search_overrode=False,
                fallback=False,
                baseline_acceptable=True,
                selected_acceptable=True,
            ),
            SearchDecisionDisposition.PRESERVED,
        ),
        (
            SearchDecisionRecord(
                case_id="harmful",
                search_ran=True,
                search_overrode=True,
                fallback=False,
                baseline_acceptable=True,
                selected_acceptable=False,
            ),
            SearchDecisionDisposition.HARMFUL_OVERRIDE,
        ),
    ),
)
def test_valid_search_decision_semantics_are_unchanged(record, expected):
    assert record.disposition is expected
