from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace

import pytest

import scripts.development.run_paired_battles as battle_harness
from scripts.development.run_paired_battles import (
    APPROVED_CANDIDATE_ARMS,
    APPROVED_REFERENCE_POLICY,
    MatchSpec,
    PolicyTelemetry,
    REPORT_VERSION,
    build_match_specs,
    run_match,
    summarize_matrix,
    summarize_matches,
)
from pokemon_tcg_ai.policies import Decision
from pokemon_tcg_ai.search.aggregate import (
    ChanceStatus,
    OverrideBasis,
    SearchEvidenceClass,
)
from pokemon_tcg_ai.search.trace import SearchOutcome
from tests import ROOT


def _policy_payload(policy: str) -> dict:
    return {
        "policy": policy,
        "decisions": 4,
        "invalid_selections": 0,
        "callback_errors": [],
        "telemetry_errors": [],
        "fallback_count": 1,
        "decision_latency": {
            "count": 4,
            "total_seconds": 1.0,
            "max_seconds": 0.4,
        },
        "search": {
            "decision_count": 3,
            "opportunity_observation_count": 3,
            "opportunity_count": 2,
            "decision_diagnostic_override_flag_count": 1,
            "trace_confirmed_override_count": 1,
            "override_predicate_comparison_count": 3,
            "override_predicate_mismatch_count": 0,
            "override_count": 1,
            "budget_exhaustion_count": 1,
            "trace_latency": {
                "count": 3,
                "total_seconds": 0.75,
                "max_seconds": 0.3,
            },
        },
        "nonterminal_attack_evaluation": {
            "attempts": 3,
            "successes": 2,
        },
        "stochastic_evaluation": {
            "leaf_count": 2,
            "mean_coverage": 0.25,
        },
    }


def _match(
    *,
    matchup: int,
    pair: int,
    leg: int,
    legal: bool,
    candidate_reward: int | None,
    arm: str = "search",
    candidate_policy: str = "strategic_search",
) -> dict:
    return {
        "candidate_arm": arm,
        "candidate_policy": candidate_policy,
        "reference_policy": "strategic",
        "matchup_index": matchup,
        "pair_index": pair,
        "leg": leg,
        "candidate_seat": leg,
        "policy_seed": 17 + pair,
        "candidate_deck": "candidate.csv",
        "reference_deck": "reference.csv",
        "legal_completion": legal,
        "completion_issues": () if legal else ("non_done_status",),
        "candidate_reward": candidate_reward,
        "candidate": _policy_payload(candidate_policy),
        "reference": _policy_payload("strategic"),
    }


def test_pair_schedule_swaps_seats_without_claiming_a_simulator_seed() -> None:
    specs = build_match_specs(
        (("candidate.csv", "reference.csv"),),
        pairs=2,
        base_seed=17,
    )

    assert [
        (
            spec.pair_index,
            spec.leg,
            spec.candidate_seat,
            spec.candidate_arm,
            spec.candidate_policy_key,
        )
        for spec in specs
    ] == [
        (0, 0, 0, "baseline", "strategic"),
        (0, 0, 0, "search", "strategic_search"),
        (0, 1, 1, "baseline", "strategic"),
        (0, 1, 1, "search", "strategic_search"),
        (1, 0, 0, "baseline", "strategic"),
        (1, 0, 0, "search", "strategic_search"),
        (1, 1, 1, "baseline", "strategic"),
        (1, 1, 1, "search", "strategic_search"),
    ]
    assert [spec.policy_seed for spec in specs] == [
        17,
        17,
        17,
        17,
        18,
        18,
        18,
        18,
    ]
    for offset in range(0, len(specs), 2):
        baseline, search = specs[offset : offset + 2]
        assert baseline.matched_label == search.matched_label
        assert (
            baseline.candidate_deck_path,
            baseline.reference_deck_path,
            baseline.candidate_seat,
            baseline.policy_seed,
        ) == (
            search.candidate_deck_path,
            search.reference_deck_path,
            search.candidate_seat,
            search.policy_seed,
        )


def test_pair_schedule_rejects_an_empty_experiment() -> None:
    with pytest.raises(ValueError, match="pairs must be positive"):
        build_match_specs(
            (("candidate.csv", "reference.csv"),),
            pairs=0,
            base_seed=0,
        )


def test_pair_schedule_requires_both_named_candidate_arms() -> None:
    with pytest.raises(ValueError, match="exactly baseline then search"):
        build_match_specs(
            (("candidate.csv", "reference.csv"),),
            pairs=1,
            base_seed=0,
            candidate_arms=(("search", "strategic_search"),),
        )


def test_summary_uses_only_legal_results_and_keeps_counterfactuals_null() -> None:
    matches = (
        _match(matchup=0, pair=0, leg=0, legal=True, candidate_reward=1),
        _match(matchup=0, pair=0, leg=1, legal=True, candidate_reward=-1),
        _match(matchup=0, pair=1, leg=0, legal=False, candidate_reward=1),
        _match(matchup=0, pair=1, leg=1, legal=True, candidate_reward=0),
    )

    summary = summarize_matches(matches)

    assert summary["legal_completion_rate"] == pytest.approx(0.75)
    assert summary["seat_swapped_pairs_completed"] == 1
    assert summary["candidate_wins"] == 1
    assert summary["reference_wins"] == 1
    assert summary["draws"] == 1
    assert summary["win_differential"] == pytest.approx(0.0)
    assert summary["candidate"]["fallback_rate"] == pytest.approx(0.25)
    assert summary["candidate"]["decision_latency"][
        "mean_seconds"
    ] == pytest.approx(0.25)
    assert summary["candidate"]["search_trace_latency"][
        "mean_seconds"
    ] == pytest.approx(0.25)
    assert summary["candidate"]["search_opportunity_rate"] == pytest.approx(
        2 / 3
    )
    assert summary["candidate"]["override_rate"] == pytest.approx(
        1 / 3
    )
    assert summary["candidate"][
        "decision_diagnostic_override_flag_rate"
    ] == pytest.approx(1 / 3)
    assert summary["candidate"][
        "trace_confirmed_override_rate"
    ] == pytest.approx(1 / 3)
    assert summary["candidate"][
        "override_predicate_mismatch_count"
    ] == 0
    assert summary["candidate"][
        "nonterminal_attack_evaluation_success_rate"
    ] == pytest.approx(2 / 3)
    assert summary["candidate"][
        "stochastic_evaluation_mean_coverage"
    ] == pytest.approx(0.25)
    assert summary["counterfactual_quality"]["available"] is False
    assert summary["counterfactual_quality"]["rescue_rate"] is None
    assert summary["counterfactual_quality"]["harmful_override_rate"] is None


def test_seat_swapped_pair_requires_both_distinct_legs_and_seats() -> None:
    duplicated_leg = (
        _match(matchup=0, pair=0, leg=0, legal=True, candidate_reward=1),
        _match(matchup=0, pair=0, leg=0, legal=True, candidate_reward=-1),
    )

    assert summarize_matches(duplicated_leg)[
        "seat_swapped_pairs_completed"
    ] == 0


def test_matrix_summary_separates_arms_and_matches_only_labels() -> None:
    matches = (
        _match(
            matchup=0,
            pair=0,
            leg=0,
            legal=True,
            candidate_reward=-1,
            arm="baseline",
            candidate_policy="strategic",
        ),
        _match(
            matchup=0,
            pair=0,
            leg=0,
            legal=True,
            candidate_reward=1,
            arm="search",
        ),
        _match(
            matchup=0,
            pair=0,
            leg=1,
            legal=True,
            candidate_reward=-1,
            arm="baseline",
            candidate_policy="strategic",
        ),
        _match(
            matchup=0,
            pair=0,
            leg=1,
            legal=True,
            candidate_reward=1,
            arm="search",
        ),
    )

    summary = summarize_matrix(matches)

    assert summary["matches_scheduled"] == 4
    assert summary["matched_arm_labels_scheduled"] == 2
    assert summary["matched_arm_labels_verified"] == 2
    assert summary["matched_arm_labels_completed"] == 2
    assert summary["matched_arm_label_mismatch_count"] == 0
    assert summary["arms"]["baseline"]["candidate_policy"] == "strategic"
    assert summary["arms"]["search"]["candidate_policy"] == (
        "strategic_search"
    )
    assert summary["arms"]["baseline"]["seat_swapped_pairs_completed"] == 1
    assert summary["arms"]["search"]["seat_swapped_pairs_completed"] == 1
    assert summary["comparison"][
        "search_minus_baseline_win_differential"
    ] == pytest.approx(2.0)
    assert summary["comparison"]["common_completed_label_count"] == 2
    assert summary["comparison"]["common_random_numbers"] is False
    assert summary["counterfactual_quality"]["available"] is False


def test_matrix_report_discloses_matched_labels_without_crn(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(battle_harness, "load_card_db", lambda _path: {})
    monkeypatch.setattr(
        battle_harness,
        "build_definition_link_index",
        lambda _cards: object(),
    )
    monkeypatch.setattr(
        battle_harness,
        "_validated_decks",
        lambda matchups, _cards: {
            path: (index + 1,)
            for index, path in enumerate(
                dict.fromkeys(path for matchup in matchups for path in matchup)
            )
        },
    )

    def fake_run_match(spec, **_kwargs):
        return {
            **_match(
                matchup=spec.matchup_index,
                pair=spec.pair_index,
                leg=spec.leg,
                legal=True,
                candidate_reward=0,
                arm=spec.candidate_arm,
                candidate_policy=spec.candidate_policy_key,
            ),
            "match_id": spec.match_id,
            "matched_label": spec.matched_label,
            "policy_seed": spec.policy_seed,
            "candidate_seat": spec.candidate_seat,
            "candidate_deck": spec.candidate_deck_path,
            "reference_deck": spec.reference_deck_path,
        }

    monkeypatch.setattr(battle_harness, "run_match", fake_run_match)

    report = battle_harness.run_matrix(
        matchups=(("candidate.csv", "reference.csv"),),
        pairs=1,
        base_seed=23,
        candidate_arms=APPROVED_CANDIDATE_ARMS,
        reference_policy_key=APPROVED_REFERENCE_POLICY,
        episode_steps=100,
        card_db_path="unused.csv",
    )

    assert report["matrix_config"]["approved_policy_arms"] is True
    assert report["matrix_config"]["approved_policy_matrix"] is False
    assert report["matrix_config"]["scheduled_games"] == 4
    assert report["candidate_arms"] == [
        {"arm": "baseline", "policy": "strategic"},
        {"arm": "search", "policy": "strategic_search"},
    ]
    randomness = report["randomness_contract"]
    assert randomness["same_policy_base_seed_across_candidate_arms"] is True
    assert randomness["same_reference_policy_across_candidate_arms"] is True
    assert randomness["simulator_rng_controlled"] is False
    assert randomness["simulator_seed"] is None
    assert randomness["common_random_numbers"] is False
    assert randomness["matched_across_candidate_arms_on"] == [
        "candidate_deck",
        "reference_deck",
        "candidate_seat",
        "policy_seed",
    ]
    assert report["summary"]["matched_arm_labels_verified"] == 2

    approved = battle_harness.run_matrix(
        matchups=battle_harness.DEFAULT_MATCHUPS,
        pairs=2,
        base_seed=23,
        candidate_arms=APPROVED_CANDIDATE_ARMS,
        reference_policy_key=APPROVED_REFERENCE_POLICY,
        episode_steps=100,
        card_db_path="unused.csv",
    )
    assert approved["matrix_config"]["approved_policy_matrix"] is True
    assert approved["matrix_config"]["scheduled_games"] == 24


def test_matrix_comparison_uses_only_labels_legal_in_both_arms() -> None:
    matches = (
        _match(
            matchup=0,
            pair=0,
            leg=0,
            legal=True,
            candidate_reward=-1,
            arm="baseline",
            candidate_policy="strategic",
        ),
        _match(
            matchup=0,
            pair=0,
            leg=0,
            legal=False,
            candidate_reward=None,
            arm="search",
        ),
        _match(
            matchup=0,
            pair=0,
            leg=1,
            legal=True,
            candidate_reward=1,
            arm="baseline",
            candidate_policy="strategic",
        ),
        _match(
            matchup=0,
            pair=0,
            leg=1,
            legal=True,
            candidate_reward=-1,
            arm="search",
        ),
    )

    summary = summarize_matrix(matches)

    comparison = summary["comparison"]
    assert comparison["common_completed_label_count"] == 1
    assert comparison["baseline_win_differential"] == 1.0
    assert comparison["search_win_differential"] == -1.0
    assert comparison["search_minus_baseline_win_differential"] == -2.0


def test_matrix_rejects_mismatched_arm_policy_or_seat_labels() -> None:
    wrong_policy = _match(
        matchup=0,
        pair=0,
        leg=0,
        legal=True,
        candidate_reward=1,
        arm="baseline",
        candidate_policy="strategic_search",
    )
    search = _match(
        matchup=0,
        pair=0,
        leg=0,
        legal=True,
        candidate_reward=1,
        arm="search",
    )
    summary = summarize_matrix((wrong_policy, search))
    assert summary["matched_arm_labels_verified"] == 0
    assert summary["matched_arm_label_mismatch_count"] == 1
    assert summary["comparison"]["common_completed_label_count"] == 0
    assert summary["comparison"][
        "search_minus_baseline_win_differential"
    ] is None


@pytest.mark.parametrize(
    ("rewards", "expected"),
    (
        ((1, -1), True),
        ((-1.0, 1.0), True),
        ((0, 0), True),
        ((1, 1), False),
        ((2, -2), False),
        ((True, -1), False),
        ((float("nan"), 0), False),
    ),
)
def test_terminal_reward_contract_is_exact(rewards, expected) -> None:
    assert battle_harness._terminal_rewards_are_valid(rewards) is expected


def _match_spec(*, candidate_seat: int = 0) -> MatchSpec:
    return MatchSpec(
        candidate_arm="search",
        candidate_policy_key="strategic_search",
        matchup_index=0,
        pair_index=0,
        leg=candidate_seat,
        policy_seed=17,
        candidate_seat=candidate_seat,
        candidate_deck_path="candidate.csv",
        reference_deck_path="reference.csv",
    )


def test_run_match_uses_env_factory_and_extracts_legal_seat_reward(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        battle_harness,
        "_make_policy",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )
    factory_calls = []

    class FakeEnvironment:
        def run(self, agents):
            assert len(agents) == 2
            return [
                (
                    SimpleNamespace(status="DONE", reward=-1),
                    SimpleNamespace(status="DONE", reward=1),
                )
            ]

    def env_factory(*args, **kwargs):
        factory_calls.append((args, kwargs))
        return FakeEnvironment()

    result = run_match(
        _match_spec(candidate_seat=1),
        reference_policy_key="strategic",
        cards={},
        definition_index=object(),
        decks={"candidate.csv": (1,), "reference.csv": (2,)},
        episode_steps=10,
        env_factory=env_factory,
    )

    assert factory_calls == [
        (("cabt",), {"configuration": {"episodeSteps": 10}, "debug": False})
    ]
    assert result["legal_completion"] is True
    assert result["candidate_reward"] == 1
    assert result["statuses"] == ["DONE", "DONE"]
    assert result["completion_issues"] == []


def test_run_match_records_environment_exception_with_partial_final_step(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(
        battle_harness,
        "_make_policy",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )

    class PartialEnvironment:
        steps = ((SimpleNamespace(reward=None),),)

        def run(self, _agents):
            raise RuntimeError("injected environment failure")

    result = run_match(
        _match_spec(),
        reference_policy_key="strategic",
        cards={},
        definition_index=object(),
        decks={"candidate.csv": (1,), "reference.csv": (2,)},
        episode_steps=10,
        env_factory=lambda *_args, **_kwargs: PartialEnvironment(),
    )

    assert result["legal_completion"] is False
    assert result["environment_exception"] == {
        "type": "RuntimeError",
        "message": "injected environment failure",
    }
    assert result["statuses"] == ["MISSING"]
    assert result["rewards"] == [None]
    assert set(result["completion_issues"]) >= {
        "environment_exception",
        "invalid_final_agent_count",
        "non_done_status",
        "invalid_final_rewards",
    }


def test_runner_resolves_relative_inputs_from_repository_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loaded_paths = []
    monkeypatch.setattr(
        battle_harness,
        "load_deck",
        lambda path: loaded_paths.append(path) or [1] * 60,
    )
    monkeypatch.setattr(battle_harness, "validate_deck", lambda *_args: ())

    decks = battle_harness._validated_decks(
        (("relative/candidate.csv", "relative/reference.csv"),),
        {},
    )

    assert set(decks) == {
        "relative/candidate.csv",
        "relative/reference.csv",
    }
    assert loaded_paths == [
        ROOT / "relative" / "candidate.csv",
        ROOT / "relative" / "reference.csv",
    ]
    assert battle_harness._repo_input_path("data/cards.csv") == (
        ROOT / "data" / "cards.csv"
    )


def test_policy_telemetry_reads_search_evidence_without_inventing_labels() -> None:
    trace = SimpleNamespace(
        elapsed_seconds=0.25,
        budget_config=SimpleNamespace(
            wall_time_seconds=1.0,
            native_step_limit=256,
            world_limit=8,
            candidate_limit=8,
            prompt_depth_limit=32,
        ),
        budget_usage=SimpleNamespace(
            native_steps=8,
            worlds_started=2,
            worlds_completed=2,
        ),
        fallback_reason=(),
        structured_reasons=(
            SimpleNamespace(code="candidate_budget_applied"),
        ),
        outcome=SearchOutcome.SEARCH_OVERRIDE,
        candidates=(
            SimpleNamespace(
                candidate_id="attack",
                role_tags=("option:attack",),
            ),
        ),
        leaf_evaluations=(
            SimpleNamespace(
                candidate_id="attack",
                terminal_result=None,
                failure_code=None,
                utility=0.5,
                chance_status=ChanceStatus.UNCONTROLLED,
                chance_method=None,
                chance_coverage=0.0,
            ),
        ),
        root_observation_fingerprint="root",
        fingerprint="trace",
        heuristic_baseline="baseline",
        chosen_candidate="attack",
        override_basis=OverrideBasis.PAIRED_CATEGORICAL,
        override_evidence_class=SearchEvidenceClass.PROFILE_DEPENDENT,
        override_reason=("exact_root_outcome_outranks_baseline",),
        candidate_chance_analysis=SimpleNamespace(
            attempted_count=2,
            certificate_count=1,
            rejected_count=1,
            comparable_pair_count=0,
            dominance_pair_count=0,
            reordered_candidate_count=0,
            candidates=(
                SimpleNamespace(
                    disposition="record",
                    reason_codes=("chance_candidate_certificate_built",),
                ),
                SimpleNamespace(
                    disposition="not_evaluated",
                    reason_codes=("chance_candidate_not_pure_fixed_self_draw",),
                ),
            ),
        ),
    )
    policy = SimpleNamespace(
        last_pipeline_result=SimpleNamespace(
            search=SimpleNamespace(
                gate=SimpleNamespace(should_search=True),
                trace=trace,
            )
        )
    )
    telemetry = PolicyTelemetry(
        policy_key="strategic_search",
        role="candidate",
    )
    telemetry.record_decision(
        parsed=SimpleNamespace(
            actionable_prompt=SimpleNamespace(options=()),
        ),
        decision=Decision(
            selected_indices=(),
            diagnostics={
                "search_outcome": SearchOutcome.SEARCH_OVERRIDE.value,
                # Deliberately disagree with the trace to prove the two
                # telemetry predicates remain distinct and auditable.
                "search_override": False,
            },
        ),
        elapsed_seconds=0.3,
        policy=policy,
    )

    payload = telemetry.to_payload()
    assert payload["search"]["opportunity_count"] == 1
    assert payload["search"][
        "decision_diagnostic_override_flag_count"
    ] == 0
    assert payload["search"][
        "decision_diagnostic_override_flag_rate"
    ] == 0.0
    assert payload["search"]["trace_confirmed_override_count"] == 1
    assert payload["search"]["trace_confirmed_override_rate"] == 1.0
    assert len(
        payload["search"]["trace_confirmed_override_records"]
    ) == 1
    assert payload["search"]["override_predicate_comparison_count"] == 1
    assert payload["search"]["override_predicate_mismatch_count"] == 1
    assert payload["search"]["override_predicate_mismatch_rate"] == 1.0
    assert payload["search"]["override_count"] == 0
    assert payload["search"]["override_rate"] == 0.0
    assert len(payload["search"]["override_records"]) == 1
    assert payload["search"]["override_compatibility_aliases"] == {
        "override_count": "decision_diagnostic_override_flag_count",
        "override_rate": "decision_diagnostic_override_flag_rate",
        "override_records": "trace_confirmed_override_records",
    }
    assert payload["search"]["budget_exhaustion_count"] == 0
    assert payload["search"]["budget_configurations"] == [
        {
            "wall_time_seconds": 1.0,
            "native_step_limit": 256,
            "world_limit": 8,
            "candidate_limit": 8,
            "prompt_depth_limit": 32,
            "decision_count": 1,
        }
    ]
    assert payload["nonterminal_attack_evaluation"]["success_rate"] == 1.0
    assert payload["stochastic_evaluation"]["mean_coverage"] == 0.0
    analytic = payload["analytic_candidate_chance"]
    assert analytic["candidate_attempt_count"] == 2
    assert analytic["certificate_count"] == 1
    assert analytic["rejected_count"] == 1
    assert analytic["reordered_candidate_count"] == 0
    assert analytic["rejection_reason_counts"] == {
        "chance_candidate_not_pure_fixed_self_draw": 1
    }
    assert analytic["native_leaf_evidence_authority"] is False
    assert analytic["override_authority"] is False
    assert analytic["separate_from_native_leaf_chance"] is True
    assert payload["counterfactual_quality"]["available"] is False
    assert payload["counterfactual_quality"]["rescue_count"] is None


def test_policy_telemetry_retains_caught_pipeline_failure_diagnostics() -> None:
    telemetry = PolicyTelemetry(
        policy_key="strategic_search",
        role="candidate",
    )
    decision = Decision(
        selected_indices=(),
        diagnostics={
            "search_outcome": SearchOutcome.FALLBACK.value,
            "search_fallback": "pipeline_failure",
            "search_error_type": "ValueError",
            "search_error": "injected diagnostic failure",
        },
    )
    for _ in range(2):
        telemetry.record_decision(
            parsed=SimpleNamespace(
                actionable_prompt=SimpleNamespace(options=()),
            ),
            decision=decision,
            elapsed_seconds=0.01,
            policy=SimpleNamespace(),
        )

    payload = telemetry.to_payload()

    assert payload["fallback_count"] == 2
    assert payload["fallback_diagnostics"] == {
        "reason_counts": {"pipeline_failure": 2},
        "error_type_counts": {"ValueError": 2},
        "error_examples": [
            {
                "reason": "pipeline_failure",
                "error_type": "ValueError",
                "message": "injected diagnostic failure",
            }
        ],
    }


def test_telemetry_failure_does_not_change_a_valid_policy_action(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt = SimpleNamespace(
        options=(object(),),
        validate_selection=lambda selected: () if selected == (0,) else ("bad",),
    )
    parsed = SimpleNamespace(actionable_prompt=prompt)
    monkeypatch.setattr(
        battle_harness,
        "parse_observation",
        lambda *_args, **_kwargs: parsed,
    )
    policy = SimpleNamespace(
        decide=lambda _parsed: Decision(selected_indices=(0,)),
    )
    telemetry = PolicyTelemetry(policy_key="first", role="candidate")
    monkeypatch.setattr(
        telemetry,
        "record_decision",
        lambda **_kwargs: (_ for _ in ()).throw(RuntimeError("trace drift")),
    )
    agent = battle_harness.TrackedPolicyAgent(
        policy=policy,
        deck=(1,),
        definition_index=object(),
        telemetry=telemetry,
    )

    assert agent({"select": {"context": 0}}) == [0]
    assert telemetry.callback_errors == []
    assert telemetry.telemetry_errors == [
        {"type": "RuntimeError", "message": "trace drift"}
    ]


def test_cli_help_exposes_the_pairing_controls() -> None:
    result = subprocess.run(
        [
            sys.executable,
            "scripts/development/run_paired_battles.py",
            "--help",
        ],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr
    assert REPORT_VERSION == "paired-battle-evaluation.v2"
    assert APPROVED_CANDIDATE_ARMS == (
        ("baseline", "strategic"),
        ("search", "strategic_search"),
    )
    assert APPROVED_REFERENCE_POLICY == "strategic"
    assert "--baseline-policy" in result.stdout
    assert "--search-policy" in result.stdout
    assert "--reference-policy" in result.stdout
    assert "--matchup CANDIDATE_DECK REFERENCE_DECK" in result.stdout
    assert "--pairs" in result.stdout
