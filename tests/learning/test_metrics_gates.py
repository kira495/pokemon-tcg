from __future__ import annotations

import unittest
from dataclasses import replace
from functools import lru_cache

from pokemon_tcg_ai.component_identity import (
    ComponentKind,
    ComponentReference,
)
from pokemon_tcg_ai.heuristics.contracts import (
    DeckEvolutionGraph,
    MechanicRole,
    MechanicRoleEvidence,
    RolePolarity,
    SemanticSupport,
)
from pokemon_tcg_ai.heuristics.deck_profile import (
    recompute_deck_profile_fingerprint,
)
from pokemon_tcg_ai.learning import (
    CandidateArtifactProvenance,
    EvaluationGame,
    EvaluationSamplingContract,
    EvaluationSamplingUnit,
    EvaluationValidationError,
    GameOutcome,
    GateValidationError,
    GeneralizationAxis,
    GeneralizationEvidence,
    GeneralizationGateConfig,
    HoldoutContract,
    LearningDataset,
    SparseFeatures,
    SparseLinearLeafValue,
    SplitUnit,
    ValueExample,
    ValueTrainingConfig,
    build_dataset_manifest,
    build_holdout_split,
    compare_policy_evaluations,
    canonical_fingerprint,
    dataset_jsonl,
    model_artifact_data,
    run_generalization_gate,
    serialize_model_artifact,
    summarize_policy_evaluation,
    training_corpus_fingerprint,
)

from tests.learning.test_advisors import _baseline_inputs


_PROFILE_REGISTRY = {}


@lru_cache(maxsize=None)
def _profile_for_source(name: str):
    source_shapes = {
        "deck:train": ("known-deck", (100,), (MechanicRole.ATTACK_DAMAGE,)),
        "deck:test": ("held-out-deck", (101,), (MechanicRole.GUST,)),
        "card:train": ("deck-a", (100,), (MechanicRole.ATTACK_DAMAGE,)),
        "card:test": ("deck-b", (101,), (MechanicRole.ATTACK_DAMAGE,)),
        "mechanic:train": (
            "deck-a",
            (100,),
            (MechanicRole.ATTACK_DAMAGE,),
        ),
        "mechanic:test": ("deck-b", (101,), (MechanicRole.GUST,)),
        "candidate:training": (
            "training-deck",
            (100,),
            (MechanicRole.ATTACK_DAMAGE,),
        ),
        "opponent-deck": ("opponent-deck", (300,), ()),
    }
    deck_fingerprint, card_ids, roles = source_shapes[name]
    cards, _, _, base = _baseline_inputs()
    evidence = tuple(
        MechanicRoleEvidence(
            role=role,
            source_component=ComponentReference(
                card_id=card_ids[0],
                kind=ComponentKind.UNKNOWN,
                component_index=index,
            ),
            effect_ids=(f"{name}:{role.value}",),
            semantic_status=SemanticSupport.EXACT,
            confidence=1.0,
            polarity=RolePolarity.BENEFICIAL,
            ontology_version="test-ontology",
        )
        for index, role in enumerate(roles)
    )
    profile = replace(
        base,
        deck_fingerprint=deck_fingerprint,
        profile_fingerprint="0" * 64,
        definition_fingerprint=canonical_fingerprint(
            {"definitions": name}
        ),
        card_counts={card_id: 1 for card_id in card_ids},
        cards=tuple(cards[card_id] for card_id in card_ids),
        evolution_graph=DeckEvolutionGraph(
            edges=(),
            paths_by_target={card_id: ((card_id,),) for card_id in card_ids},
        ),
        attack_blueprints=(),
        role_evidence=evidence,
        capability_sources=(),
        energy_supply=(),
        search_access=(),
        recovery_access=(),
        prize_liabilities=(),
        unknown_capabilities=(),
        diagnostics=(),
    )
    profile = replace(
        profile,
        profile_fingerprint=recompute_deck_profile_fingerprint(profile),
    )
    _PROFILE_REGISTRY[profile.profile_fingerprint] = profile
    return profile


def _source(name: str) -> dict[str, str]:
    profile = _profile_for_source(name)
    return {
        "source_profile_fingerprint": profile.profile_fingerprint,
        "source_definition_fingerprint": profile.definition_fingerprint,
    }


def _source_profiles():
    for name in (
        "deck:train",
        "deck:test",
        "card:train",
        "card:test",
        "mechanic:train",
        "mechanic:test",
        "candidate:training",
        "opponent-deck",
    ):
        _profile_for_source(name)
    return tuple(
        _PROFILE_REGISTRY[key] for key in sorted(_PROFILE_REGISTRY)
    )


def _games(
    *,
    axis: GeneralizationAxis,
    policy_id: str,
    outcome: GameOutcome,
    count: int = 12,
    fallback_count: int = 0,
    illegal_decisions: int = 0,
    hard_oracle_decisions: int = 1,
    hard_oracle_violations: int = 0,
) -> tuple[EvaluationGame, ...]:
    deck_fingerprint = (
        "held-out-deck"
        if axis is GeneralizationAxis.DECK
        else "deck-b"
    )
    if policy_id == "candidate":
        provenance = _provenance()
        policy_artifact = provenance.artifact_fingerprint
        policy_configuration = (
            provenance.policy_configuration_fingerprint
        )
    else:
        policy_artifact = canonical_fingerprint(
            {"artifact": policy_id}
        )
        policy_configuration = canonical_fingerprint(
            {"config": policy_id}
        )
    opponent_artifact = canonical_fingerprint(
        {"artifact": "opponent-population"}
    )
    opponent_configuration = canonical_fingerprint(
        {"config": "opponent-population"}
    )
    deck_source = _source(f"{axis.value}:test")
    opponent_deck_source = _source("opponent-deck")
    games: list[EvaluationGame] = []
    for index in range(count):
        for seat in (0, 1):
            games.append(
                EvaluationGame(
                    game_id=f"{axis.value}:{policy_id}:{index}:{seat}",
                    scenario_id=f"{axis.value}:scenario:{index}",
                    split_unit_id=f"{axis.value}:test",
                    policy_id=policy_id,
                    opponent_policy_id="opponent-population",
                    policy_artifact_fingerprint=policy_artifact,
                    policy_configuration_fingerprint=(
                        policy_configuration
                    ),
                    opponent_artifact_fingerprint=opponent_artifact,
                    opponent_configuration_fingerprint=(
                        opponent_configuration
                    ),
                    policy_seat=seat,
                    randomization_group=f"{axis.value}:rng:{index}",
                    seed=index,
                    deck_fingerprint=deck_fingerprint,
                    deck_profile_fingerprint=deck_source[
                        "source_profile_fingerprint"
                    ],
                    deck_definition_fingerprint=deck_source[
                        "source_definition_fingerprint"
                    ],
                    opponent_deck_fingerprint="opponent-deck",
                    opponent_deck_profile_fingerprint=(
                        opponent_deck_source[
                            "source_profile_fingerprint"
                        ]
                    ),
                    opponent_deck_definition_fingerprint=(
                        opponent_deck_source[
                            "source_definition_fingerprint"
                        ]
                    ),
                    trace_fingerprint=canonical_fingerprint(
                        {
                            "trace": (
                                axis.value,
                                policy_id,
                                index,
                                seat,
                            )
                        }
                    ),
                    replay_fingerprint=canonical_fingerprint(
                        {
                            "replay": (
                                axis.value,
                                policy_id,
                                index,
                                seat,
                            )
                        }
                    ),
                    outcome=outcome,
                    decision_count=10,
                    fallback_count=fallback_count,
                    illegal_decisions=illegal_decisions,
                    hard_oracle_decisions=hard_oracle_decisions,
                    hard_oracle_violations=hard_oracle_violations,
                )
            )
    return tuple(games)


def _manifest(axis: GeneralizationAxis):
    if axis is GeneralizationAxis.DECK:
        train = SplitUnit.from_deck_profile(
            unit_id="deck:train",
            group_ids=("deck-train",),
            profile=_profile_for_source("deck:train"),
        )
        test = SplitUnit.from_deck_profile(
            unit_id="deck:test",
            group_ids=("deck-test",),
            profile=_profile_for_source("deck:test"),
        )
        token = "held-out-deck"
    elif axis is GeneralizationAxis.CARD:
        train = SplitUnit.from_deck_profile(
            unit_id="card:train",
            group_ids=("card-train",),
            profile=_profile_for_source("card:train"),
        )
        test = SplitUnit.from_deck_profile(
            unit_id="card:test",
            group_ids=("card-test",),
            profile=_profile_for_source("card:test"),
        )
        token = test.card_fingerprints[0]
    else:
        train = SplitUnit.from_deck_profile(
            unit_id="mechanic:train",
            group_ids=("mechanic-train",),
            profile=_profile_for_source("mechanic:train"),
        )
        test = SplitUnit.from_deck_profile(
            unit_id="mechanic:test",
            group_ids=("mechanic-test",),
            profile=_profile_for_source("mechanic:test"),
        )
        token = MechanicRole.GUST.value
    return build_holdout_split(
        (train, test),
        contract=HoldoutContract(
            axis=axis,
            validation_tokens=(),
            test_tokens=(token,),
        ),
    )


def _provenance():
    dataset = LearningDataset(
        value_examples=(
            ValueExample(
                example_id="training-example",
                group_id="training-group",
                deck_fingerprint="training-deck",
                features=SparseFeatures.from_mapping(
                    {"state.progress": 0.25}
                ),
                target_utility=0.0,
            ),
        )
    )
    manifest = build_dataset_manifest(dataset)
    frozen_jsonl = dataset_jsonl(dataset)
    training_units = (
        SplitUnit.from_deck_profile(
            unit_id="training-unit",
            group_ids=("training-group",),
            profile=_profile_for_source("candidate:training"),
        ),
    )
    corpus_fingerprint = training_corpus_fingerprint(
        dataset_manifest=manifest,
        training_dataset_jsonl=frozen_jsonl,
        training_units=training_units,
    )
    model = SparseLinearLeafValue(
        weights=(),
        bias=0.0,
        calibration=None,
        training_dataset_fingerprint=corpus_fingerprint,
        training_config=ValueTrainingConfig(),
    )
    artifact = model_artifact_data(model)
    return CandidateArtifactProvenance(
        policy_id="candidate",
        policy_configuration_fingerprint=canonical_fingerprint(
            {"config": "candidate"}
        ),
        artifact_serialized=serialize_model_artifact(model),
        artifact_fingerprint=artifact["artifact_fingerprint"],
        artifact_training_dataset_fingerprint=corpus_fingerprint,
        training_dataset_manifest=manifest,
        training_dataset_jsonl=frozen_jsonl,
        training_units=training_units,
    )


def _sampling(axis: GeneralizationAxis, manifest, count: int = 12):
    return EvaluationSamplingContract(
        axis=axis,
        split_manifest_fingerprint=manifest.fingerprint,
        baseline_policy_id="baseline",
        baseline_artifact_fingerprint=canonical_fingerprint(
            {"artifact": "baseline"}
        ),
        baseline_configuration_fingerprint=canonical_fingerprint(
            {"config": "baseline"}
        ),
        samples=tuple(
            EvaluationSamplingUnit(
                split_unit_id=f"{axis.value}:test",
                opponent_policy_id="opponent-population",
                opponent_artifact_fingerprint=canonical_fingerprint(
                    {"artifact": "opponent-population"}
                ),
                opponent_configuration_fingerprint=canonical_fingerprint(
                    {"config": "opponent-population"}
                ),
                opponent_deck_fingerprint="opponent-deck",
                opponent_deck_profile_fingerprint=_source(
                    "opponent-deck"
                )["source_profile_fingerprint"],
                opponent_deck_definition_fingerprint=_source(
                    "opponent-deck"
                )["source_definition_fingerprint"],
                seed=index,
                randomization_group=f"{axis.value}:rng:{index}",
            )
            for index in range(count)
        ),
    )


class SeatBalancedMetricsTest(unittest.TestCase):
    def test_incomplete_seat_pair_is_rejected(self) -> None:
        game = _games(
            axis=GeneralizationAxis.DECK,
            policy_id="candidate",
            outcome=GameOutcome.WIN,
            count=1,
        )[0]
        with self.assertRaisesRegex(
            EvaluationValidationError, "complete two-seat pair"
        ):
            summarize_policy_evaluation((game,))

    def test_comparison_is_paired_by_seed_deck_and_seat(self) -> None:
        candidate = _games(
            axis=GeneralizationAxis.DECK,
            policy_id="candidate",
            outcome=GameOutcome.WIN,
        )
        baseline = _games(
            axis=GeneralizationAxis.DECK,
            policy_id="baseline",
            outcome=GameOutcome.LOSS,
        )

        comparison = compare_policy_evaluations(
            candidate, baseline, confidence_level=0.80
        )

        self.assertEqual(
            EvaluationGame.from_data(candidate[0].to_data()),
            candidate[0],
        )
        self.assertEqual(comparison.candidate.pair_count, 12)
        self.assertEqual(comparison.mean_score_delta, 1.0)
        self.assertGreater(comparison.delta_lower_confidence_bound, 0.0)
        self.assertEqual(comparison.seat_delta_gap, 0.0)

    def test_renaming_duplicate_sampling_units_cannot_inflate_evidence(
        self,
    ) -> None:
        games = _games(
            axis=GeneralizationAxis.DECK,
            policy_id="candidate",
            outcome=GameOutcome.WIN,
            count=1,
        )
        duplicates = tuple(
            replace(
                game,
                game_id=game.game_id + ":duplicate",
                scenario_id=game.scenario_id + ":duplicate",
                trace_fingerprint=canonical_fingerprint(
                    {"duplicate_trace": game.game_id}
                ),
                replay_fingerprint=canonical_fingerprint(
                    {"duplicate_replay": game.game_id}
                ),
            )
            for game in games
        )
        with self.assertRaisesRegex(
            EvaluationValidationError, "duplicate.*sampling unit"
        ):
            summarize_policy_evaluation((*games, *duplicates))


class GeneralizationGateTest(unittest.TestCase):
    def test_training_inventory_is_bound_into_candidate_artifact(self) -> None:
        provenance = _provenance()
        tampered_units = (
            replace(
                provenance.training_units[0],
                card_fingerprints=("different-card",),
                inventory_fingerprint="",
            ),
        )
        with self.assertRaisesRegex(
            GateValidationError, "card/mechanic inventory"
        ):
            replace(
                provenance,
                training_units=tampered_units,
                fingerprint="",
            )

    def test_games_must_match_precommitted_seed_opponent_schedule(
        self,
    ) -> None:
        manifest = _manifest(GeneralizationAxis.DECK)
        with self.assertRaisesRegex(
            GateValidationError, "precommitted sampling contract"
        ):
            GeneralizationEvidence(
                axis=GeneralizationAxis.DECK,
                split_manifest=manifest,
                sampling_contract=_sampling(
                    GeneralizationAxis.DECK, manifest, count=12
                ),
                candidate_provenance=_provenance(),
                candidate_games=_games(
                    axis=GeneralizationAxis.DECK,
                    policy_id="candidate",
                    outcome=GameOutcome.WIN,
                    count=11,
                ),
                baseline_games=_games(
                    axis=GeneralizationAxis.DECK,
                    policy_id="baseline",
                    outcome=GameOutcome.LOSS,
                    count=11,
                ),
            )

    def test_gate_rejects_rehashed_self_attested_source_inventory(
        self,
    ) -> None:
        original = _manifest(GeneralizationAxis.CARD)
        train = original.unit("card:train")
        forged_test = replace(
            original.unit("card:test"),
            card_fingerprints=("forged-held-out-card",),
            inventory_fingerprint="",
        )
        forged_manifest = build_holdout_split(
            (train, forged_test),
            contract=HoldoutContract(
                axis=GeneralizationAxis.CARD,
                validation_tokens=(),
                test_tokens=("forged-held-out-card",),
            ),
        )
        evidence = GeneralizationEvidence(
            axis=GeneralizationAxis.CARD,
            split_manifest=forged_manifest,
            sampling_contract=_sampling(
                GeneralizationAxis.CARD,
                forged_manifest,
            ),
            candidate_provenance=_provenance(),
            candidate_games=_games(
                axis=GeneralizationAxis.CARD,
                policy_id="candidate",
                outcome=GameOutcome.WIN,
            ),
            baseline_games=_games(
                axis=GeneralizationAxis.CARD,
                policy_id="baseline",
                outcome=GameOutcome.LOSS,
            ),
        )

        with self.assertRaisesRegex(
            GateValidationError, "authoritative deck profile"
        ):
            run_generalization_gate(
                (evidence,),
                source_profiles=_source_profiles(),
                config=GeneralizationGateConfig(
                    required_axes=(GeneralizationAxis.CARD,),
                    minimum_pairs_per_axis=1,
                    minimum_delta_lower_bound=-1.0,
                ),
            )

    def test_gate_fails_closed_on_missing_or_forged_source_profile(
        self,
    ) -> None:
        manifest = _manifest(GeneralizationAxis.DECK)
        evidence = GeneralizationEvidence(
            axis=GeneralizationAxis.DECK,
            split_manifest=manifest,
            sampling_contract=_sampling(
                GeneralizationAxis.DECK,
                manifest,
            ),
            candidate_provenance=_provenance(),
            candidate_games=_games(
                axis=GeneralizationAxis.DECK,
                policy_id="candidate",
                outcome=GameOutcome.WIN,
            ),
            baseline_games=_games(
                axis=GeneralizationAxis.DECK,
                policy_id="baseline",
                outcome=GameOutcome.LOSS,
            ),
        )
        test_profile_id = manifest.unit(
            "deck:test"
        ).source_profile_fingerprint
        missing = tuple(
            profile
            for profile in _source_profiles()
            if profile.profile_fingerprint != test_profile_id
        )
        with self.assertRaisesRegex(
            GateValidationError, "authoritative source profile is missing"
        ):
            run_generalization_gate(
                (evidence,),
                source_profiles=missing,
                config=GeneralizationGateConfig(
                    required_axes=(GeneralizationAxis.DECK,),
                ),
            )

        authentic_test_profile = _profile_for_source("deck:test")
        forged_cards = replace(
            authentic_test_profile,
            cards=(
                replace(
                    authentic_test_profile.cards[0],
                    name="forged card definition",
                ),
            ),
        )
        with self.assertRaisesRegex(
            GateValidationError, "differs from its exact payload"
        ):
            run_generalization_gate(
                (evidence,),
                source_profiles=(
                    *(
                        profile
                        for profile in _source_profiles()
                        if profile.profile_fingerprint
                        != authentic_test_profile.profile_fingerprint
                    ),
                    forged_cards,
                ),
                config=GeneralizationGateConfig(
                    required_axes=(GeneralizationAxis.DECK,),
                ),
            )

        forged = replace(
            _profile_for_source("deck:test"),
            profile_fingerprint=canonical_fingerprint(
                {"forged": "profile"}
            ),
        )
        with self.assertRaisesRegex(
            GateValidationError, "differs from its exact payload"
        ):
            run_generalization_gate(
                (evidence,),
                source_profiles=(*_source_profiles(), forged),
                config=GeneralizationGateConfig(
                    required_axes=(GeneralizationAxis.DECK,),
                ),
            )

    def test_baseline_runtime_and_integrity_are_not_post_hoc(self) -> None:
        manifest = _manifest(GeneralizationAxis.DECK)
        sampling = _sampling(GeneralizationAxis.DECK, manifest)
        wrong_runtime = tuple(
            replace(
                game,
                policy_artifact_fingerprint=canonical_fingerprint(
                    {"artifact": "uncommitted-baseline"}
                ),
            )
            for game in _games(
                axis=GeneralizationAxis.DECK,
                policy_id="baseline",
                outcome=GameOutcome.LOSS,
            )
        )
        with self.assertRaisesRegex(
            GateValidationError, "precommitted runtime"
        ):
            GeneralizationEvidence(
                axis=GeneralizationAxis.DECK,
                split_manifest=manifest,
                sampling_contract=sampling,
                candidate_provenance=_provenance(),
                candidate_games=_games(
                    axis=GeneralizationAxis.DECK,
                    policy_id="candidate",
                    outcome=GameOutcome.WIN,
                ),
                baseline_games=wrong_runtime,
            )

        evidence = GeneralizationEvidence(
            axis=GeneralizationAxis.DECK,
            split_manifest=manifest,
            sampling_contract=sampling,
            candidate_provenance=_provenance(),
            candidate_games=_games(
                axis=GeneralizationAxis.DECK,
                policy_id="candidate",
                outcome=GameOutcome.WIN,
            ),
            baseline_games=_games(
                axis=GeneralizationAxis.DECK,
                policy_id="baseline",
                outcome=GameOutcome.LOSS,
                illegal_decisions=1,
            ),
        )
        report = run_generalization_gate(
            (evidence,),
            source_profiles=_source_profiles(),
            config=GeneralizationGateConfig(
                required_axes=(GeneralizationAxis.DECK,),
                minimum_pairs_per_axis=1,
                minimum_delta_lower_bound=-1.0,
                confidence_level=0.80,
            ),
        )
        failed_codes = {
            check.code for check in report.checks if not check.passed
        }
        self.assertIn(
            "maximum_baseline_illegal_decisions", failed_codes
        )

    def test_all_three_held_out_axes_can_pass_only_with_real_games(self) -> None:
        provenance = _provenance()
        self.assertEqual(
            CandidateArtifactProvenance.from_data(provenance.to_data()),
            provenance,
        )
        evidences = tuple(
            GeneralizationEvidence(
                axis=axis,
                split_manifest=(manifest := _manifest(axis)),
                sampling_contract=_sampling(axis, manifest),
                candidate_provenance=provenance,
                candidate_games=_games(
                    axis=axis,
                    policy_id="candidate",
                    outcome=GameOutcome.WIN,
                ),
                baseline_games=_games(
                    axis=axis,
                    policy_id="baseline",
                    outcome=GameOutcome.LOSS,
                ),
            )
            for axis in GeneralizationAxis
        )
        config = GeneralizationGateConfig(
            minimum_pairs_per_axis=12,
            minimum_mean_score_delta=0.5,
            minimum_delta_lower_bound=0.1,
            confidence_level=0.80,
            maximum_absolute_candidate_seat_gap=0.0,
            maximum_absolute_delta_seat_gap=0.0,
        )

        report = run_generalization_gate(
            evidences,
            source_profiles=_source_profiles(),
            config=config,
        )

        self.assertTrue(report.passed)
        self.assertEqual(len(report.comparisons), 3)
        self.assertTrue(report.report_fingerprint)

    def test_missing_axis_and_legality_regression_fail_promotion(self) -> None:
        deck_manifest = _manifest(GeneralizationAxis.DECK)
        deck_evidence = GeneralizationEvidence(
            axis=GeneralizationAxis.DECK,
            split_manifest=deck_manifest,
            sampling_contract=_sampling(
                GeneralizationAxis.DECK, deck_manifest
            ),
            candidate_provenance=_provenance(),
            candidate_games=_games(
                axis=GeneralizationAxis.DECK,
                policy_id="candidate",
                outcome=GameOutcome.WIN,
                illegal_decisions=1,
            ),
            baseline_games=_games(
                axis=GeneralizationAxis.DECK,
                policy_id="baseline",
                outcome=GameOutcome.LOSS,
            ),
        )
        report = run_generalization_gate(
            (deck_evidence,),
            source_profiles=_source_profiles(),
            config=GeneralizationGateConfig(
                minimum_pairs_per_axis=1,
                minimum_delta_lower_bound=-1.0,
                confidence_level=0.80,
            ),
        )

        self.assertFalse(report.passed)
        failed_codes = {
            (check.axis, check.code)
            for check in report.checks
            if not check.passed
        }
        self.assertIn(
            (
                GeneralizationAxis.DECK,
                "maximum_illegal_decisions",
            ),
            failed_codes,
        )
        self.assertIn(
            (
                GeneralizationAxis.CARD,
                "required_axis_evidence_present",
            ),
            failed_codes,
        )


if __name__ == "__main__":
    unittest.main()
