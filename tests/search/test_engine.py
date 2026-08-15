from __future__ import annotations

import hashlib
from dataclasses import replace
from types import SimpleNamespace
from unittest.mock import patch

from pokemon_tcg_ai.card_db import build_card_definition_index
from pokemon_tcg_ai.effects.ir import (
    ActivationSpec,
    Binding,
    ChooseNode,
    Chooser,
    CompilationStatus,
    EffectQuality,
    EffectSource,
    EntityKind,
    EntityQuery,
    OpaqueEffectNode,
    Operation,
    OperationKind,
    PerformNode,
    SampleRandomNode,
    SemanticEffect,
    SourceLocation,
    TargetSpec,
    TriggerKind,
    Literal,
    ValueExpr,
    ValueType,
)
from pokemon_tcg_ai.heuristics.baseline import run_heuristic_baseline
from pokemon_tcg_ai.heuristics.deck_profile import build_deck_profile
from pokemon_tcg_ai.heuristics.evaluator import (
    RiskPosture,
    sort_assessments,
)
from pokemon_tcg_ai.heuristics.strategic_state import build_strategic_state
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.links import build_definition_link_index
from pokemon_tcg_ai.observation import parse_observation
from pokemon_tcg_ai.search.aggregate import (
    ChanceStatus,
    OpponentDependencyClass,
    OverrideGateConfig,
)
from pokemon_tcg_ai.search.boundaries import SearchHorizon
from pokemon_tcg_ai.search.chance import (
    CandidateChanceCertificate,
    CardRequirement,
    StochasticMilestoneVector,
    exact_draw_requirement_analysis,
    hidden_draw_comparison_scope_id,
)
from pokemon_tcg_ai.search.engine import (
    ContinuationRecord,
    SearchEngine,
    SearchEngineConfig,
    SearchMode,
)
from pokemon_tcg_ai.search.native import (
    NativeSearchError,
    NativeSearchErrorCategory,
    NativeSearchNode,
)
from pokemon_tcg_ai.search.rollout import choose_continuation
from pokemon_tcg_ai.search.trace import (
    BudgetConfig,
    CandidateChanceTrace,
    SearchDisposition,
    SearchOutcome,
    search_trace_from_json,
)
from pokemon_tcg_ai.search.worlds import DeterminizedWorld, WorldBatch

from tests.heuristics import test_planners as fixtures


class FakeArena:
    def __init__(
        self,
        links,
        *,
        fail_first_step: bool = False,
        winning_selection: tuple[int, ...] = (1,),
    ) -> None:
        self.links = links
        self.fail_first_step = fail_first_step
        self.winning_selection = winning_selection
        self.closed = False
        self.close_count = 0
        self.generation = 1
        self._next_id = 0
        self.nodes: list[NativeSearchNode] = []
        self.step_calls: list[tuple[str, tuple[int, ...]]] = []

    @property
    def live_node_count(self) -> int:
        return sum(not node.released for node in self.nodes)

    def _node(self, parsed, world_id, parent=None, selection=()):
        node = NativeSearchNode(
            search_id=self._next_id,
            parsed_observation=parsed,
            world_id=world_id,
            arena_generation=self.generation,
            parent_search_id=(
                parent.search_id if parent is not None else None
            ),
            incoming_selection=selection,
        )
        self._next_id += 1
        self.nodes.append(node)
        return node

    def begin(self, parsed, world, *, manual_coin=False):
        assert not manual_coin
        return self._node(parsed, world.world_id)

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        if self.fail_first_step:
            self.fail_first_step = False
            for node in self.nodes:
                node._released = True
            self.closed = True
            raise NativeSearchError(
                NativeSearchErrorCategory.NATIVE_ERROR,
                "injected native failure",
                operation="step",
                native_code=17,
            )
        raw = fixtures._raw_main([])
        raw.pop("select", None)
        raw["current"]["result"] = (
            0 if selected == self.winning_selection else 1
        )
        terminal = parse_observation(raw, definition_index=self.links)
        return self._node(
            terminal,
            parent.world_id,
            parent=parent,
            selection=selected,
        )

    def release(self, node):
        node._released = True

    def close(self):
        self.close_count += 1
        for node in self.nodes:
            node._released = True
        self.closed = True


class TwoContinuationArena(FakeArena):
    """Expose two root-player prompts before a terminal boundary."""

    def __init__(self, links) -> None:
        super().__init__(links)
        self.depth_by_node: dict[int, int] = {}

    def begin(self, parsed, world, *, manual_coin=False):
        node = super().begin(parsed, world, manual_coin=manual_coin)
        self.depth_by_node[node.search_id] = 0
        return node

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        depth = self.depth_by_node[parent.search_id] + 1
        raw = fixtures._raw_main(
            [
                {"type": 13, "attackId": 1000},
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
                {"type": 14},
            ]
        )
        if depth == 1:
            raw["logs"] = [
                {
                    "type": 6,
                    "playerIndex": 1,
                    "cardId": 200,
                    "serial": 800 + depth,
                    "fromArea": 1,
                    "toArea": 2,
                }
            ]
        elif depth > 2:
            raw.pop("select", None)
            raw["current"]["result"] = 0
        parsed = parse_observation(raw, definition_index=self.links)
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.depth_by_node[node.search_id] = depth
        return node


class PerspectiveContinuationArena(TwoContinuationArena):
    """Alternate private opponent and root views before termination."""

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        depth = self.depth_by_node[parent.search_id] + 1
        raw = fixtures._raw_main(
            [
                {"type": 13, "attackId": 1000},
                {
                    "type": 8,
                    "area": 2,
                    "index": 0,
                    "inPlayArea": 5,
                    "inPlayIndex": 0,
                },
                {"type": 14},
            ]
        )
        if depth == 1:
            raw["current"]["yourIndex"] = 1
            raw["current"]["players"][0]["hand"] = None
            raw["current"]["players"][0]["handCount"] = 1
            raw["current"]["players"][1]["hand"] = [
                fixtures._card(300, 901, player=1)
            ]
            raw["current"]["players"][1]["handCount"] = 1
            raw["logs"] = [
                {
                    "type": 4,
                    "playerIndex": 1,
                    "cardId": 300,
                    "serial": 901,
                }
            ]
        elif depth > 2:
            raw.pop("select", None)
            raw["current"]["result"] = 0
        parsed = parse_observation(raw, definition_index=self.links)
        node = self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )
        self.depth_by_node[node.search_id] = depth
        return node


class ActorOnlyBoundaryArena(FakeArena):
    """Match the production ABI at an opponent tactical prompt."""

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        if parent.parent_search_id is not None:
            raise AssertionError(
                "the actor-only boundary should have ended the rollout"
            )

        options = [
            {"type": 13, "attackId": 1000},
            {"type": 14},
        ]
        actor_raw = fixtures._raw_main(options)
        actor_raw["current"]["yourIndex"] = 1
        actor_raw["current"]["players"][0]["hand"] = None
        actor_raw["current"]["players"][0]["handCount"] = 1
        actor_raw["current"]["players"][1]["hand"] = [
            fixtures._card(300, 901, player=1)
        ]
        actor_raw["current"]["players"][1]["handCount"] = 1
        actor_raw["logs"] = [
            {
                "type": 15,
                "playerIndex": 0,
                "cardId": 100,
                "serial": 1,
                "attackId": 1000,
            },
            {"type": 22, "playerIndex": 0, "head": True},
        ]
        actor = parse_observation(
            actor_raw,
            definition_index=self.links,
        )
        return self._node(
            actor,
            parent.world_id,
            parent=parent,
            selection=selected,
        )


class LoopingArena(FakeArena):
    """Return dependent decisions forever without a semantic boundary."""

    def step(self, parent, selected_indices):
        selected = tuple(selected_indices)
        self.step_calls.append((parent.world_id, selected))
        parsed = parse_observation(
            fixtures._raw_main(
                [
                    {"type": 13, "attackId": 1000},
                    {"type": 14},
                ]
            ),
            definition_index=self.links,
        )
        return self._node(
            parsed,
            parent.world_id,
            parent=parent,
            selection=selected,
        )


def _fixture():
    cards, definitions, links = fixtures._definitions()
    raw = fixtures._raw_main(
        [
            {"type": 13, "attackId": 1000},
            {
                "type": 8,
                "area": 2,
                "index": 0,
                "inPlayArea": 5,
                "inPlayIndex": 0,
            },
            {"type": 14},
        ]
    )
    # A floor-guaranteed knockout keeps the baseline selecting the attack
    # (the lethal invariant disables setup-first preservation), so these
    # search-mechanics tests keep their original decision shape.
    raw["current"]["players"][1]["active"][0]["hp"] = 40
    parsed = parse_observation(raw, definition_index=links)
    profile = build_deck_profile(
        (100,) * 4 + (101,) * 4 + (300,) * 52,
        definitions,
    )
    baseline = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    worlds = tuple(
        DeterminizedWorld(
            world_id=f"world-{index}",
            sample_weight=0.25,
            represented_mass=0.25,
            validation_mass=0.25,
            atomic_hypothesis_mass=0.25,
            controlled_player=PlayerIndex.PLAYER_0,
            own_deck_order=(),
            own_prize_assignment=(),
            opponent_deck_profile=profile,
            opponent_deck_fingerprint=f"opponent-{index}",
            opponent_deck_order=(),
            opponent_prize_assignment=(),
            opponent_hand=(),
            opponent_hidden_active=(),
            evidence_fingerprint="evidence",
            sampler_version="test-sampler",
            evaluation_schedule_group="common-test-worlds",
            representation_is_certified=True,
        )
        for index in range(4)
    )
    batch = WorldBatch(
        worlds=worlds,
        requested_worlds=4,
        rejected_samples=0,
        sample_weight=1.0,
        represented_mass=1.0,
        completed_mass=1.0,
        evidence_fingerprint="evidence",
        sampler_version="test-sampler",
        fingerprint=hashlib.sha256(b"world-batch").hexdigest(),
    )
    return definitions, links, parsed, profile, baseline, batch


def _effect_scope_fixture(
    body,
    *,
    printed_effect: str | None = None,
    compilation_status: CompilationStatus | None = None,
):
    cards, _, _ = fixtures._definitions()
    active = cards[100]
    attack = active.attacks[0]
    effect = (
        None
        if body is None
        else SemanticEffect(
            source=EffectSource(
                card_id=100,
                card_name=active.name,
                component_kind="attack",
                component_name=attack.name,
                component_index=attack.component_index,
                attack_id=attack.attack_id,
            ),
            activation=ActivationSpec(
                trigger=TriggerKind.ATTACK_RESOLUTION,
            ),
            body=body,
            raw_text="test effect",
            compiler_version="test",
            quality=EffectQuality(
                status=(
                    compilation_status
                    or (
                        CompilationStatus.OPAQUE
                        if isinstance(body, OpaqueEffectNode)
                        else CompilationStatus.EXACT
                    )
                ),
                has_opaque_fragments=isinstance(body, OpaqueEffectNode),
            ),
        )
    )
    cards[100] = replace(
        active,
        attacks=(
            replace(
                attack,
                effect=(
                    attack.effect
                    if printed_effect is None
                    else printed_effect
                ),
                semantic_effects=(() if effect is None else (effect,)),
            ),
        ),
    )
    definitions = build_card_definition_index(cards)
    links = build_definition_link_index(definitions)
    parsed = parse_observation(
        fixtures._raw_main(
            [
                {"type": 13, "attackId": 1000},
                {"type": 14},
            ]
        ),
        definition_index=links,
    )
    profile = build_deck_profile(
        (100,) * 4 + (101,) * 4 + (300,) * 52,
        definitions,
    )
    baseline = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
    )
    candidate = next(
        item
        for item in baseline.retained_candidates
        if "option:attack" in item.role_tags
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=_config(),
    )
    return engine, candidate, None if effect is None else effect.effect_id


def _config(*, native_steps: int = 64, prompt_depth: int = 8):
    return SearchEngineConfig(
        budget=BudgetConfig(
            wall_time_seconds=2.0,
            native_step_limit=native_steps,
            world_limit=4,
            candidate_limit=3,
            prompt_depth_limit=prompt_depth,
        ),
        override_gate=OverrideGateConfig(
            minimum_paired_posterior_coverage=0.75,
            minimum_paired_effective_sample_size=3.0,
            minimum_leaf_confidence=0.9,
            practical_margin=0.1,
            uncertainty_z=1.645,
        ),
        protected_fallback_seconds=0.01,
    )


def test_world_major_search_overrides_only_after_paired_common_worlds():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert baseline.selected_indices == (0,)
    assert result.selected_indices == (1,)
    assert result.override_decision is not None
    assert result.override_decision.status.value == "override"
    assert all(round_.complete for round_ in result.rounds)
    assert len(result.rounds) == 4
    assert arena.close_count == 1
    assert arena.live_node_count == 0
    assert result.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    oracle_facts = {
        (
            leaf.candidate_id,
            leaf.tactical_oracle_fact,
        )
        for leaf in result.trace.leaf_evaluations
    }
    winning_id = next(
        candidate.candidate_id
        for candidate in baseline.retained_candidates
        if candidate.selected_indices == (1,)
    )
    assert (
        winning_id,
        "immediate_legal_winning_line",
    ) in oracle_facts
    # The retained attack intent must not leak across a search override to an
    # attachment candidate with no resolution source component.
    assert baseline.outgoing_intent is not None
    assert result.outgoing_intent is None
    assert search_trace_from_json(result.trace.to_json()) == result.trace

    # Candidate order rotates by world to counterbalance the shared RNG.
    per_world = [
        [
            selection
            for world_id, selection in arena.step_calls
            if world_id == f"world-{index}"
        ]
        for index in range(4)
    ]
    assert per_world[0] == [(0,), (1,), (2,)]
    assert per_world[1] == [(1,), (2,), (0,)]


def test_visible_attack_win_survives_diffuse_unvalidated_opponent_worlds():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    attachment = next(
        candidate
        for candidate in baseline.retained_candidates
        if candidate.selected_indices == (1,)
    )
    baseline = replace(
        baseline,
        selected_candidate=attachment,
        outgoing_intent=None,
    )
    diffuse = replace(
        batch,
        worlds=tuple(
            replace(
                world,
                validation_mass=0.0,
                representation_is_certified=False,
            )
            for world in batch.worlds
        ),
    )
    arena = FakeArena(links, winning_selection=(0,))
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=diffuse)

    assert result.selected_indices == (0,)
    assert result.override_decision is not None
    assert result.override_decision.reason_codes == (
        "visible_deterministic_tactical_proof_bypassed_coverage",
    )
    winning_results = tuple(
        leaf
        for round_ in result.rounds
        for leaf in round_.results
        if leaf.candidate_id == result.override_decision.chosen_candidate_id
    )
    assert winning_results
    assert all(leaf.visible_tactical_proof for leaf in winning_results)


def test_incomplete_attack_semantics_cannot_bypass_list_coverage():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    attack = next(
        candidate
        for candidate in baseline.retained_candidates
        if "option:attack" in candidate.role_tags
    )
    attachment = next(
        candidate
        for candidate in baseline.retained_candidates
        if candidate.candidate_id != attack.candidate_id
        and candidate.selected_indices != (2,)
    )
    baseline = replace(
        baseline,
        selected_candidate=attachment,
        outgoing_intent=None,
    )
    incomplete_profile = replace(
        profile,
        attack_blueprints=tuple(
            replace(blueprint, has_unknown_semantics=True)
            if blueprint.source_component in attack.source_components
            else blueprint
            for blueprint in profile.attack_blueprints
        ),
    )
    diffuse = replace(
        batch,
        worlds=tuple(
            replace(
                world,
                validation_mass=0.0,
                representation_is_certified=False,
            )
            for world in batch.worlds
        ),
    )
    arena = FakeArena(links, winning_selection=attack.selected_indices)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=incomplete_profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=diffuse)

    assert result.selected_candidate == attachment
    attack_results = tuple(
        item
        for round_ in result.rounds
        for item in round_.results
        if item.candidate_id == attack.candidate_id
    )
    assert attack_results
    assert all(not item.visible_tactical_proof for item in attack_results)
    assert result.override_decision is not None
    assert result.override_decision.reason_codes == (
        "baseline_validated_mass_insufficient",
    )


def test_one_uncertain_alternative_does_not_disable_safe_search():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    uncertain = next(
        candidate
        for candidate in baseline.retained_candidates
        if candidate.candidate_id
        not in {
            baseline.selected_candidate.candidate_id,
            baseline.emergency_fallback.candidate_id,
        }
    )
    changed = replace(uncertain, generation_confidence=0.1)
    adjusted = replace(
        baseline,
        retained_candidates=tuple(
            changed if item.candidate_id == uncertain.candidate_id else item
            for item in baseline.retained_candidates
        ),
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=_config(),
    )

    gate = engine.gate(adjusted, batch)

    assert gate.should_search
    assert "representation_confidence_below_gate" not in gate.reason_codes


def test_search_candidate_budget_fails_closed_on_protected_overflow():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    inflated = replace(
        baseline,
        retained_candidates=tuple(
            replace(candidate, unknown_semantics=True)
            for candidate in baseline.retained_candidates
        ),
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            budget=replace(_config().budget, candidate_limit=2),
        ),
    )
    chance_builder_calls = 0

    def chance_builder(_candidates):
        nonlocal chance_builder_calls
        chance_builder_calls += 1
        return (), ()

    result = engine.search(
        parsed,
        baseline=inflated,
        worlds=batch,
        candidate_chance_builder=chance_builder,
    )

    assert chance_builder_calls == 0
    assert result.gate.reason_codes == (
        "protected_candidate_set_exceeds_budget",
    )
    assert result.selected_candidate == baseline.selected_candidate
    assert result.rounds == ()
    assert result.trace.candidates == ()
    selection = result.trace.candidate_selection
    assert selection is not None
    assert selection.overflow
    assert selection.selected_candidate_ids == ()
    assert selection.mandatory_candidate_ids == ()
    assert set(selection.protected_candidate_ids) == {
        candidate.candidate_id
        for candidate in inflated.retained_candidates
    }
    assert {
        drop.reason for drop in selection.retention_report.dropped
    } == {"protected_candidate_set_exceeds_budget"}
    selection_reasons = tuple(
        reason
        for reason in result.trace.structured_reasons
        if reason.stage == "candidate_selection"
    )
    assert not any(
        reason.disposition.startswith("retain")
        or reason.disposition == "exclude"
        for reason in selection_reasons
    )
    assert {
        reason.candidate_id
        for reason in selection_reasons
        if reason.disposition == "protected_not_evaluated"
    } == set(selection.protected_candidate_ids)
    assert search_trace_from_json(result.trace.to_json()) == result.trace


def test_lazy_candidate_chance_builder_receives_only_capped_candidates():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            budget=replace(_config().budget, candidate_limit=2),
        ),
    )
    builder_inputs: list[tuple[str, ...]] = []

    def chance_builder(candidates):
        builder_inputs.append(
            tuple(candidate.candidate_id for candidate in candidates)
        )
        return (
            (),
            tuple(
                CandidateChanceTrace(
                    candidate_id=candidate.candidate_id,
                    disposition=SearchDisposition.NOT_EVALUATED,
                    reason_codes=("diagnostic_fixture_not_evaluated",),
                )
                for candidate in candidates
            ),
        )

    result = engine.search(
        parsed,
        baseline=baseline,
        worlds=batch,
        candidate_chance_builder=chance_builder,
    )

    selection = result.trace.candidate_selection
    assert selection is not None
    assert not selection.overflow
    assert len(selection.selected_candidate_ids) == 2
    assert builder_inputs == [selection.selected_candidate_ids]
    assert set(builder_inputs[0]) < {
        candidate.candidate_id for candidate in baseline.retained_candidates
    }
    assert result.rounds
    assert all(len(round_.results) == 2 for round_ in result.rounds)


def test_lazy_candidate_chance_builder_is_not_called_when_gate_is_closed():
    from pokemon_tcg_ai.heuristics.evaluator import HardClassification

    definitions, links, parsed, profile, baseline, batch = _fixture()
    selected_id = baseline.selected_candidate.candidate_id
    forced = replace(
        baseline,
        assessments=tuple(
            replace(item, hard_classification=HardClassification.FORCED)
            if item.candidate.candidate_id == selected_id
            else item
            for item in baseline.assessments
        ),
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=_config(),
    )
    chance_builder_calls = 0

    def chance_builder(_candidates):
        nonlocal chance_builder_calls
        chance_builder_calls += 1
        return (), ()

    result = engine.search(
        parsed,
        baseline=forced,
        worlds=batch,
        candidate_chance_builder=chance_builder,
    )

    assert chance_builder_calls == 0
    assert result.rounds == ()
    assert not result.gate.should_search
    assert result.trace.candidate_chance_analysis.reason_codes[0] == (
        "candidate_chance_not_run_search_gate_closed"
    )


def test_protected_overflow_preserves_oracle_forced_gate_reason():
    from pokemon_tcg_ai.heuristics.evaluator import HardClassification

    definitions, links, parsed, profile, baseline, batch = _fixture()
    selected_id = baseline.selected_candidate.candidate_id
    forced_overflow = replace(
        baseline,
        retained_candidates=tuple(
            replace(candidate, unknown_semantics=True)
            for candidate in baseline.retained_candidates
        ),
        assessments=tuple(
            replace(item, hard_classification=HardClassification.FORCED)
            if item.candidate.candidate_id == selected_id
            else item
            for item in baseline.assessments
        ),
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            budget=replace(_config().budget, candidate_limit=2),
        ),
    )

    result = engine.search(parsed, baseline=forced_overflow, worlds=batch)

    assert set(result.gate.reason_codes) == {
        "heuristic_or_intent_forced",
        "protected_candidate_set_exceeds_budget",
    }
    assert result.trace.outcome == SearchOutcome.ORACLE_FORCED
    assert result.selected_candidate == baseline.selected_candidate
    assert result.rounds == ()


def test_search_candidate_budget_propagates_every_baseline_protection():
    definitions, links, _, profile, baseline, _ = _fixture()
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }
    selected = baseline.selected_candidate
    unprotected = next(
        candidate
        for candidate in baseline.retained_candidates
        if candidate.selected_indices == (1,)
    )

    def protected_clone(source, label, *, unknown=False):
        return replace(
            source,
            candidate_id=f"candidate:{label}",
            generation_reasons=(label,),
            unknown_semantics=unknown,
        )

    planner = protected_clone(unprotected, "planner-protected")
    intent = protected_clone(
        next(
            candidate
            for candidate in baseline.retained_candidates
            if candidate.selected_indices == (2,)
        ),
        "intent-protected",
    )
    terminal = protected_clone(selected, "terminal-protected")
    unknown = protected_clone(
        unprotected,
        "unknown-protected",
        unknown=True,
    )
    candidates = (
        selected,
        unprotected,
        planner,
        intent,
        terminal,
        unknown,
    )
    assessments = (
        by_selection[(0,)],
        by_selection[(1,)],
        replace(by_selection[(1,)], candidate=planner),
        replace(by_selection[(2,)], candidate=intent),
        replace(by_selection[(0,)], candidate=terminal),
        replace(by_selection[(1,)], candidate=unknown),
    )
    protected_ids = {
        selected.candidate_id,
        planner.candidate_id,
        intent.candidate_id,
        terminal.candidate_id,
        unknown.candidate_id,
    }
    adjusted = replace(
        baseline,
        retained_candidates=candidates,
        assessments=assessments,
        retention_report=replace(
            baseline.retention_report,
            input_count=len(candidates),
            retained_candidate_ids=tuple(
                candidate.candidate_id for candidate in candidates
            ),
            protected_candidate_ids=tuple(sorted(protected_ids)),
            dropped=(),
            effective_count=len(candidates),
        ),
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            budget=replace(_config().budget, candidate_limit=5),
        ),
    )

    subset = engine._candidate_subset(adjusted)

    assert not subset.trace.overflow
    assert set(subset.trace.protected_candidate_ids) == protected_ids
    assert set(subset.trace.mandatory_candidate_ids) == protected_ids
    assert protected_ids.issubset(
        {candidate.candidate_id for candidate in subset.candidates}
    )
    assert subset.trace.dropped_candidate_ids == (
        unprotected.candidate_id,
    )


def test_search_candidate_tiers_are_deterministic_under_input_permutation():
    definitions, links, _, profile, baseline, _ = _fixture()
    attack = baseline.selected_candidate
    attachment = next(
        candidate
        for candidate in baseline.retained_candidates
        if candidate.selected_indices == (1,)
    )
    duplicate_role = replace(
        attack,
        candidate_id="candidate:ranked-fill",
        generation_reasons=("ranked_fill_fixture",),
    )
    assessment_by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in baseline.assessments
    }
    candidates = (attack, attachment, duplicate_role)
    assessments = (
        assessment_by_selection[(0,)],
        assessment_by_selection[(1,)],
        replace(
            assessment_by_selection[(0,)],
            candidate=duplicate_role,
        ),
    )
    report = replace(
        baseline.retention_report,
        input_count=3,
        retained_candidate_ids=tuple(
            candidate.candidate_id for candidate in candidates
        ),
        protected_candidate_ids=(attack.candidate_id,),
        dropped=(),
        effective_count=3,
    )
    forward = replace(
        baseline,
        retained_candidates=candidates,
        assessments=assessments,
        retention_report=report,
    )
    permuted = replace(
        forward,
        retained_candidates=tuple(reversed(candidates)),
        assessments=tuple(reversed(assessments)),
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            budget=replace(_config().budget, candidate_limit=3),
        ),
    )

    first = engine._candidate_subset(forward)
    repeated = engine._candidate_subset(permuted)

    assert first == repeated
    assert first.trace.mandatory_candidate_ids == (attack.candidate_id,)
    assert first.trace.role_representative_candidate_ids == (
        attachment.candidate_id,
    )
    assert first.trace.ranked_fill_candidate_ids == (
        duplicate_role.candidate_id,
    )


def test_search_ranking_uses_the_baseline_risk_posture():
    definitions, links, _, profile, baseline, batch = _fixture()
    baseline = replace(baseline, risk_posture=RiskPosture.PRESSING)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            budget=replace(_config().budget, candidate_limit=2),
        ),
    )
    postures: list[RiskPosture] = []

    def recording_sort(assessments, *, posture=RiskPosture.BALANCED):
        postures.append(posture)
        return sort_assessments(assessments, posture=posture)

    with patch(
        "pokemon_tcg_ai.search.engine.sort_assessments",
        side_effect=recording_sort,
    ):
        engine.gate(baseline, batch)
        engine._candidate_subset(baseline)

    assert postures
    assert set(postures) == {RiskPosture.PRESSING}


def test_continuation_seed_is_independent_of_candidate_schedule():
    seed = SearchEngine._continuation_seed(
        19,
        "world-2",
        PlayerIndex.PLAYER_1,
        3,
    )

    assert seed == SearchEngine._continuation_seed(
        19,
        "world-2",
        PlayerIndex.PLAYER_1,
        3,
    )
    assert seed != SearchEngine._continuation_seed(
        19,
        "world-3",
        PlayerIndex.PLAYER_1,
        3,
    )


def _route_fixture(
    *,
    health: float,
    capability_mass: float,
    open_world_probability: float = 0.0,
    missing_profile: bool = False,
):
    definitions, links, parsed, profile, baseline, batch = _fixture()
    summary = SimpleNamespace(
        belief_health=health,
        exact_list_concentration=0.99,
        open_world_probability=open_world_probability,
    )
    baseline = replace(
        baseline,
        strategic_state=replace(
            baseline.strategic_state,
            belief_summary=summary,
        ),
    )
    worlds = tuple(
        replace(
            world,
            capability_stratum="capability-a",
            opponent_deck_profile=(
                None if missing_profile and index == 0 else profile
            ),
        )
        for index, world in enumerate(batch.worlds)
    )
    batch = replace(
        batch,
        worlds=worlds,
        capability_posterior_masses=(("capability-a", capability_mass),),
    )
    return definitions, links, parsed, profile, baseline, batch


def test_own_turn_horizon_uses_root_safe_same_player_chain():
    definitions, links, _, profile, baseline, batch = _route_fixture(
        health=0.0,
        capability_mass=0.0,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_OWN_TURN,
        ),
    )

    route = engine.route(baseline, batch)

    assert route.effective_horizon == SearchHorizon.COMPLETE_OWN_TURN
    assert route.mode == SearchMode.SAME_PLAYER_CHAIN
    assert route.reason_codes == (
        "own_turn_root_successor_projection_enabled",
        "same_player_chain_ends_at_first_opponent_prompt",
    )


def test_default_horizon_stays_inside_a_root_observed_effect():
    assert (
        SearchEngineConfig().horizon
        == SearchHorizon.COMPLETE_CURRENT_EFFECT
    )
    assert SearchEngineConfig().tactical_probe_limit == 0


def test_visible_tactical_scope_fails_closed_for_hidden_or_stochastic_actions():
    definitions, links, _, profile, baseline, _ = _fixture()
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=_config(),
    )
    visible_attack = next(
        candidate
        for candidate in baseline.retained_candidates
        if "option:attack" in candidate.role_tags
    )
    no_attack_source = replace(visible_attack, source_components=())
    scaling_attack = replace(
        visible_attack,
        role_tags=(*visible_attack.role_tags, "attack_scaling"),
    )
    hidden_attack = replace(
        visible_attack,
        role_tags=(*visible_attack.role_tags, "tutor"),
    )

    assert visible_attack.semantic_effect_ids == ()
    source_attack = engine._attacks_by_component[
        visible_attack.source_components[0]
    ]
    assert source_attack.effect.strip() == ""
    assert engine._candidate_has_visible_tactical_scope(visible_attack)
    assert not engine._candidate_has_visible_tactical_scope(no_attack_source)
    assert not engine._candidate_has_visible_tactical_scope(scaling_attack)
    assert not engine._candidate_has_visible_tactical_scope(hidden_attack)
    with patch.object(
        engine,
        "_candidate_chance_status",
        return_value=ChanceStatus.UNCONTROLLED,
    ):
        assert not engine._candidate_has_visible_tactical_scope(visible_attack)


def test_visible_tactical_scope_uses_linked_effect_ir_fail_closed():
    public_body = PerformNode(
        Operation(
            kind=OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
            target=EntityQuery(
                entity_kind=EntityKind.POKEMON,
                owner="opponent",
                zones=("active",),
            ),
        )
    )
    public_engine, public_candidate, public_effect_id = (
        _effect_scope_fixture(public_body)
    )

    assert public_candidate.semantic_effect_ids == (public_effect_id,)
    assert public_engine._candidate_has_visible_tactical_scope(
        public_candidate
    )
    assert public_engine._candidate_milestone_dependency_class(
        public_candidate,
        opponent_dependent=False,
    ) == OpponentDependencyClass.PUBLIC
    assert not public_engine._candidate_has_visible_tactical_scope(
        replace(public_candidate, semantic_effect_ids=())
    )
    assert public_engine._candidate_milestone_dependency_class(
        replace(public_candidate, semantic_effect_ids=()),
        opponent_dependent=False,
    ) == OpponentDependencyClass.UNRESOLVED

    incomplete_engine, incomplete_candidate, incomplete_effect_id = (
        _effect_scope_fixture(
            None,
            printed_effect="uncompiled hidden dependency",
        )
    )
    assert incomplete_effect_id is None
    assert incomplete_candidate.semantic_effect_ids == ()
    assert not incomplete_engine._candidate_has_visible_tactical_scope(
        incomplete_candidate
    )
    assert incomplete_engine._candidate_milestone_dependency_class(
        incomplete_candidate,
        opponent_dependent=False,
    ) == OpponentDependencyClass.UNRESOLVED

    partial_engine, partial_candidate, _ = _effect_scope_fixture(
        public_body,
        compilation_status=CompilationStatus.PARTIAL,
    )
    assert not partial_engine._candidate_has_visible_tactical_scope(
        partial_candidate
    )
    assert partial_engine._candidate_milestone_dependency_class(
        partial_candidate,
        opponent_dependent=False,
    ) == OpponentDependencyClass.UNRESOLVED

    hidden_engine, hidden_candidate, hidden_effect_id = _effect_scope_fixture(
        PerformNode(
            Operation(
                kind=OperationKind.LOOK_AT_CARDS,
                target=EntityQuery(
                    entity_kind=EntityKind.CARD,
                    owner="opponent",
                    zones=("deck",),
                ),
            )
        )
    )
    assert hidden_candidate.semantic_effect_ids == (hidden_effect_id,)
    assert not hidden_engine._candidate_has_visible_tactical_scope(
        hidden_candidate
    )
    assert hidden_engine._candidate_milestone_dependency_class(
        hidden_candidate,
        opponent_dependent=False,
    ) == OpponentDependencyClass.EXACT_LIST

    hidden_scaling_engine, hidden_scaling_candidate, _ = (
        _effect_scope_fixture(
            PerformNode(
                Operation(
                    kind=OperationKind.DEAL_PRIMARY_ATTACK_DAMAGE,
                    target=EntityQuery(
                        entity_kind=EntityKind.POKEMON,
                        owner="opponent",
                        zones=("active",),
                    ),
                    amount=ValueExpr(
                        "modify_printed_attack_damage",
                        ValueType.INT,
                        (
                            Literal("more", ValueType.STRING),
                            ValueExpr(
                                "entity_count",
                                ValueType.INT,
                                (
                                    EntityQuery(
                                        entity_kind=EntityKind.CARD,
                                        owner="self",
                                        zones=("hand",),
                                    ),
                                ),
                            ),
                        ),
                    ),
                )
            )
        )
    )
    assert "attack_scaling" in hidden_scaling_candidate.role_tags
    assert not hidden_scaling_engine._candidate_has_visible_tactical_scope(
        hidden_scaling_candidate
    )

    random_engine, random_candidate, _ = _effect_scope_fixture(
        SampleRandomNode(
            experiment="coin_flip",
            bind=Binding(name="coin", value_type=ValueType.STRING),
        )
    )
    assert not random_engine._candidate_has_visible_tactical_scope(
        random_candidate
    )

    draw_engine, draw_candidate, _ = _effect_scope_fixture(
        PerformNode(
            Operation(
                kind=OperationKind.DRAW_CARDS,
                target=EntityQuery(
                    entity_kind=EntityKind.CARD,
                    owner="self",
                    zones=("deck",),
                ),
                amount=Literal(2, ValueType.INT),
            )
        )
    )
    assert (
        draw_engine._candidate_chance_status(draw_candidate)
        == ChanceStatus.UNCONTROLLED
    )
    assert not draw_engine._candidate_has_visible_tactical_scope(
        draw_candidate
    )

    random_choice_engine, random_choice_candidate, _ = (
        _effect_scope_fixture(
            ChooseNode(
                bind=Binding(
                    name="random_target",
                    value_type=ValueType.POKEMON,
                ),
                target=TargetSpec(
                    chooser=Chooser.RANDOM,
                    min_count=1,
                    max_count=1,
                    query=EntityQuery(
                        entity_kind=EntityKind.POKEMON,
                        owner="opponent",
                        zones=("bench",),
                    ),
                ),
            )
        )
    )
    random_choice_known_candidate = replace(
        random_choice_candidate,
        unknown_semantics=False,
        role_tags=tuple(
            role
            for role in random_choice_candidate.role_tags
            if role != "unknown_semantics"
        ),
    )
    assert (
        random_choice_engine._candidate_chance_status(
            random_choice_known_candidate
        )
        == ChanceStatus.UNCONTROLLED
    )
    assert not random_choice_engine._candidate_has_visible_tactical_scope(
        random_choice_known_candidate
    )

    shuffle_engine, shuffle_candidate, _ = _effect_scope_fixture(
        PerformNode(
            Operation(
                kind=OperationKind.SHUFFLE_ZONE,
                target=EntityQuery(
                    entity_kind=EntityKind.CARD,
                    owner="self",
                    zones=("deck",),
                ),
            )
        )
    )
    assert not shuffle_engine._candidate_has_visible_tactical_scope(
        shuffle_candidate
    )

    opaque_engine, opaque_candidate, _ = _effect_scope_fixture(
        OpaqueEffectNode(
            raw_text="unparsed attack effect",
            source=SourceLocation(field="attack", start=0, end=22),
            reason="test opaque effect",
        )
    )
    assert not opaque_engine._candidate_has_visible_tactical_scope(
        opaque_candidate
    )


def test_wide_margin_low_impact_decision_skips_search():
    definitions, links, _, profile, baseline, batch = _fixture()
    selected_id = baseline.selected_candidate.candidate_id
    assessments = tuple(
        replace(
            assessment,
            total_score=(
                1.0
                if assessment.candidate.candidate_id == selected_id
                else 0.0
            ),
            role_tags=(),
            obligations_damaged=(),
            plans_disabled=(),
        )
        for assessment in baseline.assessments
    )
    baseline = replace(baseline, assessments=assessments)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=_config(),
    )

    gate = engine.gate(baseline, batch)

    assert not gate.should_search
    assert gate.reason_codes == ("wide_margin_low_impact_decision",)


def test_exact_list_confidence_alone_does_not_authorize_reply_search():
    definitions, links, _, profile, baseline, batch = _route_fixture(
        health=1.0,
        capability_mass=0.10,
    )
    config = replace(
        _config(),
        horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=config,
    )

    route = engine.route(baseline, batch)

    assert route.effective_horizon == SearchHorizon.COMPLETE_CURRENT_EFFECT
    assert route.mode == SearchMode.TACTICAL
    assert "reply_capability_concentration_below_gate" in route.reason_codes


def test_healthy_capability_belief_and_worlds_authorize_reply_search():
    definitions, links, _, profile, baseline, batch = _route_fixture(
        health=0.95,
        capability_mass=0.75,
    )
    config = replace(
        _config(),
        horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=config,
    )

    route = engine.route(baseline, batch)

    assert route.effective_horizon == SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY
    assert route.mode == SearchMode.OPPONENT_REPLY
    assert route.reason_codes == (
        "opponent_reply_presearch_gate_passed",
        "reply_is_policy_rollout_not_minimax_proof",
    )


def test_missing_opponent_profile_downgrades_reply_to_current_effect():
    definitions, links, _, profile, baseline, batch = _route_fixture(
        health=0.95,
        capability_mass=0.75,
        missing_profile=True,
    )
    config = replace(
        _config(),
        horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=config,
    )

    route = engine.route(baseline, batch)

    assert route.effective_horizon == SearchHorizon.COMPLETE_CURRENT_EFFECT
    assert route.mode == SearchMode.TACTICAL
    assert "reply_profile_validated_mass_below_gate" in route.reason_codes


def test_reply_router_blocks_open_world_and_unvalidated_incomplete_mass():
    definitions, links, _, profile, baseline, batch = _route_fixture(
        health=0.95,
        capability_mass=0.75,
        open_world_probability=0.50,
    )
    batch = replace(
        batch,
        worlds=tuple(
            replace(
                world,
                validation_mass=0.10,
                representation_is_certified=False,
            )
            for world in batch.worlds
        ),
        completed_mass=0.50,
    )
    config = replace(
        _config(),
        horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
        minimum_reply_profile_validated_mass=0.0,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=config,
    )

    route = engine.route(baseline, batch)

    assert route.effective_horizon == SearchHorizon.COMPLETE_CURRENT_EFFECT
    assert route.mode == SearchMode.TACTICAL
    assert route.completed_mass == 0.50
    assert route.validatable_mass == 0.40
    assert route.open_world_probability == 0.50
    assert route.reason_codes == (
        "reply_completed_mass_below_gate",
        "reply_validatable_mass_below_gate",
        "reply_open_world_probability_above_gate",
        "opponent_reply_downgraded_to_current_effect",
    )


def test_route_mode_is_stable_under_candidate_and_world_permutation():
    definitions, links, _, profile, baseline, batch = _route_fixture(
        health=0.95,
        capability_mass=0.75,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
        ),
    )

    original = engine.route(baseline, batch)
    permuted = engine.route(
        replace(
            baseline,
            retained_candidates=tuple(reversed(baseline.retained_candidates)),
            assessments=tuple(reversed(baseline.assessments)),
        ),
        replace(batch, worlds=tuple(reversed(batch.worlds))),
    )

    assert original == permuted
    assert original.mode == SearchMode.OPPONENT_REPLY


def test_off_turn_decision_routes_only_through_current_effect():
    definitions, links, _, profile, baseline, batch = _route_fixture(
        health=1.0,
        capability_mass=1.0,
    )
    observation = baseline.strategic_state.observation
    assert observation.snapshot is not None
    off_turn = replace(
        observation,
        snapshot=replace(
            observation.snapshot,
            decision_player_index=PlayerIndex.PLAYER_1,
        ),
    )
    baseline = replace(
        baseline,
        strategic_state=replace(
            baseline.strategic_state,
            observation=off_turn,
        ),
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
        ),
    )

    route = engine.route(baseline, batch)

    assert route.effective_horizon == SearchHorizon.COMPLETE_CURRENT_EFFECT
    assert route.mode == SearchMode.CURRENT_EFFECT
    assert route.reason_codes == (
        "off_turn_setup_or_unknown_turn_effect_only",
    )


def test_trace_records_configured_and_effective_horizons_without_mutation():
    definitions, links, parsed, profile, baseline, batch = _route_fixture(
        health=0.0,
        capability_mass=0.0,
    )
    config = replace(
        _config(),
        horizon=SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY,
    )
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=config,
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)
    traced = dict(result.trace.aggregation_config)

    assert engine.config is config
    assert config.horizon == SearchHorizon.COMPLETE_ONE_OPPONENT_REPLY
    assert result.route.effective_horizon == SearchHorizon.COMPLETE_CURRENT_EFFECT
    assert traced["configured_horizon"] == "complete_one_opponent_reply"
    assert traced["effective_horizon"] == "complete_current_effect"
    assert traced["risk_posture"] == baseline.risk_posture.value
    assert traced["risk_posture_policy_version"] == (
        baseline.risk_posture_decision.version
    )
    assert traced["risk_posture_reason_codes"] == "|".join(
        baseline.risk_posture_decision.reason_codes
    )
    assert traced["risk_posture_proof_gaps"] == "|".join(
        baseline.risk_posture_decision.proof_gaps
    )
    route_reasons = tuple(
        reason
        for reason in result.trace.structured_reasons
        if reason.stage == "route"
    )
    assert route_reasons
    assert all(reason.disposition == "downgrade" for reason in route_reasons)
    assert any(
        key == "validatable_mass"
        for reason in route_reasons
        for key, _ in reason.evidence
    )


def test_turn_rollout_keeps_a_short_exact_attack_win_fallback():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = TwoContinuationArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=replace(_config(), tactical_probe_limit=1),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.trace.outcome != SearchOutcome.SEARCH_ABORTED
    assert result.rounds and all(round_.complete for round_ in result.rounds)
    assert {
        leaf.tactical_oracle_fact
        for leaf in result.trace.leaf_evaluations
    } == {"complete_line_terminal_win"}
    assert arena.live_node_count == 0


def test_candidate_chance_is_diagnostic_and_cannot_change_native_search():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    ordered = sort_assessments(
        baseline.assessments,
        posture=baseline.risk_posture,
    )
    requirement = CardRequirement(
        requirement_id="requirement:engine-diagnostic",
        target_card_ids=frozenset({300}),
    )
    requirement_ids = (requirement.requirement_id,)
    belief_fingerprint = "belief:engine-diagnostic"
    scope = hidden_draw_comparison_scope_id(
        strategic_state_fingerprint=baseline.strategic_state.fingerprint,
        belief_fingerprint=belief_fingerprint,
        plan_id="plan:engine-diagnostic",
        requirement_ids=requirement_ids,
        deadline="before_current_attack",
    )
    certificates = []
    traces = []
    for index, assessment in enumerate(ordered):
        candidate_id = assessment.candidate.candidate_id
        if index >= 2:
            traces.append(
                CandidateChanceTrace(
                    candidate_id=candidate_id,
                    disposition=SearchDisposition.NOT_EVALUATED,
                    reason_codes=("diagnostic_fixture_missing_certificate",),
                )
            )
            continue
        draws = index + 1
        analysis = exact_draw_requirement_analysis(
            {300: 4, 101: 56},
            draws=draws,
            requirements=(requirement,),
        )
        assert analysis is not None
        vector = StochasticMilestoneVector(
            comparison_scope_id=scope,
            attack_continuity_probability=analysis.all_requirements,
            evidence=("engine_diagnostic_fixture",),
        )
        certificates.append(
            CandidateChanceCertificate(
                candidate_id=candidate_id,
                comparison_scope_id=scope,
                strategic_state_fingerprint=(
                    baseline.strategic_state.fingerprint
                ),
                belief_fingerprint=belief_fingerprint,
                plan_id="plan:engine-diagnostic",
                requirement_ids=requirement_ids,
                deadline="before_current_attack",
                draws=draws,
                analysis=analysis,
                vector=vector,
                evidence=("engine_diagnostic_fixture",),
            )
        )
        traces.append(
            CandidateChanceTrace(
                candidate_id=candidate_id,
                disposition=SearchDisposition.RECORD,
                reason_codes=("chance_candidate_certificate_built",),
                comparison_scope_id=scope.value,
                plan_id="plan:engine-diagnostic",
                requirement_ids=requirement_ids,
                deadline="before_current_attack",
                draws=draws,
                attack_continuity_probability=(
                    analysis.all_requirements.lower
                ),
                method=analysis.method.value,
                stochastic_version=certificates[-1].version,
                strategic_state_fingerprint=(
                    baseline.strategic_state.fingerprint
                ),
                belief_fingerprint=belief_fingerprint,
                population=analysis.population,
                total_combination_weight=(
                    analysis.total_combination_weight
                ),
                achievement_state_count=analysis.achievement_state_count,
            )
        )

    control_arena = FakeArena(links)
    control = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: control_arena,
        config=_config(),
    ).search(parsed, baseline=baseline, worlds=batch)
    diagnostic_arena = FakeArena(links)
    diagnostic = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: diagnostic_arena,
        config=_config(),
    ).search(
        parsed,
        baseline=baseline,
        worlds=batch,
        candidate_chance_certificates=tuple(certificates),
        candidate_chance_candidates=tuple(traces),
        candidate_chance_belief_fingerprint=belief_fingerprint,
    )

    chance = diagnostic.trace.candidate_chance_analysis
    assert chance is not None
    assert chance.certificate_count == 2
    assert chance.comparable_pair_count == 1
    assert chance.dominance_pair_count == 1
    assert chance.reordered_candidate_count == 0
    assert all(
        item.original_rank == item.chance_rank for item in chance.candidates
    )
    assert "candidate_chance_diagnostics_only" in chance.reason_codes
    assert not chance.native_leaf_evidence_authority
    assert not chance.override_authority
    assert diagnostic.selected_candidate == control.selected_candidate
    assert diagnostic.trace.override_basis == control.trace.override_basis
    assert (
        diagnostic.trace.candidate_selection
        == control.trace.candidate_selection
    )
    assert diagnostic.trace.candidates == control.trace.candidates
    assert tuple(
        tuple(result.candidate_id for result in round_.results)
        for round_ in diagnostic.rounds
    ) == tuple(
        tuple(result.candidate_id for result in round_.results)
        for round_ in control.rounds
    )
    assert diagnostic_arena.step_calls == control_arena.step_calls
    assert tuple(
        (
            result.candidate_id,
            result.chance_status,
            result.chance_method,
            result.evidence_class,
        )
        for round_ in diagnostic.rounds
        for result in round_.results
    ) == tuple(
        (
            result.candidate_id,
            result.chance_status,
            result.chance_method,
            result.evidence_class,
        )
        for round_ in control.rounds
        for result in round_.results
    )


def test_malformed_candidate_chance_inputs_fail_closed_without_crashing():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: FakeArena(links),
        config=_config(),
    )

    result = engine.search(
        parsed,
        baseline=baseline,
        worlds=batch,
        candidate_chance_certificates=(object(),),  # type: ignore[arg-type]
        candidate_chance_candidates=(object(),),  # type: ignore[arg-type]
        candidate_chance_belief_fingerprint="belief:malformed",
    )

    chance = result.trace.candidate_chance_analysis
    assert chance is not None
    assert chance.certificate_count == 0
    assert chance.rejected_count == len(chance.candidates)
    assert chance.reason_codes[0] == (
        "candidate_chance_input_contract_mismatch"
    )
    assert result.rounds


def test_lazy_candidate_chance_builder_failure_is_diagnostic_only():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    control_arena = FakeArena(links)
    control = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: control_arena,
        config=_config(),
    ).search(parsed, baseline=baseline, worlds=batch)
    failing_arena = FakeArena(links)

    def fail_builder(_candidates):
        raise RuntimeError("injected diagnostic builder failure")

    diagnostic = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: failing_arena,
        config=_config(),
    ).search(
        parsed,
        baseline=baseline,
        worlds=batch,
        candidate_chance_builder=fail_builder,
    )

    chance = diagnostic.trace.candidate_chance_analysis
    assert chance.reason_codes[0] == "candidate_chance_builder_failed"
    assert chance.attempted_count == len(
        diagnostic.trace.candidate_selection.selected_candidate_ids
    )
    assert chance.rejected_count == chance.attempted_count
    assert chance.certificate_count == 0
    assert all(
        candidate.disposition == SearchDisposition.NOT_EVALUATED
        and candidate.reason_codes == ("candidate_chance_builder_failed",)
        for candidate in chance.candidates
    )
    assert diagnostic.selected_candidate == control.selected_candidate
    assert diagnostic.trace.outcome == control.trace.outcome
    assert diagnostic.trace.override_basis == control.trace.override_basis
    assert (
        diagnostic.trace.candidate_selection
        == control.trace.candidate_selection
    )
    assert (
        diagnostic.trace.evaluation_schedule
        == control.trace.evaluation_schedule
    )
    assert failing_arena.step_calls == control_arena.step_calls
    assert tuple(
        tuple(
            (item.candidate_id, item.utility, item.terminal_result)
            for item in round_.results
        )
        for round_ in diagnostic.rounds
    ) == tuple(
        tuple(
            (item.candidate_id, item.utility, item.terminal_result)
            for item in round_.results
        )
        for round_ in control.rounds
    )


def test_lazy_candidate_chance_builder_malformed_outputs_fail_closed():
    definitions, links, parsed, profile, baseline, batch = _fixture()

    def non_iterable_output(_candidates):
        return object(), object()

    def omitted_diagnostics(_candidates):
        return (), ()

    for builder in (non_iterable_output, omitted_diagnostics):
        result = SearchEngine(
            definitions=definitions,
            controlled_deck_profile=profile,
            root_player=PlayerIndex.PLAYER_0,
            arena_factory=lambda: FakeArena(links),
            config=_config(),
        ).search(
            parsed,
            baseline=baseline,
            worlds=batch,
            candidate_chance_builder=builder,
        )

        chance = result.trace.candidate_chance_analysis
        assert chance.reason_codes[0] == "candidate_chance_builder_failed"
        assert chance.attempted_count == len(
            result.trace.candidate_selection.selected_candidate_ids
        )
        assert all(
            item.disposition == SearchDisposition.NOT_EVALUATED
            for item in chance.candidates
        )
        assert result.rounds


def test_timeout_excludes_the_partial_world_and_retains_baseline():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(native_steps=2),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.selected_indices == baseline.selected_indices
    assert result.trace.outcome == SearchOutcome.SEARCH_TIMEOUT
    assert len(result.rounds) == 1
    assert not result.rounds[0].complete
    assert result.trace.budget_usage.worlds_completed == 0
    assert any(
        reason.stage == "world_round"
        and reason.code == "incomplete_round_budget_exhausted"
        and reason.disposition == "exclude"
        for reason in result.trace.structured_reasons
    )
    assert any(
        reason.stage == "fallback"
        and reason.code == "search_timeout_retained_baseline"
        for reason in result.trace.structured_reasons
    )
    assert arena.close_count == 1
    assert result.outgoing_intent is not None
    assert result.outgoing_intent.contingent_recommendations == ()


def test_timeout_before_next_world_begin_is_recorded_after_complete_round():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        # One begin plus all three terminal candidate steps completes exactly
        # one world; the next world's begin must hit the budget check.
        config=_config(native_steps=4),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.selected_candidate == baseline.selected_candidate
    assert result.trace.outcome == SearchOutcome.SEARCH_TIMEOUT
    assert result.trace.fallback_reason == (
        "search_timeout_retained_baseline",
    )
    assert len(result.rounds) == 2
    assert result.rounds[0].complete
    assert not result.rounds[1].complete
    assert result.rounds[1].results == ()
    assert result.rounds[1].diagnostics == (
        "incomplete_round_budget_exhausted",
    )
    assert result.trace.budget_usage.native_steps == 4
    assert result.trace.budget_usage.worlds_started == 2
    assert result.trace.budget_usage.worlds_completed == 1


def test_systemic_native_fault_aborts_search_and_retains_baseline():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links, fail_first_step=True)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.selected_indices == baseline.selected_indices
    assert result.trace.outcome == SearchOutcome.SEARCH_ABORTED
    assert result.trace.native_failures[0].category == "native_error"
    assert result.override_decision is not None
    assert result.override_decision.chosen_candidate_id == (
        baseline.selected_candidate.candidate_id
    )
    assert result.outgoing_intent is not None
    assert result.outgoing_intent.contingent_recommendations == ()


def test_strategy_fusion_requires_every_intended_common_world():
    _, _, _, _, baseline, batch = _fixture()
    intent = baseline.outgoing_intent
    assert intent is not None
    candidate = baseline.selected_candidate
    required = frozenset(world.world_id for world in batch.worlds)
    records = tuple(
        ContinuationRecord(
            world_id=world.world_id,
            root_candidate_id=candidate.candidate_id,
            depth=1,
            actor=PlayerIndex.PLAYER_0,
            candidate=candidate,
        )
        for world in batch.worlds
    )

    incomplete = SearchEngine._strategy_safe_intent(
        intent,
        chosen_candidate_id=candidate.candidate_id,
        records=records,
        required_world_ids=required,
        valid_world_ids=frozenset(tuple(required)[:-1]),
    )
    assert incomplete is not None
    assert incomplete.contingent_recommendations == ()

    complete = SearchEngine._strategy_safe_intent(
        intent,
        chosen_candidate_id=candidate.candidate_id,
        records=records,
        required_world_ids=required,
        valid_world_ids=required,
    )
    assert complete is not None
    assert len(complete.contingent_recommendations) == 1
    assert complete.contingent_recommendations[0].branch_consensus


def test_root_continuations_are_world_blind_and_chain_public_knowledge():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = TwoContinuationArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )
    calls: list[dict] = []
    actual = run_heuristic_baseline

    def recording_baseline(*args, **kwargs):
        calls.append(dict(kwargs))
        return actual(*args, **kwargs)

    with patch(
        "pokemon_tcg_ai.search.engine.run_heuristic_baseline",
        side_effect=recording_baseline,
    ):
        engine.search(parsed, baseline=baseline, worlds=batch)

    assert calls
    assert all(
        call["opponent_deck_profile"] is None
        for call in calls
    )
    assert all(
        call["actor_deck_profile"] is profile
        for call in calls
    )
    event_counts = [
        len(call["public_knowledge"].processed_event_fingerprints)
        for call in calls
    ]
    assert max(event_counts) > min(event_counts)
    assert any(
        any(
            location.reference.serial == 801
            for location in call["public_knowledge"].known_card_locations
        )
        for call in calls
    )


def test_continuation_policy_receives_its_configured_risk_posture():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = TwoContinuationArena(links)
    config = _config()
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=replace(
            config,
            continuation_baseline=replace(
                config.continuation_baseline,
                risk_posture=RiskPosture.CONSERVATIVE,
            ),
        ),
    )
    postures: list[RiskPosture] = []

    def recording_continuation(*args, **kwargs):
        postures.append(kwargs["risk_posture"])
        return choose_continuation(*args, **kwargs)

    with patch(
        "pokemon_tcg_ai.search.engine.choose_continuation",
        side_effect=recording_continuation,
    ):
        engine.search(parsed, baseline=baseline, worlds=batch)

    assert postures
    assert set(postures) == {RiskPosture.CONSERVATIVE}


def test_continuation_knowledge_is_isolated_by_observer():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = PerspectiveContinuationArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )
    calls: list[tuple[PlayerIndex, object, object, dict]] = []
    actual = run_heuristic_baseline

    def recording_baseline(*args, **kwargs):
        result = actual(*args, **kwargs)
        actor = args[0].snapshot.decision_player_index
        calls.append(
            (
                actor,
                kwargs["public_knowledge"],
                result.strategic_state.public_knowledge,
                dict(kwargs),
            )
        )
        return result

    with patch(
        "pokemon_tcg_ai.search.engine.run_heuristic_baseline",
        side_effect=recording_baseline,
    ):
        engine.search(parsed, baseline=baseline, worlds=batch)

    root_identity = (
        baseline.strategic_state.public_knowledge.match_identity
    )
    root_inputs = [
        knowledge
        for actor, knowledge, _, _ in calls
        if actor == PlayerIndex.PLAYER_0
    ]
    opponent_calls = [
        (before, after, kwargs)
        for actor, before, after, kwargs in calls
        if actor == PlayerIndex.PLAYER_1
    ]
    assert root_inputs
    assert opponent_calls
    assert all(
        knowledge.match_identity == root_identity
        for knowledge in root_inputs
    )
    assert all(
        (PlayerIndex.PLAYER_1, 300)
        not in knowledge.visible_copy_counts
        and all(
            not (
                location.owner == PlayerIndex.PLAYER_1
                and location.reference.serial == 901
            )
            for location in knowledge.known_card_locations
        )
        for knowledge in root_inputs
    )
    assert all(
        before.match_identity != root_identity
        for before, _, _ in opponent_calls
    )
    assert any(
        after.visible_copy_counts.get(
            (PlayerIndex.PLAYER_1, 300)
        )
        == 1
        and any(
            location.owner == PlayerIndex.PLAYER_1
            and location.reference.serial == 901
            for location in after.known_card_locations
        )
        for _, after, _ in opponent_calls
    )
    assert all(
        kwargs["root_player"] == PlayerIndex.PLAYER_1
        and kwargs["controlled_deck_profile"] is profile
        and kwargs["actor_deck_profile"] is profile
        and kwargs["opponent_deck_profile"] is None
        and kwargs["belief_summary"] is None
        for _, _, kwargs in opponent_calls
    )


def test_actor_only_nonterminal_boundary_uses_root_safe_projection():
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = ActorOnlyBoundaryArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=replace(
            _config(),
            horizon=SearchHorizon.COMPLETE_NEXT_FORCED_TACTICAL_RESPONSE,
        ),
    )
    evaluation_views = []
    actual_build_state = build_strategic_state

    def recording_build_state(parsed_view, **kwargs):
        evaluation_views.append((parsed_view, dict(kwargs)))
        return actual_build_state(parsed_view, **kwargs)

    with patch(
        "pokemon_tcg_ai.search.engine.build_strategic_state",
        side_effect=recording_build_state,
    ):
        result = engine.search(parsed, baseline=baseline, worlds=batch)

    expected_candidates = len(batch.worlds) * len(result.trace.candidates)
    assert len(arena.step_calls) == expected_candidates
    assert result.trace.budget_usage.strategic_boundaries == expected_candidates
    assert evaluation_views
    assert all(
        view.snapshot is not None
        and view.snapshot.view_player_index == PlayerIndex.PLAYER_0
        and view.prompt is None
        and view.search_begin_input is None
        and kwargs["actor_deck_profile"] is None
        and kwargs["opponent_deck_profile"] is None
        for view, kwargs in evaluation_views
    )
    assert all(
        leaf.failure_code is None
        for leaf in result.trace.leaf_evaluations
    )


class SelectionRejectingArena(FakeArena):
    """Reject one root candidate with wrapper-local validation only."""

    def step(self, parent, selected_indices):
        if tuple(selected_indices) == (2,):
            raise NativeSearchError(
                NativeSearchErrorCategory.INVALID_SELECTION,
                "injected local validation failure",
                operation="step",
            )
        return super().step(parent, selected_indices)


class WorldShapeRejectingArena(FakeArena):
    """Reject one sampled world before any native call."""

    def begin(self, parsed, world, *, manual_coin=False):
        if world.world_id == "world-1":
            raise NativeSearchError(
                NativeSearchErrorCategory.WORLD_SHAPE_MISMATCH,
                "injected malformed sampled world",
                operation="begin",
            )
        return super().begin(parsed, world, manual_coin=manual_coin)


def test_mid_batch_timeout_keeps_override_from_completed_rounds():
    """A timeout excludes only its incomplete round; the override stands."""
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(native_steps=14),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    complete_rounds = [round_ for round_ in result.rounds if round_.complete]
    assert len(complete_rounds) == 3
    assert any(not round_.complete for round_ in result.rounds)
    assert result.override_decision is not None
    assert result.override_decision.status.value == "override"
    assert result.selected_indices == (1,)
    assert result.selected_indices != baseline.selected_indices
    assert result.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    assert result.trace.fallback_reason == ()
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_local_invalid_selection_is_a_candidate_fault_not_systemic():
    """A wrapper-local selection rejection excludes one candidate only."""
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = SelectionRejectingArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert all(round_.complete for round_ in result.rounds)
    assert len(result.rounds) == 4
    rejected = [
        item
        for round_ in result.rounds
        for item in round_.results
        if item.failure_code == "candidate_native_failure:invalid_selection"
    ]
    assert len(rejected) == 4
    assert result.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    assert result.selected_indices == (1,)
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_malformed_world_is_excluded_and_remaining_worlds_run():
    """One malformed sampled world never aborts the whole search."""
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = WorldShapeRejectingArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert len(result.rounds) == 4
    excluded = [round_ for round_ in result.rounds if not round_.complete]
    assert len(excluded) == 1
    assert excluded[0].world_id == "world-1"
    assert excluded[0].diagnostics == (
        "world_excluded:world_shape_mismatch",
    )
    assert result.trace.outcome == SearchOutcome.SEARCH_OVERRIDE
    assert result.selected_indices == (1,)
    assert any(
        failure.category == "world_shape_mismatch"
        for failure in result.trace.native_failures
    )
    assert arena.close_count == 1
    assert arena.live_node_count == 0


def test_manual_coin_is_rejected_until_chance_branching_exists():
    import pytest

    with pytest.raises(ValueError, match="manual_coin"):
        SearchEngineConfig(manual_coin=True)


def test_oracle_forced_choice_is_traced_as_oracle_forced():
    from pokemon_tcg_ai.heuristics.evaluator import HardClassification

    definitions, links, parsed, profile, baseline, batch = _fixture()
    selected_id = baseline.selected_candidate.candidate_id
    forced_baseline = replace(
        baseline,
        assessments=tuple(
            replace(item, hard_classification=HardClassification.FORCED)
            if item.candidate.candidate_id == selected_id
            else item
            for item in baseline.assessments
        ),
    )
    arena = FakeArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(),
    )

    result = engine.search(parsed, baseline=forced_baseline, worlds=batch)

    assert result.selected_candidate == forced_baseline.selected_candidate
    assert "heuristic_or_intent_forced" in result.gate.reason_codes
    assert result.trace.outcome == SearchOutcome.ORACLE_FORCED


def test_prompt_cap_is_a_candidate_fault_not_a_valid_leaf():
    """Depth exhaustion is candidate-scoped: recorded, excluded, no abort.

    Every candidate loops past the cap here, so every result is an invalid
    excluded failure — but the rounds still complete, the remaining worlds
    still run, and the search ends inconclusive with the baseline retained
    rather than being reported as a global timeout.
    """
    definitions, links, parsed, profile, baseline, batch = _fixture()
    arena = LoopingArena(links)
    engine = SearchEngine(
        definitions=definitions,
        controlled_deck_profile=profile,
        root_player=PlayerIndex.PLAYER_0,
        arena_factory=lambda: arena,
        config=_config(prompt_depth=2),
    )

    result = engine.search(parsed, baseline=baseline, worlds=batch)

    assert result.selected_candidate == baseline.selected_candidate
    assert result.trace.outcome == SearchOutcome.HEURISTIC_RETAINED
    assert result.rounds
    assert all(round_.complete for round_ in result.rounds)
    assert all(
        not result.is_valid
        and result.failure_code == "candidate_prompt_depth_exhausted"
        for round_ in result.rounds
        for result in round_.results
    )
    assert len(result.rounds) == len(batch.worlds)
