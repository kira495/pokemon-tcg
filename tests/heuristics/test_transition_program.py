from __future__ import annotations

from pokemon_tcg_ai.component_identity import ComponentKind
from pokemon_tcg_ai.effects.ir import (
    ActivationSpec,
    ChoiceNode,
    ChoiceOption,
    Chooser,
    CompilationStatus,
    ConditionalNode,
    CostGateNode,
    ChooseNode,
    EffectQuality,
    EffectSource,
    EntityKind,
    EntityQuery,
    Literal,
    OpaquePredicate,
    Operation,
    OperationKind,
    OptionalNode,
    PerformNode,
    SampleRandomNode,
    SemanticEffect,
    SequenceNode,
    SimultaneousNode,
    SourceLocation,
    TargetSpec,
    TriggerKind,
    ValueType,
    Binding,
)
from pokemon_tcg_ai.heuristics import (
    OutcomeNature,
    TransitionProgramNodeKind,
    compile_action_templates,
)
from pokemon_tcg_ai.models import CardDefinition


def _operation(kind: OperationKind, amount: int) -> PerformNode:
    return PerformNode(
        Operation(
            kind=kind,
            amount=Literal(amount, ValueType.INT),
        )
    )


def _template(body: object):
    card_id = 91_001
    source = EffectSource(
        card_id=card_id,
        card_name="Program Test",
        component_kind=ComponentKind.PLAY_EFFECT.value,
        component_name="Program Test Effect",
        component_index=0,
    )
    effect = SemanticEffect(
        source=source,
        activation=ActivationSpec(trigger=TriggerKind.ON_PLAY),
        body=body,
        raw_text="program test",
        quality=EffectQuality(
            status=CompilationStatus.EXACT,
            has_opaque_fragments=False,
        ),
    )
    card = CardDefinition(
        card_id=card_id,
        name="Program Test",
        stage_label="Item",
        rule="",
        category="Trainer",
        previous_stage="",
        hp=None,
        card_type="",
        weakness="",
        resistance="",
        retreat=None,
        semantic_effects=(effect,),
    )
    return compile_action_templates((card,))[0]


def _changes_by_code(template):
    return {change.code: change for change in template.state_changes}


def test_program_preserves_sequence_all_of_and_conditional_branches() -> None:
    predicate = OpaquePredicate(
        raw_text="if the public condition holds",
        source=SourceLocation(field="effect", start=0, end=29),
    )
    template = _template(
        SequenceNode(
            (
                _operation(OperationKind.DRAW_CARDS, 1),
                SimultaneousNode(
                    (
                        ConditionalNode(
                            predicate=predicate,
                            then_effect=_operation(OperationKind.HEAL, 20),
                            else_effect=_operation(
                                OperationKind.PLACE_DAMAGE_COUNTERS,
                                2,
                            ),
                        ),
                        _operation(OperationKind.MOVE_CARDS, 1),
                    )
                ),
            )
        )
    )

    kinds = tuple(node.kind for node in template.program.walk())
    assert TransitionProgramNodeKind.SEQUENCE in kinds
    assert TransitionProgramNodeKind.ALL_OF in kinds
    assert TransitionProgramNodeKind.CONDITIONAL in kinds
    conditional = next(
        node
        for node in template.program.walk()
        if node.kind == TransitionProgramNodeKind.CONDITIONAL
    )
    assert tuple(branch.label for branch in conditional.branches) == (
        "condition_true",
        "condition_false",
    )

    changes = _changes_by_code(template)
    assert changes[OperationKind.DRAW_CARDS.value].guaranteed
    assert changes[OperationKind.MOVE_CARDS.value].guaranteed
    assert not changes[OperationKind.HEAL.value].guaranteed
    assert not changes[OperationKind.PLACE_DAMAGE_COUNTERS.value].guaranteed


def test_compatibility_summary_requires_change_on_every_choice_branch() -> None:
    same_draw = _operation(OperationKind.DRAW_CARDS, 2)
    every_branch = _template(
        ChoiceNode(
            chooser=Chooser.SELF,
            min_count=1,
            max_count=1,
            options=(
                ChoiceOption(option_id="left", effect=same_draw),
                ChoiceOption(option_id="right", effect=same_draw),
            ),
        )
    )
    assert _changes_by_code(every_branch)[
        OperationKind.DRAW_CARDS.value
    ].guaranteed

    optional = _template(OptionalNode(chooser=Chooser.SELF, effect=same_draw))
    assert not _changes_by_code(optional)[
        OperationKind.DRAW_CARDS.value
    ].guaranteed


def test_dependent_prompt_is_bound_to_its_nearest_program_branch() -> None:
    choose = ChooseNode(
        bind=Binding("target", ValueType.POKEMON),
        target=TargetSpec(
            chooser=Chooser.SELF,
            min_count=1,
            max_count=1,
            query=EntityQuery(
                entity_kind=EntityKind.POKEMON,
                owner="opponent",
                zones=("in_play",),
            ),
        ),
    )
    template = _template(
        ConditionalNode(
            predicate=OpaquePredicate(
                raw_text="if public condition",
                source=SourceLocation(field="effect", start=0, end=19),
            ),
            then_effect=choose,
            else_effect=_operation(OperationKind.DRAW_CARDS, 1),
        )
    )
    conditional = next(
        node
        for node in template.program.walk()
        if node.kind == TransitionProgramNodeKind.CONDITIONAL
    )

    assert template.program.dependent_prompt_parent_branch_ids == (
        conditional.branches[0].branch_id,
    )


def test_cost_gate_keeps_payment_and_effect_in_paid_branch() -> None:
    template = _template(
        CostGateNode(
            costs=(_operation(OperationKind.MOVE_CARDS, 1),),
            effect=_operation(OperationKind.DRAW_CARDS, 2),
        )
    )
    gate = next(
        node
        for node in template.program.walk()
        if node.kind == TransitionProgramNodeKind.COST_GATE
    )
    assert tuple(branch.label for branch in gate.branches) == (
        "cost_paid",
        "cost_not_paid",
    )
    paid_nodes = gate.branches[0].body.children
    assert any(node.resource_costs for node in paid_nodes)
    assert any(node.state_changes for node in paid_nodes)
    assert all(not cost.mandatory for cost in template.resource_costs)
    assert not _changes_by_code(template)[OperationKind.DRAW_CARDS.value].guaranteed


def test_random_node_and_exact_probabilities_remain_in_program() -> None:
    random = SampleRandomNode(
        experiment="coin_flips",
        bind=Binding("heads", ValueType.INT),
        parameters=(("count", Literal(2, ValueType.INT)),),
    )
    template = _template(
        SequenceNode((random, _operation(OperationKind.DRAW_CARDS, 1)))
    )
    random_node = next(
        node
        for node in template.program.walk()
        if node.kind == TransitionProgramNodeKind.RANDOM
    )
    assert len(random_node.branches) == 3
    assert all(
        branch.probability is not None and branch.probability.is_exact
        for branch in random_node.branches
    )
    assert template.outcome.nature == OutcomeNature.STOCHASTIC
    assert template.outcome.branch_coverage == 1.0
