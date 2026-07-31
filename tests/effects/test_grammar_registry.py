from pokemon_tcg_ai.effects.grammar import (
    CLAUSE_PARSER_REGISTRY,
    CLAUSE_PARSER_REGISTRY_FINGERPRINT,
    REVIEWED_TEMPLATE_REGISTRY,
    REVIEWED_TEMPLATE_REGISTRY_FINGERPRINT,
)
from pokemon_tcg_ai.effects.grammar.registry import (
    callable_registry_fingerprint,
    parser_registry_fingerprint,
)


def test_clause_parser_precedence_is_explicit_unique_and_pinned() -> None:
    names = [spec.name for spec in CLAUSE_PARSER_REGISTRY]

    assert len(names) == 92
    assert len(names) == len(set(names))
    assert names[0] == "bound_pipeline_structures"
    assert names[-1] == "or_compound"
    assert (
        CLAUSE_PARSER_REGISTRY_FINGERPRINT
        == parser_registry_fingerprint(CLAUSE_PARSER_REGISTRY)
        == "65b2b86829a6b3bed14c193ee18fbc7534649a7d99c04dc820573d97a31ffa85"
    )


def test_reviewed_template_precedence_is_explicit_unique_and_pinned() -> None:
    names = [parser.__name__ for parser in REVIEWED_TEMPLATE_REGISTRY]

    assert len(names) == 44
    assert len(names) == len(set(names))
    assert names[0] == "_parse_reviewed_00_reveal_opponent_deck_bench_basics"
    assert names[-1] == "_parse_reviewed_43_grand_tree_double_evolution"
    assert (
        REVIEWED_TEMPLATE_REGISTRY_FINGERPRINT
        == callable_registry_fingerprint(REVIEWED_TEMPLATE_REGISTRY)
        == "c66b409aecc02e8adc2dfcf4cb534d7bfb46172afefbf4c4063ff34d3087f492"
    )
