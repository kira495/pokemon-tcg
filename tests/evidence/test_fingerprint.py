"""Guards the one piece of duplication in the evidence package.

``evidence.fingerprint`` reimplements ``learning.contracts.canonical_json`` so
that evidence contracts stay importable without dragging in the heuristics,
search and native-engine stack.  That duplication is only safe while the two
agree exactly, so this test imports both -- it can afford the heavy import --
and compares them over a corpus of the shapes canonicalisation actually has to
normalise.
"""

from __future__ import annotations

from enum import Enum

from pokemon_tcg_ai.evidence.fingerprint import (
    canonical_fingerprint as evidence_fingerprint,
)
from pokemon_tcg_ai.evidence.fingerprint import canonical_json as evidence_json
from pokemon_tcg_ai.learning.contracts import (
    canonical_fingerprint as learning_fingerprint,
)
from pokemon_tcg_ai.learning.contracts import canonical_json as learning_json


class _Colour(str, Enum):
    RED = "red"


CASES = [
    {},
    [],
    "plain",
    0,
    -1,
    1.5,
    True,
    None,
    {"b": 1, "a": 2},
    {"nested": {"z": [1, 2, {"y": "x"}]}},
    {"tuple": (1, 2, 3)},
    {"set": {"b", "a", "c"}},
    {"frozen": frozenset({3, 1, 2})},
    {"enum": _Colour.RED},
    {"unicode": "café — ünïcode"},
    {"mixed": [1, "two", None, True, {"k": (4, 5)}]},
    {2: "int key", "2": "str key"},
    [[[[1]]]],
    {"empty_containers": [[], {}, (), set()]},
]


def test_canonical_json_matches_the_learning_implementation() -> None:
    for case in CASES:
        assert evidence_json(case) == learning_json(case), case


def test_canonical_fingerprint_matches_the_learning_implementation() -> None:
    for case in CASES:
        assert evidence_fingerprint(case) == learning_fingerprint(case), case


def test_fingerprint_is_stable_across_key_order() -> None:
    assert evidence_fingerprint({"a": 1, "b": 2}) == evidence_fingerprint(
        {"b": 2, "a": 1}
    )


def test_fingerprint_distinguishes_different_content() -> None:
    assert evidence_fingerprint({"a": 1}) != evidence_fingerprint({"a": 2})


def test_fingerprint_is_a_sha256_hex_digest() -> None:
    digest = evidence_fingerprint({"a": 1})
    assert len(digest) == 64
    assert digest == digest.lower()
    int(digest, 16)
