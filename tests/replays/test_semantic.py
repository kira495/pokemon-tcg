"""Semantic lake extraction: options, perspectives, and t->t+1 alignment."""

from __future__ import annotations

from pokemon_tcg_ai.replays.semantic import (
    exact_deck_fingerprint,
    extract_episode,
)
from tests.replays.support import DECK_0, DECK_1, card_table, synthetic_episode


def test_exact_deck_fingerprint_is_order_independent() -> None:
    left = exact_deck_fingerprint([1, 2, 2, 3])
    right = exact_deck_fingerprint([3, 2, 1, 2])
    assert left == right
    assert left != exact_deck_fingerprint([1, 2, 3, 3])


def test_semantic_extract_aligns_t_plus_one_and_options() -> None:
    episode = synthetic_episode()
    # Replace string select types with wire integers and typed options so the
    # CABT prompt parser can produce semantic option rows.
    episode["steps"][2][0]["observation"]["select"] = {
        "type": 0,
        "context": 0,
        "min": 1,
        "max": 1,
        "option": [
            {"type": 7, "index": 0},
            {"type": 7, "index": 1},
            {"type": 14},
        ],
    }
    episode["steps"][3][1]["observation"]["select"] = {
        "type": 6,
        "context": 35,
        "min": 1,
        "max": 1,
        "option": [
            {"type": 13, "attackId": 1},
            {"type": 13, "attackId": 2},
        ],
    }
    payload = b'{"id":9001}'
    extraction = extract_episode(
        "9001",
        episode,
        date="2026-06-16",
        source_zip="demo.zip",
        source_zip_sha256="a" * 64,
        payload=payload,
        cards=card_table(),
    )
    assert extraction.episode["decision_count_total"] == 2
    assert extraction.episode["exact_deck_fingerprint_0"] == exact_deck_fingerprint(
        DECK_0
    )
    assert extraction.episode["exact_deck_fingerprint_1"] == exact_deck_fingerprint(
        DECK_1
    )
    assert len(extraction.decisions) == 2
    first, second = extraction.decisions
    assert first["seat"] == 0
    assert first["step_index"] == 2
    assert first["chosen_indices"] == [2]
    assert first["chosen_in_range"] is True
    assert first["select_type"] == "MAIN"
    assert first["option_count"] == 3
    assert second["seat"] == 1
    assert second["step_index"] == 3
    assert second["chosen_indices"] == [5]
    assert second["chosen_in_range"] is False
    assert second["selection_valid"] is False

    first_options = [
        row for row in extraction.options if row["decision_id"] == first["decision_id"]
    ]
    assert len(first_options) == 3
    assert {row["option_type"] for row in first_options} == {"PLAY", "END"}
    assert all(row["semantic_option_id"] for row in first_options)

    # Actor-relative summaries must not embed the opponent private hand list.
    import json

    state = json.loads(first["actor_state_json"])
    assert state["actor_seat"] == 0
    assert state["opponent"]["hand_card_ids"] is None
    persisted = json.loads(extraction.observations[0]["observation_json"])
    assert "search_begin_input" not in persisted
    assert extraction.observations[0]["observation_id"] == first["decision_id"]


def test_semantic_extract_records_transition_source_step() -> None:
    episode = synthetic_episode()
    episode["steps"][3][0]["observation"]["select"] = episode["steps"][2][0][
        "observation"
    ]["select"]
    episode["steps"][4][0]["action"] = [0]
    extraction = extract_episode(
        "9002",
        episode,
        date="2026-06-16",
        source_zip="demo.zip",
        source_zip_sha256="c" * 64,
        payload=b'{"id":9002}',
        cards=card_table(),
    )

    transitions = [row for row in extraction.transitions if row["seat"] == 0]
    assert transitions == [
        {
            "episode_id": "9002",
            "seat": 0,
            "from_decision_id": extraction.decisions[0]["decision_id"],
            "to_decision_id": extraction.decisions[1]["decision_id"],
            "from_step_index": 2,
            "to_step_index": 3,
        }
    ]


def test_semantic_extract_handles_null_prompt_without_name_error(monkeypatch) -> None:
    import pokemon_tcg_ai.replays.semantic as semantic

    episode = synthetic_episode(include_second_decision=False)
    monkeypatch.setattr(
        semantic,
        "parse_observation",
        lambda *_args, **_kwargs: (_ for _ in ()).throw(RuntimeError("bad prompt")),
    )
    monkeypatch.setattr(semantic, "parse_selection_prompt", lambda _observation: None)

    extraction = semantic.extract_episode(
        "9003",
        episode,
        date="2026-06-16",
        source_zip="demo.zip",
        source_zip_sha256="d" * 64,
        payload=b'{"id":9003}',
        cards=card_table(),
    )

    assert extraction.decisions[0]["option_count"] == 0
    assert extraction.decisions[0]["select_type"] is None


def test_malformed_document_is_quarantined() -> None:
    extraction = extract_episode(
        "bad",
        None,
        date="2026-06-16",
        source_zip="demo.zip",
        source_zip_sha256="b" * 64,
        payload=b"not-json",
    )
    assert extraction.episode == {}
    assert len(extraction.quarantine) == 1
    assert extraction.quarantine[0]["reason"] == "malformed_json_or_non_object"
