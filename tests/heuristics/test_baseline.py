from __future__ import annotations

from pokemon_tcg_ai.heuristics.baseline import run_heuristic_baseline
from pokemon_tcg_ai.models import PlayerIndex
from pokemon_tcg_ai.observation import parse_observation

from tests.heuristics import test_planners as fixtures


def _baseline():
    cards, definitions, links = fixtures._definitions()
    parsed = parse_observation(
        fixtures._raw_main(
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
        ),
        definition_index=links,
    )
    result = run_heuristic_baseline(
        parsed,
        definitions=definitions,
        controlled_deck_profile=fixtures._profile(cards),
        root_player=PlayerIndex.PLAYER_0,
    )
    return parsed, result


def test_baseline_is_deterministic_legal_and_prefers_ready_attack():
    parsed, first = _baseline()
    _, repeated = _baseline()
    prompt = parsed.actionable_prompt

    assert prompt is not None
    assert first.selected_indices == (0,)
    assert first.selected_indices == repeated.selected_indices
    assert not prompt.validate_selection(first.selected_indices)
    assert first.selected_assessment.total_score > 0
    assert first.emergency_fallback.candidate_id in {
        candidate.candidate_id
        for candidate in first.retained_candidates
    }


def test_baseline_propagates_planner_explanations_and_retention_roles():
    _, result = _baseline()
    by_selection = {
        assessment.candidate.selected_indices: assessment
        for assessment in result.assessments
    }

    assert "productive_attack" in by_selection[(0,)].role_tags
    # The bench attacker can promote and attack this turn while the retreat
    # window is open, so its attachment supports a current attacker.
    assert "current_attacker_energy" in by_selection[(1,)].role_tags
    assert "end_turn" in by_selection[(2,)].role_tags
    assert by_selection[(2,)].total_score < 0
    assert "attack" in result.retention_report.covered_roles
    assert result.reason_codes == ("highest_transparent_heuristic_score",)
