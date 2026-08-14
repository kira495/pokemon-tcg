"""The t -> t+1 decision alignment and episode summarization."""

from __future__ import annotations

from pokemon_tcg_ai.replays.decisions import (
    episode_summary,
    extract_decklists,
    first_player_seat,
    iter_recorded_decisions,
    winner_seat_from_rewards,
)
from tests.replays.support import DECK_0, DECK_1, synthetic_episode


def test_extract_decklists_finds_both_seats() -> None:
    episode = synthetic_episode()
    deck_0, deck_1 = extract_decklists(episode["steps"])
    assert deck_0 == DECK_0
    assert deck_1 == DECK_1


def test_extract_decklists_handles_missing_seat() -> None:
    episode = synthetic_episode()
    episode["steps"][1][1]["action"] = None
    deck_0, deck_1 = extract_decklists(episode["steps"])
    assert deck_0 == DECK_0
    assert deck_1 is None


def test_iter_recorded_decisions_aligns_t_plus_one() -> None:
    decisions = list(iter_recorded_decisions(synthetic_episode()))
    assert len(decisions) == 2

    first, second = decisions
    assert (first.seat, first.step_index) == (0, 2)
    assert first.chosen_indices == (2,)
    assert first.option_count == 3
    assert first.chosen_in_range is True
    assert first.select_type == "PlayOption"
    assert first.turn == 1

    # Seat 1's prompt at step 3 pairs with its action at step 4 — and the
    # recorded index 5 exceeds the 2-option prompt, which must be flagged
    # rather than dropped.
    assert (second.seat, second.step_index) == (1, 3)
    assert second.chosen_indices == (5,)
    assert second.option_count == 2
    assert second.chosen_in_range is False
    assert second.select_type == "AttackOption"


def test_final_step_prompt_never_yields() -> None:
    episode = synthetic_episode(include_second_decision=False)
    # Give the terminal step a prompt: there is no t+1 to pair it with.
    episode["steps"][-1][0]["observation"]["select"] = {
        "type": "PlayOption",
        "option": [{}],
    }
    decisions = list(iter_recorded_decisions(episode))
    assert [decision.seat for decision in decisions] == [0]


def test_deck_actions_are_not_decisions() -> None:
    # The deck submission at step 1 follows the step-0 observation; since
    # step 0 has no ``select``, nothing pairs with the 60-card action.
    episode = synthetic_episode()
    assert all(
        len(decision.chosen_indices) != 60
        for decision in iter_recorded_decisions(episode)
    )


def test_winner_and_first_player_extraction() -> None:
    episode = synthetic_episode(rewards=(1, -1))
    assert winner_seat_from_rewards(episode["rewards"]) == 0
    assert winner_seat_from_rewards([0, 0]) is None
    assert winner_seat_from_rewards([None, 1]) is None
    assert winner_seat_from_rewards([1]) is None
    assert first_player_seat(episode["steps"]) == 1
    assert first_player_seat([]) is None


def test_episode_summary_counts_and_agents() -> None:
    summary = episode_summary("9001", synthetic_episode())
    assert summary["episode_id"] == "9001"
    assert summary["step_count"] == 5
    assert summary["winner_seat"] == 0
    assert summary["first_player_seat"] == 1
    assert summary["deck_0"] == DECK_0
    assert summary["decision_count_0"] == 1
    assert summary["decision_count_1"] == 1
    assert summary["decisions_total"] == 2
    assert summary["decisions_in_range"] == 1
    assert summary["agents"][0]["team_name"] == "alpha-team"
    assert summary["agents"][1]["updated_score"] == 873.5


def test_malformed_episode_degrades_gracefully() -> None:
    assert list(iter_recorded_decisions({})) == []
    assert list(iter_recorded_decisions({"steps": "bogus"})) == []
    summary = episode_summary("1", {"steps": [], "rewards": []})
    assert summary["winner_seat"] is None
    assert summary["deck_0"] is None
    assert summary["decisions_total"] == 0
