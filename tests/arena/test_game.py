"""play_game completion contract, outcome mapping, and observer seam."""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from pokemon_tcg_ai.arena import game as arena_game
from pokemon_tcg_ai.arena.game import _ObservedPolicy, play_game
from tests.arena.support import small_manifest


@pytest.fixture(autouse=True)
def stub_policies(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(
        arena_game,
        "make_policy",
        lambda *_args, **_kwargs: SimpleNamespace(),
    )


def _decks(manifest):
    return {
        policy.deck_path: policy.deck_card_ids
        for policy in manifest.policies
    }


def _final_step(status_a="DONE", status_b="DONE", reward_a=1, reward_b=-1):
    return (
        SimpleNamespace(status=status_a, reward=reward_a),
        SimpleNamespace(status=status_b, reward=reward_b),
    )


class _Env:
    def __init__(self, steps):
        self._steps = steps

    def run(self, agents):
        assert len(agents) == 2
        return self._steps


def _play(job, manifest, steps, **kwargs):
    return play_game(
        job,
        cards={},
        definition_index=object(),
        decks=_decks(manifest),
        env_factory=lambda *_a, **_k: _Env(steps),
        manifest_fingerprint=manifest.fingerprint,
        **kwargs,
    )


def test_legal_completion_maps_outcome_by_policy_a_seat() -> None:
    manifest = small_manifest(games_per_pairing=2)
    seat0_job = next(j for j in manifest.jobs if j.policy_a_seat == 0)
    seat1_job = next(j for j in manifest.jobs if j.policy_a_seat == 1)
    steps = [_final_step(reward_a=1, reward_b=-1)]

    for job, expected in ((seat0_job, "win"), (seat1_job, "loss")):
        result = _play(job, manifest, steps)
        assert result["legal_completion"] is True
        assert result["completion_issues"] == []
        assert result["outcome_a"] == expected
        assert result["manifest_fingerprint"] == manifest.fingerprint
        assert result["job"] == job.to_data()


def test_draw_rewards_map_to_draw() -> None:
    manifest = small_manifest()
    result = _play(
        manifest.jobs[0],
        manifest,
        [_final_step(reward_a=0, reward_b=0)],
    )
    assert result["outcome_a"] == "draw"
    assert result["legal_completion"] is True


def test_terminal_metadata_reads_observed_finish_reason_and_turn() -> None:
    manifest = small_manifest()
    observation = {
        "current": {"turn": 7},
        "logs": [{"type": 23, "result": 0, "reason": 1}],
    }
    steps = [
        (
            SimpleNamespace(
                status="DONE", reward=1, observation=observation
            ),
            SimpleNamespace(
                status="DONE", reward=-1, observation=observation
            ),
        )
    ]

    result = _play(manifest.jobs[0], manifest, steps)

    assert result["terminal_reason"] == "prizes_taken"
    assert result["terminal_reason_available"] is True
    assert result["final_turn"] == 7


def test_invalid_rewards_and_statuses_are_flagged() -> None:
    manifest = small_manifest()
    result = _play(
        manifest.jobs[0],
        manifest,
        [_final_step(status_b="ERROR", reward_a=2, reward_b=-2)],
    )
    assert result["legal_completion"] is False
    assert result["outcome_a"] is None
    assert set(result["completion_issues"]) == {
        "non_done_status",
        "invalid_final_rewards",
    }


def test_environment_exception_with_partial_steps() -> None:
    manifest = small_manifest()

    class ExplodingEnv:
        steps = ((SimpleNamespace(reward=None),),)

        def run(self, _agents):
            raise RuntimeError("boom")

    result = play_game(
        manifest.jobs[0],
        cards={},
        definition_index=object(),
        decks=_decks(manifest),
        env_factory=lambda *_a, **_k: ExplodingEnv(),
        manifest_fingerprint=manifest.fingerprint,
    )
    assert result["legal_completion"] is False
    assert result["environment_exception"] == {
        "type": "RuntimeError",
        "message": "boom",
    }
    assert set(result["completion_issues"]) >= {
        "environment_exception",
        "invalid_final_agent_count",
        "non_done_status",
        "invalid_final_rewards",
    }


def test_episode_step_limit_is_a_completion_issue() -> None:
    manifest = small_manifest()
    job = manifest.jobs[0]
    steps = [_final_step(reward_a=0, reward_b=0)] * job.episode_step_limit
    result = _play(job, manifest, steps)
    assert result["episode_limit_reached"] is True
    assert "episode_step_limit_reached" in result["completion_issues"]
    assert result["legal_completion"] is False


def test_env_factory_receives_episode_step_configuration() -> None:
    manifest = small_manifest()
    calls = []

    def factory(*args, **kwargs):
        calls.append((args, kwargs))
        return _Env([_final_step()])

    play_game(
        manifest.jobs[0],
        cards={},
        definition_index=object(),
        decks=_decks(manifest),
        env_factory=factory,
    )
    assert calls == [
        (
            ("cabt",),
            {
                "configuration": {
                    "episodeSteps": manifest.jobs[0].episode_step_limit
                },
                "debug": False,
            },
        )
    ]


def test_observer_receives_completion_and_decisions() -> None:
    manifest = small_manifest()
    events: list[tuple[str, object]] = []

    class Observer:
        def on_decision(self, **kwargs):
            events.append(("decision", kwargs))

        def on_complete(self, result):
            events.append(("complete", result["job_id"]))

    result = _play(manifest.jobs[0], manifest, [_final_step()], observer=Observer())
    assert events == [("complete", manifest.jobs[0].job_id)]
    assert result["legal_completion"] is True

    # The decision hook is exercised directly through the proxy: the fake
    # environment above never invokes the agent callbacks.
    inner = SimpleNamespace(
        decide=lambda parsed: f"decision-for-{parsed}",
        last_pipeline_result="marker",
    )
    proxy = _ObservedPolicy(
        inner, seat=1, policy_key="first", observer=Observer()
    )
    assert proxy.decide("obs") == "decision-for-obs"
    assert proxy.last_pipeline_result == "marker"
    kind, kwargs = events[-1]
    assert kind == "decision"
    assert kwargs["seat"] == 1
    assert kwargs["policy_key"] == "first"
    assert kwargs["decision"] == "decision-for-obs"
