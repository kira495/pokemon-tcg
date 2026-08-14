"""Drift alarm for the import-from-script harness reuse decision.

``arena/harness.py`` imports three reviewed pieces from
``scripts/development/run_paired_battles.py`` instead of duplicating them.
If that script's API or its completion-issue taxonomy changes, these tests
fail loudly so the arena copy of the taxonomy is updated deliberately.
"""

from __future__ import annotations

import inspect
from pathlib import Path

from pokemon_tcg_ai.arena.harness import (
    COMPLETION_ISSUES,
    WORKER_TIMEOUT_ISSUE,
    PolicyTelemetry,
    TrackedPolicyAgent,
    terminal_rewards_are_valid,
)

SCRIPT = (
    Path(__file__).resolve().parents[2]
    / "scripts"
    / "development"
    / "run_paired_battles.py"
)


def test_imported_symbols_have_expected_shapes() -> None:
    assert inspect.isclass(TrackedPolicyAgent)
    assert inspect.isclass(PolicyTelemetry)
    telemetry = PolicyTelemetry(policy_key="first", role="a")
    payload = telemetry.to_payload()
    for key in (
        "decisions",
        "invalid_selections",
        "callback_errors",
        "fallback_count",
        "fallback_diagnostics",
        "attack_selection_count",
        "decision_latency",
    ):
        assert key in payload, f"telemetry payload lost key {key!r}"


def test_terminal_reward_contract_matches_script() -> None:
    assert terminal_rewards_are_valid((1, -1))
    assert terminal_rewards_are_valid((-1.0, 1.0))
    assert terminal_rewards_are_valid((0, 0))
    assert not terminal_rewards_are_valid((1, 1))
    assert not terminal_rewards_are_valid((2, -2))
    assert not terminal_rewards_are_valid((True, -1))
    assert not terminal_rewards_are_valid((float("nan"), 0))


def test_completion_issue_taxonomy_matches_script_source() -> None:
    source = SCRIPT.read_text(encoding="utf-8")
    for issue in COMPLETION_ISSUES:
        assert f'"{issue}"' in source, (
            f"completion issue {issue!r} vanished from the paired-battle "
            "harness; update arena/harness.py deliberately"
        )
    # The executor-owned issue must NOT collide with the script taxonomy.
    assert WORKER_TIMEOUT_ISSUE not in COMPLETION_ISSUES
    assert f'"{WORKER_TIMEOUT_ISSUE}"' not in source


def test_game_module_uses_exactly_the_pinned_taxonomy() -> None:
    from pokemon_tcg_ai.arena import game

    source = inspect.getsource(game)
    for issue in COMPLETION_ISSUES:
        assert f'"{issue}"' in source
