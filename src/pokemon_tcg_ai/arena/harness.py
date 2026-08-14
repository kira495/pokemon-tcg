"""Import-only reuse of the reviewed paired-battle harness pieces.

This is the single module allowed to import from
``scripts/development/run_paired_battles.py``.  The script stays the approved
two-arm evaluation harness; the arena borrows exactly three reviewed pieces —
the CABT agent adapter, the policy telemetry observer, and the terminal
reward contract — instead of duplicating ~600 tested lines.

``scripts`` is an implicit namespace package, so the repository root must be
importable.  Spawned worker processes inherit ``sys.path`` fixups made before
``multiprocessing`` re-imports this module, but the fixup below also runs
defensively on every import.
"""

from __future__ import annotations

import io
import sys
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from typing import Any


def _ensure_repo_root_on_path() -> None:
    """Mirror ``tests/__init__.py`` so ``import scripts...`` resolves."""

    repo_root = Path(__file__).resolve().parents[3]
    for entry in (str(repo_root), str(repo_root / "src")):
        if entry not in sys.path:
            sys.path.insert(0, entry)


_ensure_repo_root_on_path()

from scripts.development.run_paired_battles import (  # noqa: E402
    PolicyTelemetry,
    TrackedPolicyAgent,
    _terminal_rewards_are_valid,
)


def terminal_rewards_are_valid(rewards: Any) -> bool:
    """Public alias for the script's exact terminal reward contract."""

    return _terminal_rewards_are_valid(rewards)


# The completion-issue taxonomy must stay byte-identical to the paired-battle
# harness so health tables remain comparable across both report families.
# ``tests/arena/test_harness_contract.py`` alarms if either side drifts.
COMPLETION_ISSUES = (
    "invalid_final_agent_count",
    "non_done_status",
    "environment_exception",
    "policy_callback_error",
    "invalid_policy_selection",
    "episode_step_limit_reached",
    "invalid_final_rewards",
)

# Executor-owned issue for a match that had to be abandoned by the watchdog.
# It never appears in ``play_game`` output, only in synthesized failure rows.
WORKER_TIMEOUT_ISSUE = "worker_timeout"


def make_cabt_env(*args: Any, **kwargs: Any) -> Any:
    """Default environment factory over the installed CABT environment.

    Import-time OpenSpiel discovery is noisy even though CABT does not use
    it; keep the caller's stdout/stderr clean.  Import failures propagate.
    """

    with redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()):
        from kaggle_environments import make

    return make(*args, **kwargs)


__all__ = [
    "COMPLETION_ISSUES",
    "WORKER_TIMEOUT_ISSUE",
    "PolicyTelemetry",
    "TrackedPolicyAgent",
    "make_cabt_env",
    "terminal_rewards_are_valid",
]
