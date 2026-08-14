"""Generic A-vs-B tournament infrastructure over the immutable CABT engine.

The arena package schedules, executes, stores, and reports batches of
matches between registered policies.  It reuses the reviewed paired-battle
harness pieces (agent adapter, telemetry, reward contract) without editing
them, and keeps its result records shaped so a later adapter to
``learning.metrics.EvaluationGame`` is a rename rather than a computation.
"""

from .game import ARENA_RESULT_VERSION, GameObserver, play_game
from .harness import (
    COMPLETION_ISSUES,
    PolicyTelemetry,
    TrackedPolicyAgent,
    make_cabt_env,
    terminal_rewards_are_valid,
)
from .schedule import (
    ARENA_MANIFEST_VERSION,
    ArenaManifest,
    ArenaPolicy,
    ArenaValidationError,
    MatchJob,
    build_round_robin_manifest,
    pending_jobs,
)

__all__ = [
    "ARENA_MANIFEST_VERSION",
    "ARENA_RESULT_VERSION",
    "COMPLETION_ISSUES",
    "ArenaManifest",
    "ArenaPolicy",
    "ArenaValidationError",
    "GameObserver",
    "MatchJob",
    "PolicyTelemetry",
    "TrackedPolicyAgent",
    "build_round_robin_manifest",
    "make_cabt_env",
    "pending_jobs",
    "play_game",
    "terminal_rewards_are_valid",
]
