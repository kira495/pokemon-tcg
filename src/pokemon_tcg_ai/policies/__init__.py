"""Policy runtime: interfaces, encoding, selection, adapters, artifacts.

`pokemon_tcg_ai.policy` (the v1 lexicographic policy) is frozen; new policy
work lives here. Dependency direction: policies -> {features, features_registry,
actions, state, models}; nothing here imports research/, scripts/, or Kaggle
runtime modules.
"""

from .base import (
    ActionSelection,
    AgentPolicy,
    EncodedDecision,
    GameMetadata,
    SamplerInfo,
    ScoringPolicy,
    canonical_action_identity,
    identity_digest,
)
from .agent import AgentFn, DecisionTraceHook, ScoredAgentPolicy, make_agent
from .artifacts import (
    PolicyArtifact,
    load_policy,
    load_policy_artifact,
    register_policy_loader,
    save_policy_artifact,
)
from .encoding import CONTEXT_KEYS, DecisionEncoder, context_key_for
from .lexicographic import LexicographicScoringPolicy
from .linear import LinearPolicy, load_linear_policy
from .selection import (
    ActionSelector,
    TIE_BREAK_CABT_INDEX,
    TIE_BREAK_MODES,
    TIE_BREAK_SEEDED,
    TIE_BREAK_STABLE,
)

__all__ = [
    "ActionSelection",
    "ActionSelector",
    "AgentFn",
    "AgentPolicy",
    "CONTEXT_KEYS",
    "DecisionEncoder",
    "DecisionTraceHook",
    "EncodedDecision",
    "GameMetadata",
    "LexicographicScoringPolicy",
    "LinearPolicy",
    "PolicyArtifact",
    "load_linear_policy",
    "SamplerInfo",
    "ScoredAgentPolicy",
    "ScoringPolicy",
    "TIE_BREAK_CABT_INDEX",
    "TIE_BREAK_MODES",
    "TIE_BREAK_SEEDED",
    "TIE_BREAK_STABLE",
    "canonical_action_identity",
    "context_key_for",
    "identity_digest",
    "load_policy",
    "load_policy_artifact",
    "make_agent",
    "register_policy_loader",
    "save_policy_artifact",
]
