"""Contracts for turning evidence about play into shipped improvements.

Kept deliberately light: importing this package must not drag in the heuristics,
search, or native-engine stack, so triage tooling and CI checks can use it
cheaply.  Submodules that do need the engine are imported by their consumers
directly, never re-exported here.
"""

from .authority import (
    AUTHORITY_MAP_VERSION,
    AuthorityLevel,
    Authorization,
    EvidenceContractError,
    EvidenceKind,
    EvidenceUse,
    authority_level,
    authorize,
    justifies_promotion,
    require_authority,
    tier_ceiling,
)
from .fingerprint import canonical_fingerprint, canonical_json
from .lifecycle import (
    CASE_LIFECYCLE_VERSION,
    GATE_STATES,
    TERMINAL_STATES,
    Adjudication,
    AutomatedTriage,
    Case,
    CaseLifecycleError,
    CaseState,
    GateResult,
    LifecycleEvent,
    case_from_case_bank_row,
    legal_transitions,
    summarize,
)
from .tiers import BEHAVIOUR_CHANGE_FLOOR, EXPERIMENT_FLOOR, EvidenceTier

__all__ = [
    "AUTHORITY_MAP_VERSION",
    "BEHAVIOUR_CHANGE_FLOOR",
    "CASE_LIFECYCLE_VERSION",
    "EXPERIMENT_FLOOR",
    "GATE_STATES",
    "TERMINAL_STATES",
    "Adjudication",
    "AuthorityLevel",
    "Authorization",
    "AutomatedTriage",
    "Case",
    "CaseLifecycleError",
    "CaseState",
    "EvidenceContractError",
    "EvidenceKind",
    "EvidenceTier",
    "EvidenceUse",
    "GateResult",
    "LifecycleEvent",
    "authority_level",
    "authorize",
    "canonical_fingerprint",
    "canonical_json",
    "case_from_case_bank_row",
    "justifies_promotion",
    "legal_transitions",
    "require_authority",
    "summarize",
    "tier_ceiling",
]
