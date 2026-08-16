"""Reviewed policy registry.

The registry is the trust boundary between the legacy notebook corpus and the
small set of policies worth retaining as reusable code. Merely having an
``agent`` callback in ``notebook_splits`` does not make a source trusted here.
"""

from __future__ import annotations

from dataclasses import dataclass

from .archetype_notebooks import (
    AlakazamHandPolicy,
    ArchaludonJudgePolicy,
    CrustleWallPolicy,
    CynthiaGarchompPolicy,
    DragapultTempoPolicy,
    IonoEnergyPolicy,
    KiyotahDragapultPolicy,
    KiyotahMegaLucarioPolicy,
    LibraryOutControlPolicy,
    MegaAbomasnowPolicy,
)
from .base import Policy
from .baselines import FirstLegalPolicy, RandomPolicy
from .generic_notebook import GenericHeuristicPolicy
from .lucario_notebook import LucarioNotebookPolicy
from .profiled import ProfiledArchetypePolicy
from .strategic import StrategicHeuristicPolicy
from .strategic_ranker import StrategicRankerPolicy
from .strategic_search import StrategicSearchPolicy
from .v1_lexicographic import V1LexicographicPolicy


@dataclass(frozen=True, kw_only=True)
class PolicyRegistration:
    key: str
    policy_type: type[Policy]
    status: str
    fidelity: str
    source: str
    default_deck: str | None
    strategic_role: str


POLICY_REGISTRY = {
    registration.key: registration
    for registration in (
        PolicyRegistration(
            key="first",
            policy_type=FirstLegalPolicy,
            status="baseline",
            fidelity="project_native",
            source="project",
            default_deck=None,
            strategic_role="deterministic legality floor",
        ),
        PolicyRegistration(
            key="random",
            policy_type=RandomPolicy,
            status="baseline",
            fidelity="project_native",
            source="project",
            default_deck=None,
            strategic_role="seeded random floor",
        ),
        PolicyRegistration(
            key="strategic",
            policy_type=StrategicHeuristicPolicy,
            status="baseline",
            fidelity="project_native",
            source="project",
            default_deck=None,
            strategic_role="reusable deck-conditioned heuristic baseline",
        ),
        PolicyRegistration(
            key="strategic_search",
            policy_type=StrategicSearchPolicy,
            status="baseline",
            fidelity="project_native",
            source="project",
            default_deck=None,
            strategic_role=(
                "belief-conditioned bounded-search strategic baseline"
            ),
        ),
        PolicyRegistration(
            key="strategic_ranker",
            policy_type=StrategicRankerPolicy,
            status="experimental",
            fidelity="project_native",
            source="project",
            default_deck=None,
            strategic_role=(
                "strategic baseline reordered by the learned strong-play "
                "candidate ranker"
            ),
        ),
        PolicyRegistration(
            key="profiled",
            policy_type=ProfiledArchetypePolicy,
            status="baseline",
            fidelity="project_native",
            source="project",
            default_deck="configs/decks/tournaments/001_dragapult-ex.csv",
            strategic_role=(
                "per-deck synthesized policy resolved by deck fingerprint"
            ),
        ),
        PolicyRegistration(
            key="generic",
            policy_type=GenericHeuristicPolicy,
            status="promoted",
            fidelity="full_canonical_port",
            source=(
                "notebook_splits/"
                "maximim-ptcg-generic-heuristic-baseline-agent"
            ),
            default_deck=None,
            strategic_role="deck-agnostic heuristic reference",
        ),
        PolicyRegistration(
            key="lucario",
            policy_type=LucarioNotebookPolicy,
            status="promoted",
            fidelity="full_canonical_port",
            source=(
                "notebook_splits/"
                "yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit"
            ),
            default_deck=(
                "notebook_splits/"
                "yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit/"
                "generated/deck.csv"
            ),
            strategic_role="prize-race and attack-plan reference",
        ),
        PolicyRegistration(
            key="dragapult",
            policy_type=DragapultTempoPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "zoli800-top-dragapult-ex-tempo-control-agent"
            ),
            default_deck=(
                "notebook_splits/"
                "zoli800-top-dragapult-ex-tempo-control-agent/"
                "generated/deck.csv"
            ),
            strategic_role="tempo and spread-damage attacker",
        ),
        PolicyRegistration(
            key="archaludon",
            policy_type=ArchaludonJudgePolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie"
            ),
            default_deck=(
                "notebook_splits/"
                "masamikobayashi-a-sample-archaludon-75-wr-vs-my-1300-starmie/"
                "generated/deck.csv"
            ),
            strategic_role="energy acceleration and hand disruption",
        ),
        PolicyRegistration(
            key="alakazam",
            policy_type=AlakazamHandPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "ryotasueyoshi-rule-based-not-psychic-alakazam-best-5th"
            ),
            default_deck=(
                "notebook_splits/"
                "ryotasueyoshi-rule-based-not-psychic-alakazam-best-5th/"
                "generated/deck.csv"
            ),
            strategic_role="hand-size damage planning",
        ),
        PolicyRegistration(
            key="crustle",
            policy_type=CrustleWallPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source="notebook_splits/biohack44-beating-the-day-2-new",
            default_deck=(
                "notebook_splits/"
                "biohack44-beating-the-day-2-new/generated/deck.csv"
            ),
            strategic_role="single-prize wall and denial regression opponent",
        ),
        PolicyRegistration(
            key="garchomp",
            policy_type=CynthiaGarchompPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "masamikobayashi-a-sample-cynthia-garchomp-ex-deck"
            ),
            default_deck=(
                "notebook_splits/"
                "masamikobayashi-a-sample-cynthia-garchomp-ex-deck/"
                "generated/deck.csv"
            ),
            strategic_role="evolution attacker and bench development",
        ),
        PolicyRegistration(
            key="library_out",
            policy_type=LibraryOutControlPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "soutasakurai-max-elo-1208-libraryout-w-crustle-great-tusk"
            ),
            default_deck=(
                "notebook_splits/"
                "soutasakurai-max-elo-1208-libraryout-w-crustle-great-tusk/"
                "generated/deck.csv"
            ),
            strategic_role="deck-out and control regression opponent",
        ),
        PolicyRegistration(
            key="kiyotah_dragapult",
            policy_type=KiyotahDragapultPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "kiyotah-a-sample-rule-based-agent-dragapult-ex-deck"
            ),
            default_deck=(
                "notebook_splits/"
                "zoli800-top-dragapult-ex-tempo-control-agent/"
                "generated/deck.csv"
            ),
            strategic_role="aggressive Phantom Dive sequencing variant",
        ),
        PolicyRegistration(
            key="iono",
            policy_type=IonoEnergyPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "kiyotah-a-sample-rule-based-agent-iono-s-deck"
            ),
            default_deck="configs/decks/iono.csv",
            strategic_role="wide-board Lightning Energy scaling",
        ),
        PolicyRegistration(
            key="abomasnow",
            policy_type=MegaAbomasnowPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "kiyotah-a-sample-rule-based-agent-mega-abomasnow-ex-deck"
            ),
            default_deck="configs/decks/mega_abomasnow_ex.csv",
            strategic_role="discard-density Abomasnow/Kyogre attacker",
        ),
        PolicyRegistration(
            key="kiyotah_lucario",
            policy_type=KiyotahMegaLucarioPolicy,
            status="promoted",
            fidelity="reviewed_strategy_port",
            source=(
                "notebook_splits/"
                "kiyotah-a-sample-rule-based-agent-mega-lucario-ex-deck"
            ),
            default_deck=(
                "notebook_splits/"
                "yaroslavkholmirzayev-mega-lucario-v2-crustle-aware-best-submit/"
                "generated/deck.csv"
            ),
            strategic_role="multi-attacker Lucario sequencing variant",
        ),
        PolicyRegistration(
            key="v1_lexicographic",
            policy_type=V1LexicographicPolicy,
            status="comparator",
            fidelity="frozen_branch_agent",
            # One key covers two branches on purpose. The frozen predictor is
            # the same blob at the same path on `v0-architecture-reset`, and
            # that branch's feature layer is the strict subset this one was
            # written against, so the two are behaviorally identical. A second
            # alias would put a duplicate row in every standings table and
            # skew the Bradley-Terry fit.
            source="branch:v1 src/pokemon_tcg_ai/policy.py@ca6a0096",
            default_deck="configs/decks/mega_lucario_ex.csv",
            strategic_role="frozen cross-branch comparator for strategic",
        ),
    )
}

RUNNABLE_POLICIES = {
    key: registration.policy_type
    for key, registration in POLICY_REGISTRY.items()
}

PROMOTED_POLICIES = {
    key: registration
    for key, registration in POLICY_REGISTRY.items()
    if registration.status == "promoted"
}

__all__ = [
    "POLICY_REGISTRY",
    "PROMOTED_POLICIES",
    "RUNNABLE_POLICIES",
    "PolicyRegistration",
]
