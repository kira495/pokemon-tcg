"""Shared mechanic-general planner registry."""

from .allocation import AllocationPlanner
from .attack import AttackPlanner
from .base import (
    PLANNER_ANNOTATION_VERSION,
    DiscardResource,
    ObligationImpact,
    Planner,
    PlannerAnnotation,
    PlannerContext,
    PlannerSignal,
    acquisition_impact,
    annotate_candidate,
    annotate_candidates,
    combine_annotations,
    discard_obligation_impact,
)
from .bench import BenchPlanner
from .discard import DiscardPlanner
from .disruption import DisruptionPlanner
from .energy import EnergyPlanner
from .evolution import EvolutionPlanner
from .gust import GustPlanner
from .information import InformationPlanner
from .joint import JointPlanPlanner
from .movement import MovementPlanner
from .primitive import PrimitivePlanner
from .recovery import RecoveryPlanner
from .stadium import StadiumPlanner
from .tool import ToolPlanner
from .turn import EndTurnPlanner
from .tutor import TutorPlanner


PHASE3_PLANNERS: tuple[Planner, ...] = (
    AttackPlanner(),
    EnergyPlanner(),
    BenchPlanner(),
    EndTurnPlanner(),
)

PHASE6_PLANNERS: tuple[Planner, ...] = (
    InformationPlanner(),
    TutorPlanner(),
    DiscardPlanner(),
    GustPlanner(),
    BenchPlanner(),
    EvolutionPlanner(),
    MovementPlanner(),
    RecoveryPlanner(),
    ToolPlanner(),
    StadiumPlanner(),
    DisruptionPlanner(),
)

DEFAULT_PLANNERS: tuple[Planner, ...] = (
    JointPlanPlanner(),
    AllocationPlanner(),
    AttackPlanner(),
    EnergyPlanner(),
    InformationPlanner(),
    TutorPlanner(),
    DiscardPlanner(),
    GustPlanner(),
    BenchPlanner(),
    EvolutionPlanner(),
    MovementPlanner(),
    PrimitivePlanner(),
    RecoveryPlanner(),
    ToolPlanner(),
    StadiumPlanner(),
    DisruptionPlanner(),
    EndTurnPlanner(),
)


__all__ = [
    "AllocationPlanner",
    "DEFAULT_PLANNERS",
    "PHASE3_PLANNERS",
    "PHASE6_PLANNERS",
    "PLANNER_ANNOTATION_VERSION",
    "AttackPlanner",
    "BenchPlanner",
    "DiscardPlanner",
    "DiscardResource",
    "DisruptionPlanner",
    "EndTurnPlanner",
    "EnergyPlanner",
    "EvolutionPlanner",
    "GustPlanner",
    "InformationPlanner",
    "JointPlanPlanner",
    "MovementPlanner",
    "ObligationImpact",
    "Planner",
    "PlannerAnnotation",
    "PlannerContext",
    "PlannerSignal",
    "PrimitivePlanner",
    "RecoveryPlanner",
    "StadiumPlanner",
    "ToolPlanner",
    "TutorPlanner",
    "acquisition_impact",
    "annotate_candidate",
    "annotate_candidates",
    "combine_annotations",
    "discard_obligation_impact",
]
