"""Strategic baseline with the learned strong-play candidate ranker attached.

Separate registrable policy rather than a flag on ``strategic`` so an arena run
can put the two in the same tournament and have the schedule fingerprint record
which arm is which.

The shadow corpus showed candidate *retention* recall at 0.988 against 0.366
semantic agreement: the heuristic almost always holds the strong player's
action and then ranks something else above it.  This policy changes only that
ranking -- the candidate set, the legality path, and the fallback are the
baseline's.
"""

from __future__ import annotations

import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..learning.advisors import RankerCandidatePriorAdvisor
from ..learning.artifacts import load_model_artifact
from ..learning.contracts import POLICY_PRIOR_MODEL_VERSION
from ..learning.prior import SparseLinearPolicyPrior
from ..models import CardDefinition
from .strategic import StrategicHeuristicPolicy


RANKER_ARTIFACT_ENV = "POKEMON_RANKER_ARTIFACT"
DEFAULT_RANKER_ARTIFACT = "/data/training/ranker_v1.json"


def load_ranker(path: str | Path | None = None) -> SparseLinearPolicyPrior:
    """Load the trained ranker, refusing to silently degrade.

    A missing artifact must raise: an A/B whose treatment arm quietly fell back
    to the baseline would report "no effect" for a model that never ran.
    """

    resolved = Path(
        path
        or os.environ.get(RANKER_ARTIFACT_ENV)
        or DEFAULT_RANKER_ARTIFACT
    )
    model = load_model_artifact(
        resolved,
        expected_model_version=POLICY_PRIOR_MODEL_VERSION,
    )
    if not isinstance(model, SparseLinearPolicyPrior):
        raise TypeError(
            f"{resolved} is not a policy prior: {type(model).__name__}"
        )
    if not model.weights:
        raise ValueError(f"{resolved} has no weights; it would be a no-op")
    return model


class StrategicRankerPolicy(StrategicHeuristicPolicy):
    """``strategic`` plus the learned candidate prior."""

    name = "strategic_ranker"
    provenance = "project"

    def __init__(
        self,
        *,
        deck: Sequence[int],
        cards: Mapping[int, CardDefinition],
        seed: int,
        seat: int,
        artifact_path: str | Path | None = None,
        **kwargs: object,
    ) -> None:
        kwargs.pop("candidate_prior", None)
        super().__init__(
            deck=deck,
            cards=cards,
            seed=seed,
            seat=seat,
            candidate_prior=RankerCandidatePriorAdvisor(
                model=load_ranker(artifact_path)
            ),
            **kwargs,
        )


__all__ = [
    "DEFAULT_RANKER_ARTIFACT",
    "RANKER_ARTIFACT_ENV",
    "StrategicRankerPolicy",
    "load_ranker",
]
