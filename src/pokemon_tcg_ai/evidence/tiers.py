"""The evidence ladder: how strongly a claim about play is supported.

Replays can show that strong agents *tend* to do something.  They cannot show
that doing it *causes* a better result, because the recorded game only ever
executed the action that was actually chosen.  The ladder exists so that
distinction survives contact with a spreadsheet: every strategic claim carries
the rung it actually earned, and promotion machinery can refuse to act on a
claim that never climbed high enough.

Rungs, weakest first:

``DESCRIPTIVE``
    Strong agents often choose this.  A frequency, nothing more.  Confounded by
    deck, opponent pool, seat, and meta period.

``MATCHED_ASSOCIATION``
    Among *comparable* states, this choice is followed by better trajectories.
    Controls for the obvious confounders, but still observational: the agents
    who chose it may differ from those who did not in ways not measured.

``HELD_OUT_PREDICTIVE``
    The relationship still holds on time periods, policy instances, and decks
    withheld from its discovery.  Rules out having fit noise; does not rule out
    a common cause.

``SIMULATOR_VALIDATED``
    A controlled experiment in CABT shows the action beats the alternatives
    from the same position.  This is the only rung close to causal, and the
    only one that may justify changing how the agent plays.
"""

from __future__ import annotations

from enum import Enum


class EvidenceTier(str, Enum):
    """Ordered support levels for a strategic claim."""

    DESCRIPTIVE = "descriptive"
    MATCHED_ASSOCIATION = "matched_association"
    HELD_OUT_PREDICTIVE = "held_out_predictive"
    SIMULATOR_VALIDATED = "simulator_validated"

    @property
    def rank(self) -> int:
        """Position on the ladder, 0 (weakest) through 3 (strongest)."""

        return _TIER_ORDER[self]

    @property
    def is_causal(self) -> bool:
        """Whether this rung supports a causal claim about action quality.

        Only ``SIMULATOR_VALIDATED`` does.  Everything below it is an
        association drawn from games whose actions we did not choose.
        """

        return self is EvidenceTier.SIMULATOR_VALIDATED

    def at_least(self, floor: "EvidenceTier") -> bool:
        """Whether this rung meets or exceeds ``floor``."""

        return self.rank >= floor.rank

    def __lt__(self, other: object) -> bool:  # noqa: D105 - ordering helper
        if not isinstance(other, EvidenceTier):
            return NotImplemented
        return self.rank < other.rank

    def __le__(self, other: object) -> bool:  # noqa: D105
        if not isinstance(other, EvidenceTier):
            return NotImplemented
        return self.rank <= other.rank

    def __gt__(self, other: object) -> bool:  # noqa: D105
        if not isinstance(other, EvidenceTier):
            return NotImplemented
        return self.rank > other.rank

    def __ge__(self, other: object) -> bool:  # noqa: D105
        if not isinstance(other, EvidenceTier):
            return NotImplemented
        return self.rank >= other.rank


_TIER_ORDER: dict[EvidenceTier, int] = {
    EvidenceTier.DESCRIPTIVE: 0,
    EvidenceTier.MATCHED_ASSOCIATION: 1,
    EvidenceTier.HELD_OUT_PREDICTIVE: 2,
    EvidenceTier.SIMULATOR_VALIDATED: 3,
}

#: The weakest rung that may justify changing agent behaviour.  Anything below
#: this is a hypothesis: useful for prioritising work and seeding experiments,
#: never for shipping a change.
BEHAVIOUR_CHANGE_FLOOR = EvidenceTier.SIMULATOR_VALIDATED

#: The weakest rung that may justify spending simulator time on a hypothesis.
#: Below this a claim has not even survived its own discovery sample.
EXPERIMENT_FLOOR = EvidenceTier.MATCHED_ASSOCIATION


__all__ = [
    "BEHAVIOUR_CHANGE_FLOOR",
    "EXPERIMENT_FLOOR",
    "EvidenceTier",
]
