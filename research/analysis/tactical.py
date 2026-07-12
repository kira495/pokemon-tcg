"""Policy-family-agnostic tactical analysis with confidence bases (C.5).

Semantic predicates computed from exported decision rows (dense features +
options), independent of how the acting policy was implemented. Each label
carries ``basis`` derived from the classification of its input features:

* ``exact`` — inputs are RAW/DERIVED_EXACT (legality facts, payability
  claims): eligible for hard regression gates.
* ``estimated`` — inputs include DERIVED_ESTIMATED (damage/KO estimates,
  variable damage, unresolved Special Energy): investigation hints only.

This replaces the reason-string coupling of the legacy loss taxonomy for
learned policies (finding H5).
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator, Mapping
from dataclasses import dataclass


BASIS_EXACT = "exact"
BASIS_ESTIMATED = "estimated"


@dataclass(frozen=True)
class TacticalLabel:
    label: str
    basis: str
    confidence: float
    decision_id: str
    detail: str = ""


class FeatureIndex:
    """Column lookup for dense action/joint rows under one manifest."""

    def __init__(self, manifest: Mapping) -> None:
        self.action_position = {
            entry["name"]: index for index, entry in enumerate(manifest["action"])
        }

    def action_value(self, row: Mapping, option_position: int, name: str) -> float:
        column = self.action_position.get(name)
        if column is None:
            return 0.0
        return float(row["features"]["actions"][option_position][column])


def _chosen_positions(row: Mapping) -> set[int]:
    index_to_position = {
        option["index"]: position for position, option in enumerate(row["options"])
    }
    return {
        index_to_position[i]
        for i in row["behavior"]["chosen_indices"]
        if i in index_to_position
    }


def analyze_decision(row: Mapping, index: FeatureIndex) -> Iterator[TacticalLabel]:
    options = row["options"]
    chosen = _chosen_positions(row)
    if not chosen:
        return
    decision_id = str(row["decision_id"])

    # missed_win_by_prizes (ESTIMATED: rides the KO estimate).
    winning = {
        pos
        for pos in range(len(options))
        if index.action_value(row, pos, "action_modeled_wins_by_prizes") > 0
    }
    if winning and not (winning & chosen):
        variable = any(
            index.action_value(row, pos, "action_modeled_damage_is_variable") > 0
            for pos in winning
        )
        yield TacticalLabel(
            label="missed_win_by_prizes",
            basis=BASIS_ESTIMATED,
            confidence=0.4 if variable else 0.6,
            decision_id=decision_id,
            detail=f"winning options at positions {sorted(winning)}",
        )

    # missed_lethal (ESTIMATED: KO estimate; lower confidence under variable damage).
    lethal = {
        pos
        for pos in range(len(options))
        if index.action_value(row, pos, "action_modeled_would_ko_est") > 0
    }
    if lethal and not (lethal & chosen) and not winning:
        variable = any(
            index.action_value(row, pos, "action_modeled_damage_is_variable") > 0
            for pos in lethal
        )
        yield TacticalLabel(
            label="missed_lethal",
            basis=BASIS_ESTIMATED,
            confidence=0.35 if variable else 0.55,
            decision_id=decision_id,
            detail=f"ko options at positions {sorted(lethal)}",
        )

    # passed_with_playable_actions (EXACT: pure legality facts).
    end_turn_positions = {
        pos for pos, option in enumerate(options) if option["kind"] == "end_turn"
    }
    if chosen & end_turn_positions:
        playable = {
            pos
            for pos, option in enumerate(options)
            if option["kind"] in {"attack", "play_card", "attach_energy", "use_ability"}
        }
        if playable:
            yield TacticalLabel(
                label="passed_with_playable_actions",
                basis=BASIS_EXACT,
                confidence=0.7,
                decision_id=decision_id,
                detail=f"passed over {len(playable)} playable options",
            )

    # promoted_unready_over_ready (EXACT: definitely-payable claims).
    if row["context_key"] == "promote" and len(options) > 1:
        ready = {
            pos
            for pos in range(len(options))
            if index.action_value(row, pos, "action_modeled_target_ready_exact") > 0
        }
        if ready and not (ready & chosen):
            chosen_uncertain = any(
                index.action_value(row, pos, "action_modeled_target_uncertain") > 0
                for pos in chosen
            )
            yield TacticalLabel(
                label="promoted_unready_over_ready",
                basis=BASIS_EXACT if not chosen_uncertain else BASIS_ESTIMATED,
                confidence=0.5,
                decision_id=decision_id,
                detail=f"ready promotions at positions {sorted(ready)}",
            )


def analyze_rows(rows: Iterable[Mapping], manifest: Mapping) -> Iterator[TacticalLabel]:
    index = FeatureIndex(manifest)
    for row in rows:
        yield from analyze_decision(row, index)


__all__ = [
    "BASIS_ESTIMATED",
    "BASIS_EXACT",
    "FeatureIndex",
    "TacticalLabel",
    "analyze_decision",
    "analyze_rows",
]
