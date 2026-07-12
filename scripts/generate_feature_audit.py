"""Generate the stratified feature-audit sheet (addendum §9).

Walks replays, re-encodes both seats' decisions with the v2 feature spec, and
samples decisions into audit strata with minimum cells across: Basic-only
energy, each modeled Special Energy card, unknown Special Energy, fixed /
variable damage, weakness applied, resistance applied, Mega ex target, prize
modifier present, each status condition, retreat affordable/unaffordable.

The output CSV is the sheet a human audits by replaying the referenced
decision; the completed sheet is committed alongside the feature-set manifest.

Usage:
    python scripts/generate_feature_audit.py outputs/evals/<run> \
        --out outputs/audits/feature_audit_v2.csv [--per-stratum 3]
"""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.actions import parse_action_options
from pokemon_tcg_ai.features import build_state_feature_values
from pokemon_tcg_ai.special_energy import SPECIAL_ENERGY_RULES
from pokemon_tcg_ai.state import parse_snapshot


STATUS_CONDITIONS = ("asleep", "burned", "confused", "paralyzed", "poisoned")


def _attached_energy_ids(snapshot) -> list[int]:
    ids: list[int] = []
    for player in (snapshot.us, snapshot.opponent):
        for pokemon in (player.active, *player.bench):
            if pokemon is not None:
                ids.extend(int(e) for e in pokemon.energies)
    return ids


def strata_for(snapshot, state_values, cards) -> list[str]:
    strata: list[str] = []
    energy_ids = _attached_energy_ids(snapshot)
    special_attached = [e for e in energy_ids if e in SPECIAL_ENERGY_RULES]
    unknown_attached = [e for e in energy_ids if cards.get(e) is None]
    if energy_ids and not special_attached and not unknown_attached:
        strata.append("basic_energy_only")
    for card_id in set(special_attached):
        strata.append(f"special_energy_{card_id}_{cards[card_id].name.replace(' ', '_')}")
    if unknown_attached:
        strata.append("unknown_special_energy")
    if state_values.get("us_modeled_active_damage_is_variable"):
        strata.append("variable_damage")
    elif state_values.get("us_modeled_active_damage_vs_opposing_est", 0) > 0:
        strata.append("fixed_damage")
    # Weakness/resistance application detection.
    us_card = cards.get(snapshot.us.active.card_id) if snapshot.us.active else None
    opp_card = cards.get(snapshot.opponent.active.card_id) if snapshot.opponent.active else None
    if us_card and opp_card and us_card.card_type:
        attacker_type = us_card.card_type.strip("{} ")
        if opp_card.weakness.strip("{} ") == attacker_type:
            strata.append("weakness_applied")
        if opp_card.resistance.strip("{} ") == attacker_type:
            strata.append("resistance_applied")
    if opp_card is not None and opp_card.is_mega_ex:
        strata.append("mega_ex_target")
    if state_values.get("us_active_prize_value") == 3.0 or (
        opp_card is not None and 12 in [int(e) for e in (snapshot.opponent.active.energies if snapshot.opponent.active else ())]
    ):
        strata.append("prize_modifier_or_mega_present")
    for condition in STATUS_CONDITIONS:
        if state_values.get(f"us_active_is_{condition}") or state_values.get(f"opp_active_is_{condition}"):
            strata.append(f"status_{condition}")
    if state_values.get("us_active_retreat_cost", 0) > 0:
        strata.append(
            "retreat_affordable"
            if state_values.get("us_active_can_pay_retreat")
            else "retreat_unaffordable"
        )
    if state_values.get("us_modeled_active_payability_uncertain"):
        strata.append("payability_uncertain")
    # CABT legal-now authority vs modeled future readiness (addendum §1):
    # an ATTACK option the engine exposes is legal NOW even when the model
    # calls the active not-definitely-ready — these rows audit that the
    # modeled namespace never contradicts observed legality semantics.
    if state_values.get("us_can_attack") and not state_values.get(
        "us_modeled_active_attack_ready_exact"
    ):
        strata.append("legal_now_vs_modeled_readiness")
    return strata


AUDIT_FEATURES = (
    "us_can_attack",
    "us_modeled_active_attack_ready_exact",
    "us_modeled_active_attack_ready_optimistic",
    "us_modeled_active_payability_uncertain",
    "us_modeled_active_shortfall_lower",
    "us_modeled_active_shortfall_upper",
    "us_modeled_active_damage_vs_opposing_est",
    "us_modeled_active_damage_is_variable",
    "us_modeled_active_attack_is_lethal_est",
    "us_active_retreat_cost",
    "us_active_can_pay_retreat",
    "us_active_prize_value",
    "opp_active_prize_value",
    "us_active_status_count",
    "opp_active_status_count",
)


def _evidence(snapshot, cards) -> dict:
    """Per-row audit evidence: the raw facts the auditor checks values against."""
    def describe(pokemon):
        if pokemon is None:
            return ""
        card = cards.get(pokemon.card_id)
        attacks = (
            "; ".join(
                f"{attack.clean_name} {attack.cost}={attack.damage or '-'}"
                for attack in card.attacks
                if not attack.is_ability
            )
            if card
            else "?"
        )
        energies = ",".join(
            (cards[e].name if e in cards else str(e)) for e in pokemon.energies
        )
        rule = card.rule if card else "?"
        weak = card.weakness if card else "?"
        resist = card.resistance if card else "?"
        retreat = card.retreat if card else "?"
        return (
            f"hp {pokemon.hp}/{pokemon.max_hp}; rule {rule or '-'}; "
            f"weak {weak or '-'}; resist {resist or '-'}; retreat {retreat}; "
            f"energy [{energies or '-'}]; attacks [{attacks}]"
        )

    return {
        "us_active_evidence": describe(snapshot.us.active),
        "opp_active_evidence": describe(snapshot.opponent.active),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dirs", type=Path, nargs="+")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--per-stratum", type=int, default=3)
    args = parser.parse_args()

    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    sampled: dict[str, list[dict]] = defaultdict(list)

    replay_paths = [
        path for run_dir in args.run_dirs for path in sorted(run_dir.glob("battle_*/replay.json"))
    ]
    for replay_path in replay_paths:
        replay = json.loads(replay_path.read_text(encoding="utf-8"))
        for step_index, step in enumerate(replay.get("steps") or []):
            for agent_index, agent_state in enumerate(step):
                obs = agent_state.get("observation") or {}
                select = obs.get("select")
                if not isinstance(select, dict) or not select.get("option"):
                    continue
                snapshot = parse_snapshot(obs, cards)
                options = parse_action_options(obs)
                if snapshot is None or not options:
                    continue
                state_values = build_state_feature_values(snapshot, options, cards)
                for stratum in strata_for(snapshot, state_values, cards):
                    if len(sampled[stratum]) >= args.per_stratum:
                        continue
                    row = {
                        "stratum": stratum,
                        "replay": str(replay_path),
                        "step": step_index,
                        "seat": agent_index,
                        "turn": snapshot.turn,
                        "us_active": snapshot.us.active.name if snapshot.us.active else "",
                        "opp_active": snapshot.opponent.active.name if snapshot.opponent.active else "",
                        "verdict": "",       # filled by the human auditor
                        "notes": "",
                    }
                    for name in AUDIT_FEATURES:
                        row[name] = state_values.get(name, "")
                    row.update(_evidence(snapshot, cards))
                    sampled[stratum].append(row)

    rows = [row for stratum_rows in sampled.values() for row in stratum_rows]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys()) if rows else ["stratum"]
    with args.out.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    print(f"strata covered: {len(sampled)}; rows: {len(rows)}")
    for stratum in sorted(sampled):
        print(f"  {stratum}: {len(sampled[stratum])}")
    print(f"wrote audit sheet: {args.out}")


if __name__ == "__main__":
    main()
