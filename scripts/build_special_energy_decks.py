"""Build audit-exercise decks that actually play Special Energy cards.

No corpus deck includes any of the 12 Special Energy cards, so the feature
audit's Special Energy strata are structurally empty. These decks exist to
generate games where the cards are attached and the payability model's
conditional provisions can be audited against real board states.

Deck 1 (fire base): swaps 8 basic Fire energies of the charizard deck for
colorless-friendly specials — Boomerang, Mist, Spiky, Prism, Ignition, and
exactly ONE ACE SPEC (Legacy Energy).
Deck 2 (Team Rocket base): built from the Team Rocket's Crobat ex coverage
deck with 4x Team Rocket's Energy (its attach restriction requires Team
Rocket's Pokemon) plus Neo Upper as its single ACE SPEC.

Both decks are validated with the standard deck validator before writing.
"""

from __future__ import annotations

import json
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import load_deck, validate_deck, write_deck


BOOMERANG, NEO_UPPER, MIST, LEGACY = 9, 10, 11, 12
SPIKY, TEAM_ROCKETS, PRISM, IGNITION = 14, 15, 16, 17


def _swap_energy(deck: list[int], cards, remove_count: int, additions: list[int]) -> list[int]:
    assert len(additions) == remove_count
    result = list(deck)
    removed = 0
    for index in range(len(result) - 1, -1, -1):
        if removed >= remove_count:
            break
        card = cards.get(result[index])
        if card is not None and card.is_basic_energy:
            result.pop(index)
            removed += 1
    if removed < remove_count:
        raise SystemExit(f"could not remove {remove_count} basic energies (got {removed})")
    result.extend(additions)
    return result


def main() -> None:
    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    out_dir = ROOT / "configs" / "decks" / "audit"
    out_dir.mkdir(parents=True, exist_ok=True)

    # charizard_fire already carries an ACE SPEC, so this deck takes only
    # non-ACE specials. Legacy and Enriching Energy therefore stay
    # game-unexercised for now (registry-reviewed only — noted in the audit).
    fire = load_deck(ROOT / "configs" / "decks" / "charizard_fire.csv")
    fire_special = _swap_energy(
        fire, cards, 8,
        [BOOMERANG, BOOMERANG, MIST, MIST, SPIKY, PRISM, PRISM, IGNITION],
    )

    rocket = load_deck(
        ROOT
        / "research/configs/decks/generated/coverage/coverage_075_darkness_team_rocket_s_crobat_ex.csv"
    )
    rocket_special = _swap_energy(
        rocket, cards, 5,
        [TEAM_ROCKETS, TEAM_ROCKETS, TEAM_ROCKETS, TEAM_ROCKETS, NEO_UPPER],
    )

    for name, deck in (
        ("audit_fire_special_energy", fire_special),
        ("audit_rocket_special_energy", rocket_special),
    ):
        errors = validate_deck(deck, cards)
        if errors:
            raise SystemExit(f"{name}: {'; '.join(errors)}")
        ace_specs = sum(1 for card_id in deck if cards[card_id].rule == "ACE SPEC")
        if ace_specs > 1:
            raise SystemExit(f"{name}: {ace_specs} ACE SPEC cards (max 1 per deck)")
        specials = Counter(
            cards[card_id].name for card_id in deck if cards[card_id].is_special_energy
        )
        path = out_dir / f"{name}.csv"
        write_deck(path, deck)
        print(f"{path}: {len(deck)} cards; specials: {dict(specials)}")


if __name__ == "__main__":
    main()
