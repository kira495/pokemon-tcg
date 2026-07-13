"""ADR-0005 spike C: reimplemented forward model, verified PER TRANSITION FAMILY.

B1 was NO-GO (the shipped State deserializer is not exported — restore-and-
branch is unreachable via the ABI). Spike C tests the remaining candidate: a
reimplemented DETERMINISTIC forward model. A full clone is impossible (the
unseeded deck shuffle, ADR-0005) — but many single-action transitions touch
only the visible board and are exactly predictable. This spike measures,
per family, whether the deterministic post-conditions of an action hold in
the recorded next observation.

Method: extract same-player, same-turn (obs, chosen_option, next_obs)
transitions from recorded replays; group by the chosen option's type
(family); for each family assert the forward model's deterministic
post-conditions against next_obs. A family is VERIFIED for one-ply exact
features when its post-conditions hold in >= 99.9% of transitions.

Verified families yield exact one-ply lookahead features (e.g.
after_attach_energy_count) even though full search stays out of reach —
partial verification is still valuable (it upgrades the DERIVED_ESTIMATED
interaction terms whose stated limitation is 'effects not applied').

Pure Python; runs on the host against replay.json files (no engine needed).
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from typing import Any, Callable


# OptionType (cg/api.py) -> family label.
FAMILY = {
    7: "play", 8: "attach", 9: "evolve", 10: "ability", 12: "retreat",
    13: "attack", 14: "end_turn", 5: "select_energy", 6: "discard_energy",
    3: "card", 1: "yes", 2: "no", 4: "number", 0: "raw_number", 11: "play_fossil",
}

VERIFY_THRESHOLD = 0.999


def _active_cell(step: list) -> dict | None:
    for cell in step:
        if cell.get("status") == "ACTIVE":
            return cell
    return None


def _pokemon_energy_count(pk: dict | None) -> int | None:
    if not pk:
        return None
    return len(pk.get("energies") or [])


def _pokemon_tool_count(pk: dict | None) -> int | None:
    if not pk:
        return None
    return len(pk.get("tools") or [])


def _slot(player: dict, area: int, index: int) -> dict | None:
    if area == 4:  # ACTIVE
        actives = player.get("active") or []
        return actives[index] if index < len(actives) else None
    if area == 5:  # BENCH
        bench = player.get("bench") or []
        return bench[index] if index < len(bench) else None
    return None


# --- per-family deterministic post-conditions -------------------------------
# Each returns True (held), False (violated), or None (not checkable here).

def check_end_turn(before: dict, after: dict, opt: dict, me: int) -> bool | None:
    cb, ca = before["current"], after["current"]
    # End turn ends the acting player's turn: either control passes to the
    # opponent, or the turn counter advances.
    return (ca.get("yourIndex") != me) or (ca.get("turn", 0) > cb.get("turn", 0))


def check_attach(before: dict, after: dict, opt: dict, me: int) -> bool | None:
    pb, pa = before["current"]["players"][me], after["current"]["players"][me]
    # A card leaves the acting hand.
    if pa["handCount"] != pb["handCount"] - 1:
        return False
    target_b = _slot(pb, opt.get("inPlayArea"), opt.get("inPlayIndex", 0))
    target_a = _slot(pa, opt.get("inPlayArea"), opt.get("inPlayIndex", 0))
    if target_b is None or target_a is None:
        return None
    energy_grew = _pokemon_energy_count(target_a) == (_pokemon_energy_count(target_b) or 0) + 1
    tool_grew = _pokemon_tool_count(target_a) == (_pokemon_tool_count(target_b) or 0) + 1
    # Exactly one of {energy, tool} on the target grows by one.
    return bool(energy_grew) ^ bool(tool_grew)


def check_play(before: dict, after: dict, opt: dict, me: int) -> bool | None:
    pb, pa = before["current"]["players"][me], after["current"]["players"][me]
    # Playing a card from hand removes exactly one card from the hand.
    return pa["handCount"] == pb["handCount"] - 1


def check_retreat(before: dict, after: dict, opt: dict, me: int) -> bool | None:
    pb, pa = before["current"]["players"][me], after["current"]["players"][me]
    ab = (pb.get("active") or [None])[0]
    aa = (pa.get("active") or [None])[0]
    if ab is None or aa is None:
        return None
    # The active Pokemon changes, and the new active was on the bench before.
    if aa.get("id") == ab.get("id") and aa.get("serial") == ab.get("serial"):
        return False
    bench_serials = {(b or {}).get("serial") for b in (pb.get("bench") or [])}
    return aa.get("serial") in bench_serials


def check_evolve(before: dict, after: dict, opt: dict, me: int) -> bool | None:
    pb, pa = before["current"]["players"][me], after["current"]["players"][me]
    target_b = _slot(pb, opt.get("inPlayArea"), opt.get("inPlayIndex", 0))
    target_a = _slot(pa, opt.get("inPlayArea"), opt.get("inPlayIndex", 0))
    if target_b is None or target_a is None:
        return None
    # Evolution changes the card id in place while keeping damage/energies
    # (carry-over) — id changes, energies preserved.
    if target_a.get("id") == target_b.get("id"):
        return False
    return _pokemon_energy_count(target_a) == _pokemon_energy_count(target_b)


CHECKERS: dict[str, Callable] = {
    "end_turn": check_end_turn,
    "attach": check_attach,
    "play": check_play,
    "retreat": check_retreat,
    "evolve": check_evolve,
}


def iter_transitions(replay: dict):
    """Kaggle records the action one step AFTER the observation it answers:
    step[i][me].observation -> step[i+1][me].action (the response) ->
    step[i+1] resulting state. Only within-turn transitions (me still ACTIVE
    at i+1) are the deterministic regime; end_turn legitimately hands off."""
    steps = replay.get("steps") or []
    for i in range(len(steps) - 1):
        cell = _active_cell(steps[i])
        if not cell:
            continue
        obs = cell.get("observation") or {}
        sel = obs.get("select")
        if not sel or "current" not in obs:
            continue
        me = obs["current"].get("yourIndex")
        if me is None or me >= len(steps[i + 1]):
            continue
        response = steps[i + 1][me]
        action = response.get("action")
        options = sel.get("option") or []
        if not (isinstance(action, list) and action and action[0] < len(options)):
            continue
        opt = options[action[0]]
        # Resulting state for a within-turn action is me's own next cell.
        nobs = response.get("observation") or {}
        if "current" not in nobs:
            continue
        if nobs["current"].get("yourIndex") != me and opt.get("type") != 14:
            continue  # turn handed off (not a within-turn transition)
        yield obs, opt, nobs, me


def run(replay_paths: list[Path]) -> dict:
    family_counts: dict[str, int] = defaultdict(int)
    results: dict[str, dict[str, int]] = defaultdict(lambda: {"held": 0, "violated": 0, "uncheckable": 0})
    for path in replay_paths:
        try:
            replay = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        for before, opt, after, me in iter_transitions(replay):
            family = FAMILY.get(opt.get("type"), f"type_{opt.get('type')}")
            family_counts[family] += 1
            checker = CHECKERS.get(family)
            if checker is None:
                continue
            outcome = checker(before, after, opt, me)
            if outcome is None:
                results[family]["uncheckable"] += 1
            elif outcome:
                results[family]["held"] += 1
            else:
                results[family]["violated"] += 1

    verified = {}
    for family, counts in results.items():
        checked = counts["held"] + counts["violated"]
        rate = counts["held"] / checked if checked else None
        verified[family] = {
            **counts,
            "checked": checked,
            "postcondition_hold_rate": round(rate, 5) if rate is not None else None,
            "verified_one_ply": bool(rate is not None and rate >= VERIFY_THRESHOLD and checked >= 30),
        }

    verified_families = sorted(f for f, v in verified.items() if v["verified_one_ply"])
    return {
        "spike": "c_forward_model_per_family",
        "b1_precondition": "NO-GO (deserializer not exported) — see spike_b1 report",
        "replays": len(replay_paths),
        "transitions_total": sum(family_counts.values()),
        "family_census": dict(sorted(family_counts.items(), key=lambda kv: -kv[1])),
        "verification": verified,
        "verified_one_ply_families": verified_families,
        "verify_threshold": VERIFY_THRESHOLD,
        "verdict": "PARTIAL-GO" if verified_families else "NO-GO",
        "note": (
            "verified families support EXACT one-ply lookahead features "
            "(they upgrade DERIVED_ESTIMATED interaction terms); families "
            "touching the deck (draw/search) are unverifiable by design "
            "(unseeded shuffle, ADR-0005) and are correctly absent"
        ),
    }


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays-glob", action="append", required=True)
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    paths: list[Path] = []
    for pattern in args.replays_glob:
        paths.extend(Path().glob(pattern))
    paths = sorted(set(paths))
    if not paths:
        raise SystemExit("no replays matched")
    report = run(paths)
    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
