# Extracted from jaafarbk__pokemon-tcg-explainable-heuristic-agent.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 12]
import random


def _valid_policy_result(result, select):
    if not isinstance(result, list):
        return False
    option = select.get("option") or []
    min_count = select.get("minCount", 1)
    max_count = select.get("maxCount", min_count)
    if isinstance(min_count, bool) or isinstance(max_count, bool):
        return False
    if not isinstance(min_count, int) or not isinstance(max_count, int):
        return False
    min_count = min(min_count, max_count)
    if not (min_count <= len(result) <= max_count):
        return False
    if len(result) != len(set(result)):
        return False
    return all(isinstance(idx, int) and not isinstance(idx, bool) and 0 <= idx < len(option) for idx in result)


def decide(obs_dict, deck_provider, policy=None):
    """Never-crash decision core: deck-selection branch, else delegate to
    `policy(obs_dict)` (validated by `_valid_policy_result`), else fall
    back to a random-legal selection. Every branch is wrapped so this
    function itself never raises, a crash is an immediate loss."""
    try:
        if obs_dict.get("select") is None:
            return list(deck_provider())
        select = obs_dict["select"]
        if policy is not None:
            try:
                result = policy(obs_dict)
            except Exception:
                result = None
            if result is not None and _valid_policy_result(result, select):
                return list(result)
        option = select["option"]
        min_count = select.get("minCount", 1)
        max_count = select.get("maxCount", min_count)
        min_count = min(min_count, max_count)
        count = max(min_count, min(max_count, len(option)))
        count = max(0, min(count, len(option)))
        return random.sample(range(len(option)), count) if count else []
    except Exception:
        return []


# Demo: a deliberately-broken policy (raises) still returns a legal action.
print("decide() with a raising policy ->", decide(
    {"select": {"option": [{"type": 14}, {"type": 13}], "minCount": 1, "maxCount": 1}},
    deck_provider=lambda: list(range(1, 61)),
    policy=lambda obs: 1 / 0,
))

# %% [notebook cell 15]
import os


def read_deck_csv(path=None):
    """Read the locked 60-card deck (Section 9: Candidate 1, Water,
    src/agent/deck.csv) as a list of card IDs. Tries the ship-path
    location first, then a local-dev-relative fallback. Assumes a
    well-formed, build-controlled deck file (>= 60 integer lines --
    guaranteed by scripts/build_submission.py and smoke-tested); on a
    malformed file the envelope's catch returns a fallback rather than
    crashing."""
    if path is not None:
        file_path = path
    else:
        file_path = "deck.csv"
        if not os.path.exists(file_path):
            file_path = "/kaggle_simulations/agent/deck.csv"
    with open(file_path, "r") as file:
        csv = file.read().split("\n")
    return [int(csv[i]) for i in range(60)]


def agent(obs_dict):
    """Strategic ship agent: wires decide_action in as the envelope's
    gameplay policy, sourcing its deck from read_deck_csv.

        return decide(obs_dict, read_deck_csv, policy=decide_action)

    That line is the shipped main.py's own one-line wiring, verbatim from
    src/agent/strategic_agent.py. It is shown for legibility, not executed
    here (this notebook defines an illustrative summary of decide_action,
    not the full shipped pipeline), so calling this stub raises rather
    than silently returning None."""
    raise NotImplementedError("illustrative only, see src/agent/strategic_agent.py")

# %% [notebook cell 17]
# Excerpt of src/strategy/card_data.py (full generated file: ~2,900 lines,
# one row per competition card/attack, not reproduced in full here).
#
# CARD_STATS: {cardId: (name, hp, cardType, retreatCost, weakness, resistance, energyType, attacks)}
CARD_STATS_EXCERPT = {
    721: ("Kyogre", 150, 0, 3, 4, None, 3, (1042, 1043)),   # Candidate-1 (shipped) deck core
    602: ("Sawk", 110, 0, 1, 5, None, 6, (866, 867)),        # Candidate-2 deck core (not shipped, Section 9)
}

# ATTACK_STATS: {attackId: (name, damage, energies_required)}
ATTACK_STATS_EXCERPT = {
    1042: ("Riptide", 0, (3,)),          # a 0-damage status attack, exactly why
                                          # "attack-first" was tried and rejected (Section 9)
    1043: ("Swirling Waves", 130, (3, 3, 0)),
    867: ("Rising Chop", 90, (6,)),
}

print("Card/attack stats excerpt loaded:", len(CARD_STATS_EXCERPT), "cards,", len(ATTACK_STATS_EXCERPT), "attacks")
