# Extracted from emanuellcs__ptcg-deck-aware-rule-based-agent.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
# Standard library imports
import os
import sys
import random
import json
import tarfile
import shutil
from pathlib import Path
from collections import defaultdict, Counter

CG_DIR = "/kaggle/input/datasets/kiyotah/cg-lib/cg"

if CG_DIR is None:
    raise RuntimeError("Could not find the cg/ library.")

# Make cg importable
sys.path.insert(0, os.path.dirname(CG_DIR))
print(f"Using cg/ from: {CG_DIR}")

# Import the simulator's dataclasses and enums
from cg.api import (
    AreaType, Card, CardType, EnergyType, LogType, Observation,
    OptionType, Pokemon, SelectContext, SelectType,
    SpecialConditionType, all_card_data, all_attack, to_observation_class,
)
from cg.game import battle_start, battle_finish, battle_select, visualize_data

print("cg imports successful")
print(f"Total cards known to simulator: {len(all_card_data())}")
print(f"Total attacks known to simulator: {len(all_attack())}")

# %% [notebook cell 6]
# Load the card metadata CSV.
CSV_PATH = "/kaggle/input/competitions/pokemon-tcg-ai-battle/EN_Card_Data.csv"
if CSV_PATH is None:
    raise RuntimeError("EN_Card_Data.csv not found.")

import csv
card_rows = []
with open(CSV_PATH, "r", encoding="utf-8") as f:
    for row in csv.DictReader(f):
        card_rows.append(row)

print(f"Loaded {len(card_rows)} card rows from {CSV_PATH}")
print(f"Columns: {list(card_rows[0].keys())}")

# Category breakdown
print("\nCard categories:")
for cat, count in Counter(r["Category"] for r in card_rows).most_common():
    print(f"  {cat:<40s} : {count}")

# Stage / type breakdown
print("\nStages/Types (top 10):")
for s, count in Counter(r["Stage (Pokémon)/Type (Energy and Trainer)"] for r in card_rows).most_common(10):
    print(f"  {s:<25s} : {count}")

# Build a (Card ID -> row) lookup for the rest of the notebook
CSV_BY_ID = {int(r["Card ID"]): r for r in card_rows}
print(f"\nUnique Card IDs in CSV: {len(CSV_BY_ID)}")
print(f"Card ID range: {min(CSV_BY_ID)} .. {max(CSV_BY_ID)}")

# %% [notebook cell 8]
# The four sample decks' key cards (from the organizer notebooks)
SAMPLE_DECK_KEY_CARDS = {
    "Mega Abomasnow ex": {
        "Kyogre":              721,
        "Snover":              722,
        "Mega Abomasnow ex":   723,
        "Ultra Ball":          1121,
        "Mega Signal":         1145,
        "Precious Trolley":    1126,
        "Maximum Belt":        1158,
        "Carmine":             1192,
        "Lillie's Determination": 1227,
        "Cyrano":              1205,
        "Waitress":            1235,
        "Surfing Beach":       1262,
        "Basic Water Energy":  3,
    },
    "Dragapult ex": {
        "Dreepy":              119,
        "Drakloak":            120,
        "Dragapult ex":        121,
        "Fezandipiti ex":      140,
        "Latias ex":           184,
        "Budew":               235,
        "Meowth ex":           1071,
        "Rare Candy":          1079,
        "Unfair Stamp":        1080,
        "Buddy-Buddy Poffin":  1086,
        "Night Stretcher":     1097,
        "Crushing Hammer":     1120,
        "Ultra Ball":          1121,
        "Poké Pad":            1152,
        "Lucky Helmet":        1156,
        "Boss's Orders":       1182,
        "Crispin":             1198,
        "Brock's Scouting":    1210,
        "Lillie's Determination": 1227,
        "Team Rocket's Watchtower": 1256,
        "Basic Fire Energy":   2,
        "Basic Psychic Energy": 5,
    },
    "Iono's (Bellibolt ex)": {
        "Iono's Voltorb":      265,
        "Iono's Tadbulb":      268,
        "Iono's Bellibolt ex": 269,
        "Iono's Wattrel":      270,
        "Iono's Kilowattrel":  271,
        "Buddy-Buddy Poffin":  1086,
        "Night Stretcher":     1097,
        "Max Rod":             1110,
        "Energy Retrieval":    1118,
        "Ultra Ball":          1121,
        "Poké Pad":            1152,
        "Lillie's Determination": 1227,
        "Canari":              1233,
        "Levincia":            1254,
        "Basic Lightning Energy": 4,
    },
    "Mega Lucario ex": {
        "Makuhita":            673,
        "Hariyama":            674,
        "Lunatone":            675,
        "Solrock":             676,
        "Riolu":               677,
        "Mega Lucario ex":     678,
        "Dusk Ball":           1102,
        "Switch":              1123,
        "Premium Power Pro":   1141,
        "Fighting Gong":       1142,
        "Poké Pad":            1152,
        "Hero's Cape":         1159,
        "Boss's Orders":       1182,
        "Carmine":             1192,
        "Lillie's Determination": 1227,
        "Gravity Mountain":    1252,
        "Basic Fighting Energy": 6,
    },
}

# Pretty-print the cards used in each sample deck
for deck_name, cards in SAMPLE_DECK_KEY_CARDS.items():
    print(f"\n=== {deck_name} ===")
    for card_name, cid in cards.items():
        row = CSV_BY_ID.get(cid, {})
        cat = row.get("Category", "?")
        stage = row.get("Stage (Pokémon)/Type (Energy and Trainer)", "?")
        hp = row.get("HP", "-")
        print(f"  ID {cid:>5d}: {card_name:<28s} | {cat:<10s} | stage={stage:<15s} | HP={hp}")

# %% [notebook cell 10]
# Card ID constants -- defined once, used everywhere.
# (Mirrors the constants in main.py)

# --- Mega Abomasnow ex deck ---
KYOGRE                 = 721
SNOVER                 = 722
MEGA_ABOMASNOW_EX      = 723
MAXIMUM_BELT           = 1158   # Pokemon Tool
MEGA_SIGNAL            = 1145   # Item
CYRANO                 = 1205   # Supporter
LILLIE_DETERMINATION   = 1227   # Supporter
WAITRESS               = 1235   # Supporter
BASIC_WATER_ENERGY     = 3

# Alternative Mega Abomasnow ex cards (used in the notebook deck variant)
ULTRA_BALL             = 1121   # Item
PRECIOUS_TROLLEY       = 1126   # Item
CARMINE                = 1192   # Supporter
SURFING_BEACH          = 1262   # Stadium

# --- Dragapult ex deck ---
DREEPY                 = 119
DRAKLOAK               = 120
DRAGAPULT_EX           = 121
FEZANDIPITI_EX         = 140
LATIAS_EX              = 184
BUDEW                  = 235
MEOWTH_EX              = 1071
RARE_CANDY             = 1079
UNFAIR_STAMP           = 1080
BUDDY_BUDDY_POFFIN     = 1086
NIGHT_STRETCHER        = 1097
CRUSHING_HAMMER        = 1120
POKE_PAD               = 1152
LUCKY_HELMET           = 1156
BOSS_ORDERS            = 1182
CRISPIN                = 1198
BROCK_SCOUTING         = 1210
TEAM_ROCKET_WATCHTOWER = 1256
BASIC_FIRE_ENERGY      = 2
BASIC_PSYCHIC_ENERGY   = 5

# --- Iono's deck ---
IONO_VOLTORB           = 265
IONO_TADBULB           = 268
IONO_BELLIBOLT_EX      = 269
IONO_WATTREL           = 270
IONO_KILOWATTREL       = 271
MAX_ROD                = 1110
ENERGY_RETRIEVAL       = 1118
CANARI                 = 1233
LEVINCIA               = 1254
BASIC_LIGHTNING_ENERGY = 4

# --- Mega Lucario ex deck ---
MAKUHITA               = 673
HARIYAMA               = 674
LUNATONE               = 675
SOLROCK                = 676
RIOLU                  = 677
MEGA_LUCARIO_EX        = 678
DUSK_BALL              = 1102
SWITCH                 = 1123
PREMIUM_POWER_PRO      = 1141
FIGHTING_GONG          = 1142
HERO_CAPE              = 1159
GRAVITY_MOUNTAIN       = 1252
BASIC_FIGHTING_ENERGY  = 6


# --------------------------------------------------------------------------
# Hardcoded 60-card deck lists (from the four sample deck CSVs)
# --------------------------------------------------------------------------
DECK_MEGA_ABOMASNOW = [
    721, 721, 722, 722, 722, 722, 723, 723, 723, 723,
    1121, 1121, 1121, 1121, 1126,
    1192, 1192, 1192, 1192, 1227, 1227, 1227, 1227, 1262, 1262, 1262,
] + [3] * 34

DECK_DRAGAPULT = [
    119,119,119,119, 120,120,120,120, 121,121,121,
    140, 184, 235,235, 1071,
    1079,1079, 1080,
    1086,1086,1086,1086, 1097,1097,
    1120,1120,1120,1120, 1121,1121,1121,1121, 1152,1152,1152, 1156,
    1182,1182,1182, 1198,1198,1198,1198, 1210,1210,
    1227,1227,1227,1227, 1256,1256,
    2,2,2,2, 5,5,5,5
]

DECK_IONO = [
    265,265,265, 268,268,268, 269,269,269,
    270,270,270, 271,271,271,
    1086,1086,1086, 1097,1097, 1110, 1118,
    1121,1121,1121, 1152,1152,
    1227,1227,1227,1227, 1233,1233,1233,1233, 1254,1254,1254,
] + [4] * 22

DECK_MEGA_LUCARIO = [
    673,673, 674,674, 675,675, 676,676,676, 677,677,677, 678,678,678,678,
    1102,1102,1102,1102, 1123,1123,
    1141,1141,1141,1141, 1142,1142,1142,1142,
    1152,1152,1152,1152, 1159,
    1182,1182, 1192,1192,1192,1192,
    1227,1227,1227,1227, 1252,1252,
] + [6] * 13


def detect_archetype(deck: list[int]) -> str:
    """Detect which of the four sample archetypes the deck matches.

    Returns one of: 'mega_abomasnow', 'dragapult', 'iono', 'mega_lucario', 'generic'.
    Detection is based on the presence of each archetype's signature evolution card.
    """
    ids = set(deck)
    if MEGA_ABOMASNOW_EX in ids and (SNOVER in ids or KYOGRE in ids):
        return "mega_abomasnow"
    if DRAGAPULT_EX in ids and (DREEPY in ids or DRAKLOAK in ids):
        return "dragapult"
    if IONO_BELLIBOLT_EX in ids and (IONO_VOLTORB in ids or IONO_TADBULB in ids):
        return "iono"
    if MEGA_LUCARIO_EX in ids and (RIOLU in ids or MAKUHITA in ids):
        return "mega_lucario"
    return "generic"


# Demo: test archetype detection on each hardcoded deck
for deck_name, demo_deck in [
    ("Mega Abomasnow ex", DECK_MEGA_ABOMASNOW),
    ("Dragapult ex", DECK_DRAGAPULT),
    ("Iono's (Bellibolt ex)", DECK_IONO),
    ("Mega Lucario ex", DECK_MEGA_LUCARIO),
]:
    print(f"\n=== {deck_name} ===")
    print(f"  Deck size: {len(demo_deck)}")
    print(f"  Unique card IDs: {sorted(set(demo_deck))}")
    print(f"  Detected archetype: {detect_archetype(demo_deck)}")
    print(f"  Deck composition:")
    for cid, count in sorted(Counter(demo_deck).items(), key=lambda x: -x[1]):
        name = CSV_BY_ID.get(cid, {}).get("Card Name", f"Unknown({cid})")
        print(f"    {cid:>5d} x {count:>2d}  -- {name}")

# %% [notebook cell 13]
def get_card(obs: Observation, area: AreaType, index: int, player_index: int):
    """Return the Card/Pokemon at (area, index, player_index) or None if out of range."""
    ps = obs.current.players[player_index]
    if area == AreaType.DECK:
        if obs.select.deck is None or index >= len(obs.select.deck):
            return None
        return obs.select.deck[index]
    if area == AreaType.HAND:
        if ps.hand is None or index >= len(ps.hand):
            return None
        return ps.hand[index]
    if area == AreaType.DISCARD:
        if index >= len(ps.discard):
            return None
        return ps.discard[index]
    if area == AreaType.ACTIVE:
        if index >= len(ps.active):
            return None
        return ps.active[index]
    if area == AreaType.BENCH:
        if index >= len(ps.bench):
            return None
        return ps.bench[index]
    if area == AreaType.PRIZE:
        if index >= len(ps.prize):
            return None
        return ps.prize[index]
    if area == AreaType.STADIUM:
        if index >= len(obs.current.stadium):
            return None
        return obs.current.stadium[index]
    if area == AreaType.LOOKING:
        if obs.current.looking is None or index >= len(obs.current.looking):
            return None
        return obs.current.looking[index]
    return None


def prize_value(pokemon: Pokemon, card_table: dict) -> int:
    """How many Prize cards the opponent takes when this Pokemon is KO'd.

    Mega ex = 3, ex = 2, regular = 1. Legacy Energy (id 12) and Lillie's Pearl (id 1172,
    on a Lillie's Pokemon) can each reduce the cost by 1.
    """
    data = card_table.get(pokemon.id)
    if data is None:
        return 1
    count = 3 if data.megaEx else 2 if data.ex else 1
    for card in pokemon.energyCards:
        if card.id == 12:        # Legacy Energy
            count -= 1
    for card in pokemon.tools:
        if card.id == 1172 and "Lillie" in (data.name or ""):
            count -= 1
    return max(0, count)


def is_main_attacker(pokemon: Pokemon, archetype: str) -> bool:
    """Is this Pokemon one of our deck's primary attackers?"""
    pid = pokemon.id
    if archetype == "mega_abomasnow":
        return pid in (MEGA_ABOMASNOW_EX, KYOGRE)
    if archetype == "dragapult":
        return pid in (DRAGAPULT_EX,)
    if archetype == "iono":
        return pid in (IONO_VOLTORB, IONO_BELLIBOLT_EX)
    if archetype == "mega_lucario":
        return pid in (MEGA_LUCARIO_EX, HARIYAMA, SOLROCK)
    return False


def _state_features(obs: Observation, my_index: int, archetype: str) -> dict:
    """Pre-compute commonly-used features to keep scorer code clean."""
    state = obs.current
    my = state.players[my_index]
    op = state.players[1 - my_index]

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    discard_counts = defaultdict(int)
    for c in my.bench:
        if c is not None:
            field_counts[c.id] += 1
    for c in my.active:
        if c is not None:
            field_counts[c.id] += 1
    for c in my.hand:
        if c is not None:
            hand_counts[c.id] += 1
    for c in my.discard:
        if c is not None:
            discard_counts[c.id] += 1

    op_active = op.active[0] if op.active and op.active[0] is not None else None
    op_active_hp = op_active.hp if op_active is not None else 10000

    def can_attack_with(p):
        # Most attacks in the sample decks cost 1-3 energy. A Pokemon with >=2 energy
        # can almost always attack. This is a heuristic for scoring -- the engine
        # guarantees we never see an illegal ATTACK option.
        return len(p.energies) >= 2

    active_attacker = (my.active and my.active[0] is not None
                       and can_attack_with(my.active[0]))
    bench_attackers = [i for i, p in enumerate(my.bench)
                       if p is not None and can_attack_with(p)]

    stadium_id = state.stadium[0].id if state.stadium else 0

    return dict(
        state=state, my=my, op=op,
        field_counts=field_counts, hand_counts=hand_counts, discard_counts=discard_counts,
        op_active=op_active, op_active_hp=op_active_hp,
        my_prize=len(my.prize), op_prize=len(op.prize),
        active_attacker=active_attacker, bench_attackers=bench_attackers,
        stadium_id=stadium_id,
        no_draw=(my.deckCount <= 6),  # avoid deck-thinning actions late
        card_table=card_table,
        archetype=archetype,
    )

print("Helpers defined")

# %% [notebook cell 15]
# [IPython cell magic] %%writefile main.py
"""
main.py -- Pokemon TCG AI Battle Challenge Agent
================================================

A robust, deck-aware rule-based agent for the cabt (Pokemon TCG) simulator.

Strategy summary
----------------
1. On the very first call (obs.select is None), we return a randomly selected
   60-card deck from one of four hardcoded sample decks (Mega Abomasnow ex,
   Dragapult ex, Iono's Bellibolt ex, or Mega Lucario ex).

2. On every subsequent call we convert the raw observation dict to the
   `Observation` dataclass (provided by cg.api), inspect the legal options,
   and score every option with a heuristic function. We then return the
   top `maxCount` indices (respecting `minCount`).

3. The heuristic is **deck-aware**: at first call we inspect the deck and
   detect which archetype we are playing. The scoring rules are then
   tailored to that archetype, while still being robust enough to
   handle a completely unknown deck.

4. Key principles encoded in the heuristic:
   * Evolve first (builds the board, often unlocks abilities/attacks).
   * Attach Energy to the Pokemon that will become the main attacker.
   * Play draw Supporters (Lillie's Determination, Carmine, etc.) when the
     hand is small or missing key combo pieces.
   * Use Item cards (Ultra Ball, Buddy-Buddy Poffin, Night Stretcher ...)
     only when their search effect is actually needed.
   * Pick the attack that maximizes prize-card gain (favor KOs).
   * Retreat only when the Active Pokemon cannot attack this turn AND a
     Benched Pokemon can.
   * When selecting cards to discard, prefer redundant duplicates and
     Basic Energy (in decks that benefit from discard, e.g. Mega Abomasnow).
   * Always respect minCount/maxCount; if a "skip" is allowed (minCount==0)
     and the best option has a strongly negative score, return [].

5. The agent is **defensive**: every selection is wrapped in try/except so
   that an unexpected observation never crashes the agent. On any error it
   falls back to a safe random legal selection -- guaranteeing we always
   return a valid move and never get the "Error" mark on the leaderboard.

The Kaggle submission is a .tar.gz bundle with this main.py at the top
level, alongside the cg/ library directory. No deck.csv is needed --
the four sample decks are hardcoded directly in this file.
"""

import os
import random
import sys
from collections import defaultdict

from cg.api import (
    AreaType,
    Card,
    CardType,
    EnergyType,
    LogType,
    Observation,
    OptionType,
    Pokemon,
    SelectContext,
    SelectType,
    SpecialConditionType,
    all_card_data,
    to_observation_class,
)


# --------------------------------------------------------------------------
# Card ID constants for the four sample decks
# --------------------------------------------------------------------------

# --- Mega Abomasnow ex deck
KYOGRE                    = 721
SNOVER                    = 722
MEGA_ABOMASNOW_EX         = 723
MAXIMUM_BELT              = 1158
MEGA_SIGNAL               = 1145
CYRANO                    = 1205
LILLIE_DETERMINATION      = 1227
WAITRESS                  = 1235
BASIC_WATER_ENERGY        = 3
ULTRA_BALL                = 1121
PRECIOUS_TROLLEY          = 1126
CARMINE                   = 1192
SURFING_BEACH             = 1262

# --- Dragapult ex deck
DREEPY                    = 119
DRAKLOAK                  = 120
DRAGAPULT_EX              = 121
FEZANDIPITI_EX            = 140
LATIAS_EX                 = 184
BUDEW                     = 235
MEOWTH_EX                 = 1071
RARE_CANDY                = 1079
UNFAIR_STAMP              = 1080
BUDDY_BUDDY_POFFIN        = 1086
NIGHT_STRETCHER           = 1097
CRUSHING_HAMMER           = 1120
POKE_PAD                  = 1152
LUCKY_HELMET              = 1156
BOSS_ORDERS               = 1182
CRISPIN                   = 1198
BROCK_SCOUTING            = 1210
TEAM_ROCKET_WATCHTOWER    = 1256
BASIC_FIRE_ENERGY         = 2
BASIC_PSYCHIC_ENERGY      = 5

# --- Iono's deck
IONO_VOLTORB              = 265
IONO_TADBULB              = 268
IONO_BELLIBOLT_EX         = 269
IONO_WATTREL              = 270
IONO_KILOWATTREL          = 271
MAX_ROD                   = 1110
ENERGY_RETRIEVAL          = 1118
CANARI                    = 1233
LEVINCIA                  = 1254
BASIC_LIGHTNING_ENERGY    = 4

# --- Mega Lucario ex deck
MAKUHITA                  = 673
HARIYAMA                  = 674
LUNATONE                  = 675
SOLROCK                   = 676
RIOLU                     = 677
MEGA_LUCARIO_EX           = 678
DUSK_BALL                 = 1102
SWITCH                    = 1123
PREMIUM_POWER_PRO         = 1141
FIGHTING_GONG             = 1142
HERO_CAPE                 = 1159
CARMINE_LUCARIO           = 1192   # same ID as CARMINE; alias for clarity
GRAVITY_MOUNTAIN          = 1252
BASIC_FIGHTING_ENERGY     = 6


# --------------------------------------------------------------------------
# Hardcoded 60-card deck lists (from the four sample deck CSVs).
# No deck.csv is needed at runtime -- the agent selects one at random
# on each match start.
# --------------------------------------------------------------------------

DECK_MEGA_ABOMASNOW = [
    721, 721,                     # Kyogre x2
    722, 722, 722, 722,           # Snover x4
    723, 723, 723, 723,           # Mega Abomasnow ex x4
    1121, 1121, 1121, 1121,       # Ultra Ball x4
    1126,                         # Precious Trolley x1
    1192, 1192, 1192, 1192,       # Carmine x4
    1227, 1227, 1227, 1227,       # Lillie's Determination x4
    1262, 1262, 1262,             # Surfing Beach x3
] + [3] * 34                     # Basic Water Energy x34

DECK_DRAGAPULT = [
    119, 119, 119, 119,           # Dreepy x4
    120, 120, 120, 120,           # Drakloak x4
    121, 121, 121,                # Dragapult ex x3
    140,                          # Fezandipiti ex x1
    184,                          # Latias ex x1
    235, 235,                     # Budew x2
    1071,                         # Meowth ex x1
    1079, 1079,                   # Rare Candy x2
    1080,                         # Unfair Stamp x1
    1086, 1086, 1086, 1086,       # Buddy-Buddy Poffin x4
    1097, 1097,                   # Night Stretcher x2
    1120, 1120, 1120, 1120,       # Crushing Hammer x4
    1121, 1121, 1121, 1121,       # Ultra Ball x4
    1152, 1152, 1152,             # Poké Pad x3
    1156,                         # Lucky Helmet x1
    1182, 1182, 1182,             # Boss's Orders x3
    1198, 1198, 1198, 1198,       # Crispin x4
    1210, 1210,                   # Brock's Scouting x2
    1227, 1227, 1227, 1227,       # Lillie's Determination x4
    1256, 1256,                   # Team Rocket's Watchtower x2
    2, 2, 2, 2,                   # Basic Fire Energy x4
    5, 5, 5, 5,                   # Basic Psychic Energy x4
]

DECK_IONO = [
    265, 265, 265,                # Iono's Voltorb x3
    268, 268, 268,                # Iono's Tadbulb x3
    269, 269, 269,                # Iono's Bellibolt ex x3
    270, 270, 270,                # Iono's Wattrel x3
    271, 271, 271,                # Iono's Kilowattrel x3
    1086, 1086, 1086,             # Buddy-Buddy Poffin x3
    1097, 1097,                   # Night Stretcher x2
    1110,                         # Max Rod x1
    1118,                         # Energy Retrieval x1
    1121, 1121, 1121,             # Ultra Ball x3
    1152, 1152,                   # Poké Pad x2
    1227, 1227, 1227, 1227,       # Lillie's Determination x4
    1233, 1233, 1233, 1233,       # Canari x4
    1254, 1254, 1254,             # Levincia x3
] + [4] * 22                     # Basic Lightning Energy x22

DECK_MEGA_LUCARIO = [
    673, 673,                     # Makuhita x2
    674, 674,                     # Hariyama x2
    675, 675,                     # Lunatone x2
    676, 676, 676,                # Solrock x3
    677, 677, 677,                # Riolu x3
    678, 678, 678, 678,           # Mega Lucario ex x4
    1102, 1102, 1102, 1102,       # Dusk Ball x4
    1123, 1123,                   # Switch x2
    1141, 1141, 1141, 1141,       # Premium Power Pro x4
    1142, 1142, 1142, 1142,       # Fighting Gong x4
    1152, 1152, 1152, 1152,       # Poké Pad x4
    1159,                         # Hero's Cape x1
    1182, 1182,                   # Boss's Orders x2
    1192, 1192, 1192, 1192,       # Carmine x4
    1227, 1227, 1227, 1227,       # Lillie's Determination x4
    1252, 1252,                   # Gravity Mountain x2
] + [6] * 13                     # Basic Fighting Energy x13

ALL_DECKS = [DECK_MEGA_ABOMASNOW, DECK_DRAGAPULT, DECK_IONO, DECK_MEGA_LUCARIO]


# --------------------------------------------------------------------------
# Random deck selection and archetype detection
# --------------------------------------------------------------------------

_DECK_CACHE: list[int] | None = None
_CARD_TABLE: dict | None = None
_ARCHETYPE: str | None = None


def get_deck() -> list[int]:
    global _DECK_CACHE
    if _DECK_CACHE is None:
        _DECK_CACHE = random.choice(ALL_DECKS)
    return _DECK_CACHE


def get_card_table() -> dict:
    global _CARD_TABLE
    if _CARD_TABLE is None:
        _CARD_TABLE = {c.cardId: c for c in all_card_data()}
    return _CARD_TABLE


def detect_archetype(deck: list[int]) -> str:
    """Detect which of the known sample decks the loaded deck matches.

    Returns one of:
        'mega_abomasnow', 'dragapult', 'iono', 'mega_lucario', or 'generic'
    Detection is based on the presence of the deck's signature Pokemon.
    """
    ids = set(deck)
    if MEGA_ABOMASNOW_EX in ids and (SNOVER in ids or KYOGRE in ids):
        return "mega_abomasnow"
    if DRAGAPULT_EX in ids and (DREEPY in ids or DRAKLOAK in ids):
        return "dragapult"
    if IONO_BELLIBOLT_EX in ids and (IONO_VOLTORB in ids or IONO_TADBULB in ids):
        return "iono"
    if MEGA_LUCARIO_EX in ids and (RIOLU in ids or MAKUHITA in ids):
        return "mega_lucario"
    return "generic"


def get_archetype() -> str:
    global _ARCHETYPE
    if _ARCHETYPE is None:
        _ARCHETYPE = detect_archetype(get_deck())
    return _ARCHETYPE


# --------------------------------------------------------------------------
# Helpers
# --------------------------------------------------------------------------

def get_card(obs: Observation, area: AreaType, index: int,
             player_index: int) -> Pokemon | Card | None:
    ps = obs.current.players[player_index]
    if area == AreaType.DECK:
        if obs.select.deck is None or index >= len(obs.select.deck):
            return None
        return obs.select.deck[index]
    if area == AreaType.HAND:
        if ps.hand is None or index >= len(ps.hand):
            return None
        return ps.hand[index]
    if area == AreaType.DISCARD:
        if index >= len(ps.discard):
            return None
        return ps.discard[index]
    if area == AreaType.ACTIVE:
        if index >= len(ps.active):
            return None
        return ps.active[index]
    if area == AreaType.BENCH:
        if index >= len(ps.bench):
            return None
        return ps.bench[index]
    if area == AreaType.PRIZE:
        if index >= len(ps.prize):
            return None
        return ps.prize[index]
    if area == AreaType.STADIUM:
        if index >= len(obs.current.stadium):
            return None
        return obs.current.stadium[index]
    if area == AreaType.LOOKING:
        if obs.current.looking is None or index >= len(obs.current.looking):
            return None
        return obs.current.looking[index]
    return None


def prize_value(pokemon: Pokemon, card_table: dict) -> int:
    data = card_table.get(pokemon.id)
    if data is None:
        return 1
    count = 3 if data.megaEx else 2 if data.ex else 1
    for card in pokemon.energyCards:
        if card.id == 12:
            count -= 1
    for card in pokemon.tools:
        if card.id == 1172 and "Lillie" in (data.name or ""):
            count -= 1
    return max(0, count)


def is_main_attacker(pokemon: Pokemon, archetype: str) -> bool:
    pid = pokemon.id
    if archetype == "mega_abomasnow":
        return pid in (MEGA_ABOMASNOW_EX, KYOGRE)
    if archetype == "dragapult":
        return pid in (DRAGAPULT_EX,)
    if archetype == "iono":
        return pid in (IONO_VOLTORB, IONO_BELLIBOLT_EX)
    if archetype == "mega_lucario":
        return pid in (MEGA_LUCARIO_EX, HARIYAMA, SOLROCK)
    return False


def attack_priority(attack_id: int, archetype: str,
                    my_state, op_state, card_table: dict) -> int:
    if archetype == "mega_abomasnow":
        if attack_id == 1046:
            op_active_hp = 0
            if op_state.active and op_state.active[0] is not None:
                op_active_hp = op_state.active[0].hp
            water_in_discard = sum(1 for c in my_state.discard if c.id == BASIC_WATER_ENERGY)
            return 1000 + (300 if op_active_hp > 150 else 0) + water_in_discard * 5
        if attack_id == 1042:
            water_in_discard = sum(1 for c in my_state.discard if c.id == BASIC_WATER_ENERGY)
            return 800 + water_in_discard * 20
        return 200 + attack_id
    if archetype == "dragapult":
        if attack_id == 154:
            return 1000
        return 200 + attack_id
    if archetype == "iono":
        return 500 + attack_id
    if archetype == "mega_lucario":
        if attack_id == 983:
            return 1000
        return 200 + attack_id
    return 200 + attack_id


# --------------------------------------------------------------------------
# Archetype-specific option scorers
# --------------------------------------------------------------------------

UNNECESSARY = -10_000_000


def _state_features(obs: Observation, my_index: int, archetype: str) -> dict:
    state = obs.current
    my = state.players[my_index]
    op = state.players[1 - my_index]

    field_counts = defaultdict(int)
    hand_counts = defaultdict(int)
    discard_counts = defaultdict(int)

    for c in my.bench:
        if c is not None:
            field_counts[c.id] += 1
    for c in my.active:
        if c is not None:
            field_counts[c.id] += 1
    for c in my.hand:
        if c is not None:
            hand_counts[c.id] += 1
    for c in my.discard:
        if c is not None:
            discard_counts[c.id] += 1

    op_active_hp = 10000
    op_active = op.active[0] if op.active and op.active[0] is not None else None
    if op_active is not None:
        op_active_hp = op_active.hp

    my_prize = len(my.prize)
    op_prize = len(op.prize)

    def can_attack_with(p: Pokemon) -> bool:
        return len(p.energies) >= 2

    active_attacker = (my.active and my.active[0] is not None
                       and can_attack_with(my.active[0]))
    bench_attackers = [i for i, p in enumerate(my.bench)
                       if p is not None and can_attack_with(p)]

    stadium_id = 0
    if state.stadium:
        stadium_id = state.stadium[0].id

    return dict(
        state=state, my=my, op=op,
        field_counts=field_counts, hand_counts=hand_counts, discard_counts=discard_counts,
        op_active=op_active, op_active_hp=op_active_hp,
        my_prize=my_prize, op_prize=op_prize,
        active_attacker=active_attacker, bench_attackers=bench_attackers,
        stadium_id=stadium_id,
        no_draw=(my.deckCount <= 6),
        card_table=get_card_table(),
        archetype=archetype,
    )


# --- Mega Abomasnow ex ----------------------------------------------------

def score_play_mega_abomasnow(o, obs, f, card_table):
    card = get_card(obs, AreaType.HAND, o.index, f["state"].yourIndex)
    if card is None:
        return 0
    cid = card.id
    score = 5000

    if cid == MEGA_SIGNAL:
        if f["field_counts"][SNOVER] >= 1 and f["hand_counts"][MEGA_ABOMASNOW_EX] == 0:
            score += 8000
        elif f["field_counts"][SNOVER] >= 1:
            score += 3000
        else:
            score = -1
    elif cid == MAXIMUM_BELT:
        if f["field_counts"][MEGA_ABOMASNOW_EX] >= 1:
            score += 6000
        else:
            score = -1
    elif cid == CYRANO:
        if not f["state"].supporterPlayed:
            need_pokemon = (f["field_counts"][SNOVER] == 0
                            or f["field_counts"][MEGA_ABOMASNOW_EX] == 0
                            or f["field_counts"][KYOGRE] == 0)
            if need_pokemon:
                score += 7000
            else:
                score = -1
        else:
            score = -1
    elif cid == LILLIE_DETERMINATION:
        if not f["state"].supporterPlayed:
            if f["no_draw"]:
                score = -1
            elif f["my"].handCount <= 4:
                score += 6500
            else:
                score += 2000
        else:
            score = -1
    elif cid == WAITRESS:
        if not f["state"].supporterPlayed:
            active = f["my"].active[0] if f["my"].active else None
            if active is not None and active.hp < active.maxHp - 50:
                score += 6000
            elif f["my"].handCount <= 3:
                score += 4000
            else:
                score = -1
        else:
            score = -1
    elif cid == ULTRA_BALL:
        if (f["field_counts"][SNOVER] == 0
            or f["field_counts"][MEGA_ABOMASNOW_EX] + f["hand_counts"][MEGA_ABOMASNOW_EX] == 0
            or f["field_counts"][KYOGRE] == 0):
            score += 5500
        else:
            score = -1
    elif cid == PRECIOUS_TROLLEY:
        if f["field_counts"][SNOVER] >= 1 and f["hand_counts"][MEGA_ABOMASNOW_EX] == 0:
            score += 5500
        else:
            score = -1
    elif cid == CARMINE:
        if not f["state"].supporterPlayed and f["my"].handCount <= 2 and not f["no_draw"]:
            score += 3000
        else:
            score = -1
    elif cid == SURFING_BEACH:
        if f["stadium_id"] != SURFING_BEACH:
            score += 4000
        else:
            score = -1
    elif card_table[cid].cardType == CardType.BASIC_ENERGY:
        score = -1
    return score


def score_attach_mega_abomasnow(o, obs, f):
    pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, f["state"].yourIndex)
    if pokemon is None or not isinstance(pokemon, Pokemon):
        return 0
    cid = pokemon.id
    energy_count = len(pokemon.energies)
    is_active = (o.inPlayArea == AreaType.ACTIVE)
    score = 5000
    card_being_attached = get_card(obs, o.area, o.index, f["state"].yourIndex)
    if card_being_attached is not None and get_card_table()[card_being_attached.id].cardType == CardType.TOOL:
        if cid == MEGA_ABOMASNOW_EX:
            score += 8000
        elif cid == KYOGRE:
            score += 3000
        else:
            score = -1
        return score
    if cid == SNOVER:
        if energy_count == 0:
            score += 3000
        elif energy_count == 1:
            score += 1500
        else:
            score -= 2000
    elif cid == MEGA_ABOMASNOW_EX:
        if energy_count < 2:
            score += 5000 + (1000 if energy_count == 0 else 0)
            if is_active:
                score += 1000
        else:
            score -= 3000
    elif cid == KYOGRE:
        if energy_count == 0:
            score += 2000
        elif energy_count == 1:
            score += 500
        else:
            score -= 2000
    else:
        score += 100
    if not is_active and energy_count >= 2:
        score -= 3000
    return score


def score_attack_mega_abomasnow(o, obs, f):
    score = 1000
    active = f["my"].active[0] if f["my"].active else None
    if active is None:
        return 1000
    if o.attackId == 1046:
        score += 5000
        if f["op_active_hp"] <= 200:
            score += 3000
        if f["my"].deckCount <= 12:
            score -= 4000
    elif o.attackId == 1042:
        water_in_discard = f["discard_counts"][BASIC_WATER_ENERGY]
        est_damage = 90 + water_in_discard * 20
        if f["op_active_hp"] <= est_damage:
            score += 4000
        else:
            score += 1500 + water_in_discard * 30
    else:
        score += 200
    return score


# --- Dragapult ex ---------------------------------------------------------

def score_play_dragapult(o, obs, f, card_table):
    card = get_card(obs, AreaType.HAND, o.index, f["state"].yourIndex)
    if card is None:
        return 0
    cid = card.id
    score = 5000
    if cid == DREEPY:
        if f["field_counts"][DREEPY] + f["field_counts"][DRAKLOAK] + f["field_counts"][DRAGAPULT_EX] >= 4:
            score = -1
        else:
            score += 8000
    elif cid == BUDEW:
        if f["field_counts"][BUDEW] == 0 and f["state"].turn <= 2:
            score += 7000
        else:
            score = -1
    elif cid == FEZANDIPITI_EX:
        if f["op_prize"] < f["my_prize"]:
            score += 6000
        else:
            score = -1
    elif cid == LATIAS_EX:
        active = f["my"].active[0] if f["my"].active else None
        if active is not None and active.id not in (DRAKLOAK, DRAGAPULT_EX):
            if f["field_counts"][DRAKLOAK] + f["field_counts"][DRAGAPULT_EX] == 0:
                score += 6000
            else:
                score += 2000
        else:
            score = -1
    elif cid == MEOWTH_EX:
        if f["state"].supporterPlayed or f["stadium_id"] == TEAM_ROCKET_WATCHTOWER:
            score = -1
        else:
            score += 4000
    elif cid == RARE_CANDY:
        if f["field_counts"][DREEPY] >= 1 and f["hand_counts"][DRAGAPULT_EX] >= 1:
            score += 9000
        else:
            score = -1
    elif cid == UNFAIR_STAMP:
        if not f["state"].supporterPlayed and f["my_prize"] > f["op_prize"]:
            score += 5000
        else:
            score = -1
    elif cid == BUDDY_BUDDY_POFFIN:
        if not f["no_draw"]:
            score += 7000
        else:
            score = -1
    elif cid == NIGHT_STRETCHER:
        if any(f["discard_counts"][i] >= 1 for i in (DREEPY, DRAKLOAK, DRAGAPULT_EX, BASIC_FIRE_ENERGY, BASIC_PSYCHIC_ENERGY)):
            score += 5000
        else:
            score = -1
    elif cid == CRUSHING_HAMMER:
        score += 3000
    elif cid == ULTRA_BALL:
        if not f["no_draw"]:
            score += 5500
        else:
            score = -1
    elif cid == POKE_PAD:
        if not f["no_draw"]:
            score += 4500
        else:
            score = -1
    elif cid == LUCKY_HELMET:
        if f["field_counts"][DRAGAPULT_EX] >= 1:
            score += 3500
        else:
            score = -1
    elif cid == BOSS_ORDERS:
        if not f["state"].supporterPlayed:
            score += 6000
        else:
            score = -1
    elif cid == CRISPIN:
        if not f["state"].supporterPlayed:
            score += 5500
        else:
            score = -1
    elif cid == BROCK_SCOUTING:
        if not f["state"].supporterPlayed:
            score += 4500
        else:
            score = -1
    elif cid == LILLIE_DETERMINATION:
        if not f["state"].supporterPlayed and not f["no_draw"]:
            score += 6500
        else:
            score = -1
    elif cid == TEAM_ROCKET_WATCHTOWER:
        if f["stadium_id"] != TEAM_ROCKET_WATCHTOWER and f["stadium_id"] != 0:
            score += 4000
        elif f["stadium_id"] == 0:
            score += 2000
        else:
            score = -1
    elif card_table[cid].cardType == CardType.BASIC_ENERGY:
        score = -1
    return score


def score_attach_dragapult(o, obs, f):
    pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, f["state"].yourIndex)
    if pokemon is None or not isinstance(pokemon, Pokemon):
        return 0
    cid = pokemon.id
    energy_count = len(pokemon.energies)
    is_active = (o.inPlayArea == AreaType.ACTIVE)
    score = 5000
    card_being_attached = get_card(obs, o.area, o.index, f["state"].yourIndex)
    if card_being_attached is not None and get_card_table()[card_being_attached.id].cardType == CardType.TOOL:
        if cid == DRAGAPULT_EX:
            score += 6000
        elif cid == MEOWTH_EX:
            score += 3000
        else:
            score = -1
        return score
    if cid == DRAGAPULT_EX:
        if energy_count < 2:
            score += 6000 + (1000 if is_active else 0)
        else:
            score -= 2000
    elif cid == DREEPY:
        if energy_count == 0:
            score += 1500
        else:
            score -= 1000
    elif cid == DRAKLOAK:
        if energy_count < 2:
            score += 3000
        else:
            score -= 1000
    elif cid == MEOWTH_EX:
        if energy_count == 0:
            score += 2000
        else:
            score -= 1000
    elif cid == LATIAS_EX:
        if energy_count == 0:
            score += 1500
        else:
            score -= 1000
    elif cid == BUDEW:
        score = -1
    else:
        score += 200
    return score


def score_attack_dragapult(o, obs, f):
    score = 1000
    if o.attackId == 154:
        score += 5000
        if f["op_active_hp"] <= 200:
            score += 3000
    else:
        score += 200
    return score


# --- Iono's deck ----------------------------------------------------------

def score_play_iono(o, obs, f, card_table):
    card = get_card(obs, AreaType.HAND, o.index, f["state"].yourIndex)
    if card is None:
        return 0
    cid = card.id
    score = 5000
    if cid == IONO_VOLTORB:
        if f["field_counts"][IONO_VOLTORB] >= 2:
            score = -1
        else:
            score += 7000
    elif cid == IONO_TADBULB:
        if f["field_counts"][IONO_TADBULB] + f["field_counts"][IONO_BELLIBOLT_EX] >= 2:
            score = -1
        else:
            score += 5000
    elif cid == IONO_WATTREL:
        if f["field_counts"][IONO_WATTREL] + f["field_counts"][IONO_KILOWATTREL] >= 2:
            score = -1
        else:
            score += 5000
    elif cid == IONO_BELLIBOLT_EX:
        if f["field_counts"][IONO_TADBULB] == 0:
            score = -1
        else:
            score += 6000
    elif cid == IONO_KILOWATTREL:
        if f["field_counts"][IONO_WATTREL] == 0:
            score = -1
        else:
            score += 6000
    elif cid == BUDDY_BUDDY_POFFIN:
        if not f["no_draw"]:
            score += 8000
        else:
            score = -1
    elif cid == NIGHT_STRETCHER:
        if any(f["discard_counts"][i] >= 1 for i in (IONO_VOLTORB, IONO_BELLIBOLT_EX, IONO_KILOWATTREL, BASIC_LIGHTNING_ENERGY)):
            score += 5000
        else:
            score = -1
    elif cid == MAX_ROD:
        if f["state"].turn >= 3 and f["discard_counts"][BASIC_LIGHTNING_ENERGY] >= 2:
            score += 5500
        else:
            score = -1
    elif cid == ENERGY_RETRIEVAL:
        score += 4500
    elif cid == ULTRA_BALL:
        if not f["no_draw"] and f["my"].handCount >= 3:
            score += 5000
        else:
            score = -1
    elif cid == POKE_PAD:
        if not f["no_draw"]:
            score += 4000
        else:
            score = -1
    elif cid == LILLIE_DETERMINATION:
        if not f["state"].supporterPlayed and not f["no_draw"]:
            score += 6500
        else:
            score = -1
    elif cid == CANARI:
        if not f["state"].supporterPlayed:
            if (f["field_counts"][IONO_VOLTORB] == 0
                or f["field_counts"][IONO_BELLIBOLT_EX] == 0
                or f["field_counts"][IONO_KILOWATTREL] == 0):
                score += 7500
            else:
                score += 3000
        else:
            score = -1
    elif cid == LEVINCIA:
        if f["stadium_id"] != LEVINCIA:
            score += 5000
        else:
            score = -1
    elif card_table[cid].cardType == CardType.BASIC_ENERGY:
        score = -1
    return score


def score_attach_iono(o, obs, f):
    pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, f["state"].yourIndex)
    if pokemon is None or not isinstance(pokemon, Pokemon):
        return 0
    cid = pokemon.id
    energy_count = len(pokemon.energies)
    is_active = (o.inPlayArea == AreaType.ACTIVE)
    score = 5000
    card_being_attached = get_card(obs, o.area, o.index, f["state"].yourIndex)
    if card_being_attached is not None and get_card_table()[card_being_attached.id].cardType == CardType.TOOL:
        if cid in (IONO_VOLTORB, IONO_BELLIBOLT_EX):
            score += 4000
        else:
            score = -1
        return score
    if cid == IONO_VOLTORB:
        if energy_count < 4:
            score += 6000 + energy_count * 500
            if is_active:
                score += 1500
        else:
            score += 500
    elif cid == IONO_BELLIBOLT_EX:
        if energy_count < 4:
            score += 3500
        else:
            score -= 1000
    elif cid == IONO_KILOWATTREL:
        if energy_count == 0:
            score += 3000
        else:
            score -= 500
    elif cid == IONO_TADBULB or cid == IONO_WATTREL:
        if energy_count == 0:
            score += 1000
        else:
            score -= 500
    else:
        score += 200
    return score


def score_attack_iono(o, obs, f):
    score = 1000
    score += 3000 + o.attackId * 5
    return score


# --- Mega Lucario ex ------------------------------------------------------

def score_play_mega_lucario(o, obs, f, card_table):
    card = get_card(obs, AreaType.HAND, o.index, f["state"].yourIndex)
    if card is None:
        return 0
    cid = card.id
    score = 5000
    if cid == RIOLU:
        if f["field_counts"][RIOLU] + f["field_counts"][MEGA_LUCARIO_EX] >= 2:
            score = -1
        else:
            score += 7000
    elif cid == MAKUHITA:
        if f["field_counts"][MAKUHITA] + f["field_counts"][HARIYAMA] >= 2:
            score = -1
        else:
            score += 5000
    elif cid == LUNATONE:
        if f["field_counts"][LUNATONE] >= 1:
            score = -1
        else:
            score += 6000
    elif cid == SOLROCK:
        if f["field_counts"][SOLROCK] >= 2:
            score = -1
        else:
            score += 6000
    elif cid == DUSK_BALL:
        if not f["no_draw"]:
            score += 5000
        else:
            score = -1
    elif cid == SWITCH:
        if f["active_attacker"] is False and f["bench_attackers"]:
            score += 4500
        else:
            score = -1
    elif cid == PREMIUM_POWER_PRO:
        if f["op_prize"] <= 4:
            score += 4500
        else:
            score = -1
    elif cid == FIGHTING_GONG:
        if f["discard_counts"][BASIC_FIGHTING_ENERGY] >= 1:
            score += 5000
        else:
            score = -1
    elif cid == POKE_PAD:
        if not f["no_draw"]:
            score += 4000
        else:
            score = -1
    elif cid == HERO_CAPE:
        if f["field_counts"][MEGA_LUCARIO_EX] >= 1:
            score += 4500
        else:
            score = -1
    elif cid == BOSS_ORDERS:
        if not f["state"].supporterPlayed:
            score += 5500
        else:
            score = -1
    elif cid == CARMINE:
        if not f["state"].supporterPlayed and f["my"].handCount <= 2 and not f["no_draw"]:
            score += 3000
        else:
            score = -1
    elif cid == LILLIE_DETERMINATION:
        if not f["state"].supporterPlayed and not f["no_draw"]:
            score += 6500
        else:
            score = -1
    elif cid == GRAVITY_MOUNTAIN:
        if f["stadium_id"] != GRAVITY_MOUNTAIN and f["stadium_id"] != 0:
            score += 4000
        elif f["stadium_id"] == 0:
            score += 2000
        else:
            score = -1
    elif card_table[cid].cardType == CardType.BASIC_ENERGY:
        score = -1
    return score


def score_attach_mega_lucario(o, obs, f):
    pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, f["state"].yourIndex)
    if pokemon is None or not isinstance(pokemon, Pokemon):
        return 0
    cid = pokemon.id
    energy_count = len(pokemon.energies)
    is_active = (o.inPlayArea == AreaType.ACTIVE)
    score = 5000
    card_being_attached = get_card(obs, o.area, o.index, f["state"].yourIndex)
    if card_being_attached is not None and get_card_table()[card_being_attached.id].cardType == CardType.TOOL:
        if cid == MEGA_LUCARIO_EX:
            score += 6000
        elif cid == RIOLU:
            score += 3000
        else:
            score = -1
        return score
    if cid == MEGA_LUCARIO_EX:
        if energy_count < 2:
            score += 6000 + (1000 if is_active else 0)
        else:
            score -= 2000
    elif cid == RIOLU:
        if energy_count == 0:
            score += 2000
        else:
            score -= 500
    elif cid == HARIYAMA:
        if energy_count < 3:
            score += 4000 + (500 if is_active else 0)
        else:
            score -= 2000
    elif cid == MAKUHITA:
        if energy_count == 0:
            score += 1500
        else:
            score -= 1000
    elif cid == SOLROCK:
        if energy_count == 0:
            score += 1500
        else:
            score -= 500
    elif cid == LUNATONE:
        if energy_count == 0:
            score += 1000
        else:
            score -= 500
    else:
        score += 200
    return score


def score_attack_mega_lucario(o, obs, f):
    score = 1000
    if o.attackId == 983:
        score += 5000
        if f["op_active_hp"] <= 270:
            score += 2000
    else:
        score += 200
    return score


# --- Generic fallback -----------------------------------------------------

def score_play_generic(o, obs, f, card_table):
    card = get_card(obs, AreaType.HAND, o.index, f["state"].yourIndex)
    if card is None:
        return 0
    cid = card.id
    data = card_table[cid]
    score = 3000
    if data.cardType == CardType.POKEMON:
        if len(f["my"].bench) >= 5:
            score = -1
        elif data.basic:
            score += 4000
        else:
            score = -1
    elif data.cardType == CardType.SUPPORTER:
        if f["state"].supporterPlayed:
            score = -1
        else:
            if f["my"].handCount <= 4:
                score += 4000
            else:
                score += 1500
    elif data.cardType == CardType.ITEM:
        if f["no_draw"]:
            score = -1
        else:
            score += 2500
    elif data.cardType == CardType.STADIUM:
        if f["stadium_id"] == cid:
            score = -1
        else:
            score += 3000
    elif data.cardType == CardType.TOOL:
        score += 2000
    elif data.cardType == CardType.BASIC_ENERGY:
        score = -1
    return score


def score_attach_generic(o, obs, f):
    pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, f["state"].yourIndex)
    if pokemon is None or not isinstance(pokemon, Pokemon):
        return 0
    energy_count = len(pokemon.energies)
    is_active = (o.inPlayArea == AreaType.ACTIVE)
    score = 4000
    card_being_attached = get_card(obs, o.area, o.index, f["state"].yourIndex)
    if card_being_attached is not None and get_card_table()[card_being_attached.id].cardType == CardType.TOOL:
        if is_active:
            score += 2000
        return score
    if is_active and energy_count < 2:
        score += 3000
    elif is_active:
        score += 1000
    else:
        if energy_count < 2:
            score += 1500
        else:
            score -= 2000
    return score


def score_attack_generic(o, obs, f):
    return 1500 + o.attackId


# --------------------------------------------------------------------------
# Main option scorer dispatch
# --------------------------------------------------------------------------

def score_option(o, obs, f) -> int:
    state = f["state"]
    select = obs.select
    context = select.context
    my_index = state.yourIndex
    archetype = f["archetype"]
    card_table = f["card_table"]

    if o.type == OptionType.NUMBER:
        return o.number if o.number is not None else 0
    if o.type == OptionType.YES:
        if context == SelectContext.IS_FIRST:
            return 0
        return 1
    if o.type == OptionType.NO:
        return -1
    if o.type == OptionType.END:
        return -5000

    if o.type == OptionType.CARD:
        card = get_card(obs, o.area, o.index, o.playerIndex)
        if card is None:
            return 0
        if context == SelectContext.SETUP_ACTIVE_POKEMON:
            data = card_table[card.id]
            if not data.basic:
                return -1
            score = 1000
            for h in f["my"].hand:
                if h is None:
                    continue
                hd = card_table[h.id]
                if hd.evolvesFrom == data.name:
                    score += 5000
                    break
            if archetype == "mega_abomasnow":
                if card.id == KYOGRE:
                    score += 5000
                elif card.id == SNOVER:
                    score -= 2000
            return score
        if context == SelectContext.SETUP_BENCH_POKEMON:
            data = card_table[card.id]
            if not data.basic:
                return -1
            score = 500
            for h in f["my"].hand:
                if h is None:
                    continue
                hd = card_table[h.id]
                if hd.evolvesFrom == data.name:
                    score += 2000
                    break
            return score
        if context in (SelectContext.SWITCH, SelectContext.TO_ACTIVE):
            if o.playerIndex != my_index:
                return 0
            energy_count = len(card.energies) if isinstance(card, Pokemon) else 0
            score = energy_count * 100
            if is_main_attacker(card, archetype):
                score += 5000
            if isinstance(card, Pokemon):
                score += card.hp
            return score
        if context in (SelectContext.TO_BENCH, SelectContext.TO_HAND, SelectContext.TO_FIELD):
            data = card_table[card.id]
            score = 1000
            if data.cardType == CardType.POKEMON and data.basic:
                for h in f["my"].hand:
                    if h is None:
                        continue
                    hd = card_table[h.id]
                    if hd.evolvesFrom == data.name:
                        score += 3000
                        break
            elif data.cardType == CardType.BASIC_ENERGY:
                score = 200
            return score
        if context in (SelectContext.DISCARD, SelectContext.DISCARD_ENERGY_CARD,
                       SelectContext.DISCARD_TOOL_CARD,
                       SelectContext.DISCARD_CARD_OR_ATTACHED_CARD,
                       SelectContext.DISCARD_ENERGY):
            score = -UNNECESSARY
            if o.area == AreaType.HAND and o.playerIndex == my_index:
                data = card_table[card.id]
                if f["hand_counts"][card.id] >= 2:
                    score += 5000
                if archetype == "mega_abomasnow" and card.id == BASIC_WATER_ENERGY:
                    score += 3000
                if is_main_attacker(card, archetype):
                    score -= 10000
                if data.cardType == CardType.BASIC_ENERGY:
                    score += 1000
                if data.cardType == CardType.SUPPORTER:
                    score -= 2000
            return score
        if context in (SelectContext.DAMAGE_COUNTER, SelectContext.DAMAGE_COUNTER_ANY,
                       SelectContext.DAMAGE):
            if o.playerIndex == my_index:
                return -1
            if isinstance(card, Pokemon):
                score = 10000 - card.hp * 10
                score += prize_value(card, card_table) * 2000
                return score
            return 0
        if context in (SelectContext.HEAL, SelectContext.REMOVE_DAMAGE_COUNTER,
                       SelectContext.REMOVE_DAMAGE_COUNTER_COUNT):
            if o.playerIndex != my_index:
                return -1
            if isinstance(card, Pokemon):
                damage_taken = card.maxHp - card.hp
                return damage_taken * 10
            return 0
        if context == SelectContext.ATTACH_FROM:
            return score_attach_for_archetype(o, obs, f, is_attach_option=False, card=card)
        return 100

    if o.type in (OptionType.TOOL_CARD, OptionType.ENERGY_CARD, OptionType.ENERGY):
        if o.playerIndex == my_index:
            return 50
        else:
            return 100

    if o.type == OptionType.PLAY:
        if archetype == "mega_abomasnow":
            return score_play_mega_abomasnow(o, obs, f, card_table)
        if archetype == "dragapult":
            return score_play_dragapult(o, obs, f, card_table)
        if archetype == "iono":
            return score_play_iono(o, obs, f, card_table)
        if archetype == "mega_lucario":
            return score_play_mega_lucario(o, obs, f, card_table)
        return score_play_generic(o, obs, f, card_table)

    if o.type == OptionType.ATTACH:
        return score_attach_for_archetype(o, obs, f, is_attach_option=True)

    if o.type == OptionType.EVOLVE:
        pokemon = get_card(obs, o.inPlayArea, o.inPlayIndex, my_index)
        if pokemon is None:
            return 8000
        score = 9000 + len(pokemon.energies) * 10
        if archetype == "mega_abomasnow" and pokemon.id == SNOVER:
            score += 5000
        if archetype == "dragapult" and pokemon.id in (DREEPY, DRAKLOAK):
            score += 5000
        return score

    if o.type == OptionType.ABILITY:
        card = get_card(obs, o.area, o.index, my_index)
        if card is None:
            return 5000
        if card.id == 1267:
            return 100
        return 6000

    if o.type == OptionType.RETREAT:
        active = f["my"].active[0] if f["my"].active else None
        if active is None:
            return -1
        if f["active_attacker"]:
            return -1
        if f["bench_attackers"]:
            return 4000
        return -1

    if o.type == OptionType.ATTACK:
        if archetype == "mega_abomasnow":
            return score_attack_mega_abomasnow(o, obs, f)
        if archetype == "dragapult":
            return score_attack_dragapult(o, obs, f)
        if archetype == "iono":
            return score_attack_iono(o, obs, f)
        if archetype == "mega_lucario":
            return score_attack_mega_lucario(o, obs, f)
        return score_attack_generic(o, obs, f)

    return 0


def score_attach_for_archetype(o, obs, f, is_attach_option: bool, card=None):
    archetype = f["archetype"]
    if archetype == "mega_abomasnow":
        return score_attach_mega_abomasnow(o, obs, f)
    if archetype == "dragapult":
        return score_attach_dragapult(o, obs, f)
    if archetype == "iono":
        return score_attach_iono(o, obs, f)
    if archetype == "mega_lucario":
        return score_attach_mega_lucario(o, obs, f)
    return score_attach_generic(o, obs, f)


# --------------------------------------------------------------------------
# Final selection
# --------------------------------------------------------------------------

def _safe_random_choice(select, rng=random):
    n = len(select.option)
    return rng.sample(list(range(n)), min(select.maxCount, n))


def select_action(obs: Observation) -> list[int]:
    select = obs.select
    if select is None or len(select.option) == 0:
        return []
    state = obs.current
    my_index = state.yourIndex
    archetype = get_archetype()

    try:
        f = _state_features(obs, my_index, archetype)
    except Exception:
        return _safe_random_choice(select)

    scored = []
    for i, o in enumerate(select.option):
        try:
            s = score_option(o, obs, f)
        except Exception:
            s = 0
        scored.append((i, s))

    scored.sort(key=lambda x: x[1], reverse=True)

    chosen = []
    for i, s in scored:
        if len(chosen) >= select.maxCount:
            break
        if s < 0 and len(chosen) >= select.minCount:
            if s > UNNECESSARY // 2:
                continue
        chosen.append(i)

    if len(chosen) < select.minCount:
        for i, _ in scored:
            if i not in chosen:
                chosen.append(i)
                if len(chosen) >= select.minCount:
                    break

    chosen = chosen[: select.maxCount]
    return chosen


# --------------------------------------------------------------------------
# Entry point
# --------------------------------------------------------------------------

def agent(obs_dict: dict) -> list[int]:
    """Kaggle entry point."""
    if obs_dict.get("select") is None:
        return get_deck()

    try:
        obs = to_observation_class(obs_dict)
        if obs.select is None:
            return get_deck()
        return select_action(obs)
    except Exception:
        try:
            select_dict = obs_dict.get("select") or {}
            options = select_dict.get("option") or []
            max_count = select_dict.get("maxCount", 1) or 1
            min_count = select_dict.get("minCount", 0) or 0
            n = len(options)
            if n == 0:
                return []
            import random as _r
            return _r.sample(list(range(n)), min(max_count, n))
        except Exception:
            return [0]

# %% [notebook cell 17]
# Load our agent from main.py
import importlib.util
spec = importlib.util.spec_from_file_location("my_main", "main.py")
my_main = importlib.util.module_from_spec(spec)
spec.loader.exec_module(my_main)
my_agent = my_main.agent


def random_agent(obs_dict):
    """Baseline: pick maxCount options uniformly at random."""
    sel = obs_dict["select"]
    n = len(sel["option"])
    return random.sample(list(range(n)), min(sel["maxCount"], n))


def run_battle(agent0, agent1, deck, max_turns=400):
    """Run one full game. Returns (winner_index_or_2_for_draw, turn_count, error_or_None)."""
    obs, sd = battle_start(deck, deck)
    if sd.errorPlayer >= 0:
        raise RuntimeError(f"Deck error: errorType={sd.errorType}")
    turn = 0
    while obs["current"]["result"] < 0 and turn < max_turns:
        yi = obs["current"]["yourIndex"]
        try:
            action = agent0(obs) if yi == 0 else agent1(obs)
        except Exception as e:
            return 1 - yi, turn, f"agent{yi}_crash: {e!r}"
        obs = battle_select(action)
        turn += 1
    battle_finish()
    return obs["current"]["result"], turn, None


# Get a random deck and detect its archetype
deck = my_main.get_deck()
print(f"Deck size: {len(deck)}, archetype: {my_main.detect_archetype(deck)}")

# Run 20 games vs random, alternating who goes first
N = 20
wins, losses, draws, errors = 0, 0, 0, 0
for i in range(N):
    try:
        if i % 2 == 0:
            r, turns, err = run_battle(my_agent, random_agent, deck)
            my_won = (r == 0)
        else:
            r, turns, err = run_battle(random_agent, my_agent, deck)
            my_won = (r == 1)
        if err:
            errors += 1
            print(f"  Game {i+1}: ERROR ({err})")
        elif r == 2:
            draws += 1
            print(f"  Game {i+1}: DRAW  ({turns} turns)")
        elif my_won:
            wins += 1
            print(f"  Game {i+1}: WIN   ({turns} turns)")
        else:
            losses += 1
            print(f"  Game {i+1}: LOSS  ({turns} turns)")
    except Exception as e:
        errors += 1
        print(f"  Game {i+1}: outer error {e!r}")

print(f"\nFinal ({N} games): W={wins} L={losses} D={draws} E={errors}")
total_decided = wins + losses + draws + errors
if total_decided > 0:
    print(f"Win rate: {wins/total_decided*100:.1f}%")

# %% [notebook cell 19]
def make_deck(non_energy: list[int], energy_id: int, total: int = 60) -> list[int]:
    if len(non_energy) > total:
        return non_energy[:total]
    return non_energy + [energy_id] * (total - len(non_energy))


# Mega Abomasnow ex (notebook variant, 60 cards)
abomasnow_notebook = make_deck(
    [721,721, 722,722,722,722, 723,723,723,723,
     1121,1121,1121,1121, 1126,
     1192,1192,1192,1192, 1227,1227,1227,1227, 1262,1262,1262],
    3, 60)

# Dragapult ex (exact count = 60)
dragapult_deck = [
    119,119,119,119, 120,120,120,120, 121,121,121,
    140, 184, 235,235, 1071,
    1079,1079, 1080,
    1086,1086,1086,1086, 1097,1097,
    1120,1120,1120,1120, 1121,1121,1121,1121, 1152,1152,1152, 1156,
    1182,1182,1182, 1198,1198,1198,1198, 1210,1210,
    1227,1227,1227,1227, 1256,1256,
    2,2,2,2, 5,5,5,5
]

# Iono's deck (60 cards)
iono_deck = make_deck(
    [265,265,265, 268,268,268, 269,269,269,
     270,270,270, 271,271,271,
     1086,1086,1086, 1097,1097, 1110, 1118,
     1121,1121,1121, 1152,1152,
     1227,1227,1227,1227, 1233,1233,1233,1233, 1254,1254,1254],
    4, 60)

# Mega Lucario ex deck (60 cards)
lucario_deck = make_deck(
    [673,673, 674,674, 675,675, 676,676,676, 677,677,677, 678,678,678,678,
     1102,1102,1102,1102, 1123,1123,
     1141,1141,1141,1141, 1142,1142,1142,1142,
     1152,1152,1152,1152, 1159,
     1182,1182, 1192,1192,1192,1192,
     1227,1227,1227,1227, 1252,1252],
    6, 60)

test_decks = {
    "mega_abomasnow (sample_submission)": abomasnow_notebook,
    "mega_abomasnow (notebook variant)":  abomasnow_notebook,
    "dragapult":                          dragapult_deck,
    "iono":                               iono_deck,
    "mega_lucario":                       lucario_deck,
}

for name, d in test_decks.items():
    assert len(d) == 60, f"{name} has {len(d)} cards"
print("All test decks have 60 cards\n")

print("=== 4 games vs random per deck ===")
for name, d in test_decks.items():
    arch = my_main.detect_archetype(d)
    print(f"\n--- {name} (archetype={arch}) ---")
    w, l, dr, e = 0, 0, 0, 0
    for i in range(4):
        try:
            if i % 2 == 0:
                r, t, err = run_battle(my_agent, random_agent, d)
                my_won = (r == 0)
            else:
                r, t, err = run_battle(random_agent, my_agent, d)
                my_won = (r == 1)
            if err:
                e += 1; print(f"  Game {i+1}: ERROR ({err})")
            elif r == 2:
                dr += 1; print(f"  Game {i+1}: DRAW  ({t} turns)")
            elif my_won:
                w += 1;  print(f"  Game {i+1}: WIN   ({t} turns)")
            else:
                l += 1;  print(f"  Game {i+1}: LOSS  ({t} turns)")
        except Exception as ex:
            e += 1; print(f"  Game {i+1}: outer error {ex!r}")
    print(f"  -> W/L/D/E: {w}/{l}/{dr}/{e}")

# %% [notebook cell 21]
# Run one game and dump the visualization JSON
obs_log = [""]
action_log = [None]
deck = my_main.get_deck()
obs, _ = battle_start(deck, deck)
while True:
    if obs["current"]["result"] >= 0:
        break
    yi = obs["current"]["yourIndex"]
    action = my_agent(obs) if yi == 0 else random_agent(obs)
    obs_log.append(obs)
    action_log.append(action)
    obs = battle_select(action)

vis = json.loads(visualize_data())
for i in range(len(vis)):
    vis[i]["obs"] = obs_log[i] if i < len(obs_log) else None
    vis[i]["action"] = [action_log[i], action_log[i]] if i < len(action_log) else None
with open("vis.json", "w") as f:
    json.dump(vis, f)
battle_finish()
print(f"Wrote vis.json -- open it with the PTCG visualizer HTML to replay the game.")
print(f"Final result: {obs['current']['result']} (0=P0 wins, 1=P1 wins, 2=draw)")

# %% [notebook cell 23]
# Build the submission bundle.
# We use the cg/ directory we located at the top of the notebook (CG_DIR),
# the main.py we wrote in Section 7. No deck.csv is needed -- the four
# sample decks are hardcoded directly in main.py.

print(f"main.py exists: {os.path.exists('main.py')} ({os.path.getsize('main.py')} bytes)")
print(f"cg/ exists: {os.path.isdir('cg')}")
if not os.path.isdir("cg"):
    shutil.copytree(CG_DIR, "cg")
    print(f"  Copied cg/ from {CG_DIR}")
print(f"cg/ contents: {os.listdir('cg')}")

# Create the .tar.gz bundle (no deck.csv)
bundle_path = "submission.tar.gz"
with tarfile.open(bundle_path, "w:gz") as tar:
    tar.add("main.py", arcname="main.py")
    tar.add("cg", arcname="cg", recursive=True)

print(f"\nWrote {bundle_path} ({os.path.getsize(bundle_path)} bytes)")

# Verify the bundle contents
print("\nBundle contents:")
with tarfile.open(bundle_path, "r:gz") as tar:
    for m in tar.getmembers():
        print(f"  {m.name:<60s} ({m.size} bytes)")
