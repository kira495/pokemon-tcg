"""The seeded battle entry point must make a battle reproducible.

CABT's shipped entry point sets ``deviceRand = true``, which routes coin flips,
deck shuffles and random target ordering through ``std::random_device``. Two
runs of identical policies on identical decks therefore diverge, so no
experiment in this repo can be paired and every report has to record
``simulator_rng_controlled: false``.

``BattleStartSeeded`` is a project-owned addition (see
``simulator/patches/cabt_seeded_battle_start.patch``) that clears that flag and
seeds ``game.rng``. The engine's seeded branches already existed --
``ApiAgentStart`` leaves ``deviceRand`` false, so native search has always run
on them -- this only makes them reachable for a whole battle.

These tests talk to the native library directly rather than through
``kaggle_environments``, because the packaged ``sim.py`` binds only the
unseeded symbol.
"""

from __future__ import annotations

import ctypes
import json
from pathlib import Path

import pytest

from pokemon_tcg_ai.decks import load_deck

REPO = Path(__file__).resolve().parents[2]
DECK = REPO / "configs/decks/mega_lucario_ex.csv"
DECK_SIZE = 60


class _StartData(ctypes.Structure):
    _fields_ = [
        ("battlePtr", ctypes.c_void_p),
        ("errorPlayer", ctypes.c_int),
        ("errorType", ctypes.c_int),
    ]


class _SerialData(ctypes.Structure):
    _fields_ = [
        ("json", ctypes.c_char_p),
        ("data", ctypes.POINTER(ctypes.c_ubyte)),
        ("count", ctypes.c_int),
        ("selectPlayer", ctypes.c_int),
    ]


@pytest.fixture(scope="module")
def lib():
    # Reuse the handle the packaged sim module already opened. Importing
    # kaggle_environments eagerly loads the CABT env, which dlopens the library
    # and calls GameInitialize(); loading it again and re-initialising crashes
    # the interpreter.
    try:
        from kaggle_environments.envs.cabt.cg import sim as cabt_sim
    except Exception as exc:  # pragma: no cover - environment guard
        pytest.skip(f"CABT native library unavailable: {exc}")

    library = cabt_sim.lib
    library.GetBattleData.restype = _SerialData
    library.GetBattleData.argtypes = [ctypes.c_void_p]

    if not hasattr(library, "BattleStartSeeded"):
        pytest.skip(
            "installed libcg.so predates BattleStartSeeded; rebuild with "
            "scripts/development/build_simulator.sh"
        )
    library.BattleStartSeeded.restype = _StartData
    library.BattleStartSeeded.argtypes = [
        ctypes.POINTER(ctypes.c_int),
        ctypes.c_uint64,
    ]
    return library


@pytest.fixture(scope="module")
def deck_array():
    deck = load_deck(DECK)
    assert len(deck) == DECK_SIZE
    both = list(deck) + list(deck)
    return (ctypes.c_int * (DECK_SIZE * 2))(*both)


def _opening_state(library, cards, seed: int | None) -> str:
    """Start a battle and return its opening observation as JSON text.

    The opening state already reflects the deck shuffle and opening draw, so it
    is sufficient to detect whether randomness was controlled.
    """

    start = (
        library.BattleStart(cards)
        if seed is None
        else library.BattleStartSeeded(cards, ctypes.c_uint64(seed))
    )
    assert start.errorType == 0, f"battle failed to start: {start.errorType}"
    assert start.battlePtr, "battle pointer is null"
    try:
        serial = library.GetBattleData(start.battlePtr)
        assert serial.json, "battle produced no observation JSON"
        return serial.json.decode("utf-8")
    finally:
        library.BattleFinish(start.battlePtr)


def test_same_seed_reproduces_the_opening_state(lib, deck_array) -> None:
    first = _opening_state(lib, deck_array, 12345)
    second = _opening_state(lib, deck_array, 12345)
    assert first == second


def test_different_seeds_diverge(lib, deck_array) -> None:
    """Guards the opposite failure: a seed that is ignored, or a constant."""

    states = {_opening_state(lib, deck_array, seed) for seed in range(8)}
    assert len(states) > 1, "distinct seeds produced identical battles"


def test_high_and_low_halves_of_the_seed_both_matter(lib, deck_array) -> None:
    """Seeds differing only above bit 32 must not collide.

    ``config.seed`` is a uint32, so a naive narrowing would silently alias
    these two seeds together.
    """

    low_only = _opening_state(lib, deck_array, 0x00000000_0000ABCD)
    high_set = _opening_state(lib, deck_array, 0x12345678_0000ABCD)
    assert low_only != high_set


def test_seeded_opening_state_is_well_formed(lib, deck_array) -> None:
    payload = json.loads(_opening_state(lib, deck_array, 7))
    assert isinstance(payload, dict)
    assert payload, "opening observation is empty"


def test_unseeded_entry_point_still_works(lib, deck_array) -> None:
    """BattleStart must be untouched: it is the submission path."""

    state = _opening_state(lib, deck_array, None)
    assert state


def test_unseeded_entry_point_remains_uncontrolled(lib, deck_array) -> None:
    """The default path must stay irreproducible, or parity with the shipped
    competition engine has silently changed."""

    states = {_opening_state(lib, deck_array, None) for _ in range(12)}
    assert len(states) > 1, (
        "unseeded battles became reproducible; BattleStart no longer matches "
        "the shipped engine's behaviour"
    )
