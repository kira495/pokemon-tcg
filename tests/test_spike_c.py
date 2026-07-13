"""Spike C forward-model post-condition tests (ADR-0005)."""

from __future__ import annotations

import unittest

from research.spikes.spike_c_forward_model import (
    check_attach,
    check_evolve,
    check_retreat,
    iter_transitions,
    run,
)


def _obs(me: int, players: list[dict], turn: int = 1) -> dict:
    return {"current": {"yourIndex": me, "turn": turn, "players": players}}


def _pk(cid: int, serial: int, energies: int = 0, tools: int = 0) -> dict:
    return {
        "id": cid, "serial": serial,
        "energies": [{"id": 6}] * energies, "tools": [{"id": 1}] * tools,
    }


class AttachCheckTest(unittest.TestCase):
    def test_energy_attach_holds(self) -> None:
        before = _obs(0, [{"handCount": 5, "active": [_pk(678, 1, energies=0)], "bench": []}])
        after = _obs(0, [{"handCount": 4, "active": [_pk(678, 1, energies=1)], "bench": []}])
        opt = {"type": 8, "inPlayArea": 4, "inPlayIndex": 0}
        self.assertTrue(check_attach(before["current"] and before, after, opt, 0))

    def test_tool_attach_holds(self) -> None:
        before = _obs(0, [{"handCount": 5, "active": [_pk(678, 1, tools=0)], "bench": []}])
        after = _obs(0, [{"handCount": 4, "active": [_pk(678, 1, tools=1)], "bench": []}])
        opt = {"type": 8, "inPlayArea": 4, "inPlayIndex": 0}
        self.assertTrue(check_attach(before, after, opt, 0))

    def test_hand_not_decremented_violates(self) -> None:
        before = _obs(0, [{"handCount": 5, "active": [_pk(678, 1, energies=0)], "bench": []}])
        after = _obs(0, [{"handCount": 5, "active": [_pk(678, 1, energies=1)], "bench": []}])
        opt = {"type": 8, "inPlayArea": 4, "inPlayIndex": 0}
        self.assertFalse(check_attach(before, after, opt, 0))

    def test_both_energy_and_tool_grow_violates(self) -> None:
        # XOR: exactly one must grow; both growing is not a single attach.
        before = _obs(0, [{"handCount": 5, "active": [_pk(678, 1, 0, 0)], "bench": []}])
        after = _obs(0, [{"handCount": 4, "active": [_pk(678, 1, 1, 1)], "bench": []}])
        opt = {"type": 8, "inPlayArea": 4, "inPlayIndex": 0}
        self.assertFalse(check_attach(before, after, opt, 0))


class EvolveCheckTest(unittest.TestCase):
    def test_evolution_preserves_energies_changes_id(self) -> None:
        before = _obs(0, [{"handCount": 5, "active": [_pk(677, 1, energies=2)], "bench": []}])
        after = _obs(0, [{"handCount": 4, "active": [_pk(678, 1, energies=2)], "bench": []}])
        opt = {"type": 9, "inPlayArea": 4, "inPlayIndex": 0}
        self.assertTrue(check_evolve(before, after, opt, 0))

    def test_same_id_violates(self) -> None:
        before = _obs(0, [{"handCount": 5, "active": [_pk(677, 1, energies=2)], "bench": []}])
        after = _obs(0, [{"handCount": 4, "active": [_pk(677, 1, energies=2)], "bench": []}])
        opt = {"type": 9, "inPlayArea": 4, "inPlayIndex": 0}
        self.assertFalse(check_evolve(before, after, opt, 0))


class RetreatCheckTest(unittest.TestCase):
    def test_atomic_retreat_swaps_active(self) -> None:
        before = _obs(0, [{"handCount": 5, "active": [_pk(678, 1)], "bench": [_pk(676, 2)]}])
        after = _obs(0, [{"handCount": 5, "active": [_pk(676, 2)], "bench": [_pk(678, 1)]}])
        opt = {"type": 12}
        self.assertTrue(check_retreat(before, after, opt, 0))

    def test_unchanged_active_violates(self) -> None:
        before = _obs(0, [{"handCount": 5, "active": [_pk(678, 1)], "bench": [_pk(676, 2)]}])
        after = _obs(0, [{"handCount": 5, "active": [_pk(678, 1)], "bench": [_pk(676, 2)]}])
        opt = {"type": 12}
        self.assertFalse(check_retreat(before, after, opt, 0))


class TransitionExtractionTest(unittest.TestCase):
    def test_action_is_read_one_step_after_observation(self) -> None:
        # step i: me observes with a 2-option select; step i+1: me's action
        # responds, and me is still active (within-turn).
        select = {"context": 0, "option": [{"type": 8, "inPlayArea": 4, "inPlayIndex": 0},
                                            {"type": 14}]}
        replay = {
            "steps": [
                [{"status": "ACTIVE", "observation": _obs(0, [{"handCount": 5,
                    "active": [_pk(678, 1, 0)], "bench": []}]) | {"select": select},
                  "action": None}],
                [{"status": "ACTIVE", "action": [0], "observation": _obs(0, [{"handCount": 4,
                    "active": [_pk(678, 1, 1)], "bench": []}]) | {"select": select}}],
            ]
        }
        transitions = list(iter_transitions(replay))
        self.assertEqual(len(transitions), 1)
        _obs_i, opt, _next, me = transitions[0]
        self.assertEqual(opt["type"], 8)
        self.assertEqual(me, 0)

    def test_run_produces_verdict_structure(self) -> None:
        report = run([])
        self.assertEqual(report["verdict"], "NO-GO")
        self.assertEqual(report["transitions_total"], 0)


if __name__ == "__main__":
    unittest.main()
