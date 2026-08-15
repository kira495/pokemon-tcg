"""Frozen historical agents, vendored for comparison against native policies.

Everything under this package is imported code from another branch, kept
byte-identical so that recorded decision fixtures still replay exactly.  It is
not a place to fix bugs: a change here invalidates the parity evidence that
makes the comparison meaningful.

The boundary runs both ways and is pinned by
``tests/compat/test_import_boundary.py``: nothing under ``compat`` may import
from the live packages (``heuristics``, ``arena``, ``effects``, …), and nothing
outside the adapter may import ``compat``.
"""

from __future__ import annotations
