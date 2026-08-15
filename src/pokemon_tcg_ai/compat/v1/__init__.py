"""Frozen ``v1`` lexicographic agent.

Vendored unchanged from branch ``v1`` (merge-base ``11f4a14``).  The decision
logic lives in :mod:`.policy` (``LexicographicPriorityPredictor``), which branch
``v1`` froze under its ADR-0003; the blob is identical to the one on
``v0-architecture-reset`` at the same path, so this single implementation covers
both branches and no separate ``v0`` agent exists.

Module set is the exact import closure of the frozen predictor:

``actions`` → ``models`` → ``effects`` → ``card_db`` → ``special_energy`` →
``payability`` → ``state`` → ``features`` → ``features_registry`` → ``policy``,
plus ``policies/{base,encoding,selection,lexicographic}``.

``payability`` and ``special_energy`` are present only because ``features``
imports them.  The frozen predictor cannot read their outputs: branch ``v1``'s
``features`` module is purely additive over the ``v0`` version the predictor was
written against, and ``v0`` had neither module.  A defect in either therefore
cannot change a decision, and neither is used for live play.

The two ``__init__`` files in this package are the only files not copied
verbatim — branch ``v1``'s own ``policies/__init__`` pulls in its learned-model
stack, which is deliberately not vendored.
"""

from __future__ import annotations
