# Rv1922  Ai Battle Challenge

> Extracted from `rv1922__ai-battle-challenge.ipynb`. Notebook outputs and executable code are excluded.

_This notebook contains no Markdown narrative cells. The material below was recovered from code comments and docstrings._

## Recovered code annotations

### Code cell 3

Explicit, auditable decklist: card_id -> copy count

### Code cell 4

Re-read exactly the way main.py will read it, as a final end-to-end check

### Code cell 5

---------------------------------------------------------------------------
Load deck.csv (works both locally and inside /kaggle_simulations/agent/)
---------------------------------------------------------------------------

Load all card metadata from the API's helper function

Lookup table: cardId -> card data

---------------------------------------------------------------------------
Decklist (card IDs, quantities are informational / enforced by deck.csv)
---------------------------------------------------------------------------

Drednaw, Milotic ex, Sylveon, Crustle

Poltchageist, Empoleon ex, Skeledirge, Milotic ex, Misty's Magikarp, Antique Cover Fossil

Mist Energy, Rock Fighting Energy

Noctowl, Fan Rotom, Archaludon ex, Meowth ex

Small combinatorial search: which subset of bench targets can we hit
with the fixed 60-damage counter pool from Phantom Dive?

--- Mandatory: initial deck selection ---

--- Select in descending order of score, respecting min/maxCount ---

--- Strict guideline: never return an invalid action list ---

### Code cell 6

No third-party Python packages are required by the agent.

### Code cell 7

Build a genuine initial observation from the real engine instead of a
hand-fabricated dict, since Observation requires 'logs' and 'current'
in addition to 'select'.
