#!/usr/bin/env bash
# Assemble the uploadable Crustle bundle from this directory.
#
# Only main.py, selftest.py, README.md and this script are tracked. The deck,
# the card database and the package copy are generated here and gitignored, so
# the bundle is always rebuilt from the tree rather than drifting from it.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT="$(cd "$HERE/../.." && pwd)"
DECK="${DECK:-$ROOT/notebook_splits/biohack44-beating-the-day-2-new/generated/deck.csv}"

cp "$DECK" "$HERE/deck.csv"
cp "$ROOT/data/EN_Card_Data.csv" "$HERE/EN_Card_Data.csv"

rm -rf "$HERE/pokemon_tcg_ai"
rsync -a --exclude='__pycache__' --exclude='*.pyc' \
  "$ROOT/src/pokemon_tcg_ai" "$HERE/"

# Fail loudly rather than shipping an illegal list.
PYTHONPATH="$ROOT/src" python "$ROOT/scripts/validation/validate_deck.py" \
  "$HERE/deck.csv" | tail -1

find "$HERE" -name '__pycache__' -type d -exec rm -rf {} + 2>/dev/null || true
rm -f "$HERE/../crustle-v1.tar.gz"
tar -czf "$HERE/../crustle-v1.tar.gz" -C "$HERE" \
  --exclude=selftest.py --exclude=README.md --exclude=build.sh .

echo "bundle: $(du -sh "$HERE" | cut -f1)  archive: $(du -h "$HERE/../crustle-v1.tar.gz" | cut -f1)"
