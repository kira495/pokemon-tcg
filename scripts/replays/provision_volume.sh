#!/usr/bin/env bash
# Provision the verified 1TB EXT4 replay volume for the current user.
set -euo pipefail

MOUNT="/mnt/HC_Volume_106620528"
ROOT="${MOUNT}/pokemon-replay-lake"
EXPECTED_SOURCE="/dev/sdb"
EXPECTED_UUID="66bcc3e8-cfe6-4256-bae3-f3a19ecb6ab1"

echo "Inspecting mount..."
findmnt -T "$MOUNT"
df -hT "$MOUNT"
lsblk -f "$EXPECTED_SOURCE"

OWNER="$(stat -c '%U' "$MOUNT")"
if [[ "$OWNER" != "$(id -un)" ]]; then
  echo "Changing ownership of $MOUNT to $(id -un) (requires sudo)..."
  sudo chown "$(id -un):$(id -gn)" "$MOUNT"
fi

mkdir -p "$ROOT"/{lake,store,shadow,manifests,tmp,reports}
PROBE="$ROOT/.write_probe"
echo ok >"$PROBE"
rm -f "$PROBE"

python3 - <<'PY'
import json
from pathlib import Path
import sys
sys.path.insert(0, "src")
from pokemon_tcg_ai.replays.lake_paths import require_volume_layout, inspect_volume
info = require_volume_layout(projected_peak_bytes=0, create=True)
print(json.dumps(info, indent=2, sort_keys=True))
assert info.get("is_expected_device") or info.get("mode") == "verified"
print("PROBE_OK")
PY
