"""Build and freeze a learned-feature schema manifest (Iteration 3 gate).

Reads the learned state/action lists and INTERACTION_SPECS_V1, classifies
every column (hard-fails on unclassified names), writes
``configs/features/manifests/<feature_set_id>.json`` plus the name->id index,
and prints the HEURISTIC ablation set and the generated formula table.

Usage: python scripts/build_feature_manifest.py [--name v2_learned]
"""

from __future__ import annotations

import argparse
import sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.feature_schema import (
    build_manifest,
    feature_set_id,
    heuristic_features,
    save_manifest,
)
from pokemon_tcg_ai.features_joint import (
    INTERACTION_SPECS_V1,
    INTERACTION_SPECS_V2,
    INTERACTION_SPECS_V3,
    pretty,
)
from pokemon_tcg_ai.features_registry import load_feature_names


MANIFESTS_DIR = ROOT / "configs" / "features" / "manifests"

SPECS_BY_VERSION = {
    "v1": INTERACTION_SPECS_V1,
    "v2": INTERACTION_SPECS_V2,
    "v3": INTERACTION_SPECS_V3,
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="v2_learned")
    parser.add_argument("--state", type=Path, default=ROOT / "configs/features/v2_learned_state.txt")
    parser.add_argument("--action", type=Path, default=ROOT / "configs/features/v2_learned_action.txt")
    parser.add_argument(
        "--interactions",
        choices=sorted(SPECS_BY_VERSION),
        default="v2",
        help="Interaction-spec generation (v1 reproduces the pre-R5 manifest).",
    )
    args = parser.parse_args()

    specs = SPECS_BY_VERSION[args.interactions]
    manifest = build_manifest(
        name=args.name,
        state_names=load_feature_names(args.state),
        action_names=load_feature_names(args.action),
        interaction_specs=specs,
    )
    set_id = feature_set_id(manifest)
    path = save_manifest(MANIFESTS_DIR, manifest)

    counts = Counter(
        entry["classification"]
        for section in ("state", "action", "interactions")
        for entry in manifest[section]
    )
    print(f"feature_set_id: {set_id}")
    print(f"manifest: {path}")
    print(f"columns: state={len(manifest['state'])} action={len(manifest['action'])} "
          f"interactions={len(manifest['interactions'])}")
    print(f"classification counts: {dict(sorted(counts.items()))}")
    print("\nHEURISTIC ablation set:")
    for name in heuristic_features(manifest):
        print(f"  {name}")
    print("\nInteraction formula table (generated from specs):")
    for spec in specs:
        print(f"  {spec.name} [{spec.classification}]")
        print(f"    = {pretty(spec.expr)}")
        if spec.limitations:
            print(f"    limitations: {spec.limitations}")


if __name__ == "__main__":
    main()
