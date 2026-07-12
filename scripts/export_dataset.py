"""Export decision datasets from eval runs (Iteration 4).

Streams replays from one or more --trace-v2 runs through the manifest-driven
exporter (online==offline verification on every traced battle), assigns
grouped splits, and writes train/val/test shards plus a dataset manifest with
composition report and output hashes.

Usage:
    python scripts/export_dataset.py outputs/evals/run_a outputs/evals/run_b \
        --name decisions_v2 --out outputs/datasets \
        [--manifest v2_learned] [--splits research/configs/splits/v1.json] \
        [--no-verify]
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for path in (str(ROOT), str(ROOT / "src")):
    if path not in sys.path:
        sys.path.insert(0, path)

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.feature_schema import load_manifest

from research.datasets.export_decisions import (
    DecisionExporter,
    composition_report,
    write_dataset,
)
from research.datasets.splits import (
    SplitConfig,
    assign_splits,
    check_leakage,
    split_dataset_rows,
)
from research.stores.game_store import read_games


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--name", required=True)
    parser.add_argument("--out", type=Path, default=ROOT / "outputs" / "datasets")
    parser.add_argument("--manifest", default="v2_learned")
    parser.add_argument("--manifests-dir", type=Path, default=ROOT / "configs/features/manifests")
    parser.add_argument("--splits", type=Path, default=ROOT / "research/configs/splits/v1.json")
    parser.add_argument("--no-verify", dest="verify", action="store_false", default=True)
    args = parser.parse_args()

    cards = load_card_db(ROOT / "data" / "EN_Card_Data.csv")
    manifest, set_id = load_manifest(args.manifests_dir, args.manifest)
    exporter = DecisionExporter(cards, manifest)
    split_config = SplitConfig.from_file(args.splits)

    all_games: list[dict] = []
    all_rows: list[dict] = []
    stats_list = []
    seen_game_ids: set[str] = set()
    for run_dir in args.runs:
        # Unique label per run: recorded game_ids use only the dir basename,
        # which collides across nested layouts (e.g. two teachers' identically
        # named qualification configs).
        run_label = str(run_dir.resolve().relative_to(ROOT)).replace("/", "__")
        games = []
        for game in read_games(run_dir / "games.jsonl"):
            battle_part = str(game["game_id"]).rsplit(":", 1)[-1]
            game = dict(game)
            game["game_id"] = f"{run_label}:{battle_part}"
            if game["game_id"] in seen_game_ids:
                raise SystemExit(f"duplicate game_id across runs: {game['game_id']}")
            seen_game_ids.add(game["game_id"])
            games.append(game)
        all_games.extend(games)
        rows, stats = exporter.export_run(
            run_dir, verify_against_traces=args.verify, run_label=run_label
        )
        all_rows.extend(rows)
        stats_list.append((run_dir, stats))

    assignment = assign_splits(all_games, split_config)
    check_leakage(all_games, assignment, split_config)
    buckets = split_dataset_rows(all_rows, assignment)

    out_dir = args.out / args.name
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_hashes = {}
    for split, rows in buckets.items():
        shard_hashes[split] = {
            "rows": len(rows),
            "sha256": write_dataset(out_dir / f"{split}.jsonl.gz", iter(rows)),
        }

    grid = {}
    for game in all_games:
        split = assignment.by_game[str(game["game_id"])]
        if split != "train":
            cell = assignment.grid_cell(game)
            grid.setdefault(split, {}).setdefault(cell, 0)
            grid[split][cell] += 1

    merged_stats = stats_list[0][1]
    for _, stats in stats_list[1:]:
        merged_stats.rows += stats.rows
        merged_stats.games += stats.games
        merged_stats.skipped_unparseable += stats.skipped_unparseable
        merged_stats.verified_decisions += stats.verified_decisions
        merged_stats.composition.update(stats.composition)

    dataset_manifest = {
        "dataset_schema": 1,
        "name": args.name,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "feature_set_id": set_id,
        "feature_manifest": args.manifest,
        "split_config": json.loads(args.splits.read_text(encoding="utf-8")),
        "source_runs": [
            {"run_dir": str(run_dir), "games": stats.games, "rows": stats.rows}
            for run_dir, stats in stats_list
        ],
        "verified_decisions": merged_stats.verified_decisions,
        "shards": shard_hashes,
        "generalization_grid_games": grid,
        "composition": composition_report(merged_stats),
    }
    manifest_path = out_dir / "dataset_manifest.json"
    manifest_path.write_text(
        json.dumps(dataset_manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )

    print(f"dataset: {out_dir}")
    print(f"feature_set_id: {set_id}")
    print(f"rows: { {s: h['rows'] for s, h in shard_hashes.items()} }")
    print(f"verified decisions (online==offline): {merged_stats.verified_decisions}")
    print(f"generalization grid: {grid}")
    print(f"manifest: {manifest_path}")


if __name__ == "__main__":
    main()
