# Extracted from premaananda108__daily-meta-deck-win-rate-analysis.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
# [IPython cell magic] %%writefile /kaggle/working/match_report.py
#!/usr/bin/env python3
"""Script for creating Pokémon TCG match reports from official Kaggle replays.

This script parses Kaggle-format replay JSONs (either from a directory or directly
from a ZIP archive in-memory to bypass Kaggle disk space limits), generates 
cryptographic deck hashes, summarizes decks, and saves a consolidated report.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import shutil
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

SCRIPT_DIR = Path(__file__).resolve().parent
DEFAULT_CSV_PATH = SCRIPT_DIR / "EN_Card_Data.csv"

def load_card_db(csv_path: Path) -> dict[int, dict[str, Any]]:
    """Loads card metadata from EN_Card_Data.csv."""
    db: dict[int, dict[str, Any]] = {}
    if not csv_path.is_file():
        return db
    try:
        with csv_path.open("r", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                try:
                    cid = int(row["Card ID"])
                    db[cid] = {
                        "name": row.get("Card Name", "").strip(),
                        "hp": row.get("HP", "").strip(),
                        "stage": row.get("Stage (Pokémon)/Type (Energy and Trainer)", "").strip(),
                    }
                except (KeyError, ValueError):
                    continue
    except Exception as e:
        print(f"Warning: Failed to load card database: {e}", file=sys.stderr)
    return db


def calculate_deck_hash(deck_ids: list[int]) -> str:
    """Computes a stable 8-character MD5 hash of the sorted deck."""
    if not deck_ids:
        return "n/a"
    sorted_ids = sorted(deck_ids)
    ids_str = ",".join(str(cid) for cid in sorted_ids)
    return hashlib.md5(ids_str.encode("utf-8")).hexdigest()[:8]


def summarize_deck(deck_ids: list[int], card_db: dict[int, dict[str, Any]], name_cache: dict[int, str]) -> str:
    """Builds a brief description of the deck based on key Pokémon."""
    if not deck_ids:
        return "Empty"
    counts = Counter(deck_ids)
    candidates: list[tuple[int, str, int, int]] = []
    for cid, cnt in counts.items():
        name = name_cache.get(cid, f"#{cid}")
        info = card_db.get(cid, {})
        hp, stage = info.get("hp", ""), info.get("stage", "")
        if hp.isdigit() or (not card_db and not any(x in name.lower() for x in ["energy", "poffin", "hammer", "candy", "stretcher", "orders", "aid", "pad", "bangle", "cape", "ball", "stadium"])):
            hp_val = int(hp) if hp.isdigit() else 0
            score = (1000 if "ex" in name.lower() else 0) + (300 if "stage 2" in stage.lower() else 200 if "stage 1" in stage.lower() else 100) + hp_val + cnt * 5
            candidates.append((score, name, cid, cnt))
    if not candidates:
        return " / ".join(f"{name_cache.get(c, f'#{c}')} (#{c}) ({cnt})" for c, cnt in sorted(counts.items(), key=lambda x: -x[1])[:2])
    candidates.sort(key=lambda x: -x[0])
    return " / ".join(f"{name} (#{cid}) ({cnt})" for _, name, cid, cnt in candidates[:3])


def _find_initial_visualize(replay: dict[str, Any]) -> dict[str, Any] | None:
    """Finds the first step with a non-empty visualize field containing full decks."""
    for turn in replay.get("steps") or []:
        for player_step in (turn if isinstance(turn, list) else []):
            visualize = player_step.get("visualize") if isinstance(player_step, dict) else None
            if visualize and isinstance(visualize, list) and visualize[0].get("action"):
                return visualize[0]
    return None


def extract_winner_and_names(replay: dict[str, Any]) -> tuple[str, str, str, list[Any] | None]:
    """Extracts player names, the winner, and rewards from the replay."""
    info = replay.get("info") or {}
    team = info.get("TeamNames") or []
    agents = info.get("Agents") or [{}, {}]
    p0 = str(team[0]) if len(team) == 2 else str(agents[0].get("Name", "P0"))
    p1 = str(team[1]) if len(team) == 2 else str(agents[1].get("Name", "P1"))
    rewards = replay.get("rewards")
    result = "Unknown"
    if isinstance(rewards, list) and len(rewards) == 2:
        r0, r1 = rewards[0], rewards[1]
        result = "Unfinished/Error" if r0 is None or r1 is None else f"{p0} Wins" if r0 > r1 else f"{p1} Wins" if r1 > r0 else "Draw"
    else:
        steps = replay.get("steps") or []
        if steps and isinstance(steps[-1], list) and steps[-1]:
            res = (steps[-1][0].get("observation") or {}).get("current", {}).get("result", -1)
            result = f"{p0} Wins" if res == 0 else f"{p1} Wins" if res == 1 else "Draw" if res == 2 else "Unknown"
    return p0, p1, result, rewards


def find_default_paths() -> tuple[Path, Path, Path]:
    """Automatically finds optimal paths for Kaggle and local environments."""
    card_db = SCRIPT_DIR / "EN_Card_Data.csv"
    input_dir = Path("/kaggle/input")
    subdirs = [
        d for d in input_dir.iterdir() 
        if d.is_dir() and any(w in d.name.lower() for w in ("pokemon", "battle", "episodes"))
    ] if input_dir.is_dir() else []
    replays = subdirs[0] if subdirs else input_dir if input_dir.is_dir() else Path(".")
    csv_out = Path("/kaggle/working/match_report.csv") if Path("/kaggle/working").is_dir() else Path("match_report.csv")
    return card_db, replays, csv_out


def find_directory_by_date(base_dir: Path, date_str: str) -> Path:
    """Searches for a subdirectory whose name contains the specified date."""
    candidates = [p for p in base_dir.rglob("*") if p.is_dir() and date_str in p.name]
    if not candidates:
        raise ValueError(f"Date folder {date_str} not found in {base_dir}")
    return candidates[0]


def download_kaggle_dataset(date_str: str, target_dir: Path) -> Path:
    """Downloads the daily archive via Kaggle CLI without extracting (to save disk space)."""
    dataset_slug = f"kaggle/pokemon-tcg-ai-battle-episodes-{date_str}"
    print(f"Requesting Kaggle API: downloading dataset '{dataset_slug}' as compressed ZIP...")
    
    target_dir.mkdir(parents=True, exist_ok=True)
    # Download the dataset without unzipping to preserve disk space
    cmd = [
        "kaggle", "datasets", "download",
        "-d", dataset_slug,
        "-p", str(target_dir)
    ]
    try:
        subprocess.run(cmd, capture_output=True, text=True, check=True)
        zip_files = list(target_dir.glob("*.zip"))
        if not zip_files:
            raise FileNotFoundError("Downloaded ZIP file not found.")
        return zip_files[0]
    except subprocess.CalledProcessError as e:
        if target_dir.exists():
            shutil.rmtree(target_dir)
        raise RuntimeError(f"Kaggle API failed to download {dataset_slug}: {e.stderr}") from e


def resolve_replays_path(base_dir: Path, date_str: str) -> Path:
    """Resolves the replay directory or ZIP file path by checking local inputs, then Kaggle API."""
    working_dir = Path("/kaggle/working") / f"pokemon-tcg-ai-battle-episodes-{date_str}"
    if working_dir.is_dir():
        if any(working_dir.glob("*.json")):
            return working_dir
        zip_files = list(working_dir.glob("*.zip"))
        if zip_files:
            return zip_files[0]
    try:
        return find_directory_by_date(base_dir, date_str)
    except (FileNotFoundError, ValueError):
        if Path("/kaggle/working").is_dir():
            return download_kaggle_dataset(date_str, working_dir)
        raise FileNotFoundError(f"Folder with date {date_str} not found and Kaggle API is unavailable.")


def process_replay_data(replay: Any, f_name: str, card_db: dict[int, dict[str, Any]], report_data: list[dict[str, Any]]) -> None:
    """Processes a single Kaggle-format dict replay and appends it to report_data."""
    if not isinstance(replay, dict):
        return
        
    name_cache: dict[int, str] = {}
    deck0_ids, deck1_ids = [], []
    episode_id = str(replay.get("info", {}).get("EpisodeId") or Path(f_name).stem)
    p0, p1, result, rewards = extract_winner_and_names(replay)
    rewards_str = str(rewards) if rewards is not None else "N/A"
    
    vis = _find_initial_visualize(replay)
    if vis:
        action = vis.get("action") or []
        if len(action) == 2:
            deck0_ids, deck1_ids = action[0] or [], action[1] or []
        for p_state in (vis.get("current") or {}).get("players") or []:
            for card in p_state.get("deck") or []:
                if isinstance(card, dict) and "id" in card and "name" in card:
                    name_cache[card["id"]] = card["name"]
        
    report_data.append({
        "file": f_name, "episode_id": episode_id, "p0": p0, "p1": p1,
        "hash0": calculate_deck_hash(deck0_ids), "hash1": calculate_deck_hash(deck1_ids),
        "sum0": summarize_deck(deck0_ids, card_db, name_cache), "sum1": summarize_deck(deck1_ids, card_db, name_cache),
        "result": result, "rewards": rewards_str
    })


def generate_report(path: Path, csv_path: Path, csv_out: Path) -> None:
    """Parses replays (either from a directory on disk or directly from a ZIP stream) and saves report."""
    card_db = load_card_db(csv_path)
    report_data: list[dict[str, Any]] = []

    # Case A: Input path is a compressed ZIP file (processed directly in-memory)
    if path.is_file() and path.suffix == ".zip":
        try:
            with zipfile.ZipFile(path) as z:
                json_files = [name for name in z.namelist() if name.endswith(".json")]
                total_files = len(json_files)
                if not json_files:
                    print("Error: No JSON files found inside the ZIP archive.", file=sys.stderr)
                    sys.exit(1)
                    
                for idx, name in enumerate(json_files, 1):
                    if idx % 50 == 0 or idx == total_files:
                        print(f"\rProcessing ZIP replays: {idx}/{total_files}...", end="", flush=True)
                    try:
                        with z.open(name) as f_obj:
                            replay = json.load(f_obj)
                            process_replay_data(replay, Path(name).name, card_db, report_data)
                    except Exception:
                        continue
        except Exception as e:
            print(f"Error reading ZIP file: {e}", file=sys.stderr)
            sys.exit(1)

    # Case B: Input path is a standard local directory or file on disk
    else:
        files = [path] if path.is_file() else sorted(path.glob("*.json")) if path.is_dir() else []
        if not files:
            print(f"Error: Replay files not found in {path}", file=sys.stderr)
            sys.exit(1)
            
        total_files = len(files)
        for idx, f in enumerate(files, 1):
            if idx % 50 == 0 or idx == total_files:
                print(f"\rProcessing replays: {idx}/{total_files}...", end="", flush=True)
            try:
                with f.open("r", encoding="utf-8") as file_obj:
                    replay = json.load(file_obj)
                    process_replay_data(replay, f.name, card_db, report_data)
            except Exception:
                continue

    print()
    if not report_data:
        print("Error: No valid replay data could be extracted.", file=sys.stderr)
        return
        
    try:
        csv_out.parent.mkdir(parents=True, exist_ok=True)
        with csv_out.open("w", newline="", encoding="utf-8") as csv_file:
            writer = csv.writer(csv_file)
            writer.writerow(["File", "Episode ID", "Player 0 Name", "Player 0 Deck Hash", "Player 0 Deck Summary", "Player 1 Name", "Player 1 Deck Hash", "Player 1 Deck Summary", "Result", "Rewards"])
            for r in report_data:
                writer.writerow([r["file"], r["episode_id"], r["p0"], r["hash0"], r["sum0"], r["p1"], r["hash1"], r["sum1"], r["result"], r["rewards"]])
        print(f"Detailed report successfully saved to: {csv_out.resolve()}")
    except Exception as e:
        print(f"Error saving CSV: {e}", file=sys.stderr)


def main() -> None:
    card_db_default, replays_default, csv_out_default = find_default_paths()
    parser = argparse.ArgumentParser(description="Create reports from Pokémon TCG match replays.")
    parser.add_argument("path", type=Path, nargs="?", default=replays_default)
    parser.add_argument("--date", type=str, default=None)
    parser.add_argument("--csv", type=Path, default=csv_out_default)
    parser.add_argument("--card-db", type=Path, default=card_db_default)
    
    args = parser.parse_args()
    
    replays_path = args.path
    if args.date:
        replays_path = resolve_replays_path(replays_path, args.date)
        print(f"Selected path for analyzing date {args.date}: {replays_path.name}")
        
    generate_report(replays_path, args.card_db, args.csv)

    # Clean up dynamically downloaded ZIP files immediately to keep disk free
    if args.date and replays_path.suffix == ".zip" and "/kaggle/working" in str(replays_path):
        print("Cleaning up temporary downloaded ZIP file to free disk space...")
        try:
            shutil.rmtree(replays_path.parent)
        except Exception as e:
            print(f"Warning: Failed to auto-delete ZIP folder: {e}", file=sys.stderr)


if __name__ == "__main__":
    # Safe fallback if executed directly inside an interactive Jupyter notebook cell
    try:
        SCRIPT_DIR = Path(__file__).resolve().parent
    except NameError:
        SCRIPT_DIR = Path(".").resolve()
    DEFAULT_CSV_PATH = SCRIPT_DIR / "EN_Card_Data.csv"
    
    main()

# %% [notebook cell 4]
# [IPython command] !python /kaggle/working/match_report.py --date 2026-07-16

# %% [notebook cell 5]
import pandas as pd
import os

report_path = "/kaggle/working/match_report.csv"
pd.set_option('display.max_colwidth', None)
if os.path.exists(report_path):
    df_raw = pd.read_csv(report_path)
    p0_df = df_raw[["Player 0 Deck Hash", "Player 0 Deck Summary", "Player 0 Name", "Result"]].copy()
    p0_df.columns = ["Hash", "Summary", "Player", "Result"]
    p0_df["Win"] = p0_df.apply(lambda r: 1 if f"{r['Player']} Wins" in str(r["Result"]) else 0, axis=1)
    p1_df = df_raw[["Player 1 Deck Hash", "Player 1 Deck Summary", "Player 1 Name", "Result"]].copy()
    p1_df.columns = ["Hash", "Summary", "Player", "Result"]
    p1_df["Win"] = p1_df.apply(lambda r: 1 if f"{r['Player']} Wins" in str(r["Result"]) else 0, axis=1)
    df_all = pd.concat([p0_df, p1_df], ignore_index=True)
    df_all = df_all[df_all["Hash"].notna() & (df_all["Hash"] != "n/a")]
    summary = df_all.groupby(["Hash", "Summary"]).agg(
        Games=("Win", "count"),
        Wins=("Win", "sum"),
        Win_Rate=("Win", "mean"),
        Players=("Player", lambda x: ", ".join(sorted(set(x))))
    ).reset_index()
    summary = summary.sort_values(by=["Games", "Win_Rate"], ascending=[False, False])
    summary["Win Rate"] = summary["Win_Rate"].map(lambda x: f"{x:.1%}")
    summary = summary.drop(columns=["Win_Rate"])
    summary = summary[["Hash", "Summary", "Games", "Wins", "Win Rate", "Players"]]
    summary.columns = ["Deck Hash", "Key Pokémon Summary", "Games", "Wins", "Win Rate", "Players"]
    display(summary)
else:
    print("Report CSV file not found. Please run the analyzer script cell first.")

# %% [notebook cell 7]
import pandas as pd
import os

# Load and display the generated match report
report_path = "/kaggle/working/match_report.csv"
if os.path.exists(report_path):
    df = pd.read_csv(report_path)
    # Display the first 10 rows
    display(df.head(10))
else:
    print("No CSV report found. Run the analyzer cell first.")
