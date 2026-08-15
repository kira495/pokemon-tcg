"""Build all lake-derived reports without rereading raw replay ZIP archives.

Heavy tables are processed date-by-date with column projection so a full
corpus fits on a 32 GiB host. Trajectory labels and the per-date analysis
pass can use multiple processes via ``--workers``.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from math import log2
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(_REPO_ROOT), str(_REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)

from pokemon_tcg_ai.replays.deck_atlas import (
    build_deck_atlas,
    render_markdown as render_deck_markdown,
)
from pokemon_tcg_ai.replays.decision_atlas import DECISION_ATLAS_VERSION
from pokemon_tcg_ai.replays.lake_paths import (
    INVENTORY_ROOT,
    LAKE_ROOT,
    MANIFEST_ROOT,
    REPORT_ROOT,
    shard_path,
)
from pokemon_tcg_ai.replays.lake_read import list_dates, load_table, write_report
from pokemon_tcg_ai.replays.lake_write import atomic_write_parquet
from pokemon_tcg_ai.replays.learning_views import LEARNING_VIEWS_VERSION, build_learning_views
from pokemon_tcg_ai.replays.matchup_atlas import build_matchup_atlas
from pokemon_tcg_ai.replays.quality_report import (
    QUALITY_REPORT_VERSION,
    render_markdown as render_quality_markdown,
)
from pokemon_tcg_ai.replays.search_readiness import (
    SEARCH_READINESS_VERSION,
    render_markdown as render_search_markdown,
)
from pokemon_tcg_ai.replays.splits_build import (
    build_split_manifest,
    write_split_manifest,
)
from pokemon_tcg_ai.replays.tempo_funnel import (
    TEMPO_FUNNEL_VERSION,
    build_tempo_funnel,
    render_markdown as render_tempo_markdown,
)
from pokemon_tcg_ai.replays.trajectory_write import build_trajectory_labels

_DECISION_SLIM = [
    "decision_id",
    "episode_id",
    "date",
    "seat",
    "decision_seq",
    "turn",
    "select_type",
    "select_context",
    "chosen_semantic_option_ids",
    "forced_decision",
    "selection_valid",
    "chosen_in_range",
    "has_search_begin_input",
    "exact_state_fp",
    "coarse_state_fp",
]
_FINGERPRINT_SLIM = ["episode_id", "seat", "coarse_state_fp"]


def _configure_worker_threads() -> None:
    for name in (
        "OMP_NUM_THREADS",
        "OPENBLAS_NUM_THREADS",
        "MKL_NUM_THREADS",
        "NUMEXPR_NUM_THREADS",
        "VECLIB_MAXIMUM_THREADS",
    ):
        os.environ.setdefault(name, "1")


def _simple_markdown(title: str, report: dict, *, key: str) -> str:
    return (
        f"# {title}\n\n"
        f"Machine-readable report: `{key}.json`.\n\n"
        f"Rows: {len(report.get(key, report.get('groups', report.get('matchups', []))))}.\n"
    )


def _entropy(values: Counter[str]) -> float:
    total = sum(values.values())
    if not total:
        return 0.0
    return -sum(
        (count / total) * log2(count / total) for count in values.values() if count
    )


def _partials_dir(report_root: Path) -> Path:
    return report_root / "analysis_date_partials"


def _partial_path(report_root: Path, date: str) -> Path:
    return _partials_dir(report_root) / f"date={date}.json"


def _load_date_partial(report_root: Path, date: str) -> dict[str, Any] | None:
    path = _partial_path(report_root, date)
    if not path.exists():
        return None
    try:
        payload = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if payload.get("date") != date or payload.get("status") != "completed":
        return None
    return payload


def _save_date_partial(report_root: Path, partial: dict[str, Any]) -> Path:
    """Persist one date aggregate so crashes do not redo finished dates."""
    date = str(partial["date"])
    path = _partial_path(report_root, date)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = dict(partial)
    payload["status"] = "completed"
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(payload, sort_keys=True) + "\n", encoding="utf-8")
    tmp.replace(path)
    return path


def _analyze_one_date_job(args: tuple[str, str, str]) -> dict[str, Any]:
    root_s, report_root_s, date = args
    report_root = Path(report_root_s)
    existing = _load_date_partial(report_root, date)
    if existing is not None:
        print(f"analysis pass {date} skipped (checkpoint)", flush=True)
        return existing
    partial = _analyze_one_date(root_s, date)
    _save_date_partial(report_root, partial)
    print(f"analysis pass {date} checkpointed", flush=True)
    return partial


def _analyze_one_date(root_s: str, date: str) -> dict[str, Any]:
    """Process one date partition; return picklable partial aggregates."""
    _configure_worker_threads()
    root = Path(root_s)
    print(f"analysis pass {date}", flush=True)
    decisions = load_table("decisions", root=root, dates=[date], columns=_DECISION_SLIM)
    options = load_table("options", root=root, dates=[date], columns=["decision_id"])
    selections = load_table(
        "selections", root=root, dates=[date], columns=["decision_id"]
    )
    day_episodes = load_table("episodes", root=root, dates=[date])
    day_seats = load_table("seats", root=root, dates=[date])
    trajectories = load_table("trajectory_labels", root=root, dates=[date])

    result: dict[str, Any] = {
        "date": date,
        "decision_count": int(len(decisions)),
        "invalid_selection": 0,
        "out_of_range": 0,
        "orphan_options": 0,
        "orphan_selections": 0,
        "search_true": 0,
        "search_by_type": {},
        "search_type_total": {},
        "atlas_counts": {},
        "atlas_forced": {},
        "atlas_total": {},
        "tempo_seat_rows": [],
        "view_paths": [],
    }

    ids = set(decisions["decision_id"].astype(str)) if not decisions.empty else set()
    if not decisions.empty:
        result["invalid_selection"] = int(
            (~decisions["selection_valid"].fillna(False)).sum()
        )
        result["out_of_range"] = int((~decisions["chosen_in_range"].fillna(False)).sum())
        result["search_true"] = int(
            decisions["has_search_begin_input"].fillna(False).sum()
        )
        search_by_type: Counter[str] = Counter()
        search_type_total: Counter[str] = Counter()
        for select_type, group in decisions.groupby("select_type", dropna=False):
            key = str(select_type)
            search_type_total[key] += len(group)
            search_by_type[key] += int(
                group["has_search_begin_input"].fillna(False).sum()
            )
        result["search_by_type"] = dict(search_by_type)
        result["search_type_total"] = dict(search_type_total)

        frame = decisions.merge(
            day_seats[["episode_id", "seat", "exact_deck_fingerprint"]],
            on=["episode_id", "seat"],
            how="left",
        )
        def _semantic_key(value: Any) -> str:
            if isinstance(value, np.ndarray):
                value = value.tolist()
            if isinstance(value, np.generic):
                value = value.item()
            if isinstance(value, (list, tuple, dict)):
                return json.dumps(value, sort_keys=True, default=str)
            if value is None or (isinstance(value, float) and pd.isna(value)):
                return "null"
            return str(value)

        semantic = frame["chosen_semantic_option_ids"].map(_semantic_key)
        phase = frame["turn"].map(
            lambda turn: "setup" if pd.notna(turn) and turn <= 0 else "turn"
        )
        atlas_counts: dict[tuple, Counter[str]] = defaultdict(Counter)
        atlas_forced: Counter[tuple] = Counter()
        atlas_total: Counter[tuple] = Counter()
        for row, selection, phase_name in zip(
            frame.itertuples(index=False), semantic, phase, strict=False
        ):
            key = (
                row.select_type,
                row.select_context,
                phase_name,
                getattr(row, "exact_deck_fingerprint", None),
            )
            atlas_counts[key][selection] += 1
            atlas_total[key] += 1
            if bool(getattr(row, "forced_decision", False)):
                atlas_forced[key] += 1
        result["atlas_counts"] = {
            json.dumps([str(part) if part is not None else None for part in key], sort_keys=True): {
                str(name): int(count) for name, count in values.items()
            }
            for key, values in atlas_counts.items()
        }
        result["atlas_forced"] = {
            json.dumps([str(part) if part is not None else None for part in key], sort_keys=True): int(count)
            for key, count in atlas_forced.items()
        }
        result["atlas_total"] = {
            json.dumps([str(part) if part is not None else None for part in key], sort_keys=True): int(count)
            for key, count in atlas_total.items()
        }

        tempo = build_tempo_funnel(day_episodes, day_seats, decisions)
        # Ensure tempo rows are JSON/pickle friendly (no numpy scalars).
        result["tempo_seat_rows"] = json.loads(json.dumps(list(tempo.get("rows", [])), default=str))

        views = build_learning_views(decisions, day_episodes, trajectories)
        for name, view in views.items():
            if view.empty:
                continue
            path = shard_path(
                root,
                f"learning_{name}_view",
                date=str(date),
                source_sha256=f"learning-views-{LEARNING_VIEWS_VERSION}-{date}",
            )
            atomic_write_parquet(view, path)
            result["view_paths"].append(str(path))

    if not options.empty:
        result["orphan_options"] = int(
            (~options["decision_id"].astype(str).isin(ids)).sum()
        )
    if not selections.empty:
        result["orphan_selections"] = int(
            (~selections["decision_id"].astype(str).isin(ids)).sum()
        )
    return result


def _accumulate_analysis_partial(
    partial: dict[str, Any],
    *,
    decision_count: int,
    invalid_selection: int,
    out_of_range: int,
    orphan_options: int,
    orphan_selections: int,
    search_true: int,
    search_by_type: Counter[str],
    search_type_total: Counter[str],
    atlas_counts: dict[tuple, Counter[str]],
    atlas_forced: Counter[tuple],
    atlas_total: Counter[tuple],
    tempo_seat_rows: list[dict],
    view_paths: list[Path],
) -> tuple[int, int, int, int, int, int]:
    """Fold one date checkpoint into running aggregates (mutates counters/lists)."""
    decision_count += int(partial["decision_count"])
    invalid_selection += int(partial["invalid_selection"])
    out_of_range += int(partial["out_of_range"])
    orphan_options += int(partial["orphan_options"])
    orphan_selections += int(partial["orphan_selections"])
    search_true += int(partial["search_true"])
    search_by_type.update(partial["search_by_type"])
    search_type_total.update(partial["search_type_total"])
    for key_s, values in partial["atlas_counts"].items():
        key = tuple(json.loads(key_s))
        atlas_counts[key].update(values)
    for key_s, count in partial["atlas_forced"].items():
        atlas_forced[tuple(json.loads(key_s))] += int(count)
    for key_s, count in partial["atlas_total"].items():
        atlas_total[tuple(json.loads(key_s))] += int(count)
    tempo_seat_rows.extend(partial["tempo_seat_rows"])
    view_paths.extend(Path(path) for path in partial["view_paths"])
    return (
        decision_count,
        invalid_selection,
        out_of_range,
        orphan_options,
        orphan_selections,
        search_true,
    )


def _merge_analysis_partials(
    partials: list[dict[str, Any]],
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    Counter[str],
    Counter[str],
    dict[tuple, Counter[str]],
    Counter[tuple],
    Counter[tuple],
    list[dict],
    list[Path],
]:
    decision_count = 0
    invalid_selection = 0
    out_of_range = 0
    orphan_options = 0
    orphan_selections = 0
    search_true = 0
    search_by_type: Counter[str] = Counter()
    search_type_total: Counter[str] = Counter()
    atlas_counts: dict[tuple, Counter[str]] = defaultdict(Counter)
    atlas_forced: Counter[tuple] = Counter()
    atlas_total: Counter[tuple] = Counter()
    tempo_seat_rows: list[dict] = []
    view_paths: list[Path] = []

    for partial in partials:
        (
            decision_count,
            invalid_selection,
            out_of_range,
            orphan_options,
            orphan_selections,
            search_true,
        ) = _accumulate_analysis_partial(
            partial,
            decision_count=decision_count,
            invalid_selection=invalid_selection,
            out_of_range=out_of_range,
            orphan_options=orphan_options,
            orphan_selections=orphan_selections,
            search_true=search_true,
            search_by_type=search_by_type,
            search_type_total=search_type_total,
            atlas_counts=atlas_counts,
            atlas_forced=atlas_forced,
            atlas_total=atlas_total,
            tempo_seat_rows=tempo_seat_rows,
            view_paths=view_paths,
        )

    return (
        decision_count,
        invalid_selection,
        out_of_range,
        orphan_options,
        orphan_selections,
        search_true,
        search_by_type,
        search_type_total,
        atlas_counts,
        atlas_forced,
        atlas_total,
        tempo_seat_rows,
        view_paths,
    )


def _stream_merge_date_partials(
    report_root: Path,
    dates: list[str],
    loaded: dict[str, dict[str, Any]],
) -> tuple[
    int,
    int,
    int,
    int,
    int,
    int,
    Counter[str],
    Counter[str],
    dict[tuple, Counter[str]],
    Counter[tuple],
    Counter[tuple],
    list[dict],
    list[Path],
]:
    """Merge checkpoints one date at a time so resume does not hold all JSON in RAM."""
    decision_count = 0
    invalid_selection = 0
    out_of_range = 0
    orphan_options = 0
    orphan_selections = 0
    search_true = 0
    search_by_type: Counter[str] = Counter()
    search_type_total: Counter[str] = Counter()
    atlas_counts: dict[tuple, Counter[str]] = defaultdict(Counter)
    atlas_forced: Counter[tuple] = Counter()
    atlas_total: Counter[tuple] = Counter()
    tempo_seat_rows: list[dict] = []
    view_paths: list[Path] = []
    missing: list[str] = []

    for index, date in enumerate(dates, start=1):
        partial = loaded.pop(date, None)
        if partial is None:
            partial = _load_date_partial(report_root, date)
        if partial is None:
            missing.append(date)
            continue
        (
            decision_count,
            invalid_selection,
            out_of_range,
            orphan_options,
            orphan_selections,
            search_true,
        ) = _accumulate_analysis_partial(
            partial,
            decision_count=decision_count,
            invalid_selection=invalid_selection,
            out_of_range=out_of_range,
            orphan_options=orphan_options,
            orphan_selections=orphan_selections,
            search_true=search_true,
            search_by_type=search_by_type,
            search_type_total=search_type_total,
            atlas_counts=atlas_counts,
            atlas_forced=atlas_forced,
            atlas_total=atlas_total,
            tempo_seat_rows=tempo_seat_rows,
            view_paths=view_paths,
        )
        del partial
        if index == 1 or index == len(dates) or index % 10 == 0:
            print(f"merged analysis partials {index}/{len(dates)}", flush=True)

    if missing:
        raise RuntimeError(f"missing analysis partials for dates: {missing[:5]}")
    return (
        decision_count,
        invalid_selection,
        out_of_range,
        orphan_options,
        orphan_selections,
        search_true,
        search_by_type,
        search_type_total,
        atlas_counts,
        atlas_forced,
        atlas_total,
        tempo_seat_rows,
        view_paths,
    )


def _privacy_sample(
    root: Path, dates: list[str], *, budget: int = 20000
) -> tuple[int, int]:
    private_hand_leaks = 0
    privacy_checked = 0
    for date in dates:
        if privacy_checked >= budget:
            break
        privacy = load_table(
            "decisions",
            root=root,
            dates=[date],
            columns=["actor_state_json"],
        )
        for raw in privacy.get("actor_state_json", pd.Series(dtype=str)).fillna(""):
            if privacy_checked >= budget:
                break
            privacy_checked += 1
            compact = raw.replace(" ", "")
            if '"opponent"' in compact and '"hand_card_ids":[' in compact:
                if '"hand_card_ids":[]' not in compact and '"hand_card_ids":null' not in compact:
                    private_hand_leaks += 1
    return privacy_checked, private_hand_leaks


def main(argv: list[str] | None = None) -> int:
    _configure_worker_threads()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--lake-root", default=str(LAKE_ROOT))
    parser.add_argument("--report-root", default=str(REPORT_ROOT))
    parser.add_argument("--dates", action="append", default=[])
    parser.add_argument(
        "--workers",
        type=int,
        default=1,
        help=(
            "Parallel date workers for trajectory labels and analysis pass. "
            "On this 30GiB host keep <=3 to avoid OOM during merge."
        ),
    )
    parser.add_argument(
        "--skip-existing-trajectories",
        action="store_true",
        help="Reuse already-written trajectory_labels date shards.",
    )
    parser.add_argument(
        "--resume-partials",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Reuse per-date analysis checkpoints under report-root/analysis_date_partials.",
    )
    args = parser.parse_args(argv)
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    if args.workers > 3:
        print(
            f"warning: clamping --workers from {args.workers} to 3 for RAM safety",
            flush=True,
        )
        args.workers = 3
    root = Path(args.lake_root)
    report_root = Path(args.report_root)
    dates = args.dates or list_dates("episodes", root=root)
    print(
        f"analysis dates={len(dates)} workers={args.workers} "
        f"skip_existing_trajectories={args.skip_existing_trajectories} "
        f"resume_partials={args.resume_partials} root={root}",
        flush=True,
    )

    trajectory_paths = build_trajectory_labels(
        root=root,
        dates=dates,
        workers=args.workers,
        skip_existing=args.skip_existing_trajectories,
    )
    episodes = load_table("episodes", root=root, dates=dates)
    seats = load_table("seats", root=root, dates=dates)
    decks = load_table("decks", root=root, dates=dates)
    deck_cards = load_table("deck_cards", root=root, dates=dates)

    inventory_path = INVENTORY_ROOT / "corpus_inventory.json"
    inventory_total = None
    if inventory_path.exists():
        inventory_total = json.loads(inventory_path.read_text(encoding="utf-8"))[
            "corpus"
        ].get("index_episode_count_total")

    pending_dates: list[str] = []
    reused = 0
    for date in dates:
        path = _partial_path(report_root, date)
        if args.resume_partials and path.exists() and path.stat().st_size > 2:
            # Defer JSON parse to stream-merge so we do not decode ~0.75GiB twice.
            reused += 1
            print(f"analysis pass {date} skipped (checkpoint)", flush=True)
            continue
        pending_dates.append(date)
    print(
        f"analysis checkpoints: reused={reused} pending={len(pending_dates)}",
        flush=True,
    )

    freshly_loaded: dict[str, dict[str, Any]] = {}
    if pending_dates:
        jobs = [(str(root), str(report_root), date) for date in pending_dates]
        if args.workers == 1:
            for job in jobs:
                partial = _analyze_one_date_job(job)
                freshly_loaded[str(partial["date"])] = partial
        else:
            with ProcessPoolExecutor(max_workers=args.workers) as executor:
                futures = {
                    executor.submit(_analyze_one_date_job, job): job[2] for job in jobs
                }
                for future in as_completed(futures):
                    partial = future.result()
                    freshly_loaded[str(partial["date"])] = partial

    print("streaming analysis partial merge...", flush=True)
    (
        decision_count,
        invalid_selection,
        out_of_range,
        orphan_options,
        orphan_selections,
        search_true,
        search_by_type,
        search_type_total,
        atlas_counts,
        atlas_forced,
        atlas_total,
        tempo_seat_rows,
        view_paths,
    ) = _stream_merge_date_partials(report_root, dates, freshly_loaded)
    del freshly_loaded

    print("privacy sample...", flush=True)
    privacy_checked, private_hand_leaks = _privacy_sample(root, dates)

    date_schema = (
        episodes.groupby(["date", "schema_version", "module_version"], dropna=False)
        .size()
        .reset_index(name="episodes")
        .to_dict("records")
        if not episodes.empty
        else []
    )
    quality = {
        "report_version": QUALITY_REPORT_VERSION,
        "inventory_episode_count": inventory_total,
        "lake_episode_count": int(len(episodes)),
        "inventory_delta": (
            None
            if inventory_total is None
            else int(len(episodes)) - int(inventory_total)
        ),
        "duplicates": {
            "episode_id": int(episodes["episode_id"].duplicated().sum()),
            "content_sha256": int(
                episodes["content_sha256"].dropna().duplicated().sum()
            ),
        },
        "foreign_keys": {
            "orphan_options": orphan_options,
            "orphan_selections": orphan_selections,
        },
        "alignment_and_legality": {
            "decisions": decision_count,
            "invalid_selection_count": invalid_selection,
            "out_of_range_selection_count": out_of_range,
        },
        "episode_flags": {
            field: int(episodes.get(field, pd.Series(dtype=bool)).fillna(False).sum())
            for field in (
                "missing_rewards",
                "missing_deck_0",
                "missing_deck_1",
                "missing_first_player",
                "unfinished",
            )
        }
        | {
            "unknown_cards": int(
                episodes.get("unknown_card_count", pd.Series(dtype=int)).fillna(0).sum()
            ),
            "parse_errors": int(
                episodes.get("parse_error_count", pd.Series(dtype=int)).fillna(0).sum()
            ),
        },
        "schema_by_date": date_schema,
        "perspective_privacy": {
            "opponent_hand_card_ids_non_null": private_hand_leaks,
            "privacy_sample_checked": privacy_checked,
            "passes": private_hand_leaks == 0,
        },
    }
    write_report(
        quality,
        render_quality_markdown(quality),
        root=report_root,
        stem="corpus_quality",
    )
    print(
        f"quality: episodes={quality['lake_episode_count']} "
        f"delta={quality['inventory_delta']} decisions={decision_count}",
        flush=True,
    )

    print("building deck_atlas...", flush=True)
    deck = build_deck_atlas(decks, deck_cards, episodes)
    write_report(deck, render_deck_markdown(deck), root=report_root, stem="deck_atlas")
    del deck
    print("building matchup_atlas...", flush=True)
    matchup = build_matchup_atlas(episodes, seats)
    write_report(
        matchup,
        _simple_markdown("Policy-strength-adjusted matchup atlas", matchup, key="matchups"),
        root=report_root,
        stem="matchup_atlas",
    )
    del matchup

    print(f"building decision_atlas groups={len(atlas_counts)}...", flush=True)
    decision_groups = []
    for key, selections in atlas_counts.items():
        total = atlas_total[key]
        forced = atlas_forced[key]
        top = selections.most_common(20)
        decision_groups.append(
            {
                "select_type": key[0],
                "context": key[1],
                "phase": key[2],
                "deck": key[3],
                "decisions": total,
                "semantic_action_entropy": _entropy(selections),
                "forced_rate": forced / total if total else 0.0,
                "competitive_rate": (total - forced) / total if total else 0.0,
                "unique_semantic_selections": len(selections),
                "semantic_action_distribution": [
                    {"selection": name, "count": count, "rate": count / total}
                    for name, count in top
                ],
            }
        )
    del atlas_counts
    del atlas_forced
    del atlas_total
    decision = {
        "report_version": DECISION_ATLAS_VERSION,
        "groups": sorted(decision_groups, key=lambda item: -item["decisions"]),
        "distribution_note": "semantic_action_distribution truncated to top 20 per group",
    }
    write_report(
        decision,
        _simple_markdown("Semantic decision atlas", decision, key="groups"),
        root=report_root,
        stem="decision_atlas",
    )
    del decision
    del decision_groups

    print("building tempo_funnel...", flush=True)
    tempo_frame = pd.DataFrame(tempo_seat_rows)
    tempo_rows: list[dict] = []
    if not tempo_frame.empty:
        for (family, outcome), group in tempo_frame.groupby(["family", "outcome"]):
            weights = group["seat_games"]
            tempo_rows.append(
                {
                    "family": family,
                    "outcome": outcome,
                    "seat_games": int(weights.sum()),
                    "first_attack_observed_rate": float(
                        (group["first_attack_observed_rate"] * weights).sum()
                        / weights.sum()
                    ),
                    "median_first_attack_turn": float(
                        group["median_first_attack_turn"].dropna().median()
                    )
                    if group["median_first_attack_turn"].notna().any()
                    else None,
                    "median_non_forced_decisions": float(
                        group["median_non_forced_decisions"].median()
                    ),
                    "median_steps": float(group["median_steps"].dropna().median())
                    if group["median_steps"].notna().any()
                    else None,
                }
            )
    tempo = {
        "report_version": TEMPO_FUNNEL_VERSION,
        "label_kind": "realized_trajectory_association",
        "not_counterfactual_action_value": True,
        "progression": (
            "setup -> board_development -> first_attacker -> first_prize "
            "-> attacker_continuity -> terminal"
        ),
        "rows": sorted(tempo_rows, key=lambda row: (-row["seat_games"], row["family"])),
    }
    write_report(tempo, render_tempo_markdown(tempo), root=report_root, stem="tempo_funnel")
    del tempo
    del tempo_frame
    del tempo_rows
    del tempo_seat_rows

    print("building search_readiness...", flush=True)
    search = {
        "report_version": SEARCH_READINESS_VERSION,
        "episodes": int(len(episodes)),
        "episode_has_search_begin_input_rate": float(
            episodes.get("has_search_begin_input", pd.Series(dtype=bool)).mean()
        )
        if len(episodes)
        else None,
        "decision_has_search_begin_input_rate": (
            search_true / decision_count if decision_count else None
        ),
        "by_select_type": [
            {
                "select_type": select_type,
                "count": search_type_total[select_type],
                "rate": (
                    search_by_type[select_type] / search_type_total[select_type]
                    if search_type_total[select_type]
                    else 0.0
                ),
            }
            for select_type in sorted(search_type_total)
        ],
        "assessment": (
            "The lake records whether a search_begin_input token was observed, but "
            "does not preserve a restorable search_begin_input token/payload. It is "
            "not sufficient to restore search roots."
        ),
    }
    write_report(
        search, render_search_markdown(search), root=report_root, stem="search_readiness"
    )
    del search

    # Stream fingerprints date-by-date; drop duplicate seats without a giant Python list.
    print("building split_manifest from fingerprints...", flush=True)
    fingerprint_chunks: list[pd.DataFrame] = []
    seen_seat: set[tuple[str, int]] = set()
    for index, date in enumerate(dates, start=1):
        part = load_table(
            "state_fingerprints",
            root=root,
            dates=[date],
            columns=_FINGERPRINT_SLIM,
        )
        if part.empty:
            continue
        part = part.dropna(subset=["coarse_state_fp"]).copy()
        part["episode_id"] = part["episode_id"].astype(str)
        part["seat"] = part["seat"].astype(int)
        keep_mask = []
        for episode_id, seat in zip(part["episode_id"].tolist(), part["seat"].tolist()):
            key = (episode_id, seat)
            if key in seen_seat:
                keep_mask.append(False)
                continue
            seen_seat.add(key)
            keep_mask.append(True)
        part = part.loc[keep_mask, ["episode_id", "seat", "coarse_state_fp"]]
        if not part.empty:
            fingerprint_chunks.append(part)
        del part
        if index == 1 or index == len(dates) or index % 10 == 0:
            print(
                f"fingerprint pass {index}/{len(dates)} unique_seats={len(seen_seat)}",
                flush=True,
            )
    fingerprints = (
        pd.concat(fingerprint_chunks, ignore_index=True)
        if fingerprint_chunks
        else pd.DataFrame(columns=["episode_id", "seat", "coarse_state_fp"])
    )
    del fingerprint_chunks
    del seen_seat
    splits = build_split_manifest(seats, episodes, fingerprints)
    write_split_manifest(splits, MANIFEST_ROOT / "split_manifest.json")
    print(f"wrote {MANIFEST_ROOT / 'split_manifest.json'}", flush=True)
    del fingerprints
    del splits

    summary = {
        "episodes": len(episodes),
        "decisions": decision_count,
        "trajectory_shards": [str(path) for path in trajectory_paths],
        "learning_view_shards": [str(path) for path in view_paths],
        "report_root": str(report_root),
        "workers": args.workers,
    }
    (report_root / "analysis_assets_summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
