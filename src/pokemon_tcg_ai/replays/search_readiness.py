"""Assess whether recorded replay state can restore a search root."""
from __future__ import annotations

from typing import Any
import pandas as pd

SEARCH_READINESS_VERSION = "replay-search-readiness.v1"


def build_search_readiness(episodes: pd.DataFrame, decisions: pd.DataFrame) -> dict[str, Any]:
    rates = decisions.groupby("select_type")["has_search_begin_input"].agg(["count", "mean"]).reset_index() if "has_search_begin_input" in decisions else pd.DataFrame()
    return {"report_version": SEARCH_READINESS_VERSION, "episodes": int(len(episodes)), "episode_has_search_begin_input_rate": float(episodes.get("has_search_begin_input", pd.Series(dtype=bool)).mean()) if len(episodes) else None, "decision_has_search_begin_input_rate": float(decisions.get("has_search_begin_input", pd.Series(dtype=bool)).mean()) if len(decisions) else None, "by_select_type": [{"select_type": row.select_type, "count": int(row["count"]), "rate": float(row["mean"])} for _, row in rates.iterrows()], "assessment": "The lake records whether a search_begin_input token was observed, but does not preserve a restorable search_begin_input token/payload. It is not sufficient to restore search roots."}


def render_markdown(report: dict[str, Any]) -> str:
    return "# Search readiness\n\n" + report["assessment"] + "\n"


def write_search_readiness(report: dict[str, Any], *, report_root) -> tuple:
    from pokemon_tcg_ai.replays.lake_read import write_report
    return write_report(report, render_markdown(report), root=report_root, stem="search_readiness")


__all__ = ["SEARCH_READINESS_VERSION", "build_search_readiness", "render_markdown", "write_search_readiness"]
