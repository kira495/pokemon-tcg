"""Volume-layout safety checks for replay lake paths."""

from __future__ import annotations

from pathlib import Path

import pokemon_tcg_ai.replays.lake_paths as lake_paths


def test_capacity_allows_applies_margin_and_reserve() -> None:
    projected = 100
    required = lake_paths.HARD_FREE_RESERVE_BYTES + int(projected * 1.20)

    assert lake_paths.capacity_allows(projected, free_bytes=required + 1)
    assert not lake_paths.capacity_allows(projected, free_bytes=required)


def test_require_volume_layout_allows_explicit_test_override(
    tmp_path: Path, monkeypatch
) -> None:
    volume = tmp_path / "volume"
    monkeypatch.setenv("POKEMON_TCG_REPLAY_ALLOW_TEST_VOLUME", "1")
    monkeypatch.setattr(lake_paths, "VOLUME_ROOT", volume)
    monkeypatch.setattr(lake_paths, "LAKE_ROOT", volume / "lake" / lake_paths.LAKE_SCHEMA_VERSION)
    monkeypatch.setattr(lake_paths, "SLIM_REPLAY_ROOT", volume / "store" / "observations.v1")
    monkeypatch.setattr(lake_paths, "SHADOW_ROOT", volume / "shadow" / lake_paths.SHADOW_TRACE_VERSION)
    monkeypatch.setattr(lake_paths, "MANIFEST_ROOT", volume / "manifests")
    monkeypatch.setattr(lake_paths, "TEMP_ROOT", volume / "tmp")
    monkeypatch.setattr(lake_paths, "REPORT_ROOT", volume / "reports")

    info = lake_paths.require_volume_layout()

    assert info == {"mode": "test_override", "volume_root": str(volume)}
    assert lake_paths.LAKE_ROOT.is_dir()
    assert lake_paths.REPORT_ROOT.is_dir()
