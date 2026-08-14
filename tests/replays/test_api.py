"""Offline tests for pacing, retry taxonomy, and episode fetching."""

from __future__ import annotations

import json
import urllib.error

import pytest

from pokemon_tcg_ai.replays.api import (
    ReplayApiError,
    RequestPacer,
    daily_dataset_ref,
    fetch_episode_json,
    parse_index_manifest,
    retry_call,
)


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError(
        "https://example.invalid", code, "err", None, None
    )


def test_request_pacer_spaces_requests_and_batches() -> None:
    now = [0.0]
    sleeps: list[float] = []

    def clock() -> float:
        return now[0]

    def sleep(seconds: float) -> None:
        sleeps.append(seconds)
        now[0] += seconds

    pacer = RequestPacer(
        interval_seconds=1.0,
        batch_size=3,
        batch_cooldown_seconds=10.0,
        sleep=sleep,
        clock=clock,
    )
    for _ in range(4):
        pacer.wait()
        now[0] += 0.2  # simulated request duration
    # Interval waits of 0.8s before requests 2 and 3; the batch cooldown
    # before request 4 already spaces it past the interval.
    assert sleeps.count(10.0) == 1
    assert sum(1 for value in sleeps if abs(value - 0.8) < 1e-9) == 2


def test_retry_call_backs_off_on_429_and_recovers() -> None:
    sleeps: list[float] = []
    attempts = {"count": 0}

    def flaky() -> str:
        attempts["count"] += 1
        if attempts["count"] < 3:
            raise _http_error(429)
        return "ok"

    result = retry_call(
        "flaky",
        flaky,
        base_wait_seconds=1.0,
        sleep=sleeps.append,
    )
    assert result == "ok"
    # 429 doubles the exponential wait: 2.0 then 4.0 seconds.
    assert sleeps == [2.0, 4.0]


def test_retry_call_raises_nontemporary_immediately() -> None:
    attempts = {"count": 0}

    def forbidden() -> None:
        attempts["count"] += 1
        raise _http_error(403)

    with pytest.raises(urllib.error.HTTPError):
        retry_call("forbidden", forbidden, sleep=lambda _s: None)
    assert attempts["count"] == 1


def test_retry_call_exhausts_budget() -> None:
    def always_down() -> None:
        raise _http_error(503)

    with pytest.raises(ReplayApiError):
        retry_call(
            "down", always_down, max_attempts=3, sleep=lambda _s: None
        )


def test_fetch_episode_uses_transport_then_fallback() -> None:
    document = {"steps": [], "rewards": [1, -1]}

    def good_transport(url: str, *, timeout: float) -> bytes:
        assert "episodes/42.json" in url
        return json.dumps(document).encode()

    assert fetch_episode_json(42, transport=good_transport) == document

    def denied_transport(url: str, *, timeout: float) -> bytes:
        raise _http_error(403)

    fallback_calls: list[int] = []

    def fallback(episode_id: int) -> dict:
        fallback_calls.append(episode_id)
        return document

    fetched = fetch_episode_json(
        42, transport=denied_transport, authed_fallback=fallback
    )
    assert fetched == document
    assert fallback_calls == [42]

    with pytest.raises(urllib.error.HTTPError):
        fetch_episode_json(42, transport=denied_transport)


def test_parse_index_manifest_and_dataset_refs() -> None:
    csv_text = (
        "date,daily_dataset_slug,daily_dataset_url,episode_count,"
        "total_bytes,top_avg_score,median_avg_score\n"
        "2026-08-13,pokemon-tcg-ai-battle-episodes-2026-08-13,"
        "https://example.invalid,4200,21474554811,1300.5,801.2\n"
        "2026-06-16,pokemon-tcg-ai-battle-episodes-2026-06-16,"
        "https://example.invalid,1277,2854565943,1024.6,627.8\n"
    )
    rows = parse_index_manifest(csv_text)
    assert [row["date"] for row in rows] == ["2026-06-16", "2026-08-13"]
    assert rows[1]["episode_count"] == 4200

    assert (
        daily_dataset_ref("2026-08-13")
        == "kaggle/pokemon-tcg-ai-battle-episodes-2026-08-13"
    )
    assert (
        daily_dataset_ref("pokemon-tcg-ai-battle-episodes-2026-08-13")
        == "kaggle/pokemon-tcg-ai-battle-episodes-2026-08-13"
    )
    assert daily_dataset_ref("owner/custom-slug") == "owner/custom-slug"
