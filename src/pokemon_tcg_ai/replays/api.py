"""Paced, retrying access to Kaggle episode data.

Request pacing and the retry taxonomy are adapted from
``notebook_splits/myso1987-ptcg-ai-battle-leaderboard-deck-meta-by-score-
band`` (RequestPacer / retry_call); the unauthenticated
``kaggleusercontent`` episode endpoint and the authenticated fallback come
from ``notebook_splits/inui0702-...`` and ``llccqq624-ptcg-replay-data-
miner``.  All network transports are injectable so tests run offline.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

EPISODE_URL_TEMPLATE = (
    "https://www.kaggleusercontent.com/episodes/{episode_id}.json"
)
COMPETITION = "pokemon-tcg-ai-battle"
DAILY_DATASET_OWNER = "kaggle"
DAILY_DATASET_PREFIX = "pokemon-tcg-ai-battle-episodes"
INDEX_DATASET = f"{DAILY_DATASET_OWNER}/{DAILY_DATASET_PREFIX}-index"


class ReplayApiError(RuntimeError):
    """A replay API call failed after its full retry budget."""


class RequestPacer:
    """Serialize request starts: fixed interval plus batch cooldowns."""

    def __init__(
        self,
        *,
        interval_seconds: float = 1.0,
        batch_size: int = 100,
        batch_cooldown_seconds: float = 60.0,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.interval_seconds = float(interval_seconds)
        self.batch_size = int(batch_size)
        self.batch_cooldown_seconds = float(batch_cooldown_seconds)
        self._sleep = sleep
        self._clock = clock
        self._request_count = 0
        self._last_start: float | None = None

    def wait(self) -> None:
        if (
            self.batch_size > 0
            and self._request_count
            and self._request_count % self.batch_size == 0
        ):
            self._sleep(self.batch_cooldown_seconds)
        if self._last_start is not None:
            remaining = (
                self._last_start + self.interval_seconds - self._clock()
            )
            if remaining > 0:
                self._sleep(remaining)
        self._last_start = self._clock()
        self._request_count += 1


def _http_status(exc: Exception) -> int | None:
    if isinstance(exc, urllib.error.HTTPError):
        return int(exc.code)
    status = getattr(exc, "status", None)
    return int(status) if isinstance(status, int) else None


def retry_call(
    label: str,
    func: Callable[[], Any],
    *,
    pacer: RequestPacer | None = None,
    max_attempts: int = 5,
    base_wait_seconds: float = 5.0,
    max_wait_seconds: float = 120.0,
    sleep: Callable[[float], None] = time.sleep,
) -> Any:
    """Run ``func`` with pacing and exponential backoff.

    Retries temporary failures (network errors, HTTP 408/425/429/5xx) with
    exponential backoff; HTTP 429 waits are doubled because continuing to
    hammer a rate limit is how accounts get blocked.  Non-temporary HTTP
    errors (403/404/...) raise immediately.
    """

    last_exc: Exception | None = None
    for attempt in range(max_attempts):
        if pacer is not None:
            pacer.wait()
        try:
            return func()
        except Exception as exc:
            status = _http_status(exc)
            temporary = status is None or status in (408, 425, 429) or (
                status >= 500
            )
            if not temporary:
                raise
            last_exc = exc
            if attempt == max_attempts - 1:
                break
            wait = min(
                max_wait_seconds, base_wait_seconds * (2**attempt)
            )
            if status == 429:
                wait = min(max_wait_seconds, wait * 2)
            sleep(wait)
    raise ReplayApiError(
        f"{label} failed after {max_attempts} attempts: {last_exc}"
    ) from last_exc


def _default_transport(url: str, *, timeout: float) -> bytes:
    request = urllib.request.Request(
        url, headers={"User-Agent": "pokemon-tcg-ai-labs"}
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return response.read()


def fetch_episode_json(
    episode_id: int | str,
    *,
    transport: Callable[..., bytes] | None = None,
    authed_fallback: Callable[[int], Mapping[str, Any]] | None = None,
    pacer: RequestPacer | None = None,
    timeout: float = 120.0,
) -> dict[str, Any]:
    """Fetch one episode replay document.

    The unauthenticated ``kaggleusercontent`` endpoint is tried first; the
    authenticated Kaggle API fallback only runs when that endpoint denies
    or cannot serve the episode.
    """

    transport = transport or _default_transport
    url = EPISODE_URL_TEMPLATE.format(episode_id=episode_id)
    try:
        payload = retry_call(
            f"episode {episode_id}",
            lambda: transport(url, timeout=timeout),
            pacer=pacer,
        )
        document = json.loads(payload)
        if isinstance(document, dict):
            return document
        raise ReplayApiError(
            f"episode {episode_id} payload is not an object"
        )
    except (ReplayApiError, urllib.error.HTTPError):
        if authed_fallback is None:
            raise
    document = authed_fallback(int(episode_id))
    if not isinstance(document, Mapping):
        raise ReplayApiError(
            f"authed fallback for episode {episode_id} returned "
            f"{type(document).__name__}"
        )
    return dict(document)


class KaggleReplayClient:
    """Thin authenticated client over the installed ``kaggle`` package.

    Construction authenticates immediately (OAuth credentials in
    ``~/.kaggle/credentials.json`` or classic ``kaggle.json`` both work
    with kaggle >= 2.x).  Kept import-local so offline tests never touch
    the dependency.
    """

    def __init__(self, *, pacer: RequestPacer | None = None) -> None:
        from kaggle.api.kaggle_api_extended import KaggleApi

        self._api = KaggleApi()
        self._api.authenticate()
        self.pacer = pacer or RequestPacer()

    def list_submission_episodes(
        self, submission_id: int
    ) -> list[dict[str, Any]]:
        episodes = retry_call(
            f"list episodes for submission {submission_id}",
            lambda: self._api.competition_list_episodes(
                int(submission_id)
            ),
            pacer=self.pacer,
        )
        rows: list[dict[str, Any]] = []
        for item in episodes or ():
            row = (
                dict(item)
                if isinstance(item, Mapping)
                else {
                    key: getattr(item, key)
                    for key in dir(item)
                    if not key.startswith("_")
                    and not callable(getattr(item, key))
                }
            )
            rows.append(row)
        return rows

    def fetch_episode_replay(self, episode_id: int) -> dict[str, Any]:
        payload = retry_call(
            f"authed replay {episode_id}",
            lambda: self._api.competition_episode_replay(int(episode_id)),
            pacer=self.pacer,
        )
        if isinstance(payload, (bytes, str)):
            payload = json.loads(payload)
        if not isinstance(payload, Mapping):
            raise ReplayApiError(
                f"authed replay {episode_id} has unexpected type"
            )
        return dict(payload)

    def download_dataset(
        self,
        dataset: str,
        destination: Path,
        *,
        unzip: bool = False,
    ) -> None:
        destination.mkdir(parents=True, exist_ok=True)
        retry_call(
            f"dataset {dataset}",
            lambda: self._api.dataset_download_files(
                dataset,
                path=str(destination),
                unzip=unzip,
                quiet=True,
            ),
            pacer=self.pacer,
            max_attempts=3,
        )


def parse_index_manifest(csv_text: str) -> list[dict[str, Any]]:
    """Parse the official episodes-index ``manifest.csv``."""

    import csv
    import io

    rows: list[dict[str, Any]] = []
    for row in csv.DictReader(io.StringIO(csv_text)):
        if not row.get("date"):
            continue
        rows.append(
            {
                "date": row["date"],
                "slug": row.get("daily_dataset_slug", ""),
                "episode_count": int(row.get("episode_count") or 0),
                "total_bytes": int(row.get("total_bytes") or 0),
                "top_avg_score": float(row.get("top_avg_score") or 0.0),
                "median_avg_score": float(
                    row.get("median_avg_score") or 0.0
                ),
            }
        )
    return sorted(rows, key=lambda item: item["date"])


def daily_dataset_ref(slug_or_date: str) -> str:
    """Accept ``2026-08-13`` or a full slug; return ``owner/slug``."""

    slug = slug_or_date
    if len(slug_or_date) == 10 and slug_or_date.count("-") == 2:
        slug = f"{DAILY_DATASET_PREFIX}-{slug_or_date}"
    if "/" not in slug:
        slug = f"{DAILY_DATASET_OWNER}/{slug}"
    return slug


__all__ = [
    "COMPETITION",
    "INDEX_DATASET",
    "KaggleReplayClient",
    "ReplayApiError",
    "RequestPacer",
    "daily_dataset_ref",
    "fetch_episode_json",
    "parse_index_manifest",
    "retry_call",
]
