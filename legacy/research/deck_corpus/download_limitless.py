#!/usr/bin/env python3
"""Download one representative list for every POR Standard 2026 archetype.

The source index is intentionally fixed. The script does not modify the Game,
Format, or Set filters:

    https://play.limitlesstcg.com/decks?game=PTCG&rotation=2026&set=POR

For each of the 130 archetypes, the first available Best Finishes decklist is
selected. Limitless set/collection references are mapped to CABT card IDs from
``data/EN_Card_Data.csv``. Network responses are cached locally so interrupted
runs can resume without re-requesting completed pages.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import difflib
import hashlib
import json
import re
import sys
import threading
import time
import unicodedata
import urllib.error
import urllib.parse
import urllib.request
from collections import Counter, defaultdict
from dataclasses import dataclass
from html.parser import HTMLParser
from pathlib import Path
from typing import Iterable


ROOT = Path(__file__).resolve().parents[3]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.decks import validate_deck, write_deck


BASE_URL = "https://play.limitlesstcg.com"
INDEX_URL = f"{BASE_URL}/decks?game=PTCG&rotation=2026&set=POR"
EXPECTED_DECKS = 130
USER_AGENT = (
    "pokemon-tcg-ai-labs/1.0 "
    "(one-time research corpus builder; cached, rate-limited requests)"
)

# Only use overrides when a Limitless printing is not represented by the same
# set/number in CABT and the local database contains multiple distinct cards
# with the same normalized name. Keys are Limitless "SET/NUMBER" references.
CARD_OVERRIDES: dict[str, int] = {}

ENERGY_IDS = {
    "grass energy": 1,
    "basic grass energy": 1,
    "fire energy": 2,
    "basic fire energy": 2,
    "water energy": 3,
    "basic water energy": 3,
    "lightning energy": 4,
    "basic lightning energy": 4,
    "psychic energy": 5,
    "basic psychic energy": 5,
    "fighting energy": 6,
    "basic fighting energy": 6,
    "darkness energy": 7,
    "basic darkness energy": 7,
    "metal energy": 8,
    "basic metal energy": 8,
}


@dataclass(frozen=True)
class Link:
    href: str
    text: str


@dataclass(frozen=True)
class SourceCard:
    count: int
    name: str
    expansion: str
    collection_no: str
    url: str

    @property
    def reference(self) -> str:
        return f"{self.expansion}/{self.collection_no}"


@dataclass(frozen=True)
class LocalCard:
    card_id: int
    name: str
    expansion: str
    collection_no: str
    signature: tuple[tuple[str, str], ...]


class LinkCollector(HTMLParser):
    def __init__(self) -> None:
        super().__init__(convert_charrefs=True)
        self.links: list[Link] = []
        self._href: str | None = None
        self._text: list[str] = []

    def handle_starttag(
        self,
        tag: str,
        attrs: list[tuple[str, str | None]],
    ) -> None:
        if tag != "a" or self._href is not None:
            return
        values = dict(attrs)
        href = values.get("href")
        if href:
            self._href = href
            self._text = []

    def handle_data(self, data: str) -> None:
        if self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag: str) -> None:
        if tag != "a" or self._href is None:
            return
        text = " ".join("".join(self._text).split())
        self.links.append(Link(self._href, text))
        self._href = None
        self._text = []


class Fetcher:
    def __init__(
        self,
        cache_dir: Path,
        delay: float,
        timeout: float,
        retries: int,
    ) -> None:
        self.cache_dir = cache_dir
        self.delay = delay
        self.timeout = timeout
        self.retries = retries
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self._last_request = 0.0
        self._request_lock = threading.Lock()

    def _cache_path(self, url: str) -> Path:
        digest = hashlib.sha256(url.encode("utf-8")).hexdigest()
        return self.cache_dir / f"{digest}.html"

    def get(self, url: str) -> str:
        cache_path = self._cache_path(url)
        if cache_path.exists():
            return cache_path.read_text(encoding="utf-8")

        for attempt in range(self.retries + 1):
            with self._request_lock:
                wait = self.delay - (time.monotonic() - self._last_request)
                if wait > 0:
                    time.sleep(wait)
                self._last_request = time.monotonic()

            request = urllib.request.Request(
                url,
                headers={
                    "User-Agent": USER_AGENT,
                    "Accept": "text/html,application/xhtml+xml",
                },
            )
            try:
                with urllib.request.urlopen(request, timeout=self.timeout) as response:
                    charset = response.headers.get_content_charset() or "utf-8"
                    text = response.read().decode(charset, errors="replace")
                cache_path.write_text(text, encoding="utf-8")
                return text
            except urllib.error.HTTPError as error:
                if error.code == 429:
                    retry_after = error.headers.get("Retry-After")
                    pause = float(retry_after) if retry_after else 2 ** (attempt + 1)
                elif 500 <= error.code < 600:
                    pause = 2 ** attempt
                else:
                    raise
            except (urllib.error.URLError, TimeoutError):
                pause = 2 ** attempt

            if attempt >= self.retries:
                raise RuntimeError(f"failed to download after retries: {url}")
            time.sleep(pause)

        raise AssertionError("unreachable")


def collect_links(html: str) -> list[Link]:
    parser = LinkCollector()
    parser.feed(html)
    return parser.links


def absolute_url(href: str) -> str:
    return urllib.parse.urljoin(BASE_URL, href)


def normalize_collection_no(value: str) -> str:
    clean = value.strip().casefold()
    match = re.fullmatch(r"([a-z]*)(\d+)", clean)
    if match:
        prefix, number = match.groups()
        return f"{prefix}{int(number)}"
    return clean.lstrip("0") or "0"


def normalize_name(value: str) -> str:
    value = (
        value.replace("’", "'")
        .replace("‘", "'")
        .replace("‐", "-")
        .replace("‑", "-")
        .replace("–", "-")
    )
    decomposed = unicodedata.normalize("NFKD", value)
    asciiish = "".join(ch for ch in decomposed if not unicodedata.combining(ch))
    return " ".join(re.findall(r"[a-z0-9]+", asciiish.casefold()))


def slug_from_deck_url(url: str) -> str:
    path = urllib.parse.urlparse(url).path.rstrip("/")
    return path.rsplit("/", 1)[-1]


def parse_archetypes(html: str) -> list[tuple[str, str]]:
    archetypes: list[tuple[str, str]] = []
    seen: set[str] = set()
    for link in collect_links(html):
        parsed = urllib.parse.urlparse(link.href)
        segments = [segment for segment in parsed.path.split("/") if segment]
        if len(segments) != 2 or segments[0] != "decks":
            continue
        if not link.text or segments[1] in seen:
            continue
        query = urllib.parse.parse_qs(parsed.query)
        if query.get("rotation") != ["2026"] or query.get("set") != ["POR"]:
            continue
        seen.add(segments[1])
        archetypes.append((link.text, absolute_url(link.href)))
    return archetypes


def parse_decklist_urls(html: str) -> list[str]:
    urls: list[str] = []
    seen: set[str] = set()
    for link in collect_links(html):
        parsed = urllib.parse.urlparse(link.href)
        if (
            parsed.path.startswith("/tournament/")
            and parsed.path.endswith("/decklist")
            and "/player/" in parsed.path
        ):
            url = absolute_url(link.href)
            if url not in seen:
                seen.add(url)
                urls.append(url)
    if not urls:
        raise ValueError("archetype page has no Best Finishes decklist")
    return urls


def parse_decklist(html: str) -> list[SourceCard]:
    cards: list[SourceCard] = []
    card_url = re.compile(
        r"^https://limitlesstcg\.com/cards/([^/?#]+)/([^/?#]+)",
        re.IGNORECASE,
    )
    line = re.compile(r"^(\d+)\s+(.+)$")

    for link in collect_links(html):
        url_match = card_url.match(link.href)
        text_match = line.match(link.text)
        if not url_match or not text_match:
            continue
        expansion, collection_no = url_match.groups()
        count = int(text_match.group(1))
        name = text_match.group(2).strip()
        name = re.sub(
            rf"\s+\({re.escape(expansion)}-{re.escape(collection_no)}\)$",
            "",
            name,
            flags=re.IGNORECASE,
        )
        cards.append(
            SourceCard(
                count=count,
                name=name,
                expansion=expansion.upper(),
                collection_no=collection_no,
                url=link.href,
            )
        )

    total = sum(card.count for card in cards)
    if total != 60:
        raise ValueError(f"parsed decklist has {total} cards instead of 60")
    return cards


def load_local_cards(path: Path) -> list[LocalCard]:
    grouped: dict[int, list[dict[str, str]]] = defaultdict(list)
    with path.open(newline="", encoding="utf-8-sig") as stream:
        for row in csv.DictReader(stream):
            grouped[int(row["Card ID"])].append(row)

    ignored = {"Card ID", "Expansion", "Collection No."}
    cards: list[LocalCard] = []
    for card_id, rows in grouped.items():
        first = rows[0]
        signature = tuple(
            sorted(
                (key, value.strip())
                for row in rows
                for key, value in row.items()
                if key not in ignored and value.strip() not in {"", "n/a"}
            )
        )
        cards.append(
            LocalCard(
                card_id=card_id,
                name=first["Card Name"].strip(),
                expansion=first["Expansion"].strip().upper(),
                collection_no=first["Collection No."].strip(),
                signature=signature,
            )
        )
    return cards


class CardMapper:
    def __init__(self, cards: Iterable[LocalCard]) -> None:
        self.cards = list(cards)
        self.by_location: dict[tuple[str, str], list[LocalCard]] = defaultdict(list)
        self.by_name: dict[str, list[LocalCard]] = defaultdict(list)
        for card in self.cards:
            self.by_location[
                (card.expansion, normalize_collection_no(card.collection_no))
            ].append(card)
            self.by_name[normalize_name(card.name)].append(card)

    @staticmethod
    def _same_card(candidates: list[LocalCard]) -> LocalCard | None:
        signatures = {candidate.signature for candidate in candidates}
        if len(signatures) == 1:
            return min(candidates, key=lambda card: card.card_id)
        return None

    def map(self, source: SourceCard) -> tuple[LocalCard | None, str, list[LocalCard]]:
        override = CARD_OVERRIDES.get(source.reference)
        if override is not None:
            card = next((card for card in self.cards if card.card_id == override), None)
            if card is None:
                raise ValueError(
                    f"override {source.reference} points to missing card id {override}"
                )
            return card, "override", [card]

        normalized_source = normalize_name(source.name)
        energy_id = ENERGY_IDS.get(normalized_source)
        if energy_id is not None:
            card = next(card for card in self.cards if card.card_id == energy_id)
            return card, "basic_energy", [card]

        location = (
            source.expansion,
            normalize_collection_no(source.collection_no),
        )
        location_candidates = self.by_location.get(location, [])
        if len(location_candidates) == 1:
            return location_candidates[0], "set_number", location_candidates
        if location_candidates:
            same = self._same_card(location_candidates)
            if same is not None:
                return same, "set_number_reprint", location_candidates

        name_candidates = self.by_name.get(normalized_source, [])
        if len(name_candidates) == 1:
            return name_candidates[0], "unique_name", name_candidates
        if name_candidates:
            same = self._same_card(name_candidates)
            if same is not None:
                return same, "identical_name_reprint", name_candidates
            return None, "ambiguous_name", name_candidates

        close_names = difflib.get_close_matches(
            normalized_source,
            self.by_name.keys(),
            n=2,
            cutoff=0.94,
        )
        if close_names:
            best_score = difflib.SequenceMatcher(
                None,
                normalized_source,
                close_names[0],
            ).ratio()
            second_score = (
                difflib.SequenceMatcher(None, normalized_source, close_names[1]).ratio()
                if len(close_names) > 1
                else 0.0
            )
            fuzzy_candidates = self.by_name[close_names[0]]
            if best_score - second_score >= 0.03:
                if len(fuzzy_candidates) == 1:
                    return fuzzy_candidates[0], "fuzzy_name", fuzzy_candidates
                same = self._same_card(fuzzy_candidates)
                if same is not None:
                    return same, "fuzzy_identical_reprint", fuzzy_candidates
            return None, "ambiguous_fuzzy_name", fuzzy_candidates

        return None, "missing", []


def candidate_payload(cards: Iterable[LocalCard]) -> list[dict[str, object]]:
    return [
        {
            "card_id": card.card_id,
            "name": card.name,
            "expansion": card.expansion,
            "collection_no": card.collection_no,
        }
        for card in cards
    ]


def write_outputs(
    output_dir: Path,
    records: list[dict[str, object]],
    card_db_path: Path,
    replace: bool,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    existing = sorted(output_dir.glob("*.csv"))
    if existing and not replace:
        raise FileExistsError(
            f"{output_dir} already contains CSV files; rerun with --replace"
        )
    if replace:
        for path in existing:
            path.unlink()
        manifest = output_dir / "manifest.json"
        if manifest.exists():
            manifest.unlink()

    cards = load_card_db(card_db_path)
    for record in records:
        deck = list(record.pop("_deck"))
        errors = validate_deck(deck, cards)
        if errors:
            raise ValueError(
                f"{record['archetype']} failed validation: {'; '.join(errors)}"
            )
        path = output_dir / str(record["file"])
        write_deck(path, deck)

    manifest_payload = {
        "source_index": INDEX_URL,
        "filters": {
            "game": "PTCG",
            "format": "standard",
            "rotation": "2026",
            "set": "POR",
        },
        "selection": "first available decklist in each archetype's Best Finishes table",
        "deck_count": len(records),
        "decks": records,
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest_payload, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )


def download_archetype(
    fetcher: Fetcher,
    mapper: CardMapper,
    item: tuple[int, tuple[str, str]],
) -> tuple[dict[str, object], list[dict[str, object]], Counter[str]]:
    rank, (archetype, archetype_url) = item
    decklist_urls = parse_decklist_urls(fetcher.get(archetype_url))
    failures: list[str] = []
    best_result: (
        tuple[
            str,
            list[int],
            list[dict[str, object]],
            list[dict[str, object]],
            Counter[str],
        ]
        | None
    ) = None

    for decklist_url in decklist_urls:
        try:
            source_cards = parse_decklist(fetcher.get(decklist_url))
        except ValueError as error:
            failures.append(f"{decklist_url}: {error}")
            continue

        deck: list[int] = []
        mapped_cards: list[dict[str, object]] = []
        unresolved: list[dict[str, object]] = []
        methods: Counter[str] = Counter()

        for source in source_cards:
            local, method, candidates = mapper.map(source)
            if local is None:
                unresolved.append(
                    {
                        "rank": rank,
                        "archetype": archetype,
                        "decklist_url": decklist_url,
                        "source": {
                            "count": source.count,
                            "name": source.name,
                            "expansion": source.expansion,
                            "collection_no": source.collection_no,
                            "url": source.url,
                        },
                        "reason": method,
                        "candidates": candidate_payload(candidates),
                    }
                )
                continue

            methods[method] += source.count
            deck.extend([local.card_id] * source.count)
            mapped_cards.append(
                {
                    "count": source.count,
                    "source_name": source.name,
                    "source_reference": source.reference,
                    "card_id": local.card_id,
                    "card_name": local.name,
                    "method": method,
                }
            )

        result = (decklist_url, deck, mapped_cards, unresolved, methods)
        if best_result is None or len(unresolved) < len(best_result[3]):
            best_result = result
        if not unresolved:
            break

    if best_result is None:
        raise ValueError(
            f"{archetype} has no complete Best Finishes decklist; "
            + " | ".join(failures)
        )
    decklist_url, deck, mapped_cards, unresolved, methods = best_result

    slug = slug_from_deck_url(archetype_url)
    record = {
        "rank": rank,
        "archetype": archetype,
        "slug": slug,
        "file": f"{rank:03d}_{slug}.csv",
        "archetype_url": archetype_url,
        "decklist_url": decklist_url,
        "cards": mapped_cards,
        "_deck": deck,
    }
    return record, unresolved, methods


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--card-db",
        type=Path,
        default=ROOT / "data" / "EN_Card_Data.csv",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "legacy" / "research" / "deck_corpus" / "generated",
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=ROOT / "tmp" / "limitless_cache",
    )
    parser.add_argument(
        "--delay",
        type=float,
        default=0.15,
        help="Minimum seconds between uncached requests (default: 0.15).",
    )
    parser.add_argument("--timeout", type=float, default=30.0)
    parser.add_argument("--retries", type=int, default=3)
    parser.add_argument(
        "--workers",
        type=int,
        default=4,
        help="Concurrent download workers (default: 4).",
    )
    parser.add_argument(
        "--replace",
        action="store_true",
        help="Replace generated CSVs and manifest in the output directory.",
    )
    parser.add_argument(
        "--allow-partial",
        action="store_true",
        help="Write fully mapped decks and an unsupported.json ledger when some archetypes cannot be represented.",
    )
    return parser


def main() -> int:
    args = build_parser().parse_args()
    fetcher = Fetcher(args.cache_dir, args.delay, args.timeout, args.retries)
    mapper = CardMapper(load_local_cards(args.card_db))

    archetypes = parse_archetypes(fetcher.get(INDEX_URL))
    if len(archetypes) != EXPECTED_DECKS:
        raise RuntimeError(
            f"expected {EXPECTED_DECKS} archetypes from the fixed filters, "
            f"found {len(archetypes)}"
        )

    records: list[dict[str, object]] = []
    unresolved: list[dict[str, object]] = []
    methods: Counter[str] = Counter()
    tasks = list(enumerate(archetypes, start=1))
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.workers) as executor:
        results = executor.map(
            lambda item: download_archetype(fetcher, mapper, item),
            tasks,
        )
        for completed, (record, missing, method_counts) in enumerate(results, start=1):
            records.append(record)
            unresolved.extend(missing)
            methods.update(method_counts)
            if completed % 10 == 0 or completed == EXPECTED_DECKS:
                print(
                    f"downloaded {completed}/{EXPECTED_DECKS}: "
                    f"{record['archetype']}"
                )

    if unresolved:
        report_path = ROOT / "tmp" / "limitless_unresolved.json"
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report_path.write_text(
            json.dumps(unresolved, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
        if args.allow_partial:
            unsupported_ranks = {int(item["rank"]) for item in unresolved}
            supported = [
                record
                for record in records
                if int(record["rank"]) not in unsupported_ranks
            ]
            write_outputs(args.output_dir, supported, args.card_db, args.replace)
            unsupported_path = args.output_dir / "unsupported.json"
            unsupported_path.write_text(
                json.dumps(
                    {
                        "source_index": INDEX_URL,
                        "reason": "These archetypes contain cards absent from the local CABT card database; no substitutions were made.",
                        "archetype_count": len(unsupported_ranks),
                        "unresolved": unresolved,
                    },
                    indent=2,
                    ensure_ascii=False,
                )
                + "\n",
                encoding="utf-8",
            )
            print(
                f"wrote {len(supported)} fully mapped decks and "
                f"{unsupported_path}"
            )
            return 0
        print(
            f"unresolved mappings: {len(unresolved)}; report: {report_path}",
            file=sys.stderr,
        )
        return 2

    write_outputs(args.output_dir, records, args.card_db, args.replace)
    print(f"wrote {len(records)} validated decks to {args.output_dir}")
    print(f"mapping methods: {dict(sorted(methods.items()))}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
