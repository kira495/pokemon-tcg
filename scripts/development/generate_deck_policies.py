"""Generate or verify per-deck strategy policy artifacts for a deck corpus.

For every validated deck CSV this writes ``<stem>.policy.json`` (machine
policy: ArchetypeProfile weights, plan graph, analysis) and ``<stem>.plan.md``
(the human strategy write-up), plus one ``manifest.json`` keyed by deck
fingerprint.  ``--check`` re-derives everything in memory and reports drift
against the files on disk without writing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from pokemon_tcg_ai.card_db import load_card_db
from pokemon_tcg_ai.policies.profile_synthesis import (
    DeckPolicySynthesisError,
    artifact_to_payload,
    build_meta_benchmarks,
    build_policy_manifest,
    deck_content_fingerprint,
    render_plan_markdown,
    synthesize_deck_policy,
    validate_plan_graph,
)
from pokemon_tcg_ai.search.deck_profiles import build_deck_variant_profile
from pokemon_tcg_ai.search.posterior import load_validated_deck_library


def _relative_to_root(path: str | Path) -> str:
    resolved = Path(path).resolve()
    try:
        return str(resolved.relative_to(ROOT))
    except ValueError:
        return str(resolved)


def _display_names(decks_dir: Path) -> dict[str, tuple[str, str]]:
    """Map deck file stem -> (display name, slug) from the deck manifest."""

    names: dict[str, tuple[str, str]] = {}
    manifest_path = decks_dir / "manifest.json"
    if manifest_path.is_file():
        try:
            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            manifest = {}
        for entry in manifest.get("decks", ()):
            file_name = str(entry.get("file", ""))
            if not file_name:
                continue
            stem = Path(file_name).stem
            display = str(entry.get("archetype", "")) or stem
            slug = str(entry.get("slug", "")) or stem
            names[stem] = (display, slug)
    return names


def _fallback_display(stem: str) -> tuple[str, str]:
    slug = stem.split("_", 1)[1] if "_" in stem else stem
    display = slug.replace("-", " ").title()
    return display, slug


def _render_files(args: argparse.Namespace) -> dict[str, object]:
    """Derive every artifact in memory; shared by write and check modes."""

    cards = load_card_db(args.cards.resolve())
    decks_dir = args.decks.resolve()
    library = load_validated_deck_library(decks_dir, cards)
    display_names = _display_names(decks_dir)

    skipped = [
        {
            "path": _relative_to_root(diagnostic.path),
            "stage": diagnostic.stage,
            "reason_codes": list(diagnostic.reason_codes),
        }
        for diagnostic in library.skipped
    ]

    # Meta benchmarks always cover the full validated corpus so that a
    # partial regeneration (--only) never shifts every other deck's math.
    variants = {}
    decks_by_fingerprint = {}
    for deck, _, path, stem in library.entries:
        fingerprint = deck_content_fingerprint(deck)
        variants[fingerprint] = build_deck_variant_profile(
            deck,
            cards,
            deck_fingerprint=fingerprint,
        )
        decks_by_fingerprint[fingerprint] = (deck, path, stem)
    meta = build_meta_benchmarks(variants, cards)

    only = set(args.only or ())
    files: dict[str, str] = {}
    manifest_entries: list[dict[str, object]] = []
    errors: list[dict[str, object]] = []
    definition_fingerprint = ""

    for fingerprint, (deck, path, stem) in sorted(
        decks_by_fingerprint.items(),
        key=lambda item: item[1][2],
    ):
        if only and stem not in only:
            continue
        display, slug = display_names.get(stem) or _fallback_display(stem)
        try:
            artifact = synthesize_deck_policy(
                deck,
                cards,
                deck_file=_relative_to_root(path),
                display_name=display,
                archetype_slug=slug,
                meta=meta,
                variant=variants[fingerprint],
            )
        except DeckPolicySynthesisError as exc:
            errors.append({"deck": stem, "error": str(exc)})
            continue
        problems = validate_plan_graph(artifact.plan_graph)
        if problems:
            errors.append(
                {"deck": stem, "error": "; ".join(problems)}
            )
            continue
        definition_fingerprint = str(
            artifact.provenance["definition_fingerprint"]
        )
        payload = artifact_to_payload(artifact)
        files[f"{stem}.policy.json"] = (
            json.dumps(
                payload,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n"
        )
        files[f"{stem}.plan.md"] = render_plan_markdown(artifact, cards)
        primary_ids = sorted(
            entry["card_id"]
            for entry in artifact.analysis["attackers"]
            if entry["tier"] == "primary"
        )
        manifest_entries.append(
            {
                "deck_fingerprint": fingerprint,
                "policy_file": f"{stem}.policy.json",
                "plan_file": f"{stem}.plan.md",
                "deck_file": _relative_to_root(path),
                "archetype_display_name": display,
                "primary_attacker_ids": primary_ids,
                "go_first": artifact.profile.go_first,
                "path_count": len(artifact.plan_graph.paths),
            }
        )

    if not only:
        manifest = build_policy_manifest(
            manifest_entries,
            definition_fingerprint=definition_fingerprint,
            meta=meta,
        )
        files["manifest.json"] = (
            json.dumps(
                manifest,
                indent=2,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n"
        )

    return {
        "files": files,
        "skipped_decks": skipped,
        "errors": errors,
        "deck_count": len(manifest_entries),
    }


def _compare(out_dir: Path, files: dict[str, str]) -> dict[str, list[str]]:
    changed: list[str] = []
    missing: list[str] = []
    for name, content in sorted(files.items()):
        on_disk = out_dir / name
        if not on_disk.is_file():
            missing.append(name)
            continue
        existing = on_disk.read_text(encoding="utf-8")
        if name.endswith(".json"):
            try:
                same = json.loads(existing) == json.loads(content)
            except ValueError:
                same = False
        else:
            same = existing == content
        if not same:
            changed.append(name)
    known = set(files)
    extra = sorted(
        path.name
        for pattern in ("*.policy.json", "*.plan.md", "manifest.json")
        for path in out_dir.glob(pattern)
        if path.name not in known
    )
    return {"changed": changed, "missing": missing, "extra": extra}


def main() -> None:
    parser = argparse.ArgumentParser(
        description=(
            "Generate or check per-deck strategy policy artifacts "
            "(policy.json + plan.md per deck, plus manifest.json)."
        )
    )
    parser.add_argument(
        "--cards",
        type=Path,
        default=ROOT / "data" / "EN_Card_Data.csv",
    )
    parser.add_argument(
        "--decks",
        type=Path,
        default=ROOT / "configs" / "decks" / "tournaments",
        help="Directory of deck CSVs (globbed as *.csv).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "configs" / "policies" / "tournaments",
    )
    parser.add_argument(
        "--only",
        action="append",
        default=None,
        metavar="STEM",
        help=(
            "Limit output to these deck stems (repeatable). The manifest is "
            "skipped in --only mode so partial runs never truncate it."
        ),
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Re-derive in memory and diff against --out without writing.",
    )
    args = parser.parse_args()

    result = _render_files(args)
    files: dict[str, str] = result["files"]
    out_dir = args.out.resolve()

    payload: dict[str, object] = {
        "out": _relative_to_root(out_dir),
        "deck_count": result["deck_count"],
        "file_count": len(files),
        "skipped_decks": result["skipped_decks"],
        "errors": result["errors"],
    }

    if args.check:
        diff = _compare(out_dir, files)
        drift = bool(diff["changed"] or diff["missing"] or diff["extra"])
        payload["status"] = "drift" if drift else "ok"
        payload["diff"] = diff
        print(json.dumps(payload, indent=2))
        if drift or result["errors"]:
            raise SystemExit(1)
        return

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, content in sorted(files.items()):
        (out_dir / name).write_text(content, encoding="utf-8")
    payload["status"] = "written"
    print(json.dumps(payload, indent=2))
    if result["errors"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
