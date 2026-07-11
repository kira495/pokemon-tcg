from __future__ import annotations

import argparse
import shutil
import sys
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ROOT / "submissions" / "v1_dragapult_ex"
ARCHIVE_PATH = ROOT / "submissions" / "submission.tar.gz"
PACKAGE_SOURCE = ROOT / "src" / "pokemon_tcg_ai"
DECK_SOURCE = ROOT / "configs" / "decks" / "dragapult_ex.csv"
CARD_DB_SOURCE = ROOT / "data" / "EN_Card_Data.csv"
FEATURE_SOURCES = (
    ROOT / "configs" / "features" / "v1_state.txt",
    ROOT / "configs" / "features" / "v1_action.txt",
)
ENTRYPOINT_SOURCE = SUBMISSION_DIR / "main.py"


def _ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def _copy_package(out_dir: Path) -> None:
    target = out_dir / "pokemon_tcg_ai"
    shutil.copytree(
        PACKAGE_SOURCE,
        target,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def _clean_generated(out_dir: Path) -> None:
    for path in (
        out_dir / "__pycache__",
        out_dir / "pokemon_tcg_ai",
        out_dir / "configs",
        out_dir / "data",
    ):
        if path.exists():
            shutil.rmtree(path)
    for path in (out_dir / "deck.csv",):
        if path.exists():
            path.unlink()


def _copy_inputs(out_dir: Path) -> None:
    entrypoint_target = out_dir / "main.py"
    if ENTRYPOINT_SOURCE.resolve() != entrypoint_target.resolve():
        shutil.copy2(ENTRYPOINT_SOURCE, entrypoint_target)

    shutil.copy2(DECK_SOURCE, out_dir / "deck.csv")

    data_dir = out_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    shutil.copy2(CARD_DB_SOURCE, data_dir / "EN_Card_Data.csv")

    features_dir = out_dir / "configs" / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    for source in FEATURE_SOURCES:
        shutil.copy2(source, features_dir / source.name)


def _validate_submission(out_dir: Path) -> None:
    sys.path.insert(0, str(ROOT / "src"))
    from pokemon_tcg_ai.card_db import load_card_db
    from pokemon_tcg_ai.decks import load_deck, validate_deck
    from pokemon_tcg_ai.features_registry import load_vector_spec

    cards = load_card_db(out_dir / "data" / "EN_Card_Data.csv")
    deck = load_deck(out_dir / "deck.csv")
    errors = validate_deck(deck, cards)
    if errors:
        raise RuntimeError("; ".join(errors))
    load_vector_spec(
        out_dir / "configs" / "features" / "v1_state.txt",
        out_dir / "configs" / "features" / "v1_action.txt",
    )


def _write_archive(out_dir: Path, archive_path: Path) -> None:
    archive_path.parent.mkdir(parents=True, exist_ok=True)
    if archive_path.exists():
        archive_path.unlink()

    entries = (
        "main.py",
        "deck.csv",
        "pokemon_tcg_ai",
        "configs",
        "data",
    )
    with tarfile.open(archive_path, "w:gz") as tar:
        for entry in entries:
            tar.add(out_dir / entry, arcname=entry)


def _iter_package_files(base: Path):
    for path in sorted(base.rglob("*")):
        if path.is_dir():
            continue
        if "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        yield path.relative_to(base)


def check_freshness(out_dir: Path) -> list[str]:
    """Compare the staged bundle against its sources; return drift messages.

    Guards against the bundle silently diverging from src/ (the pre-v1 bundle
    had exactly this drift). Compared: the vendored package, feature files,
    deck, and card DB.
    """
    problems: list[str] = []

    staged_pkg = out_dir / "pokemon_tcg_ai"
    src_files = set(_iter_package_files(PACKAGE_SOURCE))
    staged_files = set(_iter_package_files(staged_pkg)) if staged_pkg.exists() else set()
    for missing in sorted(src_files - staged_files):
        problems.append(f"missing from bundle: pokemon_tcg_ai/{missing}")
    for extra in sorted(staged_files - src_files):
        problems.append(f"stale extra file in bundle: pokemon_tcg_ai/{extra}")
    for shared in sorted(src_files & staged_files):
        if (PACKAGE_SOURCE / shared).read_bytes() != (staged_pkg / shared).read_bytes():
            problems.append(f"bundle differs from src: pokemon_tcg_ai/{shared}")

    pairs = [
        (DECK_SOURCE, out_dir / "deck.csv"),
        (CARD_DB_SOURCE, out_dir / "data" / "EN_Card_Data.csv"),
        *((source, out_dir / "configs" / "features" / source.name) for source in FEATURE_SOURCES),
    ]
    for source, staged in pairs:
        if not staged.exists():
            problems.append(f"missing from bundle: {staged.relative_to(out_dir)}")
        elif source.read_bytes() != staged.read_bytes():
            problems.append(f"bundle differs from source: {staged.relative_to(out_dir)}")
    return problems


def build_submission(out_dir: Path, archive_path: Path) -> None:
    required = (PACKAGE_SOURCE, DECK_SOURCE, CARD_DB_SOURCE, ENTRYPOINT_SOURCE, *FEATURE_SOURCES)
    for path in required:
        _ensure_exists(path)

    out_dir.mkdir(parents=True, exist_ok=True)
    _clean_generated(out_dir)
    _copy_package(out_dir)
    _copy_inputs(out_dir)
    _validate_submission(out_dir)
    problems = check_freshness(out_dir)
    if problems:
        raise RuntimeError("bundle not fresh after build: " + "; ".join(problems))
    _write_archive(out_dir, archive_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build the Kaggle CABT Dragapult submission bundle.")
    parser.add_argument("--out-dir", type=Path, default=SUBMISSION_DIR)
    parser.add_argument("--archive", type=Path, default=ARCHIVE_PATH)
    parser.add_argument(
        "--check",
        action="store_true",
        help="Only verify the staged bundle matches src/ and inputs; do not rebuild.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.check:
        problems = check_freshness(args.out_dir)
        if problems:
            for problem in problems:
                print(f"DRIFT: {problem}", file=sys.stderr)
            raise SystemExit(1)
        print(f"bundle is fresh: {args.out_dir}")
        return
    build_submission(args.out_dir, args.archive)
    print(f"staged submission: {args.out_dir}")
    print(f"wrote archive: {args.archive}")


if __name__ == "__main__":
    main()
