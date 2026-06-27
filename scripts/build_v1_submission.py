from __future__ import annotations

import shutil
import tarfile
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
SUBMISSION_DIR = ROOT / "submissions" / "v1_policy"
SUBMISSION_DECK = ROOT / "configs" / "decks" / "charizard_fire.csv"


def copytree_clean(src: Path, dst: Path) -> None:
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(
        src,
        dst,
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )


def main() -> None:
    SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)
    copytree_clean(ROOT / "src" / "pokemon_tcg_ai", SUBMISSION_DIR / "pokemon_tcg_ai")
    shutil.copy2(SUBMISSION_DECK, SUBMISSION_DIR / "deck.csv")
    shutil.copy2(ROOT / "data" / "EN_Card_Data.csv", SUBMISSION_DIR / "EN_Card_Data.csv")

    archive_path = SUBMISSION_DIR / "submission.tar.gz"
    with tarfile.open(archive_path, "w:gz") as tar:
        for name in ("main.py", "deck.csv", "EN_Card_Data.csv", "pokemon_tcg_ai"):
            tar.add(SUBMISSION_DIR / name, arcname=name)

    print(f"Wrote {archive_path}")


if __name__ == "__main__":
    main()
