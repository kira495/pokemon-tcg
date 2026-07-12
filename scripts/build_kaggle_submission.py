"""Build Kaggle CABT submission bundles (profile-based).

Profiles:
* ``v1_dragapult``  — the frozen lexicographic v1 agent (unchanged behavior).
* ``linear_lucario`` — the EXPERIMENTAL hybrid learned/v1 agent: model
  artifact + deployment manifest + feature-set manifest + hybrid entrypoint.

Bundle readiness ("builds, validates, is fresh") is independent of model
status: an experimental model may be packaged and self-tested. The bundled
model's lifecycle status is printed at build time; "recommended competition
policy" additionally requires status >= candidate.

Every build runs a freshness check (staged bundle == sources byte-for-byte);
``--check`` verifies without rebuilding.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
import tarfile
from dataclasses import dataclass, field
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
PACKAGE_SOURCE = ROOT / "src" / "pokemon_tcg_ai"
CARD_DB_SOURCE = ROOT / "data" / "EN_Card_Data.csv"
V1_FEATURE_SOURCES = (
    ROOT / "configs" / "features" / "v1_state.txt",
    ROOT / "configs" / "features" / "v1_action.txt",
)


@dataclass(frozen=True)
class Profile:
    name: str
    submission_dir: Path
    deck_source: Path
    archive_path: Path
    feature_sources: tuple[Path, ...] = V1_FEATURE_SOURCES
    # Learned-policy extras (None for pure-v1 bundles).
    model_artifact: Path | None = None
    deploy_manifest: Path | None = None
    experiment_record: Path | None = None
    feature_manifest_dir: Path | None = None
    extra_archive_entries: tuple[str, ...] = ()


PROFILES = {
    "v1_dragapult": Profile(
        name="v1_dragapult",
        submission_dir=ROOT / "submissions" / "v1_dragapult_ex",
        deck_source=ROOT / "configs" / "decks" / "dragapult_ex.csv",
        archive_path=ROOT / "submissions" / "submission.tar.gz",
    ),
    "linear_lucario": Profile(
        name="linear_lucario",
        submission_dir=ROOT / "submissions" / "linear_lucario",
        deck_source=ROOT / "kaggle_agents" / "mega_lucario_ex" / "deck.csv",
        archive_path=ROOT / "submissions" / "linear_lucario.tar.gz",
        model_artifact=ROOT / "models" / "teacher_lucario.policy.json",
        deploy_manifest=ROOT / "models" / "teacher_lucario.deploy.json",
        experiment_record=ROOT / "models" / "teacher_lucario.experiment.json",
        feature_manifest_dir=ROOT / "configs" / "features" / "manifests",
        extra_archive_entries=("model",),
    ),
}


def _ensure_exists(path: Path) -> None:
    if not path.exists():
        raise FileNotFoundError(path)


def _iter_files(base: Path):
    for path in sorted(base.rglob("*")):
        if path.is_dir() or "__pycache__" in path.parts or path.suffix == ".pyc":
            continue
        yield path.relative_to(base)


def _clean_generated(out_dir: Path) -> None:
    for path in (
        out_dir / "__pycache__",
        out_dir / "pokemon_tcg_ai",
        out_dir / "configs",
        out_dir / "data",
        out_dir / "model",
    ):
        if path.exists():
            shutil.rmtree(path)
    if (out_dir / "deck.csv").exists():
        (out_dir / "deck.csv").unlink()


def _copy_inputs(profile: Profile) -> None:
    out_dir = profile.submission_dir
    shutil.copytree(
        PACKAGE_SOURCE,
        out_dir / "pokemon_tcg_ai",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
    )
    shutil.copy2(profile.deck_source, out_dir / "deck.csv")

    (out_dir / "data").mkdir(parents=True, exist_ok=True)
    shutil.copy2(CARD_DB_SOURCE, out_dir / "data" / "EN_Card_Data.csv")

    features_dir = out_dir / "configs" / "features"
    features_dir.mkdir(parents=True, exist_ok=True)
    for source in profile.feature_sources:
        shutil.copy2(source, features_dir / source.name)

    if profile.model_artifact is not None:
        model_dir = out_dir / "model"
        model_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(profile.model_artifact, model_dir / "model.policy.json")
        # Deploy manifest is regenerable: rewrite the artifact reference to
        # the bundle-local name (hash unchanged — same immutable artifact).
        deploy = json.loads(profile.deploy_manifest.read_text(encoding="utf-8"))
        deploy["model_artifact"] = "model.policy.json"
        (model_dir / "model.deploy.json").write_text(
            json.dumps(deploy, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        if profile.experiment_record and profile.experiment_record.exists():
            shutil.copy2(profile.experiment_record, model_dir / "model.experiment.json")
        # Bundle the exact feature-set manifest the artifact was trained under.
        artifact = json.loads(profile.model_artifact.read_text(encoding="utf-8"))
        set_id = artifact["feature_set_id"]
        manifests_dir = out_dir / "configs" / "features" / "manifests"
        manifests_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(profile.feature_manifest_dir / f"{set_id}.json", manifests_dir / f"{set_id}.json")
        index = {artifact.get("name", "model"): set_id}
        (manifests_dir / "index.json").write_text(
            json.dumps(index, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )


def _validate_submission(profile: Profile) -> None:
    out_dir = profile.submission_dir
    if str(ROOT / "src") not in sys.path:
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
    if profile.model_artifact is not None:
        from pokemon_tcg_ai.feature_schema import load_manifest
        from pokemon_tcg_ai.policies import load_deploy_manifest, load_policy

        deploy, artifact_path = load_deploy_manifest(out_dir / "model" / "model.deploy.json")
        policy = load_policy(artifact_path)
        artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
        manifest, set_id = load_manifest(
            out_dir / "configs" / "features" / "manifests", artifact["feature_set_id"]
        )
        if set_id != artifact["feature_set_id"]:
            raise RuntimeError("bundled feature manifest does not match the artifact")
        status = "unknown"
        record = out_dir / "model" / "model.experiment.json"
        if record.exists():
            status = json.loads(record.read_text(encoding="utf-8")).get("status", "unknown")
        print(f"bundled model status: {status} (bundle readiness != recommendation; "
              f"'recommended competition policy' requires status >= candidate)")


def _write_archive(profile: Profile) -> None:
    archive = profile.archive_path
    archive.parent.mkdir(parents=True, exist_ok=True)
    if archive.exists():
        archive.unlink()
    entries = ("main.py", "deck.csv", "pokemon_tcg_ai", "configs", "data",
               *profile.extra_archive_entries)
    with tarfile.open(archive, "w:gz") as tar:
        for entry in entries:
            tar.add(profile.submission_dir / entry, arcname=entry)


def check_freshness(profile: Profile) -> list[str]:
    """Staged bundle must match sources byte-for-byte."""
    out_dir = profile.submission_dir
    problems: list[str] = []

    staged_pkg = out_dir / "pokemon_tcg_ai"
    src_files = set(_iter_files(PACKAGE_SOURCE))
    staged_files = set(_iter_files(staged_pkg)) if staged_pkg.exists() else set()
    for missing in sorted(src_files - staged_files):
        problems.append(f"missing from bundle: pokemon_tcg_ai/{missing}")
    for extra in sorted(staged_files - src_files):
        problems.append(f"stale extra file in bundle: pokemon_tcg_ai/{extra}")
    for shared in sorted(src_files & staged_files):
        if (PACKAGE_SOURCE / shared).read_bytes() != (staged_pkg / shared).read_bytes():
            problems.append(f"bundle differs from src: pokemon_tcg_ai/{shared}")

    pairs = [
        (profile.deck_source, out_dir / "deck.csv"),
        (CARD_DB_SOURCE, out_dir / "data" / "EN_Card_Data.csv"),
        *((s, out_dir / "configs" / "features" / s.name) for s in profile.feature_sources),
    ]
    if profile.model_artifact is not None:
        pairs.append((profile.model_artifact, out_dir / "model" / "model.policy.json"))
    for source, staged in pairs:
        if not staged.exists():
            problems.append(f"missing from bundle: {staged.relative_to(out_dir)}")
        elif source.read_bytes() != staged.read_bytes():
            problems.append(f"bundle differs from source: {staged.relative_to(out_dir)}")
    return problems


def build_submission(profile: Profile) -> None:
    required = [PACKAGE_SOURCE, profile.deck_source, CARD_DB_SOURCE,
                profile.submission_dir / "main.py", *profile.feature_sources]
    if profile.model_artifact is not None:
        required += [profile.model_artifact, profile.deploy_manifest]
    for path in required:
        _ensure_exists(path)

    profile.submission_dir.mkdir(parents=True, exist_ok=True)
    _clean_generated(profile.submission_dir)
    _copy_inputs(profile)
    _validate_submission(profile)
    problems = check_freshness(profile)
    if problems:
        raise RuntimeError("bundle not fresh after build: " + "; ".join(problems))
    _write_archive(profile)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--profile", choices=sorted(PROFILES), default="v1_dragapult")
    parser.add_argument("--check", action="store_true",
                        help="Only verify the staged bundle matches sources; do not rebuild.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    profile = PROFILES[args.profile]
    if args.check:
        problems = check_freshness(profile)
        if problems:
            for problem in problems:
                print(f"DRIFT: {problem}", file=sys.stderr)
            raise SystemExit(1)
        print(f"bundle is fresh: {profile.submission_dir}")
        return
    build_submission(profile)
    print(f"staged submission: {profile.submission_dir}")
    print(f"wrote archive: {profile.archive_path}")


if __name__ == "__main__":
    main()
