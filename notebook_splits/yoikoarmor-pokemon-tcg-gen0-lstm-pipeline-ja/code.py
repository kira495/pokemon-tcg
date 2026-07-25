# Extracted from yoikoarmor__pokemon-tcg-gen0-lstm-pipeline-ja.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
from IPython.display import SVG, display

def pipeline_svg() -> str:
    width = 920
    height = 940

    main_nodes = [
        ("Public Episode JSON", 250, 45, 220, 54),
        ("Schema Validation", 260, 125, 200, 54),
        ("JSON Cleansing", 270, 205, 180, 54),
        ("A/B Perspective Conversion", 220, 285, 280, 54),
        ("Match-level Split", 255, 365, 210, 54),
        ("Recency / Quality Weighting", 215, 445, 290, 54),
        ("Feature Cache", 275, 525, 170, 54),
        ("Behavior Cloning Teacher", 225, 605, 270, 54),
        ("Gen0 Residual LSTM", 235, 710, 250, 58),
        ("Submission Package", 235, 820, 250, 58),
    ]

    side_nodes = [
        ("Belief / MCTS / Gen1", 560, 710, 250, 58),
        ("Research branch only", 575, 820, 220, 48),
    ]

    safety_nodes = [
        ("Ver58 fallback", 55, 800, 150, 42),
        ("Tactical overlay", 55, 850, 150, 42),
        ("Cubchoo guard", 55, 900, 150, 42),
    ]

    def rect(label, x, y, w, h, fill="#303030", stroke="#555", text="#f4f4f4"):
        return (
            f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="1.4"/>'
            f'<text x="{x + w/2}" y="{y + h/2 + 5}" text-anchor="middle" '
            f'font-size="14" fill="{text}" font-family="Arial, sans-serif">{label}</text>'
        )

    def arrow(x1, y1, x2, y2, dashed=False):
        dash = 'stroke-dasharray="4 4"' if dashed else ""
        return (
            f'<line x1="{x1}" y1="{y1}" x2="{x2}" y2="{y2}" '
            f'stroke="#9a9a9a" stroke-width="1.4" {dash} marker-end="url(#arrow)"/>'
        )

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">',
        '<defs><marker id="arrow" markerWidth="10" markerHeight="10" refX="8" refY="3" orient="auto" markerUnits="strokeWidth"><path d="M0,0 L0,6 L8,3 z" fill="#9a9a9a"/></marker></defs>',
        '<rect width="100%" height="100%" fill="#171717"/>',
        '<text x="40" y="28" font-size="18" fill="#f4f4f4" font-weight="700" font-family="Arial, sans-serif">Training Pipeline Overview</text>',
        '<text x="40" y="920" font-size="13" fill="#cfcfcf" font-family="Arial, sans-serif">Notebook reproduces: artifact validation, deck check, loader check, and submission.tar.gz packaging.</text>',
    ]

    for label, x, y, w, h in main_nodes:
        fill = "#3a3a3a" if label != "Gen0 Residual LSTM" else "#415164"
        parts.append(rect(label, x, y, w, h, fill=fill))

    for idx in range(len(main_nodes) - 1):
        _, x, y, w, h = main_nodes[idx]
        _, nx, ny, nw, _ = main_nodes[idx + 1]
        parts.append(arrow(x + w / 2, y + h, nx + nw / 2, ny))

    for label, x, y, w, h in side_nodes:
        parts.append(rect(label, x, y, w, h, fill="#463f52", stroke="#6b5d7e"))
    parts.append(arrow(485, 739, 560, 739, dashed=True))
    parts.append(arrow(685, 768, 685, 820, dashed=True))

    for label, x, y, w, h in safety_nodes:
        parts.append(rect(label, x, y, w, h, fill="#3e4b3e", stroke="#617661", text="#f2fff2"))
    parts.append(arrow(235, 849, 205, 821, dashed=True))
    parts.append(arrow(235, 849, 205, 871, dashed=True))
    parts.append(arrow(235, 849, 205, 921, dashed=True))

    parts.append('<text x="560" y="690" font-size="13" fill="#cfcfcf" font-family="Arial, sans-serif">not used in submitted inference</text>')
    parts.append('<text x="55" y="780" font-size="13" fill="#cfcfcf" font-family="Arial, sans-serif">narrow safety patches</text>')
    parts.append('</svg>')
    return "\n".join(parts)

display(SVG(pipeline_svg()))

# %% [notebook cell 8]
SEED = 101

import os
import random
import platform
from pathlib import Path

import numpy as np

try:
    import torch
except Exception as e:
    torch = None
    print("Torch import failed:", repr(e))

random.seed(SEED)
np.random.seed(SEED)

if torch is not None:
    torch.manual_seed(SEED)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

RUN_FULL_TRAINING = False
RUN_ENGINE_SMOKE = False
RUN_LARGE_EVALUATION = False

checks = {}

print("Seed:", SEED)
print("Python:", platform.python_version())
print("Platform:", platform.platform())
if torch is not None:
    print("Torch:", torch.__version__)
    print("CUDA available:", torch.cuda.is_available())
print("Working directory:", Path.cwd())
print("/kaggle/input exists:", Path("/kaggle/input").exists())
if Path("/kaggle/input").exists():
    print("Input datasets:")
    for p in sorted(Path("/kaggle/input").iterdir()):
        print("-", p.name)

# %% [notebook cell 11]
from pathlib import Path
import json
import hashlib

ARTIFACT_ROOT = Path("/kaggle/input/pokemon-tcg-gen0-lstm-cubchoo-agent")

def required_paths(root: Path):
    return [
        root / "checkpoint" / "policy.pt",
        root / "deck" / "lucario_v61_rank2.csv",
        root / "source" / "main.py",
    ]

def has_required_artifacts(root: Path) -> bool:
    return all(path.exists() for path in required_paths(root))

# Kaggle sometimes mounts an attached dataset under a title-derived name rather than
# the slug shown in metadata. Keep the documented path, then fall back to discovery.
if not has_required_artifacts(ARTIFACT_ROOT):
    candidates = []
    input_root = Path("/kaggle/input")
    if input_root.exists():
        for policy_path in input_root.rglob("checkpoint/policy.pt"):
            candidate_root = policy_path.parents[1]
            if has_required_artifacts(candidate_root):
                candidates.append(candidate_root)
    if candidates:
        ARTIFACT_ROOT = sorted(candidates, key=lambda x: len(str(x)))[0]
        print("Auto-detected ARTIFACT_ROOT:", ARTIFACT_ROOT)
    else:
        print("Could not auto-detect artifact root under /kaggle/input.")

required_files = required_paths(ARTIFACT_ROOT)

artifact_existence = {}
for path in required_files:
    artifact_existence[str(path)] = path.exists()
    print(path, "exists =", path.exists())

checks["Required artifacts exist"] = "PASS" if all(artifact_existence.values()) else "FAIL"
assert all(artifact_existence.values()), "Missing one or more required artifacts. Check ARTIFACT_ROOT."

metadata_manifest = ARTIFACT_ROOT / "metadata" / "manifest.json"
if metadata_manifest.exists():
    print("\nmetadata/manifest.json:")
    manifest = json.loads(metadata_manifest.read_text(encoding="utf-8"))
    print(json.dumps(manifest, indent=2, ensure_ascii=False)[:4000])
else:
    print("\nmetadata/manifest.json not found. This is optional.")

# %% [notebook cell 12]
def sha256_file(path: Path, chunk_size: int = 1 << 20) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        while True:
            chunk = f.read(chunk_size)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()

computed_hashes = {}
for path in required_files:
    digest = sha256_file(path)
    computed_hashes[path.relative_to(ARTIFACT_ROOT).as_posix()] = digest
    print(path.relative_to(ARTIFACT_ROOT).as_posix(), digest)

sha_ref_path = ARTIFACT_ROOT / "metadata" / "sha256sums.json"
if sha_ref_path.exists():
    ref = json.loads(sha_ref_path.read_text(encoding="utf-8"))
    print("\nReference hash file found:", sha_ref_path)
    for rel, digest in computed_hashes.items():
        expected = ref.get(rel) or ref.get(Path(rel).name)
        print(rel, "expected=", expected, "actual=", digest)
        assert expected is None or expected == digest, f"SHA256 mismatch: {rel}"
    checks["SHA256 computed"] = "PASS"
else:
    print("\nmetadata/sha256sums.json not found. Reference hash check is skipped; current hashes are shown above.")
    checks["SHA256 computed"] = "PASS"

# %% [notebook cell 18]
import shutil
import tarfile
from pathlib import Path

WORK = Path("/kaggle/working")
SUBMISSION_DIR = WORK / "submission"
archive_path = WORK / "submission.tar.gz"

if SUBMISSION_DIR.exists():
    shutil.rmtree(SUBMISSION_DIR)
SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

source_root = ARTIFACT_ROOT / "source"

def copy_tree_contents(src: Path, dst: Path) -> None:
    for item in sorted(src.iterdir()):
        target = dst / item.name
        if item.is_dir():
            if target.exists():
                shutil.rmtree(target)
            shutil.copytree(item, target)
        else:
            shutil.copy2(item, target)

copy_tree_contents(source_root, SUBMISSION_DIR)

# Copy canonical artifacts. Some agents expect root-level policy/deck, while others use model/.
shutil.copy2(ARTIFACT_ROOT / "checkpoint" / "policy.pt", SUBMISSION_DIR / "policy.pt")
(SUBMISSION_DIR / "model").mkdir(exist_ok=True)
shutil.copy2(ARTIFACT_ROOT / "checkpoint" / "policy.pt", SUBMISSION_DIR / "model" / "policy.pt")

shutil.copy2(ARTIFACT_ROOT / "deck" / "lucario_v61_rank2.csv", SUBMISSION_DIR / "deck.csv")
shutil.copy2(ARTIFACT_ROOT / "deck" / "lucario_v61_rank2.csv", SUBMISSION_DIR / "lucario_v61_rank2.csv")

print("Submission files:")
for p in sorted(SUBMISSION_DIR.rglob("*")):
    if p.is_file():
        print(p.relative_to(SUBMISSION_DIR), p.stat().st_size)

if archive_path.exists():
    archive_path.unlink()

with tarfile.open(archive_path, "w:gz") as tar:
    for p in sorted(SUBMISSION_DIR.rglob("*")):
        tar.add(p, arcname=str(p.relative_to(SUBMISSION_DIR)))

print("\nCreated:", archive_path)
print("Size:", archive_path.stat().st_size, "bytes")
print("SHA256:", sha256_file(archive_path))
checks["Submission archive created"] = "PASS" if archive_path.exists() else "FAIL"

# %% [notebook cell 20]
import ast

main_py = SUBMISSION_DIR / "main.py"
assert main_py.exists(), "main.py is missing in submission package."

tree = ast.parse(main_py.read_text(encoding="utf-8"))

top_level_callables = []
for node in tree.body:
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
        top_level_callables.append(node.name)

print("Top-level callables:", top_level_callables)
assert top_level_callables, "No top-level callable found."
assert "agent" in top_level_callables, "main.py must define agent."
assert top_level_callables[-1] == "agent", (
    "Kaggle simulation loader may call the last callable. "
    "The final top-level callable must be agent."
)
checks['"agent" last top-level callable'] = "PASS"

# %% [notebook cell 22]
import pandas as pd

deck_path = SUBMISSION_DIR / "lucario_v61_rank2.csv"

def read_deck_csv_flexible(path: Path):
    raw_no_header = pd.read_csv(path, header=None)
    if raw_no_header.shape[1] == 1:
        values = raw_no_header.iloc[:, 0].dropna().astype(str).str.strip()
        values = values[values != ""]
        return pd.DataFrame({"card_id": values}), int(len(values))

    raw_header = pd.read_csv(path)
    if "count" in raw_header.columns:
        return raw_header, int(raw_header["count"].sum())
    return raw_header, int(len(raw_header))

deck, total_cards = read_deck_csv_flexible(deck_path)

display(deck.head())
print(deck.shape)
print("Total cards:", total_cards)
assert total_cards == 60, f"Deck must contain 60 cards, got {total_cards}"

text = deck_path.read_text(encoding="utf-8", errors="ignore")
assert "F:\\" not in text
assert "C:\\Users" not in text
assert "kaggle.json" not in text

checks["Deck length 60"] = "PASS"

# %% [notebook cell 24]
TEXT_SUFFIXES = {".py", ".json", ".yaml", ".yml", ".txt", ".md", ".csv"}

bad_patterns = [
    "F:\\",
    "E:\\",
    "C:\\Users",
    "kaggle.json",
    "KAGGLE_USERNAME",
    "KAGGLE_KEY",
    "requests.get(",
    "urllib.request",
    "http://",
    "https://",
]

hits = []
for path in sorted(SUBMISSION_DIR.rglob("*")):
    if not path.is_file() or path.suffix.lower() not in TEXT_SUFFIXES:
        continue
    source_text = path.read_text(encoding="utf-8", errors="ignore")
    for pattern in bad_patterns:
        if pattern in source_text:
            hits.append((str(path.relative_to(SUBMISSION_DIR)), pattern))

if hits:
    print("Potential source hygiene issues:")
    for rel, pattern in hits:
        print("-", rel, "contains", pattern)
else:
    print("No obvious source hygiene issue found.")

blocking_patterns = {"F:\\", "E:\\", "C:\\Users", "kaggle.json", "KAGGLE_USERNAME", "KAGGLE_KEY"}
blocking_hits = [h for h in hits if h[1] in blocking_patterns]
assert not blocking_hits, f"Blocking source hygiene issue found: {blocking_hits[:5]}"
checks["No obvious private paths"] = "PASS"

# %% [notebook cell 26]
import importlib.util
import sys

# Import from the isolated submission directory.
sys.path.insert(0, str(SUBMISSION_DIR))
spec = importlib.util.spec_from_file_location("submission_main", SUBMISSION_DIR / "main.py")
submission_main = importlib.util.module_from_spec(spec)
sys.modules["submission_main"] = submission_main
spec.loader.exec_module(submission_main)

assert hasattr(submission_main, "agent")
assert callable(submission_main.agent)
checks['"agent" callable'] = "PASS"
print("agent is callable")

# Lightweight deck-request smoke. Competition observations may differ by environment;
# this only checks that the package can return a 60-card deck through the public entrypoint.
try:
    deck_response = submission_main.agent({"select": None}, None)
    print("Deck response type:", type(deck_response).__name__)
    print("Deck response length:", len(deck_response) if hasattr(deck_response, "__len__") else "N/A")
except TypeError:
    deck_response = submission_main.agent({"select": None})
    print("Deck response type:", type(deck_response).__name__)
    print("Deck response length:", len(deck_response) if hasattr(deck_response, "__len__") else "N/A")

if RUN_ENGINE_SMOKE:
    print("RUN_ENGINE_SMOKE=True, but this public notebook does not bundle a full competition engine runner.")
    print("Use the official Kaggle evaluation environment or an explicitly provided local engine harness.")
    checks["Engine smoke test"] = "SKIPPED"
else:
    print("Engine smoke test skipped by default.")
    checks["Engine smoke test"] = "SKIPPED"

# %% [notebook cell 30]
# Ensure all expected report keys exist.
for key in [
    "Required artifacts exist",
    "SHA256 computed",
    "Deck length 60",
    '"agent" callable',
    '"agent" last top-level callable',
    "No obvious private paths",
    "Submission archive created",
    "Engine smoke test",
]:
    checks.setdefault(key, "NOT RUN")

report_rows = [{"Check": key, "Result": value} for key, value in checks.items()]
try:
    import pandas as pd
    display(pd.DataFrame(report_rows))
except Exception:
    for row in report_rows:
        print(f"{row['Check']}: {row['Result']}")

print("\nFinal archive:")
print("/kaggle/working/submission.tar.gz")
print("Exists:", archive_path.exists())
if archive_path.exists():
    print("Size:", archive_path.stat().st_size, "bytes")
    print("SHA256:", sha256_file(archive_path))
