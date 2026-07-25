# Extracted from makimakiai__pokemon-tcg-ai-battle-field-replay-viewer.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
from pathlib import Path
import importlib.util
import json
import sys

ASSET_DIR = Path("/kaggle/input/ptcg-field-replay-viewer-assets")
WORK_DIR = Path("/kaggle/working/ptcg-field-replay-viewer")
WORK_DIR.mkdir(parents=True, exist_ok=True)

payload_path = ASSET_DIR / "replay_80413578_payload_for_mp4.json"
renderer_path = ASSET_DIR / "render_matchup_mp4.py"

spec = importlib.util.spec_from_file_location("render_matchup_mp4", renderer_path)
renderer = importlib.util.module_from_spec(spec)
sys.modules["render_matchup_mp4"] = renderer
spec.loader.exec_module(renderer)

# %% [notebook cell 5]
try:
    import fitz  # PyMuPDF, used for the official Card_ID PDF.
except ImportError:
    import subprocess
    subprocess.check_call([sys.executable, "-m", "pip", "install", "-q", "pymupdf"])

from IPython.display import Image, display

manifest_path = renderer.extract_official_card_images_for_payload(
    payload_path,
    WORK_DIR / "official_card_images",
    language="ja",
)
renderer.load_card_images(manifest_path)

payload = json.loads(payload_path.read_text())
game = next(g for g in payload["games"] if int(g["gameId"]) == 80413578)
frame_index = min(17, len(game["frames"]) - 1)
image = renderer.draw_frame_notebook_ui(
    payload,
    game,
    game["frames"][frame_index],
    frame_index,
    len(game["frames"]),
)

output_path = WORK_DIR / "ptcg-field-replay-viewer-overview.png"
image.save(output_path, optimize=True)
display(Image(filename=str(output_path), width=360))
print(f"generated: {output_path}")
print(f"official card images: {manifest_path}")
