# Extracted from ryoooooo__bilingual-pok-mon-card-search-image-preview.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]

from pathlib import Path
import shutil
import sys
from IPython.display import HTML, display

INPUT_ROOT = Path("/kaggle/input")
WORK_DIR = Path("/kaggle/working")


def find_dir_containing(required_paths):
    """
    Find a directory under /kaggle/input that contains all required files.
    """
    for d in INPUT_ROOT.rglob("*"):
        if d.is_dir() and all((d / p).exists() for p in required_paths):
            return d

    raise FileNotFoundError(
        "Required helper files were not found under /kaggle/input: "
        + ", ".join(required_paths)
    )


# Automatically detect the helper dataset directory.
HELPER_DIR = find_dir_containing([
    "pokemon_card_search_public_template.html",
    "build_public_search_assets.py",
])


# Copy helper files to /kaggle/working.
for name in [
    "pokemon_card_search_public_template.html",
    "build_public_search_assets.py",
]:
    shutil.copy(HELPER_DIR / name, WORK_DIR / name)


# Install PyMuPDF, which is required to render PDF pages as images.
# [IPython command] !{sys.executable} -m pip install -q PyMuPDF


# Generate searchable card data and card preview images
# from the official competition data.
# [IPython command] !python /kaggle/working/build_public_search_assets.py \
  --input-root /kaggle/input \
  --out /kaggle/working \
  --template /kaggle/working/pokemon_card_search_public_template.html \
  --dpi 100 \
  --quality 80


# Display a link to open the HTML search viewer.
display(HTML("""
<a href="pokemon_card_search.html" target="_blank" 
   style="font-size:18px; font-weight:bold;">
    Open Bilingual Pokémon Card Search
</a>
"""))
