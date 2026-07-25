# Extracted from andreluizbarbosa__andrehlb-beginner-guide-from-deck-list-to-first.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 1]
# This Python 3 environment comes with many helpful analytics libraries installed
# It is defined by the kaggle/python Docker image: https://github.com/kaggle/docker-python
# For example, here's several helpful packages to load

import numpy as np # linear algebra
import pandas as pd # data processing, CSV file I/O (e.g. pd.read_csv)

# Input data files are available in the read-only "../input/" directory
# For example, running this (by clicking run or pressing Shift+Enter) will list all files under the input directory

import os
for dirname, _, filenames in os.walk('/kaggle/input'):
    for filename in filenames:
        print(os.path.join(dirname, filename))

# You can write up to 20GB to the current directory (/kaggle/working/) that gets preserved as output when you create a version using "Save & Run All" 
# You can also write temporary files to /kaggle/temp/, but they won't be saved outside of the current session

# Use the kagglehub client library to attach Kaggle resources like competitions, datasets, and models to your session
# Learn more about kagglehub: https://github.com/Kaggle/kagglehub/blob/main/README.md

import kagglehub
# kagglehub.dataset_download('<owner>/<dataset-slug>')

# %% [notebook cell 3]
from pathlib import Path
import csv
import tarfile
import shutil

COMPETITION_INPUT = Path("/kaggle/input/competitions/pokemon-tcg-ai-battle")
SAMPLE_SUBMISSION = COMPETITION_INPUT / "sample_submission" / "sample_submission"

WORKDIR = Path("/kaggle/working")
SUBMISSION_DIR = WORKDIR / "submission_build"

SUBMISSION_DIR.mkdir(parents=True, exist_ok=True)

required_paths = {
    "English card data": COMPETITION_INPUT / "EN_Card_Data.csv",
    "Japanese card data": COMPETITION_INPUT / "JP_Card_Data.csv",
    "Sample deck": SAMPLE_SUBMISSION / "deck.csv",
    "Sample agent": SAMPLE_SUBMISSION / "main.py",
    "cg directory": SAMPLE_SUBMISSION / "cg",
}

for name, path in required_paths.items():
    status = "OK" if path.exists() else "MISSING"
    print(f"{name}: {status} -> {path}")

# %% [notebook cell 5]
# Copy the official sample submission files into the working submission folder

sample_deck = SAMPLE_SUBMISSION / "deck.csv"
sample_agent = SAMPLE_SUBMISSION / "main.py"
sample_cg = SAMPLE_SUBMISSION / "cg"

target_deck = SUBMISSION_DIR / "deck.csv"
target_agent = SUBMISSION_DIR / "main.py"
target_cg = SUBMISSION_DIR / "cg"

shutil.copy2(sample_deck, target_deck)
shutil.copy2(sample_agent, target_agent)

if target_cg.exists():
    shutil.rmtree(target_cg)

shutil.copytree(sample_cg, target_cg)

print("Sample submission files copied successfully.")
print(f"deck.csv -> {target_deck}")
print(f"main.py -> {target_agent}")
print(f"cg/ -> {target_cg}")

# %% [notebook cell 6]
# Validate copied submission structure without printing card IDs

with target_deck.open("r", newline="") as f:
    deck_rows = list(csv.reader(f))

deck_size = len(deck_rows)

print(f"Deck size: {deck_size}")

if deck_size != 60:
    raise ValueError(f"Invalid deck size. Expected 60 cards, found {deck_size}.")

if not target_agent.exists():
    raise FileNotFoundError("main.py was not found in the submission folder.")

if not target_cg.exists() or not target_cg.is_dir():
    raise FileNotFoundError("cg/ directory was not found in the submission folder.")

print("Validation passed.")
print("The baseline submission structure is ready for packaging.")

# %% [notebook cell 7]
# Package the baseline submission as submission.tar.gz

submission_tar_path = WORKDIR / "submission.tar.gz"

if submission_tar_path.exists():
    submission_tar_path.unlink()

with tarfile.open(submission_tar_path, "w:gz") as tar:
    tar.add(target_agent, arcname="main.py")
    tar.add(target_deck, arcname="deck.csv")
    tar.add(target_cg, arcname="cg")

print(f"Submission package created: {submission_tar_path}")

# %% [notebook cell 8]
# Verify submission package contents

with tarfile.open(submission_tar_path, "r:gz") as tar:
    members = tar.getnames()

for member in members:
    print(member)

# %% [notebook cell 9]
# Final structural validation before committing the notebook

required_members = {
    "main.py",
    "deck.csv",
    "cg/__init__.py",
    "cg/api.py",
    "cg/game.py",
    "cg/sim.py",
    "cg/utils.py",
}

with tarfile.open(submission_tar_path, "r:gz") as tar:
    members = set(tar.getnames())

missing_members = required_members - members

if missing_members:
    raise FileNotFoundError(f"Missing required files in submission package: {missing_members}")

if any(member.startswith("submission_build/") for member in members):
    raise ValueError("Invalid package: files are nested inside submission_build/.")

print("Final validation passed.")
print("submission.tar.gz is structurally ready.")
