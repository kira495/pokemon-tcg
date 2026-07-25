# Extracted from hmnshudhmn24__pok-mon-tcg-ai-battle-research-notebook.ipynb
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

# %% [notebook cell 2]
# ============================================================
# POKEMON TCG AI BATTLE CHALLENGE - MASTER EXPLORATION CELL
# ============================================================

import os
import sys
import pandas as pd
import numpy as np
from pathlib import Path

print("="*80)
print("POKEMON TCG AI BATTLE CHALLENGE")
print("="*80)

# ------------------------------------------------------------
# PATHS
# ------------------------------------------------------------

DATA_DIR = "/kaggle/input/competitions/pokemon-tcg-ai-battle"
SAMPLE_DIR = f"{DATA_DIR}/sample_submission"

print("\nDATA DIRECTORY:")
print(DATA_DIR)

# ------------------------------------------------------------
# SHOW ALL FILES
# ------------------------------------------------------------

print("\n" + "="*80)
print("COMPETITION FILES")
print("="*80)

for root, dirs, files in os.walk(DATA_DIR):
    for file in files:
        print(os.path.join(root, file))

# ------------------------------------------------------------
# LOAD CARD DATABASES
# ------------------------------------------------------------

print("\n" + "="*80)
print("LOADING CARD DATABASES")
print("="*80)

cards_en = pd.read_csv(f"{DATA_DIR}/EN_Card_Data.csv")
cards_jp = pd.read_csv(f"{DATA_DIR}/JP_Card_Data.csv")

print(f"English Cards Shape : {cards_en.shape}")
print(f"Japanese Cards Shape: {cards_jp.shape}")

# ------------------------------------------------------------
# CARD COLUMNS
# ------------------------------------------------------------

print("\n" + "="*80)
print("CARD DATA COLUMNS")
print("="*80)

for c in cards_en.columns:
    print(c)

# ------------------------------------------------------------
# CLEAN NUMERIC FEATURES
# ------------------------------------------------------------

for col in ["HP", "Damage"]:
    if col in cards_en.columns:
        cards_en[col] = pd.to_numeric(
            cards_en[col],
            errors="coerce"
        )

# ------------------------------------------------------------
# CREATE SIMPLE CARD POWER SCORE
# ------------------------------------------------------------

if "HP" in cards_en.columns and "Damage" in cards_en.columns:

    cards_en["PowerScore"] = (
        cards_en["HP"].fillna(0)*0.30 +
        cards_en["Damage"].fillna(0)*0.70
    )

    print("\n" + "="*80)
    print("TOP 20 POWERFUL CARDS")
    print("="*80)

    display(
        cards_en[
            ["Card Name","HP","Damage","PowerScore"]
        ]
        .sort_values("PowerScore",ascending=False)
        .head(20)
    )

# ------------------------------------------------------------
# LOAD SAMPLE SUBMISSION
# ------------------------------------------------------------

print("\n" + "="*80)
print("SAMPLE SUBMISSION FILES")
print("="*80)

for root, dirs, files in os.walk(SAMPLE_DIR):
    for file in files:
        print(os.path.join(root,file))

# ------------------------------------------------------------
# IMPORT SAMPLE PACKAGE
# ------------------------------------------------------------

sys.path.append(SAMPLE_DIR)

print("\nAttempting import...")

try:
    import cg
    print("✓ cg imported successfully")
except Exception as e:
    print("Import Error:",e)

# ------------------------------------------------------------
# READ IMPORTANT SOURCE FILES
# ------------------------------------------------------------

FILES_TO_READ = [
    "main.py",
    "cg/api.py",
    "cg/game.py",
    "cg/sim.py",
    "cg/utils.py"
]

for file in FILES_TO_READ:

    path = f"{SAMPLE_DIR}/{file}"

    print("\n")
    print("="*80)
    print(file)
    print("="*80)

    try:
        with open(path,"r",encoding="utf-8",errors="ignore") as f:
            content = f.read()

        print(content[:10000])

    except Exception as e:
        print("Could not read:",e)

# ------------------------------------------------------------
# LOAD DECK
# ------------------------------------------------------------

print("\n" + "="*80)
print("SAMPLE DECK")
print("="*80)

try:
    deck = pd.read_csv(
        f"{SAMPLE_DIR}/deck.csv",
        header=None
    )

    display(deck.head(100))

except Exception as e:
    print(e)

# ------------------------------------------------------------
# BASIC CARD ANALYTICS
# ------------------------------------------------------------

print("\n" + "="*80)
print("CARD TYPE DISTRIBUTION")
print("="*80)

for col in cards_en.columns:

    if "Type" in col or "Category" in col:

        try:
            print("\n",col)
            print(cards_en[col].value_counts().head(20))
        except:
            pass

# ------------------------------------------------------------
# BUILD LOOKUP TABLES
# ------------------------------------------------------------

print("\n" + "="*80)
print("BUILDING LOOKUP TABLES")
print("="*80)

card_lookup = {}

if "Card ID" in cards_en.columns:

    for _,row in cards_en.iterrows():
        card_lookup[row["Card ID"]] = row.to_dict()

print("Lookup Size:",len(card_lookup))

# ------------------------------------------------------------
# SIMPLE HEURISTIC SCORER
# ------------------------------------------------------------

def score_card(card):

    hp = card.get("HP",0)
    dmg = card.get("Damage",0)

    hp = 0 if pd.isna(hp) else hp
    dmg = 0 if pd.isna(dmg) else dmg

    return hp*0.3 + dmg*0.7

print("\nHeuristic card scorer ready")

# ------------------------------------------------------------
# COMPETITION READINESS CHECK
# ------------------------------------------------------------

print("\n" + "="*80)
print("READY FOR:")
print("="*80)

print("✓ Card Analysis")
print("✓ Deck Analysis")
print("✓ State Encoder Development")
print("✓ MCTS Development")
print("✓ PPO Training")
print("✓ Submission Packaging")

print("\nDONE")
