# Extracted from teisnestech__notebook2795f138d4.ipynb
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
import os
import shutil
import tarfile

# 1. Definer stier
INPUT_CG_DIR = "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/sample_submission/cg"
WORKING_DIR = "/kaggle/working"

# 2. Kopier hele den offisielle 'cg'-mappen til din working directory
OUTPUT_CG_DIR = os.path.join(WORKING_DIR, "cg")
if os.path.exists(OUTPUT_CG_DIR):
    shutil.rmtree(OUTPUT_CG_DIR)
shutil.copytree(INPUT_CG_DIR, OUTPUT_CG_DIR)
print("✅ Offisiell 'cg'-mappe kopiert.")

# 3. Sjekk at dine egne filer ligger i /kaggle/working
# (Sørg for at du har lastet opp main.py, legal_check.py og g13_oracle.json hit)
core_files = ["main.py", "legal_check.py", "g13_oracle.json", "deck.csv"]
print("\nSjekker dine kjernefiler:")
for f in core_files:
    if os.path.exists(os.path.join(WORKING_DIR, f)):
        print(f"✅ Fant: {f}")
    else:
        # Hvis deck.csv mangler, henter vi den offisielle
        if f == "deck.csv":
            shutil.copy("/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/sample_submission/deck.csv", WORKING_DIR)
            print("✅ Hentet offisiell deck.csv")
        else:
            print(f"❌ MANGLER: {f} (Last opp til /kaggle/working!)")

# 4. Pakk alt sammen i en helt flat struktur med 'cg'-undermappen inkludert
with tarfile.open(os.path.join(WORKING_DIR, "submission.tar.gz"), "w:gz") as tar:
    # Legg til kjernefilene flatt i roten av arkivet
    for f in core_files:
        tar.add(os.path.join(WORKING_DIR, f), arcname=f)
    
    # Legg til 'cg'-mappen og alt inni den
    tar.add(OUTPUT_CG_DIR, arcname="cg")

print("\n🚀 Suksess! 'submission.tar.gz' inneholder nå ALT og er klar for ledertavlen!")

# %% [notebook cell 3]
import os
import shutil
import tarfile

WORKING_DIR = "/kaggle/working"
INPUT_CG_DIR = "/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/sample_submission/cg"
OUTPUT_CG_DIR = os.path.join(WORKING_DIR, "cg")

print("--- STARTER ZERO-UPLOAD SANITY CHECK ---")

# 1. Kopier hele den offisielle 'cg'-mappen
if os.path.exists(OUTPUT_CG_DIR):
    shutil.rmtree(OUTPUT_CG_DIR)
shutil.copytree(INPUT_CG_DIR, OUTPUT_CG_DIR)
print("✅ Offisiell 'cg'-mappe kopiert.")

# 2. Hent offisiell deck.csv
shutil.copy("/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/sample_submission/deck.csv", WORKING_DIR)
print("✅ Hentet offisiell deck.csv.")

# 3. GENERER dummy main.py direkte (ingen opplasting nødvendig!)
dummy_main = """
import traceback

def agent(observation, configuration):
    try:
        valid_actions = observation.get('valid_actions', [])
        if valid_actions:
            return valid_actions[0]
        return []
    except Exception as e:
        print(f"KRASJ: {str(e)}")
        print(traceback.format_exc())
        return []
"""
with open(os.path.join(WORKING_DIR, "main.py"), "w") as f:
    f.write(dummy_main.strip())
print("✅ Genererte midlertidig main.py lokalt.")

# 4. Pakk alt sammen
with tarfile.open(os.path.join(WORKING_DIR, "submission.tar.gz"), "w:gz") as tar:
    # Legg til main og deck
    tar.add(os.path.join(WORKING_DIR, "main.py"), arcname="main.py")
    tar.add(os.path.join(WORKING_DIR, "deck.csv"), arcname="deck.csv")
    
    # Legg til 'cg'-mappen
    tar.add(OUTPUT_CG_DIR, arcname="cg")

print("\n🚀 Suksess! 'submission.tar.gz' er ferdig bygget. Last ned fra Output-panelet!")
