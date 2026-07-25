# Extracted from makimakiai__mega-abomasnow-ex-water-38-gamble-agent.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 4]
from pathlib import Path
import json

INPUT_ROOT = Path('/kaggle/input') if Path('/kaggle/input').exists() else Path('../../kaggle_datasets')
matches = sorted(INPUT_ROOT.glob('**/manifest.json'))
manifest_path = next((p for p in matches if p.parent.name == 'ptcg-abomasnow-water38-agent-inputs' or p.parent.parent.name == 'ptcg-abomasnow-water38-agent-inputs'), None)
if manifest_path is None:
    raise FileNotFoundError('Abomasnow input dataset manifest.json was not mounted under /kaggle/input')

DATASET_DIR = manifest_path.parent
manifest = json.loads(manifest_path.read_text())
print('Loaded dataset:', DATASET_DIR)
print(json.dumps(manifest, indent=2))

# %% [notebook cell 7]
import pandas as pd

deck_table_path = DATASET_DIR / 'deck_table.csv'
validation_path = DATASET_DIR / 'validation_snapshot.csv'
if not deck_table_path.exists():
    deck_table_path = DATASET_DIR / 'tables' / 'deck_table.csv'
if not validation_path.exists():
    validation_path = DATASET_DIR / 'tables' / 'validation_snapshot.csv'
deck_table = pd.read_csv(deck_table_path)
validation = pd.read_csv(validation_path)
display(deck_table)
display(validation)

# %% [notebook cell 9]
manifest['policy']

# %% [notebook cell 11]
from collections import Counter
import py_compile
import shutil
import tarfile

WORK = Path('/kaggle/working') if Path('/kaggle/working').exists() else Path('.')
WORK.mkdir(parents=True, exist_ok=True)

main_src = DATASET_DIR / 'abomasnow_main.py'
deck_src = DATASET_DIR / 'abomasnow_deck.csv'
if not main_src.exists():
    main_src = DATASET_DIR / 'agent' / 'main.py'
if not deck_src.exists():
    deck_src = DATASET_DIR / 'agent' / 'deck.csv'
main_dst = WORK / 'main.py'
deck_dst = WORK / 'deck.csv'
shutil.copy2(main_src, main_dst)
shutil.copy2(deck_src, deck_dst)

deck = [int(x) for x in deck_dst.read_text().splitlines() if x.strip()]
print('deck length:', len(deck))
print('card counts:', dict(sorted(Counter(deck).items())))
print('main.py bytes:', main_dst.stat().st_size)
py_compile.compile(str(main_dst), doraise=True)

# %% [notebook cell 13]
def find_sample_cg() -> Path:
    candidates = [
        Path('/kaggle/input/competitions/pokemon-tcg-ai-battle/sample_submission/cg'),
        Path('/kaggle/input/pokemon-tcg-ai-battle/sample_submission/cg'),
        Path('../../input/sample_submission/cg'),
        Path('competitions/pokemon-tcg-ai-battle/input/sample_submission/cg'),
    ]
    for candidate in candidates:
        if candidate.exists():
            return candidate
    if Path('/kaggle/input').exists():
        for candidate in Path('/kaggle/input').glob('**/sample_submission/cg'):
            return candidate
    for candidate in Path('.').glob('**/sample_submission/cg'):
        return candidate
    raise FileNotFoundError('sample_submission/cg not found')

cg_src = find_sample_cg()
cg_dst = WORK / 'cg'
if cg_dst.exists():
    shutil.rmtree(cg_dst)
shutil.copytree(cg_src, cg_dst)

with tarfile.open(WORK / 'submission.tar.gz', 'w:gz') as tar:
    tar.add(main_dst, arcname='main.py')
    tar.add(deck_dst, arcname='deck.csv')
    tar.add(cg_dst, arcname='cg')

with tarfile.open(WORK / 'submission.tar.gz') as tar:
    names = [member.name for member in tar.getmembers()]
print('built:', WORK / 'submission.tar.gz')
print('top-level files:', names[:8])
