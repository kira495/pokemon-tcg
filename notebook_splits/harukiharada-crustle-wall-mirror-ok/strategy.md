# Harukiharada  Crustle Wall Mirror Ok

> Extracted from `harukiharada__crustle-wall-mirror-ok.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

<div style="background:linear-gradient(90deg,#2d1b14,#4e7d2a);padding:38px 18px;margin:18px 0 12px 0;border-radius:18px;border:3px solid #d4a843;text-align:center;">
  <h1 style="color:#fff1b4;font-family:Arial,sans-serif;font-size:34px;font-weight:800;margin:0;line-height:1.15;">Crustle Wall Submission Notebook</h1>
</div>

<!-- notebook cell 2 -->

| Artifact | Output |
|---|---|
| `deck.csv` | 60-card list copied from the top Crustle package |
| `main.py` | submit-ready rule-based agent |
| `submission.tar.gz` | upload bundle |
| `cg/` | competition engine copied from Kaggle input |

<!-- notebook cell 3 -->

## Deck snapshot

This notebook is locked to the top Crustle wall package. The policy below is tuned for the mirror-relevant details: keep a fresh Crustle with Cape or Counter Gain online, do not waste extra energy on one wall past three attachments, and send overflow energy to the next attacker.

<!-- notebook cell 7 -->

## Package

The archive includes `main.py`, `deck.csv`, and the Kaggle `cg/` engine folder.

<!-- notebook cell 9 -->

## Verify archive

`main.py` and `deck.csv` stay at the top level of `submission.tar.gz`.

<!-- notebook cell 11 -->

## Sanity check

The final cell imports the written agent and confirms the deck handoff. On Kaggle, the engine import will also be available.

<!-- notebook cell 13 -->

## Mirror notes

- Keep one Crustle healthy and capped; do not stack surplus energy past the third attachment.
- Promote a fresh Crustle if the active one is about to fall behind.
- Use Munkidori to turn damage counters into tempo when the board starts trading.

<!-- notebook cell 14 -->

## Submit

1. Save Version -> Save & Run All.
2. Open the output bundle in the finished version.
3. Upload `submission.tar.gz`.
