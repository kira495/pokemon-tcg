# Harukiharada  Ptcg Ai Battle Simulation Lucario Submission

> Extracted from `harukiharada__ptcg-ai-battle-simulation-lucario-submission.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

<div style="
    background: linear-gradient(90deg, #2f1b1b, #a61e1e);
    padding: 44px 20px;
    margin: 24px auto 16px auto;
    border-radius: 18px;
    border: 3px solid #d4a843;
    text-align: center;
    width: 96%;
    box-sizing: border-box;
">
  <h1 style="
      color: #ffd86b;
      font-family: Arial, sans-serif;
      font-size: 38px;
      font-weight: 800;
      margin: 0;
      line-height: 1.15;
      text-shadow: 2px 2px 4px rgba(0,0,0,0.35);
  ">PTCG AI Battle Challenge<br>Simulation Submission Notebook</h1>
</div>

<!-- notebook cell 2 -->

| Artifact | Output |
|---|---|
| `deck.csv` | 60-card list |
| `main.py` | submit-ready agent |
| `submission.tar.gz` | upload bundle |
| `cg/` | engine files copied from Kaggle input |

<!-- notebook cell 3 -->

## Deck snapshot

The notebook starts from the strongest public Mega Lucario ex rule-based family, then packages the deck and agent into the submission archive.

<!-- notebook cell 7 -->

## Package

The archive includes `main.py`, `deck.csv`, and the competition `cg/` engine folder from Kaggle input.

<!-- notebook cell 9 -->

## Verify archive

`main.py` and `deck.csv` stay at the top level of `submission.tar.gz`.

<!-- notebook cell 11 -->

## Sanity check

The final cell imports the written agent, confirms the deck handoff, and runs local match checks.

<!-- notebook cell 13 -->

## Strategy notes

- Keep the deck stable before touching the policy.
- Enable search only after local engine checks pass.
- Compare deck changes with head-to-head matchups, alternating first player.

<!-- notebook cell 14 -->

## Submit

1. Save Version -> Save & Run All.
2. Open the output bundle in the finished version.
3. Upload `submission.tar.gz`.
