# PTCG Field Replay Viewer

> Extracted from `makimakiai__pokemon-tcg-ai-battle-field-replay-viewer.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# PTCG Field Replay Viewer

This notebook regenerates a Pokemon TCG AI Battle replay frame from public Kaggle inputs.

- Episode: 80413578
- Players: MakiMakiAi vs KanNinomiya
- Submission: 53794620
- Renderer/payload: public Kaggle Dataset Input
- Card images: extracted from the official competition Card_ID List_JP.pdf

<!-- notebook cell 2 -->

## Inputs

The notebook uses two Kaggle inputs:

1. Competition data: official card reference PDF and card metadata.
2. `PTCG Field Replay Viewer Assets`: renderer code and replay payload.

<!-- notebook cell 4 -->

## Generate The Field View

This cell extracts only the card images needed for the replay from the official competition PDF, then renders one field frame.

<!-- notebook cell 6 -->

## Why This Action

Selected action: option 8 by KanNinomiya.

The generated panel places the action beside active Pokemon, bench, hand, deck, prize, and log context.

<!-- notebook cell 7 -->

## Notes

No renderer code, replay payload, or image is pasted into the notebook as a giant encoded cell.
The notebook is executable: rerun the cells to regenerate the field image from Kaggle inputs.
