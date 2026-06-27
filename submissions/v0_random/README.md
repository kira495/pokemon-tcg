# v0_random

First valid-submission attempt for the Pokemon TCG AI Battle Challenge
Simulation competition.

## Strategy

Return the embedded 60-card deck during CABT's initial deck-selection call,
then choose random indices from the legal options provided by CABT.

The deck is embedded in `main.py` because Kaggle executes submissions as raw
Python and does not define `__file__`.

This is not meant to play well. It is meant to validate the Kaggle submission
pipeline with the smallest possible legal agent.

## Files

- `main.py`: Kaggle agent entry point.
- `deck.csv`: 60-card starter deck, one card ID per line.
- `deck_1.csv`: local testing deck for Player 0.
- `deck_2.csv`: local testing deck for Player 1.
- `test_local.py`: self-play smoke test for environments with CABT available.

## Package

From this directory:

```bash
tar -czvf submission.tar.gz main.py deck.csv
```

Upload `submission.tar.gz` to Kaggle.

## Local CABT test

The CABT native engine bundled with `kaggle-environments` is Linux-only. On
macOS, run the smoke test through Docker:

```bash
docker build --platform linux/amd64 -t pokemon-cabt-dev -f docker/cabt.Dockerfile .
docker run --rm --platform linux/amd64 -v "$PWD":/work -w /work/submissions/v0_random pokemon-cabt-dev python test_local.py
```

Run those commands from the project root.
