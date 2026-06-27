# v1_policy

Reusable heuristic policy submission candidate.

The strategy code lives in `src/pokemon_tcg_ai/` and is copied into this
submission directory for Kaggle packaging. `main.py` embeds the deck because
Kaggle raw-exec submissions do not define `__file__`.

Build/archive from this directory:

```bash
tar -czvf submission.tar.gz main.py deck.csv EN_Card_Data.csv pokemon_tcg_ai
```

