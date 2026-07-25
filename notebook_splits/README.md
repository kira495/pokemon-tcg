# Split Kaggle notebooks

Each notebook has its own directory:

- `code.py`: all code cells, in notebook order, with cell markers;
- `strategy.md`: Markdown/raw narrative cells only;
- `generated/`: statically recovered files such as `main.py` and `deck.csv`;
- `dependencies.txt`: statically detected third-party imports;
- `metadata.json`: provenance, cell counts, entrypoints, and conversion warnings.

`manifest.csv` is convenient for filtering. `manifest.json` contains the full
machine-readable index.

## Safety

The extractor did not execute any notebook code. Treat every `code.py` and
generated artifact as untrusted. Review and run agents in an isolated
environment with network access disabled.
