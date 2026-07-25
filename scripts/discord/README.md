# Discord research corpus

- `exports/` contains the raw JSON/JSONL channel dump and export metadata.
- `analysis/` contains structured insight JSON and the complete classified
  message CSV ledger.
- `../../insights/discord.md` contains the human-readable findings.
- `../analyze_discord_insights.py` regenerates all analysis outputs without
  external Python dependencies.

The current export contains 819 unique messages. This count should not be
treated as proof that the original Discord channel was captured completely.
