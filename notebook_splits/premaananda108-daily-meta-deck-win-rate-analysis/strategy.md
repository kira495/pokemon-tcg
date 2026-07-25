# Pokémon TCG AI: Daily Meta & Deck Win-Rate Analyzer 🏆

> Extracted from `premaananda108__daily-meta-deck-win-rate-analysis.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI: Daily Meta & Deck Win-Rate Analyzer 🏆

This notebook provides an automated analytical tool for tracking the daily meta-game evolution of the **Pokémon TCG AI** simulation. 

It automatically:
1. Detects and scans daily match replay datasets (`pokemon-tcg-ai-battle-episodes-YYYY-MM-DD`).
2. Generates stable cryptographic hashes (`Deck Hash`) for unique card compositions.
3. Groups and translates card IDs into human-readable key Pokémon summaries using the official `EN_Card_Data.csv` database.
4. Computes performance metrics (win rates, total games played, and pilots) for each unique deck.
5. Saves a detailed record of all parsed matches into a clean, downloadable CSV.

---

### Expected Output Preview 📊

Here is an example of the aggregated summary table rendered directly inside this notebook:

| Deck Hash | Key Pokémon Summary | Games | Wins | Win Rate | Players |
|---|---|---|---|---|---|
| **a986f125** | Mega Abomasnow ex (#723) (4) / Snover (#722) (4) / Mega Signal (#1145) (4) | 774 | 336 | 43.4% | A.Ishibashi, AM, Aaron Fletcher (+68 more) |
| **04621784** | Mega Lucario ex (#678) (4) / Premium Power Pro (#1141) (4) / Fighting Gong (#1142) (4) | 440 | 285 | 64.8% | Adrian Dubois, Andrew Lee, ... (+31 more) |
| **92985406** | Dragapult ex (#121) (3) / Fezandipiti ex (#140) (1) / Latias ex (#184) (1) | 275 | 152 | 55.3% | André Fernandes, Aslan168, Ayodeji (+24 more) |

---

<!-- notebook cell 3 -->

## Running the Meta-Analysis for a Specific Day 📅

We can now run the analysis for any specific date. The script will automatically locate the folder inside `/kaggle/input`, or, if not attached, attempt to dynamically download the daily dataset via the Kaggle API.

Let's run the meta-analysis for **Jul 16, 2026** as an example.

<!-- notebook cell 6 -->

## Interacting with the Detailed Report 📊

The script has successfully printed the summary table above and saved a detailed match-by-match report to `/kaggle/working/match_report.csv`. 

Let's load this CSV file into a **Pandas DataFrame** to make it interactive and explore the records.
