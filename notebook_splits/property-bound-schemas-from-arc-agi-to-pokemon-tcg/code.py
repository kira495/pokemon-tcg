# Extracted from property-bound-schemas-from-arc-agi-to-pokemon-tcg.py
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 5]
arc_waves = [
    ("Wave 4 baseline", 23, 1000, 2.30),
    ("Wave 5 (+4 rules, OLD contract)", 23, 1000, 2.30),  # 0 lift
    ("Wave 6 (+5 rules, OLD contract)", 23, 1000, 2.30),  # 0 lift
    ("Wave 7 (PROPERTY-BOUND introduced)", 26, 1000, 2.60),  # +0.30pp
    ("Wave 8 (extended property-bound)", 27, 1000, 2.70),  # +0.10pp
    ("Wave 9 (topology + property-bound)", 31, 1000, 3.10),  # +0.30pp
    ("Wave 15 (waves 1-9 + 11-15 + DSL on)", 42, 1000, 4.20),  # +1.10pp cumulative
]
print(f"{'Wave':<45} {'Solved':>6}/{'Total':<6}  pct")
print("-" * 70)
for name, solved, total, pct in arc_waves:
    print(f"{name:<45} {solved:>6}/{total:<6}  {pct}%")

# %% [notebook cell 8]
ptcg_versions = [
    ("v1 priority schema baseline", 466.1, "schema enumerates ATTACK > EVOLVE > ABILITY > PLAY > ATTACH > RETREAT > END"),
    ("v2 damage-aware via all_attack()", 572.0, "+ engine attack catalog (1,556 attacks, max 350 damage)"),
    ("v3 abilities-first + KO-tuned attack", 600.0, "+ reordered to ABILITY-first; attack picks smallest damage that KOs opponent active"),
    ("v4 engine-search architecture (defensive)", "pending", "structure prepared for v5 search lookahead"),
    ("v5 engine-search 2-ply minimax", "pending", "active cg.api.search_begin/step/end lookahead; local arena: 60% vs v3 across 30 games (CI 42-75%)"),
]
print(f"{'Version':<55}  {'Score':<8}  Notes")
print("-" * 130)
for name, score, notes in ptcg_versions:
    print(f"{name:<55}  {str(score):<8}  {notes}")
