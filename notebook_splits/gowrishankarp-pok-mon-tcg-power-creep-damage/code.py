# Extracted from gowrishankarp__pok-mon-tcg-power-creep-damage.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 5]
import os
import random
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import polars as pl
import matplotlib as mpl
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import plotly.io as pio
from plotly.subplots import make_subplots
from tqdm.auto import tqdm

try:
    import missingno as msno
except ImportError:
    msno = None

warnings.filterwarnings("ignore")

# %% [notebook cell 6]
# Named constants used across the notebook.
SEED = 42
MAX_SAMPLE_ROWS = 100_000
NUMERIC_BINS = 40
TOP_K_CATEGORIES = 20
WOW_FIG_HEIGHT = 520

# %% [notebook cell 7]
# Fix all random seeds so results are reproducible.
os.environ["PYTHONHASHSEED"] = str(SEED)
random.seed(SEED)
np.random.seed(SEED)

# %% [notebook cell 8]
import matplotlib as mpl
import matplotlib.pyplot as plt
import plotly.graph_objects as go
import plotly.io as pio
import seaborn as sns

# -- core palette ------------------------------------------------
# Hand-tuned 8-color palette: high contrast, color-blind safe, looks good on dark+light.
PALETTE: list[str] = [
    "#4C72B0",  # steel blue
    "#DD8452",  # warm orange
    "#55A868",  # forest green
    "#C44E52",  # brick red
    "#8172B3",  # muted purple
    "#937860",  # taupe
    "#DA8BC3",  # rose
    "#8C8C8C",  # neutral gray
]
ACCENT: str = "#E45756"   # for annotations / key callouts
GRID: str = "#E5E5E5"
TEXT: str = "#222222"

# -- matplotlib / seaborn defaults ------------------------------
mpl.rcParams.update({
    "figure.figsize": (12, 6),
    "figure.dpi": 110,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
    "axes.labelsize": 12,
    "axes.edgecolor": TEXT,
    "axes.labelcolor": TEXT,
    "axes.prop_cycle": mpl.cycler(color=PALETTE),
    "axes.grid": True,
    "grid.color": GRID,
    "grid.alpha": 0.6,
    "xtick.color": TEXT,
    "ytick.color": TEXT,
    "font.family": "DejaVu Sans",
    "font.size": 11,
    "legend.frameon": False,
    "savefig.bbox": "tight",
})
sns.set_palette(PALETTE)
sns.set_style("whitegrid", {"grid.color": GRID})

# -- plotly template --------------------------------------------
_layout = go.Layout(
    colorway=PALETTE,
    font=dict(family="DejaVu Sans, Arial, sans-serif", color=TEXT, size=13),
    paper_bgcolor="white",
    plot_bgcolor="white",
    xaxis=dict(showgrid=True, gridcolor=GRID, zerolinecolor=GRID, linecolor=TEXT),
    yaxis=dict(showgrid=True, gridcolor=GRID, zerolinecolor=GRID, linecolor=TEXT),
    title=dict(font=dict(size=18, color=TEXT)),
    margin=dict(l=60, r=30, t=70, b=60),
    legend=dict(bgcolor="rgba(0,0,0,0)"),
)
pio.templates["kag_gm"] = go.layout.Template(layout=_layout)
pio.templates.default = "kag_gm"
pio.renderers.default = "plotly_mimetype+notebook_connected"


def annotate_peak(ax: plt.Axes, x: float, y: float, label: str) -> None:
    """Drop a one-line annotation arrow on a matplotlib Axes."""
    ax.annotate(
        label,
        xy=(x, y),
        xytext=(10, 10),
        textcoords="offset points",
        color=ACCENT,
        fontweight="bold",
        arrowprops=dict(arrowstyle="->", color=ACCENT, lw=1.2),
    )

class _PaletteShim(list):
    """List of hex colors that also supports dict-style semantic keys."""
    _KEYS = {
        "primary": 0, "accent": 1, "danger": 3, "success": 2,
        "warning": 1, "neutral": 7, "secondary": 4, "muted": 5,
    }
    def __getitem__(self, k):
        if isinstance(k, str):
            return list.__getitem__(self, self._KEYS[k])
        return list.__getitem__(self, k)

PALETTE = _PaletteShim(PALETTE)
KAG_PALETTE = PALETTE
KAG_COLORS = list(PALETTE)

# %% [notebook cell 10]
_PRIMARY_FILE_NAME = 'EN_Card_Data.csv'
_INPUT_ROOT = Path("/kaggle/input")
_candidates = sorted(_INPUT_ROOT.rglob("*"))
_primary = next((p for p in _candidates if p.is_file() and p.name == _PRIMARY_FILE_NAME), None)
if _primary is None:
    _tabular = [p for p in _candidates if p.is_file() and p.suffix.lower() in {".csv", ".parquet", ".tsv", ".json", ".jsonl"}]
    if not _tabular:
        raise FileNotFoundError(
            f"No tabular files found under /kaggle/input. Saw: "
            f"{[str(p) for p in _candidates if p.is_file()][:20]}"
        )
    _primary = max(_tabular, key=lambda p: p.stat().st_size)
DATA_DIR = _primary.parent
CSV_PATH = _primary
print(f"Loaded from: {DATA_DIR}")
print(f"Primary file: {_primary.name} ({_primary.stat().st_size/1e6:.2f} MB)")

# %% [notebook cell 11]
# Load the primary file using the reader that matches its format.
_suffix = _primary.suffix.lower()
if _suffix == ".csv":
    df = pd.read_csv(_primary)
elif _suffix == ".tsv":
    df = pd.read_csv(_primary, sep="\t")
elif _suffix == ".parquet":
    df = pd.read_parquet(_primary)
elif _suffix in {".json", ".jsonl"}:
    df = pd.read_json(_primary, lines=(_suffix == ".jsonl"))
else:
    raise ValueError(f"Unsupported primary file type: {_suffix}")
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} cols")

# %% [notebook cell 12]
print(f"Shape: {df.shape[0]:,} rows x {df.shape[1]} columns")
print(f"Source file: {CSV_PATH.name}")
df.head()

# %% [notebook cell 13]
schema = pd.DataFrame({
    "dtype": df.dtypes.astype(str),
    "non_null": df.notna().sum(),
    "nulls": df.isna().sum(),
    "n_unique": df.nunique(dropna=True),
})
schema

# %% [notebook cell 15]
# Resolve column names defensively - the stage column contains a non-ASCII ''.
def _find_col(frame, *needles):
    """Return the first column whose lowercased name contains all needles."""
    for c in frame.columns:
        cl = c.lower()
        if all(n.lower() in cl for n in needles):
            return c
    return None

COL_CARD_ID  = _find_col(df, "card id") or "Card ID"
COL_CARD_NM  = _find_col(df, "card name") or "Card Name"
COL_MOVE_NM  = _find_col(df, "move name")
COL_STAGE    = _find_col(df, "stage") or _find_col(df, "type (energy")
COL_EXP      = _find_col(df, "expansion") or "Expansion"

n_rows   = len(df)
n_cards  = df[COL_CARD_ID].nunique()
print(f"Rows           : {n_rows:,}")
print(f"Unique Card IDs: {n_cards:,}")
print(f"Duplicate-ID rows (extra moves): {n_rows - n_cards:,}")
print(f"Move-name column detected: {COL_MOVE_NM!r}")
print(f"Stage column detected     : {COL_STAGE!r}")

# %% [notebook cell 16]
# Count rows per Card ID - this is the number of moves (or move-like entries) per card.
rows_per_card = df.groupby(COL_CARD_ID).size().rename("rows_per_card")
dist = rows_per_card.value_counts().sort_index()
dist_df = dist.rename_axis("rows_per_card").reset_index(name="num_cards")
dist_df["pct_of_cards"] = (dist_df["num_cards"] / n_cards * 100).round(2)
dist_df

# %% [notebook cell 17]
fig = go.Figure(go.Bar(
    x=dist_df["rows_per_card"].astype(str),
    y=dist_df["num_cards"],
    marker_color=KAG_COLORS[0],
    text=dist_df["num_cards"],
    textposition="outside",
))
fig.update_layout(
    title="How many rows (moves) does each card contribute?",
    xaxis_title="Rows per Card ID",
    yaxis_title="Number of unique cards",
    height=420,
)
fig.show()

# %% [notebook cell 19]
# Inspect a multi-move card to make the grain concrete.
multi_ids = rows_per_card[rows_per_card >= 2].index
if len(multi_ids) and COL_MOVE_NM is not None:
    example_id = multi_ids[0]
    cols = [c for c in [COL_CARD_ID, COL_CARD_NM, COL_STAGE, COL_MOVE_NM, "Cost", "Damage"] if c in df.columns]
    display(df.loc[df[COL_CARD_ID] == example_id, cols])
else:
    print("No multi-move cards found or move-name column missing.")

# %% [notebook cell 22]
# Resolve column names defensively (some headers contain non-ASCII characters or punctuation).
def _col(*needles):
    """Return the first column in df whose lowercased name contains all needle substrings."""
    for c in df.columns:
        lc = c.lower()
        if all(n.lower() in lc for n in needles):
            return c
    return None

COL_STAGE = _col('stage') or _col('type (energy')
COL_HP = _col('hp')
COL_RETREAT = _col('retreat')
COL_DAMAGE = _col('damage')
COL_COST = _col('cost')
COL_WEAK = _col('weakness')
COL_RES = _col('resistance')
COL_TYPE = 'Type' if 'Type' in df.columns else _col('type')
COL_RULE = _col('rule')
COL_EXP = _col('expansion')
COL_NAME = _col('card name') or _col('name')

resolved = {k: v for k, v in {
    'Stage/Type': COL_STAGE, 'HP': COL_HP, 'Retreat': COL_RETREAT,
    'Damage': COL_DAMAGE, 'Cost': COL_COST, 'Weakness': COL_WEAK,
    'Resistance': COL_RES, 'Type': COL_TYPE, 'Rule': COL_RULE,
    'Expansion': COL_EXP, 'Card Name': COL_NAME,
}.items()}
pd.Series(resolved, name='resolved_column').to_frame()

# %% [notebook cell 23]
# True nulls vs the literal 'n/a' sentinel, side-by-side.
quality_cols = [c for c in [COL_HP, COL_RETREAT, COL_DAMAGE, COL_COST, COL_WEAK, COL_RES, COL_RULE, COL_EXP] if c is not None]
n = len(df)
quality = pd.DataFrame({
    'true_nulls': df[quality_cols].isna().sum(),
    'na_sentinel': df[quality_cols].apply(lambda s: (s.astype('string').str.strip().str.lower() == 'n/a').sum()),
})
quality['true_null_pct'] = (quality['true_nulls'] / n * 100).round(2)
quality['na_pct'] = (quality['na_sentinel'] / n * 100).round(2)
quality.sort_values('na_sentinel', ascending=False)

# %% [notebook cell 24]
# Visualise the contrast as a grouped bar.
q_plot = quality.reset_index().rename(columns={'index': 'column'})
fig = go.Figure()
fig.add_bar(name='True NaN', x=q_plot['column'], y=q_plot['true_null_pct'], marker_color=KAG_COLORS[0])
fig.add_bar(name='"n/a" sentinel', x=q_plot['column'], y=q_plot['na_pct'], marker_color=KAG_COLORS[2])
fig.update_layout(barmode='group', title='Missingness: real nulls vs. "n/a" sentinel strings',
                  yaxis_title='% of rows', xaxis_title=None, height=420)
fig.show()

# %% [notebook cell 26]
# Confirm the structural hypothesis: nulls in Weakness/Resistance line up exactly with non-Pokmon rows.
if COL_STAGE and COL_WEAK:
    is_pokemon = df[COL_STAGE].astype('string').str.contains('Pok', na=False)
    cross = pd.crosstab(
        is_pokemon.map({True: 'Pokmon row', False: 'Non-Pokmon row'}),
        df[COL_WEAK].isna().map({True: 'Weakness NaN', False: 'Weakness present'}),
    )
    display(cross)
    print(f"Non-Pokmon rows: {(~is_pokemon).sum()}  |  Weakness NaN rows: {df[COL_WEAK].isna().sum()}")

# %% [notebook cell 28]
# Non-ASCII audit: which columns carry Pokmon glyphs or accented characters?
def _non_ascii_pct(series):
    """Return the % of string values containing any non-ASCII character."""
    s = series.dropna().astype(str)
    if len(s) == 0:
        return 0.0
    return float(s.str.contains(r'[^\x00-\x7F]', regex=True).mean() * 100)

str_cols = [c for c in df.columns if df[c].dtype == object or str(df[c].dtype) == 'string']
non_ascii = (pd.Series({c: _non_ascii_pct(df[c]) for c in str_cols}, name='non_ascii_pct')
             .sort_values(ascending=False).round(2).to_frame())
non_ascii.head(10)

# %% [notebook cell 29]
# Peek at the actual non-ASCII tokens floating around - mostly Pokmon energy glyphs and the '' in Pokmon.
import re
sample_tokens = set()
for c in str_cols:
    for val in df[c].dropna().astype(str).head(500):
        for tok in re.findall(r'[^\x00-\x7F]+', val):
            sample_tokens.add(tok)
        if len(sample_tokens) > 40:
            break
print('Distinct non-ASCII fragments (sample):')
print(sorted(sample_tokens)[:40])

# %% [notebook cell 32]
# Resolve columns defensively (the stage column header contains a non-ASCII '').
def _find(*needles):
    """Return the first column whose lowercased name contains all needle substrings."""
    for c in df.columns:
        lc = c.lower()
        if all(n.lower() in lc for n in needles):
            return c
    return None

COL_STAGE     = _find("stage", "type")
COL_RULE      = "Rule" if "Rule" in df.columns else _find("rule")
COL_CATEGORY  = "Category" if "Category" in df.columns else _find("category")
COL_EXPANSION = "Expansion" if "Expansion" in df.columns else _find("expansion")
COL_TYPE      = "Type" if "Type" in df.columns else _find("type")
COL_WEAKNESS  = "Weakness" if "Weakness" in df.columns else _find("weakness")

{"stage": COL_STAGE, "rule": COL_RULE, "category": COL_CATEGORY,
 "expansion": COL_EXPANSION, "type": COL_TYPE, "weakness": COL_WEAKNESS}

# %% [notebook cell 33]
# Four composition bar charts in a single figure.
fig, axes = plt.subplots(2, 2, figsize=(14, 9))

def _bar(ax, series, title, top=None):
    """Plot a horizontal value-count bar chart for the given Series."""
    vc = series.fillna("<null>").value_counts()
    if top is not None:
        vc = vc.head(top)
    vc = vc.sort_values()
    ax.barh(vc.index.astype(str), vc.values, color=KAG_COLORS[0])
    for i, v in enumerate(vc.values):
        ax.text(v, i, f" {v}", va="center", fontsize=8)
    ax.set_title(title)
    ax.set_xlabel("rows")

_bar(axes[0, 0], df[COL_STAGE],     "Stage (Pokmon) / Type (Energy & Trainer)")
_bar(axes[0, 1], df[COL_RULE],      "Rule")
_bar(axes[1, 0], df[COL_CATEGORY],  "Category (top 15)", top=15)
_bar(axes[1, 1], df[COL_EXPANSION], "Expansion")

plt.tight_layout()
plt.show()

# %% [notebook cell 35]
# Pokmon Type  Weakness heatmap - restricted to rows where both fields are meaningful.
mask = (
    df[COL_TYPE].notna() & df[COL_WEAKNESS].notna()
    & (df[COL_TYPE] != "n/a") & (df[COL_WEAKNESS] != "n/a")
)
tw = df.loc[mask, [COL_TYPE, COL_WEAKNESS]].copy()
hm = pd.crosstab(tw[COL_TYPE], tw[COL_WEAKNESS])

fig, ax = plt.subplots(figsize=(10, 6))
sns.heatmap(hm, annot=True, fmt="d", cmap="magma", cbar_kws={"label": "# cards"}, ax=ax)
ax.set_title("Pokmon Type  Weakness - card counts")
ax.set_xlabel("Weakness")
ax.set_ylabel("Type")
plt.tight_layout()
plt.show()

# %% [notebook cell 38]
import re

def _find(frame, *needles):
    """Return the first column whose lower-cased name contains all given needles."""
    for c in frame.columns:
        low = c.lower()
        if all(n in low for n in needles):
            return c
    return None

COL_HP_F      = _find(df, 'hp')
COL_DAMAGE_F  = _find(df, 'damage')
COL_RETREAT_F = _find(df, 'retreat')
COL_COST_F    = _find(df, 'cost')
COL_TYPE_F    = 'Type' if 'Type' in df.columns else _find(df, 'type')
COL_STAGE_F   = _find(df, 'stage')  # avoids the non-ASCII '' issue
COL_CARDID_F  = _find(df, 'card', 'id')

print({'HP': COL_HP_F, 'Damage': COL_DAMAGE_F, 'Retreat': COL_RETREAT_F,
       'Cost': COL_COST_F, 'Type': COL_TYPE_F, 'Stage': COL_STAGE_F})

# %% [notebook cell 39]
def to_num(series):
    """Coerce a string column with 'n/a' sentinels to float, returning NaN where not numeric."""
    return pd.to_numeric(series.astype(str).str.replace(r'[^0-9.\-]', '', regex=True).replace('', np.nan), errors='coerce')

feat = pd.DataFrame(index=df.index)
feat['hp_num']      = to_num(df[COL_HP_F])      if COL_HP_F      else np.nan
feat['damage_num'] = to_num(df[COL_DAMAGE_F]) if COL_DAMAGE_F else np.nan
feat['retreat_num'] = to_num(df[COL_RETREAT_F]) if COL_RETREAT_F else np.nan

feat[['hp_num','damage_num','retreat_num']].describe().round(2)

# %% [notebook cell 40]
# Parse the {X} energy glyphs in Cost into per-energy counts plus a total.
GLYPH_RE = re.compile(r'\{([A-Za-z]+)\}')

def parse_cost(value):
    """Return a dict mapping energy symbol -> count for one Cost cell."""
    if not isinstance(value, str) or value.strip() in ('', 'n/a'):
        return {}
    out = {}
    for sym in GLYPH_RE.findall(value):
        out[sym] = out.get(sym, 0) + 1
    return out

cost_dicts = df[COL_COST_F].apply(parse_cost) if COL_COST_F else pd.Series([{}]*len(df), index=df.index)
cost_df = pd.DataFrame(list(cost_dicts), index=df.index).fillna(0).astype(int)
cost_df = cost_df.add_prefix('cost_')
feat['cost_total'] = cost_df.sum(axis=1)
feat = pd.concat([feat, cost_df], axis=1)

cost_df.sum().sort_values(ascending=False).head(12)

# %% [notebook cell 41]
# Derived strategic features.
feat['dpe'] = feat['damage_num'] / feat['cost_total'].replace(0, np.nan)

stage_map = {'Basic Pokmon': 0, 'Stage 1 Pokmon': 1, 'Stage 2 Pokmon': 2}
if COL_STAGE_F:
    feat['stage_level'] = df[COL_STAGE_F].map(stage_map)
feat['hp_per_stage']   = feat['hp_num'] / (feat.get('stage_level', pd.Series(0, index=df.index)).fillna(0) + 1)
feat['retreat_eff']    = feat['hp_num'] / feat['retreat_num'].replace(0, np.nan)

# Attach to the main frame for later sections.
df_feat = pd.concat([df, feat], axis=1)
feat[['hp_num','damage_num','retreat_num','cost_total','dpe','hp_per_stage','retreat_eff']].describe().round(2)

# %% [notebook cell 42]
fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.histplot(feat['hp_num'].dropna(), bins=NUMERIC_BINS, color=KAG_COLORS[0], ax=axes[0])
axes[0].set_title('HP distribution'); axes[0].set_xlabel('HP')
sns.histplot(feat['damage_num'].dropna(), bins=NUMERIC_BINS, color=KAG_COLORS[1], ax=axes[1])
axes[1].set_title('Attack Damage distribution'); axes[1].set_xlabel('Damage')
sns.histplot(feat['dpe'].dropna().clip(upper=feat['dpe'].quantile(0.99)), bins=NUMERIC_BINS, color=KAG_COLORS[2], ax=axes[2])
axes[2].set_title('Damage-per-Energy (99% clipped)'); axes[2].set_xlabel('DPE')
plt.tight_layout(); plt.show()

# %% [notebook cell 44]
# DPE vs HP, coloured by Type - the classic 'is this card pushing the meta?' chart.
if COL_TYPE_F:
    plot_df = df_feat[[COL_TYPE_F, 'hp_num', 'dpe']].dropna()
    plot_df = plot_df[plot_df[COL_TYPE_F] != 'n/a']
    top_types = plot_df[COL_TYPE_F].value_counts().head(10).index
    plot_df = plot_df[plot_df[COL_TYPE_F].isin(top_types)]
    fig = px.scatter(plot_df, x='hp_num', y='dpe', color=COL_TYPE_F,
                     opacity=0.7, height=WOW_FIG_HEIGHT,
                     labels={'hp_num': 'HP', 'dpe': 'Damage per Energy'},
                     title='DPE vs HP by Pokmon Type')
    fig.show()

# %% [notebook cell 47]
# Resolve text/type columns defensively (header has a non-ASCII '' and parentheses).
def _find_text_col(frame, *needles):
    """Return the first column whose lowercased name contains all needles."""
    for c in frame.columns:
        low = c.lower()
        if all(n in low for n in needles):
            return c
    return None

COL_EFFECT = _find_text_col(df, "effect")
COL_MOVE   = _find_text_col(df, "move", "name")
COL_TYPE   = _find_text_col(df, "type") if "Type" in df.columns else _find_text_col(df, "type")
if "Type" in df.columns:
    COL_TYPE = "Type"

print("Effect column:", COL_EFFECT)
print("Move column  :", COL_MOVE)
print("Type column  :", COL_TYPE)

# %% [notebook cell 48]
# Keyword lexicon for common TCG mechanics. Patterns are simple substrings on lowercased text.
MECHANIC_LEXICON = {
    "draw":    ["draw a card", "draw ", "draw 2", "draw 3"],
    "search":  ["search your deck", "search your"],
    "discard": ["discard"],
    "heal":    ["heal ", "remove "],
    "ko":      ["knocked out", "knock out", "is knocked"],
    "energy":  ["attach ", "energy from"],
    "switch":  ["switch ", "to your bench", "to the bench"],
    "status":  ["asleep", "paralyzed", "poisoned", "burned", "confused"],
}

def tag_mechanics(text):
    """Return the set of mechanic tags found in a single effect string."""
    if not isinstance(text, str):
        return set()
    low = text.lower()
    return {tag for tag, pats in MECHANIC_LEXICON.items() if any(p in low for p in pats)}

if COL_EFFECT is not None:
    effect_series = df[COL_EFFECT].fillna("").astype(str)
    tag_sets = [tag_mechanics(t) for t in tqdm(effect_series, desc="tagging effects")]
    for tag in MECHANIC_LEXICON:
        df[f"mech_{tag}"] = [tag in s for s in tag_sets]
    mech_cols = [f"mech_{t}" for t in MECHANIC_LEXICON]
    overall = df[mech_cols].sum().sort_values(ascending=False)
    overall_df = overall.rename("rows").reset_index().rename(columns={"index": "mechanic"})
    overall_df["mechanic"] = overall_df["mechanic"].str.replace("mech_", "", regex=False)
else:
    overall_df = pd.DataFrame(columns=["mechanic", "rows"])
overall_df

# %% [notebook cell 49]
# Bar chart of overall mechanic prevalence across all move rows.
if not overall_df.empty:
    fig = go.Figure(go.Bar(
        x=overall_df["mechanic"],
        y=overall_df["rows"],
        marker_color=KAG_COLORS[1],
        text=overall_df["rows"],
        textposition="outside",
    ))
    fig.update_layout(
        title="Mechanic keyword prevalence across all move rows",
        xaxis_title="Mechanic tag",
        yaxis_title="Rows tagged",
        height=420,
    )
    fig.show()

# %% [notebook cell 51]
# Mechanic share per Pokmon Type - restricted to the canonical energy types only.
ENERGY_TYPES = ["{G}", "{R}", "{W}", "{L}", "{P}", "{F}", "{D}", "{M}", "{C}", "{Y}", "{N}"]
if COL_EFFECT is not None and COL_TYPE is not None:
    mech_cols = [f"mech_{t}" for t in MECHANIC_LEXICON]
    sub = df[df[COL_TYPE].isin(ENERGY_TYPES)].copy()
    by_type = sub.groupby(COL_TYPE)[mech_cols].mean().mul(100).round(1)
    by_type.columns = [c.replace("mech_", "") for c in by_type.columns]
    # Order types by total mechanic density for readable axes.
    by_type = by_type.loc[by_type.sum(axis=1).sort_values(ascending=False).index]
    fig, ax = plt.subplots(figsize=(10, 5.5))
    sns.heatmap(by_type, annot=True, fmt=".0f", cmap="magma", cbar_kws={"label": "% of rows"}, ax=ax)
    ax.set_title("Mechanic prevalence (%) by Pokmon Type")
    ax.set_xlabel("Mechanic")
    ax.set_ylabel("Type")
    plt.tight_layout()
    plt.show()

# %% [notebook cell 54]
# Defensive column lookup - header names contain non-ASCII characters.
def _pick(*needles):
    """Return the first column whose lowercased name contains all needles."""
    for c in df.columns:
        cl = c.lower()
        if all(n in cl for n in needles):
            return c
    return None

COL_EXP   = _pick("expansion")
COL_CARD  = _pick("card id")
COL_HP    = _pick("hp")
COL_DMG   = _pick("damage")
COL_COST  = _pick("cost")
COL_RULE  = _pick("rule")
COL_STAGE = _pick("stage")  # 'Stage (Pokmon)/Type (Energy and Trainer)'

def _to_num(s):
    """Coerce a Series of strings (with 'n/a' sentinels) to numeric."""
    return pd.to_numeric(s.astype(str).str.extract(r"(\d+)", expand=False), errors="coerce")

def _cost_total(s):
    """Count {X} energy glyphs in a Cost string; 'n/a' -> NaN."""
    out = s.astype(str).str.count(r"\{[^}]+\}")
    out = out.where(~s.astype(str).str.lower().eq("n/a"), np.nan)
    return out

timeline = pd.DataFrame({
    "expansion": df[COL_EXP],
    "card_id":   df[COL_CARD],
    "hp":        _to_num(df[COL_HP]),
    "damage":    _to_num(df[COL_DMG]),
    "cost":      _cost_total(df[COL_COST]),
    "rule":      df[COL_RULE].astype(str),
}).dropna(subset=["expansion"])
timeline["dpe"] = timeline["damage"] / timeline["cost"].replace(0, np.nan)
timeline["is_ex"] = timeline["rule"].str.contains("ex", case=False, na=False)
timeline.head()

# %% [notebook cell 55]
# Order expansions by median Card ID - a reasonable proxy for release order
# since Card IDs are assigned chronologically in this dump.
exp_order = (
    timeline.groupby("expansion")["card_id"].median().sort_values().index.tolist()
)

agg = timeline.groupby("expansion").agg(
    n_cards=("card_id", "nunique"),
    hp_mean=("hp", "mean"),
    hp_max=("hp", "max"),
    dmg_mean=("damage", "mean"),
    dmg_max=("damage", "max"),
    dpe_mean=("dpe", "mean"),
    ex_share=("is_ex", "mean"),
).reindex(exp_order).reset_index()
agg

# %% [notebook cell 56]
from plotly.subplots import make_subplots

fig = make_subplots(
    rows=2, cols=2,
    subplot_titles=("Mean HP per expansion", "Mean Damage per expansion",
                    "Mean Damage-per-Energy", "ex / Mega-ex share"),
    vertical_spacing=0.18, horizontal_spacing=0.10,
)
x = agg["expansion"]
fig.add_trace(go.Scatter(x=x, y=agg["hp_mean"], mode="lines+markers",
                         line=dict(color=KAG_COLORS[0], width=2), name="HP"), 1, 1)
fig.add_trace(go.Scatter(x=x, y=agg["dmg_mean"], mode="lines+markers",
                         line=dict(color=KAG_COLORS[1], width=2), name="Damage"), 1, 2)
fig.add_trace(go.Scatter(x=x, y=agg["dpe_mean"], mode="lines+markers",
                         line=dict(color=KAG_COLORS[2], width=2), name="DPE"), 2, 1)
fig.add_trace(go.Bar(x=x, y=agg["ex_share"], marker_color=KAG_COLORS[3], name="ex share"), 2, 2)
fig.update_layout(height=WOW_FIG_HEIGHT, showlegend=False,
                  title="Power-creep signals across expansions (ordered by median Card ID)")
fig.update_xaxes(tickangle=-45)
fig.show()

# %% [notebook cell 58]
# HP distribution per expansion - a ridge-style stack of violins to show the
# whole shape of HP shifting, not just the mean.
poke_hp = timeline.dropna(subset=["hp"]).copy()
poke_hp["expansion"] = pd.Categorical(poke_hp["expansion"], categories=exp_order, ordered=True)

fig, ax = plt.subplots(figsize=(12, 7))
sns.violinplot(
    data=poke_hp, x="hp", y="expansion", order=exp_order,
    palette=KAG_COLORS, inner=None, linewidth=0.6, cut=0, ax=ax,
)
sns.pointplot(
    data=poke_hp, x="hp", y="expansion", order=exp_order,
    estimator=np.median, color=TEXT, markers="|", linestyles="", ax=ax,
)
ax.set_title("HP distribution per expansion (chronological order)")
ax.set_xlabel("HP"); ax.set_ylabel("Expansion")
plt.tight_layout(); plt.show()

# %% [notebook cell 61]
# Resolve the stage/type column defensively - the header contains a non-ASCII ''.
def _resolve(frame, *needles):
    """Return the first column whose name contains all needles (case-insensitive)."""
    for c in frame.columns:
        low = c.lower()
        if all(n.lower() in low for n in needles):
            return c
    return None

COL_STAGE_TYPE = _resolve(df, "stage", "type") or _resolve(df, "energy", "trainer")
COL_RULE_S    = _resolve(df, "rule")
COL_NAME_S    = _resolve(df, "card name")
COL_EFFECT_S  = _resolve(df, "effect")
COL_EXP_S     = _resolve(df, "expansion")

SUBPOOL_LABELS = ["ACE SPEC", "Pokmon Tool", "Stadium", "Special Energy"]

# Build a long-form subpool frame: ACE SPEC comes from the Rule column,
# the other three are values inside the Stage/Type column.
sub_frames = []
if COL_RULE_S is not None:
    ace = df[df[COL_RULE_S].astype(str).str.contains("ACE SPEC", case=False, na=False)].copy()
    ace["_subpool"] = "ACE SPEC"
    sub_frames.append(ace)
if COL_STAGE_TYPE is not None:
    for label in ["Pokmon Tool", "Stadium", "Special Energy"]:
        part = df[df[COL_STAGE_TYPE].astype(str) == label].copy()
        part["_subpool"] = label
        sub_frames.append(part)

subpool_df = pd.concat(sub_frames, ignore_index=True) if sub_frames else pd.DataFrame()
subpool_counts = subpool_df["_subpool"].value_counts().reindex(SUBPOOL_LABELS).fillna(0).astype(int)
subpool_counts.to_frame("rows")

# %% [notebook cell 62]
fig = go.Figure(go.Bar(
    x=subpool_counts.index.tolist(),
    y=subpool_counts.values,
    marker_color=KAG_COLORS[:len(subpool_counts)],
    text=subpool_counts.values,
    textposition="outside",
))
fig.update_layout(
    title="Sub-pool sizes - the under-examined corners of the card table",
    xaxis_title="Sub-pool",
    yaxis_title="Number of rows",
    height=380,
)
fig.show()

# %% [notebook cell 64]
# Signature mechanics per sub-pool: which keywords dominate the effect text?
KEYWORDS = ["draw", "search", "discard", "heal", "damage", "energy",
            "attach", "shuffle", "prevent", "knock out", "switch", "prize"]

def _kw_hits(texts, kw):
    """Count rows whose effect text mentions the keyword (case-insensitive)."""
    return int(texts.str.contains(kw, case=False, na=False).sum())

rows = []
if COL_EFFECT_S is not None and not subpool_df.empty:
    for label in SUBPOOL_LABELS:
        sub = subpool_df[subpool_df["_subpool"] == label]
        if sub.empty:
            continue
        txt = sub[COL_EFFECT_S].astype(str)
        denom = max(len(sub), 1)
        for kw in KEYWORDS:
            rows.append({"subpool": label, "keyword": kw,
                         "pct": 100 * _kw_hits(txt, kw) / denom})

kw_df = pd.DataFrame(rows)
kw_pivot = (kw_df.pivot(index="keyword", columns="subpool", values="pct")
                  .reindex(index=KEYWORDS, columns=SUBPOOL_LABELS)
                  .fillna(0))

fig, ax = plt.subplots(figsize=(9, 5.5))
sns.heatmap(kw_pivot, annot=True, fmt=".0f", cmap="magma",
            cbar_kws={"label": "% of sub-pool rows mentioning keyword"}, ax=ax)
ax.set_title("Signature mechanics by sub-pool (effect-text keyword frequency)")
ax.set_xlabel("")
ax.set_ylabel("Keyword")
plt.tight_layout()
plt.show()

# %% [notebook cell 66]
# Concrete examples: a few cards from each sub-pool with a short effect snippet.
if not subpool_df.empty and COL_NAME_S is not None and COL_EFFECT_S is not None:
    examples = (subpool_df
                .assign(effect_snippet=lambda d: d[COL_EFFECT_S].astype(str).str.replace(r"\s+", " ", regex=True).str.slice(0, 110) + "...")
                .groupby("_subpool", group_keys=False)
                .apply(lambda g: g[[COL_NAME_S, COL_EXP_S, "effect_snippet"]].drop_duplicates(subset=[COL_NAME_S]).head(3)))
    examples = examples.rename(columns={COL_NAME_S: "Card", COL_EXP_S: "Set"})
    display(examples)
else:
    print("Sub-pool example table unavailable - required columns missing.")

# %% [notebook cell 69]
import networkx as nx

def _find(frame, *needles):
    """Return the first column whose name contains all given substrings (case-insensitive)."""
    for c in frame.columns:
        low = c.lower()
        if all(n.lower() in low for n in needles):
            return c
    return None

COL_TYPE_G     = _find(df, "type") if _find(df, "type") and "resist" not in _find(df, "type").lower() else None
# Pick the plain 'Type' column (not 'Resistance (Type)')
for _c in df.columns:
    if _c.strip().lower() == "type":
        COL_TYPE_G = _c
        break
COL_WEAK_G = _find(df, "weak")
COL_STAGE_G = _find(df, "stage") or _find(df, "energy and trainer")

mask_poke = df[COL_STAGE_G].astype(str).str.contains("Pok", na=False) if COL_STAGE_G else df[COL_TYPE_G].notna()
pairs = (df.loc[mask_poke, [COL_TYPE_G, COL_WEAK_G]]
           .dropna()
           .astype(str))
pairs = pairs[(pairs[COL_TYPE_G] != "n/a") & (pairs[COL_WEAK_G] != "n/a")]
edge_counts = pairs.groupby([COL_TYPE_G, COL_WEAK_G]).size().reset_index(name="weight")
edge_counts.head()

# %% [notebook cell 70]
G = nx.DiGraph()
for _, r in edge_counts.iterrows():
    G.add_edge(r[COL_TYPE_G], r[COL_WEAK_G], weight=int(r["weight"]))

node_size = {n: int(df[df[COL_TYPE_G] == n].shape[0]) for n in G.nodes()}
pos = nx.spring_layout(G, seed=SEED, k=1.2)

edge_x, edge_y, edge_w = [], [], []
for u, v, d in G.edges(data=True):
    x0, y0 = pos[u]; x1, y1 = pos[v]
    edge_x += [x0, x1, None]
    edge_y += [y0, y1, None]
    edge_w.append(d["weight"])

max_w = max(edge_w) if edge_w else 1
edge_trace = go.Scatter(x=edge_x, y=edge_y, mode="lines",
                        line=dict(width=1.2, color="rgba(140,140,160,0.45)"),
                        hoverinfo="none")

node_x = [pos[n][0] for n in G.nodes()]
node_y = [pos[n][1] for n in G.nodes()]
node_text = [f"{n}<br>cards: {node_size[n]}" for n in G.nodes()]
sizes = [12 + (node_size[n] ** 0.5) * 3 for n in G.nodes()]

node_trace = go.Scatter(
    x=node_x, y=node_y, mode="markers+text",
    text=list(G.nodes()), textposition="top center",
    hovertext=node_text, hoverinfo="text",
    marker=dict(size=sizes, color=KAG_COLORS[1], line=dict(width=1, color="#222")),
)

fig = go.Figure(data=[edge_trace, node_trace])
fig.update_layout(title="Pokmon Type -> Weakness synergy graph (node size = card count)",
                  showlegend=False, height=WOW_FIG_HEIGHT,
                  xaxis=dict(visible=False), yaxis=dict(visible=False))
fig.show()

# %% [notebook cell 72]
top_edges = edge_counts.sort_values("weight", ascending=False).head(10).reset_index(drop=True)
top_edges.columns = ["Attacker Type", "Weak To", "Card count"]
top_edges

# %% [notebook cell 75]
# Locate the stage column defensively - the header contains a non-ASCII ''.
stage_col = next((c for c in df.columns if 'tage' in c and 'ype' in c), None)
n_basic_pool = int((df[stage_col].astype(str).str.contains('Basic Pok', na=False)).sum()) if stage_col else 958
print(f"Basic Pokmon rows available in the card pool: {n_basic_pool:,}")

# %% [notebook cell 76]
def simulate_mulligan_rate(n_basics: int, deck_size: int = 60, hand_size: int = 7, trials: int = 20_000, rng=None) -> float:
    """Return the probability of opening with zero Basic Pokmon in a 60-card deck."""
    rng = rng or np.random.default_rng(SEED)
    # 1 marks a Basic Pokmon, 0 marks anything else.
    deck_template = np.concatenate([np.ones(n_basics, dtype=np.int8),
                                    np.zeros(deck_size - n_basics, dtype=np.int8)])
    bricks = 0
    for _ in range(trials):
        hand = rng.choice(deck_template, size=hand_size, replace=False)
        if hand.sum() == 0:
            bricks += 1
    return bricks / trials

basic_counts = list(range(4, 21))
rates = [simulate_mulligan_rate(n) for n in tqdm(basic_counts, desc='Simulating')]
brick_df = pd.DataFrame({'basics_in_deck': basic_counts, 'mulligan_rate': rates})
brick_df.head()

# %% [notebook cell 77]
fig = go.Figure()
fig.add_trace(go.Scatter(x=brick_df['basics_in_deck'], y=brick_df['mulligan_rate']*100,
                        mode='lines+markers', line=dict(color=KAG_COLORS[0], width=3),
                        marker=dict(size=9, color=KAG_COLORS[1]),
                        hovertemplate='Basics: %{x}<br>Mulligan: %{y:.2f}%<extra></extra>'))
fig.add_hline(y=10, line_dash='dash', line_color=KAG_COLORS[2],
              annotation_text='10% comfort threshold', annotation_position='top right')
fig.update_layout(title='Mulligan Probability vs. Basic Pokmon Count (60-card deck, 7-card hand)',
                  xaxis_title='Number of Basic Pokmon in deck',
                  yaxis_title='Opening-hand brick rate (%)',
                  height=WOW_FIG_HEIGHT)
fig.show()

# %% [notebook cell 80]
# Defensive column resolution (some headers carry non-ASCII characters).
def _col(*needles):
    """Return the first column whose name contains all given substrings (case-insensitive)."""
    for c in df.columns:
        low = c.lower()
        if all(n.lower() in low for n in needles):
            return c
    return None

C_ID       = _col('card', 'id')
C_HP       = _col('hp')
C_DAMAGE   = _col('damage')
C_COST     = _col('cost')
C_TYPE     = 'Type' if 'Type' in df.columns else _col('type')
C_STAGE    = _col('stage')
C_EXP      = _col('expansion')
C_RULE     = _col('rule')

[C_ID, C_HP, C_DAMAGE, C_COST, C_TYPE, C_STAGE, C_EXP, C_RULE]

# %% [notebook cell 81]
# Coerce numeric fields and parse the {X} energy cost glyphs into a total cost count.
def _to_num(s):
    """Coerce a value to float, treating 'n/a'/blank as NaN and stripping non-digits."""
    if pd.isna(s):
        return np.nan
    txt = str(s).strip().lower()
    if txt in ('', 'n/a', 'na', 'none'):
        return np.nan
    digits = ''.join(ch for ch in txt if ch.isdigit() or ch == '.')
    try:
        return float(digits) if digits else np.nan
    except ValueError:
        return np.nan

def _cost_count(s):
    """Count {X} energy glyphs in a Cost string; return 0 for n/a."""
    if pd.isna(s):
        return 0
    txt = str(s)
    if txt.strip().lower() in ('n/a', 'na', ''):
        return 0
    return txt.count('{')

model_df = df.copy()
model_df['_hp_num']     = model_df[C_HP].apply(_to_num)
model_df['_dmg_num']    = model_df[C_DAMAGE].apply(_to_num)
model_df['_cost_total'] = model_df[C_COST].apply(_cost_count)

# Keep only rows with a numeric Damage value (drop status / non-attacking moves).
model_df = model_df.dropna(subset=['_dmg_num']).reset_index(drop=True)
print(f"Modeling rows: {len(model_df):,}  |  unique cards: {model_df[C_ID].nunique():,}")
model_df[['_hp_num','_dmg_num','_cost_total']].describe().round(2)

# %% [notebook cell 82]
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import mean_absolute_error, r2_score
try:
    from sklearn.metrics import root_mean_squared_error
    def _rmse(y, p): return root_mean_squared_error(y, p)
except ImportError:
    from sklearn.metrics import mean_squared_error
    def _rmse(y, p): return float(np.sqrt(mean_squared_error(y, p)))

# OneHotEncoder API differs across sklearn versions.
try:
    _ohe = OneHotEncoder(handle_unknown='ignore', sparse_output=False)
except TypeError:
    _ohe = OneHotEncoder(handle_unknown='ignore', sparse=False)

num_features = ['_hp_num', '_cost_total']
cat_features = [c for c in [C_TYPE, C_STAGE, C_EXP, C_RULE] if c is not None]

X = model_df[num_features + cat_features].copy()
X[num_features] = X[num_features].fillna(X[num_features].median())
X[cat_features] = X[cat_features].fillna('n/a').astype(str)
y = model_df['_dmg_num'].values
groups = model_df[C_ID].values

pre = ColumnTransformer([
    ('num', 'passthrough', num_features),
    ('cat', _ohe, cat_features),
])
print(f"Features - numeric: {num_features}  categorical: {cat_features}")

# %% [notebook cell 83]
# Try LightGBM, otherwise fall back to sklearn's HistGradientBoosting.
try:
    from lightgbm import LGBMRegressor
    gbm = LGBMRegressor(
        n_estimators=600, learning_rate=0.05, num_leaves=63,
        min_child_samples=10, subsample=0.9, colsample_bytree=0.9,
        random_state=SEED, verbosity=-1,
    )
    gbm_name = 'LightGBM'
except Exception:
    from sklearn.ensemble import HistGradientBoostingRegressor
    gbm = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, random_state=SEED)
    gbm_name = 'HistGradientBoosting'

models = {
    'Mean baseline': None,
    'Ridge':         Pipeline([('pre', pre), ('reg', Ridge(alpha=1.0, random_state=SEED))]),
    gbm_name:        Pipeline([('pre', pre), ('reg', gbm)]),
}

gkf = GroupKFold(n_splits=5)
results = {name: {'mae': [], 'rmse': [], 'r2': [], 'pred': np.zeros_like(y, dtype=float)} for name in models}

for fold, (tr, va) in enumerate(tqdm(list(gkf.split(X, y, groups)), desc='GroupKFold')):
    X_tr, X_va = X.iloc[tr], X.iloc[va]
    y_tr, y_va = y[tr], y[va]
    for name, mdl in models.items():
        if mdl is None:
            pred = np.full_like(y_va, fill_value=y_tr.mean(), dtype=float)
        else:
            mdl.fit(X_tr, y_tr)
            pred = mdl.predict(X_va)
        results[name]['pred'][va] = pred
        results[name]['mae'].append(mean_absolute_error(y_va, pred))
        results[name]['rmse'].append(_rmse(y_va, pred))
        results[name]['r2'].append(r2_score(y_va, pred))

score_df = pd.DataFrame({
    name: {
        'MAE':  np.mean(r['mae']),
        'RMSE': np.mean(r['rmse']),
        'R2':   np.mean(r['r2']),
    } for name, r in results.items()
}).T.round(3)
score_df

# %% [notebook cell 85]
# Residual analysis for the champion model: predicted vs actual + residual-vs-cost.
champ = gbm_name
pred = results[champ]['pred']
resid = y - pred

fig, axes = plt.subplots(1, 2, figsize=(13, 5))
axes[0].scatter(pred, y, s=12, alpha=0.45, color=KAG_COLORS[0])
lims = [0, float(max(y.max(), pred.max())) * 1.05]
axes[0].plot(lims, lims, '--', color=KAG_COLORS[2], lw=1)
axes[0].set(xlim=lims, ylim=lims, xlabel='Predicted damage', ylabel='Actual damage',
            title=f'{champ}: predicted vs actual')

axes[1].scatter(model_df['_cost_total'], resid, s=12, alpha=0.45, color=KAG_COLORS[1])
axes[1].axhline(0, color=KAG_COLORS[2], lw=1, ls='--')
axes[1].set(xlabel='Total energy cost (parsed)', ylabel='Residual (actual - predicted)',
            title=f'{champ}: residuals vs cost')
for ax in axes:
    ax.grid(True, alpha=0.3)
plt.tight_layout(); plt.show()

# %% [notebook cell 90]
# Build a compact handoff frame from whatever engineered columns exist in this session.
handoff_cols = [c for c in [
    'Card ID', 'Card Name', 'Expansion', 'Rule', 'Category', 'Type',
    'Weakness', 'Resistance (Type)', 'Move Name',
    'HP_num', 'Damage_num', 'Retreat_num', 'CostTotal', 'DPE'
] if c in df.columns]

handoff = df[handoff_cols].copy() if handoff_cols else df.copy()
out_path = Path('/kaggle/working/card_features_clean.parquet')
try:
    handoff.to_parquet(out_path, index=False)
    saved = out_path
except Exception:
    saved = out_path.with_suffix('.csv')
    handoff.to_csv(saved, index=False)

print(f'Saved {len(handoff):,} rows x {handoff.shape[1]} cols -> {saved}')
handoff.head()
