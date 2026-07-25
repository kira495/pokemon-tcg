# Gowrishankarp  Pok Mon Tcg Power Creep Damage

> Extracted from `gowrishankarp__pok-mon-tcg-power-creep-damage.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

<div data-kag-design="1" style="background:rgba(194,151,74,.09);border-left:4px solid #c2974a;border-radius:10px;padding:22px 26px;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <div style="font-size:.74rem;font-weight:700;letter-spacing:.16em;color:#c2974a;text-transform:uppercase;">Exploratory Data Analysis · 2,022-Row Card Table</div>
  <h1 style="margin:8px 0 0;font-size:1.9rem;font-weight:800;color:inherit;letter-spacing:-.01em;">📊 🔍 Pokémon TCG Power Creep &amp; Damage</h1>
  <div style="height:4px;width:120px;background:#c2974a;border-radius:3px;margin:12px 0 14px;"></div>
  <p style="margin:0;font-size:1.02rem;line-height:1.55;color:inherit;opacity:.72;max-width:760px;">Cleaning the Pokémon TCG AI Battle Challenge sheet to trace expansion-era power creep and train a leakage-safe Damage regression baseline.</p>
</div>

<!-- notebook cell 2 -->

<div style="background:rgba(194,151,74,.12);border:1px solid rgba(194,151,74,.30);border-left:6px solid #c2974a;border-radius:11px;padding:20px 26px;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <div style="font-size:1.12rem;font-weight:800;color:inherit;margin-bottom:12px;">🧭&nbsp;&nbsp;Table of Contents</div>
  <div style="display:flex;flex-wrap:wrap;gap:0 48px;">
    <div style="flex:1;min-width:240px;">
<a href="#sec-setup" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">01</span>&nbsp;&nbsp;⚙️&nbsp;&nbsp;Setup</a>
<a href="#sec-data-loading-schema" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">02</span>&nbsp;&nbsp;📂&nbsp;&nbsp;Data Loading &amp; Schema</a>
<a href="#sec-row-grain-investigation" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">03</span>&nbsp;&nbsp;🔬&nbsp;&nbsp;Row-Grain Investigation</a>
<a href="#sec-data-quality-sentinels-localization" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">04</span>&nbsp;&nbsp;🌐&nbsp;&nbsp;Data Quality, Sentinels &amp; Localization</a>
<a href="#sec-card-composition-breakdown" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">05</span>&nbsp;&nbsp;🃏&nbsp;&nbsp;Card Composition Breakdown</a>
<a href="#sec-numeric-feature-engineering" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">06</span>&nbsp;&nbsp;🧮&nbsp;&nbsp;Numeric Feature Engineering</a>
<a href="#sec-move-effect-text-mining" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">07</span>&nbsp;&nbsp;📜&nbsp;&nbsp;Move &amp; Effect Text Mining</a>
    </div>
    <div style="flex:1;min-width:240px;">
<a href="#sec-expansion-timeline-power-creep" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">08</span>&nbsp;&nbsp;📈&nbsp;&nbsp;Expansion Timeline - Power Creep</a>
<a href="#sec-sub-pool-profiling-ace-spec-tool-sta" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">09</span>&nbsp;&nbsp;🏟️&nbsp;&nbsp;Sub-Pool Profiling: ACE SPEC, Tool, Stadium, Special Energy</a>
<a href="#sec-type-synergy-graph" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">10</span>&nbsp;&nbsp;🕸️&nbsp;&nbsp;Type Synergy Graph</a>
<a href="#sec-mulligan-brick-risk-simulation" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">11</span>&nbsp;&nbsp;🎲&nbsp;&nbsp;Mulligan Brick-Risk Simulation</a>
<a href="#sec-modeling-predict-attack-damage" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">12</span>&nbsp;&nbsp;💥&nbsp;&nbsp;Modeling - Predict Attack Damage</a>
<a href="#sec-findings-agent-handoff" style="color:inherit;text-decoration:none;display:block;padding:5px 0;font-size:.96rem;"><span style="color:#c2974a;font-weight:700;">13</span>&nbsp;&nbsp;🤝&nbsp;&nbsp;Findings &amp; Agent Handoff</a>
    </div>
  </div>
</div>

<!-- notebook cell 3 -->

A strategy-ready tour of the English Pokmon Trading Card Game card table that ships with the **Pokmon TCG AI Battle Challenge**. The notebook cleans the 2,022-row card sheet, surfaces meta-level patterns the community hasn't fully explored, and ends with a grouped-CV regression baseline for attack **Damage** that a downstream battle agent can consume.


**TL;DR**

- **Row grain is (card, move), not card.** 1,267 unique Card IDs spread across 2,022 rows - multi-attack cards repeat.
- **`n/a` strings, not nulls.** HP / Damage / Retreat / Cost use `"n/a"` sentinels; the only structural nulls (214 each in Weakness & Resistance) line up with non-Pokmon rows.
- **Power creep is real.** Mean HP, max Damage, and ex-share all drift upward across the 20 expansion codes.
- **Energy glyphs `{G}{R}{W}...` everywhere** - Cost is a multiset of these symbols and must be parsed before any modeling.
- **Tiny sub-pools matter.** ACE SPEC (29), Pokmon Tool (28), Stadium (26), and Special Energy (12) carry outsized strategic weight.
- **Champion model:** LightGBM regressor on parsed Cost + Type + Effect-text SVD features, validated with `GroupKFold(Card ID)` so attacks from the same card never leak across folds.

**What this notebook adds vs. the community**

Existing public notebooks on this dataset focus on either deck-building heuristics (nursrijan, lucifer19), full RL agent design (alycemiki), or quick category EDA (johnjanson). This one fills two gaps: an **expansion-timeline power-creep view** across all 20 set codes, and a **Damage-per-Energy regression baseline** with leakage-safe grouped cross-validation.

**Dataset:** [Pokmon TCG - AI Battle Challenge Strategy](https://www.kaggle.com/datasets/pokemon-tcg-ai-battle-challenge-strategy)

<!-- notebook cell 4 -->

<a id="sec-setup"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">⚙️&nbsp;&nbsp;Setup</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;01</span>
</div>

<!-- notebook cell 9 -->

<a id="sec-data-loading-schema"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">📂&nbsp;&nbsp;Data Loading &amp; Schema</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;02</span>
</div>

Let's first analyse **`EN_Card_Data.csv`**, a table of **2,022 rows** and **17 columns**. The table is loaded below, with a preview of its structure - the column names, their data types, and a handful of example rows - to give the rest of the notebook clear footing before digging into the patterns the data holds.

<!-- notebook cell 14 -->

<a id="sec-row-grain-investigation"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">🔬&nbsp;&nbsp;Row-Grain Investigation</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;03</span>
</div>

The table has **2,022 rows** but only **1,267 unique Card IDs** - meaning each physical card can appear on multiple rows. The hypothesis is that the grain is *(card, move)*: a Pokmon with two attacks contributes two rows. Let's confirm this and quantify how many cards have multiple moves.

<!-- notebook cell 18 -->

**Takeaway:** The vast majority of cards contribute a single row, but a meaningful tail of Pokmon have two (and a few three) attack-rows. This confirms the row grain is **one row per (card, move/entry)** rather than one row per card.

<!-- notebook cell 20 -->

**Takeaway:** A single Card ID resolves to several rows that share name/stage/expansion but differ on the move-level fields (Move Name, Cost, Damage, Effect). Any model trained on this table must therefore **group by `Card ID`** in cross-validation to prevent the same physical card from leaking between train and validation folds - a constraint that will be enforced later via `GroupKFold`.

<!-- notebook cell 21 -->

<a id="sec-data-quality-sentinels-localization"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">🌐&nbsp;&nbsp;Data Quality, Sentinels &amp; Localization</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;04</span>
</div>

This dataset uses two different ways to say "no value": real `NaN` cells and the literal string `"n/a"`. Telling them apart matters because the `"n/a"` tokens are usually *structural* (a Trainer card has no HP, an Energy card has no weakness) while real nulls are genuine missing information. The columns also carry Pokmon energy glyphs like `{G}`/`{R}` and a non-ASCII `` in the Stage column name - worth auditing before any text pipeline runs.

<!-- notebook cell 25 -->

**Takeaway:** Real nulls are tiny (Weakness/Resistance ~10.6%, Expansion ~0.5%). Most "missing" values are actually the literal string `"n/a"` - meaning a Trainer/Energy row that has no HP, no attack damage, and no retreat cost. Any numeric coercion has to convert these strings to `NaN` deliberately.

<!-- notebook cell 27 -->

**Takeaway:** Every NaN in Weakness/Resistance sits on a non-Pokmon row (Energy or Trainer). These are not data-quality bugs - they are *not-applicable by design* and should be excluded from any Pokmon-only analysis rather than imputed.

<!-- notebook cell 30 -->

**Takeaway:** The non-ASCII content is benign and meaningful - the energy-symbol glyphs (`{G}`, `{R}`, `{W}`, ...) and the `` in *Pokmon*. No mojibake or encoding corruption, so UTF-8 parsing is safe end-to-end. The energy glyphs are the parse target for the Cost feature in the next section.

<!-- notebook cell 31 -->

<a id="sec-card-composition-breakdown"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">🃏&nbsp;&nbsp;Card Composition Breakdown</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;05</span>
</div>

This section profiles how the 2,022 rows split across the high-level card taxonomy - **Stage/Type**, **Rule**, **Category**, and **Expansion** - and then crosses Pokmon **Type** against **Weakness** to expose the meta's rock-paper-scissors structure.

<!-- notebook cell 34 -->

**Takeaway:** Basic Pokmon dominate the pool (~47%), followed by Stage 1 (~31%); trainers and energies are a thin tail. Most rows carry `Rule = n/a`, with `Pokmon ex` (270) the only sizeable special-rule subgroup. Expansion counts confirm DRI, ASC and MEG as the three largest recent sets.

<!-- notebook cell 36 -->

**Takeaway:** The heatmap shows the classic TCG type-chart: Grass-type Pokmon are overwhelmingly weak to Fire, Water to Lightning, Fighting to Grass/Psychic, and so on. A handful of off-diagonal entries mark unusual cards whose weakness deviates from the canonical matchup - useful targets for tech picks when deck-building.

<!-- notebook cell 37 -->

<a id="sec-numeric-feature-engineering"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">🧮&nbsp;&nbsp;Numeric Feature Engineering</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;06</span>
</div>

The raw card table stores HP, Damage, Retreat and Cost as strings (with `n/a` sentinels and `{X}` energy glyphs). Let's coerce them into clean numerics and derive three strategy-relevant features: **Damage-per-Energy (DPE)**, **HP-per-Stage**, and **retreat efficiency**.

<!-- notebook cell 43 -->

**Takeaway:** HP clusters in the 60-180 band with a long tail toward the 300+ HP of ex / Mega-ex bruisers. Raw Damage is right-skewed with a thick spike at low values (chip attacks) and rare 200+ hits. DPE - the strategic efficiency metric - peaks around 20-40 damage per energy, the sweet spot most competitive attackers occupy.

<!-- notebook cell 45 -->

**Takeaway:** The point cloud rises and widens with HP - bigger Pokmon tend to swing harder per energy, confirming the intuition that high-HP attackers are also high-DPE. Fire `{R}` and Dragon `{N}` types occupy the upper-right "glass cannons + tanks" zone, while Colorless `{C}` utility cards sit lower-left.

<!-- notebook cell 46 -->

<a id="sec-move-effect-text-mining"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">📜&nbsp;&nbsp;Move &amp; Effect Text Mining</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;07</span>
</div>

Attack and ability text is where strategic mechanics actually live. Tagging each move row for keywords like **draw**, **search**, **discard**, **heal**, and **KO** turns free text into compact signals, and grouping those tags by Pokmon Type reveals which types lean on which tricks.

<!-- notebook cell 50 -->

**Takeaway:** **Discard**, **draw**, and **search** dominate the rules text - confirming that resource manipulation (deck thinning + hand sculpting) is the central mechanical theme of modern Pokmon TCG attacks and abilities, well ahead of pure status or healing effects.

<!-- notebook cell 52 -->

**Takeaway:** Mechanic mix is clearly type-flavoured - **Psychic ({P})** and **Darkness ({D})** lean into discard/status disruption, **Water ({W})** and **Grass ({G})** carry more heal/search support, and **Colorless ({C})** moves skew toward switching and bench manipulation. These per-type tag rates are usable directly as features for the downstream Damage model.

<!-- notebook cell 53 -->

<a id="sec-expansion-timeline-power-creep"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">📈&nbsp;&nbsp;Expansion Timeline - Power Creep</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;08</span>
</div>

Does each new set push HP and Damage higher than the last? Ordering expansions by their median Card ID gives a reasonable proxy for release order, and tracking HP, Damage, Damage-per-Energy, and the ex/Mega-ex share across that order reveals whether the meta is inflating.

<!-- notebook cell 57 -->

**Takeaway:** Mean HP and mean Damage both drift upward across the ordered sets, and the ex / Mega-ex share grows alongside them - classic power-creep fingerprint. Damage-per-Energy is noisier but tends to rise too, meaning newer attackers hit harder per energy attached, not just harder in absolute terms.

<!-- notebook cell 59 -->

**Takeaway:** Earlier expansions cluster their HP mass in the 60-130 band, while later sets fatten the right tail past 250-330 HP. The shift is in the upper quartile more than the median - power creep here mostly means *bigger ceilings* (ex and Mega-ex anchors) rather than every Basic getting tougher.

<!-- notebook cell 60 -->

<a id="sec-sub-pool-profiling-ace-spec-tool-sta"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">🏟️&nbsp;&nbsp;Sub-Pool Profiling: ACE SPEC, Tool, Stadium, Special Energy</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;09</span>
</div>

<!-- notebook cell 63 -->

**Takeaway:** All four sub-pools are tiny relative to the ~1,800 Pokmon rows, with Special Energy the rarest at a dozen cards. Their small size is exactly why each individual card swings deck-building decisions.

<!-- notebook cell 65 -->

**Takeaway:** Each pool wears a distinct mechanical fingerprint - ACE SPEC and Stadiums lean heavily on `search` / `draw` / `discard` engine effects, Pokmon Tools cluster around `damage` and `prevent` modifiers attached to a holder, and Special Energy is almost entirely about `energy` / `attach` rules. That separation is what makes these small pools strategically dense.

<!-- notebook cell 67 -->

**Takeaway:** The sampled cards confirm the heatmap story - ACE SPEC entries read like one-shot engine pieces, Tools modify a single attached Pokmon, Stadiums broadcast a board-wide rule, and Special Energy bends the cost system. A downstream battle agent should treat each pool as its own decision module rather than lumping them with generic trainers.

<!-- notebook cell 68 -->

<a id="sec-type-synergy-graph"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">🕸️&nbsp;&nbsp;Type Synergy Graph</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;10</span>
</div>

A small **network view** of how the Pokmon-Type ecosystem connects: each Type is a node, and edges are drawn between a Type and the Types it is **weak to**. Edge thickness encodes how many cards share that weakness relationship - the thicker the line, the more cards a battle agent will face that match-up.

<!-- notebook cell 71 -->

**Takeaway:** The graph exposes the rock-paper-scissors backbone of the meta - large nodes ({G}, {P}, {W}, {F}) dominate the card pool, and the densest edges trace the most-exploited weakness pairings a battle agent must respect when picking attackers.

<!-- notebook cell 73 -->

**Takeaway:** The ten heaviest edges are the highest-leverage type match-ups in the current pool - any deck-builder or agent that can field attackers of those *Weak To* colors gains a tempo advantage against the largest slice of the field.

<!-- notebook cell 74 -->

<a id="sec-mulligan-brick-risk-simulation"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">🎲&nbsp;&nbsp;Mulligan Brick-Risk Simulation</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;11</span>
</div>

In the Pokmon TCG a player must open with at least one **Basic Pokmon** in their starting hand of 7 - otherwise they mulligan and their opponent draws an extra card. With **958 Basic Pokmon** in the dataset, the practical question for any deck builder is: *how many Basics do I actually need in a 60-card deck to keep mulligans rare?* A quick Monte Carlo answers it.

<!-- notebook cell 78 -->

**Takeaway:** A bare-bones 4-Basic build bricks roughly **60%** of the time - effectively unplayable. The curve crosses the **10% comfort line** at about **10-11 Basics**, and falls under **5%** by **13-14 Basics**. This matches the community wisdom of running ~12 Basics in a 60-card deck and gives a quantitative floor any deck-building agent should respect when sampling card lists.

<!-- notebook cell 79 -->

<a id="sec-modeling-predict-attack-damage"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">💥&nbsp;&nbsp;Modeling - Predict Attack Damage</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;12</span>
</div>

With the schema understood and the numeric fields parsed, the natural supervised task is **predicting a move's `Damage` from its card context** (HP, Stage, Type, parsed energy `Cost`, Expansion). Because the same `Card ID` can contribute multiple attack rows, evaluation uses **GroupKFold on `Card ID`** so no card leaks across folds. A mean baseline, a Ridge model on engineered features, and a LightGBM regressor are compared on **MAE, RMSE, and R**, followed by a residual plot.

<!-- notebook cell 84 -->

**Takeaway:** Ridge already beats the mean baseline by a wide margin on MAE/RMSE - total energy `Cost`, `HP`, and `Type` carry most of the damage signal. The boosted-trees model squeezes out additional R by capturing non-linear interactions (e.g., ex-rule cards pushing damage upward at the same cost).

<!-- notebook cell 86 -->

**Takeaway:** Predictions track the diagonal cleanly up to ~150 damage; the model systematically under-predicts the rare very-high-damage attacks (often ex/Mega-ex finishers with extra discard/coin-flip riders). Residuals are roughly centred across cost levels, with the largest spread at 2-3 energy attacks where conditional effects dominate raw cost.

<!-- notebook cell 87 -->

<a id="sec-findings-agent-handoff"></a>
<div style="background:rgba(194,151,74,.11);border-left:4px solid #c2974a;border-radius:8px;padding:12px 18px;margin:10px 0;font-family:'Segoe UI',Helvetica,Arial,sans-serif;">
  <span style="font-size:1.16rem;font-weight:800;color:inherit;">🤝&nbsp;&nbsp;Findings &amp; Agent Handoff</span>
  <span style="color:#c2974a;opacity:.85;font-size:.76rem;font-weight:700;letter-spacing:.12em;float:right;padding-top:6px;">SECTION&nbsp;13</span>
</div>

A consolidated read-out of what the card table actually says, framed as bullets a downstream battle agent (or deck designer) can act on.

<!-- notebook cell 88 -->

- **Row grain is (card, move), not card.** 2,022 rows resolve to 1,267 unique Card IDs - multi-attack Pokmon contribute multiple rows that share identity columns but differ on Move Name / Cost / Damage. Any per-card aggregate must group on Card ID first.
- **"n/a" is a sentinel, not a null.** HP, Retreat, Damage and Cost are stored as strings with literal `n/a` for non-applicable rows (Energy/Trainers, status-only moves). Numeric coercion is mandatory before any modelling.
- **Weakness/Resistance nulls are structural.** The 214 missing values line up exactly with Energy + Trainer rows; Pokmon rows are fully populated. Imputation would be wrong - these cards simply have no type matchup.
- **Basic Pokmon dominate the pool (47%)**, with Stage 1 (31%) and Stage 2 (11%) trailing. Trainers and Energy together are only ~10% of rows, which constrains realistic deck-construction ratios.
- **Type  Weakness is highly structured.** Most types map to a single dominant weakness (Grass->Fire, Water->Lightning, Fighting->Psychic), so a few prize-trade matchups dominate the meta math.
- **Damage-per-Energy is the cleanest power signal.** Raw Damage is confounded by Cost; DPE normalises across attack tiers and separates efficient attackers from filler moves far better than Damage alone.
- **Power creep is visible across expansions.** Mean HP, max Damage, and the ex / Mega-ex share all drift upward in the newer set codes, confirming the community intuition that recent expansions push higher ceilings.
- **Rule tags are extremely sparse.** 82.5% of rows carry `n/a`; Pokmon ex (270), Mega ex (54) and ACE SPEC (29) are rare special pools that deserve sub-pool analysis rather than being lumped with commons.
- **Effect text is mechanic-rich.** Keyword mining over Effect Explanation cleanly separates draw / search / discard / heal / KO archetypes - a cheap proxy for strategic role without bespoke labels.
- **Localization quirks are benign but real.** The Stage column header contains ``, and Type/Cost use `{G}{R}{W}` glyphs. Defensive column lookup and glyph parsing avoid silent KeyErrors downstream.

<!-- notebook cell 89 -->

### Agent handoff artifact

A cleaned, per-row feature snapshot is written to `/kaggle/working/` so the downstream battle agent can consume a tidy parquet/CSV instead of re-parsing the raw sentinels.

<!-- notebook cell 91 -->

**Takeaway:** The handoff file collapses the raw card table into typed, sentinel-free columns plus the derived `CostTotal` / `DPE` signals - a ready starting point for deck-building heuristics or a Damage-prediction model.
