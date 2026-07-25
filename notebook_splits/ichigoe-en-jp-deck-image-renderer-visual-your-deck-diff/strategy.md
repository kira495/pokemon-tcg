# Pokémon TCG Deck Image Renderer + Visual Deck Diff

> Extracted from `ichigoe__en-jp-deck-image-renderer-visual-your-deck-diff.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

![deck_diff_en.jpg](attachment:d7ba93c9-092e-4c85-8028-5ababd9eac65.jpg)

<!-- notebook cell 2 -->

![deck_en.jpg](attachment:12c1a415-ccb1-4c9a-a8c9-64a5060cf12d.jpg)

<!-- notebook cell 3 -->

# Pokémon TCG Deck Image Renderer + Visual Deck Diff

This notebook turns a 60-card Pokémon TCG deck list into shareable card images.

It now also compares two deck lists and shows the visual difference.

<!-- notebook cell 4 -->

## What changed from the previous version

Previous version:

- Render one deck as `deck_en.jpg`
- Render one deck as `deck_jp.jpg`
- Write a simple `deck.csv`

This version adds:

- Visual deck comparison between `BEFORE_DECK` and `AFTER_DECK`
- `deck_diff_en.jpg` and `deck_diff_jp.jpg`
- `deck_diff.csv` for exact count changes
- `deck_changelog.md` for Kaggle Discussion or notebook comments
- A realistic Lucario demo diff that keeps Mega Lucario ex as the main attacker

This notebook still does **not** run battles, agents, self-play, or simulations.
It is only a deck visualization and comparison utility.

<!-- notebook cell 5 -->

## How to use this notebook

There are two independent parts.

### Part A: render one deck

Use `HARD_CODED_DECK` or an external `deck.csv`.
The notebook writes `deck.csv`, then renders:

- `deck_en.jpg`
- `deck_jp.jpg`

### Part B: compare two decks

Use the demo lists:

- `BEFORE_DECK`
- `AFTER_DECK`

The notebook renders the visual diff:

- `deck_diff_en.jpg`
- `deck_diff_jp.jpg`
- `deck_diff.csv`
- `deck_changelog.md`

The demo is intentionally simple:

> current Lucario list → consistency and recovery Lucario list

You can replace the Card IDs later with your own deck versions.

<!-- notebook cell 8 -->

## Important note about the card CSV files

`deck.csv` is simple.  
It is just a 60-line list of Card IDs, so reading it with `splitlines()` is fine.

The official card data CSV files are different.

They can contain quoted multiline text, for example an effect explanation with line breaks inside one CSV field.  
So we should **not** parse the card data CSV with `splitlines()`.

This notebook reads card data with `pandas.read_csv`, which understands quoted multiline CSV fields.

<!-- notebook cell 9 -->

## Image and output settings

The paths below assume the competition dataset is attached to the Kaggle Notebook.

The key assumption is:

> PDF page 40 is the first unique card in the card CSV.

The page number here is human-style, 1-indexed.  
Python PDF libraries use 0-indexed page indices internally, so the code handles that conversion.

The same PDF cropping logic is used for both:

- normal deck images
- visual deck diff images

<!-- notebook cell 11 -->

## Helper functions

The functions below do six things:

1. Get the deck from the notebook variable `deck`, or from `deck.csv`.
2. Read the official card data CSV safely.
3. Convert Card IDs to PDF page indices.
4. Crop card images from the official PDF.
5. Render a normal deck grid.
6. Render a visual deck diff grid and write a small changelog.

The diff functions reuse the same CSV/PDF mapping logic as the original renderer.
That keeps the new feature small and avoids changing the existing deck image behavior.

<!-- notebook cell 13 -->

## Render English and Japanese deck images

This cell creates:

- `deck_en.jpg`
- `deck_jp.jpg`

Only the Card IDs that appear in the deck are processed.  
The notebook does not scan every PDF page.

<!-- notebook cell 15 -->

## Render visual deck diff

This cell compares `BEFORE_DECK` and `AFTER_DECK`.

For the demo, the change is intentionally realistic rather than random:

- keep Mega Lucario ex as the main attacker
- increase Riolu for more stable setup
- add Ultra Ball and Night Stretcher
- change the ACE SPEC slot from Hero's Cape to Unfair Stamp
- slightly trim the secondary Hariyama line, Poké Pad, Carmine, and Fighting Energy

Outputs:

- `deck_diff_en.jpg`
- `deck_diff_jp.jpg`
- `deck_diff.csv`
- `deck_changelog.md`

<!-- notebook cell 17 -->

## Output files

The generated files are saved under the notebook working directory.

In Kaggle Notebooks, this usually means `/kaggle/working`.

Normal deck outputs:

- `/kaggle/working/deck.csv`
- `/kaggle/working/deck_en.jpg`
- `/kaggle/working/deck_jp.jpg`

Visual deck diff outputs:

- `/kaggle/working/deck_diff_en.jpg`
- `/kaggle/working/deck_diff_jp.jpg`
- `/kaggle/working/deck_diff.csv`
- `/kaggle/working/deck_changelog.md`

These files are for understanding, sharing, and explaining deck changes.
They do **not** need to be included in `submission.tar.gz`.

The notebook intentionally avoids simulations, agents, battle APIs, matchup tests, and win-rate claims.
