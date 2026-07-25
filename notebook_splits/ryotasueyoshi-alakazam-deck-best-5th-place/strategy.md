# Pokémon TCG Deck Image Renderer

> Extracted from `ryotasueyoshi__alakazam-deck-best-5th-place.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG Deck Image Renderer

This notebook creates deck images from a 60-card deck list.

It is designed for **The Pokémon Company - PTCG AI Battle Challenge Simulation**.

The goal is simple:

- define or read a deck
- write `deck.csv`
- extract only the needed card pages from the official PDF
- create English and Japanese deck images

This notebook does **not** generate new card art.  
It only crops card images from the official PDF files and arranges them into one image.

<!-- notebook cell 2 -->

## Deck setup

There are two ways to provide a deck.

1. Use a hardcoded Python list of 60 Card IDs.
2. Read an existing `deck.csv`.

For a first notebook, the hardcoded list is usually easiest.  
When you test many decks, keeping each deck as a separate `deck.csv` can be more convenient.

<!-- notebook cell 5 -->

## Important note about the card CSV files

`deck.csv` is simple.  
It is just a 60-line list of Card IDs, so reading it with `splitlines()` is fine.

The official card data CSV files are different.

They can contain quoted multiline text, for example an effect explanation with line breaks inside one CSV field.  
So we should **not** parse the card data CSV with `splitlines()`.

This notebook reads card data with `pandas.read_csv`, which understands quoted multiline CSV fields.

<!-- notebook cell 6 -->

## Deck image settings

The paths below assume the competition dataset is attached to the Kaggle Notebook.

The key assumption is:

> PDF page 40 is the first unique card in the card CSV.

The page number here is human-style, 1-indexed.  
Python PDF libraries use 0-indexed page indices internally, so the code handles that conversion.

<!-- notebook cell 8 -->

## Helper functions

The functions below do four things:

1. Get the deck from the notebook variable `deck`, or from `deck.csv`.
2. Read the card data CSV safely.
3. Convert Card IDs to PDF page indices.
4. Crop card images from the PDF and render a deck grid.

<!-- notebook cell 10 -->

## Render English and Japanese deck images

This cell creates:

- `deck_en.jpg`
- `deck_jp.jpg`

Only the Card IDs that appear in the deck are processed.  
The notebook does not scan every PDF page.

<!-- notebook cell 12 -->

## Output files

The generated images are saved under the notebook working directory.

In Kaggle Notebooks, this usually means:

- `/kaggle/working/deck_en.jpg`
- `/kaggle/working/deck_jp.jpg`

These images are only for understanding and explanation.  
They do not need to be included in `submission.tar.gz`.

![スクリーンショット 2026-06-18 150839.png](attachment:462d66ce-f28a-4c5a-986b-65e4bcc5bb78.png)
