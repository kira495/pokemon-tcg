# PTCG Card List Viewer & Deck Building Tool

> Extracted from `taikimori__english-ptcg-card-list-viewer-deck-build.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

![image.png](attachment:47fa64ac-9a43-4ff5-8ff3-689a18532a4a.png)

<!-- notebook cell 2 -->

# PTCG Card List Viewer & Deck Building Tool
This tool helps you browse cards and build decks.

- Browse all cards, with text search and filters by type and card kind (Basic, Supporter, etc.).
- Select cards to build a deck, then export it as a `deck.csv`.

As with any card game, once the metagame matures the top decks tend to converge. Finding a new way to play (a new deck) becomes an important edge for winning.

But browsing 1000+ cards in the PDF while building a deck takes time, so this tool brings browsing, search, deck building, and csv export together in one place.

<!-- notebook cell 3 -->

## Outline
1. Locate the CSV and PDF under `/kaggle/input`
2. Write the HTML generator script to `/kaggle/working`
3. Extract card images and generate the HTML
4. View the HTML

<!-- notebook cell 5 -->

## Step 1 - Locate the competition files

The dataset mount path can vary slightly between Kaggle environments, so instead of hard-coding a path we search recursively under `/kaggle/input`. When running locally, this repo's `data/raw` is also checked.

<!-- notebook cell 7 -->

## Step 2 - Write the viewer generator

So this Notebook is self-contained, the card-list generator script is written to `/kaggle/working/card_list_viewer/card_list.py`. You normally do not need to edit this cell.

<!-- notebook cell 10 -->

## Step 3 - Generate the HTML

Extract card images from the PDF into `images/{card_id}.jpg`.

<!-- notebook cell 12 -->

## Step 4 - Open the viewer

Display the HTML inside the Notebook. You can also download `card_list_viewer/card_list.html` from Kaggle's Output tab and open it as a standalone file in any browser.
