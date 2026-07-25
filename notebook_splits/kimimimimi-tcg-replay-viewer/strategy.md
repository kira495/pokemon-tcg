# Pokémon TCG AI Battle Challenge Replay Viewer

> Extracted from `kimimimimi__tcg-replay-viewer.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# Pokémon TCG AI Battle Challenge Replay Viewer

A replay viewer for the Kaggle competition:

The Pokémon Company - PTCG AI Battle Challenge Simulation

Features:

* Upload a replay JSON file
* Interactive turn-by-turn replay
* Mobile-friendly layout
* Card image thumbnails
* Full-size card popup on tap
* Active, Bench and Hand visualization
* Battle log viewer

How to use:

1. Run all cells
2. Upload a replay JSON file
3. Explore the battle with the replay controls

The viewer automatically extracts card images from the official competition PDF on first use and caches them locally for faster loading.

This notebook is intended for replay analysis, debugging, and enjoying high-level matches.

<!-- notebook cell 2 -->

# Notes on card images and competition data

This notebook uses card metadata and card images provided as part of the official Kaggle competition dataset.

Card images are not bundled with this notebook. They are extracted locally at runtime from the official competition PDF available in the Kaggle competition environment.

Please use this viewer only for purposes related to the Pokémon TCG AI Battle Challenge competition and within Kaggle competition notebooks or forums. Do not redistribute the extracted card images, upload them as a separate dataset, or host them outside the permitted competition context.

If you fork or modify this notebook, please keep generated image caches such as card_images/ as temporary runtime artifacts.

<!-- notebook cell 3 -->

# 注意: カード画像の扱いについて

このNotebookは、Kaggleコンペティションで提供されている公式PDFから、実行時にカード画像を抽出して表示します。

カード画像はNotebookに同梱しておらず、card_images/ は一時的なキャッシュです。

抽出したカード画像やカードデータを、外部サイト、GitHub、別Datasetなどで再配布・公開しないでください。

このViewerは、当該コンペティションへの参加、リプレイ確認、デバッグ、分析、およびKaggle上のコンペティション関連利用を目的としています。
