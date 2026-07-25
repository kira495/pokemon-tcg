# 🔎 Bilingual Pokémon Card Search & Image Preview

> Extracted from `ryoooooo__bilingual-pok-mon-card-search-image-preview.ipynb`. Notebook outputs and executable code are excluded.

<!-- notebook cell 1 -->

# 🔎 Bilingual Pokémon Card Search & Image Preview

Welcome! 👋
This notebook provides a simple bilingual card search viewer for the **Pokémon TCG AI Battle** competition.

You can search cards in **Japanese** or **English**, switch languages from the HTML interface, and preview the corresponding card image page directly in your browser.

This tool is intended for **development, debugging, and card lookup**.
It is **not used by the submitted agent** during inference.

---

## 🚀 How to Use

### 1. Copy this notebook

Click **Copy & Edit** to create your own copy of this notebook.

Make sure you have access to the official Pokémon TCG AI Battle competition data.
If the competition data is not available, please join the competition and accept the rules first.

---

### 2. Run the setup cell

Run the setup cell in this notebook.

The setup process will automatically:

* Find the official competition CSV and PDF files under `/kaggle/input`
* Generate searchable card data
* Convert the Japanese and English card PDFs into preview images
* Create the local HTML search viewer

⏳ This step may take **a few minutes**, because the card image pages are generated inside your Kaggle session.

---

### 3. Open the search viewer

After the setup cell finishes, a link will appear:

```text
Open Bilingual Pokémon Card Search
```

Click the link to open the search tool in a new browser tab. 🎉

---

## ✨ What You Can Do

* Search cards by Japanese or English card name
* Switch between Japanese and English search modes
* Check Card ID, expansion, and collection number
* Preview the corresponding card image page
* Quickly inspect cards while building or debugging an agent

Example searches:

```text
Japanese:
  ドラパルト
  ボルケニオン
  イワパレス

English:
  Dragapult
  Volcanion
  Crustle
```

---

## 📝 Notes

The card preview images are generated locally in `/kaggle/working` during notebook execution.

They are not included in the submitted agent and are not pre-distributed as a separate image dataset.

For normal use, run the full setup cell.
For a quick test, you can use the `--limit 20` option to render only a small number of pages first.

⚠️ This viewer is a lightweight helper tool and may still contain bugs or edge cases.
If a search result, card preview, or language mapping looks incorrect, please verify it against the official competition data.

Have fun building your Pokémon TCG agent! ⚡
