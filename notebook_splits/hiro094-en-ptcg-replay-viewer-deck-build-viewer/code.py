# Extracted from hiro094__en-ptcg-replay-viewer-deck-build-viewer.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 3]
# Step 1: extract card art from the official competition PDFs (optional).
# _extract_card_images.py (plain text)
extract_py = r'''
"""Extract per-card images from "Card_ID List_{EN,JP}.pdf" into ./assets/cards[_jp]/.

The PDF is an index table whose "View Image" cells are internal GOTO links to a
per-card page that embeds one JPEG. We map each row's Card ID -> target page via
the link's vertical position, then export (optionally downscaled) <cardId>.jpg.

Place "Card_ID List_EN.pdf" / "Card_ID List_JP.pdf" next to this script (or one
level up), then run from the folder that holds this script + index.html:

  python _extract_card_images.py --lang en   # EN -> assets/cards (default)
  python _extract_card_images.py --lang jp   # JP -> assets/cards_jp
  python _extract_card_images.py --limit 3   # test a few
  python _extract_card_images.py --shrink 0  # full resolution (660x920)
"""
import argparse
import re
from pathlib import Path

try:
    import pymupdf as fitz          # PyMuPDF >= 1.24.3 (current import name)
except ImportError:
    try:
        import fitz                 # PyMuPDF (legacy import name)
    except ImportError:
        raise SystemExit(
            "PyMuPDF is required but not installed.\n"
            "  Install it with:  python -m pip install pymupdf\n"
            "  (Install the 'pymupdf' package - NOT the unrelated 'fitz' package.)"
        )

HERE = Path(__file__).resolve().parent            # folder holding this script + index.html
PDF_NAMES = {"en": "Card_ID List_EN.pdf", "jp": "Card_ID List_JP.pdf"}
OUTS = {"en": HERE / "assets" / "cards", "jp": HERE / "assets" / "cards_jp"}


def find_pdf(name: str) -> Path:
    """Locate the source PDF: next to this script (standalone repo) or one level up (monorepo)."""
    for d in (HERE, HERE.parent):
        if (d / name).exists():
            return d / name
    return HERE / name


def build_mapping(doc) -> dict:
    """cardId -> target page index (the page that embeds that card's image)."""
    mapping = {}
    for pno in range(doc.page_count):
        pg = doc[pno]
        links = pg.get_links()
        if not links:
            continue
        words = pg.get_text("words")  # (x0,y0,x1,y1,text,...)
        id_words = [(w[1], w[3], w[4]) for w in words
                    if re.fullmatch(r"\d+", w[4]) and w[0] < 150]  # Card ID column (left)
        if not id_words:
            continue
        for l in links:
            if l["kind"] != fitz.LINK_GOTO:
                continue
            r = l["from"]
            if r.x0 < 400:          # only the right-column "View Image" links
                continue
            ymid = (r.y0 + r.y1) / 2
            best, bestd = None, 1e9
            for (y0, y1, txt) in id_words:
                d = abs((y0 + y1) / 2 - ymid)
                if d < bestd:
                    bestd, best = d, txt
            if best is not None and bestd < 8:
                mapping[int(best)] = l["page"]
    return mapping


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lang", choices=["en", "jp"], default="en", help="which Card_ID List PDF to extract")
    ap.add_argument("--limit", type=int, default=0, help="extract only the first N cards (0=all)")
    ap.add_argument("--shrink", type=int, default=1, help="halve dimensions N times (0=full res)")
    args = ap.parse_args()

    PDF, OUT = find_pdf(PDF_NAMES[args.lang]), OUTS[args.lang]
    if not PDF.exists():
        raise SystemExit(f"PDF not found: '{PDF_NAMES[args.lang]}'. "
                         f"Place it next to this script (or one level up). See README.")
    print(f"lang={args.lang}  pdf={PDF}  out={OUT}")
    doc = fitz.open(PDF)
    mapping = build_mapping(doc)
    ids = sorted(mapping)
    print(f"mapped {len(mapping)} cards (id range {ids[0]}..{ids[-1]})")

    OUT.mkdir(parents=True, exist_ok=True)
    todo = ids[:args.limit] if args.limit else ids
    total_bytes = 0
    written = 0
    for cid in todo:
        imgs = doc[mapping[cid]].get_images(full=True)
        if not imgs:
            continue
        pix = fitz.Pixmap(doc, imgs[0][0])
        if pix.alpha:                      # drop alpha for jpeg
            pix = fitz.Pixmap(fitz.csRGB, pix)
        for _ in range(args.shrink):
            pix.shrink(1)                  # halve once per call
        data = pix.tobytes("jpeg", jpg_quality=82)
        (OUT / f"{cid}.jpg").write_bytes(data)
        total_bytes += len(data)
        written += 1
    print(f"wrote {written} images to {OUT}")
    print(f"size: {total_bytes/1e6:.1f} MB  | avg {total_bytes/max(1,written)/1024:.1f} KB"
          f"  | dims now {pix.width}x{pix.height}")


if __name__ == "__main__":
    main()

'''
import glob, os, re, sys, shutil, subprocess
COMP = '/kaggle/input/competitions/pokemon-tcg-ai-battle'
pdfs = []
for base in (COMP, '/kaggle/input', '/kaggle/working'):
    pdfs += glob.glob(base + '/**/*.pdf', recursive=True)
pdfs = list(dict.fromkeys(pdfs))
def _find_pdf(lang):
    code = 'en' if lang == 'en' else 'jp'
    named = [(p, os.path.basename(p).lower()) for p in pdfs]
    for p, b in named:
        if b == 'card_id list_%s.pdf' % code: return p
    for p, b in named:
        if re.search(r'card.?id', b) and re.search(code + r'(?![a-z])', b): return p
    for p, b in named:
        if b.endswith(code + '.pdf'): return p
    return None
en_pdf, jp_pdf = _find_pdf('en'), _find_pdf('jp')
if not (en_pdf or jp_pdf):
    print('No Card_ID List PDF found -> card art will be text only (the offline copy can extract locally).')
    print('For art: Add Input -> Competitions -> pokemon-tcg-ai-battle, enable Internet, Run All.')
else:
    print('Found EN:', en_pdf, '| JP:', jp_pdf)
    os.makedirs('/kaggle/working/assets', exist_ok=True)
    with open('/kaggle/working/_extract_card_images.py', 'w', encoding='utf-8') as f:
        f.write(extract_py)
    try:
        import pymupdf  # noqa: F401
    except ImportError:
        print('installing pymupdf ...')
        subprocess.run([sys.executable, '-m', 'pip', 'install', '-q', 'pymupdf'], check=True)
    for lang, src in (('en', en_pdf), ('jp', jp_pdf)):
        if not src:
            continue
        dst = '/kaggle/working/Card_ID List_%s.pdf' % ('EN' if lang == 'en' else 'JP')
        if os.path.abspath(src) != os.path.abspath(dst):
            shutil.copy(src, dst)
        print('extracting %s ...' % lang)
        subprocess.run([sys.executable, '/kaggle/working/_extract_card_images.py', '--lang', lang],
                       cwd='/kaggle/working', check=True)
    print('Card art ready.')

# %% [notebook cell 5]
# Step 2: generate the card database (visualizer/_export_card_db.py, reused verbatim).
"""Export a compact card database for the deck-builder (deckbuilder.html).

The single-file deck-builder runs in the browser with no Python at runtime, so it
needs a static card database baked next to it. This script merges:

  - cg.api.all_card_data()  -> structured flags + canonical English name + enums
                               (cardType / energyType / weakness / resistance as ints)
  - EN_Card_Data.csv        -> Expansion + Collection No. (English)
  - JP_Card_Data.csv        -> Japanese card name (for JP display + search)

and writes  cards_db.js  which assigns a global `CARD_DB` array (works under
file:// via a plain <script> include; fetch() is blocked there).

Inputs (sample_submission/cg + {EN,JP}_Card_Data.csv) and the output location are
auto-detected, so the SAME code runs in two places:

  - this repo:        .venv/Scripts/python.exe visualizer/_export_card_db.py
                      -> visualizer/assets/cards_db.js
  - Kaggle notebook:  paste this file's code into a cell (the competition provides
                      the cg engine + CSVs under /kaggle/input/competitions/...)
                      -> /kaggle/working/assets/cards_db.js

Derived from the CSVs + engine (text metadata only, no card art), so it is safe
to commit / publish.
"""
import csv
import glob
import json
import sys
from pathlib import Path

COMP = Path("/kaggle/input/competitions/pokemon-tcg-ai-battle")


def _script_dir():
    """visualizer/ when run as a file; None when pasted into a notebook cell."""
    try:
        return Path(__file__).resolve().parent
    except NameError:
        return None


def _bases():
    """Candidate dirs that may hold sample_submission/cg + the *_Card_Data.csv."""
    out = []
    here = _script_dir()
    if here is not None:
        out.append(here.parent)                  # repo root
    out.append(COMP)                             # Kaggle competition mount
    out += [Path(p).parent for p in glob.glob("/kaggle/input/**/EN_Card_Data.csv", recursive=True)]
    out += [Path.cwd(), Path.cwd().parent]
    return out


def find_inputs():
    """Return (sample_submission_dir, en_csv, jp_csv) or None if not found."""
    for b in _bases():
        if (b / "EN_Card_Data.csv").exists() and (b / "sample_submission" / "cg").exists():
            return b / "sample_submission", b / "EN_Card_Data.csv", b / "JP_Card_Data.csv"
    return None


def out_path():
    """Where to write cards_db.js: /kaggle/working/assets on Kaggle, else visualizer/assets."""
    if Path("/kaggle/working").exists():
        d = Path("/kaggle/working/assets")
    else:
        here = _script_dir()
        d = (here / "assets") if here is not None else Path("assets")
    d.mkdir(parents=True, exist_ok=True)
    return d / "cards_db.js"


def load_engine_cards(sample_dir):
    """Return {cardId: CardData} from the cabt Engine (the source of truth for flags)."""
    sys.path.insert(0, str(sample_dir))          # cg loads its native lib relative to the package
    from cg.api import all_card_data
    return {c.cardId: c for c in all_card_data()}


def first_rows(path, id_col):
    """{id(str): first CSV row for that id}. Cards span multiple rows (one per move)."""
    out = {}
    with open(path, encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            out.setdefault(row[id_col], row)
    return out


def clean(s):
    """CSV uses 'n/a' / '' for absent values; normalize to None."""
    if s is None:
        return None
    s = s.strip()
    return None if s in ("", "n/a", "N/A") else s


def build():
    """Build the card-DB list, or None if the cg engine + CSVs aren't available."""
    found = find_inputs()
    if not found:
        return None
    sample_dir, en_csv, jp_csv = found
    cards = load_engine_cards(sample_dir)
    en = first_rows(en_csv, "Card ID")
    jp = first_rows(jp_csv, "カード ID")
    out = []
    for cid in sorted(cards):
        c = cards[cid]
        er = en.get(str(cid), {})
        jr = jp.get(str(cid), {})
        out.append({
            "id": c.cardId,
            "name": c.name,                              # canonical English name (engine)
            "jp": clean(jr.get("カード名")) or c.name,   # Japanese name (fallback: English)
            "type": int(c.cardType),                     # 0=POKEMON 1=ITEM 2=TOOL 3=SUPPORTER 4=STADIUM 5=BASIC_ENERGY 6=SPECIAL_ENERGY
            "energy": int(c.energyType),                 # EnergyType int (0=COLORLESS..11=TEAM_ROCKET)
            "hp": c.hp,
            "retreat": c.retreatCost,
            "weak": None if c.weakness is None else int(c.weakness),
            "res": None if c.resistance is None else int(c.resistance),
            "basic": int(c.basic),                       # 1 if Basic Pokémon
            "stage1": int(c.stage1),
            "stage2": int(c.stage2),
            "ex": int(c.ex),
            "mega": int(c.megaEx),
            "ace": int(c.aceSpec),                       # 1 if ACE SPEC (<=1 per deck)
            "tera": int(c.tera),
            "evo": clean(c.evolvesFrom),                 # pre-evolution name or None
            "exp": clean(er.get("Expansion")),           # English expansion code
            "no": clean(er.get("Collection No.")),       # English collection number
        })
    return out


def write_card_db():
    """Build + write cards_db.js. Returns the card list, or None if inputs are missing."""
    cards = build()
    if cards is None:
        print("Card data not found: need sample_submission/cg + *_Card_Data.csv.")
        print("On Kaggle: Add Input -> Competitions -> pokemon-tcg-ai-battle, then re-run.")
        return None
    out = out_path()
    payload = json.dumps(cards, ensure_ascii=False, separators=(",", ":"))
    banner = (
        "// Auto-generated by visualizer/_export_card_db.py - do not edit by hand.\n"
        "// Card metadata for deckbuilder.html (names/types/flags; no card art).\n"
        f"// {len(cards)} cards.\n"
    )
    body = (
        f"var CARD_DB = {payload};\n"
        "if (typeof window !== 'undefined') { window.CARD_DB = CARD_DB; }\n"
        "if (typeof module !== 'undefined') { module.exports = CARD_DB; }\n"
    )
    out.write_text(banner + body, encoding="utf-8")
    print(f"wrote {out}  |  {len(cards)} cards  |  {out.stat().st_size / 1024:.0f} KB")
    return cards

import json as _json
try:
    _cards = write_card_db()
except Exception as _e:
    print('card DB generation failed:', repr(_e)); _cards = None
CARDS_DB_JSON = _json.dumps(_cards, ensure_ascii=False, separators=(',', ':')) if _cards else '[]'

# %% [notebook cell 7]
# Step 3: the HTML tools as plain text (read/edit freely). The card DB is injected at display time.
# index.html (replay visualizer)
vis_html = r'''
<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>PTCG Replay Visualizer</title>
<style>
  :root{
    --bg:#0f1419; --panel:#1b232c; --panel2:#222d38; --line:#33414f;
    --txt:#e6edf3; --dim:#8b98a5; --accent:#4aa3ff; --p0:#3a6df0; --p1:#e0533d;
    --hpgood:#3fb950; --hpmid:#d29922; --hpbad:#f85149;
  }
  *{box-sizing:border-box;}
  body{margin:0;font-family:"Segoe UI",Meiryo,system-ui,sans-serif;background:var(--bg);color:var(--txt);font-size:13px;}
  header{position:sticky;top:0;z-index:5;background:var(--panel);border-bottom:1px solid var(--line);
         padding:8px 12px;display:flex;align-items:center;gap:12px;flex-wrap:wrap;}
  header h1{font-size:15px;margin:0;color:var(--accent);white-space:nowrap;}
  button{background:var(--panel2);color:var(--txt);border:1px solid var(--line);border-radius:6px;
         padding:5px 11px;cursor:pointer;font-size:13px;}
  button:hover{background:#2c3a48;}
  button:disabled{opacity:.4;cursor:default;}
  #slider{flex:1;min-width:160px;}
  .meta{color:var(--dim);}
  .meta b{color:var(--txt);}
  #wrap{display:grid;grid-template-columns:1fr 360px;gap:10px;padding:10px;align-items:start;}
  @media(max-width:1000px){#wrap{grid-template-columns:1fr;}}
  .board{display:flex;flex-direction:column;gap:8px;}
  .player{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px 10px;}
  .player.p0{border-top:3px solid var(--p0);}
  .player.p1{border-top:3px solid var(--p1);}
  .player.p0.turn{box-shadow:0 0 0 2px var(--p0),0 0 16px #3a6df088;}
  .player.p1.turn{box-shadow:0 0 0 2px var(--p1),0 0 16px #e0533d88;}
  .turnflag{font-weight:700;font-size:11px;color:#fff;border-radius:5px;padding:1px 7px;background:var(--accent);}
  .player.p0 .turnflag{background:var(--p0);} .player.p1 .turnflag{background:var(--p1);}
  .prow{display:flex;align-items:center;gap:10px;flex-wrap:wrap;margin-bottom:6px;}
  .tag{font-weight:700;padding:1px 8px;border-radius:5px;}
  .tag.p0{background:var(--p0);} .tag.p1{background:var(--p1);}
  .counts{color:var(--dim);display:flex;gap:10px;flex-wrap:wrap;}
  .counts b{color:var(--txt);}
  .zone-label{color:var(--dim);font-size:11px;margin:4px 0 2px;}
  .cards{display:flex;gap:6px;flex-wrap:wrap;min-height:4px;}
  /* card */
  .card{position:relative;width:74px;height:103px;border-radius:6px;background:var(--panel2);
        border:1px solid var(--line);overflow:hidden;flex:none;}
  .card.active{width:92px;height:128px;border-color:var(--accent);box-shadow:0 0 0 1px var(--accent);}
  .card.small{width:54px;height:75px;}
  .card img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:none;}
  .card .txt{position:absolute;inset:0;padding:4px;display:flex;flex-direction:column;gap:2px;}
  .card .nm{font-size:10px;line-height:1.15;font-weight:600;max-height:36px;overflow:hidden;}
  .card .stat{margin-top:auto;display:flex;flex-direction:column;gap:2px;}
  .card .hp{font-size:10px;color:var(--dim);}
  .card.faceup .txt{background:linear-gradient(180deg,#263340,#1a232c);}
  .card.hasimg img{display:block;}            /* reveal art once it has loaded */
  .card.hasimg .txt{background:none;}         /* image present: clear the panel bg so the art shows (all cards) */
  .card.mon.hasimg .txt{background:linear-gradient(180deg,transparent 38%,rgba(0,0,0,.8) 100%);} /* battle & bench only: bottom shade for HP/energy */
  .card.hasimg .nm{display:none;}             /* name is redundant with the art */
  .card.hasimg .hp{color:var(--txt);text-shadow:0 1px 2px #000;}
  .hpbar{height:4px;border-radius:3px;background:#30363d;overflow:hidden;margin-top:2px;}
  .hpbar>i{display:block;height:100%;}
  .energies{display:flex;gap:2px;flex-wrap:wrap;margin-top:2px;}
  .en{width:13px;height:13px;border-radius:50%;font-size:9px;line-height:13px;text-align:center;color:#0b0b0b;font-weight:700;}
  .badges{position:absolute;top:2px;right:2px;display:flex;flex-direction:column;gap:2px;align-items:flex-end;}
  .badge{font-size:9px;padding:0 4px;border-radius:4px;background:#000a;border:1px solid var(--line);}
  .badge.sc{background:#7b1fa2;} .badge.tool{background:#00695c;} .badge.ex{background:#b8860b;}
  .stadium{text-align:center;color:var(--dim);padding:2px;}
  .stadium b{color:var(--txt);}
  .stadium[data-id]{cursor:help;}
  .side{display:flex;flex-direction:column;gap:10px;}
  .logbox,.selbox{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:8px 10px;}
  .logbox h3,.selbox h3{margin:0 0 6px;font-size:12px;color:var(--accent);}
  .log{white-space:pre-wrap;font-family:Consolas,monospace;font-size:12px;line-height:1.5;max-height:46vh;overflow:auto;}
  .log .res{color:var(--hpgood);font-weight:700;}
  .log .atk{color:#ffb454;} .log .hp{color:#ff7b72;}
  .selbox .sel{font-family:Consolas,monospace;color:#ffb454;}
  #drop{position:fixed;inset:0;background:#000c;display:flex;align-items:center;justify-content:center;
        flex-direction:column;gap:14px;z-index:20;}
  #drop .box{border:2px dashed var(--accent);border-radius:14px;padding:40px 60px;text-align:center;color:var(--txt);}
  #drop.hide{display:none;}
  .hint{color:var(--dim);font-size:12px;}
  code{background:#0d1117;padding:1px 5px;border-radius:4px;}
  /* hover preview */
  #preview{position:fixed;left:0;top:0;z-index:30;display:none;width:auto;pointer-events:none;
           background:var(--panel);border:1px solid var(--accent);border-radius:10px;padding:6px;
           box-shadow:0 10px 30px #000b;}
  #preview .pvrow{display:flex;gap:8px;align-items:flex-start;}
  #preview .pvmain{width:240px;flex:none;}
  #preview img{display:block;width:100%;border-radius:6px;background:var(--panel2);}
  #preview .cap{margin-top:6px;font-size:12px;line-height:1.4;color:var(--txt);}
  #preview .cap .sub{color:var(--dim);margin-top:2px;}
  /* attached energy as cards: same energy fanned/overlapped; groups laid out horizontally, separated by a ×N count */
  #preview .pvenergy{margin-top:6px;display:flex;flex-wrap:wrap;align-items:center;gap:6px 10px;}
  #preview .egroup{display:flex;align-items:center;gap:6px;}
  #preview .estack{display:inline-flex;}
  #preview .estack img{width:72px;border-radius:5px;background:var(--panel2);box-shadow:0 1px 5px #000a;}
  #preview .estack img:not(:first-child){margin-left:-52px;}
  #preview .ecount{font-size:12px;font-weight:700;color:var(--dim);}
  /* attached tools as full-size panels on the right */
  #preview .pvtools{flex-direction:column;gap:8px;width:240px;flex:none;}
  #preview .pvtools .tname{font-size:12px;color:var(--dim);margin-top:4px;line-height:1.35;}
  /* clickable zone (trash) + grid modal */
  .zone-open{cursor:pointer;border:1px solid var(--line);border-radius:5px;padding:0 6px;}
  .zone-open:hover{background:#2c3a48;border-color:var(--accent);}
  .zoom{position:fixed;inset:0;z-index:25;background:#000b;display:flex;align-items:flex-start;justify-content:center;padding-top:5vh;}
  .zoom.hide{display:none;}
  .zoom-box{display:flex;flex-direction:column;width:min(92vw,900px);min-height:70vh;max-height:86vh;
            background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px;}
  .zoom-head{display:flex;align-items:center;justify-content:space-between;margin-bottom:10px;}
  #zoom-title{font-size:14px;font-weight:700;color:var(--accent);}
  .zoom-grid{display:grid;grid-template-columns:repeat(auto-fill,minmax(74px,1fr));gap:8px;
             justify-items:center;align-content:flex-start;flex:1;min-height:0;overflow:auto;}
</style>
</head>
<body>
<header>
  <h1>PTCG Replay</h1>
  <button id="prev" data-i18n="prev">◀ 前へ</button>
  <input id="slider" type="range" min="0" max="0" value="0">
  <button id="next" data-i18n="next">次へ ▶</button>
  <span class="meta"><span data-i18n="step">手数</span> <b id="stepno">0/0</b></span>
  <span class="meta"><span data-i18n="turn">ターン</span> <b id="turn">-</b></span>
  <span class="meta"><span data-i18n="active">手番</span> <b id="active">-</b></span>
  <span class="meta"><span data-i18n="ctx">ctx</span> <b id="ctx">-</b></span>
  <span class="meta" id="result"></span>
  <button id="loadbtn" data-i18n="openFile">ファイルを開く</button>
  <button id="langbtn">EN</button>
  <input id="file" type="file" accept=".json" style="display:none">
</header>

<div id="wrap" style="display:none">
  <div class="board">
    <div class="player p1" id="panel1"></div>
    <div class="stadium" id="stadium"></div>
    <div class="player p0" id="panel0"></div>
  </div>
  <div class="side">
    <div class="selbox">
      <h3 data-i18n="selectedTitle">この手で選んだアクション</h3>
      <div class="sel" id="selected">-</div>
    </div>
    <div class="logbox">
      <h3 data-i18n="logTitle">ログ（この選択まで）</h3>
      <div class="log" id="log"></div>
    </div>
  </div>
</div>

<div id="drop"><div class="box">
  <div style="font-size:18px;" data-i18n="dropTitle">リプレイ JSON をドロップ</div>
  <div class="hint"><span data-i18n="or">または</span> <button id="pick" data-i18n="chooseFile">ファイルを選択</button></div>
  <div class="hint" data-i18n-html="dropHint"><code>visualize_data()</code> が出力したリプレイ JSON を読み込みます</div>
</div></div>

<div id="preview"><div class="pvrow"><div class="pvmain"><img id="pvimg" alt=""><div class="cap" id="pvcap"></div><div class="pvenergy" id="pvenergy"></div></div><div class="pvtools" id="pvtools"></div></div></div>

<div id="zoom" class="zoom hide"><div class="zoom-box"><div class="zoom-head"><span id="zoom-title">トラッシュ</span><button id="zoom-close" data-i18n="close">✕ 閉じる</button></div><div class="zoom-grid" id="zoom-grid"></div></div></div>

<script>
// ---- enums / lookups ----
const ENERGY = {0:['C','#b8b8b8'],1:['G','#4caf50'],2:['R','#f44336'],3:['W','#2196f3'],
  4:['L','#fbc02d'],5:['P','#9c27b0'],6:['F','#c66a2e'],7:['D','#455a64'],8:['M','#90a4ae'],
  9:['N','#c0a020'],10:['*','#e0e0e0'],11:['TR','#8d6e63']};
// ---- i18n (EN / JA) ----
let LANG='ja'; try{ LANG=localStorage.getItem('ptcg_lang')||'ja'; }catch(e){}
const I18N={
  ja:{
    prev:'◀ 前へ', next:'次へ ▶', step:'手数', turn:'ターン', active:'手番', ctx:'ctx', openFile:'ファイルを開く',
    dropTitle:'リプレイ JSON をドロップ', or:'または', chooseFile:'ファイルを選択',
    dropHint:'<code>visualize_data()</code> が出力したリプレイ JSON を読み込みます',
    selectedTitle:'この手で選んだアクション', logTitle:'ログ（この選択まで）',
    close:'✕ 閉じる', discardEmpty:'（トラッシュは空です）', discardTitle:(p,c)=>`P${p} トラッシュ（${c}枚）`,
    deck:'山札', hand:'手札', prize:'サイド', discard:'トラッシュ', turnFlag:'▶ 手番',
    battle:'バトル場', bench:'ベンチ', noBench:'（ベンチなし）', noHand:'（手札なし）', clickDiscard:'クリックでトラッシュ一覧',
    none:'(なし)', facedown:'(裏)', tool:'道具', stadium:'スタジアム', none2:'なし',
    draw:'引分', win:p=>`P${p} 勝利`, notArray:'スナップショット配列ではありません',
    poisoned:'毒', burned:'やけど', asleep:'眠', paralyzed:'麻', confused:'混',
    area:{1:'山札',2:'手札',3:'トラッシュ',4:'バトル場',5:'ベンチ',6:'サイド',7:'スタジアム',8:'エネ',9:'どうぐ',10:'進化元',11:'P',12:'確認中'},
    reason:{1:'サイド0枚',2:'山札切れ',3:'場のポケモン全滅',4:'カード効果'},
    lShuffle:p=>`${p}: 山札シャッフル`, lMulligan:p=>`${p}: たねポケモンなし(マリガン)`,
    lTurnStart:p=>`\n--- ${p} ターン開始 ---`, lTurnEnd:p=>`--- ${p} ターン終了 ---`,
    lDraw:(p,c)=>`${p}: ドロー ${c}`, lDrawReverse:p=>`${p}: ドロー(相手・非公開)`,
    lMoveCard:(p,c,f,to)=>`${p}: ${c} 移動 ${f}→${to}`, lMoveCardReverse:(p,f,to)=>`${p}: 非公開カード移動 ${f}→${to}`,
    lSwitch:(p,a,b)=>`${p}: 入れ替え ${a}⇄${b}`, lChange:(p,a,b)=>`${p}: ポケモン変更 ${a}→${b}`,
    lPlay:(p,c)=>`${p}: プレイ ${c}`, lAttach:(p,c,tg)=>`${p}: ${c} を ${tg} に付ける`,
    lEvolve:(p,tg,c)=>`${p}: 進化 ${tg}→${c}`, lDevolve:(p,tg,c)=>`${p}: 退化 ${tg}→${c}`,
    lMoveAttached:(p,c)=>`${p}: 付与カード移動 ${c}`, lAttack:(p,c,id)=>`${p}: ${c} のワザ (id ${id})`,
    lHp:(p,c,v,dc)=>`${p}: ${c} HP ${v}${dc}`, dmgCounter:' [ダメカン]',
    lStatus:(p,c,sc,r)=>`${p}: ${c} ${sc}${r}`,
    poisonedV:'どく', burnedV:'やけど', asleepV:'ねむり', paralyzedV:'まひ', confusedV:'こんらん', recover:'回復',
    lCoin:(p,h)=>`${p}: コイン ${h}`, heads:'おもて', tails:'うら',
    lResult:(who,r)=>`\n=== 結果: ${who}（${r}）===`, resWin:p=>`P${p} の勝ち`, resDraw:'引き分け',
  },
  en:{
    prev:'◀ Prev', next:'Next ▶', step:'step', turn:'turn', active:'active', ctx:'ctx', openFile:'Open file',
    dropTitle:'Drop replay JSON', or:'or', chooseFile:'Choose file',
    dropHint:'Loads a replay JSON produced by <code>visualize_data()</code>',
    selectedTitle:'Selected action (this step)', logTitle:'Log (up to this choice)',
    close:'✕ Close', discardEmpty:'(discard is empty)', discardTitle:(p,c)=>`P${p} Discard (${c})`,
    deck:'Deck', hand:'Hand', prize:'Prize', discard:'Discard', turnFlag:'▶ Turn',
    battle:'Active', bench:'Bench', noBench:'(no bench)', noHand:'(no hand)', clickDiscard:'Click to view discard',
    none:'(none)', facedown:'(face down)', tool:'Tool', stadium:'Stadium', none2:'none',
    draw:'Draw', win:p=>`P${p} wins`, notArray:'Not a snapshot array',
    poisoned:'PSN', burned:'BRN', asleep:'SLP', paralyzed:'PAR', confused:'CNF',
    area:{1:'Deck',2:'Hand',3:'Discard',4:'Active',5:'Bench',6:'Prize',7:'Stadium',8:'Energy',9:'Tool',10:'Pre-evo',11:'P',12:'Checking'},
    reason:{1:'No prizes left',2:'Deck out',3:'No Pokémon in play',4:'Card effect'},
    lShuffle:p=>`${p}: shuffle deck`, lMulligan:p=>`${p}: no Basic Pokémon (mulligan)`,
    lTurnStart:p=>`\n--- ${p} turn start ---`, lTurnEnd:p=>`--- ${p} turn end ---`,
    lDraw:(p,c)=>`${p}: draw ${c}`, lDrawReverse:p=>`${p}: draw (opponent, hidden)`,
    lMoveCard:(p,c,f,to)=>`${p}: ${c} moved ${f}→${to}`, lMoveCardReverse:(p,f,to)=>`${p}: hidden card moved ${f}→${to}`,
    lSwitch:(p,a,b)=>`${p}: switch ${a}⇄${b}`, lChange:(p,a,b)=>`${p}: change ${a}→${b}`,
    lPlay:(p,c)=>`${p}: play ${c}`, lAttach:(p,c,tg)=>`${p}: attach ${c} to ${tg}`,
    lEvolve:(p,tg,c)=>`${p}: evolve ${tg}→${c}`, lDevolve:(p,tg,c)=>`${p}: devolve ${tg}→${c}`,
    lMoveAttached:(p,c)=>`${p}: move attached ${c}`, lAttack:(p,c,id)=>`${p}: ${c}'s attack (id ${id})`,
    lHp:(p,c,v,dc)=>`${p}: ${c} HP ${v}${dc}`, dmgCounter:' [dmg counter]',
    lStatus:(p,c,sc,r)=>`${p}: ${c} ${sc}${r}`,
    poisonedV:'poisoned', burnedV:'burned', asleepV:'asleep', paralyzedV:'paralyzed', confusedV:'confused', recover:' (recovered)',
    lCoin:(p,h)=>`${p}: coin ${h}`, heads:'heads', tails:'tails',
    lResult:(who,r)=>`\n=== Result: ${who} (${r}) ===`, resWin:p=>`P${p} wins`, resDraw:'Draw',
  }
};
function T(key,...args){ const v=(I18N[LANG]||I18N.ja)[key]; return typeof v==='function'?v(...args):(v!=null?v:key); }
function applyStaticI18n(){
  document.documentElement.lang=LANG;
  document.querySelectorAll('[data-i18n]').forEach(el=>{ el.textContent=T(el.dataset.i18n); });
  document.querySelectorAll('[data-i18n-html]').forEach(el=>{ el.innerHTML=T(el.dataset.i18nHtml); });
}
function setLang(l){
  LANG=l; try{localStorage.setItem('ptcg_lang',l);}catch(e){}
  const b=document.getElementById('langbtn'); if(b) b.textContent=(LANG==='ja'?'EN':'日本語');
  applyStaticI18n(); if(SNAP.length) render();
}
// NOTE: visualize_data() serializes enums as STRINGS in logs/select (e.g. "Draw","Main"),
// while areas/energies stay as ints. The decoder below switches on the string type.
// card art follows the UI language: ja -> assets/cards_jp/<id>.jpg, en -> assets/cards/<id>.jpg
function cardImgUrl(id){ return 'assets/cards'+(LANG==='ja'?'_jp':'')+'/'+id+'.jpg'; }

let SNAP=[], idx=0, names={}, attacks={};

// ---- loading ----
const drop=document.getElementById('drop'), wrap=document.getElementById('wrap');
function loadText(text){
  try{ SNAP = JSON.parse(text); }catch(e){ alert('JSON parse error: '+e); return; }
  if(!Array.isArray(SNAP)||!SNAP.length){ alert(T('notArray')); return; }
  // build id->name from every card seen
  names={};
  for(const s of SNAP){ collectNames(s.current); }
  idx=0;
  document.getElementById('slider').max = SNAP.length-1;
  drop.classList.add('hide'); wrap.style.display='grid';
  pinHeaderWidths();
  render();
}
function collectNames(cur){
  if(!cur) return;
  for(const p of cur.players||[]){
    for(const z of ['active','bench','hand','deck','discard','prize']){
      for(const c of p[z]||[]){ if(c&&c.id!=null&&c.name) names[c.id]=c.name;
        for(const sub of (c.energyCards||[]).concat(c.tools||[],c.preEvolution||[])) if(sub&&sub.name) names[sub.id]=sub.name;
      }
    }
  }
  for(const c of cur.stadium||[]) if(c&&c.name) names[c.id]=c.name;
}
function nm(id){ return (names[id]||'?')+'(#'+id+')'; }

// ---- file pickers ----
document.getElementById('file').addEventListener('change',e=>{
  const f=e.target.files[0]; if(f) f.text().then(loadText);
});
function pick(){ document.getElementById('file').click(); }
document.getElementById('pick').onclick=pick;
document.getElementById('loadbtn').onclick=pick;
window.addEventListener('dragover',e=>{e.preventDefault(); drop.classList.remove('hide');});
window.addEventListener('drop',e=>{
  e.preventDefault();
  const f=e.dataTransfer.files[0];
  if(f) f.text().then(loadText); else drop.classList.toggle('hide', SNAP.length>0);
});

// ---- navigation ----
function go(d){ idx=Math.max(0,Math.min(SNAP.length-1, idx+d)); render(); }
document.getElementById('prev').onclick=()=>go(-1);
document.getElementById('next').onclick=()=>go(1);
document.getElementById('slider').oninput=e=>{ idx=+e.target.value; render(); };
window.addEventListener('keydown',e=>{
  if(e.key==='Escape'){ closeZoom(); return; }
  if(e.key==='ArrowLeft')go(-1); else if(e.key==='ArrowRight')go(1);
});

// ---- hover preview (large card) ----
const preview=document.getElementById('preview'),
      pvImg=document.getElementById('pvimg'),
      pvCap=document.getElementById('pvcap'),
      pvEnergy=document.getElementById('pvenergy'),
      pvTools=document.getElementById('pvtools');
let pvId=null;
pvImg.onload =()=>{ pvImg.style.display='block'; };
pvImg.onerror=()=>{ pvImg.style.display='none'; };   // no art → caption only
// energy cards grouped by id: same id fanned/overlapped; groups laid out horizontally, separated by a ×N count
function energyCardsHtml(ids){
  const order=[], n={};
  for(const id of ids){ if(!(id in n)){ n[id]=0; order.push(id); } n[id]++; }
  return order.map(id=>{
    const imgs=Array.from({length:n[id]},()=>`<img src="${cardImgUrl(id)}" onerror="this.remove()" title="${nm(id)}">`).join('');
    const cnt=`<span class="ecount">×${n[id]}</span>`;
    return `<div class="egroup"><span class="estack">${imgs}</span>${cnt}</div>`;
  }).join('');
}
function showPreview(card){
  const id=card.dataset.id;
  if(id!==pvId){
    pvId=id;
    pvImg.style.display='block';
    pvImg.src=cardImgUrl(id);
    let cap=`<b>${nm(id)}</b>`;
    if(card.dataset.hp!=null) cap+=`<div class="sub">HP ${card.dataset.hp}/${card.dataset.mhp}</div>`;
    pvCap.innerHTML=cap;
    const encards=card.dataset.encards?card.dataset.encards.split(','):[];
    pvEnergy.innerHTML=encards.length?energyCardsHtml(encards):'';
    pvEnergy.style.display=encards.length?'flex':'none';
    const tools=card.dataset.tools?card.dataset.tools.split(','):[];
    pvTools.innerHTML=tools.length
      ? tools.map(t=>`<div class="ptool"><img src="${cardImgUrl(t)}" onerror="this.remove()"><div class="tname">${nm(t)}</div></div>`).join('')
      : '';
    pvTools.style.display=tools.length?'flex':'none';
  }
  preview.style.display='block';
}
function hidePreview(){ if(pvId!==null){ preview.style.display='none'; pvId=null; } }
function movePreview(e){
  const pad=16, w=preview.offsetWidth, h=preview.offsetHeight;
  let x=e.clientX+pad, y=e.clientY+pad;
  if(x+w>innerWidth)  x=e.clientX-pad-w;
  if(y+h>innerHeight) y=Math.max(6, innerHeight-h-6);
  preview.style.left=x+'px'; preview.style.top=y+'px';
}
wrap.addEventListener('mousemove',e=>{
  const card=e.target.closest('[data-id]');
  if(card){ showPreview(card); movePreview(e); }
  else hidePreview();
});
wrap.addEventListener('mouseleave',hidePreview);

// ---- trash (discard) grid modal ----
const zoom=document.getElementById('zoom');
let zoomPi=null;
function renderZoom(){
  if(zoomPi===null) return;
  const cards=SNAP[idx].current.players[zoomPi].discard||[];
  document.getElementById('zoom-title').textContent=T('discardTitle',zoomPi,cards.length);
  document.getElementById('zoom-grid').innerHTML=cards.length
    ? cards.map(c=>plainCard(c)).join('')
    : `<span class="hint">${T('discardEmpty')}</span>`;
}
function openZoom(pi){ zoomPi=pi; renderZoom(); zoom.classList.remove('hide'); }
function closeZoom(){ zoomPi=null; zoom.classList.add('hide'); hidePreview(); }
wrap.addEventListener('click',e=>{
  const z=e.target.closest('.zone-open');
  if(z) openZoom(+z.dataset.pi);
});
document.getElementById('zoom-close').onclick=closeZoom;
zoom.addEventListener('click',e=>{ if(e.target===zoom) closeZoom(); });   // click backdrop to close
zoom.addEventListener('mousemove',e=>{                                    // hover a grid card → large preview
  const card=e.target.closest('[data-id]');
  if(card){ showPreview(card); movePreview(e); } else hidePreview();
});

// ---- card rendering ----
function energyDots(list){
  if(!list||!list.length) return '';
  return '<div class="energies">'+list.map(t=>{
    const [lbl,col]=ENERGY[t]||['?','#888'];
    return `<span class="en" style="background:${col}" title="${lbl}">${lbl}</span>`;
  }).join('')+'</div>';
}
function hpBar(hp,max){
  const r=max?Math.max(0,hp/max):0;
  const col=r>.5?'var(--hpgood)':r>.25?'var(--hpmid)':'var(--hpbad)';
  return `<div class="hpbar"><i style="width:${(r*100).toFixed(0)}%;background:${col}"></i></div>`;
}
// p: Pokemon object. opts: {active, status:[...]}
function pokemonCard(p, opts={}){
  if(!p) return `<div class="card ${opts.active?'active':''} faceup"><div class="txt"><div class="nm">${T('none')}</div></div></div>`;
  const cls='card mon'+(opts.active?' active':'')+' faceup';   // 'mon' = battle/bench pokemon (gets the HP shade)
  const url=cardImgUrl(p.id);
  const badges=[];
  for(const s of (opts.status||[])) badges.push(`<span class="badge sc">${s}</span>`);
  for(const t of (p.tools||[])) badges.push(`<span class="badge tool" title="${nm(t.id)}">${T('tool')}</span>`);
  const img = url?`<img src="${url}" onload="this.parentElement.classList.add('hasimg')" onerror="this.remove()">`:'';
  return `<div class="${cls}" title="${nm(p.id)} HP${p.hp}/${p.maxHp}" data-id="${p.id}" data-hp="${p.hp}" data-mhp="${p.maxHp}" data-encards="${(p.energyCards||[]).map(e=>e.id).join(',')}" data-tools="${(p.tools||[]).map(t=>t.id).join(',')}">
    ${img}
    <div class="badges">${badges.join('')}</div>
    <div class="txt">
      <div class="nm">${p.name||nm(p.id)}</div>
      <div class="stat">
        ${energyDots(p.energies)}
        <div class="hp">HP ${p.hp}/${p.maxHp}</div>
        ${hpBar(p.hp,p.maxHp)}
      </div>
    </div>
  </div>`;
}
function plainCard(c, small){
  if(!c) return `<div class="card ${small?'small':''} faceup"><div class="txt"><div class="nm">${T('facedown')}</div></div></div>`;
  const url=cardImgUrl(c.id);
  const img = url?`<img src="${url}" onload="this.parentElement.classList.add('hasimg')" onerror="this.remove()">`:'';
  return `<div class="card ${small?'small':''} faceup" title="${nm(c.id)}" data-id="${c.id}">${img}<div class="txt"><div class="nm">${c.name||nm(c.id)}</div></div></div>`;
}

function statusOf(ps){
  return ['poisoned','burned','asleep','paralyzed','confused'].filter(k=>ps[k]).map(k=>T(k));
}

function renderPlayer(el, ps, who, isTurn){
  const st=statusOf(ps);
  const benchHtml = (ps.bench&&ps.bench.length)
      ? ps.bench.map(b=>pokemonCard(b)).join('') : `<span class="hint">${T('noBench')}</span>`;
  const handHtml = (ps.hand&&ps.hand.length)
      ? ps.hand.map(c=>plainCard(c,true)).join('') : `<span class="hint">${T('noHand')}</span>`;
  el.className='player '+who+(isTurn?' turn':'');
  el.innerHTML=`
    <div class="prow">
      <span class="tag ${who}">${who.toUpperCase()}</span>
      ${isTurn?`<span class="turnflag">${T('turnFlag')}</span>`:''}
      <div class="counts">
        <span>${T('deck')} <b>${ps.deckCount}</b></span>
        <span>${T('hand')} <b>${ps.handCount}</b></span>
        <span>${T('prize')} <b>${ps.prize?ps.prize.length:0}</b></span>
        ${(ps.discard&&ps.discard.length)
          ? `<span class="zone-open" data-pi="${who==='p0'?0:1}" title="${T('clickDiscard')}">${T('discard')} <b>${ps.discard.length}</b></span>`
          : `<span>${T('discard')} <b>0</b></span>`}
      </div>
    </div>
    <div class="prow" style="align-items:flex-end">
      <div>
        <div class="zone-label">${T('battle')}</div>
        <div class="cards">${(ps.active&&ps.active.length)?pokemonCard(ps.active[0],{active:true,status:st}):pokemonCard(null,{active:true})}</div>
      </div>
      <div style="flex:1">
        <div class="zone-label">${T('bench')} (${ps.bench?ps.bench.length:0}/${ps.benchMax})</div>
        <div class="cards">${benchHtml}</div>
      </div>
    </div>
    <div class="zone-label">${T('hand')}</div>
    <div class="cards">${handHtml}</div>`;
}

// ---- log decoding (string-typed events from visualize_data) ----
function P(ev){ return ev.playerIndex!=null?('P'+ev.playerIndex):''; }
function area(a){ return (I18N[LANG]||I18N.ja).area[a]||('area'+a); }
function decode(ev){
  const p=P(ev);
  switch(ev.type){
    case 'Shuffle': return T('lShuffle',p);
    case 'HasBasicPokemon': return ev.hasBasicPokemon===false?T('lMulligan',p):null;
    case 'TurnStart': return T('lTurnStart',p);
    case 'TurnEnd': return T('lTurnEnd',p);
    case 'Draw': return T('lDraw',p,nm(ev.cardId));
    case 'DrawReverse': return T('lDrawReverse',p);
    case 'MoveCard': return T('lMoveCard',p,nm(ev.cardId),area(ev.fromArea),area(ev.toArea));
    case 'MoveCardReverse': return T('lMoveCardReverse',p,area(ev.fromArea),area(ev.toArea));
    case 'Switch': return T('lSwitch',p,nm(ev.cardIdActive),nm(ev.cardIdBench));
    case 'Change': return T('lChange',p,nm(ev.cardIdBefore),nm(ev.cardIdAfter));
    case 'Play': return T('lPlay',p,nm(ev.cardId));
    case 'Attach': return T('lAttach',p,nm(ev.cardId),nm(ev.cardIdTarget));
    case 'Evolve': return T('lEvolve',p,nm(ev.cardIdTarget),nm(ev.cardId));
    case 'Devolve': return T('lDevolve',p,nm(ev.cardIdTarget),nm(ev.cardId));
    case 'MoveAttached': return T('lMoveAttached',p,nm(ev.cardId));
    case 'Attack': return `<span class="atk">${T('lAttack',p,nm(ev.cardId),ev.attackId)}</span>`;
    case 'HpChange': return `<span class="hp">${T('lHp',p,nm(ev.cardId),(ev.value>0?'+':'')+ev.value,ev.putDamageCounter?T('dmgCounter'):'')}</span>`;
    case 'Poisoned': case 'Burned': case 'Asleep': case 'Paralyzed': case 'Confused':{
      const sc={Poisoned:T('poisonedV'),Burned:T('burnedV'),Asleep:T('asleepV'),Paralyzed:T('paralyzedV'),Confused:T('confusedV')}[ev.type];
      return T('lStatus',p,nm(ev.cardId),sc,ev.isRecover?T('recover'):'');
    }
    case 'Coin': return T('lCoin',p,ev.head?T('heads'):T('tails'));
    case 'Result':{
      const who=ev.result===2?T('resDraw'):T('resWin',ev.result);
      return `<span class="res">${T('lResult',who,(I18N[LANG]||I18N.ja).reason[ev.reason]||('reason'+ev.reason))}</span>`;
    }
    default: return `${p}: ${ev.type} ${JSON.stringify(ev)}`;
  }
}
function describeSelected(s){
  if(!s.selected||!s.select) return '-';
  const opts=s.select.option||[];
  const parts=s.selected.map(i=>{
    const o=opts[i]; if(!o) return `#${i}`;
    let d=o.type; for(const f of ['index','area','inPlayArea','inPlayIndex','attackId','cardId','number']) if(o[f]!=null) d+=` ${f}=${o[f]}`;
    return `[${i}] ${d}`;
  });
  return `${s.select.type}/${s.select.context} → ${parts.join(' , ')}`;
}

// ---- header width pinning (keep the Next button from shifting as values change) ----
// The slider is the only flex:1 item, so its width — and thus the Next button after
// it — changes whenever ctx/step/turn change width. Reserve each field's max width.
function measureMax(el, candidates){
  const prev=el.textContent;
  el.style.display='inline-block'; el.style.minWidth='0';
  let max=0;
  for(const c of candidates){ el.textContent=c; if(el.offsetWidth>max) max=el.offsetWidth; }
  el.textContent=prev;
  el.style.minWidth=Math.ceil(max)+'px';
}
function pinHeaderWidths(){
  const ctxLabels=new Set(['-']);
  let maxTurn=0;
  for(const s of SNAP){
    ctxLabels.add((s.select&&s.select.context)||'-');
    const t=s.current&&s.current.turn;
    if(typeof t==='number'&&t>maxTurn) maxTurn=t;
  }
  measureMax(document.getElementById('ctx'), [...ctxLabels]);
  measureMax(document.getElementById('stepno'), [SNAP.length+'/'+SNAP.length]);
  measureMax(document.getElementById('turn'), ['-', String(maxTurn||1)]);
}

// ---- main render ----
function render(){
  const s=SNAP[idx], cur=s.current;
  document.getElementById('slider').value=idx;
  document.getElementById('stepno').textContent=`${idx+1}/${SNAP.length}`;
  document.getElementById('turn').textContent=cur.turn;
  document.getElementById('active').textContent='P'+cur.yourIndex;
  document.getElementById('ctx').textContent=(s.select&&s.select.context)||'-';
  const res=document.getElementById('result');
  res.innerHTML = cur.result>=0 ? `<b style="color:var(--hpgood)">RESULT: ${cur.result===2?T('draw'):T('win',cur.result)}</b>` : '';

  renderPlayer(document.getElementById('panel1'), cur.players[1], 'p1', cur.yourIndex===1);
  renderPlayer(document.getElementById('panel0'), cur.players[0], 'p0', cur.yourIndex===0);
  const stad=document.getElementById('stadium');
  if(cur.stadium&&cur.stadium.length){
    const sc=cur.stadium[0];
    stad.innerHTML=`🏟 ${T('stadium')}: <b>${sc.name||nm(sc.id)}</b>`;
    stad.setAttribute('data-id', sc.id);          // makes the line hoverable for the preview
  }else{
    stad.innerHTML=`🏟 ${T('stadium')}: ${T('none2')}`;
    stad.removeAttribute('data-id');
  }

  document.getElementById('selected').textContent=describeSelected(s);
  document.getElementById('log').innerHTML=(s.logs||[]).map(decode).filter(x=>x!=null).join('\n');

  document.getElementById('prev').disabled=idx===0;
  document.getElementById('next').disabled=idx===SNAP.length-1;
  if(zoomPi!==null) renderZoom();   // keep an open trash grid in sync while navigating
}

// ---- language toggle + initial apply ----
document.getElementById('langbtn').onclick=()=>setLang(LANG==='ja'?'en':'ja');
setLang(LANG);   // apply the current language to the static UI and set the toggle label
</script>
</body>
</html>

'''
# deckbuilder.html (card DB injected in Step 4 / shipped in the offline copy)
deck_html = r'''
<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>PTCG デッキビルダー</title>
<style>
:root{
  --bg:#0f1419; --panel:#1b232c; --panel2:#222d38; --line:#33414f;
  --txt:#e6edf3; --dim:#8b98a5; --accent:#4aa3ff;
  --good:#3fb950; --warn:#d29922; --bad:#f85149;
}
*{box-sizing:border-box;}
html,body{margin:0;height:100%;}
body{background:var(--bg);color:var(--txt);font:13px/1.45 system-ui,"Segoe UI",Roboto,"Helvetica Neue",Arial,"Noto Sans JP",sans-serif;
     display:flex;flex-direction:column;height:100vh;overflow:hidden;}

header{display:flex;align-items:center;gap:12px;padding:8px 12px;background:var(--panel);
       border-bottom:1px solid var(--line);flex:none;}
header h1{font-size:15px;margin:0;white-space:nowrap;}
header .sub{color:var(--dim);font-size:11px;white-space:nowrap;}
header .spacer{flex:1;}
.count-badge{font-size:15px;font-weight:700;padding:3px 12px;border-radius:8px;background:var(--panel2);
             border:1px solid var(--line);white-space:nowrap;}
.count-badge.ok{background:#16341f;border-color:var(--good);color:#7ee787;}
.count-badge.over{background:#3a1d1b;border-color:var(--bad);color:#ff9b94;}

button{background:var(--panel2);color:var(--txt);border:1px solid var(--line);border-radius:6px;
       padding:5px 11px;cursor:pointer;font-size:13px;}
button:hover{background:#2c3a48;}
button:disabled{opacity:.4;cursor:not-allowed;}
button.primary{background:#1f6feb;border-color:#388bfd;}
button.primary:hover{background:#388bfd;}

#main{flex:1;min-height:0;display:grid;grid-template-columns:1fr minmax(320px,380px);}

/* ---------- pool pane ---------- */
#poolpane{display:flex;flex-direction:column;min-height:0;border-right:1px solid var(--line);}
#filters{flex:none;padding:8px 10px;border-bottom:1px solid var(--line);background:#161d25;}
.frow{display:flex;flex-wrap:wrap;gap:6px;align-items:center;margin:3px 0;}
.frow .lbl{color:var(--dim);font-size:11px;min-width:42px;}
#q{flex:1;min-width:140px;background:var(--panel2);border:1px solid var(--line);color:var(--txt);
   border-radius:6px;padding:6px 9px;font-size:13px;}
select,input[type=number]{background:var(--panel2);border:1px solid var(--line);color:var(--txt);
   border-radius:6px;padding:4px 7px;font-size:12px;}
input[type=number]{width:64px;}
.chip{font-size:11px;padding:3px 9px;border-radius:13px;border:1px solid var(--line);
      background:var(--panel2);cursor:pointer;user-select:none;white-space:nowrap;}
.chip:hover{border-color:var(--accent);}
.chip.on{background:var(--accent);border-color:var(--accent);color:#06121f;font-weight:700;}
.chip .swatch{display:inline-block;width:8px;height:8px;border-radius:50%;margin-right:4px;vertical-align:middle;}
.results{color:var(--dim);font-size:11px;margin-left:auto;}

#pool{flex:1;overflow:auto;padding:10px;display:grid;
      grid-template-columns:repeat(auto-fill,88px);justify-content:start;gap:10px;align-content:start;}

/* ---------- card (pool) ---------- */
.card{position:relative;width:88px;height:123px;border-radius:6px;background:var(--panel2);
      border:1px solid var(--line);overflow:hidden;cursor:pointer;}
.card:hover{border-color:var(--accent);}
.card img{position:absolute;inset:0;width:100%;height:100%;object-fit:cover;display:none;}
.card.hasimg img{display:block;}
.card .txt{position:absolute;inset:0;padding:4px;display:flex;flex-direction:column;justify-content:space-between;
           background:linear-gradient(180deg,#27333f,#19222b);}
.card.hasimg .txt{background:none;}
.card .nm{font-size:10px;line-height:1.15;max-height:46px;overflow:hidden;word-break:break-word;}
.card.hasimg .nm{display:none;}
.card .meta{font-size:9px;color:var(--dim);align-self:flex-start;}
.card.hasimg .meta{display:none;}
.card .marks{position:absolute;top:2px;left:2px;display:flex;gap:2px;}
.mk{font-size:8px;font-weight:700;padding:1px 3px;border-radius:3px;color:#06121f;line-height:1.2;}
.mk.ex{background:#e6c12f;} .mk.mega{background:#ff7b54;color:#fff;} .mk.ace{background:#ff5277;color:#fff;} .mk.tera{background:#9b7fd6;color:#fff;}
.card .cnt{position:absolute;top:2px;right:2px;background:var(--accent);color:#06121f;font-weight:700;
           font-size:11px;padding:1px 6px;border-radius:9px;box-shadow:0 1px 3px #000a;}
.card.in{border-color:var(--accent);box-shadow:0 0 0 1px var(--accent) inset;}

/* ---------- deck pane ---------- */
#deckpane{display:flex;flex-direction:column;min-height:0;background:#141b22;}
.deckhead{flex:none;display:flex;align-items:center;gap:8px;padding:8px 10px;border-bottom:1px solid var(--line);}
.deckhead h2{font-size:13px;margin:0;}
#warnings{flex:none;padding:6px 10px;font-size:11px;border-bottom:1px solid var(--line);max-height:120px;overflow:auto;}
.warn-ok{color:#7ee787;}
.warn-item{color:#ffb86b;padding:1px 0;}
.warn-item.bad{color:#ff9b94;}
#decklist{flex:1;overflow:auto;padding:4px 8px;}
.dsec{margin:6px 0 2px;color:var(--accent);font-size:11px;font-weight:700;border-bottom:1px solid var(--line);padding-bottom:2px;
      display:flex;justify-content:space-between;}
.drow{display:flex;align-items:center;gap:7px;padding:3px 2px;border-radius:5px;}
.drow:hover{background:var(--panel2);}
.dthumb{width:30px;height:42px;border-radius:3px;overflow:hidden;background:var(--panel2);flex:none;border:1px solid var(--line);}
.dthumb img{width:100%;height:100%;object-fit:cover;}
.dname{flex:1;min-width:0;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;}
.dname .did{color:var(--dim);font-size:10px;margin-left:5px;}
.dctrl{display:flex;align-items:center;gap:4px;flex:none;}
.mini{padding:1px 7px;font-size:13px;line-height:1.2;min-width:24px;}
.dn{min-width:16px;text-align:center;font-weight:700;}
.empty{color:var(--dim);padding:18px 10px;text-align:center;}

.outwrap{flex:none;border-top:1px solid var(--line);padding:8px 10px;background:var(--panel);}
.outwrap .row{display:flex;gap:6px;margin-bottom:6px;flex-wrap:wrap;}
#out{width:100%;height:150px;background:#0c1116;border:1px solid var(--line);color:var(--txt);
     border-radius:6px;padding:8px;font:12px/1.4 ui-monospace,"Cascadia Code",Consolas,monospace;resize:vertical;}

/* ---------- hover preview ---------- */
#preview{position:fixed;left:0;top:0;z-index:40;display:none;width:248px;pointer-events:none;
         background:var(--panel);border:1px solid var(--accent);border-radius:10px;padding:6px;box-shadow:0 10px 30px #000b;}
#preview img{display:block;width:100%;border-radius:6px;background:var(--panel2);min-height:60px;}
#preview .cap{margin-top:6px;font-size:12px;line-height:1.4;}
#preview .cap .sub{color:var(--dim);margin-top:2px;font-size:11px;}

/* ---------- toast + setup ---------- */
#toast{position:fixed;left:50%;bottom:28px;transform:translateX(-50%);z-index:50;background:#2c3a48;
       border:1px solid var(--accent);color:var(--txt);padding:8px 16px;border-radius:8px;display:none;box-shadow:0 6px 20px #000a;}
.shake{animation:sh .3s;}
@keyframes sh{0%,100%{transform:translateX(0)}25%{transform:translateX(-4px)}75%{transform:translateX(4px)}}
#setup{position:fixed;inset:0;z-index:60;background:#0b0f14ee;display:flex;align-items:center;justify-content:center;}
#setup.hide{display:none;}
#setup .box{max-width:560px;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:22px 26px;}
#setup h2{margin-top:0;color:var(--accent);}
#setup code{background:#0c1116;border:1px solid var(--line);border-radius:4px;padding:1px 5px;}
#setup pre{background:#0c1116;border:1px solid var(--line);border-radius:6px;padding:10px;overflow:auto;}
a{color:var(--accent);}
</style>
</head>
<body>
<header>
  <h1 data-i18n="title">デッキビルダー</h1>
  <span class="sub" data-i18n="subtitle">PTCG AI Battle Challenge</span>
  <span class="spacer"></span>
  <span id="count" class="count-badge">0 / 60</span>
  <button id="langbtn">EN</button>
</header>

<div id="main">
  <section id="poolpane">
    <div id="filters">
      <div class="frow">
        <input id="q" type="text" placeholder="検索…">
        <button id="reset" data-i18n="reset">フィルタ解除</button>
        <span class="results" id="results"></span>
      </div>
      <div class="frow"><span class="lbl" data-i18n="fCat">種類</span><span id="fcats" class="chips"></span></div>
      <div class="frow"><span class="lbl" data-i18n="fType">タイプ</span><span id="ftypes" class="chips"></span></div>
      <div class="frow"><span class="lbl" data-i18n="fStage">進化</span><span id="fstages" class="chips"></span></div>
      <div class="frow">
        <span class="lbl" data-i18n="fFlag">特性</span><span id="fflags" class="chips"></span>
        <span class="lbl" data-i18n="fExp" style="margin-left:8px;">セット</span>
        <select id="fexp"></select>
        <span class="lbl" data-i18n="fHp" style="margin-left:8px;">HP</span>
        <input id="fhpmin" type="number" min="0" max="400" step="10" placeholder="min">
        <span>–</span>
        <input id="fhpmax" type="number" min="0" max="400" step="10" placeholder="max">
      </div>
    </div>
    <div id="pool"></div>
  </section>

  <aside id="deckpane">
    <div class="deckhead">
      <h2 data-i18n="deckTitle">デッキ</h2>
      <span class="spacer" style="flex:1"></span>
      <button id="clear" data-i18n="clear">クリア</button>
    </div>
    <div id="warnings"></div>
    <div id="decklist"></div>
    <div class="outwrap">
      <div class="row">
        <button id="create" class="primary" data-i18n="create">作成</button>
        <button id="copy" data-i18n="copy">コピー</button>
        <button id="load" data-i18n="load">読み込み</button>
      </div>
      <textarea id="out" spellcheck="false" placeholder=""></textarea>
    </div>
  </aside>
</div>

<div id="preview"><img id="pvimg" alt=""><div class="cap" id="pvcap"></div></div>
<div id="toast"></div>

<div id="setup" class="hide">
  <div class="box">
    <h2 data-i18n="setupTitle">カードデータが見つかりません</h2>
    <p data-i18n-html="setupBody">
      <code>assets/cards_db.js</code> が必要です。プロジェクトルートで次を実行して生成してください:
    </p>
    <pre>.venv/Scripts/python.exe visualizer/_export_card_db.py</pre>
    <p data-i18n="setupOr">または、生成済みの cards_db.js / .json をここで読み込めます:</p>
    <input id="dbfile" type="file" accept=".js,.json">
  </div>
</div>

<!-- Card database (generated by _export_card_db.py). Missing under file:// → setup overlay below. -->
<script src="assets/cards_db.js"></script>
<script>
"use strict";
/* ========================= constants ========================= */
const ENERGY={
  0:{en:'Colorless',ja:'無',col:'#cdd3d8'},
  1:{en:'Grass',ja:'草',col:'#6fbf5b'},
  2:{en:'Fire',ja:'炎',col:'#e2643b'},
  3:{en:'Water',ja:'水',col:'#4a9ff5'},
  4:{en:'Lightning',ja:'雷',col:'#e6c12f'},
  5:{en:'Psychic',ja:'超',col:'#b46cd6'},
  6:{en:'Fighting',ja:'闘',col:'#c2703f'},
  7:{en:'Darkness',ja:'悪',col:'#5a6b7b'},
  8:{en:'Metal',ja:'鋼',col:'#8fa3b3'},
  9:{en:'Dragon',ja:'竜',col:'#c9a227'},
  10:{en:'Rainbow',ja:'虹',col:'#9b7fd6'},
  11:{en:'Team Rocket',ja:'ロケット団',col:'#7a3b8f'},
};
const CARD_TYPE={
  0:{en:'Pokémon',ja:'ポケモン'}, 1:{en:'Item',ja:'グッズ'}, 2:{en:'Tool',ja:'ポケモンのどうぐ'},
  3:{en:'Supporter',ja:'サポート'}, 4:{en:'Stadium',ja:'スタジアム'},
  5:{en:'Basic Energy',ja:'基本エネルギー'}, 6:{en:'Special Energy',ja:'特殊エネルギー'},
};
const STAGES=[{k:'basic',en:'Basic',ja:'たね'},{k:'stage1',en:'Stage 1',ja:'1進化'},{k:'stage2',en:'Stage 2',ja:'2進化'}];
const FLAGS =[{k:'ex',en:'ex',ja:'ex'},{k:'mega',en:'Mega ex',ja:'メガ'},{k:'ace',en:'ACE SPEC',ja:'ACE SPEC'},{k:'tera',en:'Tera',ja:'テラスタル'}];

const I18N={
  ja:{
    title:'デッキビルダー', subtitle:'PTCG AI Battle Challenge',
    reset:'フィルタ解除', fCat:'種類', fType:'タイプ', fStage:'進化', fFlag:'特性', fExp:'セット', fHp:'HP',
    deckTitle:'デッキ', clear:'クリア', create:'作成', copy:'コピー', load:'読み込み',
    searchPh:'カード名 / ID で検索…', resultsN:n=>`${n} 件`, expAll:'すべて',
    emptyDeck:'カードをクリックして追加', secPokemon:'ポケモン', secTrainer:'トレーナーズ', secEnergy:'エネルギー',
    warnOk:'✓ 合法なデッキ（60枚）', warnTotal:n=>`合計 ${n}/60 枚（60枚にしてください）`,
    warnNoBasic:'たねポケモンが0枚です（最低1枚必要）',
    warnCopies:(nm,c)=>`「${nm}」が ${c} 枚（同名は4枚まで）`,
    warnAce:c=>`ACE SPEC が ${c} 枚（1枚まで）`,
    tFull:'デッキは60枚までです', tAce:'ACE SPEC は1枚までです', tCopies:'同名カードは4枚までです',
    copied:'コピーしました', copyFail:'コピーできませんでした（手動でコピーしてください）',
    loaded:n=>`${n}枚を読み込みました`, loadEmpty:'読み込めるデッキが見つかりません', loadSkip:n=>`（不明なID ${n}件はスキップ）`,
    setupTitle:'カードデータが見つかりません',
    setupBody:'<code>assets/cards_db.js</code> が必要です。プロジェクトルートで次を実行して生成してください:',
    setupOr:'または、生成済みの cards_db.js / .json をここで読み込めます:',
    sub:(c)=>`${CARD_TYPE[c.type].ja}${c.hp?' · HP'+c.hp:''}${c.exp?' · '+c.exp+(c.no?' '+c.no:''):''}`,
  },
  en:{
    title:'Deck Builder', subtitle:'PTCG AI Battle Challenge',
    reset:'Reset filters', fCat:'Type', fType:'Energy', fStage:'Stage', fFlag:'Trait', fExp:'Set', fHp:'HP',
    deckTitle:'Deck', clear:'Clear', create:'Create', copy:'Copy', load:'Load',
    searchPh:'Search name / ID…', resultsN:n=>`${n} cards`, expAll:'All',
    emptyDeck:'Click a card to add it', secPokemon:'Pokémon', secTrainer:'Trainers', secEnergy:'Energy',
    warnOk:'✓ Legal deck (60 cards)', warnTotal:n=>`${n}/60 cards (must be 60)`,
    warnNoBasic:'No Basic Pokémon (at least 1 required)',
    warnCopies:(nm,c)=>`"${nm}" ×${c} (max 4 of the same name)`,
    warnAce:c=>`${c} ACE SPEC cards (max 1)`,
    tFull:'A deck holds at most 60 cards', tAce:'Only 1 ACE SPEC allowed', tCopies:'Max 4 cards of the same name',
    copied:'Copied', copyFail:'Copy failed (please copy manually)',
    loaded:n=>`Loaded ${n} cards`, loadEmpty:'No deck found to load', loadSkip:n=>` (${n} unknown IDs skipped)`,
    setupTitle:'Card data not found',
    setupBody:'<code>assets/cards_db.js</code> is required. Generate it from the project root:',
    setupOr:'Or load a generated cards_db.js / .json here:',
    sub:(c)=>`${CARD_TYPE[c.type].en}${c.hp?' · HP'+c.hp:''}${c.exp?' · '+c.exp+(c.no?' '+c.no:''):''}`,
  },
};
let LANG='ja'; try{ LANG=localStorage.getItem('ptcg_lang')||'ja'; }catch(e){}
function T(key,...a){ const v=(I18N[LANG]||I18N.ja)[key]; return typeof v==='function'?v(...a):(v!=null?v:key); }

/* ========================= state ========================= */
let CARD={};                 // id -> card
const deck={};               // id -> count
const filters={q:'',cats:new Set(),types:new Set(),stages:new Set(),flags:new Set(),exp:'',hpMin:null,hpMax:null};

/* ========================= helpers ========================= */
function esc(s){return (s==null?'':''+s).replace(/[&<>"]/g,m=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[m]));}
function disp(c){return LANG==='ja'?(c.jp||c.name):c.name;}
function cardImgUrl(id){return 'assets/cards'+(LANG==='ja'?'_jp':'')+'/'+id+'.jpg';}
function deckTotal(){let t=0;for(const k in deck)t+=deck[k];return t;}
function nameCounts(){const m={};for(const id in deck){const c=CARD[id];if(c.type===5)continue;m[c.name]=(m[c.name]||0)+deck[id];}return m;}
function aceCount(){let t=0;for(const id in deck)if(CARD[id].ace)t+=deck[id];return t;}
function hasBasicPokemon(){for(const id in deck){const c=CARD[id];if(c.type===0&&c.basic)return true;}return false;}
function canAdd(c){
  if(deckTotal()>=60) return {ok:false,why:'tFull'};
  if(c.ace && aceCount()>=1) return {ok:false,why:'tAce'};
  if(c.type!==5){const nc=nameCounts();if((nc[c.name]||0)>=4) return {ok:false,why:'tCopies'};}
  return {ok:true};
}

/* ====== variable-name + output generation (must match selfplay/_generate_agents.py) ====== */
function energyWord(e){return (ENERGY[e]?ENERGY[e].en:'Colorless').replace(/[^A-Za-z]/g,'');}
function varName(c){
  if(c.type===5) return 'Basic_'+energyWord(c.energy)+'_Energy';
  let s=c.name||('Card'+c.id);
  s=s.normalize('NFD').replace(/[̀-ͯ]/g,'');   // strip accents (Pokémon -> Pokemon)
  s=s.replace(/['’]s\b/gi,'').replace(/['’]/g,''); // drop possessive 's and apostrophes
  s=s.replace(/[^A-Za-z0-9]+/g,'_').replace(/^_+|_+$/g,'');
  if(!s) s='Card'+c.id;
  if(/^[0-9]/.test(s)) s='C_'+s;
  return s;
}
function uniqVar(base,used){let v=base,k=2;while(used.has(v)){v=base+'_'+k;k++;}used.add(v);return v;}
// non-basic-energy first (id asc), then basic energy last (id asc) — matches mega_abomasnow.py
function orderedUniq(){
  return Object.keys(deck).filter(id=>deck[id]>0).map(Number).sort((a,b)=>{
    const ga=CARD[a].type===5?1:0, gb=CARD[b].type===5?1:0;
    return ga!==gb?ga-gb:a-b;
  });
}
function deckLiteral(){
  const arr=[];
  for(const id of orderedUniq()) for(let k=0;k<deck[id];k++) arr.push(id);
  let out='DECK = [\n';
  for(let i=0;i<arr.length;i+=10) out+='    '+arr.slice(i,i+10).join(', ')+',\n';
  return out+']\n';
}
function decklistBlock(){
  const used=new Set(); let out='# Decklist\n';
  for(const id of orderedUniq()) out+=uniqVar(varName(CARD[id]),used)+' = '+id+'  # ×'+deck[id]+'\n';
  return out;
}
function buildOutput(){return deckLiteral()+'\n'+decklistBlock();}
function parseDeckText(text){
  const counts={};
  const re=/^\s*\w+\s*=\s*(\d+)\s*#\s*[×xX]\s*(\d+)\s*$/;
  let found=false;
  for(const line of text.split(/\r?\n/)){const m=line.match(re);if(m){found=true;const id=+m[1],n=+m[2];counts[id]=(counts[id]||0)+n;}}
  if(found) return counts;
  for(const t of (text.match(/\d+/g)||[])){const id=+t;if(id>=1&&id<=1267)counts[id]=(counts[id]||0)+1;}
  return counts;
}

/* ========================= filters ========================= */
function distinct(getter){const s=new Set();for(const c of CARD_DB)s.add(getter(c));return [...s];}
function buildFilters(){
  // categories present
  const cats=distinct(c=>c.type).sort((a,b)=>a-b);
  document.getElementById('fcats').innerHTML=cats.map(t=>
    `<span class="chip" data-grp="cats" data-val="${t}">${esc(CARD_TYPE[t][LANG]||CARD_TYPE[t].en)}</span>`).join('');
  // energy types present among Pokémon / energy cards
  const types=distinct(c=>(c.type===0||c.type===5||c.type===6)?c.energy:-1).filter(e=>e>=0).sort((a,b)=>a-b);
  document.getElementById('ftypes').innerHTML=types.map(e=>
    `<span class="chip" data-grp="types" data-val="${e}"><span class="swatch" style="background:${ENERGY[e].col}"></span>${esc(ENERGY[e][LANG]||ENERGY[e].en)}</span>`).join('');
  document.getElementById('fstages').innerHTML=STAGES.map(s=>
    `<span class="chip" data-grp="stages" data-val="${s.k}">${esc(LANG==='ja'?s.ja:s.en)}</span>`).join('');
  document.getElementById('fflags').innerHTML=FLAGS.map(f=>
    `<span class="chip" data-grp="flags" data-val="${f.k}">${esc(LANG==='ja'?f.ja:f.en)}</span>`).join('');
  const exps=distinct(c=>c.exp).filter(Boolean).sort();
  const sel=document.getElementById('fexp');
  sel.innerHTML=`<option value="">${esc(T('expAll'))}</option>`+exps.map(e=>`<option value="${esc(e)}">${esc(e)}</option>`).join('');
  sel.value=filters.exp;
  // re-apply active states
  document.querySelectorAll('#filters .chip').forEach(ch=>{
    const g=ch.dataset.grp, v=ch.dataset.val;
    const set=filters[g]; const val=(g==='stages'||g==='flags')?v:+v;
    if(set.has(val)) ch.classList.add('on');
  });
}
function matchFilter(c){
  const f=filters;
  if(f.q){
    const q=f.q.toLowerCase();
    if(!(String(c.id)===f.q || (c.name||'').toLowerCase().includes(q) || (c.jp||'').toLowerCase().includes(q))) return false;
  }
  if(f.cats.size && !f.cats.has(c.type)) return false;
  if(f.types.size){ if(!(c.type===0||c.type===5||c.type===6)) return false; if(!f.types.has(c.energy)) return false; }
  if(f.stages.size){
    if(c.type!==0) return false;
    let ok=(f.stages.has('basic')&&c.basic)||(f.stages.has('stage1')&&c.stage1)||(f.stages.has('stage2')&&c.stage2);
    if(!ok) return false;
  }
  if(f.flags.size){
    let ok=(f.flags.has('ex')&&c.ex)||(f.flags.has('mega')&&c.mega)||(f.flags.has('ace')&&c.ace)||(f.flags.has('tera')&&c.tera);
    if(!ok) return false;
  }
  if(f.exp && c.exp!==f.exp) return false;
  if(f.hpMin!=null && (c.hp||0)<f.hpMin) return false;
  if(f.hpMax!=null && (c.hp||0)>f.hpMax) return false;
  return true;
}

/* ========================= rendering ========================= */
function markHtml(c){
  let m='';
  if(c.ace) m+='<span class="mk ace">ACE</span>';
  else if(c.mega) m+='<span class="mk mega">M</span>';
  else if(c.ex) m+='<span class="mk ex">ex</span>';
  if(c.tera) m+='<span class="mk tera">T</span>';
  return m;
}
function poolCardHtml(c){
  const n=deck[c.id]||0;
  return `<div class="card${n?' in':''}" data-id="${c.id}" title="${esc(disp(c))} (#${c.id})">`
    +`<img class="cimg" decoding="async" data-src="${cardImgUrl(c.id)}" alt="">`
    +`<div class="txt"><div class="nm">${esc(disp(c))}</div><div class="meta">#${c.id}</div></div>`
    +`<div class="marks">${markHtml(c)}</div>`
    +`<span class="cnt"${n?'':' style="display:none"'}>×${n}</span></div>`;
}
const pool=document.getElementById('pool');

/* progressive image loading: only load a card's <img> once it scrolls near view,
   throttled to a few concurrent requests so large pools load smoothly in order. */
const IMG_MAX=8, imgQueue=[]; let imgActive=0, imgObserver=null;
function pumpImg(){
  while(imgActive<IMG_MAX && imgQueue.length){
    const img=imgQueue.shift();
    if(!img || !img.isConnected || !img.dataset.src){ continue; }
    imgActive++;
    img.onload=()=>{ if(img.parentElement) img.parentElement.classList.add('hasimg'); img.removeAttribute('data-src'); imgActive=Math.max(0,imgActive-1); pumpImg(); };
    img.onerror=()=>{ img.remove(); imgActive=Math.max(0,imgActive-1); pumpImg(); };
    img.src=img.dataset.src;
  }
}
function observePoolImages(){
  if(!('IntersectionObserver' in window)){            // fallback: queue everything (still throttled)
    pool.querySelectorAll('img[data-src]').forEach(img=>imgQueue.push(img)); pumpImg(); return;
  }
  if(!imgObserver){
    imgObserver=new IntersectionObserver(ents=>{
      for(const e of ents){ if(e.isIntersecting){ imgObserver.unobserve(e.target); const img=e.target.querySelector('img[data-src]'); if(img) imgQueue.push(img); } }
      pumpImg();
    },{root:pool,rootMargin:'300px 0px'});
  }
  imgObserver.disconnect(); imgQueue.length=0;          // drop stale observations from the previous render
  pool.querySelectorAll('.card').forEach(c=>imgObserver.observe(c));
}
function renderPool(){
  const list=CARD_DB.filter(matchFilter).sort((a,b)=>a.id-b.id);
  pool.innerHTML=list.map(poolCardHtml).join('');
  document.getElementById('results').textContent=T('resultsN',list.length);
  observePoolImages();
}
function updateBadge(id){
  const el=pool.querySelector('.card[data-id="'+id+'"]'); if(!el) return;
  const n=deck[id]||0, cnt=el.querySelector('.cnt');
  el.classList.toggle('in',n>0);
  cnt.textContent='×'+n; cnt.style.display=n>0?'':'none';
}

const decklistEl=document.getElementById('decklist');
function renderDeck(){
  const ids=Object.keys(deck).filter(id=>deck[id]>0).map(Number);
  if(!ids.length){ decklistEl.innerHTML=`<div class="empty">${esc(T('emptyDeck'))}</div>`; return; }
  const groups=[
    {key:'secPokemon',ids:ids.filter(id=>CARD[id].type===0)},
    {key:'secTrainer',ids:ids.filter(id=>[1,2,3,4].includes(CARD[id].type))},
    {key:'secEnergy', ids:ids.filter(id=>CARD[id].type===5||CARD[id].type===6)},
  ];
  let html='';
  for(const g of groups){
    if(!g.ids.length) continue;
    g.ids.sort((a,b)=>a-b);
    const sub=g.ids.reduce((s,id)=>s+deck[id],0);
    html+=`<div class="dsec"><span>${esc(T(g.key))}</span><span>${sub}</span></div>`;
    html+=g.ids.map(id=>{
      const c=CARD[id];
      return `<div class="drow" data-id="${id}">`
        +`<div class="dthumb"><img src="${cardImgUrl(id)}" loading="lazy" onerror="this.remove()"></div>`
        +`<div class="dname">${esc(disp(c))}<span class="did">#${id}</span></div>`
        +`<div class="dctrl"><button class="mini" data-act="dec" data-id="${id}">−</button>`
        +`<span class="dn">${deck[id]}</span>`
        +`<button class="mini" data-act="inc" data-id="${id}">＋</button></div></div>`;
    }).join('');
  }
  decklistEl.innerHTML=html;
}
function renderWarnings(){
  const total=deckTotal(), issues=[];
  if(total!==60) issues.push({t:T('warnTotal',total),bad:total>60});
  if(!hasBasicPokemon()) issues.push({t:T('warnNoBasic'),bad:true});
  const nc=nameCounts();
  for(const nm in nc) if(nc[nm]>4) issues.push({t:T('warnCopies',nm,nc[nm]),bad:true});
  const ac=aceCount(); if(ac>1) issues.push({t:T('warnAce',ac),bad:true});
  const w=document.getElementById('warnings');
  if(!issues.length && total===60){ w.innerHTML=`<div class="warn-ok">${esc(T('warnOk'))}</div>`; }
  else w.innerHTML=issues.map(i=>`<div class="warn-item${i.bad?' bad':''}">• ${esc(i.t)}</div>`).join('');
}
function updateCount(){
  const total=deckTotal(), el=document.getElementById('count');
  el.textContent=total+' / 60';
  el.classList.toggle('ok',total===60);
  el.classList.toggle('over',total>60);
}
function saveDeck(){try{localStorage.setItem('ptcg_deck',JSON.stringify(deck));}catch(e){}}
function refreshDeckUI(){updateCount();renderWarnings();renderDeck();saveDeck();}

/* ========================= deck mutations ========================= */
function addCard(id){
  const c=CARD[id]; if(!c) return;
  const r=canAdd(c);
  if(!r.ok){ toast(T(r.why)); shakeCard(id); return; }
  deck[id]=(deck[id]||0)+1; updateBadge(id); refreshDeckUI();
}
function removeCard(id){
  if(!deck[id]) return;
  deck[id]--; if(deck[id]<=0) delete deck[id];
  updateBadge(id); refreshDeckUI();
}
function setDeck(counts){
  for(const k in deck) delete deck[k];
  let skipped=0;
  for(const id in counts){ if(CARD[id]) deck[id]=counts[id]; else skipped++; }
  renderPool(); refreshDeckUI();
  return skipped;
}
function clearDeck(){ for(const k in deck) delete deck[k]; renderPool(); refreshDeckUI(); }
function shakeCard(id){const el=pool.querySelector('.card[data-id="'+id+'"]');if(el){el.classList.remove('shake');void el.offsetWidth;el.classList.add('shake');}}

/* ========================= hover preview ========================= */
const preview=document.getElementById('preview'),pvImg=document.getElementById('pvimg'),pvCap=document.getElementById('pvcap');
let pvId=null;
function showPreview(id){
  if(id===pvId){preview.style.display='block';return;}
  pvId=id; const c=CARD[id];
  pvImg.src=cardImgUrl(id); pvImg.onerror=function(){this.style.visibility='hidden';}; pvImg.style.visibility='visible';
  pvCap.innerHTML=`<b>${esc(disp(c))}</b> <span class="sub">#${id}</span><div class="sub">${esc(T('sub',c))}</div>`;
  preview.style.display='block';
}
function hidePreview(){preview.style.display='none';pvId=null;}
function movePreview(e){
  const pad=16,w=preview.offsetWidth,h=preview.offsetHeight;
  let x=e.clientX+pad,y=e.clientY+pad;
  if(x+w>innerWidth) x=e.clientX-pad-w;
  if(y+h>innerHeight) y=Math.max(6,innerHeight-h-6);
  preview.style.left=x+'px';preview.style.top=y+'px';
}
function attachPreview(container){
  container.addEventListener('mousemove',e=>{const el=e.target.closest('[data-id]');if(el){showPreview(+el.dataset.id);movePreview(e);}else hidePreview();});
  container.addEventListener('mouseleave',hidePreview);
}

/* ========================= toast ========================= */
let toastTimer=null;
function toast(msg){const t=document.getElementById('toast');t.textContent=msg;t.style.display='block';clearTimeout(toastTimer);toastTimer=setTimeout(()=>t.style.display='none',1600);}

/* ========================= i18n apply ========================= */
function applyStaticI18n(){
  document.documentElement.lang=LANG;
  document.querySelectorAll('[data-i18n]').forEach(el=>el.textContent=T(el.dataset.i18n));
  document.querySelectorAll('[data-i18n-html]').forEach(el=>el.innerHTML=T(el.dataset.i18nHtml));
  document.getElementById('q').placeholder=T('searchPh');
  document.getElementById('langbtn').textContent=LANG==='ja'?'EN':'日本語';
}
function setLang(l){
  LANG=l; try{localStorage.setItem('ptcg_lang',l);}catch(e){}
  applyStaticI18n(); buildFilters(); renderPool(); renderDeck(); renderWarnings();
}

/* ========================= events ========================= */
let qTimer=null;
document.getElementById('q').addEventListener('input',e=>{clearTimeout(qTimer);qTimer=setTimeout(()=>{filters.q=e.target.value.trim();renderPool();},120);});
document.getElementById('filters').addEventListener('click',e=>{
  const ch=e.target.closest('.chip'); if(!ch) return;
  const g=ch.dataset.grp, raw=ch.dataset.val, val=(g==='stages'||g==='flags')?raw:+raw, set=filters[g];
  if(set.has(val)){set.delete(val);ch.classList.remove('on');}else{set.add(val);ch.classList.add('on');}
  renderPool();
});
document.getElementById('fexp').addEventListener('change',e=>{filters.exp=e.target.value;renderPool();});
function hpVal(v){v=v.trim();return v===''?null:Math.max(0,parseInt(v,10)||0);}
document.getElementById('fhpmin').addEventListener('input',e=>{filters.hpMin=hpVal(e.target.value);renderPool();});
document.getElementById('fhpmax').addEventListener('input',e=>{filters.hpMax=hpVal(e.target.value);renderPool();});
document.getElementById('reset').addEventListener('click',()=>{
  filters.q='';filters.cats.clear();filters.types.clear();filters.stages.clear();filters.flags.clear();filters.exp='';filters.hpMin=null;filters.hpMax=null;
  document.getElementById('q').value='';document.getElementById('fexp').value='';document.getElementById('fhpmin').value='';document.getElementById('fhpmax').value='';
  document.querySelectorAll('#filters .chip.on').forEach(c=>c.classList.remove('on'));
  renderPool();
});
pool.addEventListener('click',e=>{const el=e.target.closest('.card');if(el)addCard(+el.dataset.id);});
pool.addEventListener('contextmenu',e=>{const el=e.target.closest('.card');if(el){e.preventDefault();removeCard(+el.dataset.id);}});
decklistEl.addEventListener('click',e=>{const b=e.target.closest('button[data-act]');if(!b)return;const id=+b.dataset.id;b.dataset.act==='inc'?addCard(id):removeCard(id);});
attachPreview(pool); attachPreview(decklistEl);

document.getElementById('clear').addEventListener('click',clearDeck);
document.getElementById('create').addEventListener('click',()=>{document.getElementById('out').value=buildOutput();});
document.getElementById('copy').addEventListener('click',()=>{
  const out=document.getElementById('out'); if(!out.value)out.value=buildOutput();
  out.select(); let ok=false; try{ok=document.execCommand('copy');}catch(e){}
  if(!ok && navigator.clipboard){navigator.clipboard.writeText(out.value).then(()=>toast(T('copied')),()=>toast(T('copyFail')));return;}
  toast(ok?T('copied'):T('copyFail'));
});
document.getElementById('load').addEventListener('click',()=>{
  const text=document.getElementById('out').value;
  const counts=parseDeckText(text);
  const total=Object.values(counts).reduce((a,b)=>a+b,0);
  if(!total){toast(T('loadEmpty'));return;}
  const skipped=setDeck(counts);
  const loaded=deckTotal();
  toast(T('loaded',loaded)+(skipped?T('loadSkip',skipped):''));
});
document.getElementById('langbtn').addEventListener('click',()=>setLang(LANG==='ja'?'en':'ja'));
document.addEventListener('keydown',e=>{
  if(e.key==='Escape')hidePreview();
  if(e.key==='/'&&document.activeElement.id!=='q'&&document.activeElement.id!=='out'){e.preventDefault();document.getElementById('q').focus();}
});

/* ========================= boot ========================= */
function boot(){
  CARD={}; for(const c of CARD_DB) CARD[c.id]=c;
  // restore saved deck (validated)
  try{const saved=JSON.parse(localStorage.getItem('ptcg_deck')||'{}');for(const id in saved)if(CARD[id])deck[id]=saved[id];}catch(e){}
  applyStaticI18n(); buildFilters(); renderPool(); refreshDeckUI();
  document.getElementById('setup').classList.add('hide');
}
function loadDbFile(file){
  file.text().then(txt=>{
    try{
      let db;
      if(/\.json$/i.test(file.name)) db=JSON.parse(txt);
      else { const fw={},fm={}; new Function('window','module',txt+'\n;')(fw,fm); db=fw.CARD_DB||fm.exports; }
      if(!Array.isArray(db)||!db.length) throw new Error('invalid card DB');
      window.CARD_DB=db; window.CARD_DB&&(globalThis.CARD_DB=db); boot();
    }catch(err){ alert('cards_db load error: '+err.message); }
  });
}
document.getElementById('dbfile').addEventListener('change',e=>{if(e.target.files[0])loadDbFile(e.target.files[0]);});

if(typeof CARD_DB!=='undefined' && Array.isArray(CARD_DB) && CARD_DB.length){
  boot();
}else{
  applyStaticI18n();
  document.getElementById('setup').classList.remove('hide');
}
</script>
</body>
</html>

'''

# %% [notebook cell 9]
# Step 4: show the replay visualizer. It is written to /kaggle/working and shown via IFrame(src=...)
# so its relative 'assets/...' paths resolve to /kaggle/working/assets and the extracted card art loads.
import os
from IPython.display import IFrame, display
os.makedirs('/kaggle/working', exist_ok=True)
with open('/kaggle/working/index.html', 'w', encoding='utf-8') as _f:
    _f.write(vis_html)
display(IFrame(src='index.html', width='100%', height=900))

# %% [notebook cell 11]
# Step 4: show the deck builder. Served from /kaggle/working via IFrame(src=...) so it loads
# assets/cards_db.js (Step 2) and the card art (Step 1) from /kaggle/working/assets.
from IPython.display import IFrame, display
with open('/kaggle/working/deckbuilder.html', 'w', encoding='utf-8') as _f:
    _f.write(deck_html)
display(IFrame(src='deckbuilder.html', width='100%', height=900))
