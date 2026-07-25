# Extracted from takusid__pok-mon-tcg-ai-battle-top-50-deck-database.ipynb
# WARNING: Untrusted third-party code. Review before running.
# Notebook outputs were intentionally omitted.

# %% [notebook cell 2]
import os, glob, json, base64, html as _html
from IPython.display import HTML, display

# ---- データセット検出（ネスト深さに依らず再帰検索）----
def find_base():
    for pat in ["/kaggle/input/**/cards.json", "**/cards.json", "cards.json"]:
        for g in glob.glob(pat, recursive=True):
            return os.path.dirname(g)
    raise FileNotFoundError("cards.json not found under /kaggle/input")

BASE = find_base()
CARDS = json.load(open(os.path.join(BASE, "cards.json")))
try:
    COMMENTARY = json.load(open(os.path.join(BASE, "commentary.json")))
except Exception:
    COMMENTARY = {"rules": [], "fallback": {"title": "デッキ概要", "tags": [], "paras": []}}

DATA = {}  # date -> snapshot dict（decks を持つ）
for f in sorted(glob.glob(os.path.join(BASE, "top_decks", "*.json"))):
    d = json.load(open(f))
    DATA[d["date"]] = d
DATES = sorted(DATA)
if not DATES:
    raise FileNotFoundError("no top_decks/*.json found")
print(f"loaded {len(DATES)} dates: {DATES[0]} .. {DATES[-1]}  /  {len(CARDS)} cards")

# ---- カード画像を base64 データURIに（全日付の和集合・重複排除で一意カードのみ）----
def img_uri(cid):
    for ext, mime in ((".jpg", "jpeg"), (".png", "png")):
        p = os.path.join(BASE, "images", f"{cid}{ext}")
        if os.path.exists(p):
            with open(p, "rb") as fh:
                return "data:image/%s;base64,%s" % (mime, base64.b64encode(fh.read()).decode())
    return ""

used_cids = sorted({str(cid) for d in DATA.values() for deck in d["decks"] for cid, _ in deck["cards"]})
IMG = {}
for cid in used_cids:
    u = img_uri(cid)
    if u:
        IMG[cid] = u
print(f"embedded images: {len(IMG)} / {len(used_cids)} unique cards")
HAVE = set(IMG.keys())

# ---- .k<cid> の背景画像CSS（<style>に1回だけ定義・base64データURIは一意カードで重複排除）----
img_css = "".join(".k%s{background-image:url(%s)!important}" % (cid, u) for cid, u in IMG.items())

# ============================================================================
# ここから: Python 側でデッキ一覧HTMLをプリレンダする関数群（app.js のロジックを移植）。
# 純HTMLの <details> を出力するので JS 無し（静的プレビュー）でも開閉できる。
# ============================================================================
def esc(s):
    return _html.escape("" if s is None else str(s), quote=True)

ENERGY_JA = {"grass":"草","fire":"炎","water":"水","lightning":"雷","psychic":"超",
             "fighting":"闘","dark":"悪","metal":"鋼","dragon":"竜","colorless":"無","special":"特"}
CAT_ORDER = [("pokemon","ポケモン","Pokémon"),("item","グッズ","Item"),("tool","ポケモンのどうぐ","Tool"),
             ("supporter","サポート","Supporter"),("stadium","スタジアム","Stadium"),
             ("basic_energy","基本エネルギー","Basic Energy"),("special_energy","特殊エネルギー","Special Energy")]
GROUP3 = {"pokemon":"pokemon","item":"trainer","tool":"trainer","supporter":"trainer",
          "stadium":"trainer","basic_energy":"energy","special_energy":"energy"}
MEDAL = {1:"g", 2:"s", 3:"b"}
# 英名->和名（進化元の和訳）
NAME_JP = {c["en"]: c["jp"] for c in CARDS.values() if c.get("en") and c.get("jp")}
# アーキタイプ EN->JP
ARCH_JP = {}
for _dt in DATES:
    for _d in DATA[_dt].get("decks", []):
        if _d.get("archetypeJp"):
            ARCH_JP[_d["archetype"]] = _d["archetypeJp"]

def cget(cid):
    return CARDS.get(str(cid), {"en": "#" + str(cid), "cat": "item"})

def cname(c, ja):
    return (c.get("jp") if (ja and c.get("jp")) else (c.get("en") or "#"))

def ckind(c, ja):
    return (c.get("kindJp") if ja else c.get("kind")) or c.get("kind") or ""

def cabilities(c, ja):
    return (c.get("abilitiesJp") if (ja and c.get("abilitiesJp")) else c.get("abilities")) or []

def cattacks(c, ja):
    return (c.get("attacksJp") if (ja and c.get("attacksJp")) else c.get("attacks")) or []

def arch_label(d, ja):
    return (d.get("archetypeJp") if (ja and d.get("archetypeJp")) else d.get("archetype")) or ""

def arch_text(en, ja):
    return ARCH_JP.get(en, en) if ja else en

def energy_pips(cost):
    if not cost:
        return ""
    pips = "".join(
        '<i class="pip" style="background:var(--e-%s)" title="%s"></i>' % (e or "colorless", esc(ENERGY_JA.get(e, e or "")))
        for e in cost)
    return '<span class="pips">' + pips + '</span>'

def badge_html(c):
    b = ""
    if c.get("megaEx"):
        b += '<span class="b mega">Mega ex</span>'
    elif c.get("ex"):
        b += '<span class="b ex">ex</span>'
    if c.get("tera"):
        b += '<span class="b tera">Tera</span>'
    if c.get("aceSpec"):
        b += '<span class="b ace">ACE</span>'
    return b

def analyze(deck):
    groups, counts, total = {}, {}, 0
    for pair in deck.get("cards", []):
        cid, qty = pair[0], pair[1]
        c = cget(cid)
        cat = c.get("cat") or "item"
        groups.setdefault(cat, []).append({"id": cid, "qty": qty, "c": c})
        counts[cat] = counts.get(cat, 0) + qty
        total += qty
    for k in groups:
        groups[k].sort(key=lambda it: (-it["qty"], cname(it["c"], True)))
    return groups, counts, total

def signature_pokemon(deck, n, ja):
    seen, pk = set(), []
    for pair in deck.get("cards", []):
        cid = pair[0]
        c = CARDS.get(str(cid))
        if c and c.get("cat") == "pokemon" and cid not in seen:
            seen.add(cid)
            pk.append((cid, c))
    pk.sort(key=lambda t: (-(2 if t[1].get("megaEx") else 1 if t[1].get("ex") else 0), -(t[1].get("hp") or 0)))
    return pk[:n]

def thumb_html(cid, c, ja):
    if str(cid) in HAVE:
        return ('<div class="thumb k%s" style="background-size:cover;background-position:top" title="%s"></div>'
                # [IPython command] % (cid, esc(cname(c, ja))))
    return '<div class="thumb"></div>'

def card_frame(cid, c, ja):
    ftext = '<span class="ftext">%s</span>' % esc(cname(c, ja))
    if str(cid) in HAVE:
        return '<div class="frame k%s" style="background-size:cover;background-position:center">%s</div>' % (cid, ftext)
    return '<div class="frame">%s</div>' % ftext

def deck_commentary(d):
    if not COMMENTARY or not COMMENTARY.get("rules"):
        return COMMENTARY.get("fallback") if COMMENTARY else None
    hay = (d.get("archetype", "") + " " + " ".join(
        (CARDS.get(str(p[0]), {}).get("en") or "") for p in d.get("cards", []))).lower()
    for r in COMMENTARY["rules"]:
        if str(r.get("key", "")).lower() in hay:
            return r
    return COMMENTARY.get("fallback")

# ---- カード詳細（ネスト <details class="card-d">）----
def card_detail(cid, c, qty, ja):
    nm = cname(c, ja)
    summary = (
        '<summary class="card-d-sum">' +
        card_frame(cid, c, ja) +
        '<span class="qty">×%d</span>' % qty +
        (('<span class="cbadges">%s</span>' % badge_html(c)) if badge_html(c) else "") +
        '<div class="cname">%s</div>' % esc(nm) +
        '</summary>')

    type_chip = ('<span class="chip type"><i class="pip" style="background:var(--e-%s)"></i>%s</span>'
                 # [IPython command] % (c["type"], esc(ENERGY_JA.get(c["type"], c["type"])))) if c.get("type") else ""
    kind_chip = '<span class="chip">%s</span>' % esc(ckind(c, ja))

    stats = ""
    if c.get("cat") == "pokemon":
        bits = []
        if c.get("hp"):
            bits.append('<div class="cs"><span class="k">HP</span><span class="v">%s</span></div>' % c["hp"])
        if c.get("weak"):
            bits.append('<div class="cs"><span class="k">%s</span><span class="v"><i class="pip sm" style="background:var(--e-%s)"></i>%s</span></div>'
                        # [IPython command] % (("弱点" if ja else "Weak"), c["weak"], esc(ENERGY_JA.get(c["weak"], c["weak"]))))
        if c.get("resist"):
            bits.append('<div class="cs"><span class="k">%s</span><span class="v"><i class="pip sm" style="background:var(--e-%s)"></i>%s</span></div>'
                        # [IPython command] % (("抵抗" if ja else "Resist"), c["resist"], esc(ENERGY_JA.get(c["resist"], c["resist"]))))
        if c.get("retreat") is not None:
            rp = ["colorless"] * int(c["retreat"])
            bits.append('<div class="cs"><span class="k">%s</span><span class="v">%s</span></div>'
                        # [IPython command] % (("にげる" if ja else "Retreat"), (energy_pips(rp) or "0")))
        stats = '<div class="cstats">%s</div>' % "".join(bits)

    is_pk = c.get("cat") == "pokemon"
    sections = ""
    for ab in cabilities(c, ja):
        sections += ('<div class="cx %s"><div class="cx-h"><span class="tag2">%s</span><strong>%s</strong></div><p>%s</p></div>'
                     # [IPython command] % (("ability" if is_pk else "effect"),
                        (("特性" if ja else "Ability") if is_pk else ("効果" if ja else "Effect")),
                        esc(ab.get("name", "")), esc(ab.get("text", ""))))
    for at in cattacks(c, ja):
        dmg = ('<span class="dmg">%s</span>' % esc(str(at["damage"]))) if at.get("damage") else ""
        txt = ('<p>%s</p>' % esc(at["text"])) if at.get("text") else ""
        sections += ('<div class="cx attack"><div class="cx-h">%s<strong>%s</strong>%s</div>%s</div>'
                     # [IPython command] % (energy_pips(at.get("cost")), esc(at.get("name", "")), dmg, txt))
    if not sections:
        sections = '<p class="cx-none">%s</p>' % ("このカードに特性・ワザ・効果テキストはありません。" if ja else "No abilities, attacks or effects.")

    big = ('<div class="cbig k%s" style="background-size:cover;background-position:center"></div>' % cid) if str(cid) in HAVE else ""
    evo = (('<div class="evo">%s%s</div>'
            # [IPython command] % (("進化元: " if ja else "Evolves from: "),
               esc(NAME_JP.get(c["evolvesFrom"], c["evolvesFrom"]) if ja else c["evolvesFrom"])))
           if c.get("evolvesFrom") else "")

    body = (
        '<div class="card-detail">'
        '<div class="cd-img"><div class="cbig-wrap"><div class="cbig-fb">%s</div>%s</div></div>'
        '<div class="cd-info"><h2>%s</h2>'
        '<div class="chips">%s%s%s</div>%s%s'
        '<div class="cx-list">%s</div></div></div>'
        # [IPython command] % (esc(nm), big, esc(nm), kind_chip, type_chip, badge_html(c), evo, stats, sections))

    return '<details class="card-d">%s<div class="card-d-body">%s</div></details>' % (summary, body)

# ---- デッキ行（<details class="deck-row-d">）----
def deck_details(d, ja):
    groups, counts, total = analyze(d)
    rate, gm = d.get("winRate"), d.get("games") or 0
    wn = round(rate / 100 * gm) if (rate is not None and gm) else 0

    # summary（既存 .deck-row の 4 グリッドを流用）
    if MEDAL.get(d["rank"]):
        badge = '<span class="medal %s">%d</span>' % (MEDAL[d["rank"]], d["rank"])
    else:
        badge = '<span class="num">%d</span>' % d["rank"]
    thumbs = "".join(thumb_html(cid, c, ja) for cid, c in signature_pokemon(d, 3, ja))
    cell = ('<div class="deck-cell"><div class="thumbs">%s</div>'
            '<div class="deck-meta"><div class="team">%s</div><div class="arch">%s</div></div></div>'
            # [IPython command] % (thumbs, esc(d.get("team", "")), esc(arch_label(d, ja))))
    sc = ('<div class="score-cell"><div class="score">%d</div><div class="games">%d%s</div></div>'
          # [IPython command] % (round(d["score"]), gm, (" 戦" if ja else " g")))
    if rate is None:
        wr = '<div class="wr-cell"><div class="wr-top"><span class="pct">—</span></div><div class="mini-bar"></div></div>'
    else:
        low = " low" if gm < 20 else ""
        wr = ('<div class="wr-cell"><div class="wr-top"><span class="pct">%d%%</span><span class="n">%s</span></div>'
              '<div class="mini-bar%s"><span style="width:%s%%"></span></div></div>'
              # [IPython command] % (round(rate), (("%d/%d" % (wn, gm)) if gm else ""), low, rate))
    summary = ('<summary class="deck-row-sum"><div class="rank"><span class="rank-wrap">%s</span></div>%s%s%s'
               '<span class="expand-hint" aria-hidden="true">▾</span></summary>' % (badge, cell, sc, wr))

    # body（解説＋カテゴリ別カードグリッド）
    body = '<div class="deck-d-body">'
    low = gm < 20
    wr_txt = "—" if rate is None else ("%.1f%%" % rate)
    metrics = (
        '<div class="m"><div class="k">%s</div><div class="v">%.1f</div></div>'
        '<div class="m"><div class="k">%s</div><div class="v win">%s</div></div>'
        '<div class="m"><div class="k">%s</div><div class="v">%d<span style="font-size:14px;color:var(--text-muted);font-weight:600"> / %d</span></div></div>'
        '<div class="m"><div class="k">%s</div><div class="v">%d<span style="font-size:14px;color:var(--text-muted);font-weight:600"> %s</span></div></div>'
        # [IPython command] % (("レート" if ja else "Rating"), d["score"],
           ("勝率" if ja else "Win rate"), wr_txt,
           ("戦績" if ja else "Record"), wn, gm,
           ("合計" if ja else "Total"), total, ("枚" if ja else "cards")))
    body += '<div class="mmetrics">%s</div>' % metrics
    if rate is not None:
        lowspan = ('<span class="lowsample">%s</span>'
                   # [IPython command] % (("サンプル少 (%d戦)" % gm) if ja else ("low sample (%d)" % gm))) if low else ""
        body += ('<div class="mwr"><div class="track"><div class="w" style="width:%s%%"></div><div class="l" style="width:%s%%"></div></div>'
                 '<div class="lab"><span>%s%d</span>%s<span>%s%d</span></div></div>'
                 # [IPython command] % (rate, 100 - rate, ("勝 " if ja else "W "), wn, lowspan, ("敗 " if ja else "L "), gm - wn))

    cm = deck_commentary(d)
    if cm:
        c_title = cm.get("title") if ja else (cm.get("titleEn") or cm.get("title"))
        c_tags = (cm.get("tags") if ja else (cm.get("tagsEn") or cm.get("tags"))) or []
        c_paras = (cm.get("paras") if ja else (cm.get("parasEn") or cm.get("paras"))) or []
        tags = "".join('<span class="c-tag">%s</span>' % esc(t) for t in c_tags)
        paras = "".join('<p>%s</p>' % esc(p) for p in c_paras)
        body += ('<div class="commentary"><div class="c-head"><span class="c-ic">📖</span><h3>%s</h3></div>%s%s</div>'
                 # [IPython command] % (esc(c_title or ("デッキ解説" if ja else "Deck notes")),
                    (('<div class="c-tags">%s</div>' % tags) if tags else ""), paras))
    body += ('<p class="grid-hint">%s</p>'
             # [IPython command] % ("各カードをクリックすると、特性・ワザなどの詳細が展開します。" if ja else "Click a card to expand abilities and attacks."))

    for key, ja_lbl, en_lbl in CAT_ORDER:
        arr = groups.get(key)
        if not arr:
            continue
        body += ('<div class="cat-sec"><h3><span class="sw" style="background:var(--cat-%s)"></span>%s<span class="cnt">· %d%s</span></h3><div class="card-grid">'
                 # [IPython command] % (key, (ja_lbl if ja else en_lbl), counts[key], ("枚" if ja else "")))
        for it in arr:
            body += card_detail(it["id"], it["c"], it["qty"], ja)
        body += '</div></div>'
    body += '</div>'
    return '<details class="deck-row-d">%s%s</details>' % (summary, body)

# ---- サマリー統計 ----
def render_summary(decks, ja):
    scores = [d["score"] for d in decks]
    rated = [d for d in decks if d.get("winRate") is not None and (d.get("games") or 0) >= 20]
    avg_wr = (sum(d["winRate"] for d in rated) / len(rated)) if rated else None
    archs = {d["archetype"] for d in decks if d.get("archetype") and d["archetype"] != "未取得"}
    na = len(archs)
    if ja:
        items = [("収録チーム", "%d<small> 件</small>" % len(decks)),
                 ("レート帯", ("%d<small> – </small>%d" % (min(scores), max(scores))) if scores else "—"),
                 ("アーキタイプ", "%d<small> 種</small>" % na),
                 ("平均勝率 <small>(20戦+)</small>", ("%.1f<small>%%</small>" % avg_wr) if avg_wr is not None else "—")]
    else:
        items = [("Teams", "%d" % len(decks)),
                 ("Rating range", ("%d<small> – </small>%d" % (min(scores), max(scores))) if scores else "—"),
                 ("Archetypes", "%d" % na),
                 ("Avg win rate <small>(20+)</small>", ("%.1f<small>%%</small>" % avg_wr) if avg_wr is not None else "—")]
    return "".join('<div class="stat"><div class="k">%s</div><div class="v">%s</div></div>' % (k, v) for k, v in items)

# ---- アーキタイプ分布（デッキ行と同じ見た目の集計行・非クリック）----
def render_arch_dist(decks, ja):
    agg = {}
    for d in decks:
        a = d.get("archetype") or "Unknown"
        g = agg.setdefault(a, {"n": 0, "rep": None, "repDeck": None})
        g["n"] += 1
        if g["rep"] is None or d["rank"] < g["rep"]["rank"]:
            g["rep"] = d
        if d.get("cards") and (g["repDeck"] is None or d["rank"] < g["repDeck"]["rank"]):
            g["repDeck"] = d
    rows = sorted(agg.items(), key=lambda kv: (-kv[1]["n"], kv[0]))
    if not rows:
        return '<div class="bg-empty">%s</div>' % ("チームがありません。" if ja else "No teams.")
    bar_max = rows[0][1]["n"] or 1
    total = len(decks)
    out = ""
    for arch, g in rows:
        rep = g["repDeck"] or g["rep"]
        has = bool(g["repDeck"] and g["repDeck"].get("cards"))
        share = round(g["n"] / total * 100)
        sigs = signature_pokemon(g["repDeck"], 3, ja) if has else []
        thumbs = "".join(thumb_html(cid, c, ja) for cid, c in sigs) if sigs else '<div class="thumb thumb-ph">🎴</div>'
        meta_sub = ((("代表" if ja else "Top") + ": " + esc(rep.get("team", ""))) if has
                    else ("デッキ未取得" if ja else "Deck not fetched"))
        out += (
            '<div class="deck-row band-deck-row%s">'
            '<div class="rank"><span class="rank-wrap"><span class="medal a">#%d</span></span></div>'
            '<div class="deck-cell"><div class="thumbs">%s</div>'
            '<div class="deck-meta"><div class="team">%s</div><div class="arch">%s</div></div></div>'
            '<div class="score-cell"><div class="score">%d</div><div class="games">%d%%</div></div>'
            '<div class="wr-cell"><div class="wr-top"><span class="pct">%s</span><span class="n">%s</span></div>'
            '<div class="band-share-bar a"><span style="width:%s%%"></span></div></div></div>'
            # [IPython command] % ("" if has else " no-deck", rep["rank"], thumbs, esc(arch_text(arch, ja)), meta_sub,
               g["n"], share, (round(rep["score"]) if has else "—"),
               (("代表pt" if ja else "top pt") if has else ""), g["n"] / bar_max * 100))
    return out

# ---- 初期表示（最新日・日本語）を完全プリレンダ ----
def prerender(date, ja):
    decks = sorted(DATA[date].get("decks", []), key=lambda d: -d["score"])
    src = DATA[date].get("source", "Daily Top Episodes")
    parts = {
        "summary": render_summary(decks, ja),
        "list": "".join(deck_details(d, ja) for d in decks),
        "count": "%d %s" % (len(decks), ("件" if ja else "decks")),
        "arch": render_arch_dist(decks, ja),
        "footnote": (("出典: %s ・ カード画像は同梱(base64) ・ 外部依存なし" % esc(src)) if ja
                     else ("Source: %s · card images embedded (base64) · no external deps" % esc(src))),
    }
    return parts

INIT_DATE = DATES[-1]
PRE = prerender(INIT_DATE, False)

# ---- HTMLへ埋め込むJSON（全日付分。日付/日英切替を JS で完結させるため全て持つ）----
def js_json(obj):
    return json.dumps(obj, ensure_ascii=False).replace("</", "<\\/")

DATA_JSON = js_json(DATA)
CARDS_JSON = js_json(CARDS)
COMMENTARY_JSON = js_json(COMMENTARY)
DATES_JSON = js_json(DATES)
HAVE_JSON = js_json(sorted(IMG.keys()))

CSS = "/* 上位デッキDB — Kaggle 風デザイン + 実カード画像 */\n:root {\n  color-scheme: light;\n  font-family: Inter, ui-sans-serif, system-ui, -apple-system, BlinkMacSystemFont,\n    \"Segoe UI\", \"Hiragino Kaku Gothic ProN\", \"Noto Sans JP\", sans-serif;\n\n  --bg: #f5f6f8;\n  --surface: #ffffff;\n  --surface-2: #f1f3f5;\n  --border: #e2e5e9;\n  --border-strong: #d3d7dd;\n\n  --text: #1f2430;\n  --text-secondary: #5b6270;\n  --text-muted: #868d99;\n\n  --accent: #20beff;          /* Kaggle シアン */\n  --accent-hover: #0aa6e8;\n  --accent-ink: #0784b5;      /* 白背景上のテキスト用 */\n  --accent-soft: rgba(32, 190, 255, 0.12);\n  --accent-soft-2: rgba(32, 190, 255, 0.20);\n\n  --gold: #f0b429;\n  --silver: #a7adb5;\n  --bronze: #cd7f32;\n\n  --win: #16a34a;\n  --loss: #e05561;\n  --warn: #b7791f;\n\n  --shadow-sm: 0 1px 2px rgba(31, 36, 48, 0.06), 0 1px 3px rgba(31, 36, 48, 0.08);\n  --shadow-md: 0 4px 14px rgba(31, 36, 48, 0.10);\n  --shadow-lg: 0 24px 60px rgba(15, 20, 30, 0.28);\n\n  --radius: 10px;\n  --radius-lg: 14px;\n  --radius-pill: 999px;\n\n  /* カテゴリ色 */\n  --cat-pokemon: #e0813a;\n  --cat-item: #3f8fce;\n  --cat-tool: #7d6cc9;\n  --cat-supporter: #d15b8f;\n  --cat-stadium: #46a06b;\n  --cat-basic_energy: #6b7280;\n  --cat-special_energy: #b08900;\n\n  /* エネルギー色 */\n  --e-grass: #63bb5b; --e-fire: #e2603f; --e-water: #4a9fe0;\n  --e-lightning: #ecc935; --e-psychic: #a463c9; --e-fighting: #c97b3f;\n  --e-dark: #4a5568; --e-metal: #8a95a5; --e-colorless: #c9c9c9;\n  --e-dragon: #b8922f; --e-special: #b08900;\n\n  --card-ratio: 2.5 / 3.5;\n}\n\n:root[data-theme=\"dark\"] {\n  color-scheme: dark;\n  --bg: #14161a;\n  --surface: #1e2127;\n  --surface-2: #262a31;\n  --border: #31353d;\n  --border-strong: #3c4149;\n\n  --text: #e7eaef;\n  --text-secondary: #a3aab6;\n  --text-muted: #767d89;\n\n  --accent: #20beff;\n  --accent-hover: #57cfff;\n  --accent-ink: #57cfff;\n  --accent-soft: rgba(32, 190, 255, 0.16);\n  --accent-soft-2: rgba(32, 190, 255, 0.26);\n\n  --shadow-sm: 0 1px 2px rgba(0, 0, 0, 0.4);\n  --shadow-md: 0 4px 16px rgba(0, 0, 0, 0.4);\n  --shadow-lg: 0 24px 60px rgba(0, 0, 0, 0.6);\n}\n\n* { box-sizing: border-box; }\nhtml, body { margin: 0; padding: 0; }\nbody {\n  background: var(--bg);\n  color: var(--text);\n  font-size: 14px;\n  line-height: 1.55;\n  -webkit-font-smoothing: antialiased;\n}\na { color: var(--accent-ink); text-decoration: none; }\na:hover { text-decoration: underline; }\nh1, h2 { margin: 0; letter-spacing: -0.01em; }\n\n/* ===== トップバー ===== */\n.appbar {\n  position: sticky; top: 0; z-index: 40;\n  background: color-mix(in srgb, var(--surface) 88%, transparent);\n  backdrop-filter: blur(10px);\n  border-bottom: 1px solid var(--border);\n}\n.appbar-inner {\n  max-width: 1200px; margin: 0 auto; padding: 0 20px;\n  height: 58px; display: flex; align-items: center; justify-content: space-between;\n}\n.logo { display: flex; align-items: center; gap: 11px; color: var(--text); }\n.logo:hover { text-decoration: none; }\n.logo-mark {\n  width: 30px; height: 30px; border-radius: 8px; flex: none;\n  background: linear-gradient(135deg, var(--accent), #1197d6);\n  box-shadow: 0 2px 8px rgba(32, 190, 255, 0.4);\n  position: relative;\n}\n.logo-mark::after {\n  content: \"\"; position: absolute; inset: 7px;\n  border-radius: 50%; background: #fff;\n  clip-path: polygon(0 0, 100% 0, 100% 42%, 0 42%);\n  box-shadow: 0 0 0 2px rgba(255,255,255,0.9);\n}\n.logo-text { display: flex; flex-direction: column; line-height: 1.15; }\n.logo-text strong { font-size: 15px; font-weight: 750; }\n.logo-text span { font-size: 11px; color: var(--text-muted); }\n.appbar-nav { display: flex; align-items: center; gap: 14px; }\n.nav-link { font-size: 13px; font-weight: 600; color: var(--text-secondary); }\n.nav-link:hover { color: var(--accent-ink); text-decoration: none; }\n.icon-btn {\n  appearance: none; border: 1px solid var(--border); background: var(--surface);\n  color: var(--text); width: 36px; height: 36px; border-radius: 9px;\n  font-size: 15px; cursor: pointer; transition: border-color .15s, background .15s;\n}\n.icon-btn:hover { border-color: var(--accent); background: var(--surface-2); }\n.lang-btn {\n  appearance: none; border: 1px solid var(--border); background: var(--surface);\n  color: var(--text); height: 36px; padding: 0 12px; border-radius: 9px;\n  font-size: 12.5px; font-weight: 700; cursor: pointer; transition: border-color .15s, background .15s;\n}\n.lang-btn:hover { border-color: var(--accent); background: var(--surface-2); }\n\n/* ===== コンテナ ===== */\n.container { max-width: 1200px; margin: 0 auto; padding: 26px 20px 70px; }\n\n/* ===== ヒーロー ===== */\n.hero { margin-bottom: 22px; }\n.pill {\n  display: inline-block; font-size: 11px; font-weight: 700; letter-spacing: 0.06em;\n  text-transform: uppercase; color: var(--accent-ink);\n  background: var(--accent-soft); padding: 4px 11px; border-radius: var(--radius-pill);\n}\n.hero h1 { font-size: 30px; font-weight: 800; margin: 12px 0 6px; }\n.hero-sub { color: var(--text-secondary); font-size: 14.5px; max-width: 640px; margin: 0 0 20px; }\n\n.summary { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr)); gap: 14px; }\n.stat {\n  background: var(--surface); border: 1px solid var(--border);\n  border-radius: var(--radius); padding: 15px 18px; box-shadow: var(--shadow-sm);\n}\n.stat .k { color: var(--text-muted); font-size: 11.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; }\n.stat .v { font-size: 26px; font-weight: 800; margin-top: 4px; letter-spacing: -0.02em; }\n.stat .v small { font-size: 14px; font-weight: 600; color: var(--text-secondary); }\n\n/* ===== コントロール ===== */\n.controls {\n  display: flex; align-items: center; gap: 12px; flex-wrap: wrap;\n  background: var(--surface); border: 1px solid var(--border);\n  border-radius: var(--radius); padding: 12px 14px; box-shadow: var(--shadow-sm);\n  margin-bottom: 18px;\n}\n.search-box { position: relative; flex: 1; min-width: 240px; }\n.search-ic { position: absolute; left: 12px; top: 50%; transform: translateY(-50%); font-size: 13px; opacity: .6; }\n.search-box input {\n  width: 100%; border: 1px solid var(--border-strong); background: var(--surface-2);\n  color: var(--text); border-radius: 9px; padding: 10px 12px 10px 34px; font: inherit; font-size: 13.5px;\n}\n.select-wrap { display: flex; flex-direction: column; gap: 3px; }\n.select-wrap > span { font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.04em; color: var(--text-muted); }\n.select-wrap select {\n  border: 1px solid var(--border-strong); background: var(--surface-2); color: var(--text);\n  border-radius: 8px; padding: 8px 10px; font: inherit; font-size: 13px; min-width: 170px; cursor: pointer;\n}\ninput:focus, select:focus { outline: none; border-color: var(--accent); box-shadow: 0 0 0 3px var(--accent-soft); }\n.result-count { color: var(--text-muted); font-size: 12.5px; margin-left: auto; align-self: flex-end; white-space: nowrap; }\n\n/* ===== タブ ===== */\n.tabs { display: flex; gap: 8px; margin-bottom: 14px; }\n.tab {\n  appearance: none; cursor: pointer; font: inherit; font-size: 13.5px; font-weight: 700;\n  color: var(--text-secondary); background: var(--surface); border: 1px solid var(--border);\n  border-radius: var(--radius-pill); padding: 9px 18px; transition: all .14s;\n}\n.tab:hover { border-color: var(--accent); color: var(--accent-ink); }\n.tab.active { background: var(--accent); border-color: var(--accent); color: #04222f; box-shadow: 0 2px 10px rgba(32,190,255,.35); }\n\n/* ===== リーダーボード ===== */\n.lb-card { background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg); box-shadow: var(--shadow-sm); overflow: hidden; }\n\n/* 自分のデッキ: タグ */\n.rank .tagdot { width: 30px; height: 30px; border-radius: 9px; display: grid; place-items: center; font-size: 13px; font-weight: 800; color: #fff; }\n.tagdot.sub { background: var(--accent); color: #04222f; }\n.tagdot.bld { background: #7d6cc9; }\n.tagdot.base { background: #9aa0ac; }\n.row-tag { font-size: 9.5px; font-weight: 800; letter-spacing: .03em; padding: 2px 7px; border-radius: var(--radius-pill); margin-left: 8px; color: #fff; vertical-align: 1.5px; }\n.row-tag.sub { background: var(--accent); color: #04222f; }\n.row-tag.bld { background: #7d6cc9; }\n.row-tag.base { background: #9aa0ac; }\n.lb-colhead, .deck-row {\n  display: grid;\n  grid-template-columns: 54px 1fr 96px 132px;\n  align-items: center; gap: 14px;\n}\n.lb-colhead {\n  padding: 11px 20px; border-bottom: 1px solid var(--border);\n  font-size: 11px; font-weight: 700; text-transform: uppercase; letter-spacing: 0.05em; color: var(--text-muted);\n  background: var(--surface-2);\n}\n.lb-colhead .c-rank { text-align: center; }\n.lb-colhead .c-score { text-align: right; }\n\n.leaderboard { max-height: 640px; overflow-y: auto; }\n.deck-row {\n  padding: 12px 20px; border-bottom: 1px solid var(--border); cursor: pointer;\n  transition: background .13s;\n}\n.deck-row:last-child { border-bottom: none; }\n.deck-row:hover { background: var(--accent-soft); }\n.deck-row .rank { display: flex; align-items: center; justify-content: center; }\n.rank .num { font-size: 15px; font-weight: 800; color: var(--text-secondary); font-variant-numeric: tabular-nums; }\n.rank .medal {\n  width: 30px; height: 30px; border-radius: 50%; display: grid; place-items: center;\n  font-size: 13px; font-weight: 800; color: #fff;\n}\n.rank .medal.g { background: linear-gradient(145deg, #f6c944, var(--gold)); }\n.rank .medal.s { background: linear-gradient(145deg, #c2c7cd, var(--silver)); }\n.rank .medal.b { background: linear-gradient(145deg, #e0965a, var(--bronze)); }\n\n.deck-cell { display: flex; align-items: center; gap: 13px; min-width: 0; }\n.thumbs { display: flex; flex: none; }\n.thumbs .thumb {\n  width: 34px; aspect-ratio: var(--card-ratio); border-radius: 4px; overflow: hidden;\n  border: 1.5px solid var(--surface); box-shadow: 0 1px 4px rgba(0,0,0,.28);\n  margin-left: -12px; background: var(--surface-2);\n}\n.thumbs .thumb:first-child { margin-left: 0; }\n.thumbs .thumb img { width: 100%; height: 100%; object-fit: cover; object-position: top; display: block; }\n.deck-meta { min-width: 0; }\n.deck-meta .team { font-weight: 700; font-size: 14px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }\n.deck-meta .arch { color: var(--text-secondary); font-size: 12px; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }\n\n.score-cell { text-align: right; }\n.score-cell .score { font-size: 18px; font-weight: 800; letter-spacing: -0.02em; font-variant-numeric: tabular-nums; }\n.score-cell .games { font-size: 11px; color: var(--text-muted); }\n\n.wr-cell { display: flex; flex-direction: column; gap: 4px; }\n.wr-cell .wr-top { display: flex; justify-content: space-between; font-size: 12px; }\n.wr-cell .wr-top .pct { font-weight: 800; }\n.wr-cell .wr-top .n { color: var(--text-muted); }\n.mini-bar { height: 6px; border-radius: 3px; background: var(--surface-2); overflow: hidden; }\n.mini-bar span { display: block; height: 100%; background: var(--win); border-radius: 3px; }\n.mini-bar.low span { background: var(--warn); }\n\n/* ===== アーキタイプ分布 ===== */\n.arch-card {\n  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);\n  box-shadow: var(--shadow-sm); padding: 18px 20px 20px; margin-top: 22px;\n}\n.arch-card h2 { font-size: 16px; font-weight: 750; margin-bottom: 14px; }\n.arow { padding: 7px 0; cursor: pointer; }\n.arow:hover .albl { color: var(--accent-ink); }\n.arow .atop { display: flex; justify-content: space-between; font-size: 13px; margin-bottom: 5px; }\n.arow .albl { color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; padding-right: 10px; }\n.arow.on .albl { color: var(--accent-ink); font-weight: 700; }\n.arow .an { color: var(--text-muted); font-variant-numeric: tabular-nums; flex: none; }\n.arow .abar { height: 7px; border-radius: 4px; background: var(--surface-2); overflow: hidden; }\n.arow .abar span { display: block; height: 100%; background: linear-gradient(90deg, var(--accent), #1197d6); border-radius: 4px; }\n.arow.on .abar span { background: linear-gradient(90deg, #f6c944, var(--gold)); }\n\n/* ===== ランク変動インジケータ（日次） ===== */\n.rank .rank-wrap { display: flex; flex-direction: column; align-items: center; line-height: 1.05; }\n.rank-delta { font-size: 10px; font-weight: 800; margin-top: 2px; letter-spacing: .02em; }\n.rank-delta.up { color: var(--win); }\n.rank-delta.down { color: var(--loss); }\n.rank-delta.same { color: var(--text-muted); }\n.rank-delta.new { color: #fff; background: #ff5a5f; border-radius: 5px; padding: 0 4px; }\n\n/* ===== 金銀銅バンド分布 ===== */\n.band-card {\n  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);\n  box-shadow: var(--shadow-sm); padding: 18px 20px 20px; margin-top: 22px;\n}\n.band-head { display: flex; align-items: baseline; justify-content: space-between; gap: 12px; flex-wrap: wrap; }\n.band-card h2 { font-size: 16px; font-weight: 750; }\n.band-cov { font-size: 11.5px; font-weight: 700; }\n.band-cov.full { color: var(--win); }\n.band-cov.partial { color: var(--warn); }\n.band-note {\n  font-size: 12px; line-height: 1.7; color: var(--text-secondary);\n  background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px;\n  padding: 9px 12px; margin: 12px 0 4px;\n}\n.band-note.warn { border-color: #e8b339; }\n.band-legend { display: flex; gap: 14px; flex-wrap: wrap; margin: 12px 0 6px; }\n.band-legend .lg { display: inline-flex; align-items: center; gap: 6px; font-size: 12px; color: var(--text-secondary); }\n.band-legend .sw { width: 13px; height: 13px; border-radius: 4px; flex: none; }\n.sw.g { background: linear-gradient(145deg, #f6c944, var(--gold)); }\n.sw.s { background: linear-gradient(145deg, #c2c7cd, var(--silver)); }\n.sw.b { background: linear-gradient(145deg, #e0965a, var(--bronze)); }\n.band-group { margin-top: 16px; }\n.band-group .bg-head { display: flex; align-items: center; gap: 8px; margin-bottom: 9px; }\n.band-group .bg-badge { font-size: 11px; font-weight: 800; color: #fff; border-radius: var(--radius-pill); padding: 3px 12px; }\n.bg-badge.g { background: linear-gradient(145deg, #f6c944, var(--gold)); color: #4a3708; }\n.bg-badge.s { background: linear-gradient(145deg, #c2c7cd, var(--silver)); color: #33383e; }\n.bg-badge.b { background: linear-gradient(145deg, #e0965a, var(--bronze)); }\n.band-group .bg-meta { font-size: 11.5px; color: var(--text-muted); font-variant-numeric: tabular-nums; }\n.band-group .bg-empty { font-size: 12px; color: var(--text-muted); padding: 4px 0 2px; }\n.brow { padding: 5px 0; cursor: pointer; }\n.brow:hover .blbl { color: var(--accent-ink); }\n.brow .btop { display: flex; justify-content: space-between; font-size: 12.5px; margin-bottom: 4px; gap: 10px; }\n.brow .blbl { color: var(--text-secondary); white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }\n.brow .bn { color: var(--text-muted); flex: none; font-variant-numeric: tabular-nums; }\n.brow .bbar { height: 8px; border-radius: 4px; background: var(--surface-2); overflow: hidden; }\n.brow .bbar span { display: block; height: 100%; border-radius: 4px; }\n.brow.g .bbar span { background: linear-gradient(90deg, #f6c944, var(--gold)); }\n.brow.s .bbar span { background: linear-gradient(90deg, #c2c7cd, var(--silver)); }\n.brow.b .bbar span { background: linear-gradient(90deg, #e0965a, var(--bronze)); }\n\n/* リーダーボード行と同じ見た目のアーキタイプ集計行（バンド分布・アーキタイプ分布で共用） */\n.band-deck-row {\n  /* .deck-row の grid（54px 1fr 96px 132px）を継承。カード内は角丸・境界を付与 */\n  padding: 11px 12px; border: 1px solid var(--border); border-radius: var(--radius);\n  background: var(--surface); margin-top: 8px;\n}\n.band-deck-row:last-child { border-bottom: 1px solid var(--border); }\n.band-deck-row:hover { background: var(--accent-soft); border-color: var(--accent); }\n.band-deck-row.no-deck { cursor: default; }\n.band-deck-row.no-deck:hover { background: var(--surface); border-color: var(--border); }\n.band-deck-row .rank .medal {\n  width: auto; min-width: 30px; height: 24px; border-radius: 7px; padding: 0 7px;\n  font-size: 11px; font-variant-numeric: tabular-nums;\n}\n.band-deck-row .rank .medal.a { background: linear-gradient(145deg, var(--accent), #1197d6); color: #04222f; }\n.band-deck-row .thumb-ph {\n  display: grid; place-items: center; font-size: 15px; color: var(--text-muted);\n}\n.band-share-bar { height: 8px; border-radius: 4px; background: var(--surface-2); overflow: hidden; margin-top: 4px; }\n.band-share-bar span { display: block; height: 100%; border-radius: 4px; }\n.band-share-bar.g span { background: linear-gradient(90deg, #f6c944, var(--gold)); }\n.band-share-bar.s span { background: linear-gradient(90deg, #c2c7cd, var(--silver)); }\n.band-share-bar.b span { background: linear-gradient(90deg, #e0965a, var(--bronze)); }\n.band-share-bar.a span { background: linear-gradient(90deg, var(--accent), #1197d6); }\n\n.footnote { color: var(--text-muted); font-size: 12px; text-align: center; margin-top: 26px; line-height: 1.7; }\n.lowsample { color: var(--warn); font-weight: 700; }\n.ids { display: flex; gap: 8px; flex-wrap: wrap; margin-top: 14px; }\n.id-chip { font-size: 11px; color: var(--text-secondary); background: var(--surface-2); border: 1px solid var(--border); border-radius: 7px; padding: 3px 9px; font-variant-numeric: tabular-nums; }\n.id-chip.sub { background: var(--accent-soft); border-color: var(--accent); color: var(--accent-ink); font-weight: 700; }\n.metric-note { font-size: 11.5px; color: var(--text-muted); line-height: 1.6; margin: 12px 0 0; }\n.metric-note code { background: var(--surface-2); border: 1px solid var(--border); border-radius: 4px; padding: 0 4px; font-size: 11px; }\n\n/* デッキ解説 */\n.commentary {\n  background: var(--surface-2); border: 1px solid var(--border);\n  border-radius: 12px; padding: 16px 18px; margin-top: 18px;\n}\n.commentary .c-head { display: flex; align-items: center; gap: 8px; }\n.commentary .c-ic { font-size: 15px; }\n.commentary h3 { font-size: 15px; font-weight: 750; margin: 0; }\n.commentary .c-tags { display: flex; flex-wrap: wrap; gap: 6px; margin: 10px 0 4px; }\n.commentary .c-tag { font-size: 11px; font-weight: 600; color: var(--accent-ink); background: var(--accent-soft); border-radius: var(--radius-pill); padding: 3px 10px; }\n.commentary p { margin: 9px 0 0; font-size: 13px; color: var(--text-secondary); line-height: 1.7; }\n.grid-hint { font-size: 12px; color: var(--text-muted); margin: 18px 0 0; }\n\n/* エネルギーピップ */\n.pips { display: inline-flex; gap: 2px; vertical-align: middle; }\n.pip { width: 13px; height: 13px; border-radius: 50%; display: inline-block; border: 1px solid rgba(0,0,0,.18); box-shadow: inset 0 0 0 1px rgba(255,255,255,.25); }\n.pip.sm { width: 11px; height: 11px; margin-right: 3px; vertical-align: -1px; }\n.cat-sec { margin-top: 20px; }\n.cat-sec h3 { display: flex; align-items: center; gap: 8px; font-size: 13.5px; font-weight: 750; margin: 0 0 12px; }\n.cat-sec h3 .sw { width: 11px; height: 11px; border-radius: 3px; }\n.cat-sec h3 .cnt { color: var(--text-muted); font-weight: 600; }\n.card-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: 12px; }\n.gcard { position: relative; }\n.gcard .frame {\n  position: relative; aspect-ratio: var(--card-ratio); border-radius: 8px; overflow: hidden;\n  background: var(--surface-2); border: 1px solid var(--border);\n  box-shadow: var(--shadow-sm); transition: transform .14s, box-shadow .14s;\n  display: grid; place-items: center;\n}\n.gcard:hover .frame { transform: translateY(-3px) scale(1.03); box-shadow: var(--shadow-md); z-index: 3; }\n.gcard .frame .cimg { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block; }\n.gcard .frame .ftext { padding: 8px; font-size: 10.5px; font-weight: 650; text-align: center; color: var(--text-secondary); line-height: 1.3; }\n.gcard .qty {\n  position: absolute; top: 5px; right: 5px; min-width: 22px; height: 22px; padding: 0 5px;\n  border-radius: 6px; background: rgba(15, 20, 30, 0.85); color: #fff; font-size: 12px; font-weight: 800;\n  display: grid; place-items: center; box-shadow: 0 1px 4px rgba(0,0,0,.4);\n}\n.gcard .cbadges { position: absolute; left: 5px; bottom: 5px; display: flex; gap: 3px; }\n.gcard .cbadges .b { font-size: 8.5px; font-weight: 800; letter-spacing: .03em; padding: 2px 5px; border-radius: 5px; color: #fff; text-transform: uppercase; }\n.b.ex { background: #b3462f; } .b.mega { background: linear-gradient(90deg,#a8324f,#d98b2b); } .b.tera { background: #7d6cc9; } .b.ace { background: #b08900; }\n.gcard .cname { font-size: 10.5px; color: var(--text-secondary); margin-top: 5px; line-height: 1.25; text-align: center; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }\n.cbig-wrap {\n  position: relative; width: 100%; aspect-ratio: var(--card-ratio); border-radius: 12px; overflow: hidden;\n  display: grid; place-items: center; background: var(--surface-2); border: 1px solid var(--border); box-shadow: var(--shadow-md);\n}\n.cbig-wrap .cbig { position: absolute; inset: 0; width: 100%; height: 100%; object-fit: cover; display: block; }\n.cbig-wrap .cbig-fb { padding: 14px; text-align: center; font-weight: 650; color: var(--text-secondary); }\n.chip { font-size: 11.5px; font-weight: 650; color: var(--text-secondary); background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-pill); padding: 3px 10px; display: inline-flex; align-items: center; gap: 5px; }\n.chip.type .pip { width: 12px; height: 12px; }\n.cstats { display: flex; flex-wrap: wrap; gap: 10px; margin-top: 14px; }\n.cstats .cs { background: var(--surface-2); border: 1px solid var(--border); border-radius: 9px; padding: 7px 12px; min-width: 66px; }\n.cstats .cs .k { display: block; font-size: 10.5px; font-weight: 700; text-transform: uppercase; letter-spacing: .03em; color: var(--text-muted); }\n.cstats .cs .v { font-size: 15px; font-weight: 800; display: flex; align-items: center; }\n.cx-list { margin-top: 16px; display: flex; flex-direction: column; gap: 10px; }\n.cx { border: 1px solid var(--border); border-radius: 10px; padding: 11px 13px; background: var(--surface); }\n.cx.ability { border-left: 3px solid var(--cat-supporter); background: color-mix(in srgb, var(--cat-supporter) 6%, var(--surface)); }\n.cx.attack { border-left: 3px solid var(--accent); }\n.cx.effect { border-left: 3px solid var(--cat-item); }\n.cx-h { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }\n.cx-h strong { font-size: 14px; font-weight: 750; }\n.cx-h .dmg { margin-left: auto; font-size: 18px; font-weight: 800; }\n.tag2 { font-size: 10px; font-weight: 800; letter-spacing: .04em; color: #fff; background: var(--cat-supporter); border-radius: 5px; padding: 2px 7px; }\n.cx.effect .tag2 { background: var(--cat-item); }\n.cx p { margin: 7px 0 0; font-size: 12.5px; color: var(--text-secondary); line-height: 1.65; white-space: pre-line; }\n.cx-none { color: var(--text-muted); font-size: 13px; }\n\n@media (max-width: 600px) {}\n\n::-webkit-scrollbar { width: 11px; height: 11px; }\n::-webkit-scrollbar-thumb { background: var(--border-strong); border-radius: 6px; border: 3px solid transparent; background-clip: content-box; }\n::-webkit-scrollbar-thumb:hover { background: var(--text-muted); background-clip: content-box; }\n\n@media (max-width: 720px) {\n  .lb-colhead { display: none; }\n  .deck-row { grid-template-columns: 40px 1fr auto; grid-template-areas: \"rank deck score\" \"rank deck wr\"; row-gap: 6px; }\n  .deck-row .rank { grid-area: rank; }\n  .deck-cell { grid-area: deck; }\n  .score-cell { grid-area: score; }\n  .wr-cell { grid-area: wr; min-width: 120px; }\n  .hero h1 { font-size: 24px; }}\n\n/* ===== スマホ最適化 ===== */\n@media (max-width: 600px) {\n  .container { padding: 16px 13px 56px; }\n  .appbar-inner { padding: 0 13px; gap: 10px; }\n  .appbar-nav { gap: 9px; }\n  .nav-link { font-size: 12px; }\n  .lang-btn { padding: 0 10px; font-size: 12px; }\n\n  .hero h1 { font-size: 22px; }\n  .hero-sub { font-size: 13px; }\n  .summary { grid-template-columns: repeat(2, 1fr); gap: 10px; }\n  .stat { padding: 12px 14px; }\n  .stat .v { font-size: 21px; }\n\n  /* コントロール：検索を全幅、絞り込み/並び替えは横並び */\n  .controls { padding: 11px; gap: 10px; }\n  .search-box { min-width: 100%; }\n  .select-wrap { flex: 1; }\n  .select-wrap select { min-width: 0; width: 100%; }\n  .result-count { margin-left: 0; }\n  .tabs .tab { flex: 1; padding: 9px 8px; font-size: 12.5px; }\n  .commentary { padding: 14px; }\n  .card-grid { grid-template-columns: repeat(auto-fill, minmax(82px, 1fr)); gap: 9px; }}\n\n@media (max-width: 400px) {\n  .logo-text span { display: none; }          /* サブタイトルを隠して幅を確保 */\n  .card-grid { grid-template-columns: repeat(3, 1fr); }}\n\n/* ===== 指標の説明（ⓘ + ポップオーバー） ===== */\n.info-ic {\n  display: inline-flex; align-items: center; justify-content: center;\n  width: 16px; height: 16px; margin-left: 4px; padding: 0;\n  border: none; background: none; color: var(--text-muted);\n  font-size: 13px; line-height: 1; cursor: pointer; vertical-align: -2px;\n  border-radius: 50%;\n}\n.info-ic:hover, .info-ic:focus-visible { color: var(--accent-ink); outline: none; }\n.deck-row .games .info-ic { width: 14px; height: 14px; font-size: 12px; margin-left: 3px; }\n\n/* NEWバッジと作成日時 */\n.row-tag.new {\n  background: #ff5a5f; color: #fff; border-color: #ff5a5f;\n  font-weight: 800; letter-spacing: 0.05em;\n}\n.deck-meta .created { font-size: 10.5px; color: var(--text-muted); margin-top: 1px; }\n\n/* ===== ⚔️ ローカル対戦タブ ===== */\n.battle-card {\n  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);\n  box-shadow: var(--shadow-sm); padding: 20px 22px 22px;\n}\n.battle-card h2 { font-size: 17px; font-weight: 800; margin-bottom: 6px; }\n.battle-sub { font-size: 13px; color: var(--text-secondary); margin-bottom: 16px; }\n.battle-form { display: flex; align-items: flex-end; gap: 12px; flex-wrap: wrap; }\n.battle-form .select-wrap { min-width: 240px; }\n.battle-form select { width: 100%; }\n.battle-vs { font-weight: 800; color: var(--text-muted); padding-bottom: 9px; }\n.battle-btn {\n  appearance: none; border: 1px solid var(--accent); background: var(--accent); color: #04222f;\n  border-radius: 8px; padding: 9px 18px; font-size: 13.5px; font-weight: 800; cursor: pointer;\n  transition: background .12s ease;\n}\n.battle-btn:hover { background: var(--accent-hover); border-color: var(--accent-hover); }\n.battle-btn:disabled { opacity: .55; cursor: default; }\n.battle-status .b-note {\n  display: flex; align-items: center; gap: 10px; margin-top: 14px;\n  font-size: 13px; color: var(--text-secondary);\n}\n.battle-status .b-warn, .battle-result .b-hint {\n  margin-top: 14px; font-size: 12.5px; line-height: 1.8; color: var(--text-secondary);\n  background: var(--surface-2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px;\n}\n.battle-status .b-warn { border-color: #e8b339; }\n.spinner {\n  width: 16px; height: 16px; flex: none; border-radius: 50%;\n  border: 2px solid var(--accent-soft-2); border-top-color: var(--accent);\n  animation: bspin .8s linear infinite;\n}\n@keyframes bspin { to { transform: rotate(360deg); } }\n.b-result { margin-top: 16px; border-top: 1px solid var(--border); padding-top: 16px; }\n.b-result .b-line { font-size: 16px; }\n.b-result .b-line.sub { font-size: 12.5px; color: var(--text-muted); margin-top: 4px; }\n.b-result .b-id { font-size: 12px; color: var(--text-muted); }\n.b-actions { display: flex; align-items: center; gap: 14px; margin-top: 12px; flex-wrap: wrap; }\n.b-actions .battle-btn.watch { text-decoration: none; display: inline-block; }\n.b-actions .b-json { font-size: 12.5px; }\n@media (max-width: 600px) {\n  .battle-form { align-items: stretch; flex-direction: column; }\n  .battle-form .select-wrap { min-width: 0; }\n  .battle-vs { display: none; }}\n\n/* ===== 📈 統計タブ ===== */\n.stats-card {\n  background: var(--surface); border: 1px solid var(--border); border-radius: var(--radius-lg);\n  box-shadow: var(--shadow-sm); padding: 18px 20px 20px; margin-bottom: 18px;\n}\n.stats-card h2 { font-size: 16px; font-weight: 750; }\n.stats-card .sec-head { margin-bottom: 12px; }\n.stats-card.collapsed { padding-bottom: 14px; }\n.stats-card.collapsed .sec-head { margin-bottom: 0; }\n.stats-toolbar { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; margin-bottom: 12px; }\n.stat-tgl {\n  appearance: none; cursor: pointer; font: inherit; font-size: 12px; font-weight: 700;\n  color: var(--text-secondary); background: var(--surface-2); border: 1px solid var(--border);\n  border-radius: var(--radius-pill); padding: 5px 12px; transition: all .12s;\n}\n.stat-tgl:hover { border-color: var(--accent); color: var(--accent-ink); }\n.stat-tgl.on { background: var(--accent); border-color: var(--accent); color: #04222f; }\n/* 「全体」選択時の非収録帯についての注記（トグル行の下に全幅で表示） */\n.stat-note { flex-basis: 100%; font-size: 11.5px; line-height: 1.6; color: var(--warn); margin-top: 2px; }\n.stat-chart { overflow-x: auto; }\n.stat-chart svg { display: block; }\n.stat-chart .grid { stroke: var(--border); stroke-width: 1; }\n.stat-chart .ax { fill: var(--text-muted); font-size: 9.5px; }\n/* クリック可能なセグメントのみ pointer（未取得/その他/代表デッキ無しは通常カーソル） */\n.stat-chart rect[data-click] { cursor: pointer; }\n.stat-chart rect[data-click]:hover { stroke: var(--text); stroke-width: 1.5; }\n.stat-legend { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; }\n.lg-chip, .lg-static {\n  display: inline-flex; align-items: center; gap: 6px; font: inherit; font-size: 11.5px; font-weight: 600;\n  color: var(--text-secondary); background: var(--surface-2); border: 1px solid var(--border);\n  border-radius: var(--radius-pill); padding: 3px 10px;\n}\n.lg-chip { cursor: pointer; transition: all .12s; }\n.lg-chip:hover { border-color: var(--accent); color: var(--accent-ink); }\n.lg-chip.on { border-color: var(--accent); background: var(--accent-soft); color: var(--accent-ink); }\n.lg-chip i, .lg-static i, .team-chip i { width: 10px; height: 10px; border-radius: 3px; flex: none; display: inline-block; }\n.team-q {\n  border: 1px solid var(--border-strong); background: var(--surface-2); color: var(--text);\n  border-radius: 8px; padding: 7px 10px; font: inherit; font-size: 12.5px; min-width: 260px;\n}\n.team-q.miss { border-color: var(--loss); box-shadow: 0 0 0 3px rgba(224, 85, 97, .18); }\n.team-chip {\n  display: inline-flex; align-items: center; gap: 6px; font-size: 12px; font-weight: 700;\n  background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-pill); padding: 4px 10px;\n}\n.team-chip .pick-x { border: none; background: none; cursor: pointer; color: var(--text-muted); font-size: 11px; padding: 0 2px; }\n.team-chip .pick-x:hover { color: var(--loss); }\n.stat-empty { color: var(--text-muted); font-size: 13px; }\n\n/* 📅 日別の人気デッキ（日付1行 × 上位5アーキのカードチップ・横スクロール可） */\n.daily-row { display: flex; align-items: stretch; gap: 10px; padding: 8px 0; border-bottom: 1px solid var(--border); }\n.daily-row:last-child { border-bottom: none; }\n.daily-date {\n  flex: none; width: 50px; padding-top: 12px;\n  font-size: 12px; font-weight: 800; color: var(--text-secondary); font-variant-numeric: tabular-nums;\n}\n.daily-chips { display: flex; gap: 8px; overflow-x: auto; flex: 1; min-width: 0; padding: 2px 0; }\n.daily-chip {\n  flex: none; display: flex; align-items: center; gap: 8px; width: 185px;\n  border: 1px solid var(--border); border-radius: var(--radius); background: var(--surface);\n  padding: 7px 9px; cursor: pointer; transition: background .12s, border-color .12s;\n}\n.daily-chip:hover { background: var(--accent-soft); border-color: var(--accent); }\n.daily-chip:focus-visible { outline: 2px solid var(--accent); outline-offset: 1px; }\n.daily-chip.no-deck { cursor: default; }\n.daily-chip.no-deck:hover { background: var(--surface); border-color: var(--border); }\n.dc-rank {\n  flex: none; width: 18px; height: 18px; border-radius: 50%; display: grid; place-items: center;\n  font-size: 10px; font-weight: 800; background: var(--surface-2); color: var(--text-secondary); border: 1px solid var(--border);\n}\n.dc-rank.g { background: linear-gradient(145deg, #f6c944, var(--gold)); color: #4a3708; border: none; }\n.dc-rank.s { background: linear-gradient(145deg, #c2c7cd, var(--silver)); color: #33383e; border: none; }\n.dc-rank.b { background: linear-gradient(145deg, #e0965a, var(--bronze)); color: #fff; border: none; }\n.dc-thumbs { display: flex; flex: none; }\n.dc-thumbs .thumb {\n  width: 26px; aspect-ratio: var(--card-ratio); border-radius: 3px; overflow: hidden;\n  border: 1.5px solid var(--surface); box-shadow: 0 1px 3px rgba(0,0,0,.25);\n  margin-left: -9px; background: var(--surface-2);\n}\n.dc-thumbs .thumb:first-child { margin-left: 0; }\n.dc-thumbs .thumb img { width: 100%; height: 100%; object-fit: cover; object-position: top; display: block; }\n.dc-thumbs .thumb-ph { display: grid; place-items: center; font-size: 12px; color: var(--text-muted); }\n.dc-meta { min-width: 0; }\n.dc-name { font-size: 11.5px; font-weight: 700; white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }\n.dc-n { font-size: 10.5px; color: var(--text-muted); font-variant-numeric: tabular-nums; }\n.daily-empty { display: flex; align-items: center; font-size: 12px; color: var(--text-muted); padding: 0 4px; white-space: nowrap; }\n\n@media (max-width: 600px) {\n  .stats-card { padding: 14px; }\n  .team-q { min-width: 0; width: 100%; }\n  .daily-date { width: 42px; font-size: 11px; }\n  .daily-chip { width: 165px; }}\n\n/* 🔗 デッキ相関マップ（階層オントロジー・素のSVG） */\n/* 有利度ティアの色（色相で判別。ダークテーマは彩度/明度を上げて視認性確保） */\n:root {\n  --mu-even: #98a1ad;    /* ほぼ五分（灰） */\n  --mu-slight: #1da75c;  /* 微有利（緑） */\n  --mu-fav: #ef8b2e;     /* 有利（オレンジ） */\n  --mu-dom: #e0455e;     /* 圧倒（赤） */\n}\n[data-theme=\"dark\"] {\n  --mu-even: #8b95a3;\n  --mu-slight: #3ecd7f;\n  --mu-fav: #ffa04d;\n  --mu-dom: #ff6b7a;\n}\n.graph-intro { font-size: 12px; line-height: 1.7; color: var(--text-secondary); margin-bottom: 10px; }\n.graph-chart { text-align: center; }\n.graph-chart svg { display: inline-block; max-width: 100%; height: auto; }\n/* エッジ（勝ち越し側→負け越し側の矢印。色は --mu-* をインラインstyleで参照） */\n.graph-chart .g-edge { transition: opacity .12s; }\n.graph-chart .g-edge:hover { opacity: 1 !important; }\n.graph-chart .g-edge-hit { fill: none; stroke: transparent; cursor: pointer; }\n/* 実ラダー由来の自軍「弱点エッジ」= 太い実線＋警告色（--warn）。負けリプレイ分析で確定した構造弱点を強調 */\n.graph-chart .g-edge-weak { opacity: 1; }\n.graph-chart .g-edge-weak path:not(.g-edge-hit) { filter: drop-shadow(0 0 1.5px var(--warn)); }\n/* ノード（クリック可能。看板画像は clipPath で円形クリップ） */\n.graph-chart .g-node { cursor: pointer; }\n.graph-chart .g-node .g-node-ring { fill: var(--surface); stroke: var(--border-strong); stroke-width: 2; transition: stroke .12s; }\n.graph-chart .g-node:hover .g-node-ring { stroke: var(--accent); }\n.graph-chart .g-node.g-self .g-node-ring { stroke: var(--accent); stroke-width: 3.5; }\n.graph-chart .g-node-label { fill: var(--text); font-size: 11px; font-weight: 750; }\n.graph-chart .g-node-sub { fill: var(--text-muted); font-size: 9.5px; font-weight: 600; }\n.graph-chart .g-node-badge { font-size: 12px; }\n/* 到達帯バッジの順位数値（🥇#1 の #1 部分） */\n.graph-chart .g-node-rank { font-size: 9px; font-weight: 800; fill: var(--text); }\n/* 生息帯グループの背景ラベル */\n.graph-chart .g-band-label { fill: var(--text-secondary); font-size: 10px; font-weight: 800; }\n.graph-legend { flex-direction: column; align-items: flex-start; gap: 8px; }\n.graph-legend .lg-row { display: flex; flex-wrap: wrap; gap: 6px 14px; align-items: center; }\n.graph-legend .lg-static { border: none; background: none; padding: 0; }\n.graph-legend .lg-line { display: inline-block; width: 26px; height: 0; vertical-align: middle; }\n/* カテゴリ小見出し（有利度/出所/ノード表示（帯）/矢印の始点/矢印の終点/自軍視点）。幅を揃えて縦に整列、狭幅では折返し */\n.graph-legend .lg-cap { font-size: 11px; color: var(--text-muted); font-weight: 700; flex: none; min-width: 96px; }\n@media (max-width: 600px) {\n  .graph-legend .lg-cap { min-width: 0; flex-basis: 100%; }}\n/* クリックで表示切替できる凡例チップ（OFF中は減光） */\n.graph-legend .gl-tgl {\n  display: inline-flex; align-items: center; gap: 6px; appearance: none; cursor: pointer;\n  font: inherit; font-size: 11.5px; font-weight: 600; color: var(--text-secondary);\n  background: var(--surface-2); border: 1px solid var(--border); border-radius: var(--radius-pill);\n  padding: 3px 10px; transition: all .12s;\n}\n.graph-legend .gl-tgl:hover { border-color: var(--accent); color: var(--accent-ink); }\n.graph-legend .gl-tgl.off { opacity: .38; filter: grayscale(.5); }\n.graph-legend .gl-hint { font-size: 10.5px; color: var(--text-muted); font-weight: 600; }\n\n/* ===== セクション折り畳み（▼/▶ トグル） ===== */\n.sec-head {\n  display: flex; align-items: center; gap: 9px;\n  cursor: pointer; user-select: none; -webkit-user-select: none;\n}\n.sec-head h2 { margin: 0; }\n.sec-head .sec-caret { flex: none; width: 15px; font-size: 11px; color: var(--text-muted); transition: color .12s; }\n.sec-head:hover .sec-caret, .sec-head:hover .sec-title { color: var(--accent-ink); }\n.sec-head:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; border-radius: 6px; }\n.sec-head .sec-title { font-weight: 750; font-size: 14px; transition: color .12s; }\n.sec-body[hidden] { display: none; }\n\n/* サマリー（ヒーロー内・素のヘッダバー） */\n.summary-sec .sec-head { padding: 2px 0; margin-bottom: 8px; color: var(--text-secondary); }\n.summary-sec .sec-head .sec-title { font-size: 12px; text-transform: uppercase; letter-spacing: .04em; }\n.summary-sec.collapsed .sec-head { margin-bottom: 0; }\n\n/* リーダーボード（カード上部のヘッダバー） */\n.lb-card .sec-head { padding: 12px 20px; border-bottom: 1px solid var(--border); background: var(--surface-2); }\n.lb-card.collapsed .sec-head { border-bottom: none; }\n\n/* バンド分布ヘッダ（カバレッジ注記は右端へ・折り畳み中は非表示で1行に） */\n.sec-head.band-head { justify-content: flex-start; }\n.sec-head.band-head .band-cov { margin-left: auto; }\n.band-card.collapsed .band-cov { display: none; }\n\n/* カード系: 折り畳み時は下余白を詰めてスリムなバー1行に */\n.band-card.collapsed, .arch-card.collapsed, .battle-card.collapsed { padding-bottom: 14px; }\n.arch-card .sec-head { margin-bottom: 12px; }\n.arch-card.collapsed .sec-head { margin-bottom: 0; }\n.battle-card .sec-head { margin-bottom: 8px; }\n.battle-card.collapsed .sec-head { margin-bottom: 0; }\n\n@media (max-width: 600px) {\n  .sec-head.band-head { flex-wrap: wrap; }\n  .sec-head.band-head .band-cov { margin-left: 24px; width: 100%; }\n  .lb-card .sec-head { padding: 11px 13px; }}\n\n/* ===== details 要素によるインライン展開（モーダル置換・純HTML） ===== */\n.deck-row-d { border-bottom: 1px solid var(--border); }\n.deck-row-d:last-child { border-bottom: none; }\n.deck-row-d > summary {\n  display: grid; grid-template-columns: 54px 1fr 96px 132px 20px; align-items: center; gap: 14px;\n  padding: 12px 20px; cursor: pointer; list-style: none; transition: background .13s;\n}\n.deck-row-d > summary::-webkit-details-marker { display: none; }\n.deck-row-d > summary::marker { content: \"\"; }\n.deck-row-d > summary:hover { background: var(--accent-soft); }\n.deck-row-d > summary:focus-visible { outline: 2px solid var(--accent); outline-offset: -2px; }\n.deck-row-d .rank { display: flex; align-items: center; justify-content: center; }\n.deck-row-d .expand-hint { color: var(--text-muted); font-size: 12px; text-align: center; transition: transform .18s, color .13s; }\n.deck-row-d[open] > summary .expand-hint { transform: rotate(180deg); color: var(--accent-ink); }\n.deck-row-d[open] > summary { background: var(--accent-soft); border-bottom: 1px solid var(--border); }\n.deck-d-body { padding: 6px 26px 26px; background: var(--surface); animation: dopen .16s ease; }\n@keyframes dopen { from { opacity: 0; transform: translateY(-4px); } to { opacity: 1; transform: none; } }\n.deck-d-body .mmetrics { margin-top: 16px; }\n.deck-d-body .commentary { margin-top: 16px; }\n\n/* カード = ネストした details.card-d */\n.card-d { position: relative; }\n.card-d > summary {\n  display: block; position: relative; cursor: pointer; list-style: none;\n  border-radius: 8px; transition: transform .14s;\n}\n.card-d > summary::-webkit-details-marker { display: none; }\n.card-d > summary::marker { content: \"\"; }\n.card-d > summary:hover { transform: translateY(-3px); z-index: 3; }\n.card-d > summary:focus-visible { outline: 2px solid var(--accent); outline-offset: 2px; }\n.card-d > summary .frame {\n  position: relative; aspect-ratio: var(--card-ratio); border-radius: 8px; overflow: hidden;\n  background: var(--surface-2); border: 1px solid var(--border);\n  box-shadow: var(--shadow-sm); transition: box-shadow .14s; display: grid; place-items: center;\n}\n.card-d > summary:hover .frame { box-shadow: var(--shadow-md); }\n.card-d > summary .frame .ftext { padding: 8px; font-size: 10.5px; font-weight: 650; text-align: center; color: var(--text-secondary); line-height: 1.3; }\n.card-d > summary .qty {\n  position: absolute; top: 5px; right: 5px; min-width: 22px; height: 22px; padding: 0 5px;\n  border-radius: 6px; background: rgba(15,20,30,.85); color: #fff; font-size: 12px; font-weight: 800;\n  display: grid; place-items: center; box-shadow: 0 1px 4px rgba(0,0,0,.4);\n}\n.card-d > summary .cbadges { position: absolute; left: 5px; bottom: 5px; display: flex; gap: 3px; }\n.card-d > summary .cbadges .b { font-size: 8.5px; font-weight: 800; letter-spacing: .03em; padding: 2px 5px; border-radius: 5px; color: #fff; text-transform: uppercase; }\n.card-d > summary .cname { font-size: 10.5px; color: var(--text-secondary); margin-top: 5px; line-height: 1.25; text-align: center; display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }\n.card-d[open] { grid-column: 1 / -1; }\n.card-d[open] > summary { transform: none; }\n.card-d[open] > summary .frame { outline: 2px solid var(--accent); }\n.card-d-body {\n  margin-top: 10px; border: 1px solid var(--border); border-radius: 12px;\n  background: var(--surface); box-shadow: var(--shadow-sm); animation: dopen .16s ease;\n}\n.card-d-body .card-detail { display: grid; grid-template-columns: 200px 1fr; gap: 20px; padding: 18px; }\n.card-d-body .cbig-wrap { position: relative; width: 100%; aspect-ratio: var(--card-ratio); border-radius: 12px; overflow: hidden; display: grid; place-items: center; background: var(--surface-2); border: 1px solid var(--border); box-shadow: var(--shadow-md); }\n.card-d-body .cbig { position: absolute; inset: 0; width: 100%; height: 100%; display: block; }\n.card-d-body .cbig-fb { padding: 14px; text-align: center; font-weight: 650; color: var(--text-secondary); }\n.card-d-body .cd-info h2 { font-size: 19px; font-weight: 800; }\n.card-d-body .cd-info .chips { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; }\n.card-d-body .cd-info .evo { font-size: 12.5px; color: var(--text-muted); margin-top: 8px; }\n@media (max-width: 600px) {\n  .deck-row-d > summary { grid-template-columns: 40px 1fr auto 18px; grid-template-areas: \"rank deck score hint\" \"rank deck wr hint\"; row-gap: 6px; padding: 12px 13px; }\n  .deck-row-d > summary .rank { grid-area: rank; }\n  .deck-row-d > summary .deck-cell { grid-area: deck; }\n  .deck-row-d > summary .score-cell { grid-area: score; }\n  .deck-row-d > summary .wr-cell { grid-area: wr; min-width: 120px; }\n  .deck-row-d > summary .expand-hint { grid-area: hint; }\n  .deck-d-body { padding: 6px 14px 22px; }\n  .card-d-body .card-detail { grid-template-columns: 1fr; padding: 16px; gap: 14px; }\n  .card-d-body .cd-img { max-width: 200px; margin: 0 auto; }\n}\n"
APP_JS = r'''
(function(){
  "use strict";
  var ROOT = document.getElementById("ptcg-topdeck-app");
  if (!ROOT) return;
  var DATA = window.__PTCG_DATA__ || {};
  var CARDS = window.__PTCG_CARDS__ || {};
  var COMMENTARY = window.__PTCG_COMMENTARY__ || {rules:[], fallback:null};
  var DATES = window.__PTCG_DATES__ || [];
  var INIT = window.__PTCG_INIT__ || (DATES[DATES.length-1]);
  var HAVE = {}; (window.__PTCG_HAVE__ || []).forEach(function(c){ HAVE[String(c)] = 1; });

  function $(s){ return ROOT.querySelector(s); }
  function esc(s){ return String(s==null?"":s).replace(/[&<>"]/g, function(c){ return {"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}[c]; }); }

  var lang = "en";
  function isJa(){ return lang === "ja"; }
  function cName(c){ return (isJa() && c.jp) ? c.jp : (c.en || "#"); }
  function cKind(c){ return isJa() ? (c.kindJp || c.kind || "") : (c.kind || ""); }
  function cAbilities(c){ return (isJa() && c.abilitiesJp) ? c.abilitiesJp : (c.abilities || []); }
  function cAttacks(c){ return (isJa() && c.attacksJp) ? c.attacksJp : (c.attacks || []); }
  function archLabel(d){ return (isJa() && d.archetypeJp) ? d.archetypeJp : d.archetype; }

  var nameJpByEn = {};
  Object.keys(CARDS).forEach(function(id){ var c = CARDS[id]; if (c.jp && c.en) nameJpByEn[c.en] = c.jp; });
  function evoLabel(name){ return (isJa() && nameJpByEn[name]) ? nameJpByEn[name] : name; }
  var archJpByEn = {};
  DATES.forEach(function(dt){ (DATA[dt].decks||[]).forEach(function(d){ if (d.archetypeJp) archJpByEn[d.archetype] = d.archetypeJp; }); });
  function archText(en){ return (isJa() && archJpByEn[en]) ? archJpByEn[en] : en; }

  var CATS = [
    ["pokemon","ポケモン","Pokémon"],["item","グッズ","Item"],["tool","ポケモンのどうぐ","Tool"],
    ["supporter","サポート","Supporter"],["stadium","スタジアム","Stadium"],
    ["basic_energy","基本エネルギー","Basic Energy"],["special_energy","特殊エネルギー","Special Energy"]
  ];
  function catLabel(key){ var m={pokemon:0,item:1,tool:2,supporter:3,stadium:4,basic_energy:5,special_energy:6}; var r=CATS[m[key]]; return r?(isJa()?r[1]:r[2]):key; }
  var ENERGY_JA = {grass:"草",fire:"炎",water:"水",lightning:"雷",psychic:"超",fighting:"闘",dark:"悪",metal:"鋼",dragon:"竜",colorless:"無",special:"特"};

  function energyPips(cost){
    if (!cost || !cost.length) return "";
    return '<span class="pips">' + cost.map(function(e){ return '<i class="pip" style="background:var(--e-'+(e||"colorless")+')" title="'+(ENERGY_JA[e]||e||"")+'"></i>'; }).join("") + '</span>';
  }

  var state = { sort: "score", date: INIT };
  function decksForDate(dt){ return (DATA[dt] && DATA[dt].decks) ? DATA[dt].decks : []; }

  function cardFrame(id, c){
    var ftext = '<span class="ftext">' + esc(cName(c)) + '</span>';
    if (HAVE[String(id)]) return '<div class="frame k'+id+'" style="background-size:cover;background-position:center">'+ftext+'</div>';
    return '<div class="frame">'+ftext+'</div>';
  }
  function thumbHtml(id, c){
    if (HAVE[String(id)]) return '<div class="thumb k'+id+'" style="background-size:cover;background-position:top" title="'+esc(cName(c))+'"></div>';
    return '<div class="thumb"></div>';
  }
  function badgeHtml(c){
    var b = "";
    if (c.megaEx) b += '<span class="b mega">Mega ex</span>';
    else if (c.ex) b += '<span class="b ex">ex</span>';
    if (c.tera) b += '<span class="b tera">Tera</span>';
    if (c.aceSpec) b += '<span class="b ace">ACE</span>';
    return b;
  }
  function analyze(deck){
    var groups={}, counts={}, total=0;
    (deck.cards||[]).forEach(function(pair){
      var id=pair[0], qty=pair[1];
      var c=CARDS[String(id)]||{en:"#"+id,cat:"item"};
      var cat=c.cat||"item";
      (groups[cat]=groups[cat]||[]).push({id:id,qty:qty,c:c});
      counts[cat]=(counts[cat]||0)+qty; total+=qty;
    });
    Object.keys(groups).forEach(function(k){ groups[k].sort(function(x,y){ return y.qty-x.qty || String(cName(x.c)).localeCompare(cName(y.c)); }); });
    return {groups:groups, counts:counts, total:total};
  }
  function signaturePokemon(deck, n){
    var seen={}, pk=[];
    (deck.cards||[]).forEach(function(pair){ var id=pair[0]; var c=CARDS[String(id)]; if (c && c.cat==="pokemon" && !seen[id]){ seen[id]=1; pk.push({id:id,c:c}); } });
    pk.sort(function(a,b){ return ((b.c.megaEx?2:b.c.ex?1:0)-(a.c.megaEx?2:a.c.ex?1:0)) || ((b.c.hp||0)-(a.c.hp||0)); });
    return pk.slice(0,n);
  }
  function deckCommentary(d){
    if (!COMMENTARY || !COMMENTARY.rules) return COMMENTARY ? COMMENTARY.fallback : null;
    var hay = (d.archetype + " " + (d.cards||[]).map(function(p){ var c=CARDS[String(p[0])]; return c?c.en:""; }).join(" ")).toLowerCase();
    var found = null;
    COMMENTARY.rules.some(function(r){ if (hay.indexOf(String(r.key).toLowerCase()) !== -1){ found=r; return true; } return false; });
    return found || COMMENTARY.fallback || null;
  }

  // ---- カード詳細（ネスト <details>）----
  function cardDetail(id, c, qty){
    var nm = cName(c);
    var summary = '<summary class="card-d-sum">' + cardFrame(id, c) +
      '<span class="qty">×'+qty+'</span>' +
      (badgeHtml(c) ? '<span class="cbadges">'+badgeHtml(c)+'</span>' : "") +
      '<div class="cname">'+esc(nm)+'</div></summary>';

    var type = c.type ? '<span class="chip type"><i class="pip" style="background:var(--e-'+c.type+')"></i>'+(ENERGY_JA[c.type]||c.type)+'</span>' : "";
    var kind = '<span class="chip">'+esc(cKind(c))+'</span>';
    var stats = "";
    if (c.cat === "pokemon"){
      var bits = [];
      if (c.hp) bits.push('<div class="cs"><span class="k">HP</span><span class="v">'+c.hp+'</span></div>');
      if (c.weak) bits.push('<div class="cs"><span class="k">'+(isJa()?"弱点":"Weak")+'</span><span class="v"><i class="pip sm" style="background:var(--e-'+c.weak+')"></i>'+(ENERGY_JA[c.weak]||c.weak)+'</span></div>');
      if (c.resist) bits.push('<div class="cs"><span class="k">'+(isJa()?"抵抗":"Resist")+'</span><span class="v"><i class="pip sm" style="background:var(--e-'+c.resist+')"></i>'+(ENERGY_JA[c.resist]||c.resist)+'</span></div>');
      if (c.retreat != null){ var rp=[]; for (var i=0;i<c.retreat;i++) rp.push("colorless"); bits.push('<div class="cs"><span class="k">'+(isJa()?"にげる":"Retreat")+'</span><span class="v">'+(energyPips(rp)||"0")+'</span></div>'); }
      stats = '<div class="cstats">'+bits.join("")+'</div>';
    }
    var isPk = c.cat === "pokemon";
    var sections = "";
    cAbilities(c).forEach(function(ab){
      sections += '<div class="cx '+(isPk?"ability":"effect")+'"><div class="cx-h"><span class="tag2">'+(isPk?(isJa()?"特性":"Ability"):(isJa()?"効果":"Effect"))+'</span><strong>'+esc(ab.name)+'</strong></div><p>'+esc(ab.text)+'</p></div>';
    });
    cAttacks(c).forEach(function(at){
      sections += '<div class="cx attack"><div class="cx-h">'+energyPips(at.cost)+'<strong>'+esc(at.name)+'</strong>'+(at.damage?'<span class="dmg">'+esc(String(at.damage))+'</span>':"")+'</div>'+(at.text?'<p>'+esc(at.text)+'</p>':"")+'</div>';
    });
    if (!sections) sections = '<p class="cx-none">'+(isJa()?"このカードに特性・ワザ・効果テキストはありません。":"No abilities, attacks or effects.")+'</p>';
    var big = HAVE[String(id)] ? '<div class="cbig k'+id+'" style="background-size:cover;background-position:center"></div>' : "";
    var evo = c.evolvesFrom ? '<div class="evo">'+(isJa()?"進化元: ":"Evolves from: ")+esc(evoLabel(c.evolvesFrom))+'</div>' : "";
    var body = '<div class="card-detail"><div class="cd-img"><div class="cbig-wrap"><div class="cbig-fb">'+esc(nm)+'</div>'+big+'</div></div>' +
      '<div class="cd-info"><h2>'+esc(nm)+'</h2><div class="chips">'+kind+type+badgeHtml(c)+'</div>'+evo+stats+'<div class="cx-list">'+sections+'</div></div></div>';
    return '<details class="card-d">'+summary+'<div class="card-d-body">'+body+'</div></details>';
  }

  var MEDAL = {1:"g",2:"s",3:"b"};

  function deckDetails(d){
    var a = analyze(d);
    var rate = d.winRate, gm = d.games||0;
    var wn = (rate!=null && gm) ? Math.round(rate/100*gm) : 0;
    var badge = MEDAL[d.rank] ? '<span class="medal '+MEDAL[d.rank]+'">'+d.rank+'</span>' : '<span class="num">'+d.rank+'</span>';
    var thumbs = signaturePokemon(d,3).map(function(pk){ return thumbHtml(pk.id, pk.c); }).join("");
    var cell = '<div class="deck-cell"><div class="thumbs">'+thumbs+'</div><div class="deck-meta"><div class="team">'+esc(d.team)+'</div><div class="arch">'+esc(archLabel(d))+'</div></div></div>';
    var sc = '<div class="score-cell"><div class="score">'+Math.round(d.score)+'</div><div class="games">'+gm+(isJa()?" 戦":" g")+'</div></div>';
    var wr;
    if (rate == null) wr = '<div class="wr-cell"><div class="wr-top"><span class="pct">—</span></div><div class="mini-bar"></div></div>';
    else {
      var low = gm < 20;
      wr = '<div class="wr-cell"><div class="wr-top"><span class="pct">'+Math.round(rate)+'%</span><span class="n">'+(gm?(wn+"/"+gm):"")+'</span></div><div class="mini-bar '+(low?"low":"")+'"><span style="width:'+rate+'%"></span></div></div>';
    }
    var summary = '<summary class="deck-row-sum"><div class="rank"><span class="rank-wrap">'+badge+'</span></div>'+cell+sc+wr+'<span class="expand-hint" aria-hidden="true">▾</span></summary>';

    var body = '<div class="deck-d-body">';
    var wrTxt = rate==null ? "—" : (rate.toFixed(1)+"%");
    body += '<div class="mmetrics">' +
      '<div class="m"><div class="k">'+(isJa()?"レート":"Rating")+'</div><div class="v">'+d.score.toFixed(1)+'</div></div>' +
      '<div class="m"><div class="k">'+(isJa()?"勝率":"Win rate")+'</div><div class="v win">'+wrTxt+'</div></div>' +
      '<div class="m"><div class="k">'+(isJa()?"戦績":"Record")+'</div><div class="v">'+wn+'<span style="font-size:14px;color:var(--text-muted);font-weight:600"> / '+gm+'</span></div></div>' +
      '<div class="m"><div class="k">'+(isJa()?"合計":"Total")+'</div><div class="v">'+a.total+'<span style="font-size:14px;color:var(--text-muted);font-weight:600"> '+(isJa()?"枚":"cards")+'</span></div></div></div>';
    if (rate != null){
      var low2 = gm < 20;
      body += '<div class="mwr"><div class="track"><div class="w" style="width:'+rate+'%"></div><div class="l" style="width:'+(100-rate)+'%"></div></div>' +
        '<div class="lab"><span>'+(isJa()?"勝 ":"W ")+wn+'</span>'+(low2?'<span class="lowsample">'+(isJa()?"サンプル少 ("+gm+"戦)":"low sample ("+gm+")")+'</span>':"")+'<span>'+(isJa()?"敗 ":"L ")+(gm-wn)+'</span></div></div>';
    }
    var cm = deckCommentary(d);
    if (cm){
      var cmTitle = isJa()?cm.title:(cm.titleEn||cm.title); var cmTags = (isJa()?cm.tags:(cm.tagsEn||cm.tags))||[]; var cmParas = (isJa()?cm.paras:(cm.parasEn||cm.paras))||[];
      var tags = cmTags.map(function(t){ return '<span class="c-tag">'+esc(t)+'</span>'; }).join("");
      body += '<div class="commentary"><div class="c-head"><span class="c-ic">📖</span><h3>'+esc(cmTitle||(isJa()?"デッキ解説":"Deck notes"))+'</h3></div>'+(tags?'<div class="c-tags">'+tags+'</div>':"")+cmParas.map(function(p){ return '<p>'+esc(p)+'</p>'; }).join("")+'</div>';
    }
    body += '<p class="grid-hint">'+(isJa()?"各カードをクリックすると、特性・ワザなどの詳細が展開します。":"Click a card to expand abilities and attacks.")+'</p>';
    CATS.forEach(function(cat){
      var key = cat[0]; var arr = a.groups[key];
      if (!arr || !arr.length) return;
      body += '<div class="cat-sec"><h3><span class="sw" style="background:var(--cat-'+key+')"></span>'+catLabel(key)+'<span class="cnt">· '+a.counts[key]+(isJa()?"枚":"")+'</span></h3><div class="card-grid">';
      arr.forEach(function(it){ body += cardDetail(it.id, it.c, it.qty); });
      body += '</div></div>';
    });
    body += '</div>';
    return '<details class="deck-row-d">'+summary+body+'</details>';
  }

  function sortedDecks(){
    var arr = decksForDate(state.date).slice();
    var k = state.sort;
    arr.sort(function(a,b){
      if (k === "games") return (b.games||0)-(a.games||0);
      if (k === "winRate") return (b.winRate==null?-1:b.winRate)-(a.winRate==null?-1:a.winRate);
      return b.score - a.score;
    });
    return arr;
  }

  function renderSummary(decks){
    var scores = decks.map(function(d){ return d.score; });
    var rated = decks.filter(function(d){ return d.winRate!=null && (d.games||0)>=20; });
    var avgWr = rated.length ? rated.reduce(function(s,d){ return s+d.winRate; },0)/rated.length : null;
    var archs = {}; decks.forEach(function(d){ if (d.archetype && d.archetype!=="未取得") archs[d.archetype]=1; });
    var na = Object.keys(archs).length;
    var items;
    if (isJa()) items = [
      ["収録チーム", decks.length+"<small> 件</small>"],
      ["レート帯", scores.length ? (Math.min.apply(null,scores).toFixed(0)+"<small> – </small>"+Math.max.apply(null,scores).toFixed(0)) : "—"],
      ["アーキタイプ", na+"<small> 種</small>"],
      ["平均勝率 <small>(20戦+)</small>", avgWr!=null ? (avgWr.toFixed(1)+"<small>%</small>") : "—"]
    ]; else items = [
      ["Teams", decks.length+""],
      ["Rating range", scores.length ? (Math.min.apply(null,scores).toFixed(0)+"<small> – </small>"+Math.max.apply(null,scores).toFixed(0)) : "—"],
      ["Archetypes", na+""],
      ["Avg win rate <small>(20+)</small>", avgWr!=null ? (avgWr.toFixed(1)+"<small>%</small>") : "—"]
    ];
    $("#ptSummary").innerHTML = items.map(function(kv){ return '<div class="stat"><div class="k">'+kv[0]+'</div><div class="v">'+kv[1]+'</div></div>'; }).join("");
  }

  function renderList(){
    var arr = sortedDecks();
    $("#ptDeckList").innerHTML = arr.map(deckDetails).join("");
    $("#ptResultCount").textContent = arr.length + (isJa()?" 件":" decks");
  }

  function renderArchDist(){
    var decks = decksForDate(state.date);
    var agg = {};
    decks.forEach(function(d){
      var a = d.archetype || "Unknown";
      var g = agg[a] = agg[a] || {n:0, rep:null, repDeck:null};
      g.n += 1;
      if (!g.rep || d.rank < g.rep.rank) g.rep = d;
      if ((d.cards||[]).length && (!g.repDeck || d.rank < g.repDeck.rank)) g.repDeck = d;
    });
    var rows = Object.keys(agg).map(function(a){ return [a, agg[a]]; }).sort(function(x,y){ return y[1].n-x[1].n || x[0].localeCompare(y[0]); });
    var wrap = $("#ptArchDist");
    if (!rows.length){ wrap.innerHTML = '<div class="bg-empty">'+(isJa()?"チームがありません。":"No teams.")+'</div>'; return; }
    var barMax = rows[0][1].n || 1;
    var out = "";
    rows.forEach(function(pair){
      var arch = pair[0], g = pair[1];
      var rep = g.repDeck || g.rep;
      var has = !!(g.repDeck && (g.repDeck.cards||[]).length);
      var share = Math.round(g.n/decks.length*100);
      var sigs = has ? signaturePokemon(g.repDeck,3) : [];
      var thumbs = sigs.length ? sigs.map(function(pk){ return thumbHtml(pk.id, pk.c); }).join("") : '<div class="thumb thumb-ph">🎴</div>';
      var metaSub = has ? ((isJa()?"代表":"Top")+": "+esc(rep.team)) : (isJa()?"デッキ未取得":"Deck not fetched");
      out += '<div class="deck-row band-deck-row'+(has?"":" no-deck")+'">' +
        '<div class="rank"><span class="rank-wrap"><span class="medal a">#'+rep.rank+'</span></span></div>' +
        '<div class="deck-cell"><div class="thumbs">'+thumbs+'</div><div class="deck-meta"><div class="team">'+esc(archText(arch))+'</div><div class="arch">'+metaSub+'</div></div></div>' +
        '<div class="score-cell"><div class="score">'+g.n+'</div><div class="games">'+share+'%</div></div>' +
        '<div class="wr-cell"><div class="wr-top"><span class="pct">'+(has?Math.round(rep.score):"—")+'</span><span class="n">'+(has?(isJa()?"代表pt":"top pt"):"")+'</span></div>' +
        '<div class="band-share-bar a"><span style="width:'+(g.n/barMax*100)+'%"></span></div></div></div>';
    });
    wrap.innerHTML = out;
  }

  function applyLangStatics(){
    $("#ptLangBtn").textContent = isJa() ? "🌐 JP" : "🌐 EN";
    $("#ptHeroTitle").textContent = isJa() ? "上位デッキデータベース" : "Top Deck Database";
    $("#ptHeroSub").textContent = isJa()
      ? "リプレイから収集したトップ帯デッキを、実カード画像つきで閲覧。行をクリックすると60枚の構築が展開します。"
      : "Top-tier decks reconstructed from replays, with real card images. Click a row to expand the 60-card build.";
    $("#ptLblDate").textContent = isJa() ? "日付" : "Date";
    $("#ptLblSort").textContent = isJa() ? "並び替え" : "Sort";
    $("#ptColTeam").textContent = isJa() ? "チーム / アーキタイプ" : "Team / Archetype";
    $("#ptColScore").textContent = isJa() ? "レート" : "Rating";
    $("#ptColWr").textContent = isJa() ? "勝率" : "Win rate";
    $("#ptArchTitle").textContent = isJa() ? "🧩 アーキタイプ分布" : "🧩 Archetype distribution";
    var d = DATA[state.date] || {};
    $("#ptFootnote").innerHTML = isJa()
      ? "出典: " + esc(d.source||"Daily Top Episodes") + " ・ カード画像は同梱(base64) ・ 外部依存なし"
      : "Source: " + esc(d.source||"Daily Top Episodes") + " · card images embedded (base64) · no external deps";
    var opts = $("#ptSortBy").options;
    if (isJa()){ opts[0].text="レート（高い順）"; opts[1].text="勝率（高い順）"; opts[2].text="対戦数（多い順）"; }
    else { opts[0].text="Rating (desc)"; opts[1].text="Win rate (desc)"; opts[2].text="Games (desc)"; }
  }

  function renderAll(){
    applyLangStatics();
    renderSummary(decksForDate(state.date));
    renderList();
    renderArchDist();
  }

  $("#ptDateSel").addEventListener("change", function(e){ state.date = e.target.value; renderAll(); });
  $("#ptSortBy").addEventListener("change", function(e){ state.sort = e.target.value; renderList(); });
  $("#ptLangBtn").addEventListener("click", function(){ lang = isJa() ? "en" : "ja"; renderAll(); });

  // 初期表示は Python 側でプリレンダ済み（最新日・日本語）。JS 実行時のみ再描画で機能を有効化する。
  // 静的プレビュー（JS無効）では初期HTMLがそのまま見えるので、ここでの再描画は冪等・非破壊。
})();
'''

SHELL = ("\n<header class=\"appbar\">\n  <div class=\"appbar-inner\">\n    <span class=\"logo\">\n      <span class=\"logo-mark\" aria-hidden=\"true\"></span>\n      <span class=\"logo-text\"><strong>上位デッキDB</strong><span>Pokémon TCG AI Battle</span></span>\n    </span>\n    <span class=\"appbar-nav\">\n      <button class=\"lang-btn\" id=\"ptLangBtn\" title=\"日本語 / English 切替\">🌐 EN</button>\n    </span>\n  </div>\n</header>\n<main class=\"container\" id=\"top\">\n  <section class=\"hero\">\n    <div class=\"hero-head\">\n      <span class=\"pill\">Meta Snapshot</span>\n      <h1 id=\"ptHeroTitle\">上位デッキデータベース</h1>\n      <p class=\"hero-sub\" id=\"ptHeroSub\">リプレイから収集したトップ帯デッキを、実カード画像つきで閲覧。行をクリックすると60枚の構築が展開します。</p>\n    </div>\n    <div class=\"summary\" id=\"ptSummary\"><!--SUMMARY--></div>\n  </section>\n\n  <section class=\"controls\">\n    <label class=\"select-wrap\" id=\"ptDateWrap\">\n      <span id=\"ptLblDate\">日付</span>\n      <select id=\"ptDateSel\"><!--DATEOPTS--></select>\n    </label>\n    <label class=\"select-wrap\">\n      <span id=\"ptLblSort\">並び替え</span>\n      <select id=\"ptSortBy\">\n        <option value=\"score\">レート（高い順）</option>\n        <option value=\"winRate\">勝率（高い順）</option>\n        <option value=\"games\">対戦数（多い順）</option>\n      </select>\n    </label>\n    <span class=\"result-count\" id=\"ptResultCount\"><!--COUNT--></span>\n  </section>\n\n  <section class=\"lb-card\">\n    <div class=\"lb-colhead\">\n      <span class=\"c-rank\">#</span>\n      <span id=\"ptColTeam\">チーム / アーキタイプ</span>\n      <span class=\"c-score\" id=\"ptColScore\">レート</span>\n      <span id=\"ptColWr\">勝率</span>\n    </div>\n    <div class=\"leaderboard\" id=\"ptDeckList\"><!--LIST--></div>\n  </section>\n\n  <section class=\"arch-card\">\n    <div class=\"sec-head\"><span class=\"sec-title\" id=\"ptArchTitle\">🧩 アーキタイプ分布</span></div>\n    <div id=\"ptArchDist\"><!--ARCH--></div>\n  </section>\n\n  <p class=\"footnote\" id=\"ptFootnote\"><!--FOOTNOTE--></p>\n</main>\n"
         .replace("__INIT_DATE__", INIT_DATE)
         .replace("<!--SUMMARY-->", PRE["summary"])
         .replace("<!--LIST-->", PRE["list"])
         .replace("<!--COUNT-->", PRE["count"])
         .replace("<!--ARCH-->", PRE["arch"])
         .replace("<!--FOOTNOTE-->", PRE["footnote"])
         .replace("<!--DATEOPTS-->", "".join(
             '<option value="%s"%s>%s</option>' % (dt, (" selected" if dt == INIT_DATE else ""), dt) for dt in DATES)))

HTML_DOC = (
    '<div id="ptcg-topdeck-app">'
    '<style>' + CSS + img_css + '</style>'
    + SHELL
    + '<script>'
    + 'window.__PTCG_DATA__=' + DATA_JSON + ';'
    + 'window.__PTCG_CARDS__=' + CARDS_JSON + ';'
    + 'window.__PTCG_COMMENTARY__=' + COMMENTARY_JSON + ';'
    + 'window.__PTCG_DATES__=' + DATES_JSON + ';'
    + 'window.__PTCG_HAVE__=' + HAVE_JSON + ';'
    + 'window.__PTCG_INIT__=' + js_json(INIT_DATE) + ';'
    + APP_JS
    + '</script>'
    + '</div>'
)
print(f"HTML size: {len(HTML_DOC.encode('utf-8'))/1e6:.2f} MB")
display(HTML(HTML_DOC))
