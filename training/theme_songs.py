"""The tie-ups' theme song table (assets/tieups/theme_songs.tsv, core.tieups.offline reads it): the songs Japanese
Wikipedia's work pages list as their own, baked from its dump. With the training as what it makes is baked from data
(a dictionary, not a model: the table itself is shipped, and need not be made again for a release; nothing of the app
imports this). CC BY-SA 4.0, as Wikipedia's text: credits and licence in
assets/tieups/NOTICE.txt (update its dump's date when the table is made from another).

Three steps, each run alone too:
  store  the dump (jawiki-latest-pages-articles.xml.bz2 from https://dumps.wikimedia.org/jawiki/) as a page store:
         title -> wikitext for the articles and the categories' pages, title -> target for the redirects (SQLite,
         about 17 GB, an hour)
  table  the rows, from the store's work pages (a category web._WORK_CATEGORY takes, written in the page) with a
         theme song section: under a heading 主題歌 / テーマ曲 / テーマソング (and the ones below it) every entry as
         the lookup reads one (web._entry: a label and its lines, a list item and its deeper lines, a table row);
         under the work's other songs' headings (テーマ, ソング, 楽曲, 音楽, 挿入歌, 劇中歌, オープニング, エンディング,
         歌) only a song quoted 「…」; never under its CDs, goods, soundtracks or characters (an album, a story's band):
    song      the entry's first 「…」 on its first line (『…』 only as the entry's name, after its role), else a
              definition label's text where the lines under it credit it (; Song Title)
    artist    the singing credit (歌 - X, 歌：X, 歌は X, 作詞・歌 - X, ボーカル：X; up to the next credit), else
              "X による…テーマ / 主題歌 / 挿入歌" in the entry
    role      the deepest heading's where it names one of OP / ED / insert, else the entry's first role word,
              else the nearest heading's (web.ROLE_WORDS)
    work      the section's own work (a heading whose first paragraph opens with a bold 『title』: a film, a
              season), else the page's (web.listed_work); its page (the section work's own where it has one) and
              its category (web.page_category, by the store's categories)
    date      when the work first aired or came out, read on its page and its adaptations' own
              (core.tieups.work_dates, as the web lookup reads them: the first year its medium's year categories file
              it under, 2009年のテレビアニメ, with its infoboxes' date of that year; without them its own medium's
              infobox; YYYY/MM/DD, YYYY/MM, YYYY or empty)
  dates  the date column of a table made already, from the store (the rest of the table kept)

    uv run python -m training.theme_songs store --dump D:/jawiki/jawiki-latest-pages-articles.xml.bz2 --db D:/jawiki/pages.db
    uv run python -m training.theme_songs table --db D:/jawiki/pages.db
    uv run python -m training.theme_songs dates --db D:/jawiki/pages.db
"""
import argparse
import bz2
import csv
import os
import re
import sqlite3
import time
import xml.etree.ElementTree as ET
from pathlib import Path

from core.tieups import domain as tieup, web, work_dates
from system.resource_paths import project_root
from training.tieup_wiki import CAT, PageStore      # the store read as the API answers

OUT = project_root() / "assets" / "tieups" / "theme_songs.tsv"
COLUMNS = ("song", "artist", "role", "work", "page", "category", "date")


def store(dump: Path, db: Path) -> None:
    if db.exists():
        db.unlink()
    con = sqlite3.connect(db)
    con.execute("PRAGMA journal_mode=OFF")
    con.execute("PRAGMA synchronous=OFF")
    con.execute("CREATE TABLE page (title TEXT PRIMARY KEY, ns INTEGER, text TEXT)")
    con.execute("CREATE TABLE redirect (title TEXT PRIMARY KEY, target TEXT)")
    t0 = time.monotonic()
    n = 0
    batch_p, batch_r = [], []
    with bz2.open(dump, "rb") as f:
        ns_tag = None
        for _ev, el in ET.iterparse(f, events=("end",)):
            if not el.tag.endswith("}page"):
                continue
            ns_tag = ns_tag or el.tag[:-4]
            ns = int(el.findtext(f"{ns_tag}ns") or -1)
            if ns in (0, 14):
                title = el.findtext(f"{ns_tag}title") or ""
                red = el.find(f"{ns_tag}redirect")
                if red is not None:
                    batch_r.append((title, (red.get("title") or "").split("#")[0]))
                else:
                    batch_p.append((title, ns, el.findtext(f"{ns_tag}revision/{ns_tag}text") or ""))
            el.clear()
            n += 1
            if len(batch_p) + len(batch_r) >= 20000:
                con.executemany("INSERT OR REPLACE INTO page VALUES (?, ?, ?)", batch_p)
                con.executemany("INSERT OR REPLACE INTO redirect VALUES (?, ?)", batch_r)
                con.commit()
                batch_p, batch_r = [], []
            if n % 500000 == 0:
                print(f"{n} pages, {time.monotonic() - t0:.0f} s", flush=True)
    con.executemany("INSERT OR REPLACE INTO page VALUES (?, ?, ?)", batch_p)
    con.executemany("INSERT OR REPLACE INTO redirect VALUES (?, ?)", batch_r)
    con.commit()
    print(f"stored {n} pages in {time.monotonic() - t0:.0f} s")


# ---- the rows of a work's page
HEAD = re.compile(r"^(=+)\s*(.*?)\s*\1\s*$")
THEME_HEAD = re.compile(r"主題歌|テーマ曲|テーマソング")
# the work's other songs (insert, character, image songs, the music section): read as the theme songs are, a song
# only where it stands quoted 「…」 (a bare label there is an album's, a drama CD's, 収録曲); never in its CDs, goods,
# soundtracks or characters (an album, a band of the story)
MORE_HEAD = re.compile(r"テーマ|ソング|楽曲|^音楽|挿入歌|挿入曲|劇中歌|劇中曲|オープニング|エンディング|^歌$|の歌$")
NOT_SONGS = re.compile(r"CD|ディスコグラフィ|サウンドトラック|サントラ|関連商品|商品|アルバム|登場人物|キャラクター$|ドラマCD")
CREDIT = re.compile(r"作詞|作曲|編曲|歌唱|(?:^|[\s/／、:：(（])(?:歌|唄)\s*[-‐－–—:：・は]")
SONG_Q = re.compile(r"「([^「」]{1,80})」|『([^『』]{1,80})』")      # 『』: a title's other quotes
ROLE = re.compile("|".join(re.escape(w) for w, _r in sorted(web.ROLE_WORDS, key=lambda wr: -len(wr[0]))))
ROLE_OF = dict(web.ROLE_WORDS)
# a credit: its label one role or several joined (作詞・歌 - X, 歌・作詞 - X, 編曲・歌 - X, ボーカル：X), one of them the
# singing; the name up to the next credit (X / 作曲 - …)
_CRED = r"(?:作詞|作曲|編曲|歌唱|歌|唄|ボーカル|ヴォーカル|[Vv]ocal|VOCAL)"
_SING = re.compile(r"歌|唄|ボーカル|ヴォーカル|[Vv]ocal|VOCAL")
ARTIST = [re.compile(r"(?:^|[、。\s（(/／])(" + _CRED + r"(?:[・･、]" + _CRED + r")*)\s*(?:[-‐－–—:：]|は)\s*"
                     r"((?:(?!\s/\s|／|\s*/\s*" + _CRED + r")[^、。\n])+)"),
          re.compile(r"([^、。\n「」:：;]{1,60}?)による(?:[^、。\n]{0,20}?)(?:テーマ|主題歌|挿入歌|イメージソング|エンディング|オープニング)"),
          re.compile(r"(?:テーマ|主題歌|挿入歌|ソング|曲|OP|ED)\s*[:：\-－]\s*([^「『:：、。\n]{1,40}?)\s*[「『]")]
NOT_NAME = re.compile(r"によって|異な|担当|各話|話数|ごと")
VERB_END = re.compile(r".*(?:された|した|ている|ていた|れる|れた)")
SPECIFIC = {"opening", "ending", "insert"}
BOLD = re.compile(r"『\s*'''\s*([^'『』\n]{2,80}?)\s*'''\s*』|'''\s*『\s*([^'『』\n]{2,80}?)\s*』\s*'''")


def artist_of(block: list[str]):
    for line in block:
        text = line.strip(" ;:*#|")
        for rx in ARTIST:
            m = rx.search(text)
            while m and rx is ARTIST[0] and not _SING.search(m.group(1)):      # 作詞 - X is not the singer
                m = rx.search(text, m.end(1))
            if m:
                name = m.group(2) if rx is ARTIST[0] else m.group(1)
                if rx is ARTIST[1]:      # Xによる…: the name after the last verb before it (…使用された氷無小雪)
                    v = VERB_END.match(name)
                    name = name[v.end():] if v else name
                name = name.strip(" 　・")
                if not name or NOT_NAME.search(name):
                    continue
                return name
    return ""


def role_of(head_path: list[str], block: list[str]) -> str:
    """The deepest heading's role where it names one of OP / ED / insert (a heading classes every entry under it;
    a role word in an entry may be another song's: 「OPと同じ楽曲」), else the entry's first role word, else the
    nearest heading's (主題歌: theme)."""
    for h in reversed(head_path):
        named = {ROLE_OF[m.group(0)] for m in ROLE.finditer(h)}
        if named:
            if len(named) == 1 and named <= SPECIFIC:      # OP・ED names two: the entries say which
                return named.pop()
            break
    m = ROLE.search(" ".join(block))
    if m:
        return ROLE_OF[m.group(0)]
    for h in reversed(head_path):
        m = ROLE.search(h)
        if m:
            return ROLE_OF[m.group(0)]
    return ""


def section_works(wikitext: str) -> list:
    """Each heading's own work, in the headings' order: the bold title its first paragraph opens with (a section on an
    adaptation names it so: == テレビアニメ == 『'''てつりょー!meet with 鉄道むすめ'''』が…), else None."""
    out = []
    lines = wikitext[:web.MAX_PAGE_CHARS].split("\n")
    for i, line in enumerate(lines):
        hm = HEAD.match(line.strip())
        if not hm:
            continue
        text = web._plain(hm.group(2))[0].strip()
        work = None
        for nxt in lines[i + 1:i + 6]:
            t = nxt.strip()
            if not t or t.startswith(("{{", "[[ファイル", "[[File", "[[画像", "<!--")):
                continue
            if HEAD.match(t) or t[0] in ";*#:|":
                break
            m = BOLD.search(t[:200])
            work = (m.group(1) or m.group(2)).strip() if m else None
            if work and "[[#" in work:      # a link to another section of the page: another work's
                work = None
            elif work:
                work = re.sub(r"\[\[(?:[^\]|]*\|)?([^\]]*)\]\]", r"\1", work).strip()
            break
        out.append((text, work))
    return out


def rows_of(title: str, wikitext: str) -> list[dict]:
    lines = web._plain(wikitext)[0].split("\n")
    sub = section_works(wikitext)
    n_head = -1
    heads: list[tuple[int, str, object]] = []
    theme_level = None
    strict = False
    out = []
    for i, line in enumerate(lines):
        s = line.strip()
        m = HEAD.match(s)
        if m:
            lvl = len(m.group(1))
            # the raw heading of the same text, in order (a heading the plain text lost is skipped over)
            own = None
            for k in range(n_head + 1, len(sub)):
                if sub[k][0] == m.group(2).strip():
                    n_head, own = k, sub[k][1]
                    break
            heads = [h for h in heads if h[0] < lvl] + [(lvl, m.group(2), own if own and own != title else None)]
            if theme_level and lvl <= theme_level:
                theme_level = None
            if theme_level is None and (THEME_HEAD.search(m.group(2)) or MORE_HEAD.search(m.group(2))):
                theme_level = lvl
                strict = not THEME_HEAD.search(m.group(2))
            continue
        # a nested label (:; / ::;) is an entry as a label is: a season's or a role's songs under it
        if theme_level is None or not s or not (s[0] in ";*#|" or web._mark(s).endswith(";")):
            continue
        s = s.lstrip(":") if s.startswith(":") else s
        if any(NOT_SONGS.search(h[1]) for h in heads):
            continue
        block = web._entry(lines, i)
        # a song's entry carries its credits (作詞 / 作曲 / 歌 ...), a role word or "Xによる": a label of a season, a
        # platform or an episode (; 第2期, ; PS3版) and running text (「スポッ」) carry none
        joined = " ".join(block)
        if not (CREDIT.search(joined) or ROLE.search(joined) or "による" in joined):
            continue
        q = SONG_Q.search(s)
        if q and "。" in s[:q.start()]:      # an entry names its song first: 「…」 after a sentence is running text
            continue
        # 『』 is the quote of a work's title: a song's only where it stands as the entry's name, alone or right after
        # its role (; エンディングテーマ『…』), not in a line's text (本曲は過去にアニメ『…』)
        if q and q.group(2) is not None:
            before = re.sub(r"[;*#|:：\s]+", "", s[:q.start()])
            if before and not ROLE.search(before[-12:]) or before and not re.search(r"(?:テーマ|主題歌|挿入歌|ソング|曲)$", before):
                continue
        if strict and not (q and q.group(1) is not None):
            continue
        if q:
            song = (q.group(1) or q.group(2)).strip()
        elif s.startswith(";"):
            song = s.lstrip(";").strip()
            if not song or len(song) > 80 or ROLE.search(song) or CREDIT.match(song.lstrip(":*# ")) \
                    or song.startswith(":") or not CREDIT.search(" ".join(block[1:])):
                continue      # a label alone is a song only where the lines under it credit it
        else:
            continue
        if not song.strip("「」 "):
            continue
        own_work = next((h[2] for h in reversed(heads) if h[2]), None)
        out.append({"song": song, "artist": artist_of(block), "role": role_of([h[1] for h in heads], block),
                    "work": own_work or web.listed_work(title), "own": own_work, "title": title})
    return out


def table(db: Path, out: Path, limit=None) -> None:
    store = PageStore(db)
    con = store.con
    # the categories' answers (action=query, prop=categories) for web.page_category: no request is sent
    api = web.Wikimedia(lambda _url, params: store.query(params) if "titles" in params else {})
    cats: dict[str, object] = {}

    def category(page):
        if page not in cats:
            cats[page] = web.page_category(api, page)
        return cats[page]

    t0 = time.monotonic()
    n_pages = n_work = n_rows = 0
    dated: dict[tuple[str, str], str] = {}      # (page, category) -> its date, read once
    tmp = out.with_name(out.name + ".tmp")      # the table replaced whole at the end: never seen half written
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        w.writerow(COLUMNS)
        for title, text in con.execute("SELECT title, text FROM page WHERE ns = 0"):
            n_pages += 1
            if limit and n_pages > limit:
                break
            if n_pages % 200000 == 0:
                print(f"{n_pages} pages, {n_work} work pages with a theme section, {n_rows} rows, "
                      f"{time.monotonic() - t0:.0f} s", flush=True)
            if "主題歌" not in text and "テーマ" not in text:
                continue
            if not any(web._WORK_CATEGORY.search(c.strip()) for c in CAT.findall(text)):
                continue
            rows = rows_of(title, text)
            if not rows:
                continue
            n_work += 1
            for r in rows:
                page = title
                if r["own"]:      # a section's own work: its own page where it has one that is a work's
                    p, txt = store.resolve(r["own"])
                    if txt is not None and category(p):
                        page = p
                cat = category(page)
                if cat is None:      # a page of the categories' words that page_category takes for no work's
                    continue
                if (page, cat) not in dated:
                    date = work_date(store, page, cat)
                    dated[(page, cat)] = date.text() if date else ""
                w.writerow([" ".join(str(r[k]).split()) for k in ("song", "artist", "role", "work")]
                           + [page, cat, dated[(page, cat)]])
                n_rows += 1
    os.replace(tmp, out)
    print(f"done: {n_pages} pages, {n_work} work pages, {n_rows} rows, {time.monotonic() - t0:.0f} s -> {out}")


# ---- when a work first aired or came out (core.tieups.work_dates: the web lookup reads its pages alike)

def work_date(store: PageStore, page: str, category: str) -> tieup.WorkDate | None:
    """When the work of a page first aired or came out (work_dates.date_of), read on its page and its adaptations'
    own (work_dates.companions), redirects followed."""
    title, text = store.resolve(page)
    if text is None:
        return None
    texts = [text]
    for other in work_dates.companions(title, category):
        resolved, more = store.resolve(other)
        if more is not None and resolved != title:
            texts.append(more)
    return work_dates.date_of(texts, category)


def dates(db: Path, out: Path) -> None:
    """The table's date column from the store: each (page, category) once; the other columns as they are."""
    store = PageStore(db)
    with open(out, encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f, delimiter="\t"))
    t0 = time.monotonic()
    known: dict[tuple[str, str], str] = {}
    for r in rows:
        key = (r["page"], r["category"])
        if key not in known:
            date = work_date(store, r["page"], r["category"])
            known[key] = date.text() if date else ""
        r["date"] = known[key]
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", lineterminator="\n", quoting=csv.QUOTE_MINIMAL)
        w.writerow(COLUMNS)
        for r in rows:
            w.writerow([r.get(c, "") for c in COLUMNS])
    os.replace(tmp, out)
    dated = [v for v in known.values() if v]
    print(f"done: {len(known)} works, {len(dated)} dated ({sum(v.count('/') == 2 for v in dated)} to the day, "
          f"{sum(v.count('/') == 1 for v in dated)} to the month), {time.monotonic() - t0:.0f} s -> {out}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=("store", "table", "dates"))
    ap.add_argument("--dump", type=Path)
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    if a.step == "store":
        if not a.dump:
            ap.error("store needs --dump")
        store(a.dump, a.db)
    elif a.step == "table":
        table(a.db, a.out, a.limit)
    else:
        dates(a.db, a.out)


if __name__ == "__main__":
    main()
