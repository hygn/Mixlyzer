"""Japanese Wikipedia without a request, for the tie-up reader's training (training.tieup_reader) and the theme song
table (training/theme_songs.py): the dump's page store and a search index of Wikipedia's own search dump, answering the
lookup's requests (core.tieups.web) as the API would. Nothing here sends a request: the training's pages are the
dumps' (a new song's search reproduced on the index, never asked of the site).

  the page store   pages-articles (https://dumps.wikimedia.org/jawiki/): title -> wikitext of the articles and the
                   categories' pages, title -> target of the redirects (SQLite, about 17 GB: training/theme_songs.py
                   store). Its categories as the API gives them: written in the page (templates' are not: the work
                   categories all are), the hidden ones left out.
  the search index CirrusSearch's own dump (https://dumps.wikimedia.org/other/cirrus_search_index/, jawiki_content,
                   one file a shard) as SQLite FTS5 files, one per shard (``index``: about 75 GB in all). The search:
                   CirrusSearch for a query with quotes (query_string syntax, FullTextQueryStringQueryBuilder): every
                   element must match (default operator AND), a quoted one as a phrase; scored per field with the
                   weights CirrusSearchWeights gives (title 20, redirect 15, category 8, heading 5, opening_text 3,
                   text 1, auxiliary_text 0.5), BM25 (FTS5's own), the classic rescore's log10(2 + incoming_links).
                   Not reproduced: the analyzer's tokens (an element matches as a run of the normalized words; a Latin
                   element held to word bounds, the others match inside a longer word), BM25's statistics per Lucene
                   shard and segment, the phrase rescore's small boost. On 1,467 cached real searches its first page
                   was the site's in 1,122.

    uv run python -m training.tieup_wiki index SHARD_FILE [SHARD_FILE ...] --out DIR
"""
from __future__ import annotations

import argparse
import bz2
import json
import math
import re
import sqlite3
import sys
import time
import unicodedata
from pathlib import Path

from core.tieups import web

# ---- the page store

CAT = re.compile(r"\[\[\s*(?:Category|カテゴリ)\s*:\s*([^\]|]+)", re.I)
HIDDEN = re.compile(r"__HIDDENCAT__|\{\{\s*(?:Hiddencat|隠しカテゴリ|Hidden category)", re.I)
# a disambiguation page's templates (the API's pageprops "disambiguation")
DISAMBIGUATION = re.compile(r"\{\{\s*(?:Aimai|曖昧さ回避|[^{}|\n]{0,20}の曖昧さ回避|Disambig|Dab)\s*[|}]", re.I)


def norm(title: str) -> str:
    """A title as MediaWiki stores it: spaces for underscores, its first letter in capitals."""
    t = title.replace("_", " ").strip()
    return t[:1].upper() + t[1:] if t else t


class PageStore:
    """The dump's page store (training/theme_songs.py store), read only."""

    def __init__(self, path: str | Path):
        self.con = sqlite3.connect(f"file:{Path(path).as_posix()}?mode=ro", uri=True, check_same_thread=False)
        self._hidden: dict[str, bool] = {}

    def resolve(self, title: str) -> tuple[str, str | None]:
        """The page's title and wikitext, redirects followed, or (title, None)."""
        t = norm(title)
        for _ in range(5):
            row = self.con.execute("SELECT text FROM page WHERE title = ?", (t,)).fetchone()
            if row:
                return t, row[0]
            r = self.con.execute("SELECT target FROM redirect WHERE title = ?", (t,)).fetchone()
            if not r:
                break
            t = norm(r[0])
        return t, None

    def hidden(self, category: str) -> bool:
        if category not in self._hidden:
            _t, text = self.resolve("Category:" + category)
            self._hidden[category] = bool(text and HIDDEN.search(text))
        return self._hidden[category]

    def categories(self, text: str) -> list[str]:
        out: list[str] = []
        for c in CAT.findall(text):
            c = norm(c.strip())
            if c not in out and not self.hidden(c):
                out.append(c)
        return out

    def query(self, params: dict) -> dict:
        """action=query with titles: each page's title or missing, its categories where prop asks them, its
        disambiguation mark where ppprop asks it, its text where it asks revisions; the redirects followed, listed as
        the API lists them."""
        props = params.get("prop", "")
        pages, moved = [], []
        for title in params["titles"].split("|"):
            t, text = self.resolve(title)
            if t != title:
                moved.append({"from": title, "to": t})
            if text is None:
                pages.append({"title": t, "missing": True})
                continue
            p: dict = {"title": t}
            if "categories" in props:
                p["categories"] = [{"title": "Category:" + c} for c in self.categories(text)]
            if "pageprops" in props:
                p["pageprops"] = {"disambiguation": ""} if params.get("ppprop") == "disambiguation" \
                    and DISAMBIGUATION.search(text) else {}
            if "revisions" in props:
                p["revisions"] = [{"slots": {"main": {"content": text}}}]
            pages.append(p)
        return {"query": {"pages": pages, **({"redirects": moved} if moved else {})}}


# ---- the search index

WORD = re.compile(r"\w+")
FIELDS = ("t", "r", "c", "h", "o", "x", "a")
WEIGHTS = (20.0, 15.0, 8.0, 5.0, 3.0, 1.0, 0.5)
CHECK = 50       # the best pages checked for a Latin element's word bounds before the first ones are taken


def text_key(s: str) -> str:
    """Text as the search's analysis has it in effect: NFKC, case folded, its words joined by one space."""
    return " ".join(WORD.findall(unicodedata.normalize("NFKC", s).casefold()))


def index(shard: Path, out: Path) -> None:
    """One shard of CirrusSearch's dump (jawiki_content-DATE-NNNNN.json.bz2) as an FTS5 file (trigrams, positions):
    each article's fields as the index holds them, and its incoming links."""
    tmp = out.with_suffix(".tmp")
    tmp.unlink(missing_ok=True)
    db = sqlite3.connect(tmp)
    db.execute("PRAGMA journal_mode=OFF")
    db.execute("PRAGMA synchronous=OFF")
    db.execute(f"CREATE VIRTUAL TABLE f USING fts5({', '.join(FIELDS)}, tokenize='trigram')")
    db.execute("CREATE TABLE m (id INTEGER PRIMARY KEY, title TEXT, links INTEGER, ns INTEGER)")
    t0 = time.monotonic()
    n = 0
    batch_f, batch_m = [], []

    def flush():
        db.executemany(f"INSERT INTO f(rowid, {', '.join(FIELDS)}) VALUES (?,?,?,?,?,?,?,?)", batch_f)
        db.executemany("INSERT INTO m VALUES (?,?,?,?)", batch_m)
        db.commit()
        batch_f.clear()
        batch_m.clear()
    with bz2.open(shard, "rt", encoding="utf-8") as fh:
        for line in fh:
            if line.startswith('{"index"'):
                continue
            d = json.loads(line)
            if d.get("namespace") != 0:
                continue
            n += 1
            redirects = " | ".join(text_key(r["title"]) for r in d.get("redirect") or [] if r.get("namespace") == 0)
            batch_m.append((d["page_id"], d["title"], d.get("incoming_links") or 0, 0))
            batch_f.append((d["page_id"], text_key(d["title"]), redirects,
                            " | ".join(map(text_key, d.get("category") or [])),
                            " | ".join(map(text_key, d.get("heading") or [])), text_key(d.get("opening_text") or ""),
                            text_key(d.get("text") or ""), " | ".join(map(text_key, d.get("auxiliary_text") or []))))
            if len(batch_f) >= 2000:
                flush()
                if n % 20000 == 0:
                    print(f"{shard.name}: {n} pages, {time.monotonic() - t0:.0f} s", flush=True)
    flush()
    db.execute("INSERT INTO f(f) VALUES ('optimize')")
    db.execute("CREATE INDEX m_title ON m(title)")
    db.commit()
    db.close()
    tmp.rename(out)
    print(f"{shard.name}: {n} pages, {time.monotonic() - t0:.0f} s", flush=True)


class Search:
    """list=search on the index's files (``index``: the full_NNNNN.db of a folder, one a shard)."""

    def __init__(self, folder: str | Path):
        self.dbs = [sqlite3.connect(f"file:{p.as_posix()}?mode=ro", uri=True, check_same_thread=False)
                    for p in sorted(Path(folder).glob("full_*.db"))]
        if not self.dbs:
            raise ValueError(f"no search index in {folder} (python -m training.tieup_wiki index)")

    @staticmethod
    def elements(q: str) -> list[str]:
        """The query's elements: each quoted phrase, each bare word; normalized."""
        out = [text_key(m) for m in re.findall(r'"([^"]*)"', q)]
        out += [text_key(w) for w in re.sub(r'"[^"]*"', " ", q).split()]
        return [e for e in out if e]

    @staticmethod
    def _latin_ok(text: str, e: str) -> bool:
        """The element stands in the text where a Latin letter or digit at its edge is not inside a longer word."""
        lat_start = e[0].isascii() and e[0].isalnum()
        lat_end = e[-1].isascii() and e[-1].isalnum()
        i = text.find(e)
        while i >= 0:
            j = i + len(e)
            if (not lat_start or i == 0 or not (text[i - 1].isascii() and text[i - 1].isalnum())) and \
                    (not lat_end or j == len(text) or not (text[j].isascii() and text[j].isalnum())):
                return True
            i = text.find(e, i + 1)
        return False

    def search(self, q: str, limit: int) -> list[str]:
        """The titles of the query's first ``limit`` pages."""
        elems = self.elements(q)
        if not elems:
            return []
        long_ = [e for e in elems if len(e) >= 3]
        short = [e for e in elems if len(e) < 3]
        rows = []      # (score, title, rowid, db)
        for c in self.dbs:
            if long_:
                where = "f MATCH ?"
                args = [" AND ".join('"' + e.replace('"', '""') + '"' for e in long_)]
                for e in short:      # a short element (め, 空): any field holding it (trigrams take 3 letters)
                    where += " AND (" + " OR ".join(f"instr({col}, ?) > 0" for col in FIELDS) + ")"
                    args += [e] * len(FIELDS)
                found = c.execute(f"SELECT f.rowid, m.title, m.links, bm25(f, {', '.join(map(str, WEIGHTS))}) "
                                  f"FROM f JOIN m ON m.id = f.rowid WHERE {where}", args).fetchall()
            else:      # only short elements: the pages titled so
                found = [(rid, title, links, -1.0) for rid, title, links in c.execute(
                    "SELECT id, title, links FROM m WHERE " + " OR ".join("title = ? OR title LIKE ?" for _ in short),
                    [v for e in short for v in (e, f"{e} (%")])]
            for rid, title, links, bm in found:
                rows.append((-bm * math.log10(2 + (links or 0)), title, rid, c))
        rows.sort(key=lambda v: -v[0])
        latin = [e for e in elems if (e[0].isascii() and e[0].isalnum()) or (e[-1].isascii() and e[-1].isalnum())]
        out = []
        for _s, title, rid, c in rows[:CHECK if latin else limit]:
            if latin:
                fields = c.execute(f"SELECT {', '.join(FIELDS)} FROM f WHERE rowid = ?", (rid,)).fetchone()
                if not all(any(self._latin_ok(f or "", e) for f in fields) for e in latin):
                    continue
            out.append(title)
            if len(out) >= limit:
                break
        return out


class LocalWikimedia:
    """``fetch`` (url, params) -> the answer core.tieups.web.Wikimedia(fetch) reads, from the dumps: the pages'
    texts, categories and disambiguation marks, searches (with their pages' texts); Wikidata has nothing here (a
    work's names in other languages are not what the training reads)."""

    def __init__(self, store: str | Path, search_index: str | Path):
        self.store = PageStore(store)
        self.index = Search(search_index)

    def text(self, title: str) -> tuple[str, str | None]:
        return self.store.resolve(title)

    def fetch(self, url: str, params: dict) -> dict:
        if url != web.WIKIPEDIA:
            return {}
        if params.get("action") == "parse":
            t, text = self.text(params["page"])
            return {"parse": {"title": t, "wikitext": text}} if text is not None else \
                {"error": {"code": "missingtitle"}}
        if params.get("generator") == "search":
            pages = []
            for i, title in enumerate(self.index.search(params["gsrsearch"], int(params.get("gsrlimit", 10))), 1):
                _t, text = self.text(title)
                pages.append({"title": title, "index": i,
                              **({"revisions": [{"slots": {"main": {"content": text}}}]} if text is not None else {})})
            return {"query": {"pages": pages}}
        if params.get("list") == "search":
            return {"query": {"search": [{"ns": 0, "title": t} for t in
                                         self.index.search(params["srsearch"], int(params.get("srlimit", 10)))]}}
        if params.get("action") == "query" and "titles" in params:
            return self.store.query(params)
        return {}

    def api(self) -> web.Wikimedia:
        return web.Wikimedia(self.fetch)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m training.tieup_wiki", description=__doc__.split("\n\n")[0])
    sub = ap.add_subparsers(dest="step", required=True)
    p = sub.add_parser("index", help="CirrusSearch dump shards as the search index's files")
    p.add_argument("shards", nargs="+", type=Path)
    p.add_argument("--out", type=Path, required=True)
    args = ap.parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    for shard in args.shards:
        index(shard, args.out / ("full_" + shard.name.split(".")[0].rsplit("-", 1)[-1] + ".db"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
