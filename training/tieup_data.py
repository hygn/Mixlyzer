"""The tie-up reader's training data (training.tieup_reader runs these steps), from the dumps and the library alone:
no request is sent (training.tieup_wiki).

  corpus    the pretraining's text: Japanese Wikipedia's articles on music, anime, games and the like (the dump, CC
            BY-SA; two of TOPIC's words in their first 20,000 characters), flattened as the lookup reads a page
            (web._plain), one paragraph a line, and the Media Arts Database's records (MADB's JSON-LD files, free
            reuse; for the pretraining only) as lines. No example's label is in it (masked characters only).
  examples  the reader's examples: each library track with tie-ups, its pages as the app's lookup gathers them for
            the reader (web.reader_pages: the song's own pages, every search's first pages; on the dumps) and their
            sentences naming the song as the app reads them (chooser.sentences; without its artist check, applied by
            the chooser's fit: the reader learns from every page's sentences); a span is right where its name or
            its link's page is one of the track's tie-up works' names or Wikipedia pages (domain.name_key, a page's
            parenthesis aside). Each track in one of FOLDS folds by its song (its Variants group: a song's versions
            on one side of a held-out split).
"""
from __future__ import annotations

import bz2
import glob
import hashlib
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from core.tieups import chooser, domain, web

FOLDS = 5
TOPIC = re.compile(r"主題歌|オープニングテーマ|エンディングテーマ|挿入歌|イメージソング|キャラクターソング|"
                   r"テレビアニメ|アニメ映画|ゲームソフト|コンピュータゲーム|音楽ゲーム|シングル|アルバム|声優|楽曲|"
                   r"アイドル|同人|ボーカロイド|VOCALOID|VTuber|ドラマ")
PER_PAGE = 30000         # characters of a page's flattened text kept


def _madb_lines(folder: Path):
    for f in sorted(glob.glob(str(folder / "madb_*.json"))):
        with open(f, encoding="utf-8") as fh:
            graph = json.load(fh).get("@graph", [])
        for x in graph:
            def val(k):
                v = x.get(k)
                if isinstance(v, list):
                    v = " ".join(i if isinstance(i, str) else i.get("@value", "") for i in v)
                return v if isinstance(v, str) else ""
            name = val("schema:name") or x.get("rdfs:label", "")
            parts = [f"『{name}』", val("schema:genre"), val("schema:datePublished")]
            for k, lab in (("schema:track", "主題歌"), ("schema:contributor", "スタッフ"), ("schema:actor", "出演"),
                           ("schema:creator", "原作"), ("schema:productionCompany", "制作"),
                           ("schema:publisher", "発売"), ("schema:alternateName", "別名")):
                if val(k):
                    parts.append(f"{lab}：{val(k)}")
            line = " ".join(p for p in parts if p)
            if len(line) > 20:
                yield line


def corpus(dump: Path, out: Path, madb: Path | None = None) -> None:
    """corpus.txt: MADB's records (where given), then the dump's topic articles' paragraphs."""
    t0 = time.monotonic()
    n_pages = n_kept = n_chars = 0
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        if madb is not None:
            for line in _madb_lines(madb):
                fh.write(line.replace("\n", " ") + "\n")
                n_chars += len(line)
            print(f"MADB: {n_chars / 1e6:.1f} M characters", flush=True)
        with bz2.open(dump, "rb") as f:
            ns = None
            for _ev, el in ET.iterparse(f, events=("end",)):
                if not el.tag.endswith("}page"):
                    continue
                ns = ns or el.tag[:-4]
                n_pages += 1
                if el.findtext(f"{ns}ns") == "0" and el.find(f"{ns}redirect") is None:
                    text = el.findtext(f"{ns}revision/{ns}text") or ""
                    if len(TOPIC.findall(text[:20000])) >= 2:
                        plain = web._plain(text)[0][:PER_PAGE]
                        for para in re.split(r"\n\s*\n", plain):
                            para = re.sub(r"[ \t]*\n[ \t]*", " ⏎ ", para.strip())
                            if len(para) >= 20:
                                fh.write(para + "\n")
                                n_chars += len(para)
                        n_kept += 1
                el.clear()
                if n_pages % 100000 == 0:
                    print(f"{n_pages} pages, {n_kept} kept, {n_chars / 1e6:.0f} M characters, "
                          f"{time.monotonic() - t0:.0f} s", flush=True)
    tmp.replace(out)
    print(f"corpus: {n_pages} pages, {n_kept} kept, {n_chars / 1e6:.0f} M characters -> {out}")


def work_key(name: str) -> str:
    return domain.name_key(re.sub(r"\s*\([^)]*\)$", "", name or ""))


def _gold(tieups) -> set[str]:
    """The keys of a track's tie-up works: every name, and each Japanese Wikipedia page (its parenthesis aside)."""
    keys = set()
    for t in tieups:
        w = t.work
        names = [n for _l, n in w.titles] + [a[-1] for a in w.aliases]
        for _name, url in w.urls:
            m = re.match(r"https://ja\.wikipedia\.org/wiki/(.+)", url)
            if m:
                names.append(urllib.parse.unquote(m.group(1)).replace("_", " "))
        keys |= {work_key(n) for n in names}
    return {k for k in keys if k}


def library_songs(libpath: str) -> list[dict]:
    """The library's tracks with tie-ups, read by its owner: uid, title, artist, album, the keys of their works
    (``gold``) and the fold of their song."""
    from core.library import jobs
    from core.library.service import LibraryService
    if not (Path(libpath) / "library.db").is_file():
        raise ValueError(f"no library at {libpath}")
    library = LibraryService(libpath)

    def read() -> list[dict]:
        song = {uid: group[0] for group in library.call(jobs.song_versions) for uid in group}
        out = []
        for row in library.call(jobs.all_tracks):
            gold = _gold(library.call(jobs.track_tieups, row.uid))
            if gold:
                group = song.get(row.uid, row.uid)
                out.append({"uid": row.uid, "title": row.title or "", "artist": row.artist or "",
                            "album": row.album or "", "gold": sorted(gold),
                            "fold": int(hashlib.md5(group.encode()).hexdigest(), 16) % FOLDS})
        return out
    try:
        with ThreadPoolExecutor(1) as pool:       # LibraryService.call waits: never on the main thread
            return pool.submit(read).result()
    finally:
        library.close()


def examples(songs: list[dict], api: web.Wikimedia, out: Path) -> dict:
    """examples.jsonl: each song's sentences with their spans labelled (``label``), its uid, fold and name."""
    t0 = time.monotonic()
    n_examples = n_right = n_found = 0
    tmp = out.with_name(out.name + ".tmp")
    with open(tmp, "w", encoding="utf-8") as fh:
        for i, s in enumerate(songs, 1):
            pages, names = web.reader_pages(api, s["title"], s["artist"], s["album"])
            if not names:
                continue
            gold = set(s["gold"])
            found = False
            for x in chooser.sentences(pages, names, s["album"], artist_check=False):
                for sp in x["spans"]:
                    sp["label"] = bool({work_key(sp["work"]), work_key(sp.get("name", ""))} & gold)
                    found = found or sp["label"]
                    n_right += sp["label"]
                fh.write(json.dumps({"uid": s["uid"], "fold": s["fold"], "song": names[0], **x},
                                    ensure_ascii=False) + "\n")
                n_examples += 1
            n_found += found
            if i % 20 == 0:
                print(f"{i} / {len(songs)} songs, {n_examples} sentences, {time.monotonic() - t0:.0f} s", flush=True)
    tmp.replace(out)
    report = {"songs": len(songs), "songs_with_a_right_span": n_found, "sentences": n_examples,
              "right_spans": n_right}
    print(f"examples: {report} -> {out}")
    return report
