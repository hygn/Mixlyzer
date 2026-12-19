"""Tie-ups found without the network: the theme song table (assets/tieups/theme_songs.tsv, made from Japanese
Wikipedia's dump by training/theme_songs.py; CC BY-SA 4.0, assets/tieups/NOTICE.txt), read on the lookup's thread, once.
Nothing leaves the computer. In turn, each stage answering only what the ones before left:

  table   the song in the table by its name (web.queries' names, by reading.fine_key) with its artist (the row's
          artist naming one of the song's, or one of the song's naming the row's: web.found_in, no sound off); where
          no row of the name names a singer at all, every row of the name (the table cannot tell them apart by one)
  album   a work the album's name quotes (TVアニメ「X」キャラクターソングアルバム, 『X』WINNING LIVE 13) that is one of
          the table's works; its role the album's name's (web.album_role: a character song album's, or the song's own
          single's opening / ending / insert)
  singer  the one work (family: names equal, or one starting the other at 4 letters or more) the song's singers sing
          for in the table: at least 2 of its rows naming them (a singer's one theme song is no sign the singer is
          the work's), 1 for a character's credit (X (CV.Y)), whose songs are its work's

Sure: the table's one work, else the album's, else the singer's."""
from __future__ import annotations

import csv
import re
import threading
import unicodedata
from collections import defaultdict
from typing import Optional

from core.search import reading
from core.tieups import domain as tieup
from core.tieups import web
from system.resource_paths import resource_path

TABLE = "assets/tieups/theme_songs.tsv"
SINGER_ROWS = 2                  # the rows naming a singer before the singer is taken for the work's
CHARACTER = re.compile(r"[(（]\s*CV|CV\s*[.:：]")
QUOTED = re.compile(r"[「『｢“\"]([^」』｣”\"]{2,80})[」』｣”\"]")
PART = re.compile(r"\s*[(（][^)）]*[)）]")
RHYTHM_GAME_ROWS = 5   # a rhythm game's songs are mostly outside artists': its own unit has more rows than one of them
FILM = re.compile(r"^(?:映画|劇場版|劇場短編|劇場アニメ|劇場総集編)\s*")      # 映画 X, 劇場版 X, 劇場総集編 X: a film of the series X
JAPANESE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff]")      # kana or kanji
LETTERS = re.compile(r"[A-Za-z가-힣]")
HANGUL = re.compile(r"[가-힣]")
SPLIT = re.compile(r"\s*(?:,|、|，|&|＆|×|/|／|・| feat\.? | with )\s*")
_lock = threading.Lock()
_table: Optional["_Table"] = None


class _Table:
    def __init__(self, path: str):
        self.by_song: dict[str, list[dict]] = defaultdict(list)
        self.by_singer: dict[str, list[dict]] = defaultdict(list)
        self.by_work: dict[str, dict] = {}
        with open(path, encoding="utf-8", newline="") as f:
            for r in csv.DictReader(f, delimiter="\t", quoting=csv.QUOTE_MINIMAL):
                # by each name its title gives, read as a query's (web.song_names): a version's without its note
                # too (The Last Chance（莉央＆葵ver.）)
                for k in dict.fromkeys(reading.fine_key(n) for n in [r["song"], *web.song_names(r["song"])]):
                    if k:
                        self.by_song[k].append(r)
                for k in set(singers(r["artist"])):
                    self.by_singer[k].append(r)
                for name in (r["work"], r["page"]):
                    self.by_work.setdefault(key(name), r)


def table() -> _Table:
    global _table
    with _lock:
        if _table is None:
            _table = _Table(str(resource_path(TABLE)))
        return _table


def key(name: str) -> str:
    return tieup.name_key(re.sub(r"\s*\([^)]*\)$", "", name or ""))


def same(a: dict, b: dict) -> bool:
    """One work, or one of a family: the names (the work's, its page's) equal, or one starting the other at 4
    letters or more (a season, a film of the series: 映画 X with X)."""
    ka = {key(FILM.sub("", a[f])) for f in ("work", "page")} - {""}
    kb = {key(FILM.sub("", b[f])) for f in ("work", "page")} - {""}
    return any(x == y or (min(len(x), len(y)) >= 4 and (x.startswith(y) or y.startswith(x))) for x in ka for y in kb)


def singers(field: str) -> list[str]:
    """A credit's names: split at the credits' separators, each without its (CV: …) part."""
    out = []
    for a in SPLIT.split(field or ""):
        k = tieup.name_key(PART.sub("", a).strip())
        if len(k) >= 2:
            out.append(k)
    return out


def _distinct(rows: list[dict]) -> list[dict]:
    out: list[dict] = []
    for r in rows:
        if not any(key(r["page"]) == key(o["page"]) and key(r["work"]) == key(o["work"]) for o in out):
            out.append(r)
    return out


def by_table(title: str, artist: str, album: str = "") -> list[dict]:
    """The table's rows for the song: one per work."""
    songs, artists, _q = web.queries(title or "", artist or "", "")
    return _rows(title, songs, artists, album)[0]


def _rows(title: str, songs: list[str], artists: list[str], album: str) -> tuple[list[dict], bool]:
    """The table's rows for the song (one per work), and whether they were taken by its name alone (unknown_credit)."""
    t = table()
    named = list({id(r): r for s in songs for r in t.by_song.get(reading.fine_key(s), [])}.values())
    hits = [r for r in named if r["artist"] and _names(r, artists)]
    # a row naming no singer: the song of any singer, where none names the singer; beside a singer's row of the same
    # family (けいおん!'s song by no singer, its game's by the band: either may be the tie-up); where neither, a credit
    # telling none of the rows apart takes them by the song's name
    bare = [r for r in named if not r["artist"]]
    by_name = not hits and not bare and bool(named) and unknown_credit(title, artists, album, named)
    if by_name:
        hits = _one_family(named, songs)
    hits = hits + [r for r in bare if any(same(r, h) for h in hits)] if hits else bare
    # one family's rows: the ones naming the song's use (a film's ending) over the franchise's list of its songs
    used = [r for r in hits if r["role"]]
    if used and len(used) < len(hits) and all(same(r, used[0]) for r in hits):
        hits = used
    return _distinct(hits), by_name


def _names(row: dict, artists: list[str]) -> bool:
    """The row's singer is one of the credit's (web.found_in either way, no sound off)."""
    return any(web.found_in(a, [row["artist"]], similar=False) or web.found_in(row["artist"], [a], similar=False)
               for a in artists)


def unknown_credit(title: str, artists: list[str], album: str, named: list[dict]) -> bool:
    """The song's credit cannot tell the table's rows of its name apart: as the web's lookup reads it
    (web.credit_untold: none, a remix's, a bootleg's, a cover's), or a translated or romanized credit: in Hangul (the
    table writes no singer so), or in letters alone where every row writes its singers in Japanese, their (CV: …)
    aside (Sasaki Eri for 佐々木恵梨)."""
    if web.credit_untold(title, artists, album):
        return True
    if any(JAPANESE.search(a) for a in artists):
        return False
    if all(HANGUL.search(a) for a in artists):
        return True
    singers_named = [PART.sub("", r["artist"]) for r in named if r["artist"]]
    return bool(singers_named) and all(JAPANESE.search(s) and not LETTERS.search(s) for s in singers_named)


def _one_family(rows: list[dict], songs: list[str]) -> list[dict]:
    """Of a name's rows, a credit telling none apart: all of them where they are one work family, else the ones
    spelled as the title is (Jumping!! is not Jumping!) where those are; else all, none sure."""
    if all(same(r, rows[0]) for r in rows):
        return rows
    spelled = {unicodedata.normalize("NFKC", s).casefold().replace(" ", "") for s in songs}
    exact = [r for r in rows if unicodedata.normalize("NFKC", r["song"]).casefold().replace(" ", "") in spelled]
    if exact and all(same(r, exact[0]) for r in exact):
        return exact
    return rows


def by_album(album: str, songs: list[str] = ()) -> Optional[dict]:
    """The table's work the album's name quotes, else the one its name starts with (web.album_leads: ゆるゆり
    うた♪ソロ!06「…」)."""
    t = table()
    names = [m.group(1).strip() for m in QUOTED.finditer(album or "")] + web.album_leads(album or "", list(songs))
    for name in names:
        for cand in dict.fromkeys((name, unicodedata.normalize("NFKC", name))):
            row = t.by_work.get(key(cand))
            if row is not None:
                return row
    return None


def by_singer(artist: str) -> Optional[dict]:
    """The one work family the song's singers sing for in the table, its root work (the family's shortest name);
    a rhythm game's only for a character's credit or its own unit (RHYTHM_GAME_ROWS)."""
    rows = [r for k in singers(artist) for r in table().by_singer.get(k, [])]
    if not rows:
        return None
    families: list[list[dict]] = []
    for r in rows:
        for f in families:
            if same(f[0], r):
                f.append(r)
                break
        else:
            families.append([r])
    if len(families) != 1 or len(rows) < (1 if CHARACTER.search(artist or "") else SINGER_ROWS):
        return None
    root = min(families[0], key=lambda r: len(r["work"]))
    if root["category"] == "rhythm_game" and not CHARACTER.search(artist or "") and len(rows) < RHYTHM_GAME_ROWS:
        return None         # an outside artist's few songs in a rhythm game: their other songs are not the game's
    return root


def _candidate(row: dict, role: str, sure: bool, source: str) -> web.Candidate:
    page = row["page"]
    work = tieup.Work("", row["category"] or "other", [("ja-JP", row["work"] or re.sub(r"\s*\([^)]*\)$", "", page))],
                      [], [("Wikipedia", "https://ja.wikipedia.org/wiki/" + web.urllib.parse.quote(page.replace(" ", "_")))],
                      _date(row.get("date")))
    return web.Candidate(work, role or tieup.UNSPECIFIED, 0, "", source, 1, sure)


def _date(text) -> Optional[tieup.WorkDate]:
    """The row's date (when the work first aired or came out); none where it has none or it is no date."""
    try:
        return tieup.WorkDate.parse(text or "")
    except ValueError:
        return None


def _sure_alone(row: dict, artist: str, artists: list[str]) -> bool:
    """The table's one row for the song is its tie-up: it names the singer, or the title is a name of its own, or the
    singer sings for the row's work family. A row naming no singer takes any singer's song of the name, and a word of
    the dictionaries is the name of many songs (reading.common_word: ありがとう, another singer's is no film's); so is
    a row taken by its name alone, its singer not the credit's (unknown_credit: Memories by a DJ's bootleg)."""
    if (row["artist"] and _names(row, artists)) or not reading.common_word(row["song"]):
        return True
    return any(same(r, row) for k in singers(artist) for r in table().by_singer.get(k, []))


def candidates(title: str, artist: str = "", album: str = "") -> list[web.Candidate]:
    """The song's tie-ups the table gives, the sure one first (marked) where there is one; a row taken by the song's
    name alone gives way to the work the album names."""
    songs, artists, _q = web.queries(title or "", artist or "", "")
    rows, by_name = _rows(title, songs, artists, album)
    alone = len(rows) == 1 and _sure_alone(rows[0], artist, artists)
    a = by_album(album, songs) if not alone or by_name else None
    alone = alone and a is None
    out = [_candidate(r, r["role"], alone, "theme_songs") for r in rows]
    if not alone:
        if a is not None:
            out.insert(0, _candidate(a, web.album_role(album, songs), True, "album"))
        else:
            s = by_singer(artist)
            if s is not None:
                out.insert(0, _candidate(s, "", True, "singer"))
    return out


def sure_of(song: tuple[str, str, str]) -> Optional[web.Candidate]:
    """The sure tie-up the table gives for a song ((title, artist, album): core.library.jobs.song_of), or None."""
    title, artist, album = song
    return next((c for c in candidates(title, artist, album) if c.sure), None)
