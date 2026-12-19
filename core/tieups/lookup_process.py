"""The tie-up lookups as a worker process runs them (core.workflows.tieup_web): the theme song table, the web's pages,
the reader's model are read there, never in the GUI's process (their pure-Python reading held the GIL: the window
froze while a track was looked up). Module-level functions, their arguments and answers picklable; the library is
not opened here (its owner, in the GUI's process, gives the song and writes what comes back)."""
from __future__ import annotations

import urllib.parse
from dataclasses import replace
from typing import Optional

from core.tieups import offline
from core.tieups import web


def started() -> None:
    """A worker process's start: it ends with the app's process."""
    from system.process_worker import install_parent_watchdog
    install_parent_watchdog()


def sure_of(song: tuple[str, str, str], web_allowed: bool, names_allowed: bool = False) -> Optional[web.Candidate]:
    """A new track's sure tie-up: the theme song table's (its work's other languages' titles from Wikidata where
    ``names_allowed``), else (where ``web_allowed``) the web's; None: neither has one."""
    sure = offline.sure_of(song)
    if sure is not None and names_allowed:
        return named(web.shared(), [sure])[0]
    if sure is None and web_allowed:
        sure = web.sure_of(web.shared(), song)
    return sure


def local_candidates(song: tuple[str, str, str]) -> list:
    """Find Locally: the theme song table's candidates alone (nothing sent), the sure one marked."""
    return offline.candidates(*song)


def local_sure(songs: list) -> list:
    """Find Locally over several tracks: each song's ((title, artist, album)) sure tie-up in the table, or None."""
    return [offline.sure_of(song) for song in songs]


def candidates(song: tuple[str, str, str]) -> list:
    """Find on the Web: the table's candidates (their works' titles in other languages from Wikidata: the web is
    asked anyway), then the web's of the other works (by their Wikipedia page); the table's sure one the sure one
    where it has one."""
    title, artist, album = song
    api = web.shared()
    return merged(named(api, offline.candidates(title, artist, album)), web.lookup(api, title, artist, album=album))


def _page(c: web.Candidate) -> Optional[str]:
    url = next((u for name, u in c.work.urls if name == "Wikipedia"), None)
    return urllib.parse.unquote(url.split("/wiki/", 1)[1]).replace("_", " ") if url and "/wiki/" in url else None


def named(api, found: list) -> list:
    """The table's candidates with their works' titles in other languages and other names (Wikidata's, by the
    work's Japanese Wikipedia page: web._work_names; their requests together, web.prefetch_names), the table's
    Japanese title first; a candidate kept as it was where Wikidata cannot be asked (offline, refused)."""
    pages = [_page(c) for c in found]
    memo = web._Memo(api)
    try:
        web.prefetch_names(memo, [p for p in pages if p],     # the pages' texts only for a work the table has no date of
                           [None if c.work.date else c.work.category for c, p in zip(found, pages) if p])
    except Exception as exc:        # web.Busy too: the table's own titles kept, nothing waited for
        print(f"[Tie-ups] the works' names were not looked up: {exc}")
        return list(found)
    out = []
    for c, page in zip(found, pages):
        try:
            work = web._work_names(memo, page, c.work.category, dated=c.work.date is None) if page else None
        except Exception:
            work = None
        if work is not None and work.titles:
            work.titles[0] = c.work.titles[0] if c.work.titles else work.titles[0]
            work.category = c.work.category
            work.date = c.work.date or work.date        # the table's, read from the work's infobox; else Wikidata's
            c = replace(c, work=work)
        out.append(c)
    return out


def merged(table: list, found: list) -> list:
    if not table:
        return list(found)

    def page(c):
        return next((u for name, u in c.work.urls if name == "Wikipedia"), None)
    pages = {page(c) for c in table}
    sure = any(c.sure for c in table)
    return list(table) + [replace(c, sure=False) if sure and c.sure else c for c in found if page(c) not in pages]
