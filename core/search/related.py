"""The library's tracks related to the deck's track (the sources panel's Related Tracks): an artist they share, their
album, a tie-up's work. The Variants (core.search.variants) and the Mix Candidates (core.search.mixability) are the
others."""
from __future__ import annotations

from functools import lru_cache
import hashlib

from core.tieups.domain import name_key
from core.tieups.web import RULES, artist_names, kept_names, song_title

# the keys' own rules: raise it when name_key or artist_keys change
_KEYS_RULES = 1


@lru_cache(maxsize=1)
def artist_keys_rules() -> str:
    """What made the artist keys stored (library.db track_artist_keys), which are made again when it changes: the
    tie-up reader's rules (core.tieups.web.RULES: artist_names, song_title), the keys' own (_KEYS_RULES) and the names
    kept whole (web.kept_names: the shipped list and the user's artist_names.tsv, as read once a run)."""
    names = hashlib.sha256("\n".join(kept_names()).encode("utf-8")).hexdigest()[:16]
    return f"{RULES}.{_KEYS_RULES}.{names}"


def artist_keys(title: str, artist: str) -> frozenset[str]:
    """The artists a track credits, as two are compared (name_key): the artist field's names ("A feat. B", "A & B",
    a character's credit with its voice actor) and the title's featured ones (core.tieups.web)."""
    _song, featured = song_title(title or "")
    return frozenset(k for k in (name_key(n) for n in artist_names(artist or "", featured)) if k)


def album_key(album: str) -> str:
    """An album's name as two are compared ("" for none)."""
    return name_key(album)
