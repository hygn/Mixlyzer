"""library.db's schema only grows: a library an earlier version made (commit 31be76a's schema, as its LibraryDB made it:
library_schema_31be76a.sql) opens without a migration, its tables given the columns declared since, its rows read as
they were; and a library a later version made (a column this one does not know) reads here too."""
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path

from core.library.db import LibraryDB
from core.library.records import STANDARD_COLUMNS, TrackRow

UID = "0f8fad5b-d9cb-469f-a165-70867728950e"
SCHEMA_31BE76A = Path(__file__).with_name("library_schema_31be76a.sql")


def columns(con: sqlite3.Connection) -> dict[str, list[str]]:
    tables = [name for (name,) in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;")]
    return {t: [row[1] for row in con.execute(f'PRAGMA table_info("{t}");')] for t in tables}


class LibrarySchemaTests(unittest.TestCase):
    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)

    def library(self, name: str) -> str:
        return os.path.join(self.dir.name, name)

    def test_an_earlier_versions_library_opens_and_grows(self):
        path = self.library("old.db")
        con = sqlite3.connect(path)
        con.executescript(SCHEMA_31BE76A.read_text(encoding="utf-8"))
        con.execute("INSERT INTO tracks(uid, path, title, artist, added_ts) VALUES(?, 'a.flac', 'T', 'A', 1);",
                    (UID,))
        con.commit()
        con.close()
        db = LibraryDB(path)
        db.connect()
        try:
            fresh = LibraryDB(self.library("new.db"))
            fresh.connect()
            try:
                self.assertEqual(columns(db.conn), columns(fresh.conn))     # every table as this version's
            finally:
                fresh.close()
            row = db.get_by_uid(UID)
            self.assertEqual((row.title, row.artist), ("T", "A"))
            self.assertTrue(all(getattr(row, c) is None for c in STANDARD_COLUMNS))   # not read yet
            db.upsert(TrackRow(uid=UID, path="a.flac", title="T", artist="A", added_ts=1, track_no=3, genre="Anime"))
            row = db.get_by_uid(UID)
            self.assertEqual((row.track_no, row.genre, row.album_artist), (3, "Anime", None))
        finally:
            db.close()
        db = LibraryDB(path)        # opened again: nothing more to add
        db.connect()
        db.close()

    def test_a_later_versions_column_is_left_out(self):
        path = self.library("later.db")
        db = LibraryDB(path)
        db.connect()
        db.conn.execute("ALTER TABLE tracks ADD COLUMN later_field TEXT DEFAULT 'x';")
        db.upsert(TrackRow(uid=UID, path="a.flac", title="T", added_ts=1))
        self.assertEqual(db.get_by_uid(UID).title, "T")
        self.assertEqual([t.uid for t in db.list_all()], [UID])
        db.close()


class ArtistKeysTests(unittest.TestCase):
    """Each track's artist keys (core.search.related.artist_keys) stored with its readings, made again when its
    artist changes and when the rules that made them are not the current ones (the library opened)."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.db = LibraryDB(os.path.join(self.dir.name, "library.db"))
        self.db.connect()
        self.addCleanup(self.db.close)

    def test_stored_with_the_track_and_made_again(self):
        from core.search import related
        self.db.upsert(TrackRow(uid=UID, path="a.flac", title="Song", artist="Singer A feat. Singer B", added_ts=1))
        self.assertEqual(self.db.artist_keys()[UID], related.artist_keys("Song", "Singer A feat. Singer B"))
        self.assertEqual(len(self.db.artist_keys()[UID]), 2)
        self.db.set_tags(UID, {"artist": "Singer C"})
        self.assertEqual(self.db.artist_keys()[UID], related.artist_keys("Song", "Singer C"))
        self.assertEqual(self.db.refresh_artist_keys(), 0)                  # all current
        self.db.conn.execute("UPDATE track_artist_keys SET rules = 'old', keys = '';")
        self.assertEqual(self.db.refresh_artist_keys(), 1)                  # made by other rules: made again
        self.assertEqual(self.db.artist_keys()[UID], related.artist_keys("Song", "Singer C"))
        self.db.delete_tracks([UID])
        self.assertEqual(self.db.artist_keys(), {})

    def test_made_again_when_the_names_kept_whole_change(self):
        """The list of names kept whole (the user's artist_names.tsv) is part of the rules: an edit of it makes the
        keys again at the next start."""
        from unittest import mock
        from core.search import related
        self.db.upsert(TrackRow(uid=UID, path="a.flac", title="Song", artist="Singer A & Singer B", added_ts=1))
        self.assertEqual(self.db.refresh_artist_keys(), 0)
        related.artist_keys_rules.cache_clear()
        self.addCleanup(related.artist_keys_rules.cache_clear)
        with mock.patch.object(related, "kept_names", return_value=("Singer A & Singer B",)):
            self.assertEqual(self.db.refresh_artist_keys(), 1)                  # the list changed: made again
            self.assertEqual(self.db.refresh_artist_keys(), 0)


class LoudnessTests(unittest.TestCase):
    """Each track's loudness in library.db (the library's Loudness column): unknown until written, kept by a row's
    update, -inf a silent track's; the stored analysis's value read as library.db holds it."""

    def setUp(self):
        self.dir = tempfile.TemporaryDirectory()
        self.addCleanup(self.dir.cleanup)
        self.db = LibraryDB(os.path.join(self.dir.name, "library.db"))
        self.db.connect()
        self.addCleanup(self.db.close)

    def test_unknown_until_written_and_kept(self):
        other = "1b4e28ba-2fa1-41d2-883f-0016d3cca427"
        self.db.upsert(TrackRow(uid=UID, path="a.flac", title="Song", added_ts=1))
        self.db.upsert(TrackRow(uid=other, path="b.flac", title="Quiet", added_ts=1))
        self.assertIsNone(self.db.get_by_uid(UID).loudness)
        self.assertEqual(self.db.tracks_without_loudness(), sorted([UID, other]))
        self.db.set_loudness({UID: -8.25, other: float("-inf")})
        self.assertEqual(self.db.tracks_without_loudness(), [])
        self.assertEqual(self.db.get_by_uid(UID).loudness, -8.25)
        self.assertEqual(self.db.get_by_uid(other).loudness, float("-inf"))
        self.db.upsert(TrackRow(uid=UID, path="a.flac", title="Song (TV size)", added_ts=1))     # the row updated
        self.assertEqual(self.db.get_by_uid(UID).loudness, -8.25)

    def test_the_stored_value(self):
        import numpy as np
        from core.analysis_library.stored import LOUDNESS, stored_loudness
        self.assertEqual(stored_loudness({LOUDNESS: np.array(-8.5)}), -8.5)
        self.assertEqual(stored_loudness({LOUDNESS: np.array(np.nan)}), float("-inf"))     # silent
        self.assertIsNone(stored_loudness({}))


if __name__ == "__main__":
    unittest.main()
