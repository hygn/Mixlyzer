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


if __name__ == "__main__":
    unittest.main()
