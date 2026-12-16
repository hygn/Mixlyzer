"""Every tagged release's own library (release_libraries_data/, made by the release's code: release_libraries.py)
migrated to this version: its tracks, their edits and their marks kept as the release stored them, the overview
measured where the audio is there, a track whose file is gone kept, and what was replaced kept in the backups."""
import os
import sqlite3
import sys
import tempfile
import unittest

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np
from PySide6.QtWidgets import QApplication

import release_libraries
from core.analysis_library.store import FeatureNPZStore
from core.analysis_library.stored import StoredAnalysis
from core.library.version import CURRENT_LIBRARY_VERSION, read_library_version
from migration import chain, process
from migration.status import State, inspect
from migration.versions.v0_1_0 import form as form_0_1_0

APP = QApplication.instance() or QApplication([])


def _v0_1_0_tracks(lib: str) -> dict[str, tuple]:
    """uid -> (file name, title, artist, album, rating, comment, its stored analysis), as v0.1.0 kept them."""
    con = sqlite3.connect(os.path.join(lib, "library.db"))
    try:
        rows = con.execute("SELECT uid, path, title, artist, album, rating, comment FROM tracks").fetchall()
    finally:
        con.close()
    return {uid: (os.path.basename(path), title, artist, album, rating, comment,
                  form_0_1_0.read_analysis(form_0_1_0.analysis_file(lib, uid)))
            for uid, path, title, artist, album, rating, comment in rows}


class ReleaseLibraryTests(unittest.TestCase):
    def test_each_release_has_its_library(self):
        for version in release_libraries.RELEASES.values():
            self.assertTrue(os.path.isfile(os.path.join(release_libraries.DATA, version, "library.db")), version)

    def test_v0_1_0_library_migrated(self):
        with tempfile.TemporaryDirectory() as tmp:
            lib, _ = release_libraries.prepare(tmp, "0.1.0")
            before = _v0_1_0_tracks(lib)
            self.assertEqual(len(before), len(release_libraries.SONGS))
            self.assertIs(inspect(lib).state, State.MIGRATE)

            summary = process.run(lib, lambda _fraction, _text: None)

            self.assertEqual((summary.source, summary.target), ("0.1.0", CURRENT_LIBRARY_VERSION))
            self.assertEqual(read_library_version(lib), CURRENT_LIBRARY_VERSION)
            self.assertIs(inspect(lib).state, State.CURRENT)
            self.assertEqual(summary.steps[-1][2].converted, len(before))
            self.assertEqual((summary.finish.overviews, summary.finish.without_overview), (len(before) - 1, 1))
            con = sqlite3.connect(os.path.join(lib, "library.db"))
            try:
                rows = {r[0]: r[1:] for r in con.execute(
                    "SELECT uid, path, title, artist, album, rating, comment FROM tracks")}
            finally:
                con.close()
            self.assertEqual(set(rows), set(before))
            store = FeatureNPZStore(lib)
            for uid, (name, title, artist, album, rating, comment, old) in before.items():
                self.assertEqual(rows[uid][1:], (title, artist, album, rating, comment))
                self.assertEqual(os.path.basename(rows[uid][0]), name)
                a = StoredAnalysis.from_arrays(store.load(uid))
                np.testing.assert_allclose(a.beats, old.beats)
                np.testing.assert_allclose(a.tempo_segments[:, :3], old.tempo_rows[:, :3], rtol=1e-6)
                np.testing.assert_allclose(a.key_segments, old.key_rows)
                # every JumpCUE point the release stored is a cue of the migrated track
                old_points = {round(c.point, 3) for pair in old.jump_pairs for c in pair}
                new_points = {round(c.point, 3) for g in a.jump_cues for c in g.cues}
                self.assertEqual(new_points, old_points)
                gone = name == release_libraries.GONE
                self.assertEqual(a.wave is None, gone)
                self.assertEqual(a.loudness_lufs is None, gone)
                kept = os.path.join(lib, chain.BACKUP_FOLDER, "0.1.0", f"{uid}.npz")
                self.assertTrue(os.path.isfile(kept))
            self.assertTrue(os.path.isfile(os.path.join(lib, chain.BACKUP_FOLDER, "0.1.0", "library.db")))
            # the edit v0.1.0 made is kept
            self.assertIn((4, "edited"), [(r[4], r[5]) for r in rows.values()])


if __name__ == "__main__":
    unittest.main()
