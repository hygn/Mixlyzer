"""The library migration (migration/): what a folder is to the app, a v0.1.0 library brought to this version in a
process of its own (marks kept, the overview measured from the audio, what it replaced kept), a run cut short going
on, the versions' packages fixed snapshots importing no app code, and a new folder made a library of this version
before anything writes there. Synthetic libraries in temporary folders only."""
import ast
import os
import sqlite3
import tempfile
import unittest
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import soundfile
from PySide6.QtWidgets import QApplication

from core.analysis_library.store import FeatureNPZStore
from core.analysis_library.stored import SCHEMA, StoredAnalysis
from core.library.version import CURRENT_LIBRARY_VERSION, LibraryVersionError, check_current, \
    prepare_new_library, read_library_version, write_library_version
from migration import chain, process
from migration.status import State, inspect, parse_version
from migration.step import StepContext
from migration.versions.v0_7_0 import upgrade as upgrade_0_7_0

APP = QApplication.instance() or QApplication([])
ROOT = Path(__file__).resolve().parents[1]

V0_1_0_TRACKS = """
CREATE TABLE tracks (
    path TEXT PRIMARY KEY, uid TEXT, title TEXT NOT NULL DEFAULT '', artist TEXT DEFAULT '', album TEXT DEFAULT '',
    bpm REAL, key INTEGER, duration REAL, rating INTEGER DEFAULT 0, added_ts INTEGER NOT NULL,
    comment TEXT DEFAULT '', file_mtime REAL DEFAULT 0, file_size INTEGER DEFAULT 0)
"""


def _v0_1_0_npz(path: str, duration: float = 20.0) -> None:
    """A stored analysis as v0.1.0 wrote it: a steady 120 BPM grid, two keys, two JumpCUE pairs sharing a cue."""
    beats = np.arange(0.0, duration, 0.5)
    pairs = {"forward_label": ["A", "C"], "forward_start": [1.0, 3.0], "forward_end": [2.0, 4.0],
             "forward_point": [2.0, 4.0], "backward_label": ["B", "D"], "backward_start": [9.0, 9.0],
             "backward_end": [10.0, 10.0], "backward_point": [10.0, 10.0]}
    np.savez_compressed(
        path, beats_time_sec=beats, bpm_hop=np.int64(128), chroma_hop=np.int64(512), duration_sec=np.float64(duration),
        sr=np.int64(22050), tempo_global=np.float64(120.0), timesignature=np.int64(4),
        tempo_segments=np.asarray([[0.0, duration, 120.0, 0.0]], np.float32),
        key_segments=np.asarray([[4.0, 0.0, 0.0, 10.0], [9.0, 1.0, 10.0, duration]]),
        wave_img_np=np.zeros((8, 4, 3), np.uint8), key_np=np.zeros((4, 1, 3), np.uint8),
        **{f"jump_cues_np.{k}": np.asarray(v, dtype=np.float32 if "label" not in k else "U1")
           for k, v in pairs.items()})


def make_v0_1_0_library(folder: str, audio_dir: str) -> dict[str, str]:
    """A v0.1.0 library (no VERSION, tracks keyed by path, old NPZs) of two tracks: one whose audio file exists, one
    whose file is gone. uid -> path."""
    os.makedirs(folder, exist_ok=True)
    present = os.path.join(audio_dir, "present.wav")
    t = np.arange(48000 * 4) / 48000.0
    soundfile.write(present, np.stack([np.sin(2 * np.pi * 440 * t)] * 2, axis=1) * 0.3, 48000)
    tracks = {str(uuid4()): present, str(uuid4()): os.path.join(audio_dir, "gone.wav")}
    con = sqlite3.connect(os.path.join(folder, "library.db"))
    con.execute(V0_1_0_TRACKS)
    for i, (uid, path) in enumerate(tracks.items()):
        con.execute("INSERT INTO tracks(path, uid, title, artist, added_ts, rating, comment) VALUES(?,?,?,?,?,?,?)",
                    (path, uid, f"曲{i}", "歌手", 1000 + i, 3, "memo"))
        _v0_1_0_npz(os.path.join(folder, f"{uid}.npz"))
    con.commit()
    con.close()
    return tracks


class StatusTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)

    def folder(self, name: str) -> str:
        path = os.path.join(self.tmp.name, name)
        os.makedirs(path, exist_ok=True)
        return path

    def test_what_a_folder_is(self):
        self.assertIs(inspect(self.folder("empty")).state, State.NEW)
        self.assertIs(inspect(os.path.join(self.tmp.name, "missing")).state, State.NEW)
        old = self.folder("old")
        make_v0_1_0_library(old, self.folder("audio"))
        status = inspect(old)
        self.assertEqual((status.state, status.version, status.steps), (State.MIGRATE, "0.1.0", len(chain.VERSIONS) - 1))
        for version, state in ((CURRENT_LIBRARY_VERSION, State.CURRENT), ("99.0.0", State.NEWER),
                               ("0.5.0", State.UNSUPPORTED), ("dev", State.UNSUPPORTED)):
            folder = self.folder(version)
            write_library_version(folder, version)
            self.assertIs(inspect(folder).state, state, version)

    def test_the_versions_are_in_order_and_end_at_this_apps(self):
        versions = [chain.version_of(name) for name in chain.VERSIONS]
        self.assertEqual(versions[-1], CURRENT_LIBRARY_VERSION)
        parsed = [parse_version(v) for v in versions]
        self.assertEqual(parsed, sorted(set(parsed)))
        for name in chain.VERSIONS[1:]:     # every version but the first has its upgrade
            self.assertTrue((ROOT / "migration" / "versions" / name / "upgrade.py").is_file(), name)
        self.assertEqual(chain.plan("0.1.0"), chain.VERSIONS[1:])
        self.assertEqual(chain.plan(CURRENT_LIBRARY_VERSION), ())
        self.assertIsNone(chain.plan("0.5.0"))

    def test_a_versions_package_imports_no_app_code(self):
        """A version's form and upgrade are fixed snapshots: the app's code changes with the next version."""
        allowed_own = ("migration.step",)
        for name in chain.VERSIONS:
            earlier = chain.VERSIONS[:chain.VERSIONS.index(name) + 1]
            for path in (ROOT / "migration" / "versions" / name).glob("*.py"):
                tree = ast.parse(path.read_text(encoding="utf-8"))
                for node in ast.walk(tree):
                    modules = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                        [node.module] if isinstance(node, ast.ImportFrom) and node.module and not node.level else []
                    for module in modules:
                        top = module.split(".")[0]
                        ok = (module in allowed_own or top == "numpy" or top in sys_stdlib()
                              or any(module.startswith(f"migration.versions.{e}") for e in earlier))
                        self.assertTrue(ok, f"{path.relative_to(ROOT)} imports {module}")


def sys_stdlib() -> frozenset:
    import sys
    return frozenset(sys.stdlib_module_names) | {"__future__"}


class MigrationTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.lib = os.path.join(self.tmp.name, "library")
        self.audio = os.path.join(self.tmp.name, "music")
        os.makedirs(self.audio)
        self.tracks = make_v0_1_0_library(self.lib, self.audio)

    def check_migrated(self, summary=None, first="0.1.0"):
        self.assertEqual(read_library_version(self.lib), CURRENT_LIBRARY_VERSION)
        self.assertIs(inspect(self.lib).state, State.CURRENT)
        store = FeatureNPZStore(self.lib)
        con = sqlite3.connect(os.path.join(self.lib, "library.db"))
        try:
            pk = [row[1] for row in con.execute('PRAGMA table_info("tracks")') if row[5]]
            self.assertEqual(pk, ["uid"])
            rows = {uid: (title, rating, comment, added) for uid, title, rating, comment, added in
                    con.execute("SELECT uid, title, rating, comment, added_ts FROM tracks")}
            self.assertEqual(set(rows), set(self.tracks))
            self.assertTrue(all(r[1:3] == (3, "memo") for r in rows.values()))
            self.assertEqual(con.execute("SELECT COUNT(DISTINCT track_uid) FROM track_readings").fetchone()[0], 2)
            self.assertEqual(con.execute("SELECT COUNT(DISTINCT track_uid) FROM track_bpm_segments").fetchone()[0], 2)
        finally:
            con.close()
        for uid, path in self.tracks.items():
            a = StoredAnalysis.from_arrays(store.load(uid))
            self.assertEqual(a.schema, SCHEMA)
            np.testing.assert_array_equal(a.beats, np.arange(0.0, 20.0, 0.5))
            np.testing.assert_array_equal(a.tempo_segments, [[0.0, 20.0, 120.0, 0.0, 4.0, 120.0]])
            np.testing.assert_array_equal(a.key_segments, [[4.0, 0.0, 0.0, 10.0], [9.0, 1.0, 10.0, 20.0]])
            self.assertAlmostEqual(a.main_tempo, 120.0)
            self.assertIsNone(a.key_segments_auto)
            self.assertIsNone(a.jump_cues_auto)
            # the two pairs share their backward cue: one group of three cues, the letters kept
            self.assertEqual([[c.label for c in g.cues] for g in a.jump_cues], [["A", "C", "B"]])
            self.assertEqual(a.wave is not None, os.path.exists(path))
            self.assertEqual(a.loudness_lufs is not None, os.path.exists(path))
            kept = os.path.join(self.lib, chain.BACKUP_FOLDER, "0.1.0", f"{uid}.npz")
            with np.load(kept) as old:
                self.assertIn("wave_img_np", old.files)     # v0.1.0's file kept as it was
        self.assertTrue(os.path.isfile(os.path.join(self.lib, chain.BACKUP_FOLDER, first, "library.db")))
        if summary is not None:
            self.assertEqual((summary.source, summary.target), ("0.1.0", CURRENT_LIBRARY_VERSION))
            self.assertEqual(summary.steps[-1][2].converted, 2)
            self.assertEqual((summary.finish.overviews, summary.finish.without_overview), (1, 1))

    def test_migrated_in_a_process_of_its_own(self):
        seen = []
        summary = process.run(self.lib, lambda fraction, text: seen.append(fraction))
        self.check_migrated(summary)
        self.assertTrue(seen and max(seen) == 1.0)

    def test_a_run_cut_short_goes_on(self):
        # the upgrade done, then cut before the finish: VERSION still says 0.1.0
        upgrade_0_7_0.run(StepContext(self.lib, os.path.join(self.lib, chain.BACKUP_FOLDER, "0.1.0"),
                                      lambda f, t: None))
        self.assertIsNone(read_library_version(self.lib))
        self.assertIs(inspect(self.lib).state, State.MIGRATE)
        summary = chain.migrate(self.lib, lambda f, t: None)
        self.check_migrated(summary)
        again = chain.plan(read_library_version(self.lib))
        self.assertEqual(again, ())

    def test_a_0_7_0_library_migrated(self):
        """The development's library (0.7.0, its stored analyses (0, 3)) brought to the release's."""
        upgrade_0_7_0.run(StepContext(self.lib, os.path.join(self.lib, chain.BACKUP_FOLDER, "0.1.0"),
                                      lambda f, t: None))
        write_library_version(self.lib, "0.7.0")
        status = inspect(self.lib)
        self.assertEqual((status.state, status.version, status.steps), (State.MIGRATE, "0.7.0", 1))
        summary = process.run(self.lib, lambda fraction, text: None)
        self.check_migrated(first="0.7.0")
        self.assertEqual((summary.source, summary.target), ("0.7.0", CURRENT_LIBRARY_VERSION))
        for uid in self.tracks:
            with np.load(os.path.join(self.lib, chain.BACKUP_FOLDER, "0.7.0", f"{uid}.npz")) as kept:
                self.assertEqual((int(kept["schema_stable"]), int(kept["schema_dev"])), (0, 3))

    def test_the_apps_owner_opens_no_earlier_library(self):
        with self.assertRaises(LibraryVersionError):
            check_current(self.lib)
        self.assertIsNone(read_library_version(self.lib))       # nothing written to it


class NewFolderTests(unittest.TestCase):
    def test_a_new_folder_is_made_a_library_of_this_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "new library")
            self.assertTrue(prepare_new_library(folder))
            self.assertEqual(read_library_version(folder), CURRENT_LIBRARY_VERSION)
            self.assertTrue(os.path.isfile(os.path.join(folder, "library.db")))
            self.assertIs(inspect(folder).state, State.CURRENT)
            self.assertFalse(prepare_new_library(folder))       # a library there: left as it is
            check_current(folder)

    def test_the_owner_marks_a_new_folder_before_its_database(self):
        """The library's owner opening a new folder (another library chosen while the app runs) writes VERSION
        before library.db: the app quit then starts on it as this version's, not as v0.1.0's."""
        from core.library import jobs
        from core.library.service import LibraryService
        with tempfile.TemporaryDirectory() as tmp:
            folder = os.path.join(tmp, "chosen")
            library = LibraryService(folder)
            try:
                library.read(jobs.all_tracks)
                library.wait()
            finally:
                library.close()
            self.assertEqual(read_library_version(folder), CURRENT_LIBRARY_VERSION)
            self.assertIs(inspect(folder).state, State.CURRENT)


if __name__ == "__main__":
    unittest.main()
