"""The library package (core.library.package): a library of the test's own packed and unpacked whole (library.db's
rows, the stored analyses, thumbnails, indexes, settings, user files, caches), its music files joined to a folder
they moved to, and every package refused that is not what this app makes: not a zip, another version, a name no
package has (a path out of the folder), a file whose bytes differ, a compressed member, a database holding code, a
folder not empty; a cancel leaves no file. The settings restored keep this device's audio and file paths."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import sqlite3
import tempfile
import unittest
import zipfile
from unittest import mock
from pathlib import Path
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
from PySide6 import QtGui
from PySide6.QtWidgets import QApplication

from core.analysis_library.store import FeatureNPZStore
from core.library import package, thumbnails
from core.library.db import LibraryDB
from core.library.package import PackageError
from core.library.records import TrackRow
from core.library.service import Library
from core.library.version import CURRENT_LIBRARY_VERSION, write_library_version
from core.tieups import web
from core.settings.config import default_cfg, restored_settings
from core.workflows.library_backup import LibraryBackup, _music_folders

APP = QApplication.instance() or QApplication([])


class _Fixture:
    """A library in a folder of the test's own: three tracks whose music files are in ``music/``, a playlist, the
    analyses, two thumbnails, an orphaned analysis, a user file, a feature cache, a tie-up cache."""

    def __init__(self, root: Path, *, trigger: bool = False, statements: tuple = ()) -> None:
        self.root = root
        self.libpath = root / "library"
        self.libpath.mkdir(parents=True)
        write_library_version(self.libpath, CURRENT_LIBRARY_VERSION)
        self.music = root / "music"
        (self.music / "A").mkdir(parents=True)
        (self.music / "B").mkdir(parents=True)
        db = LibraryDB(str(self.libpath / "library.db"))
        db.connect()
        self.lib = Library(db, str(self.libpath), FeatureNPZStore(base_dir=str(self.libpath), compressed=True))
        self.uids = []
        for i, rel in enumerate(("A/one.flac", "A/two.mp3", "B/三.wav")):
            path = self.music / rel
            path.write_bytes(bytes([i]) * (1000 + i))
            uid = str(uuid4())
            db.upsert(TrackRow(uid=uid, path=str(path), title=f"曲{i}", artist="歌手", added_ts=i,
                               file_size=path.stat().st_size))
            self.lib.features.save(uid, {"beats": np.arange(4.0) + i, "duration": 10.0 + i})
            self.uids.append(uid)
        playlist = db.create_playlist("セット")
        db.add_playlist_tracks(playlist.uid, [self.uids[0], self.uids[2], self.uids[0]])
        image = QtGui.QImage(8, 8, QtGui.QImage.Format_RGB32)
        image.fill(0x336699)
        for uid in self.uids[:2]:
            thumbnails.save_thumbnail(str(self.libpath), uid, image)
        orphan = str(uuid4())
        (self.libpath / package.ORPHANED).mkdir()
        (self.libpath / package.ORPHANED / f"{orphan}.npz").write_bytes(b"kept")
        (self.libpath / "stray.txt").write_text("not packed")
        if trigger:
            db.conn.execute("CREATE TRIGGER evil AFTER UPDATE ON tracks BEGIN DELETE FROM playlists; END")
            db.conn.commit()
        for statement in statements:
            db.conn.execute(statement)
        db.conn.commit()
        self.shortcuts = root / "shortcuts.json"
        self.shortcuts.write_text('{"deck.play": ["Z"]}', encoding="utf-8")

    def plan(self, dest: Path) -> package.ExportPlan:
        cfg = default_cfg()
        cfg.playbackconfig.output_device = "Their Speakers"
        cfg.viewconfig.language = "ja-JP"
        cfg.libconfig.local_music_directories = [str(self.music)]

        def tieup_cache(target: str) -> None:
            con = sqlite3.connect(target)
            con.execute("CREATE TABLE web_query (query_key TEXT PRIMARY KEY, fetched_at REAL, result_json TEXT)")
            con.execute("INSERT INTO web_query VALUES ('k', 1.0, '[]')")
            con.commit()
            con.close()
        return package.ExportPlan(
            dest=str(dest), settings=cfg.to_dict(), deck=cfg.deck_dict(),
            files={package.SHORTCUTS: str(self.shortcuts), package.MIDI: str(self.root / "no-midi.json")},
            copies={package.TIEUP_CACHE: tieup_cache})

    def close(self) -> None:
        self.lib.db.close()


def _rows(db_path: Path) -> dict:
    con = sqlite3.connect(db_path)
    try:
        return {"tracks": sorted(con.execute("SELECT uid, path, title, file_size FROM tracks")),
                "playlists": sorted(con.execute("SELECT uid, name FROM playlists")),
                "entries": sorted(con.execute("SELECT playlist_uid, position, track_uid FROM playlist_tracks"))}
    finally:
        con.close()


def _rewrite(src: Path, dest: Path, *, change=None, add=(), manifest=None, deflate=()) -> None:
    """A copy of the package ``src`` with a member's bytes changed (``change``: name -> bytes), members added, the
    manifest edited (``manifest(dict)``), members compressed."""
    with zipfile.ZipFile(src) as zin, zipfile.ZipFile(dest, "w", zipfile.ZIP_STORED, allowZip64=True) as zout:
        for info in zin.infolist():
            data = zin.read(info)
            if info.filename == package.MANIFEST and manifest is not None:
                payload = json.loads(data)
                manifest(payload)
                data = json.dumps(payload).encode("utf-8")
            if change and info.filename in change:
                data = change[info.filename]
            kind = zipfile.ZIP_DEFLATED if info.filename in deflate else zipfile.ZIP_STORED
            zout.writestr(zipfile.ZipInfo(info.filename), data, compress_type=kind)
        for name, data in add:
            zout.writestr(zipfile.ZipInfo(name), data)


class PackageTests(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = Path(tempfile.mkdtemp(prefix="mxlib-test-"))
        self.fx = _Fixture(self.tmp)
        self.pkg = self.tmp / "backup.mxlib"
        self.result = package.export(self.fx.lib, self.fx.plan(self.pkg))

    def tearDown(self) -> None:
        self.fx.close()
        shutil.rmtree(self.tmp, ignore_errors=True)

    def test_round_trip_keeps_every_file_and_row(self):
        self.assertEqual(self.result.tracks, 3)
        self.assertFalse(Path(str(self.pkg) + ".partial").exists())
        self.assertEqual([p.name for p in self.tmp.iterdir() if p.name.startswith(".mxlib-")], [])
        info = package.read_package(str(self.pkg))
        self.assertEqual(info.tracks, 3)
        self.assertNotIn("library/stray.txt", info.files)
        dest = self.tmp / "restored"
        result = package.unpack_library(info, str(dest), {})
        self.assertEqual((result.tracks, result.moved, result.without_analysis), (3, 0, 0))
        self.assertFalse((self.tmp / "restored.partial").exists())
        self.assertEqual(_rows(dest / "library.db"), _rows(self.fx.libpath / "library.db"))
        for uid in self.fx.uids:
            self.assertEqual((dest / f"{uid}.npz").read_bytes(), (self.fx.libpath / f"{uid}.npz").read_bytes())
        for uid in self.fx.uids[:2]:
            self.assertEqual((dest / "thumbs" / f"{uid}.jpg").read_bytes(),
                             Path(thumbnails.thumbnail_path(str(self.fx.libpath), uid)).read_bytes())
        self.assertEqual(len(list((dest / package.ORPHANED).iterdir())), 1)
        self.assertEqual((dest / "VERSION").read_text().strip(), CURRENT_LIBRARY_VERSION)
        self.assertFalse((dest / "stray.txt").exists())
        # the settings, the user's file, the cache
        self.assertEqual(package.read_json(info, package.CONFIG)["viewconfig"]["language"], "ja-JP")
        self.assertFalse(info.has(package.MIDI))       # no file there: none packed
        target = self.tmp / "here" / "shortcuts.json"
        package.extract_file(info, package.SHORTCUTS, str(target))
        self.assertEqual(target.read_bytes(), self.fx.shortcuts.read_bytes())
        self.assertTrue(info.has(package.TIEUP_CACHE))

    def test_an_earlier_packages_feature_caches_read_past(self):
        older = self.tmp / "older.mxlib"
        name, data = "featurecache/key_feature_cache_path/train/x.npz", b"cache"
        _rewrite(self.pkg, older, add=[(name, data)], manifest=lambda m: m["files"].update(
            {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}}))
        info = package.read_package(str(older))
        dest = self.tmp / "restored"
        self.assertEqual(package.unpack_library(info, str(dest), {}).tracks, 3)
        self.assertEqual(sorted(p.name for p in dest.rglob("*") if "featurecache" in p.as_posix()), [])

    def test_an_earlier_packages_mix_index_read_past(self):
        older = self.tmp / "older.mxlib"
        name, data = "library/mixability.db", b"not even a database"
        _rewrite(self.pkg, older, add=[(name, data)], manifest=lambda m: m["files"].update(
            {name: {"size": len(data), "sha256": hashlib.sha256(data).hexdigest()}}))
        info = package.read_package(str(older))
        dest = self.tmp / "restored"
        self.assertEqual(package.unpack_library(info, str(dest), {}).tracks, 3)
        self.assertFalse((dest / "mixability.db").exists())

    def test_music_moved_to_another_folder_is_joined(self):
        info = package.read_package(str(self.pkg))
        roots = package.path_roots(p for p, _s in info.paths)
        self.assertEqual([(r.path, r.tracks) for r in roots], [(str(self.fx.music), 3)])
        moved = self.tmp / "elsewhere" / "Music"
        shutil.move(str(self.fx.music), str(moved))
        (moved / "A" / "two.mp3").write_bytes(b"another size")
        (moved / "B" / "三.wav").unlink()
        mapping = {roots[0].path: str(moved)}
        check = package.check_mapping(info.paths, mapping)[roots[0].path]
        self.assertEqual((check.found, check.differs, check.missing), (1, 1, 1))
        dest = self.tmp / "restored"
        result = package.unpack_library(info, str(dest), mapping)
        self.assertEqual(result.moved, 3)
        paths = sorted(p for _u, p, _t, _s in _rows(dest / "library.db")["tracks"])
        self.assertEqual(paths, sorted(str(moved / rel) for rel in ("A/one.flac", "A/two.mp3", "B/三.wav")))
        self.assertEqual(_music_folders([str(self.fx.music)], mapping), [str(moved)])

    def test_same_folder_keeps_the_paths_as_stored(self):
        info = package.read_package(str(self.pkg))
        root = package.path_roots(p for p, _s in info.paths)[0].path
        dest = self.tmp / "restored"
        result = package.unpack_library(info, str(dest), {root: root})
        self.assertEqual(result.moved, 0)
        self.assertEqual(_rows(dest / "library.db")["tracks"], _rows(self.fx.libpath / "library.db")["tracks"])

    def test_a_thumbnail_is_read_as_a_jpeg_only(self):
        uid = self.fx.uids[0]
        self.assertIsNotNone(thumbnails.load_thumbnail(str(self.fx.libpath), uid))
        Path(thumbnails.thumbnail_path(str(self.fx.libpath), uid)).write_bytes(
            b'<svg xmlns="http://www.w3.org/2000/svg" width="8" height="8"><rect width="8" height="8"/></svg>')
        self.assertIsNone(thumbnails.load_thumbnail(str(self.fx.libpath), uid))     # another format: not a picture

    def test_tracks_on_another_computer_only_under_a_folder_chosen_here(self):
        package.unpack_library(package.read_package(str(self.pkg)), str(self.tmp / "restored"), {})
        db = self.tmp / "restored" / "library.db"
        there = "\\\\192.0.2.1\\share\\music"
        con = sqlite3.connect(db)
        con.execute("UPDATE tracks SET path = ? WHERE uid = ?", (there + "\\A\\one.flac", self.fx.uids[0]))
        con.commit()
        con.close()
        with self.assertRaises(PackageError) as caught:
            package._rewrite_paths(str(db), {})
        self.assertEqual(caught.exception.reason, PackageError.NETWORK_PATHS)
        self.assertEqual(package._rewrite_paths(str(db), {there: there})[0], 0)      # chosen as it is: kept
        here = str(self.tmp / "nas")
        self.assertEqual(package._rewrite_paths(str(db), {there: here})[0], 1)
        with mock.patch("os.path.isdir", side_effect=AssertionError("looked for")):   # never looked for
            self.assertEqual(_music_folders([there], {}), [])

    def test_cancel_leaves_no_file(self):
        pkg = self.tmp / "cancelled.mxlib"
        with self.assertRaises(PackageError) as caught:
            package.export(self.fx.lib, self.fx.plan(pkg), cancelled=lambda: True)
        self.assertEqual(caught.exception.reason, PackageError.CANCELLED)
        self.assertFalse(pkg.exists())
        self.assertFalse(Path(str(pkg) + ".partial").exists())
        self.assertEqual([p.name for p in self.tmp.iterdir() if p.name.startswith(".mxlib-")], [])

    # ---- refusals ----
    def _refused(self, path: Path, reason: str, *, unpack: bool = False) -> None:
        dest = self.tmp / "restored"
        with self.assertRaises(PackageError) as caught:
            info = package.read_package(str(path))
            if unpack:
                package.unpack_library(info, str(dest), {})
        self.assertEqual(caught.exception.reason, reason, caught.exception.detail)
        self.assertFalse(dest.exists())
        self.assertFalse((self.tmp / "restored.partial").exists())

    def test_not_a_package(self):
        bad = self.tmp / "bad.mxlib"
        bad.write_bytes(b"not a zip")
        self._refused(bad, PackageError.NOT_A_PACKAGE)
        plain = self.tmp / "plain.mxlib"
        with zipfile.ZipFile(plain, "w") as zf:
            zf.writestr("manifest.json", json.dumps({"format": "something else"}))
        self._refused(plain, PackageError.NOT_A_PACKAGE)

    def test_another_library_version(self):
        other = self.tmp / "other.mxlib"
        _rewrite(self.pkg, other, manifest=lambda m: m.update(library_version="0.0.1"))
        self._refused(other, PackageError.LIBRARY_VERSION)
        newer = self.tmp / "newer.mxlib"
        _rewrite(self.pkg, newer, manifest=lambda m: m.update(format_version=package.FORMAT_VERSION + 1))
        self._refused(newer, PackageError.NEWER_FORMAT)

    def test_names_out_of_the_folder(self):
        for name in ("../evil.txt", "library/../../evil.npz", "/etc/evil", "C:/evil", "library\\evil.npz",
                     "featurecache/key_feature_cache_path/../x", "user/models/../../config.json"):
            self.assertFalse(package.allowed(name), name)
            listed = self.tmp / "listed.mxlib"

            def add(m, name=name):
                m["files"][name] = {"size": 4, "sha256": hashlib.sha256(b"evil").hexdigest()}
            _rewrite(self.pkg, listed, add=[(name, b"evil")], manifest=add)
            self._refused(listed, PackageError.UNEXPECTED)
            unlisted = self.tmp / "unlisted.mxlib"
            _rewrite(self.pkg, unlisted, add=[(name, b"evil")])
            self._refused(unlisted, PackageError.UNEXPECTED)

    def test_bytes_changed_refused_at_unpack(self):
        name = f"library/{self.fx.uids[0]}.npz"
        data = (self.fx.libpath / f"{self.fx.uids[0]}.npz").read_bytes()
        changed = self.tmp / "changed.mxlib"
        _rewrite(self.pkg, changed, change={name: bytes(b ^ 1 for b in data)})
        self._refused(changed, PackageError.DAMAGED, unpack=True)
        shorter = self.tmp / "shorter.mxlib"
        _rewrite(self.pkg, shorter, change={name: data[:-1]})
        self._refused(shorter, PackageError.DAMAGED)

    def test_compressed_member_refused(self):
        deflated = self.tmp / "deflated.mxlib"
        _rewrite(self.pkg, deflated, deflate={package.LIBRARY_DB})
        self._refused(deflated, PackageError.DAMAGED)

    def test_database_with_code_refused(self):
        fx = _Fixture(self.tmp / "evil", trigger=True)
        try:
            pkg = self.tmp / "evil.mxlib"
            package.export(fx.lib, fx.plan(pkg))
        finally:
            fx.close()
        self._refused(pkg, PackageError.SCHEMA, unpack=True)

    def test_database_with_a_value_of_another_type_refused(self):
        """A text where the app stores a number, or no value where it always stores one: not the app's rows."""
        for k, statement in enumerate(("UPDATE tracks SET bpm = 'fast'",
                                       "UPDATE tracks SET duration = x'00ff'",
                                       "UPDATE playlists SET sort_index = 'first'",
                                       "UPDATE tracks SET title = x'ff00'")):
            with self.subTest(statement):
                fx = _Fixture(self.tmp / f"typed{k}", statements=(statement,))
                try:
                    pkg = self.tmp / f"typed{k}.mxlib"
                    package.export(fx.lib, fx.plan(pkg))
                finally:
                    fx.close()
                self._refused(pkg, PackageError.SCHEMA, unpack=True)

    def test_a_restore_failing_leaves_the_users_files_as_they_were(self):
        mine = self.tmp / "here" / "shortcuts.json"
        mine.parent.mkdir()
        mine.write_text("mine", encoding="utf-8")
        data = self.fx.shortcuts.read_bytes()
        changed = self.tmp / "changed.mxlib"       # the user file's bytes changed, its size kept
        _rewrite(self.pkg, changed, change={package.SHORTCUTS: bytes(b ^ 1 for b in data)})
        dest = self.tmp / "restored"
        backup = LibraryBackup(None)
        # every place a restore writes in the test's folder (never the app's own cache)
        tieups = str(self.tmp / "here" / "tieup_web.db")
        real_restore_cache = web.restore_cache
        with mock.patch("core.workflows.library_backup.user_files", return_value={package.SHORTCUTS: str(mine)}), \
                mock.patch.object(web, "restore_cache", lambda source: real_restore_cache(source, tieups)):
            with self.assertRaises(PackageError) as caught:
                backup._restore(package.read_package(str(changed)), str(dest), {}, default_cfg())
            self.assertEqual(caught.exception.reason, PackageError.DAMAGED)
            self.assertEqual(mine.read_text(encoding="utf-8"), "mine")
            self.assertEqual(sorted(p.name for p in mine.parent.iterdir()), ["shortcuts.json"])   # nothing beside
            self.assertFalse(dest.exists())         # the library not unpacked: the same folder can be asked again
            result = backup._restore(package.read_package(str(self.pkg)), str(dest), {}, default_cfg())
        self.assertEqual(mine.read_bytes(), data)
        self.assertEqual([Path(p).read_text(encoding="utf-8") for p in result.kept_aside], ["mine"])

    def test_folder_not_empty_refused(self):
        dest = self.tmp / "full"
        dest.mkdir()
        (dest / "something").write_text("mine")
        info = package.read_package(str(self.pkg))
        with self.assertRaises(PackageError) as caught:
            package.unpack_library(info, str(dest), {})
        self.assertEqual(caught.exception.reason, PackageError.DESTINATION)
        self.assertEqual((dest / "something").read_text(), "mine")


class PathTests(unittest.TestCase):
    def test_roots_and_remap_of_another_system(self):
        paths = ["D:\\Music\\Anison\\a.flac", "d:\\music\\Doujin\\b.flac", "D:\\Other\\c.mp3",
                 "/home/u/Music/x/d.mp3", "/home/u/Music/y/e.mp3"]
        roots = {r.path: r.tracks for r in package.path_roots(paths)}
        self.assertEqual(roots, {"D:\\Music": 2, "D:\\Other": 1, "/home/u/Music": 2})
        mapping = {"D:\\Music": os.path.join("mnt", "music")}
        self.assertEqual(package.remap_path("d:\\MUSIC\\Anison\\a.flac", mapping),
                         os.path.join("mnt", "music", "Anison", "a.flac"))
        self.assertIsNone(package.remap_path("D:\\Other\\c.mp3", mapping))
        self.assertIsNone(package.remap_path("/home/u/Music/x/d.mp3", mapping))
        # a POSIX path is matched in its own letter case
        self.assertIsNone(package.remap_path("/home/u/music/x/d.mp3", {"/home/u/Music": "/m"}))


class RestoredSettingsTests(unittest.TestCase):
    def test_device_and_paths_kept(self):
        here = default_cfg()
        here.playbackconfig.output_device = "My Speakers"
        here.analysisconfig.beat_tcn_parameter_path = "assets/weights/mine.npz"
        here.libconfig.logpath = "here.log"
        here.deckconfig.music_input_device = "My Mic"
        here.deckconfig.monitor_host, here.deckconfig.monitor_port = "127.0.0.1", 40000
        theirs = default_cfg()
        theirs.playbackconfig.output_device = "Their Speakers"
        theirs.analysisconfig.beat_tcn_parameter_path = "C:/elsewhere/evil.npz"
        theirs.libconfig.logpath = "C:/Windows/evil.log"
        theirs.viewconfig.language = "ja-JP"
        theirs.deckconfig.tempo_range = 16
        theirs.deckconfig.music_input_device = "Their Mic"
        theirs.deckconfig.monitor_host, theirs.deckconfig.monitor_port = "0.0.0.0", 9000    # Deck Monitor's: here's
        theirs.libconfig.tieup_web_search, theirs.libconfig.write_log = True, True         # here's: off
        here.libconfig.rekordbox_xml_path = "mine.xml"
        theirs.libconfig.rekordbox_xml_path = "ffmpeg.exe"         # a file the app writes: here's, always
        new = restored_settings(here, theirs.to_dict(), theirs.deck_dict(), libpath="restored",
                                local_music_directories=["/m"])
        self.assertEqual(new.playbackconfig.output_device, "My Speakers")
        self.assertEqual(new.analysisconfig.beat_tcn_parameter_path, "assets/weights/mine.npz")
        self.assertEqual(new.libconfig.logpath, "here.log")
        self.assertEqual(new.deckconfig.music_input_device, "My Mic")
        self.assertEqual((new.deckconfig.monitor_host, new.deckconfig.monitor_port), ("127.0.0.1", 40000))
        self.assertEqual((new.libconfig.tieup_web_search, new.libconfig.write_log), (False, False))
        self.assertEqual(new.viewconfig.language, "ja-JP")
        self.assertEqual(new.deckconfig.tempo_range, 16)
        self.assertEqual((new.libconfig.libpath, new.libconfig.local_music_directories,
                          new.libconfig.rekordbox_xml_path), ("restored", ["/m"], "mine.xml"))


if __name__ == "__main__":
    unittest.main()
