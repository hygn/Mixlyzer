"""The Sync tab (ui.library.tabs.sync): Write Tags, each change confirmed first (the file's value and the one
written), nothing written when cancelled, the backup asked for made before the write and put back by Restore from
Backup, no confirmation when the file already holds the values. A real file in a temporary folder; the backups in
another (never the app folder's)."""
import os
import shutil
import struct
import tempfile
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import numpy as np
import soundfile as sf

from unit.ui_tests.qt_env import APP, isolated

from PySide6 import QtCore, QtWidgets

from analyzer.music.marks import CuePoint, JumpCue, JumpCueGroup
from core.analysis_library import jobs as analysis_jobs
from core.analysis_library.stored import StoredAnalysis
from core.library import jobs
from core.library.records import TrackRow
from core.settings.config import default_cfg
from third_party import serato
from core.tags import backup as tag_backup
from core.tags import writer as tw
from core.tags.writer import read_tags
from ui.library.tabs import sync as sync_tab
from ui.library.tabs.sync import SyncTrackPanel
from ui.windows import changes_dialog
from ui.theme import current_theme
from ui.widgets import tooltips

_ISOLATION = None
UID = "0f8fad5b-d9cb-469f-a165-70867728950e"


def wait_until(done, timeout_ms: int = 5000) -> None:
    """Qt's events run (the worker threads' signals delivered) until ``done()``; the wait a sleep that lets the
    worker threads run (QTest.qWait keeps the GIL)."""
    for _ in range(timeout_ms // 5):
        APP.processEvents()
        if done():
            return
        time.sleep(0.005)
    raise AssertionError("timed out")


def rows_of(dialog) -> list[tuple[str, str, str, bool]]:
    """A confirmation's rows: (the field with its place, the value now, the value written, checked)."""
    return [(item.text(0), item.text(1), item.text(3), item.checkState(0) == QtCore.Qt.Checked)
            for item in dialog._rows()]


def setUpModule():
    global _ISOLATION
    _ISOLATION = isolated()


def tearDownModule():
    _ISOLATION.close()


class _Library:
    def __init__(self, row: TrackRow):
        self.row = row
        self.analysis = None     # the stored analysis answered (None: none read)

    def read(self, job, *args, done, failed=None):
        if job is jobs.tag_values:
            done((self.row, ""))
        elif job is analysis_jobs.analysis and self.analysis is not None:
            done(self.analysis)

    def call(self, job, *args, **kwargs):
        return {} if job is jobs.tag_sources else None


class WriteTagsTests(unittest.TestCase):
    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.app = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.addCleanup(shutil.rmtree, self.app, ignore_errors=True)
        self.cfg = default_cfg()      # the settings the tab reads and keeps its choices in (no deck.json written)
        for patcher in (mock.patch.object(tag_backup, "app_folder", return_value=self.app),
                        mock.patch.object(sync_tab.settings_store, "current", return_value=self.cfg)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.file = self.dir / "ヴヴヴ.flac"
        sf.write(self.file, (0.1 * np.sin(np.arange(22050) / 10)).astype(np.float32), 22050, format="FLAC")
        self.original = self.file.read_bytes()
        row = TrackRow(uid=UID, path=str(self.file), title="ヴヴヴ", artist="vα-liv", album="", comment="")
        self.panel = SyncTrackPanel(_Library(row))
        self.panel.set_track(row)
        for field, box in self.panel.tag_fields.items():
            box.setChecked(field in ("title", "artist"))
        self.shown = []

    def dialog(self, accept: bool, backup: str, uncheck: tuple = ()):
        def exec_(dialog):
            self.shown.append(dialog)
            for kind, radio in dialog._choices.items():
                radio.setChecked(kind == backup)
            for item in dialog._rows():         # a place's row unchecked by the place's name: "Title (TIT2)"
                if any(item.text(0).endswith(f"({name})") for name in uncheck):
                    item.setCheckState(0, QtCore.Qt.Unchecked)
            return QtWidgets.QDialog.Accepted if accept else QtWidgets.QDialog.Rejected
        return mock.patch.object(sync_tab.TagWriteDialog, "exec", exec_)

    def write(self, accept: bool = True, backup: str = "tags", uncheck: tuple = ()) -> None:
        with self.dialog(accept, backup, uncheck):
            self.panel.write_tags()
            wait_until(lambda: self.panel._tags_writing is None)

    def test_confirmed_written_with_a_tag_backup_and_put_back(self):
        self.write(backup="tags")
        (dialog,) = self.shown
        self.assertEqual(dialog.changes, [("title", "Title", [("vorbis:TITLE", "TITLE", "")], "ヴヴヴ", ""),
                                          ("artist", "Artist", [("vorbis:ARTIST", "ARTIST", "")], "vα-liv", "")])
        # a row per place, as Reload Tags': checked, the field with the place, the file's value, the value written
        self.assertEqual(rows_of(dialog), [("Title (TITLE)", "(empty)", "ヴヴヴ", True),
                                           ("Artist (ARTIST)", "(empty)", "vα-liv", True)])
        self.assertEqual({k: read_tags(self.file).get(k) for k in ("title", "artist")},
                         {"title": "ヴヴヴ", "artist": "vα-liv"})
        (saved,) = list((self.app / "backups" / "tags").rglob("*.mxtags"))
        note = self.panel.tag_note.text()
        self.assertTrue(note.replace("​", "").endswith(f"\nBackup: {saved}"))     # on a line of its own
        self.assertIn(f"{os.sep}​{saved.name}", note)                                # breakable at its separators
        self.assertEqual(self.panel.tag_note.toolTip(), tooltips.plain(str(saved)))   # a path: shown as it is
        listed = []

        def choose(_parent, _title, _label, names, *_rest):     # the file's backups, newest first: the first
            listed.extend(names)
            return names[0], True

        with mock.patch.object(QtWidgets.QInputDialog, "getItem", choose), \
                mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            self.panel.restore_tags()
            wait_until(lambda: self.panel._tags_writing is None)
        self.assertEqual(len(listed), 1)
        self.assertTrue(listed[0].endswith(" · The tags only"))
        self.assertEqual(self.file.read_bytes(), self.original)

    def test_a_whole_file_backup(self):
        self.write(backup="file")
        (saved,) = list((self.app / "backups" / "tags").rglob("*.flac"))
        self.assertEqual(saved.read_bytes(), self.original)
        self.assertEqual(self.cfg.deckconfig.tag_backup, "file")     # the next confirmation's choice, kept
        # the file's backups only: another file's copy beside it not listed
        (saved.parent / "ヴヴヴヴ 120000.flac").write_bytes(b"another file's")
        self.assertEqual(tag_backup.backups_of(self.file), [saved])
        with mock.patch.object(QtWidgets.QInputDialog, "getItem",
                               side_effect=lambda *a: (a[3][0], True) if a[3][0].endswith("The whole file") else
                               (None, False)), \
                mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
            self.panel.restore_tags()
            wait_until(lambda: self.panel._tags_writing is None)
        self.assertEqual(self.file.read_bytes(), self.original)

    def test_cancelled_nothing_written(self):
        self.write(accept=False)
        self.assertEqual(len(self.shown), 1)
        self.assertEqual(self.file.read_bytes(), self.original)
        self.assertFalse((self.app / "backups").exists())

    def _wav_with_id3_comment(self) -> Path:
        """A WAV whose comment is in its ID3 chunk's COMM alone, not in INFO's ICMT (the format's own place, what DJ
        software reads)."""
        wav = self.dir / "ヴヴヴ.wav"
        sf.write(wav, (0.1 * np.sin(np.arange(22050) / 10)).astype(np.float32), 22050, format="WAV")
        tw.write_tags(wav, {"comment": "JASRAC / ASOBINOTES"}, {"comment": ["id3:COMM"]},
                      places={"comment": ["id3:COMM"]})
        self.assertNotIn("info:ICMT", tw.read_spellings(wav))
        return wav

    def test_every_place_written_shown_and_the_formats_own(self):
        # the comment read from one place (WAV's ID3 COMM): the confirmation shows it and the format's own place
        # (ICMT) by name, warns that the own place is written too; the same value in the library still writes it
        wav = self._wav_with_id3_comment()
        for field, box in self.panel.tag_fields.items():
            box.setChecked(field == "comment")
        self.panel._library.row = TrackRow(uid=UID, path=str(wav), comment="JASRAC / ASOBINOTES [ヴヴヴ OP]")
        self.panel.set_track(self.panel._library.row)
        self.write(accept=False)
        warning = "Also written to ICMT, the field DJ software reads. It holds now: (empty)"
        places = [("info:ICMT", "ICMT", ""), ("id3:COMM", "COMM", "JASRAC / ASOBINOTES")]
        self.assertEqual(self.shown[0].changes,
                         [("comment", "Comment", places, "JASRAC / ASOBINOTES [ヴヴヴ OP]", warning)])
        self.assertEqual(self.shown[0].note.text(), f"Comment: {warning}")
        self.assertEqual([row[0] for row in rows_of(self.shown[0])], ["Comment (ICMT)", "Comment (COMM)"])
        self.panel._library.row = TrackRow(uid=UID, path=str(wav), comment="JASRAC / ASOBINOTES")
        self.write()
        self.assertEqual(self.shown[1].changes, [("comment", "Comment", places, "JASRAC / ASOBINOTES", warning)])
        self.assertEqual(tw.read_spellings(wav)["info:ICMT"], ["JASRAC / ASOBINOTES"])
        self.write()                                    # both places hold it now: nothing to confirm
        self.assertEqual(len(self.shown), 2)
        self.assertEqual(self.panel.tag_note.text(), "Already the same")

    def test_an_unchecked_place_left_as_it_is(self):
        wav = self._wav_with_id3_comment()
        for field, box in self.panel.tag_fields.items():
            box.setChecked(field in ("title", "comment"))
        self.panel._library.row = TrackRow(uid=UID, path=str(wav), title="ヴヴヴ",
                                           comment="JASRAC / ASOBINOTES [ヴヴヴ OP]")
        self.panel.set_track(self.panel._library.row)
        self.write(uncheck=("ICMT", "INAM", "TIT2"))
        found = tw.read_spellings(wav)
        self.assertEqual(found["id3:COMM"], ["JASRAC / ASOBINOTES [ヴヴヴ OP]"])
        self.assertNotIn("info:ICMT", found)
        self.assertFalse({"info:INAM", "id3:TIT2"} & found.keys())   # its places unchecked: the field not written

    def test_an_unexpected_error_said_and_the_buttons_back(self):
        """An error none of the tags' own (a tag the parser trips on, the library's): said under the fields, Write
        Tags and Restore usable again; nothing written."""
        with mock.patch.object(sync_tab, "planned_writes", side_effect=KeyError("frame")), \
                mock.patch("traceback.print_exc"):
            self.write()
        self.assertEqual(self.shown, [])
        self.assertIn("could not be read", self.panel.tag_note.text())
        self.assertTrue(self.panel.btn_write_tags.isEnabled())
        with mock.patch.object(sync_tab, "write_tags", side_effect=struct.error("unpack")), \
                mock.patch("traceback.print_exc"):
            self.write()
        self.assertIn("could not be written", self.panel.tag_note.text())
        self.assertTrue(self.panel.btn_write_tags.isEnabled())
        self.assertTrue(self.panel.btn_restore_tags.isEnabled())
        self.assertEqual(self.file.read_bytes(), self.original)
        self.assertFalse(list((self.app / "backups").rglob("*.mxtags")))     # the write's backup taken back

    def test_nothing_checked_no_write(self):
        with self.dialog(True, ""):
            self.panel.write_tags()
            wait_until(lambda: bool(self.shown))
        dialog = self.shown[0]
        write = dialog.findChild(QtWidgets.QDialogButtonBox).buttons()
        accept = next(b for b in write if b.text() == "Write Tags")
        rows = list(dialog._rows())
        for item in rows:
            item.setCheckState(0, QtCore.Qt.Unchecked)
        self.assertFalse(accept.isEnabled())
        self.assertEqual(dialog.places(), {})
        rows[0].setCheckState(0, QtCore.Qt.Checked)
        self.assertTrue(accept.isEnabled())
        self.assertEqual(dialog.places(), {"title": ["vorbis:TITLE"]})
        wait_until(lambda: self.panel._tags_writing is None)

    def test_serato_beatgrid_and_hot_cues(self):
        cue = lambda label, point, comment="": JumpCue(label, comment, point, point, point)   # noqa: E731
        period = 60 / 174
        beats = 0.37 + period * np.arange(64)
        self.panel._library.analysis = StoredAnalysis(
            duration_sec=23.0, beats=beats, tempo_segments=np.array([[0.37, beats[-1], 174, 0.37 + period, 3, 174]]),
            jump_cues=(JumpCueGroup((cue("A", 2.5, "サビ"), cue("B", 10.0), cue("I", 12.0)), 0),))
        for box in self.panel.tag_fields.values():
            box.setChecked(False)
        self.panel.cb_serato.setChecked(True)
        self.write()
        (dialog,) = self.shown
        changes = {field: (olds, new, warning) for field, _name, olds, new, warning in dialog.changes}
        self.assertEqual(set(changes), {"serato_beatgrid", "serato_tempo_map", "serato_markers"})
        self.assertEqual(changes["serato_beatgrid"][1], "1 grid marker from 0:00.715, 174.00 BPM at the end")
        self.assertEqual(changes["serato_tempo_map"][1], "1 tempo segment from 0:00.715, 174.00 BPM at the end")
        self.assertEqual(changes["serato_markers"][1], "A 0:02.500 サビ; B 0:10.000 B · BPM locked")
        self.assertIn("past H", changes["serato_markers"][2])                     # the JumpCUE I left out
        self.assertIn("4-beat bars", changes["serato_beatgrid"][2])               # 3/4 bars
        got = read_tags(self.file)
        markers = serato.parse_beatgrid(got["serato_beatgrid"].encode("latin-1"))
        self.assertAlmostEqual(markers[0][0], 0.37 + period, places=4)
        self.assertEqual([(c.slot, c.name) for c in serato.parse_cues(got["serato_markers"].encode("latin-1"))],
                         [(0, "サビ"), (1, "B")])
        self.shown.clear()
        self.write()                                                              # written: nothing to confirm
        self.assertEqual(self.shown, [])
        # Serato analyzed it since (its own Tempo Map, read before the beatgrid: 15 segments at half the tempo):
        # ours written over it
        own = serato.build_tempo_map([(0.19, 52.0), (24.5, 76.0), (60.0, 102.6)])
        tw.write_tags(self.file, {"serato_tempo_map": own})
        self.write()
        (olds, new, _warning), = [(o, n, w) for f, _name, o, n, w in self.shown[0].changes if f == "serato_tempo_map"]
        self.assertEqual(olds[0][2], "3 tempo segments from 0:00.190, 102.60 BPM at the end")
        anchor, segments = serato.parse_tempo_map(read_tags(self.file)["serato_tempo_map"].encode("latin-1"))
        self.assertAlmostEqual(anchor, 0.37 + period, places=6)
        self.assertEqual(len(segments), 1)

    def test_serato_options(self):
        cue = lambda label, point: JumpCue(label, "", point, point, point)   # noqa: E731
        beats = 0.5 * np.arange(64)
        self.panel._library.analysis = StoredAnalysis(
            duration_sec=32.0, beats=beats, tempo_segments=np.array([[0.0, 32.0, 120, 0.0, 4, 120]]),
            jump_cues=(JumpCueGroup((cue("A", 2.0), cue("B", 8.0)), 0),),
            cue_points=(CuePoint(4.0, "Intro"), CuePoint(16.0, "Drop")))
        for box in self.panel.tag_fields.values():
            box.setChecked(False)
        self.panel.cb_serato.setChecked(True)
        lib = mock.Mock(serato_hot_cues="both", serato_keep_cues=False, serato_bpm_lock=False,
                        export_tieup_parts=["role"])
        with mock.patch.object(sync_tab.settings_store, "current", return_value=mock.Mock(libconfig=lib)):
            self.write()
        raw = read_tags(self.file)["serato_markers"].encode("latin-1")
        self.assertEqual([(c.slot, c.name) for c in serato.parse_cues(raw)],
                         [(0, "A"), (1, "B"), (2, "Intro"), (3, "Drop")])
        self.assertFalse(serato.bpm_locked(raw))

    def test_an_edited_analysis_read_again_and_kept_hot_cues_said(self):
        # A-D written; then D removed in the editor (the stored analysis changed): read again, not the first one's;
        # with the file's hot cues kept, the D written before stays, which the note says
        cue = lambda label, point: JumpCue(label, "", point, point, point)   # noqa: E731
        beats = 0.5 * np.arange(64)
        stored = lambda labels: StoredAnalysis(   # noqa: E731
            duration_sec=32.0, beats=beats, tempo_segments=np.array([[0.0, 32.0, 120, 0.0, 4, 120]]),
            jump_cues=(JumpCueGroup(tuple(cue(x, 2.0 + 4 * i) for i, x in enumerate(labels)), 0),))
        for box in self.panel.tag_fields.values():
            box.setChecked(False)
        self.panel.cb_serato.setChecked(True)
        self.panel._library.analysis = stored("ABCD")
        self.write()
        self.panel._library.analysis = stored("ABC")
        lib = mock.Mock(serato_hot_cues="jumpcues", serato_keep_cues=True, serato_bpm_lock=True,
                        export_tieup_parts=["role"])
        with mock.patch.object(sync_tab.settings_store, "current", return_value=mock.Mock(libconfig=lib)):
            self.write()
        self.assertIn("The file's hot cues D stay", self.panel.tag_note.text())
        lib.serato_keep_cues = False
        with mock.patch.object(sync_tab.settings_store, "current", return_value=mock.Mock(libconfig=lib)):
            self.write()
        raw = read_tags(self.file)["serato_markers"].encode("latin-1")
        self.assertEqual([c.slot for c in serato.parse_cues(raw)], [0, 1, 2])

    def test_a_file_held_by_another_program_then_written(self):
        # Windows refuses to replace a file another program holds (Serato with the track loaded): said; the next
        # write's note back in the text's colour
        with mock.patch.object(sync_tab, "write_tags", side_effect=PermissionError(13, "Access is denied")):
            self.write(backup="")
        self.assertIn("Another program has the file open", self.panel.tag_note.text())
        self.assertIn(current_theme().danger, self.panel.tag_note.styleSheet())
        self.assertEqual(self.file.read_bytes(), self.original)
        self.write(backup="")
        self.assertEqual(self.panel.tag_note.text(), "Tags written")
        self.assertIn(current_theme().text, self.panel.tag_note.styleSheet())
        self.assertNotIn(current_theme().danger, self.panel.tag_note.styleSheet())

    def test_nothing_changing_no_confirmation(self):
        self.write(backup="")
        self.shown.clear()
        written = self.file.read_bytes()
        self.write()
        self.assertEqual(self.shown, [])
        self.assertEqual(self.file.read_bytes(), written)
        self.assertEqual(self.panel.tag_note.text(), "Already the same")


class _Tracks:
    """Several tracks' library: each track's stored values, its fields' sources none; a call waits for ``gate``."""
    def __init__(self, rows: list[TrackRow]):
        self.rows = {row.uid: row for row in rows}
        self.gate = threading.Event()
        self.threads = set()

    def read(self, job, *args, done, failed=None):
        raise AssertionError("several tracks are read on the batch's thread")

    def call(self, job, uid, *args, **kwargs):
        self.threads.add(threading.get_ident())
        self.gate.wait(5)
        if job is jobs.tag_values:
            return self.rows.get(uid), ""
        return {} if job is jobs.tag_sources else None


class WriteTagsOfTracksTests(unittest.TestCase):
    """Several tracks selected: every file read and written on a worker thread, one confirmation for all, a file
    that cannot be read said and the others written; what takes one track only off."""

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp())
        self.app = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.addCleanup(shutil.rmtree, self.app, ignore_errors=True)
        self.cfg = default_cfg()
        for patcher in (mock.patch.object(tag_backup, "app_folder", return_value=self.app),
                        mock.patch.object(sync_tab.settings_store, "current", return_value=self.cfg)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.files = []
        rows = []
        for i, title in enumerate(("ヴヴヴ", "Second")):
            path = self.dir / f"{i}.flac"
            sf.write(path, (0.1 * np.sin(np.arange(22050) / 10)).astype(np.float32), 22050, format="FLAC")
            self.files.append(path)
            rows.append(TrackRow(uid=f"{UID[:-1]}{i}", path=str(path), title=title, artist="vα-liv"))
        rows.append(TrackRow(uid=f"{UID[:-1]}9", path=str(self.dir / "gone.flac"), title="Gone", artist="x"))
        self.library = _Tracks(rows)
        self.panel = SyncTrackPanel(self.library)
        self.panel.set_tracks(rows)
        for field, box in self.panel.tag_fields.items():
            box.setChecked(field in ("title", "artist"))
        self.shown, self.warned = [], []

    def write(self, accept: bool = True):
        def tops(dialog):
            items = [dialog.tree.topLevelItem(i) for i in range(dialog.tree.topLevelItemCount())]
            return [(item.text(0), bool(item.data(0, changes_dialog._SKIPPED_ROLE))) for item in items]

        def exec_(dialog):
            self.shown.append(dialog)
            # shown at once, the files read meanwhile on the readers' threads: each a row saying so, the button
            # waiting for them (read while it is shown: it is freed once answered)
            self.first_tops = tops(dialog)
            self.assertTrue(dialog.reading())
            self.assertFalse(dialog.btn_ok.isEnabled())
            self.assertEqual(self.panel._tags_writing, "several")
            self.assertFalse(self.panel.btn_write_tags.isEnabled())
            self.library.gate.set()
            wait_until(lambda: not dialog.reading())
            self.tops = tops(dialog)
            self.shown_note = dialog.note.text()
            self.status = dialog._status.text()
            self.outcome = ""
            if accept and dialog.btn_ok.isEnabled():
                # written with the dialog open: its progress, then its outcome in it, Close to end it
                dialog.btn_ok.click()
                self.assertFalse(dialog.btn_ok.isEnabled())
                wait_until(lambda: self.panel._tags_writing is None)
                self.outcome = dialog._outcome.text()
                self.assertFalse(dialog.btn_ok.isVisible())
                self.assertEqual(dialog._cancel.text(), "Close")
                # what was written stays shown, no longer checkable
                written = dialog.tree.topLevelItem(0)
                self.assertFalse(written.flags() & QtCore.Qt.ItemIsUserCheckable)
            return QtWidgets.QDialog.Rejected

        with mock.patch.object(sync_tab.TagWriteDialog, "exec", exec_), \
                mock.patch.object(QtWidgets.QMessageBox, "exec",
                                  lambda box: self.warned.append((box.text(), box.detailedText()))):
            self.panel.write_tags()
            wait_until(lambda: self.panel._tags_writing is None)
        self.assertNotIn(threading.get_ident(), self.library.threads)

    def test_every_file_written_after_one_confirmation(self):
        self.write()
        self.assertEqual(len(self.shown), 1)
        self.assertEqual([text for text, _grey in self.first_tops],
                         [f"{name}: reading the file..." for name in ("0.flac", "1.flac", "gone.flac")])
        # read: in their places, the file not read greyed, not named in the note
        self.assertEqual(self.tops, [("0.flac", False), ("1.flac", False), ("gone.flac", True)])
        self.assertNotIn("gone", self.shown_note)
        self.assertEqual([read_tags(f).get("title") for f in self.files], ["ヴヴヴ", "Second"])
        self.assertEqual([read_tags(f).get("artist") for f in self.files], ["vα-liv", "vα-liv"])
        self.assertEqual(len(list((self.app / "backups" / "tags").rglob("*.mxtags"))), 2)
        for text in (self.outcome, self.panel.tag_note.text()):     # in the dialog and under the fields
            self.assertIn("Written: 2", text)
            self.assertIn("Failed: 1", text)
            self.assertNotIn("Gone", text)
        self.assertEqual(self.warned, [])      # each failure was greyed in the dialog: no box after it
        # written again: every file holds the values now: each greyed, nothing to write, the counts said after
        self.shown.clear()
        self.warned.clear()
        self.library.gate.clear()
        self.write()
        self.assertEqual(self.tops, [("0.flac", True), ("1.flac", True), ("gone.flac", True)])
        self.assertEqual(self.status, "Nothing to write.")
        self.assertIn("Already the same: 2", self.panel.tag_note.text())
        self.assertEqual(self.warned, [])      # the reasons were in the dialog: no box after it

    def test_cancelled_nothing_written(self):
        before = [f.read_bytes() for f in self.files]
        self.write(accept=False)
        self.assertEqual([f.read_bytes() for f in self.files], before)

    def test_closed_while_writing_stops_and_says_so(self):
        stop_after_first = threading.Event()
        real = self.panel._write_one

        def write_one(*args):
            stop_after_first.set()
            time.sleep(0.2)      # the dialog closed meanwhile
            return real(*args)

        def exec_(dialog):
            self.library.gate.set()
            wait_until(lambda: not dialog.reading())
            dialog.btn_ok.click()
            stop_after_first.wait(5)
            return QtWidgets.QDialog.Rejected       # closed while the first files are written

        with mock.patch.object(sync_tab, "BATCH_WRITERS", 1), \
                mock.patch.object(self.panel, "_write_one", write_one), \
                mock.patch.object(sync_tab.TagWriteDialog, "exec", exec_), \
                mock.patch.object(QtWidgets.QMessageBox, "exec",
                                  lambda box: self.warned.append((box.text(), box.detailedText()))):
            self.panel.write_tags()
            wait_until(lambda: self.panel._tags_writing is None)
        note = self.panel.tag_note.text()
        self.assertIn("Written: 1", note)
        self.assertIn("Not written (window closed): 1", note)
        self.assertEqual(len(self.warned), 1)      # the dialog gone: the failures counted in a box
        self.assertTrue(self.panel.btn_write_tags.isEnabled())

    def test_one_track_actions_off(self):
        self.assertEqual(self.panel.lbl_title.text(), "ヴヴヴ and 2 more")       # the first one, how many more
        self.assertEqual(self.panel.lbl_artist.text(), "vα-liv and 2 more")
        self.assertFalse(self.panel.btn_restore_tags.isEnabled())
        self.assertFalse(self.panel.cb_rekordbox_xml.isEnabled())
        self.assertTrue(self.panel.btn_write_tags.isEnabled())


class PhrasesOfTracksTests(unittest.TestCase):
    """Several tracks' rekordbox phrases: rekordbox's library walked once, every track planned on a worker thread,
    one preview (a track a row, the one picked previewed), the ones checked written; rekordbox's side patched."""

    def setUp(self):
        from analyzer.music.marks import Phrase
        from third_party import rekordbox_phrases
        self.rp = rekordbox_phrases
        self.dir = Path(tempfile.mkdtemp())
        self.addCleanup(shutil.rmtree, self.dir, ignore_errors=True)
        self.lib = mock.Mock(rekordbox_sync_enabled=True, rekordbox_xml_path="rekordbox.xml",
                             rekordbox_phrase_mood="mid", rekordbox_phrase_map="")
        patcher = mock.patch.object(sync_tab.settings_store, "current",
                                    return_value=mock.Mock(libconfig=self.lib, deckconfig=default_cfg().deckconfig))
        patcher.start()
        self.addCleanup(patcher.stop)
        rows = []
        for i in range(4):
            path = self.dir / f"{i}.flac"
            path.write_bytes(b"")
            rows.append(TrackRow(uid=f"{UID[:-1]}{i}", path=str(path), title=f"T{i}"))
        self.rows = rows
        self.analysis = StoredAnalysis(phrases=(Phrase(0.0, 8.0, "INTRO"), Phrase(8.0, 40.0, "VERSE")))
        library = mock.Mock()
        # the batch reads only the phrases and the length of each track (analysis_parts), never its waveform
        library.call.side_effect = lambda job, uid, *a: (
            self.analysis if job is analysis_jobs.analysis_parts and a == (sync_tab.PHRASE_KEYS, sync_tab.PHRASE_BLOCKS)
            else None)
        self.library = library     # read: a track's waveform when it is previewed (not answered here)
        self.panel = SyncTrackPanel(library, bus=mock.Mock())
        self.panel.set_tracks(rows)
        self.panel.cb_rekordbox_phrases.setChecked(True)

    def plan(self, changes: bool = True):
        return self.rp.PhrasePlan(ext=self.dir / "x.EXT", data=b"a", new=b"b" if changes else b"a",
                                  now=[("Intro", 0.0)], after=[("Intro", 0.0), ("Up", 8.0)], now_end=40.0,
                                  after_end=40.0, length=40.0, losses=[], off_grid=0.0)

    def test_planned_once_previewed_together_and_the_checked_written(self):
        rp, rows = self.rp, self.rows
        folders = {rows[0].path: self.dir / "a", rows[1].path: self.dir / "b",
                   rows[2].path: self.dir / "c", rows[3].path: rp.RekordboxError("not in rekordbox")}
        plans = {rows[0].path: self.plan(), rows[1].path: self.plan(), rows[2].path: self.plan(changes=False)}

        def plan(path, phrases, mood, mapping, folder=None):
            if isinstance(folder, Exception):
                raise folder
            return plans[path]

        shown, warned, written, outcome = [], [], [], []

        def preview(dialog):      # read while it is shown: it is freed once answered
            # shown at once, the tracks planned meanwhile; the button waiting for them
            self.assertTrue(dialog.reading())
            self.assertFalse(dialog._write.isEnabled())
            wait_until(lambda: not dialog.reading())
            shown.append([item[1] for item in dialog.items])
            self.assertEqual(len(dialog.findChildren(sync_tab.PhraseStrip)), 2)     # the first one's preview
            # its waveform asked for as it is previewed, none held for the batch
            self.assertIs(self.library.read.call_args.args[0], analysis_jobs.analysis)
            names = [dialog.list.topLevelItem(i).text(0) for i in range(dialog.list.topLevelItemCount())]
            self.assertEqual(names, ["0.flac", "1.flac", "2.flac", "3.flac"])
            # already in rekordbox, not planned: greyed in their places, why on a click
            for i in (2, 3):
                self.assertFalse(dialog.list.topLevelItem(i).flags() & QtCore.Qt.ItemIsUserCheckable)
                self.assertIn("not in rekordbox", dialog.list.topLevelItem(3).toolTip(0))
            dialog.list.topLevelItem(1).setCheckState(0, QtCore.Qt.Unchecked)                  # the second left as it is
            # written with the preview open: its outcome in it, Close to end it
            dialog._write.click()
            wait_until(lambda: self.panel._phrases_writing is None)
            outcome.append(dialog._outcome.text())
            self.assertEqual(dialog._cancel.text(), "Close")
            return QtWidgets.QDialog.Rejected

        with mock.patch.object(rp, "running", return_value=False), \
                mock.patch.object(rp, "analysis_folders", return_value=folders) as walked, \
                mock.patch.object(rp, "plan", side_effect=plan), \
                mock.patch.object(rp, "write", side_effect=lambda p, b: written.append((p, b)) or None), \
                mock.patch.object(sync_tab.PhraseWriteDialog, "exec", preview), \
                mock.patch.object(QtWidgets.QMessageBox, "exec",
                                  lambda box: warned.append((box.text(), box.detailedText()))):
            self.assertTrue(self.panel.btn_rekordbox_sync.isEnabled())
            self.panel.btn_rekordbox_sync.click()
            wait_until(lambda: self.panel._phrases_writing is None)
        walked.assert_called_once()
        self.assertEqual(shown, [["0.flac", "1.flac"]])
        self.assertEqual(written, [(plans[rows[0].path], "ext")])
        for text in (outcome[0], self.panel.phrase_note.text()):    # in the preview and under the button
            self.assertIn("Written: 1", text)
            self.assertIn("Already the same: 1", text)
            self.assertIn("Failed: 1", text)
            self.assertNotIn("T3", text)
        self.assertEqual(warned, [])       # each failure was greyed in the preview: no box after it

    def test_refused_while_rekordbox_runs(self):
        warned, seen = [], []

        def preview(dialog):
            wait_until(lambda: not dialog.reading())
            # said once over the list, every track greyed with it, nothing to write
            seen.append((dialog._note_area.widget().text(), dialog._status.text(), dialog._write.isEnabled()))
            return QtWidgets.QDialog.Rejected

        with mock.patch.object(self.rp, "running", return_value=True), \
                mock.patch.object(self.rp, "analysis_folders") as walked, \
                mock.patch.object(sync_tab.PhraseWriteDialog, "exec", preview), \
                mock.patch.object(QtWidgets.QMessageBox, "exec",
                                  lambda box: warned.append((box.text(), box.detailedText()))):
            self.panel.write_phrases()
            wait_until(lambda: self.panel._phrases_writing is None)
        walked.assert_not_called()
        ((note, status, can_write),) = seen
        self.assertIn("rekordbox is running", note)
        self.assertEqual((status, can_write), ("Nothing to write.", False))
        self.assertIn("Failed: 4", self.panel.phrase_note.text())
        self.assertEqual(warned, [])

    def test_one_track_actions_off(self):
        self.assertFalse(self.panel.btn_rekordbox_restore.isEnabled())
        self.assertFalse(self.panel.cb_rekordbox_xml.isEnabled())


class RekordboxSyncTests(unittest.TestCase):
    """Sync to Rekordbox XML: the request an edit's save sends, its outcome shown; off without the setting."""

    def setUp(self):
        from core.workflows.event_bus import EventBus
        self.bus = EventBus()
        self.asked = []
        self.bus.sig_rekordbox_sync_track_requested.connect(self.asked.append)
        self.lib = mock.Mock(rekordbox_sync_enabled=True, rekordbox_xml_path="rekordbox.xml")
        self.cfg = default_cfg()
        patcher = mock.patch.object(sync_tab.settings_store, "current",
                                    return_value=mock.Mock(libconfig=self.lib, deckconfig=self.cfg.deckconfig))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.row = TrackRow(uid=UID, path="ヴヴヴ.flac", title="ヴヴヴ")
        self.panel = SyncTrackPanel(_Library(self.row), bus=self.bus)
        self.panel.set_track(self.row)

    def request(self, uid=UID):
        return mock.Mock(mode="track", uid=uid, xml_path=Path("rekordbox.xml"))

    def test_the_tracks_request_and_its_outcome(self):
        self.assertTrue(self.panel.btn_rekordbox_sync.isEnabled())
        self.panel.sync_rekordbox()
        self.assertEqual(self.asked, [UID])
        self.bus.sig_rekordbox_sync_finished.emit(self.request(), mock.Mock(output_path=Path("rekordbox.xml")))
        self.assertTrue(self.panel.rekordbox_note.text().startswith("Written: rekordbox"))
        # a sync the tab did not ask for (an edit saved) shown nowhere here
        self.bus.sig_rekordbox_sync_failed.emit(self.request(), "disk full")
        self.assertNotIn("disk full", self.panel.rekordbox_note.text())
        self.panel.sync_rekordbox()
        self.bus.sig_rekordbox_sync_failed.emit(self.request(), "disk full")
        self.assertIn("disk full", self.panel.rekordbox_note.text())
        self.assertIn(current_theme().danger, self.panel.rekordbox_note.styleSheet())

    def test_xml_and_phrases_synced_by_one_button(self):
        # rekordbox's side patched (no library opened): both checked, one press: the XML asked at once, the stored
        # phrases planned in the settings' mood, previewed, written when accepted
        from analyzer.music.marks import Phrase
        from third_party import rekordbox_phrases
        self.lib.rekordbox_phrase_mood, self.lib.rekordbox_phrase_map = "high", "VERSE=down"
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "ヴヴヴ.flac"
            audio.write_bytes(b"")
            self.row = TrackRow(uid=UID, path=str(audio), title="ヴヴヴ")
            self.panel.set_track(self.row)
            self.assertTrue(self.panel.cb_rekordbox_xml.isChecked())
            self.assertFalse(self.panel.cb_rekordbox_phrases.isChecked())       # the XML only at the start
            self.panel.cb_rekordbox_phrases.setChecked(True)
            self.panel._library.analysis = StoredAnalysis(phrases=(Phrase(0.0, 8.0, "INTRO"),
                                                                   Phrase(8.0, 40.0, "VERSE")))
            plan = mock.Mock(now=[("Intro", 0.0)], after=[("Intro", 0.0), ("Down", 8.0)], now_end=40.0,
                             after_end=40.0, length=40.0, losses=["continued:SILENCE"], off_grid=0.2)
            asked, shown = [], []

            def preview(dialog):
                shown.append(dialog)
                return QtWidgets.QDialog.Accepted

            with mock.patch.object(rekordbox_phrases, "plan",
                                   side_effect=lambda p, ph, mood, mapping: asked.append((ph, mood, mapping)) or plan), \
                    mock.patch.object(rekordbox_phrases, "write", return_value=Path(folder) / "backup.EXT") as write, \
                    mock.patch.object(sync_tab.PhraseWriteDialog, "exec", preview):
                self.panel.btn_rekordbox_sync.click()
                wait_until(lambda: self.panel._phrases_writing is None)
            self.assertEqual(self.asked, [UID])                                   # the XML
            phrases, mood, mapping = asked[0]
            self.assertEqual([p.label for p in phrases], ["INTRO", "VERSE"])
            self.assertEqual((mood, mapping["VERSE"]), (rekordbox_phrases.MOOD_HIGH, "down"))
            (dialog,) = shown
            self.assertEqual(len(dialog.findChildren(sync_tab.PhraseStrip)), 2)  # rekordbox's now, then written
            texts = " ".join(label.text() for label in dialog.findChildren(QtWidgets.QLabel))
            self.assertIn("200 ms off rekordbox's beats", texts)                 # its grid is not the track's
            self.assertIn("SILENCE goes on with the phrase before it", texts)
            write.assert_called_once_with(plan, "ext")                            # the backup asked for
            self.assertIn("Phrases written", self.panel.phrase_note.text())
            # refused (rekordbox running): said in red, nothing written
            with mock.patch.object(rekordbox_phrases, "plan",
                                   side_effect=rekordbox_phrases.RekordboxError("rekordbox is running")):
                self.panel.write_phrases()
                wait_until(lambda: self.panel._phrases_writing is None)
            self.assertEqual(self.panel.phrase_note.text(), "rekordbox is running")
            self.assertIn(current_theme().danger, self.panel.phrase_note.styleSheet())

    def test_rekordbox_restored_from_a_chosen_backup(self):
        # rekordbox's side patched: the track's backups listed by when they were made, the one chosen put back
        from third_party import rekordbox_phrases
        with tempfile.TemporaryDirectory() as folder:
            audio = Path(folder) / "ヴヴヴ.flac"
            audio.write_bytes(b"")
            self.panel.set_track(TrackRow(uid=UID, path=str(audio), title="ヴヴヴ"))
            day = Path(folder) / "20261031"
            (day / "97db3 012715").mkdir(parents=True)
            ext = day / "97db3 013000 ANLZ0000.EXT"
            ext.write_bytes(b"PMAI")
            listed, put = [], []

            def choose(_parent, _title, _label, names, *_rest):
                listed.extend(names)
                return names[1], True

            with mock.patch.object(rekordbox_phrases, "analysis_folder", return_value=Path(folder) / "97db3"), \
                    mock.patch.object(rekordbox_phrases, "backups_of", return_value=[ext, day / "97db3 012715"]), \
                    mock.patch.object(rekordbox_phrases, "restore",
                                      side_effect=lambda b, f: put.append(b) or ["ANLZ0000.DAT", "ANLZ0000.EXT"]), \
                    mock.patch.object(QtWidgets.QInputDialog, "getItem", choose), \
                    mock.patch.object(QtWidgets.QMessageBox, "question", return_value=QtWidgets.QMessageBox.Yes):
                self.panel.btn_rekordbox_restore.click()
                wait_until(lambda: self.panel._phrases_writing is None)
            self.assertEqual(listed[0].split(" · ")[0], "2026-10-31 01:30:00")
            self.assertEqual(put, [day / "97db3 012715"])
            self.assertIn("ANLZ0000.DAT, ANLZ0000.EXT", self.panel.phrase_note.text())

    def test_the_choices_kept_for_the_next_track_and_start(self):
        # checked and unchecked: kept in deckconfig (deck.json), a tab made again shows them
        self.panel.cb_rekordbox_phrases.setChecked(True)
        self.panel.cb_rekordbox_xml.setChecked(False)
        self.panel.tag_fields["album"].setChecked(False)
        self.panel.tag_fields["bpm"].setChecked(True)
        self.panel.cb_serato.setChecked(True)
        deck = self.cfg.deckconfig
        self.assertEqual((deck.sync_rekordbox_xml, deck.sync_rekordbox_phrases), (False, True))
        self.assertEqual(deck.sync_tag_fields, ["title", "artist", "comment", "bpm", "serato"])
        again = SyncTrackPanel(_Library(self.row), bus=self.bus)
        self.assertTrue(again.cb_rekordbox_phrases.isChecked())
        self.assertFalse(again.cb_rekordbox_xml.isChecked())
        self.assertEqual([f for f, box in again.tag_fields.items() if box.isChecked()], ["title", "artist", "comment",
                                                                                         "bpm"])
        self.assertTrue(again.cb_serato.isChecked())

    def test_off_without_the_setting(self):
        self.lib.rekordbox_sync_enabled = False
        self.panel.set_track(self.row)
        self.assertFalse(self.panel.btn_rekordbox_sync.isEnabled())
        self.assertIn("Settings > Library > Rekordbox", self.panel.rekordbox_note.text())
        self.assertFalse(self.panel.cb_rekordbox_xml.isEnabled())
        self.panel.sync_rekordbox()
        self.assertEqual(self.asked, [])
        self.lib.rekordbox_sync_enabled = True
        self.panel.set_track(self.row)
        self.assertTrue(self.panel.btn_rekordbox_sync.isEnabled())
        self.assertEqual(self.panel.rekordbox_note.text(), "")


if __name__ == "__main__":
    unittest.main()
