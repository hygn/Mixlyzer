"""The track panel's Search Index and Tie-ups tabs and the works window, on a library of their own (offscreen Qt)."""
import os
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from core.tieups import domain as tieup
from core.settings.config import default_cfg
from core.workflows.event_bus import EventBus
from core.library import tieups
from core.library.db import LibraryDB
from core.library.version import CURRENT_LIBRARY_VERSION, write_library_version
from core.library.records import TrackRow
from core.library.service import LibraryService
from ui.library.tabs.tieup_editor import TieupPanel
from ui.windows.tieup_works import WorksWindow
from ui.library.tabs.track_search_index import SearchIndexPanel
from ui.widgets import ask

APP = QApplication.instance() or QApplication([])


class TrackPanelTabTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.lib = self._tmp.name
        write_library_version(self.lib, CURRENT_LIBRARY_VERSION)     # a library of this version
        self.db = LibraryDB(str(Path(self.lib) / "library.db"))
        self.db.connect()
        self.uids = [str(uuid4()) for _ in range(2)]
        for i, uid in enumerate(self.uids):
            self.db.upsert(TrackRow(uid=uid, path=f"{i}.wav", title=f"曲{i}", artist="歌手", added_ts=1))
        self.db.conn.commit()
        self.cfg = default_cfg()
        self.cfg.libconfig.libpath = self.lib
        self.bus = EventBus()
        self.updates = []
        self.bus.sig_lib_updated.connect(self.updates.append)
        # the library's owner: the panels ask it, its thread reads and writes
        self.library = LibraryService(self.lib, settings=lambda: self.cfg.searchconfig, bus=self.bus)
        self.settle()

    def settle(self) -> None:
        """The jobs asked so far run and their answers handed over (an answer may ask again: a few rounds)."""
        for _ in range(4):
            self.library.wait()

    def tearDown(self):
        self.library.close()
        self.db.close()
        self._tmp.cleanup()

    def test_search_index_tab_saves_readings_alone(self):
        panel = SearchIndexPanel(bus=self.bus, library=self.library, search_settings=lambda: self.cfg.searchconfig)
        panel.set_track(self.db.get_by_uid(self.uids[0]))
        self.settle()
        self.assertFalse(panel.has_changes())
        item = panel.tbl_readings.item(5, 0)
        item.setText("my reading")
        self.assertTrue(panel.has_changes())
        self.updates.clear()
        self.assertTrue(panel.apply())
        self.assertFalse(panel.has_changes())
        self.settle()
        self.assertIn(("my reading", "user"), self.db.readings(self.uids[0])["title"])
        self.assertEqual(self.db.get_by_uid(self.uids[0]).title, "曲0")      # the metadata untouched
        self.assertTrue(self.updates)

    def test_tieups_tab_and_the_works_window(self):
        w = tieup.Work("", "anime", [("ja-JP", "作品")])
        other = tieup.Work("", "game", [("ja-JP", "作品の別項目")])
        with self.db.conn:
            tieups.save_tieup(self.db.conn, self.uids[0], tieup.TieUp(w, "opening"))
            tieups.save_tieup(self.db.conn, self.uids[1], tieup.TieUp(other, "ending"))
        panel = TieupPanel(bus=self.bus, library=self.library, settings=lambda: self.cfg.searchconfig)
        panel.set_track(self.db.get_by_uid(self.uids[0]))
        self.settle()
        self.assertEqual(panel.box.table.rowCount(), 1)
        self.assertEqual(panel.track_uid(), self.uids[0])

        window = WorksWindow(self.bus, lambda: self.cfg, self.library)

        def find(text: str) -> None:        # typed, the pause waited out
            window.ed_find.setText(text)
            window._find_timer.stop()
            window._find_timer.timeout.emit()

        window.show_works()
        self.settle()
        self.assertEqual(window.table.rowCount(), 2)
        find("べつこうもく")                           # found by its reading
        self.assertEqual(window.table.rowCount(), 1)
        find("")
        # edited as a whole
        window._fill(w.id)
        self.assertEqual(window._current.id, w.id)
        window.tbl_titles.set_values([("ja-JP", "作品"), ("ko-KR", "작품")])
        self.assertTrue(window._changed())
        find("べつこうもく")       # the list narrowed past it: its edits kept in the editor
        find("")
        self.assertEqual(window._current.id, w.id)
        self.assertTrue(window._changed())
        self.assertTrue(window._save())
        self.assertFalse(window._changed())          # meanwhile stored as edited
        self.settle()
        self.assertEqual(tieups.work(self.db.conn, w.id).title("ko-KR"), "작품")
        self.assertEqual(window.list_tracks.count(), 1)     # its track, read by the owner
        # the other entry deleted (asked: yes)
        window._fill(other.id)
        with mock.patch.object(ask, "confirm", return_value=True):
            window._delete()
        self.settle()
        self.assertIsNone(tieups.work(self.db.conn, other.id))
        self.assertEqual(tieups.track_tieups(self.db.conn, self.uids[1]), [])
        self.assertEqual(window.table.rowCount(), 1)
        window.close()

    def test_find_on_the_web_per_track(self):
        """Find on the Web asked for a track, then another shown: its button usable there; the first's candidates
        come: its sure one added unasked, the status bar told; the shown track's come: the user picks."""
        from core.tieups.web import Candidate
        from core.workflows.tieup_web import Found
        from ui.library.tabs import tieup_editor
        asked, said = [], []
        self.bus.sig_request_tieup_lookup.connect(lambda uid, then, web: asked.append((uid, then, web)))
        self.bus.sig_status_message.connect(said.append)
        panel = TieupPanel(bus=self.bus, library=self.library, settings=lambda: self.cfg.searchconfig)
        box = panel.box
        first, second = self.uids
        panel.set_track(self.db.get_by_uid(first))
        self.settle()
        box.btn_web.click()
        self.assertEqual([(uid, web) for uid, _, web in asked], [(first, True)])
        self.assertFalse(box.btn_web.isEnabled())
        self.assertFalse(box.btn_local.isEnabled())         # one lookup at a time per track
        panel.set_track(self.db.get_by_uid(second))
        self.settle()
        self.assertTrue(box.btn_web.isEnabled())
        box.btn_web.click()
        sure = Candidate(tieup.Work("", "anime", [("ja-JP", "作品")]), "opening", sure=True)
        unsure = Candidate(tieup.Work("", "game", [("ja-JP", "別作品")]), "ending")
        asked[0][1](Found(first, [unsure, sure]))           # the track not shown: no box
        self.settle()
        self.assertEqual([t.work.title("ja-JP") for t in tieups.track_tieups(self.db.conn, first)], ["作品"])
        self.assertEqual(len(said), 1)
        self.assertIn("曲0", said[0])
        self.assertFalse(box.btn_web.isEnabled())           # the shown track's still looked up

        class Picked:                                        # the user's pick: the unsure one
            def __init__(self, candidates, _parent, _web=True):
                self.candidates = candidates

            def exec(self):
                return tieup_editor.QDialog.Accepted

            def chosen(self):
                return [self.candidates[0]]

        with mock.patch.object(tieup_editor, "WebCandidatesDialog", Picked):
            asked[1][1](Found(second, [unsure, sure]))
        self.settle()
        self.assertEqual([t.work.title("ja-JP") for t in tieups.track_tieups(self.db.conn, second)], ["別作品"])
        self.assertTrue(box.btn_web.isEnabled())
        self.assertEqual(box.table.rowCount(), 1)

    def test_find_locally_per_track(self):
        """Find Locally asks the table alone (the web not asked); while it looks, both lookups wait; nothing found:
        the box says the theme song list has none."""
        from core.workflows.tieup_web import Found
        from ui.library.tabs import tieup_editor
        asked = []
        self.bus.sig_request_tieup_lookup.connect(lambda uid, then, web: asked.append((uid, then, web)))
        panel = TieupPanel(bus=self.bus, library=self.library, settings=lambda: self.cfg.searchconfig)
        box = panel.box
        panel.set_track(self.db.get_by_uid(self.uids[0]))
        self.settle()
        box.btn_local.click()
        self.assertEqual([(uid, web) for uid, _, web in asked], [(self.uids[0], False)])
        self.assertEqual((box.btn_local.isEnabled(), box.btn_web.isEnabled()), (False, False))
        self.assertNotEqual(box.btn_local.text(), box.btn_web.text())     # the one asked says it looks
        with mock.patch.object(tieup_editor.QMessageBox, "information") as said:
            asked[0][1](Found(self.uids[0], []))
        self.assertIn(tieup_editor.tr("The theme song list has no tie-up for this track."), said.call_args.args)
        self.assertEqual((box.btn_local.isEnabled(), box.btn_web.isEnabled()), (True, True))


if __name__ == "__main__":
    unittest.main()
