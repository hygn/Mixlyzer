"""The library widget on a library of its own (offscreen Qt): the track table made from the owner's snapshot, the text
search and its modes, the phrase / transition filters, a library update changing only the rows it touches, the
selection acted on, playlists (an entry by its position), Variants, a folder's files, Search by Music's results, the
track panel following the selection and the remove action asking first."""
import json
import os
import tempfile
import threading
import unittest
from dataclasses import replace
from types import SimpleNamespace
from unittest import mock
from uuid import uuid4

import numpy as np

from unit.ui_tests.qt_env import APP, isolated

from PySide6 import QtCore, QtGui, QtWidgets
from PySide6.QtWidgets import QDialog, QMessageBox, QTreeWidgetItemIterator

from analyzer.audio.wave_overview import WaveOverview
from analyzer.music.key_names import idx_to_labels
from analyzer.search import variants as fpm
from analyzer.search.music.search import MusicMatch
from core.analysis_library.stored import StoredAnalysis
from core.library import jobs
from core.library import variants as variant_store
from core.library.db import LibraryDB
from core.library.version import CURRENT_LIBRARY_VERSION, write_library_version
from core.library.records import BpmSegmentRow, TrackRow
from core.library.service import LibraryService
from core.settings.config import default_cfg
from core.tieups.domain import TieUp, Work
from core.track.model import DataModel
from core.workflows.event_bus import EventBus
from ui.library import sources as sources_module
from ui.library.common import (LIBRARY_SOURCE, MUSIC_SOURCE, Source, SourceKind, _PLAYLIST_TRACKS_MIME,
    _SOURCE_KIND_ROLE, _SOURCE_VALUE_ROLE)
from ui.library.widget import LibraryWidget
from ui.windows.reanalyze_dialog import ReanalyzeDialog
from ui.windows.reload_tags_dialog import ReloadTagsDialog
from ui.theme import current_theme
from ui.widgets import ask

_ISOLATION = None
TITLE, ARTIST, ALBUM, BPM, KEY, DURATION, RATING, PATH, INDEX = (
    LibraryWidget.HEADERS.index(h) for h in ("Title", "Artist", "Album", "BPM", "Key", "Duration", "Rating", "Path",
                                             "#"))


def setUpModule():
    global _ISOLATION
    _ISOLATION = isolated()


def tearDownModule():
    _ISOLATION.close()


def features(seed: int, n: int = 600, bpm: float = 150.0) -> tuple:
    """A synthetic song's beats, overview bands and length (as the Variants' fingerprints read them)."""
    rng = np.random.default_rng(seed)
    bands = rng.integers(40, 250, size=(2048, 12)).astype(np.uint8)
    wave = WaveOverview(np.zeros((0, 2), np.int8), np.ones(1, np.float32), bands, np.ones(12, np.float32))
    return np.arange(n) * 60.0 / bpm, wave, n * 60.0 / bpm


def tree_items(tree):
    it = QTreeWidgetItemIterator(tree)
    while it.value():
        yield it.value()
        it += 1


class LibraryWidgetTests(unittest.TestCase):
    SONGS = (  # title, artist, album, bpm, key, duration, rating, added
        ("あのね", "歌手", "Album One", 128.0, 0, 200.0, 3, 1000),
        ("Hello World", "Band", "", 140.0, 5, 180.0, 0, 2000),
        ("Third Song", "Other", "Album One", 125.0, 12, 240.0, 5, 3000),
    )

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.lib = self._tmp.name
        self.music = os.path.join(self.lib, "music")
        os.makedirs(self.music)
        write_library_version(self.lib, CURRENT_LIBRARY_VERSION)     # a library of this version
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        self.uids, self.paths = [], []
        for i, (title, artist, album, bpm, key, duration, rating, added) in enumerate(self.SONGS):
            uid, path = str(uuid4()), os.path.join(self.music, f"{i}.wav")
            open(path, "wb").close()
            db.upsert(TrackRow(uid=uid, path=path, title=title, artist=artist, album=album, bpm=bpm, key=key,
                               duration=duration, rating=rating, added_ts=added))
            self.uids.append(uid)
            self.paths.append(path)
        # Hello World's tempo changes 125 -> 129 (the BPM transition filter's default values)
        db.replace_bpm_segments(self.uids[1], [BpmSegmentRow(self.uids[1], 0, 0.0, 90.0, 90.0, 125.0),
                                               BpmSegmentRow(self.uids[1], 1, 90.0, 180.0, 90.0, 129.0)])
        db.conn.commit()
        db.close()
        self.cfg = default_cfg()
        self.cfg.libconfig.libpath = self.lib
        self.cfg.libconfig.local_music_directories = [self.music]
        self.bus = EventBus()
        self.library = LibraryService(self.lib, settings=lambda: self.cfg.searchconfig, bus=self.bus)
        self.library.refresh()
        self.settle()
        self.model = DataModel()
        self.w = LibraryWidget(self.bus, self.cfg, self.library, model=self.model)
        self.queued = []         # the files the analysis queue's stand-in took to analyze, each with its then
        self.bus.sig_request_analyze_files.connect(self._queue_files)

    def _queue_files(self, paths, then) -> None:
        """AnalysisWorkflow.analyze_files' stand-in: a library track's uid told at once, another file queued (its
        analysis ended by the test: its then called)."""
        for path in paths:
            row = self.library.snapshot.find_file(path)
            if row is None:
                self.queued.append((path, then))
            elif then is not None:
                then(row.uid)

    def analyzed(self) -> list:
        return [os.path.normcase(path) for path, _then in self.queued]

    def tearDown(self):
        self.w.close()
        self.w.deleteLater()
        self.settle()
        self.library.close()
        self._tmp.cleanup()

    # ---- helpers ----
    def settle(self) -> None:
        """A drop's or a local folder's thread done and its answer taken (the GUI's), the playlists' additions
        written (their delay not waited), then the owner's jobs."""
        for _ in range(500):
            QtCore.QCoreApplication.processEvents()
            if not any(t.name in ("LibraryDrop", "LocalFolder") for t in threading.enumerate()):
                break
            QtCore.QThread.msleep(5)
        QtCore.QCoreApplication.processEvents()
        w = getattr(self, "w", None)
        if w is not None and w._playlist_add_timer.isActive():
            w._playlist_add_timer.stop()
            w._write_playlist_adds()
        for _ in range(4):
            self.library.wait()

    def apply_update(self) -> None:
        """The owner's writes done and the library update applied (its delay waited out)."""
        self.settle()
        self.w._library_timer.stop()
        self.w._apply_library_update()

    def search(self, text: str, mode: str = "All") -> None:
        self.w.cb_column.setCurrentIndex(self.w.cb_column.findData(mode))
        self.w.e_search.setText(text)
        self.w._search_timer.stop()
        self.w._search_timer.timeout.emit()

    def column(self, col: int) -> list[str]:
        """The column's texts in the rows shown."""
        return [self.cell(r, col) for r in range(self.w.table.rowCount())]

    def cell(self, row: int, col: int, role=QtCore.Qt.DisplayRole):
        return self.w.table.model().index(row, col).data(role)

    def row_of(self, uid: str) -> int:
        return next(r for r in range(self.w.table.rowCount()) if self.w._row_uid(r) == uid)

    def source(self, kind: str, value=None):
        return next(i for i in tree_items(self.w.source_tree) if i.data(0, _SOURCE_KIND_ROLE) == kind and (
            value is None or i.data(0, _SOURCE_VALUE_ROLE) == value))

    # ---- the table ----
    def test_rows_made_from_the_snapshot_newest_first(self):
        self.assertEqual(self.column(TITLE), ["Third Song", "Hello World", "あのね"])
        row = self.row_of(self.uids[0])
        self.assertEqual(self.cell(row, BPM), "128.00")
        self.assertEqual(self.cell(row, KEY), " / ".join(idx_to_labels(0)))    # 8B / C
        self.assertEqual(self.cell(row, DURATION), "03:20")
        self.assertEqual(self.cell(row, RATING), "★★★☆☆")
        self.assertEqual(self.cell(row, PATH), self.paths[0])

    def test_bpm_column_sorts_by_number(self):
        self.w.table.sortByColumn(BPM, QtCore.Qt.AscendingOrder)
        self.assertEqual(self.column(BPM), ["125.00", "128.00", "140.00"])

    def test_key_column_sorts_in_the_alphanumeric_order(self):
        self.w.table.sortByColumn(KEY, QtCore.Qt.AscendingOrder)
        self.assertEqual([k.split(" ")[0] for k in self.column(KEY)], ["5A", "7B", "8B"])

    # ---- the text search ----
    def test_typing_applies_once_it_pauses(self):
        self.w.e_search.setText("hello")
        self.assertTrue(self.w._search_timer.isActive())
        self.assertEqual(len(self.column(TITLE)), 3)           # not yet
        self.w._search_timer.stop()
        self.w._search_timer.timeout.emit()
        self.assertEqual(self.column(TITLE), ["Hello World"])

    def test_search_modes_look_in_their_column(self):
        self.search("hello")
        self.assertEqual(self.column(TITLE), ["Hello World"])
        self.search("band", "Artist")
        self.assertEqual(self.column(TITLE), ["Hello World"])
        self.search("band", "Title")
        self.assertEqual(self.column(TITLE), [])
        self.search("album one", "Album")
        self.assertEqual(self.column(TITLE), ["Third Song", "あのね"])
        self.search(idx_to_labels(5)[0].lower(), "Key")
        self.assertEqual(self.column(TITLE), ["Hello World"])
        self.search("")
        self.assertEqual(len(self.column(TITLE)), 3)

    def test_titles_found_by_their_reading(self):
        self.search("anone", "Title")
        self.assertEqual(self.column(TITLE), ["あのね"])
        self.search("아노네")
        self.assertEqual(self.column(TITLE), ["あのね"])

    def retitle(self, songs: list[tuple[str, str]]) -> None:
        """The tracks' titles and artists replaced, in their order."""
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        for uid, (title, artist) in zip(self.uids, songs):
            db.upsert(replace(db.get_by_uid(uid), title=title, artist=artist))
        db.conn.commit()
        db.close()
        self.library.refresh()
        self.apply_update()

    def test_a_query_shows_its_best_matches_first_until_a_column_is_chosen(self):
        # newest first (Added): the whole name last; the query puts it first, its sort indicator hidden
        self.retitle([("ちょこれいと", "x"), ("みんなのちょこ", "x"), ("ちょこ", "x")])
        self.w.table.sortByColumn(TITLE, QtCore.Qt.DescendingOrder)
        self.search("초코")
        header = self.w.table.horizontalHeader()
        self.assertEqual(self.column(TITLE), ["ちょこ", "ちょこれいと", "みんなのちょこ"])
        self.assertFalse(header.isSortIndicatorShown())
        # a column chosen: its order while the query stays
        self.w.table.sortByColumn(TITLE, QtCore.Qt.AscendingOrder)
        self.assertTrue(header.isSortIndicatorShown())
        order = self.column(TITLE)
        self.search("ちょこ")
        self.assertEqual(self.column(TITLE), order)
        # cleared: the column's order; the next query its best matches first again
        self.search("")
        self.search("초코")
        self.assertEqual(self.column(TITLE)[0], "ちょこ")
        self.assertFalse(header.isSortIndicatorShown())

    def test_initials_search(self):
        self.retitle([("千本桜", "黒うさP"), ("다시 만난 세계", "소녀시대"), ("Butter-Fly", "和田光司")])
        self.search("ㄷㅅㅁㄴ")
        self.assertEqual(self.column(TITLE), ["다시 만난 세계"])
        self.search("ㅅㅂㅅㅋㄹ")                                    # 千本桜 as Korean spells its reading
        self.assertEqual(self.column(TITLE), ["千本桜"])
        self.search("ㅅㄴㅅㄷ", "Title")                            # 소녀시대: the artist, not the title
        self.assertEqual(self.column(TITLE), [])
        self.search("ㅅㄴㅅㄷ", "Artist")
        self.assertEqual(self.column(TITLE), ["다시 만난 세계"])
        self.search("etas")                                            # ㄷㅅㅁㄴ typed without 한/영
        self.assertEqual(self.column(TITLE), ["다시 만난 세계"])
        self.cfg.searchconfig.query_initials_keys = False
        self.search("etas")
        self.assertEqual(self.column(TITLE), [])
        self.cfg.searchconfig.query_initials = False                 # read as the other queries are
        self.search("ㄷㅅㅁㄴ")
        self.assertEqual(self.column(TITLE), [])

    def test_several_words_each_found_in_any_field(self):
        # the artist's name and a word of the title's reading, in either order; every word in the track
        self.retitle([("自宅待機", "ななひら"), ("Endless Loop", "ななひら"), ("Hello World", "Band")])
        for query in ("nanahira jitaku", "jitaku nanahira", "ななひら - 自宅"):
            self.search(query)
            self.assertEqual(self.column(TITLE), ["自宅待機"], query)
        self.search("nanahira hello")                       # a word no track of hers holds
        self.assertEqual(self.column(TITLE), [])
        # the whole query found first (a title with a space in it), then the tracks holding every word
        self.retitle([("World Hello", "x"), ("Hello World", "y"), ("Other", "z")])
        self.search("hello world")
        self.assertEqual(self.column(TITLE), ["Hello World", "World Hello"])
        self.w.cb_as_written.setChecked(True)               # the words as written alike
        self.search("world hello")
        self.assertEqual(self.column(TITLE), ["World Hello", "Hello World"])

    def test_as_written_finds_the_text_alone(self):
        self.retitle([("恋♡カナ", "歌手"), ("Hello World", "Band"), ("다시 만난 세계", "소녀시대")])
        self.search("koi")                                   # by its reading
        self.assertEqual(self.column(TITLE), ["恋♡カナ"])
        self.w.cb_as_written.setChecked(True)
        self.assertFalse(self.w.cb_fuzzy.isEnabled())
        self.search("koi")                                   # not by its reading
        self.assertEqual(self.column(TITLE), [])
        self.search("恋カナ")                                 # ♡ skipped on the title's side
        self.assertEqual(self.column(TITLE), ["恋♡カナ"])
        self.search("恋☆カナ")                                # and on the query's
        self.assertEqual(self.column(TITLE), ["恋♡カナ"])
        self.search("ＨＥＬＬＯ")                              # full-width and case alike
        self.assertEqual(self.column(TITLE), ["Hello World"])
        self.search("ㄷㅅㅁㄴ")                               # no 초성 search
        self.assertEqual(self.column(TITLE), [])
        self.w.cb_as_written.setChecked(False)
        self.assertTrue(self.w.cb_fuzzy.isEnabled())

    def test_names_sorted_as_written_or_by_reading(self):
        # by reading every script in one order: Butter-Fly read by its letters (붓테르, ブッテル), 다시 by its
        # reading in 五十音 (だし)
        self.retitle([("千本桜", "黒うさP"), ("다시 만난 세계", "소녀시대"), ("Butter-Fly", "和田光司")])
        for order, titles in (("text", ["Butter-Fly", "千本桜", "다시 만난 세계"]),
                              ("hangul", ["다시 만난 세계", "Butter-Fly", "千本桜"]),     # 다시, 붓테르, 센본사쿠라
                              ("gojuon", ["千本桜", "다시 만난 세계", "Butter-Fly"]),     # せ, だ, ぶ
                              ("abc", ["Butter-Fly", "다시 만난 세계", "千本桜"])):      # dasi, senbon
            self.cfg.searchconfig.name_sort = order
            self.library.take_settings()
            self.apply_update()
            self.w.table.sortByColumn(TITLE, QtCore.Qt.AscendingOrder)
            self.assertEqual(self.column(TITLE), titles, order)

    def test_tieups_sorted_by_the_orders_language_and_found_by_reading(self):
        works = {  # track -> its work's titles: Japanese, Korean, English
            0: [("ja-JP", "ご注文はうさぎですか？"), ("ko-KR", "주문은 토끼입니까?"), ("en-US", "Is the Order a Rabbit?")],
            1: [("ja-JP", "ヤマノススメ"), ("ko-KR", "야마노스스메"), ("en-US", "Encouragement of Climb")],
            2: [("ja-JP", "ゆるゆり"), ("ko-KR", "유루유리"), ("en-US", "YuruYuri")],
        }
        for k, titles in works.items():
            self.library.write(jobs.save_tieup, self.uids[k], TieUp(Work("", titles=titles), "opening", 1))
        self.apply_update()
        tieup_col = LibraryWidget.HEADERS.index("Tie-up")
        gochiusa, yamanosusume, yuruyuri = "あのね", "Hello World", "Third Song"      # the tracks' titles
        # each order by its language's title, whatever the UI's (here English: the column shows those)
        for order, titles in (("gojuon", [gochiusa, yamanosusume, yuruyuri]),     # ご, ヤ, ゆ
                              ("hangul", [yamanosusume, yuruyuri, gochiusa]),     # 야, 유, 주
                              ("abc", [yamanosusume, gochiusa, yuruyuri])):       # Encouragement, Is, YuruYuri
            self.cfg.searchconfig.name_sort = order
            self.library.take_settings()
            self.apply_update()
            self.w.table.sortByColumn(tieup_col, QtCore.Qt.AscendingOrder)
            self.assertEqual(self.column(TITLE), titles, order)
        self.search("ㄱㅈㅁㅇㅇㅅㄱ", "Tie-up")     # ご注文はうさぎ as Korean spells its reading (고주몬와우사기)
        self.assertEqual(self.column(TITLE), [gochiusa])

    def test_columns_shown_in_the_settings_order(self):
        header = self.w.table.horizontalHeader()
        shown = lambda: [LibraryWidget.HEADERS[header.logicalIndex(v)] for v in range(header.count())
                         if not header.isSectionHidden(header.logicalIndex(v))]
        self.assertEqual(shown(), list(self.cfg.viewconfig.library_columns))      # the earlier columns at first
        self.w.set_columns(["Album", "Disc", "Track", "Nonesuch", "Title", "Album"])
        self.assertEqual(shown(), ["Album", "Disc", "Track", "Title"])            # unknown and repeated left out
        modes = [self.w.cb_column.itemData(i) for i in range(self.w.cb_column.count())]
        self.assertEqual(modes, ["All", "Album", "Disc", "Track", "Title"])       # the search's columns follow
        self.search("band")                                                       # All: the shown columns only
        self.assertEqual(self.column(TITLE), [])
        self.w.set_columns([])
        self.assertEqual(shown(), ["Title"])

    def test_an_album_sorted_by_disc_and_track(self):
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        for uid, (disc, track) in zip(self.uids, ((2, 1), (None, None), (1, 7))):
            row = db.get_by_uid(uid)
            db.upsert(replace(row, album="Album One", disc_no=disc, track_no=track))
        db.conn.commit()
        db.close()
        self.library.refresh()
        self.apply_update()
        album = LibraryWidget.HEADERS.index("Album")
        self.w.table.sortByColumn(album, QtCore.Qt.AscendingOrder)
        self.assertEqual(self.column(TITLE), ["Hello World", "Third Song", "あのね"])   # none, 1-7, 2-1
        self.assertEqual(self.column(LibraryWidget.HEADERS.index("Track")), ["", "7", "1"])
        self.assertEqual(self.w.cb_column.findData("Track"), -1)                  # not shown: not searched alone
        self.w.set_columns(["Title", "Track"])
        self.search("7", "Track")
        self.assertEqual(self.column(TITLE), ["Third Song"])

    def test_sort_index_rebuilt(self):
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        try:
            db.conn.execute("UPDATE track_name_keys SET hangul = 'x';")
            db.conn.commit()
        finally:
            db.close()
        made = []
        self.library.write(jobs.rebuild_name_keys, done=made.append)
        self.settle()
        self.assertEqual(made, [9])                    # 3 tracks' title, artist, album
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        try:
            self.assertNotIn("x", {k for keys in db.name_keys("hangul")[1].values() for k in keys.values()})
        finally:
            db.close()

    def test_name_keys_stored_and_made_again_for_other_rules(self):
        self.retitle([("千本桜", "黒うさP"), ("다시 만난 세계", "소녀시대"), ("Butter-Fly", "和田光司")])
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        try:
            initials, sort = db.name_keys("hangul")
            self.assertIn("ㄷㅅㅁㄴㅅㄱ", initials[self.uids[1]]["title"])
            self.assertEqual(sort[self.uids[0]]["title"], "센본사쿠라")
            # keys of other rules (an earlier version's) or none: made again
            db.conn.execute("UPDATE track_name_keys SET rules = -1, hangul = '' WHERE track_uid = ?;", (self.uids[0],))
            db.conn.execute("DELETE FROM track_name_keys WHERE track_uid = ?;", (self.uids[1],))
            db.conn.commit()
            self.assertEqual(db.refresh_name_keys(), 6)
            self.assertEqual(db.refresh_name_keys(), 0)
            initials, sort = db.name_keys("hangul")
            self.assertEqual(sort[self.uids[0]]["title"], "센본사쿠라")
            self.assertIn("ㄷㅅㅁㄴㅅㄱ", initials[self.uids[1]]["title"])
        finally:
            db.close()

    def test_clear_removes_every_condition(self):
        self.search("hello")
        self.w.cb_transition_bpm.setChecked(True)
        self.w.btn_clear_filters.click()
        self.settle()
        self.assertEqual(self.w.e_search.text(), "")
        self.assertFalse(self.w.cb_transition_bpm.isChecked())
        self.assertEqual(len(self.column(TITLE)), 3)

    def test_bpm_transition_filter_and_the_text_joined_by_and_or(self):
        self.w.cb_transition_bpm.setChecked(True)          # 125 -> 129, the editors' defaults
        self.w._search_timer.stop()
        self.w._apply_filter()                             # asked of the owner; applied when it answers
        self.settle()
        self.assertEqual(self.column(TITLE), ["Hello World"])
        self.w.match_toggle.setChecked(True)               # OR
        self.search("third")
        self.settle()
        self.assertEqual(self.column(TITLE), ["Third Song", "Hello World"])
        self.w.match_toggle.setChecked(False)              # AND
        self.w._search_timer.stop()
        self.w._apply_filter()
        self.assertEqual(self.column(TITLE), [])

    # ---- the selection ----
    def test_rows_left_out_never_acted_on(self):
        self.w.table.selectAll()
        self.search("hello")
        self.assertEqual(self.w._selected_uids(), [self.uids[1]])
        self.assertEqual(len(self.w.table.selectionModel().selectedRows()), 1)    # the others deselected
        self.w.table.selectAll()                           # Ctrl+A: the rows shown
        self.assertEqual(self.w._selected_rows(), [self.row_of(self.uids[1])])
        self.assertEqual(self.w._selected_paths(), [self.paths[1]])
        self.search("")
        self.assertEqual(self.w._selected_uids(), [self.uids[1]])               # shown again, not selected

    def test_the_selection_follows_its_track_when_sorted(self):
        self.w._select_row(self.row_of(self.uids[0]))
        self.w.table.sortByColumn(TITLE, QtCore.Qt.AscendingOrder)
        self.assertEqual(self.column(TITLE), ["Hello World", "Third Song", "あのね"])
        self.assertEqual(self.w._selected_uids(), [self.uids[0]])
        self.assertEqual(self.w._row_uid(self.w.table.currentRow()), self.uids[0])

    def test_selected_rows_from_the_ranges_as_qt_lists_them(self):
        table, model = self.w.table, self.w.table.model()
        table.selectAll()
        self.assertEqual(table.selected_rows(), [0, 1, 2])
        selection = QtCore.QItemSelection()                 # two ranges, the second given first, overlapping
        for top, bottom in ((1, 2), (0, 1)):
            selection.select(model.index(top, 0), model.index(bottom, model.columnCount() - 1))
        table.selectionModel().select(selection, QtCore.QItemSelectionModel.ClearAndSelect)
        self.assertEqual(table.selected_rows(), sorted({i.row() for i in table.selectionModel().selectedRows()}))
        self.assertEqual(table.selected_rows(), [0, 1, 2])
        table.selectionModel().select(model.index(1, 0), QtCore.QItemSelectionModel.Deselect
                                      | QtCore.QItemSelectionModel.Rows)
        self.assertEqual(table.selected_rows(), sorted({i.row() for i in table.selectionModel().selectedRows()}))
        self.assertEqual(self.w._selected_uids(), [self.w._row_uid(0), self.w._row_uid(2)])

    def test_the_header_never_reads_the_tracks_selection(self):
        # Qt's header asks at each paint whether its columns are selected, every selected row's cells through the
        # model: on a selection of its own, Ctrl+A over a library paints at once
        header = self.w.table.horizontalHeader()
        self.assertIsNot(header.selectionModel(), self.w.table.selectionModel())
        self.w.table.selectAll()
        self.assertFalse(header.selectionModel().hasSelection())

    def test_step_selection_skips_hidden_rows(self):
        self.search("o")             # all three
        self.search("song", "Title")
        self.w._step_selection(1)
        self.assertEqual(self.w._selected_uids(), [self.uids[2]])
        self.w._step_selection(1)    # nothing shown after it
        self.assertEqual(self.w._selected_uids(), [self.uids[2]])

    # ---- library updates ----
    def test_an_update_keeps_the_rows_selected(self):
        self.w._select_row(self.row_of(self.uids[0]))
        new_uid = str(uuid4())
        self.library.write(jobs.save_track, TrackRow(uid=new_uid, path=os.path.join(self.music, "n.wav"),
                                                     title="Newest", added_ts=4000), False)
        changed = self.library.snapshot.track(self.uids[1])
        self.library.write(jobs.save_track, replace(changed, title="Hello Again"), False)
        self.library.write(jobs.remove_tracks, [self.uids[2]])
        self.apply_update()
        self.assertEqual(self.column(TITLE), ["Newest", "Hello Again", "あのね"])     # each in its sorted place
        self.assertEqual(self.w._selected_uids(), [self.uids[0]])

    def test_the_search_kept_over_an_update(self):
        self.search("hello")
        for title, added in (("Hello Again", 4000), ("Unrelated", 5000)):
            self.library.write(jobs.save_track, TrackRow(uid=str(uuid4()), path=os.path.join(self.music, title),
                                                         title=title, added_ts=added), False)
        self.apply_update()
        self.assertEqual(self.column(TITLE), ["Hello Again", "Hello World"])
        self.assertEqual(len(self.w._all_tracks), 5)

    def test_updates_in_a_row_applied_once(self):
        calls = []
        with mock.patch.object(self.w, "_refresh_current_source", side_effect=lambda **k: calls.append(k)):
            self.bus.sig_lib_updated.emit(list(self.library.snapshot.tracks))
            self.bus.sig_lib_updated.emit(list(self.library.snapshot.tracks))
            self.assertTrue(self.w._library_timer.isActive())
            self.w._library_timer.stop()
            self.w._apply_library_update()
            self.w._apply_library_update()      # nothing pending
        self.assertEqual(len(calls), 1)

    # ---- removing ----
    def test_remove_asks_first_no_by_default(self):
        self.w._select_row(self.row_of(self.uids[1]))
        synced = []
        self.bus.sig_rekordbox_sync_track_requested.connect(synced.append)
        with mock.patch.object(ask, "confirm", return_value=False) as asked:
            self.w._on_remove_selected()
        self.assertIn("Hello World", asked.call_args.args[2])
        self.assertEqual(asked.call_args.args[3], "Remove")             # the button says what it does
        self.assertFalse(asked.call_args.kwargs.get("default", False))   # Cancel by default
        self.apply_update()
        self.assertEqual(len(self.library.snapshot.tracks), 3)
        with mock.patch.object(ask, "confirm", return_value=True):
            self.w._on_remove_selected()
        self.apply_update()
        self.assertIsNone(self.library.snapshot.track(self.uids[1]))
        self.assertEqual(self.column(TITLE), ["Third Song", "あのね"])
        self.assertEqual(synced, [self.uids[1]])

    def test_removing_the_decks_track_unloads_it(self):
        unloaded = []
        self.bus.sig_unload_track_requested.connect(lambda: unloaded.append(True))
        self.w._loaded_uid = self.uids[0]                 # the deck holds the first track
        self.w._select_row(self.row_of(self.uids[1]))
        with mock.patch.object(ask, "confirm", return_value=True):
            self.w._on_remove_selected()
        self.apply_update()
        self.assertEqual(unloaded, [])                    # another track removed: the deck keeps its own
        self.w._select_row(self.row_of(self.uids[0]))
        with mock.patch.object(ask, "confirm", return_value=True):
            self.w._on_remove_selected()
        self.apply_update()
        self.assertEqual(unloaded, [True])

    def test_one_track_actions_off_while_several_are_selected(self):
        handlers = self.w.shortcut_handlers()
        self.w.table.selectAll()
        with mock.patch.object(self.w, "_on_activate") as activate, \
                mock.patch.object(self.w, "open_track_panel") as opened:
            for action in ("library.load", "library.edit_track", "library.search_index_track",
                           "library.tieups_track", "library.rebuild_fingerprints", "library.find_tieups_on_web",
                           "library.rekordbox_sync_track", "library.render_audio"):
                handlers[action]()
            activate.assert_not_called()
            opened.assert_not_called()
            handlers["library.sync_track"]()                  # several tracks' tab: opened
            opened.assert_called_once()
            self.w.table.clearSelection()
            self.w._select_row(self.row_of(self.uids[1]))
            handlers["library.load"]()
            handlers["library.edit_track"]()
            activate.assert_called_once()
            self.assertEqual(opened.call_count, 2)

    def test_find_tieups_locally_takes_the_selection(self):
        """Several tracks: one request of them all (nothing opened); one track: the Tie-ups tab's Find Locally."""
        asked = []
        self.w.bus.sig_request_tieup_local_batch.connect(lambda uids, then: asked.append(sorted(uids)))
        handlers = self.w.shortcut_handlers()
        self.w.table.selectAll()
        with mock.patch.object(self.w, "open_track_panel") as opened:
            handlers["library.find_tieups_locally"]()
            opened.assert_not_called()
        self.assertEqual(asked, [sorted(self.uids)])
        self.w.table.clearSelection()
        self.w._select_row(self.row_of(self.uids[1]))
        with mock.patch.object(self.w, "open_track_panel") as opened, \
                mock.patch.object(self.w.tieup_panel.box.btn_local, "click") as clicked:
            handlers["library.find_tieups_locally"]()
        opened.assert_called_once()
        clicked.assert_called_once()
        self.assertEqual(len(asked), 1)

    def test_removing_several_says_how_many(self):
        self.w.table.selectAll()
        with mock.patch.object(ask, "confirm", return_value=False) as asked:
            self.w._on_remove_selected()
        self.assertIn("3", asked.call_args.args[2])

    # ---- playlists ----
    def _new_playlist(self, name: str) -> str:
        with mock.patch.object(ask, "text", return_value=name):
            self.w._create_playlist()
        self.settle()
        return next(p.uid for p in self.library.snapshot.playlists if p.name == name)

    def test_playlist_entries_by_position(self):
        pl = self._new_playlist("Warmup")
        self.assertEqual(self.w._source, Source(SourceKind.PLAYLIST, pl))   # shown once made
        self.assertEqual(self.source("playlist", pl).text(0), "Warmup")
        self.assertEqual(self.column(TITLE), [])
        self.w._add_paths_to_playlist(pl, [self.paths[0], self.paths[1], self.paths[0]])     # the same track twice
        self.settle()
        self.assertEqual(self.column(TITLE), ["あのね", "Hello World", "あのね"])
        self.assertEqual(self.column(INDEX), ["1", "2", "3"])
        # the first entry moved to the end
        self.w._drop_playlist_tracks([0], None)
        self.settle()
        self.assertEqual(self.column(TITLE), ["Hello World", "あのね", "あのね"])
        # the second entry removed: the track's other entry stays
        self.w.table.clearSelection()
        self.w._select_row(1)
        self.w._remove_selected_from_playlist()
        self.settle()
        self.assertEqual(self.column(TITLE), ["Hello World", "あのね"])
        self.assertEqual(self.column(INDEX), ["1", "2"])
        self.assertEqual([uid for _p, uid in self.library.snapshot.entries[pl]], [self.uids[1], self.uids[0]])

    def test_playlist_renamed_moved_and_deleted_when_agreed(self):
        a = self._new_playlist("A")
        b = self._new_playlist("B")
        with mock.patch.object(ask, "text", return_value="Peak"):
            self.w._rename_playlist(self.source("playlist", a))
        self.settle()
        self.w._move_playlist(self.source("playlist", b), -1)
        self.settle()
        self.assertEqual([p.name for p in self.library.snapshot.playlists], ["B", "Peak"])
        with mock.patch.object(ask, "confirm", return_value=False):
            self.w._delete_playlist(self.source("playlist", b))
        self.settle()
        self.assertEqual(len(self.library.snapshot.playlists), 2)
        with mock.patch.object(ask, "confirm", return_value=True):
            self.w._delete_playlist(self.source("playlist", b))
        self.settle()
        self.assertEqual([p.name for p in self.library.snapshot.playlists], ["Peak"])
        self.assertEqual(self.w._source, LIBRARY_SOURCE)
        self.assertEqual(len(self.column(TITLE)), 3)

    def test_folders_nest_playlists_and_move_them(self):
        with mock.patch.object(ask, "text", return_value="Events"):
            self.w._create_folder()
        self.settle()
        events = self.library.snapshot.folders[0].uid
        self.assertEqual(self.w._source, Source(SourceKind.PLAYLIST_FOLDER, events))
        self.assertEqual(self.w._shown_folder(), events)
        with mock.patch.object(ask, "text", return_value="Peak"):
            self.w.shortcut_handlers()["library.new_playlist"]()       # into the folder shown
        self.settle()
        peak = next(p for p in self.library.snapshot.playlists if p.name == "Peak")
        self.assertEqual(peak.folder_uid, events)
        item = self.source("playlist", peak.uid)
        self.assertEqual(item.parent().data(0, _SOURCE_VALUE_ROLE), events)
        top = self._new_playlist("Top")
        self.assertIsNone(self.w._shown_folder())
        # dropped into the folder before Peak, then the folder closed stays closed when the tree is made again
        self.w._drop_playlist_node(("playlist", top), events, ("playlist", peak.uid))
        self.settle()
        folder_item = self.source("playlist_folder", events)
        self.assertEqual([folder_item.child(i).text(0) for i in range(folder_item.childCount())], ["Top", "Peak"])
        folder_item.setExpanded(False)
        self.w._rebuild_source_tree()
        self.assertFalse(self.source("playlist_folder", events).isExpanded())
        # deleted with what is in it when agreed (Cancel by default)
        with mock.patch.object(ask, "confirm", return_value=False):
            self.w._delete_folder(self.source("playlist_folder", events))
        self.settle()
        self.assertEqual(len(self.library.snapshot.playlists), 2)
        with mock.patch.object(ask, "confirm", return_value=True):
            self.w._delete_folder(self.source("playlist_folder", events))
        self.settle()
        self.assertEqual((self.library.snapshot.playlists, self.library.snapshot.folders), ((), ()))
        self.assertEqual(self.w._source, LIBRARY_SOURCE)

    def test_a_drop_under_an_open_folder_and_the_add_menu_follow_the_tree(self):
        with mock.patch.object(ask, "text", return_value="Events"):
            self.w._create_folder()
        self.settle()
        events = self.library.snapshot.folders[0].uid
        with mock.patch.object(ask, "text", return_value="Peak"):
            self.w._create_playlist(events)
        self.settle()
        peak = next(p.uid for p in self.library.snapshot.playlists if p.name == "Peak")
        top = self._new_playlist("Top")
        # Add to Playlist: the folders as submenus, in the panel's order
        shown = []

        def entries(menu) -> list:
            return [(a.text(), entries(a.menu())) if a.menu() is not None else a.text() for a in menu.actions()]

        class Menu(QtWidgets.QMenu):
            def exec_(self, *_args):
                shown.extend(entries(self))

        with mock.patch.object(QtWidgets, "QMenu", Menu):
            self.w._on_context_menu(QtCore.QPoint(0, 0))
        self.assertIn(("Add to Playlist", [("Events", ["Peak"]), "Top"]), shown)
        # under an open folder's row: first in it, the line at its children's indent; closed: after it
        self.w.resize(1400, 700)
        self.w.show()
        tree = self.w.source_tree
        folder_item = self.source("playlist_folder", events)
        rect = tree.visualItemRect(folder_item)
        under = QtCore.QPoint(rect.center().x(), rect.bottom() - 1)
        valid, folder, before, line, into = tree._playlist_insertion_at(under, ("playlist", top))
        self.assertEqual((valid, folder, before, into), (True, events, ("playlist", peak), None))
        self.assertEqual(line, (rect.bottom() + 1, tree.visualItemRect(folder_item.child(0)).left()))
        folder_item.setExpanded(False)
        rect = tree.visualItemRect(folder_item)
        under = QtCore.QPoint(rect.center().x(), rect.bottom() - 1)
        self.assertEqual(tree._playlist_insertion_at(under, ("playlist", top))[1:3], (None, ("playlist", top)))

    def test_an_empty_name_makes_no_playlist(self):
        with mock.patch.object(ask, "text", return_value="  "):
            self.w._create_playlist()
        self.settle()
        self.assertEqual(self.library.snapshot.playlists, ())

    # ---- other sources ----
    def test_a_folder_lists_its_audio_files(self):
        open(os.path.join(self.music, "new.wav"), "wb").close()
        open(os.path.join(self.music, "notes.txt"), "wb").close()
        scanned_on = []
        real_scan = sources_module.scan_directory
        with mock.patch.object(sources_module, "scan_directory",
                               lambda *a: scanned_on.append(threading.current_thread()) or real_scan(*a)):
            self.w.source_tree.setCurrentItem(self.source("directory", self.music))
            self.assertEqual(self.column(TITLE), [])                      # listed on a thread: none meanwhile
            self.settle()
        self.assertNotIn(threading.main_thread(), scanned_on)
        self.assertEqual(self.column(TITLE), ["Hello World", "new", "Third Song", "あのね"])   # by title, any case
        dim = current_theme().text_dim
        row = self.column(TITLE).index("new")
        self.assertEqual(self.w._row_uid(row), "")                                      # not analyzed
        self.assertEqual(self.cell(row, TITLE, QtCore.Qt.ForegroundRole).color(), QtGui.QColor(dim))

    def test_a_folder_listed_after_another_source_was_picked_is_dropped(self):
        release = threading.Event()
        real_scan = sources_module.scan_directory
        with mock.patch.object(sources_module, "scan_directory", lambda *a: release.wait(5) and real_scan(*a)):
            self.w.source_tree.setCurrentItem(self.source("directory", self.music))
            self.w.source_tree.setCurrentItem(self.source("library"))     # picked before the folder answered
            release.set()
            self.settle()
        self.assertEqual(self.w._shown_source(), LIBRARY_SOURCE)
        self.assertEqual(len(self.w._all_tracks), 3)                      # the library's rows, not the folder's

    def test_variants_show_each_song_and_the_loaded_tracks(self):
        con = variant_store.open_writer(variant_store.path_for(self.lib))
        song = features(1)
        for uid, f in ((self.uids[0], song), (self.uids[1], song), (self.uids[2], features(2))):
            variant_store.put(con, uid, fpm.track_fingerprints(*f))
        con.close()
        self.library.refresh()
        self.settle()
        self.w.source_tree.setCurrentItem(self.source("variants"))
        self.assertEqual(sorted(self.column(TITLE)), ["Hello World", "あのね"])
        self.assertEqual(self.column(INDEX), ["1", "1"])
        tip = self.cell(self.row_of(self.uids[0]), TITLE, QtCore.Qt.ToolTipRole)
        self.assertIn("Hello World", tip)
        self.assertIn("the same mix", tip)
        # Loaded Track: the deck's track's song only, green
        self.w.source_tree.setCurrentItem(self.source("variants_loaded"))
        self.assertEqual(self.column(TITLE), [])
        self.model.load(StoredAnalysis.from_arrays({"duration_sec": 200.0}), {"uid": self.uids[1]}, 200.0)
        self.assertEqual(sorted(self.column(TITLE)), ["Hello World", "あのね"])
        green = QtGui.QColor(current_theme().success)
        self.assertEqual(self.cell(self.row_of(self.uids[1]), TITLE, QtCore.Qt.ForegroundRole).color(), green)
        self.model.load(StoredAnalysis.from_arrays({"duration_sec": 240.0}), {"uid": self.uids[2]}, 240.0)
        self.assertEqual(self.column(TITLE), [])

    def test_related_tracks_of_the_loaded_track(self):
        # Hello World credits あのね's singer as featured; Third Song shares its album and a tie-up's work
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        db.upsert(replace(db.get_by_uid(self.uids[1]), title="Hello World feat. 歌手"))
        db.conn.commit()
        db.close()
        self.library.refresh()
        work = Work("w1", titles=[("en-US", "The Show")])
        for uid in (self.uids[0], self.uids[2]):
            self.library.write(jobs.save_tieup, uid, TieUp(work, "opening", 1))
        self.apply_update()
        tree = self.w.source_tree
        kinds = [tree.topLevelItem(i).data(0, _SOURCE_KIND_ROLE) for i in range(tree.topLevelItemCount())]
        self.assertEqual(kinds, ["library", "mix_candidates", "related", "variants", "playlists", "local_folders"])
        related = self.source("related")
        self.assertEqual([related.child(i).data(0, _SOURCE_KIND_ROLE) for i in range(related.childCount())],
                         ["related_artist", "related_album", "related_work", "variants_loaded"])
        for kind in ("related_artist", "related_album", "related_work"):
            tree.setCurrentItem(self.source(kind))
            self.assertEqual(self.column(TITLE), [], kind)          # no track loaded
        self.model.load(StoredAnalysis.from_arrays({"duration_sec": 200.0}), {"uid": self.uids[0]}, 200.0)
        self.assertEqual(self.column(TITLE), ["Third Song", "あのね"])          # shown again: the work's
        tree.setCurrentItem(self.source("related_artist"))
        self.assertEqual(self.column(TITLE), ["Hello World feat. 歌手", "あのね"])
        tree.setCurrentItem(self.source("related_album"))
        self.assertEqual(self.column(TITLE), ["Third Song", "あのね"])
        self.model.load(StoredAnalysis.from_arrays({"duration_sec": 180.0}), {"uid": self.uids[1]}, 180.0)
        self.assertEqual(self.column(TITLE), [])                                # no album

    def test_mix_candidates_of_the_loaded_track_by_the_criteria_under_the_search(self):
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        for uid, bpm in ((self.uids[0], 128.0), (self.uids[2], 125.0)):
            db.replace_bpm_segments(uid, [BpmSegmentRow(uid, 0, 0.0, 200.0, 200.0, bpm)])
        db.conn.commit()
        db.close()
        self.library.refresh()
        self.settle()
        self.w.source_tree.setCurrentItem(self.source("mix_candidates"))
        self.assertFalse(self.w.mix_bar.isHidden())
        self.assertEqual(self.column(TITLE), [])             # no track loaded

        def answered() -> None:
            """The owner's answer handed over and the rows made of it (an answer may take another turn of the loop)."""
            for _ in range(3):
                self.settle()
                APP.processEvents()

        # loaded: あのね at 128; both others start at 125, within +-8 % of it
        self.model.load(StoredAnalysis.from_arrays({"duration_sec": 200.0}), {"uid": self.uids[0]}, 200.0)
        answered()
        self.assertEqual(sorted(self.column(TITLE)), ["Hello World", "Third Song"])
        self.assertIsNone(self.cell(0, TITLE, QtCore.Qt.ToolTipRole))   # no tooltip: the analysis' own figures
        self.w.cb_mix_key.setChecked(True)                  # AND the key: no track's key known, none meets it
        answered()
        self.assertEqual(self.column(TITLE), [])
        self.w.mix_toggle.setChecked(True)                  # OR: the BPM is enough
        answered()
        self.assertEqual(sorted(self.column(TITLE)), ["Hello World", "Third Song"])
        self.assertFalse(self.cfg.deckconfig.mix_match_all)
        self.assertTrue(self.cfg.deckconfig.mix_key)
        self.w.sp_mix_tempo.setValue(1.0)                   # 125 is 2.3 % off
        answered()
        self.assertEqual(self.column(TITLE), [])
        self.assertEqual(self.cfg.deckconfig.mix_tempo_range, 1.0)
        for chip in (self.w.cb_mix_bpm, self.w.cb_mix_key):  # no criterion: every other track
            chip.setChecked(False)
        answered()
        self.assertEqual(sorted(self.column(TITLE)), ["Hello World", "Third Song"])
        self.w.source_tree.setCurrentItem(self.source("library"))
        self.assertTrue(self.w.mix_bar.isHidden())

    def test_search_by_music_results_ranked_and_loaded_at_their_place(self):
        self.search("hello")
        self.w._enter_music_mode()
        self.assertTrue(self.w.e_search.isHidden())
        self.w._on_music_results(SimpleNamespace(matches=[
            MusicMatch(self.uids[2], "melody", 0.2, 30.0, 40.0, 0.0),
            MusicMatch(self.uids[0], "recording", 12, 10.0, 20.0, 0.0),
            MusicMatch(str(uuid4()), "melody", 0.1, 0.0, 5.0, 0.0)]))       # not in the library: left out
        self.assertEqual(self.column(TITLE), ["Third Song", "あのね"])
        self.assertEqual(self.column(INDEX), ["1", "2"])
        self.assertIn("0:10 - 0:20", self.cell(1, TITLE, QtCore.Qt.ToolTipRole))
        loads = []
        self.bus.sig_request_load_track.connect(loads.append)
        self.w._on_activate(self.w.table.model().index(0, 0))
        self.assertEqual(loads, [self.paths[2]])
        self.assertEqual(self.w._deck_seek._pending[:2], (self.paths[2], 29.0))   # seeked once its audio is ready
        self.w._exit_music_mode()
        self.assertEqual(self.w.e_search.text(), "hello")                         # the search as it was
        self.assertEqual(self.column(TITLE), ["Hello World"])

    # ---- dragging, dropping, reanalyzing ----
    def test_dragged_rows_carry_their_files(self):
        self.search("song", "Title")
        self.w.table.selectAll()
        data = self.w.table.drag_data(self.w.table.selected_rows())
        self.assertEqual([u.toLocalFile() for u in data.urls()], [self.paths[2].replace(os.sep, "/")])
        self.assertFalse(data.hasFormat(_PLAYLIST_TRACKS_MIME))
        pl = self._new_playlist("Set")
        self.w._add_paths_to_playlist(pl, [self.paths[1], self.paths[1]])
        self.settle()
        self.assertEqual(self.column(TITLE), [])               # the search goes on in the playlist
        self.search("")
        self.w.table.selectAll()
        data = self.w.table.drag_data(self.w.table.selected_rows())
        self.assertEqual(json.loads(bytes(data.data(_PLAYLIST_TRACKS_MIME)).decode()), [0, 1])   # by position

    def test_files_dropped_on_the_table_analyzed_not_loaded(self):
        loaded = []
        self.bus.sig_request_load_track.connect(loaded.append)
        new = os.path.join(self.music, "dropped.wav")
        open(new, "wb").close()
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(new), QtCore.QUrl.fromLocalFile(os.path.join(self.music, "gone.wav"))])
        event = QtGui.QDropEvent(QtCore.QPointF(5, 5), QtCore.Qt.CopyAction, mime, QtCore.Qt.LeftButton,
                                 QtCore.Qt.NoModifier)
        self.w.table.dropEvent(event)
        self.settle()                                  # the files looked at on a thread
        self.assertEqual(self.analyzed(), [os.path.normcase(new)])     # only a file there
        self.assertEqual(loaded, [])

    def _drop(self, paths) -> QtGui.QDropEvent:
        self._mime = QtCore.QMimeData()       # kept: the event does not own it
        self._mime.setUrls([QtCore.QUrl.fromLocalFile(p) for p in paths])
        return QtGui.QDropEvent(QtCore.QPointF(5, 5), QtCore.Qt.CopyAction, self._mime, QtCore.Qt.LeftButton,
                                QtCore.Qt.NoModifier)

    def _entries(self, playlist_uid: str) -> list:
        return [uid for _p, uid in self.library.snapshot.entries.get(playlist_uid, [])]

    def test_files_dropped_on_a_shown_playlist_go_into_it(self):
        pl = self._new_playlist("Set")
        self.w.table.dropEvent(self._drop([self.paths[1]]))       # already analyzed: added, not analyzed again
        self.settle()
        self.assertEqual(self._entries(pl), [self.uids[1]])
        self.assertEqual(self.column(TITLE), ["Hello World"])
        self.assertEqual(self.analyzed(), [])
        new = os.path.join(self.music, "dropped.wav")
        open(new, "wb").close()
        self.w.table.dropEvent(self._drop([new]))                 # new: analyzed, added once in the library
        self.settle()
        self.assertEqual(self.analyzed(), [os.path.normcase(new)])
        self.assertEqual(self._entries(pl), [self.uids[1]])
        uid = str(uuid4())
        self.library.write(jobs.save_track, TrackRow(uid=uid, path=new, title="dropped", added_ts=5000), False)
        self.queued[0][1](uid)                                    # its analysis stored: its uid told
        self.apply_update()
        self.assertEqual(self._entries(pl), [self.uids[1], uid])
        self.assertEqual(self.column(TITLE), ["Hello World", "dropped"])

    def test_a_file_not_analyzed_stays_out_of_the_playlist(self):
        pl = self._new_playlist("Set")
        new = os.path.join(self.music, "dropped.wav")
        open(new, "wb").close()
        self.w.table.dropEvent(self._drop([new, self.paths[0]]))
        self.settle()
        self.queued[0][1](None)                                   # failed or canceled
        self.settle()
        self.assertEqual(self._entries(pl), [self.uids[0]])

    def test_files_dropped_on_a_playlist_in_the_sources_panel_go_into_it(self):
        pl = self._new_playlist("Set")
        new = os.path.join(self.music, "dropped.wav")
        open(new, "wb").close()
        self.w.source_tree.setCurrentItem(self.source("library", None))   # the playlist not the one shown
        with mock.patch.object(self.w.source_tree, "_playlist_at", return_value=pl):
            self.w.source_tree.dropEvent(self._drop([self.paths[1], new]))
        self.settle()
        self.assertEqual(self._entries(pl), [self.uids[1]])
        self.assertEqual(self.analyzed(), [os.path.normcase(new)])

    def _folder_to_drop(self) -> tuple[str, list[str]]:
        """A dropped folder: its audio files in the order taken, beside macOS's ._ files, a hidden folder, a text."""
        top = os.path.join(self.music, "album")
        for folder in (top, os.path.join(top, "CD2"), os.path.join(top, ".Trashes")):
            os.makedirs(folder)
        names = ["b.flac", "A.mp3", "._A.mp3", ".DS_Store", "notes.txt", os.path.join("CD2", "c.wav"),
                 os.path.join("CD2", "._c.wav"), os.path.join(".Trashes", "d.mp3")]
        for name in names:
            open(os.path.join(top, name), "wb").close()
        return top, [os.path.join(top, "A.mp3"), os.path.join(top, "b.flac"), os.path.join(top, "CD2", "c.wav")]

    def _wait_for(self, done) -> None:
        for _ in range(200):
            QtCore.QCoreApplication.processEvents()
            if done():
                return
            QtCore.QThread.msleep(10)
        self.fail("the dropped folder was not walked")

    def test_a_folder_dropped_on_the_table_analyzes_its_audio_files(self):
        top, expected = self._folder_to_drop()
        self.w.table.dropEvent(self._drop([top]))
        self._wait_for(lambda: self.queued)
        self.assertEqual(self.analyzed(), [os.path.normcase(p) for p in expected])

    def test_a_folder_dropped_on_a_playlist_goes_into_it(self):
        pl = self._new_playlist("Set")
        top, expected = self._folder_to_drop()
        with mock.patch.object(self.w.source_tree, "_playlist_at", return_value=pl):
            self.w.source_tree.dropEvent(self._drop([self.paths[1], top]))   # an analyzed track beside the folder
        self._wait_for(lambda: self.queued)
        self.settle()
        self.assertEqual(self._entries(pl), [self.uids[1]])                   # added at once
        self.assertEqual(self.analyzed(), [os.path.normcase(p) for p in expected])

    def test_the_local_folder_lists_no_hidden_files(self):
        top, expected = self._folder_to_drop()
        tracks = sources_module.scan_directory(top, self.library.snapshot, self.w._library_tracks,
                                               self.cfg.searchconfig)
        self.assertEqual([os.path.normcase(t.path) for t in tracks],
                         [os.path.normcase(p) for p in expected[:2]])    # this folder's own, the hidden left out

    def test_the_apps_own_drags_on_the_track_list(self):
        mime = QtCore.QMimeData()
        mime.setUrls([QtCore.QUrl.fromLocalFile(self.paths[0])])
        drag = lambda source: SimpleNamespace(mimeData=lambda: mime, source=lambda: source)  # noqa: E731
        track_info = QtWidgets.QWidget()
        self.assertFalse(self.w.table._external_files(drag(track_info)))    # the whole library shown: not taken
        self.assertTrue(self.w.table._external_files(drag(None)))           # another program's
        self._new_playlist("Set")
        self.assertTrue(self.w.table._external_files(drag(track_info)))     # a playlist shown: added
        self.assertFalse(self.w.table._external_files(drag(self.w.table)))  # its own rows: moved, not added

    def test_files_dropped_during_a_music_search_are_not_the_playlists(self):
        pl = self._new_playlist("Set")
        self.w._music_mode = True
        new = os.path.join(self.music, "dropped.wav")
        open(new, "wb").close()
        self.w.table.dropEvent(self._drop([self.paths[1], new]))
        self.w._music_mode = False
        self.settle()
        self.assertEqual(self._entries(pl), [])
        self.assertEqual(self.analyzed(), [os.path.normcase(new)])
        self.assertIsNone(self.queued[0][1])                          # into the library alone

    def test_music_search_over_a_playlist_removes_nothing_from_it(self):
        pl = self._new_playlist("Set")
        self.w._add_paths_to_playlist(pl, [self.paths[0], self.paths[1]])
        self.settle()
        self.w._enter_music_mode()
        self.w._on_music_results(SimpleNamespace(matches=[            # the library's tracks: # their rank
            MusicMatch(self.uids[2], "melody", 0.2, 30.0, 40.0, 0.0),
            MusicMatch(self.uids[1], "melody", 0.1, 0.0, 5.0, 0.0)]))
        self.assertEqual(self.w._shown_source(), MUSIC_SOURCE)
        self.assertEqual(self.w._source, Source(SourceKind.PLAYLIST, pl))   # shown again once the search ends
        self.assertFalse(self.w._playlist_shown())
        self.w.table.selectAll()
        self.w._remove_selected_from_playlist()                       # the shortcut's handler
        self.settle()
        self.assertEqual(self._entries(pl), [self.uids[0], self.uids[1]])
        self.w._exit_music_mode()
        self.assertTrue(self.w._playlist_shown())

    def test_reanalyze_asks_for_this_runs_settings(self):
        asked = []
        self.bus.sig_reanalyze_requested.connect(lambda paths, analysis: asked.append((paths, analysis)))
        self.w._select_row(self.row_of(self.uids[1]))
        with mock.patch.object(ReanalyzeDialog, "exec", return_value=QDialog.Rejected):
            self.w._reanalyze_selected()
        self.assertEqual(asked, [])

        def accepted(dialog) -> int:
            dialog.sp_bpm_min.setValue(90)
            return QDialog.Accepted

        with mock.patch.object(ReanalyzeDialog, "exec", accepted):
            self.w._reanalyze_selected()
        self.assertEqual(asked, [([self.paths[1]], {"bpm_min": 90})])     # only what differs from the saved
        with mock.patch.object(ReanalyzeDialog, "exec", return_value=QDialog.Accepted):
            self.w._reanalyze_selected()
        self.assertEqual(asked[-1], ([self.paths[1]], None))
        self.w.table.selectAll()                                          # several: one request for them all
        with mock.patch.object(ReanalyzeDialog, "exec", return_value=QDialog.Accepted):
            self.w._reanalyze_selected()
        self.assertEqual(sorted(asked[-1][0]), sorted(self.paths))
        del asked[-1]
        # a file not analyzed yet: analyzed, nothing asked
        open(os.path.join(self.music, "new.wav"), "wb").close()
        self.w.source_tree.setCurrentItem(self.source("directory", self.music))
        self.settle()
        self.w.table.clearSelection()
        self.w._select_row(next(r for r in range(self.w.table.rowCount())
                                if self.cell(r, TITLE) == "new"))
        self.w._reanalyze_selected()
        self.assertEqual([os.path.basename(p) for p, _then in self.queued], ["new.wav"])
        self.assertEqual(len(asked), 2)

    def test_reload_tags_reads_the_fields_chosen_over_the_edits(self):
        import soundfile as sf
        from core.tags import writer as tag_writer
        # the file's tags: an artist and an album; no track number
        sf.write(self.paths[0], np.zeros((2205, 2), np.float32), 22050, format="WAV")
        tag_writer.write_tags(self.paths[0], {"artist": "File Artist", "album": "File Album"})
        os.remove(self.paths[2])                                    # a file gone: said, its track as it was
        db = LibraryDB(os.path.join(self.lib, "library.db"))
        db.connect()
        db.upsert(replace(db.get_by_uid(self.uids[0]), artist="Edited", track_no=5))
        db.conn.commit()
        db.close()
        self.library.refresh()
        self.apply_update()
        self.w.table.clearSelection()
        for uid in (self.uids[0], self.uids[2]):
            self.w.table.selectionModel().select(self.w.table.model().index(self.row_of(uid), 0),
                                                 QtCore.QItemSelectionModel.Select | QtCore.QItemSelectionModel.Rows)
        synced, warned = [], []
        self.bus.sig_rekordbox_sync_track_requested.connect(synced.append)

        shown = []

        def accepted(dialog) -> int:
            shown.extend((dialog.tree.topLevelItem(0).text(0),) + tuple(
                dialog.tree.topLevelItem(0).child(j).text(c) for c in (0, 1, 3))
                for j in range(dialog.tree.topLevelItem(0).childCount()))
            dialog._check_field("album")                         # unchecked in every track: kept
            return QDialog.Accepted

        with mock.patch.object(ReloadTagsDialog, "exec", accepted), \
                mock.patch.object(QMessageBox, "warning", side_effect=lambda *a: warned.append(a[2])):
            self.w._reload_tags_selected()
            deadline = QtCore.QDeadlineTimer(10000)
            while not warned and not deadline.hasExpired():
                APP.processEvents()
                self.library.wait()
        self.apply_update()
        row = self.library.snapshot.track(self.uids[0])
        self.assertEqual((row.artist, row.album, row.track_no), ("File Artist", "Album One", None))
        self.assertEqual(row.title, "0")                               # no title in the file: its name, as analyzed
        self.assertEqual(self.library.snapshot.track(self.uids[2]).artist, "Other")
        self.assertEqual(shown, [("あのね", "Title", "あのね", "0"), ("あのね", "Artist", "Edited", "File Artist"),
                                 ("あのね", "Album", "Album One", "File Album"), ("あのね", "Track", "5", "(empty)")])
        self.assertEqual(len(warned), 1)
        self.assertIn(": 1", warned[0])
        self.assertEqual(synced, [self.uids[0]])                        # the track written, in the Rekordbox XML

    def drop_on_row(self, path: str, row: int) -> bool:
        """``path`` dropped from another program on the table's ``row``; whether the table took it."""
        table = self.w.table
        data = QtCore.QMimeData()
        data.setUrls([QtCore.QUrl.fromLocalFile(path)])
        rect = table.visualRect(table.model().index(row, 0))
        event = QtGui.QDropEvent(QtCore.QPointF(rect.center()), QtCore.Qt.CopyAction, data, QtCore.Qt.LeftButton,
                                 QtCore.Qt.NoModifier)
        table.dropEvent(event)
        return event.isAccepted()

    def test_an_analysis_file_dropped_on_a_track(self):
        """Taken on an analyzed track's row only, alone; never as an audio file."""
        self.w.resize(1200, 600)
        self.w.show()
        dropped, files = [], []
        self.w.table.analysisDropped.disconnect()
        self.w.table.analysisDropped.connect(lambda path, row: dropped.append((os.path.basename(path), row)))
        self.w.table.filesDropped.connect(files.append)
        row = self.row_of(self.uids[1])
        self.assertTrue(self.drop_on_row(os.path.join(self.lib, "a.jams"), row))
        self.assertTrue(self.drop_on_row(os.path.join(self.lib, "a.MID"), row))
        with mock.patch.object(self.w.table, "takes_analysis", lambda r: False):
            self.assertFalse(self.drop_on_row(os.path.join(self.lib, "b.jams"), row))
        self.assertEqual(dropped, [("a.jams", row), ("a.MID", row)])
        self.assertEqual(files, [])

    def test_import_analysis_writes_the_kinds_chosen(self):
        """A JAMS-mxl file's marks against the track's: the kinds that differ shown, the ones checked written (the
        rest as stored), the Rekordbox XML and the deck told."""
        from analyzer.audio.decoder import AudioPacketHash
        from analyzer.music.marks import CuePoint, JumpCue, JumpCueGroup, Phrase
        from core.analysis_library.cue_points import build_cue_points_np
        from core.analysis_library.phrases import build_phrase_segments_np
        from core.analysis_library.store import FeatureNPZStore
        from third_party.jams import jams_document, jams_text
        from ui.windows.changes_dialog import ChangesDialog
        beats = np.arange(0.0, 64.0, 0.5)
        rows = np.asarray([[0.0, 64.0, 120.0, 0.0, 4.0, 120.0]])
        FeatureNPZStore(self.lib).save(self.uids[0], {
            "beats_time_sec": beats, "tempo_segments": rows, "key_segments": np.asarray([[0.0, 0.0, 0.0, 64.0]]),
            "phrase_segments_np": build_phrase_segments_np([Phrase(0.0, 32.0, "INTRO"), Phrase(32.0, 64.0, "VERSE")]),
            "cue_points_np": build_cue_points_np([CuePoint(time_sec=16.0)]), "duration_sec": 64.0})
        file = os.path.join(self.lib, "track.jams")
        with open(file, "w", encoding="utf-8") as f:
            f.write(jams_text(jams_document(
                beats=beats, tempo_segments=rows, key_segments=np.asarray([[9.0, 1.0, 0.0, 64.0]]),
                phrases=[Phrase(0.0, 32.0, "INTRO"), Phrase(32.0, 64.0, "CHORUS")],
                cue_points=[CuePoint(8.0, "Mix in")],
                jump_cues=[JumpCueGroup((JumpCue("A", "", 32.0, 40.0, 32.0), JumpCue("B", "", 48.0, 56.0, 48.0)),
                                        0)],
                duration_sec=64.0, title="", artist="", album="", path=None, file_size=0, uid=None,
                audio=AudioPacketHash("ab" * 32, 0, "pcm_s16le", 22050, "stereo", "n7.1"), total_samples=None,
                app_version="0.1.0")))
        synced, replaced, shown = [], [], []
        self.bus.sig_rekordbox_sync_track_requested.connect(synced.append)
        self.bus.sig_track_analysis_replaced.connect(lambda uid, analysis: replaced.append((uid, analysis)))

        def accepted(dialog) -> int:
            self.assertFalse(dialog.tree.itemsExpandable())          # one track: nothing to fold
            self.assertEqual(dialog.tree.topLevelItem(0).text(0), "あのね")   # its title shown
            shown.extend(tuple(item.text(c) for c in (0, 1, 3)) for item in dialog._rows())
            dialog._check_field("cue_points")                  # unchecked: the track's kept
            return QDialog.Accepted

        with mock.patch.object(ChangesDialog, "exec", accepted):
            self.drop_on_row(file, self.row_of(self.uids[0]))
            deadline = QtCore.QDeadlineTimer(10000)
            while not replaced and not deadline.hasExpired():
                APP.processEvents()
                self.library.wait()
        self.assertEqual([kind for kind, _now, _after in shown], ["Keys", "Phrases", "CUE points", "JumpCUEs"])
        self.assertEqual(shown[1][1:], ("I V", "I C"))
        self.assertEqual(shown[2][1:], ("0:16", "Mix in 0:08"))
        stored = StoredAnalysis.from_arrays(FeatureNPZStore(self.lib).load(self.uids[0]))
        self.assertEqual(stored.key_segments.tolist(), [[9.0, 1.0, 0.0, 64.0]])
        self.assertEqual([p.label for p in stored.phrases], ["INTRO", "CHORUS"])
        self.assertEqual([c.time_sec for c in stored.cue_points], [16.0])           # kept
        self.assertEqual([c.label for g in stored.jump_cues for c in g.cues], ["A", "B"])
        np.testing.assert_array_equal(stored.beats, beats)
        self.assertEqual(synced, [self.uids[0]])
        self.assertEqual(replaced[0][0], self.uids[0])
        self.assertEqual(replaced[0][1].key_segments.tolist(), [[9.0, 1.0, 0.0, 64.0]])

    def test_import_analysis_to_a_file_not_in_the_library(self):
        """Change… picks a file the library does not hold: every kind listed against its analysis, the ones checked
        asked to be written once it is analyzed (the bus); the dropped-on track left as it is."""
        from analyzer.audio.decoder import AudioPacketHash
        from analyzer.music.marks import Phrase
        from core.analysis_library.store import FeatureNPZStore
        from third_party.jams import jams_document, jams_text
        from ui.windows.changes_dialog import ChangesDialog
        beats = np.arange(0.0, 64.0, 0.5)
        rows = np.asarray([[0.0, 64.0, 120.0, 0.0, 4.0, 120.0]])
        FeatureNPZStore(self.lib).save(self.uids[0], {"beats_time_sec": beats, "tempo_segments": rows,
                                                      "duration_sec": 64.0})
        file = os.path.join(self.lib, "track.jams")
        with open(file, "w", encoding="utf-8") as f:
            f.write(jams_text(jams_document(
                beats=beats, tempo_segments=rows, key_segments=np.empty((0, 4)),
                phrases=[Phrase(0.0, 64.0, "INTRO")], cue_points=[], jump_cues=[], duration_sec=64.0, title="",
                artist="", album="", path=None, file_size=0, uid=None,
                audio=AudioPacketHash("ab" * 32, 0, "pcm_s16le", 22050, "stereo", "n7.1"), total_samples=None,
                app_version="0.1.0")))
        other = os.path.join(self.lib, "other.mp3")
        with open(other, "wb") as f:
            f.write(b"\0" * 16)
        asked, shown, notes = [], [], []
        self.bus.sig_import_analysis_requested.connect(lambda path, marks: asked.append((path, marks)))

        def accepted(dialog) -> int:
            with mock.patch.object(QtWidgets.QFileDialog, "getOpenFileName", return_value=(other, "")):
                dialog.btn_change.click()
            deadline = QtCore.QDeadlineTimer(10000)
            while dialog._busy and not deadline.hasExpired():
                APP.processEvents()
            notes.append(dialog.note.text())
            shown.extend(tuple(item.text(c) for c in (0, 3)) for item in dialog._rows())
            dialog._check_field("jump_cues")                   # unchecked: its analysis's kept
            return QDialog.Accepted

        with mock.patch.object(ChangesDialog, "exec", accepted):
            self.drop_on_row(file, self.row_of(self.uids[0]))
            deadline = QtCore.QDeadlineTimer(10000)
            while not asked and not deadline.hasExpired():
                APP.processEvents()
        self.assertEqual([kind for kind, _after in shown], ["Beatgrid", "Keys", "Phrases", "CUE points", "JumpCUEs"])
        self.assertTrue(notes[0])
        self.assertEqual(len(asked), 1)
        self.assertEqual(asked[0][0], other)
        self.assertEqual(sorted(asked[0][1]), ["beatgrid", "cue_points", "keys", "phrases"])
        self.assertEqual(asked[0][1]["keys"].shape[0], 0)                    # none in the file: none imported
        stored = StoredAnalysis.from_arrays(FeatureNPZStore(self.lib).load(self.uids[0]))
        self.assertEqual(list(stored.phrases), [])

    # ---- the track panel ----
    def test_track_panel_follows_the_selection_and_asks_about_changes(self):
        self.w.resize(1400, 700)
        self.w.show()
        self.w._select_row(self.row_of(self.uids[0]))
        self.w._edit_selected()
        panel = self.w.edit_panel
        self.assertEqual(panel.ed_title.text(), "あのね")
        panel.ed_title.setText("あのね (edit)")
        self.assertTrue(panel.has_changes())

        def select(uid: str) -> None:
            self.w.table.clearSelection()
            self.w._select_row(self.row_of(uid))
            self.w._panel_follow.stop()
            self.w._show_selection_in_panel()

        with mock.patch.object(ask, "choose", return_value=False):
            select(self.uids[1])                       # dropped
        self.assertEqual(panel.ed_title.text(), "Hello World")
        self.settle()
        self.assertEqual(self.library.snapshot.track(self.uids[0]).title, "あのね")
        panel.ed_title.setText("Hello Edited")
        with mock.patch.object(ask, "choose", return_value=True):
            select(self.uids[2])                       # applied
        self.assertEqual(panel.ed_title.text(), "Third Song")
        self.apply_update()
        self.assertEqual(self.library.snapshot.track(self.uids[1]).title, "Hello Edited")
        self.assertIn("Hello Edited", self.column(TITLE))
        # several selected: the one track's tab off, the Sync tab given them all; one again: on
        self.w.table.selectAll()
        self.w._panel_follow.stop()
        self.w._show_selection_in_panel()
        self.assertFalse(panel.isEnabled())
        self.w.open_track_panel(self.w.SYNC_TAB, focus=False)
        self.assertEqual(set(self.w.sync_panel.track_uids()), set(self.uids))
        self.w.open_track_panel(self.w.EDIT_TAB, focus=False)
        select(self.uids[2])
        self.assertTrue(panel.isEnabled())
        # clicking the open tab folds the panel
        self.w._on_panel_tab_clicked(self.w.EDIT_TAB)
        self.assertFalse(self.w.panel_stack.isVisible())


if __name__ == "__main__":
    unittest.main()
