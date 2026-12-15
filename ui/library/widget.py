"""LibraryWidget: the library's table, its sources and search, built from its parts (the mixins beside it)."""
from __future__ import annotations

from typing import TYPE_CHECKING, List, Optional
from PySide6 import QtCore, QtGui, QtWidgets
import os
from analyzer.audio.decoder import AUDIO_EXTENSIONS
from core.library.records import TrackRow
from core.library.service import LibraryService
from core.workflows.event_bus import EventBus
from core.settings.config import config
from core.track.model import DataModel
from ui.theme import current_theme
from system.i18n import tr
from system.os_support import path_key
from ui.library.actions import ActionsMixin
from ui.library.common import (COLUMNS, INCREMENTAL_ROWS_MAX, LIBRARY_SOURCE, LIBRARY_UPDATE_DELAY_MS,
    LOADED_KINDS, Source, SourceKind, Track, _ANALYZED_ROLE, _SORT_ROLE, _SortItem, column_name, key_order,
    row_to_track, shown_columns)
from ui.library.mix import MixMixin
from ui.library.music import MusicMixin
from ui.library.playlists import PLAYLIST_ADD_MS, PlaylistsMixin
from ui.library.search import SearchMixin
from ui.library.sources import SourcesMixin
from ui.library.table import FastDelegate, _TrackTable
from ui.library.track_panel import TrackPanelMixin

if TYPE_CHECKING:   # the window imports the tie-up editor's parts (ui.library.tabs): imported where it opens
    from ui.windows.tieup_works import WorksWindow


class LibraryWidget(SourcesMixin, SearchMixin, MusicMixin, MixMixin, PlaylistsMixin, TrackPanelMixin, ActionsMixin,
                    QtWidgets.QWidget):
    ART_HEADER = "Art"  # the album art column (the top of the art; no header text)
    ART_WIDTH = 56
    NUMBER_WIDTH = 60   # the Disc and Track columns' first width
    # the columns by their English names (the code's keys: ui.library.common.COLUMNS), every one in the table; the
    # ones shown and their order the settings' (set_columns); shown as common.column_name says
    HEADERS = list(COLUMNS)
    AUDIO_EXTENSIONS = AUDIO_EXTENSIONS
    # what a thread found, to the GUI: what to do with it, and what it found (a drop's folders walked:
    # PlaylistsMixin._with_audio_files; the files' tags read: ActionsMixin._reload_tags_selected)
    _sig_thread_done = QtCore.Signal(object, object)
    @classmethod
    def _header_name(cls, header: str) -> str:
        """A column's name as shown: translated, BPM and Key as they are; the art's none."""
        return "" if header == cls.ART_HEADER else column_name(header)
    def _chip(self, text: str, tooltip: str, *, small: bool = False) -> QtWidgets.QToolButton:
        """A checkable toggle chip: the filter toggles."""
        font = QtGui.QFont(self.font())
        font.setPointSize(9)
        font.setBold(True)
        button = QtWidgets.QToolButton()
        button.setText(text)
        button.setFont(font)
        button.setCheckable(True)
        button.setFocusPolicy(QtCore.Qt.TabFocus)
        button.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        button.setMinimumWidth(QtGui.QFontMetrics(font).horizontalAdvance(text) + (12 if small else 20))
        button.setStyleSheet("QToolButton { padding: 0 %dpx; }" % (4 if small else 8))
        button.setToolTip(tooltip)
        return button
    def _card(self, title: str, widgets) -> QtWidgets.QFrame:
        """One active filter's editors in a framed group with a small caption."""
        theme = current_theme()
        card = QtWidgets.QFrame()
        card.setObjectName("searchCard")
        card.setStyleSheet(
            f"QFrame#searchCard {{ background: {theme.raised}; border: 1px solid {theme.border};"
            f" border-radius: {theme.radius}px; }}")
        card.setSizePolicy(QtWidgets.QSizePolicy.Preferred, QtWidgets.QSizePolicy.Fixed)
        row = QtWidgets.QHBoxLayout(card)
        row.setContentsMargins(8, 3, 4, 3)
        row.setSpacing(4)
        caption = QtWidgets.QLabel(title.upper())
        font = QtGui.QFont(caption.font())
        font.setPointSize(8)
        font.setBold(True)
        caption.setFont(font)
        caption.setStyleSheet(f"color: {theme.text_dim}; background: transparent;")
        caption.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Preferred)
        row.addWidget(caption)
        row.addSpacing(2)
        for widget in widgets:
            row.addWidget(widget)
        return card
    def __init__(self, bus: EventBus, cfg: config, library: LibraryService, model: DataModel | None = None,
                 parent=None):
        """``library``: the library's reads (its snapshot) and writes, on its own thread."""
        super().__init__(parent)
        self.bus = bus
        self.cfg = cfg
        self.library = library
        self.model = model
        self._all_tracks: List[Track] = []
        self._library_tracks: List[Track] = []
        # the source chosen in the sources panel (what the table shows: _shown_source)
        self._source: Source = LIBRARY_SOURCE
        # Variants shown: uid -> its relations (core.search.variants.Pair), uid -> its song's number
        self._variant_pairs: dict[str, list] = {}
        self._variant_song: dict[str, int] = {}
        self._works_window: Optional[WorksWindow] = None     # made when first opened (open_works)
        # a playlist's uid -> the tracks told in the library since its last write, in their order (_add_paths_to_playlist)
        self._playlist_adds: dict[str, list[str]] = {}
        self._playlist_add_timer = QtCore.QTimer(self)
        self._playlist_add_timer.setSingleShot(True)
        self._playlist_add_timer.setInterval(PLAYLIST_ADD_MS)
        self._playlist_add_timer.timeout.connect(self._write_playlist_adds)
        self._sig_thread_done.connect(lambda then, found: then(found))
        self._columns: list[str] = shown_columns(cfg.viewconfig.library_columns)   # shown, in order (set_columns)

        self._build_sources()
        self._build_music()
        primary = self._build_search()
        primary.addWidget(self._build_mix())     # the Mix Candidates' criteria, at the row's end while shown
        self._build_table()
        self.set_columns(self._columns)

        content = QtWidgets.QWidget()
        content_lay = QtWidgets.QVBoxLayout(content)
        content_lay.setContentsMargins(0, 0, 0, 0)
        content_lay.setSpacing(6)
        content_lay.addLayout(primary)
        content_lay.addWidget(self.filter_bar)
        content_lay.addLayout(self._build_track_panel(), 1)

        splitter = QtWidgets.QSplitter(QtCore.Qt.Horizontal)
        splitter.addWidget(self.source_tree)
        splitter.addWidget(content)
        splitter.setStretchFactor(0, 0)
        splitter.setStretchFactor(1, 1)
        splitter.setSizes([230, 1200])

        lay = QtWidgets.QVBoxLayout(self)
        lay.setContentsMargins(0, 0, 0, 0)
        lay.addWidget(splitter)

        self._connect_search()
        self._connect_sources()

        # The loaded track is shown in green.
        self._loaded_uid: Optional[str] = None
        self._marked_uid: Optional[str] = None   # the uid whose rows are green
        if self.model is not None:
            self.model.sig_properties_changed.connect(self._on_properties_loaded)
        # Index Now found new Variants: read again and shown
        self.bus.sig_music_index_finished.connect(lambda *_args: self.library.refresh())

        # the table's rows are this source's tracks (a library update changes them in place)
        self._table_source: Optional[Source] = None
        self._directory_scan = 0      # a local folder's listings (_scan_shown_directory): an older one's dropped
        # the phrase / transition filters' search (on the library thread): asked, and the last answer
        self._structured_asked: Optional[tuple] = None
        self._structured_found: Optional[tuple] = None
        self._pending_library_rows = None
        self._library_timer = QtCore.QTimer(self)
        self._library_timer.setSingleShot(True)
        self._library_timer.setInterval(LIBRARY_UPDATE_DELAY_MS)
        self._library_timer.timeout.connect(self._apply_library_update)


        # Initial load
        self.bus.sig_lib_updated.connect(self._on_library_updated)
        self._rebuild_source_tree()
        self.reload_from_db()
        self._sync_filter_ui()

    def _build_table(self):
        """The track table, its columns, painting and actions."""
        # Table
        self.table = _TrackTable(
            self.HEADERS.index("Path"), self.HEADERS.index("#")
        )
        self.table.setColumnCount(len(self.HEADERS))
        self.table.setHorizontalHeaderLabels([self._header_name(h) for h in self.HEADERS])
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(True)
        self.table.horizontalHeader().setStretchLastSection(True)
        self.table.horizontalHeader().setDefaultSectionSize(140)
        # compact rows without grid lines; the header stays plain when a row is selected
        self.table.setShowGrid(False)
        self.table.horizontalHeader().setHighlightSections(False)
        self.table.horizontalHeader().setDefaultAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignVCenter)
        self.table.verticalHeader().setDefaultSectionSize(self.table.fontMetrics().height() + 8)
        self.table.setItemDelegate(FastDelegate(
            self.table, art_column=self.HEADERS.index(self.ART_HEADER), library=self.library))
        art_column = self.HEADERS.index(self.ART_HEADER)
        self.table.horizontalHeader().setSectionResizeMode(art_column, QtWidgets.QHeaderView.Fixed)
        self.table.setColumnWidth(art_column, self.ART_WIDTH)
        for header in ("Disc", "Track"):
            self.table.setColumnWidth(self.HEADERS.index(header), self.NUMBER_WIDTH)
        self.table.doubleClicked.connect(self._on_activate)
        self.table.setContextMenuPolicy(QtCore.Qt.CustomContextMenu)
        self.table.customContextMenuRequested.connect(self._on_context_menu)
        self.table.playlistRowsDropped.connect(self._drop_playlist_tracks)

        self.table.filesDropped.connect(self._files_dropped_on_tracks)
        self.table.analysisDropped.connect(self._import_analysis_dropped)
        self.table.takes_analysis = self._takes_analysis
    def set_columns(self, keys) -> None:
        """The columns shown and their order (Settings > View > Library: viewconfig.library_columns); the others
        hidden, still in the table (a column's index is its place in HEADERS whatever is shown). The text search's
        columns follow: All looks in the ones shown."""
        self._columns = shown_columns(keys)
        header = self.table.horizontalHeader()
        for visual, key in enumerate(self._columns):
            header.moveSection(header.visualIndex(self.HEADERS.index(key)), visual)
        for c, key in enumerate(self.HEADERS):
            header.setSectionHidden(c, key not in self._columns)
        self._set_search_modes()
    def _search_modes(self) -> list[str]:
        """The text search's columns: All, then the ones shown (not the art)."""
        return ["All"] + [key for key in self._columns if key != self.ART_HEADER]
    # Data loading
    def reload_from_db(self):
        self.reload(self.library.snapshot.tracks)
    def reload(self, data):
        """Refresh analyzed library data, then redraw the selected source."""
        delegate = self.table.itemDelegate()
        if isinstance(delegate, FastDelegate):
            delegate.clear_cache()  # thumbnails may have been replaced
        self._library_tracks = self._tracks(data)
        self._refresh_current_source()
        self.table.viewport().update()
    def _tracks(self, rows) -> List[Track]:
        """Library rows as Tracks, with their readings and tie-ups for the search (the library's snapshot). A track
        whose row and search data are as before keeps its Track (the same object: a library update rebuilt every
        one on the GUI thread, 17 ms at 500 tracks, and compared them field by field)."""
        snap = self.library.snapshot
        cache, kept = getattr(self, "_track_cache", {}), {}
        out = []
        for row in rows:
            if not isinstance(row, TrackRow):
                out.append(row)
                continue
            parts = (row, snap.readings.get(row.uid), snap.tieups.get(row.uid), snap.initials.get(row.uid),
                     snap.sort_keys.get(row.uid))
            before = cache.get(row.uid)
            track = before[1] if before is not None and before[0] == parts else row_to_track(*parts)
            kept[row.uid] = (parts, track)
            out.append(track)
        self._track_cache = kept
        return out
    @staticmethod
    def _file_identity(path: object) -> str:
        text = os.path.expanduser(os.path.expandvars(str(path or "")))
        return path_key(os.path.realpath(os.path.abspath(text)))
    def _update_library_rows(self, tracks: List[Track]) -> bool:
        """The library shown, a few of its tracks added, changed or removed: their rows changed in
        place (each moved to its sorted place as it is set); False (nothing done) for more than
        INCREMENTAL_ROWS_MAX of them."""
        old = {t.uid: t for t in self._all_tracks}
        new = {t.uid: t for t in tracks}
        if "" in old or "" in new or len(old) != len(self._all_tracks) or len(new) != len(tracks):
            return False
        removed = old.keys() - new.keys()
        changed = [t for t in tracks if t.uid not in old or (t is not old[t.uid] and t != old[t.uid])]
        if len(removed) + len(changed) > INCREMENTAL_ROWS_MAX:
            return False
        if not removed and not changed:
            self._all_tracks = tracks
            return True
        # a row's art item moves with it (sorting): its row() is where the track is now
        art = self.HEADERS.index(self.ART_HEADER)
        items = {}
        for r in range(self.table.rowCount()):
            item = self.table.item(r, art)
            if item is not None:
                items[str(item.data(QtCore.Qt.UserRole) or "")] = item
        if any(uid not in items for uid in removed) or any(t.uid in old and t.uid not in items for t in changed):
            return False
        self._all_tracks = tracks
        for r in sorted((items[uid].row() for uid in removed), reverse=True):
            self.table.removeRow(r)
        for track in changed:
            if track.uid in old:
                self._fill_row(items[track.uid].row(), track)
            else:
                r = self.table.rowCount()
                self.table.insertRow(r)
                self._fill_row(r, track)
        return True
    def _on_library_updated(self, data) -> None:
        """Library updates in a row are applied once, the last (LIBRARY_UPDATE_DELAY_MS)."""
        self._pending_library_rows = list(data or [])
        self._library_timer.start()
    def _apply_library_update(self) -> None:
        data, self._pending_library_rows = self._pending_library_rows, None
        if data is None:
            return
        self._library_tracks = self._tracks(data)
        self._structured_found = None      # the phrase / transition searches asked again
        self._mix_forget()                 # and the mix candidates
        if self._playlists_shape() != self._shown_playlists:
            self._rebuild_source_tree()      # another library, or playlists changed elsewhere
        self._refresh_current_source()
    def set_config(self, cfg: config) -> None:
        old_library = self.cfg.libconfig.libpath
        old_local = list(self.cfg.libconfig.local_music_directories)
        self.cfg = cfg
        delegate = self.table.itemDelegate()
        if isinstance(delegate, FastDelegate):
            delegate.clear_cache()      # another library's thumbnails
        if old_local != list(cfg.libconfig.local_music_directories):
            self._source = LIBRARY_SOURCE
        if old_library != cfg.libconfig.libpath:
            self._playlist_adds.clear()      # the other library's tracks
        self._rebuild_source_tree()
        self.reload_from_db()
    def set_search_config(self, cfg: config) -> None:
        """The search settings changed: the query is read again (stored readings change with a re-read)."""
        self.cfg = cfg
        self._apply_filter()
    def _populate_table(self, tracks: List[Track], marks: Optional[dict] = None):
        """The rows of ``tracks``, sorted by the sort indicator once all are in; ``marks``: uid -> (tooltip, background
        brush or None) of the rows that have them, set as each row is made (set after, each cell changed would move
        its row again)."""
        header = self.table.horizontalHeader()
        sorting_enabled = self.table.isSortingEnabled()
        sort_section = header.sortIndicatorSection() if header else -1
        sort_order = header.sortIndicatorOrder() if header else QtCore.Qt.SortOrder.AscendingOrder
        if sort_section < 0:
            sort_section = self.HEADERS.index("Added")
            sort_order = QtCore.Qt.SortOrder.DescendingOrder
        if sorting_enabled:
            self.table.setSortingEnabled(False)

        self.table.setRowCount(len(tracks))
        marks = marks or {}
        for r, t in enumerate(tracks):
            self._fill_row(r, t, marks.get(t.uid))
        if sorting_enabled:
            self.table.setSortingEnabled(True)
            self.table.sortItems(sort_section, sort_order)
        self._marked_uid = self._loaded_uid
    def _fill_row(self, r: int, t: Track, mark: Optional[tuple] = None) -> None:
        """Row ``r`` made for track ``t``, coloured (green loaded, dim not analyzed), with ``mark`` (tooltip, background
        brush or None) on every cell. The sort column is set last: with sorting on, the row then moves to its place
        once."""
        values = [
            "", t._disp_playlist_index,
            t.title, t.artist, t.album, t.tieup, t._disp_bpm, t._disp_key,
            t._disp_duration, t._disp_rating, t._disp_added, t.path, t.comment,
            t.album_artist, t.disc_no or "", t.track_no or "", t.date, t.genre, t.composer, t.grouping, t.label,
            t.remixer, t.description, t.isrc,
        ]
        bpm_col = self.HEADERS.index("BPM")
        art_col = self.HEADERS.index(self.ART_HEADER)
        index_col = self.HEADERS.index("#")
        key_col = self.HEADERS.index("Key")
        album_col = self.HEADERS.index("Album")
        disc_col = self.HEADERS.index("Disc")
        track_col = self.HEADERS.index("Track")
        # an album's tracks in their order: by disc, then track (none first)
        in_album = [int(t.disc_no or 0), int(t.track_no or 0)]
        name_cols = {self.HEADERS.index(h): f for h, f in (("Title", "title"), ("Artist", "artist"), ("Album", "album"),
                                                           ("Tie-up", "tieup"))}
        sort_col = self.table.horizontalHeader().sortIndicatorSection() if self.table.isSortingEnabled() else -1
        brush = None
        if self._loaded_uid is not None and t.uid == self._loaded_uid:
            brush = QtGui.QBrush(QtGui.QColor(current_theme().success))
        elif not t.analyzed:
            brush = QtGui.QBrush(QtGui.QColor(current_theme().text_dim))
        for c in sorted(range(len(values)), key=lambda c: c == sort_col):
            item = _SortItem(str(values[c]))
            if c == bpm_col:  # for BPM sorting
                item.set_sort(float(t.bpm or -1))
            elif c == art_col:  # the thumbnail's track
                item.setData(QtCore.Qt.UserRole, t.uid)
            elif c == index_col:
                item.set_sort(int(t.playlist_index or 0))
            elif c == key_col:  # in the Alphanumeric order (as text, 10A came before 2A)
                item.set_sort(key_order(t.key))
            elif c == album_col:   # by reading (Sort Names) or as written, then by disc and track
                name = t.sort_keys.get("album")
                item.set_sort([name if name is not None else t.album.casefold()] + in_album)
            elif c in (disc_col, track_col):
                item.set_sort(in_album if c == track_col else in_album[0])
            elif c in name_cols and t.sort_keys.get(name_cols[c]) is not None:   # by reading (Sort Names)
                item.set_sort(t.sort_keys[name_cols[c]])
            item.setData(_ANALYZED_ROLE, bool(t.analyzed))
            if brush is not None:
                item.setForeground(brush)
            if mark is not None:
                item.setToolTip(mark[0])
                if mark[1] is not None:
                    item.setBackground(mark[1])
            self.table.setItem(r, c, item)
    def _row_uid(self, row: int) -> str:
        """The track uid of a table row ("" for a file not analyzed)."""
        item = self.table.item(row, self.HEADERS.index(self.ART_HEADER))
        return str(item.data(QtCore.Qt.UserRole) or "") if item is not None else ""
    def _on_properties_loaded(self) -> None:
        properties = self.model.properties if self.model is not None else {}
        uid = properties.get("uid") if isinstance(properties, dict) else None
        loaded = str(uid or "").strip() or None
        if loaded != self._loaded_uid and self._shown_source().kind in LOADED_KINDS:
            self._loaded_uid = loaded
            self._refresh_current_source(reset_sort=True)   # the new track's candidates, related tracks or versions
        self._loaded_uid = loaded
        self._mark_loaded_track()
    def _mark_loaded_track(self) -> None:
        """Green text on the loaded track's rows, the default again on the ones green before (the
        rows are coloured when made)."""
        if self._marked_uid == self._loaded_uid:
            return
        green = QtGui.QBrush(QtGui.QColor(current_theme().success))
        dim = QtGui.QBrush(QtGui.QColor(current_theme().text_dim))
        art = self.HEADERS.index(self.ART_HEADER)
        uids = {uid for uid in (self._marked_uid, self._loaded_uid) if uid}
        for r in range(self.table.rowCount()):
            item = self.table.item(r, art)
            if item is None or item.data(QtCore.Qt.UserRole) not in uids:
                continue
            loaded = item.data(QtCore.Qt.UserRole) == self._loaded_uid
            for c in range(self.table.columnCount()):
                cell = self.table.item(r, c)
                if cell is None:
                    continue
                if loaded:
                    cell.setForeground(green)
                elif not bool(cell.data(_ANALYZED_ROLE)):
                    cell.setForeground(dim)
                else:
                    cell.setData(QtCore.Qt.ForegroundRole, None)
        self._marked_uid = self._loaded_uid
    def _on_activate(self, idx: QtCore.QModelIndex):
        r = idx.row()
        if not (0 <= r < self.table.rowCount()):
            return
        path_col = self.HEADERS.index("Path")
        item = self.table.item(r, path_col)
        if not item:
            return
        path = item.text()
        match = (next((m for m in self._music_matches if m.uid == self._row_uid(r)), None)
                 if self._shown_source().kind is SourceKind.MUSIC else None)
        if path and match is not None:
            self._deck_seek.load(path, max(0.0, match.start_sec - 1.0))
        elif path:
            self.bus.sig_request_load_track.emit(path)
    # The track panel: Edit / Index / Tie-ups / Export / Sync tabs on a thin vertical tab bar right of the track list, under the search (as
    # tall as the list). Clicking the open tab folds it to the tab bar; another tab unfolds it. Unfolded, it shows
    # the selected track (the first analyzed one), following the selection once it rests for PANEL_FOLLOW_MS (keys
    # held down do not load every track passed); a tab's changes not applied (Edit, Search Index) are asked about
    # first.
    EDIT_TAB, INDEX_TAB, TIEUPS_TAB, EXPORT_TAB, SYNC_TAB = 0, 1, 2, 3, 4
    TRACK_PANEL_WIDTH = 380
    TRACK_PANEL_MIN_WIDTH = 300
    PANEL_FOLLOW_MS = 120
    # Keyboard shortcuts (ui.shortcuts): on the table's selection, wherever the focus is
    def shortcut_handlers(self) -> dict:
        return {
            "library.previous": lambda: self._step_selection(-1),
            "library.next": lambda: self._step_selection(1),
            "library.load": self._load_selected,
            "library.browse_sources": self._toggle_sources,
            "library.search": self._focus_search,
            "library.music_search": self._toggle_mic,
            "library.locate_loaded": self._select_loaded_track,
            "library.edit_track": self._edit_selected,
            "library.search_index_track": lambda: self._open_tab_selected(self.INDEX_TAB),
            "library.tieups_track": lambda: self._open_tab_selected(self.TIEUPS_TAB),
            "library.rebuild_fingerprints": self._rebuild_fingerprints_selected,
            "library.find_tieups_on_web": self._find_tieups_selected,
            "library.tieup_works": self.open_works,
            "library.export_track": self._export_selected,
            "library.sync_track": lambda: self._open_tab_selected(self.SYNC_TAB),
            "library.write_tags": self._write_tags_selected,
            "library.reload_tags": self._reload_tags_selected,
            "library.rekordbox_sync_track": self._rekordbox_sync_selected,
            "library.export_tempo_map": self._export_tempo_map_selected,
            "library.export_jams": self._export_jams_selected,
            "library.render_audio": self._render_audio_selected,
            "library.reveal": self._reveal_selected,
            "library.new_playlist": lambda: self._create_playlist(self._shown_folder()),
            "library.new_playlist_folder": lambda: self._create_folder(self._shown_folder()),
            "library.reanalyze": self._reanalyze_selected,
            "library.remove_from_library": self._on_remove_selected,
            "library.remove_from_playlist": self._remove_selected_from_playlist,
        }
    def _select_row(self, row: int) -> None:
        self.table.setCurrentCell(row, max(self.table.currentColumn(), 0))
        self.table.scrollToItem(self.table.item(row, 0))
    def _step_selection(self, step: int) -> None:
        """Select the shown row before (``step`` -1) / after the current one; without one, the last / first."""
        n = self.table.rowCount()
        current = self.table.currentRow()
        if current < 0 or self.table.isRowHidden(current):
            rows = range(n) if step > 0 else range(n - 1, -1, -1)
        else:
            rows = range(current + 1, n) if step > 0 else range(current - 1, -1, -1)
        row = next((r for r in rows if not self.table.isRowHidden(r)), None)
        if row is not None:
            self._select_row(row)
    def _load_selected(self) -> None:
        """Load the current row when it is selected, else the first selected. In the sources panel, the
        highlighted source instead: shown in the library, the focus on its tracks."""
        if self.source_tree.hasFocus():
            self._on_source_changed(self.source_tree.currentItem())
            self.focus_tracks()
            return
        rows = self._selected_rows()
        if rows:
            row = self.table.currentRow() if self.table.currentRow() in rows else rows[0]
            self._on_activate(self.table.model().index(row, 0))
    def focus_tracks(self) -> None:
        self.table.setFocus(QtCore.Qt.ShortcutFocusReason)
    def _select_loaded_track(self) -> str | None:
        if not self._loaded_uid:
            return None
        row = next((r for r in range(self.table.rowCount())
                    if not self.table.isRowHidden(r) and self._row_uid(r) == self._loaded_uid), None)
        if row is None:
            return tr("The loaded track is not in the list shown.")
        self._select_row(row)
        return None
