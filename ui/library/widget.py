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
from ui.library.common import (COLUMNS, LIBRARY_SOURCE, LIBRARY_UPDATE_DELAY_MS, LOADED_KINDS, Source,
    SourceKind, Track, column_name, row_to_track, shown_columns)
from ui.library.mix import MixMixin
from ui.library.music import MusicMixin
from ui.library.playlists import PLAYLIST_ADD_MS, PlaylistsMixin
from ui.library.rows import TrackRows
from ui.library.search import SearchMixin
from ui.library.sources import SourcesMixin
from ui.library.table import FastDelegate, _TrackTable
from ui.library.track_panel import TrackPanelMixin
from ui.widgets.empty_note import EmptyNote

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
        EmptyNote(self.table, self._empty_text)     # an empty list says why

    def _empty_text(self) -> str:
        """The track list's note while it shows no row: the search left none, or the source has none (said only
        once known: nothing while Mix Candidates or a folder's listing are on their way)."""
        if self.table.rows.all_left_out():
            return tr("No tracks match the search.")
        kind = self._shown_source().kind
        if kind in LOADED_KINDS and not self._loaded_uid:
            return tr("No track loaded.")
        if kind is SourceKind.MIX and self._mix_waiting():
            return ""
        return {
            SourceKind.LIBRARY: tr("The library has no tracks. Drag audio files here to analyze them."),
            SourceKind.MIX: tr("No tracks meet the criteria."),
            SourceKind.SAME_ARTIST: tr("No tracks share an artist with the loaded track."),
            SourceKind.SAME_ALBUM: tr("No tracks share an album with the loaded track."),
            SourceKind.SAME_WORK: tr("No tracks share a tie-up work with the loaded track."),
            SourceKind.VARIANTS_LOADED: tr("No variants of the loaded track."),
            SourceKind.VARIANTS: tr("No tracks with variants."),
            SourceKind.PLAYLIST: tr("The playlist has no tracks."),
        }.get(kind, "")

    def _build_table(self):
        """The track table, its columns, painting and actions."""
        # Table
        self.table = _TrackTable(TrackRows(self.HEADERS, [self._header_name(h) for h in self.HEADERS], self),
                                 self.HEADERS.index("#"))
        self.table.setAlternatingRowColors(True)
        self.table.verticalHeader().setVisible(False)
        self.table.setSelectionBehavior(QtWidgets.QAbstractItemView.SelectRows)
        self.table.setEditTriggers(QtWidgets.QAbstractItemView.NoEditTriggers)
        self.table.setSortingEnabled(True)
        # a column chosen while a query's best matches are first: its order (TrackRows.sort), its indicator shown
        self.table.horizontalHeader().sortIndicatorChanged.connect(self._show_sort_indicator)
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
        """The library shown, its tracks again (some added, changed or removed): each in its sorted place, the
        selection kept on its tracks; False (nothing done) when a track has no uid or two share one."""
        uids = {t.uid for t in tracks}
        if "" in uids or len(uids) != len(tracks):
            return False
        self._all_tracks = tracks
        self.table.rows.replace_tracks(tracks)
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
        """The rows of ``tracks``, sorted by the sort indicator; ``marks``: uid -> (tooltip, background brush or None)
        of the rows that have them. A row's cells are read from its track when they are drawn."""
        header = self.table.horizontalHeader()
        sort_section = header.sortIndicatorSection()
        sort_order = header.sortIndicatorOrder()
        if sort_section < 0:
            sort_section = self.HEADERS.index("Added")
            sort_order = QtCore.Qt.SortOrder.DescendingOrder
            header.setSortIndicator(sort_section, sort_order)
        self.table.rows.set_loaded(self._loaded_uid)
        self.table.rows.set_tracks(tracks, marks, sort_section, sort_order)
    def _row_uid(self, row: int) -> str:
        """The track uid of a table row ("" for a file not analyzed)."""
        return self.table.track(row).uid if 0 <= row < self.table.rowCount() else ""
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
        """Green text on the loaded track's rows, the default again on the ones green before."""
        self.table.rows.set_loaded(self._loaded_uid)
    def _on_activate(self, idx: QtCore.QModelIndex):
        r = idx.row()
        if not (0 <= r < self.table.rowCount()):
            return
        path = self.table.track(r).path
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
            # one track's only: nothing while several are selected
            "library.edit_track": self._for_one(self._edit_selected),
            "library.search_index_track": self._for_one(lambda: self._open_tab_selected(self.INDEX_TAB)),
            "library.tieups_track": self._for_one(lambda: self._open_tab_selected(self.TIEUPS_TAB)),
            "library.rebuild_fingerprints": self._for_one(self._rebuild_fingerprints_selected),
            "library.find_tieups_locally": self._find_tieups_locally_selected,
            "library.find_tieups_on_web": self._for_one(self._find_tieups_selected),
            "library.tieup_works": self.open_works,
            "library.export_track": self._export_selected,
            "library.sync_track": lambda: self._open_tab_selected(self.SYNC_TAB),
            "library.write_tags": self._write_tags_selected,
            "library.reload_tags": self._reload_tags_selected,
            "library.rekordbox_sync_track": self._for_one(self._rekordbox_sync_selected),
            "library.export_tempo_map": self._export_tempo_map_selected,
            "library.export_jams": self._export_jams_selected,
            "library.render_audio": self._for_one(self._render_audio_selected),
            "library.reveal": self._reveal_selected,
            "library.new_playlist": lambda: self._create_playlist(self._shown_folder()),
            "library.new_playlist_folder": lambda: self._create_folder(self._shown_folder()),
            "library.reanalyze": self._reanalyze_selected,
            "library.remove_from_library": self._on_remove_selected,
            "library.remove_from_playlist": self._remove_selected_from_playlist,
        }
    def _select_row(self, row: int) -> None:
        index = self.table.model().index(row, max(self.table.currentIndex().column(), 0))
        self.table.setCurrentIndex(index)
        self.table.scrollTo(index)
    def _step_selection(self, step: int) -> None:
        """Select the shown row before (``step`` -1) / after the current one; without one, the last / first."""
        n = self.table.rowCount()
        current = self.table.currentRow()
        if current < 0:
            row = 0 if step > 0 else n - 1
        else:
            row = current + step
        if 0 <= row < n:
            self._select_row(row)
    def _load_selected(self) -> None:
        """Load the selected track (one: nothing while several are selected). In the sources panel, the
        highlighted source instead: shown in the library, the focus on its tracks."""
        if self.source_tree.hasFocus():
            self._on_source_changed(self.source_tree.currentItem())
            self.focus_tracks()
            return
        rows = self._selected_rows()
        if len(rows) == 1:          # one track: never one of several picked
            self._on_activate(self.table.model().index(rows[0], 0))
    def focus_tracks(self) -> None:
        self.table.setFocus(QtCore.Qt.ShortcutFocusReason)
    def _select_loaded_track(self) -> str | None:
        if not self._loaded_uid:
            return None
        row = next((r for r in range(self.table.rowCount()) if self._row_uid(r) == self._loaded_uid), None)
        if row is None:
            return tr("The loaded track is not in the list shown.")
        self._select_row(row)
        return None
