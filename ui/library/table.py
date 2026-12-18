"""The track table: its rows painted fast, dragged and dropped."""
from __future__ import annotations

import json
from typing import Callable, Optional
from PySide6 import QtCore, QtGui, QtWidgets
from core.library import jobs
from core.library.service import LibraryService
from ui.library.common import _PLAYLIST_TRACKS_MIME, Track
from ui.library.rows import TrackRows
from ui.library.import_analysis import ANALYSIS_SUFFIXES


class FastDelegate(QtWidgets.QStyledItemDelegate):
    """The track table's cell delegate (its model a TrackRows), caching rendered text as pixmaps.

    On this platform a QTableView scroll cannot blit and repaints the whole
    viewport each step (~19ms for a screenful of CJK text), which competes with
    the 60fps playback rendering on the GUI thread and drops frames. Caching each
    cell's rendered text as a pixmap turns the repaint into a bitblt (~7ms),
    keeping it within the frame budget. Keyed by (text, width, height, selected).
    """

    _CACHE_LIMIT = 4000

    def __init__(self, parent=None, *, art_column: int = -1, library: Optional[LibraryService] = None):
        """``library``: the thumbnails' owner (read on its thread, painted when they come)."""
        super().__init__(parent)
        self._cache: dict = {}
        self._art_column = int(art_column)
        self._library = library
        self._art: dict = {}  # (uid, width, dpr) -> QPixmap or None (no thumbnail; or asked, not come yet)

    def clear_cache(self) -> None:
        self._cache.clear()
        self._art.clear()

    def _art_pixmap(self, uid: str, width: int, dpr: float):
        """The track's thumbnail scaled to ``width`` (logical px), or None (none, or still being read)."""
        key = (uid, width, dpr)
        if key not in self._art:
            if len(self._art) > self._CACHE_LIMIT:
                self._art.clear()
            self._art[key] = None
            if uid and self._library is not None:
                self._library.read(jobs.thumbnail, uid, max(1, round(width * dpr)),
                                   done=lambda image: self._art_came(key, image))
        return self._art[key]

    def _art_came(self, key: tuple, image) -> None:
        if image is None or key not in self._art:
            return
        pm = QtGui.QPixmap.fromImage(image)
        pm.setDevicePixelRatio(key[2])
        self._art[key] = pm
        view = self.parent()
        if isinstance(view, QtWidgets.QAbstractItemView):
            view.viewport().update()

    def paint(self, painter, option, index):
        rect = option.rect
        column = index.column()
        # the cell read from its track in one call (each index.data() crosses into Qt and back: four of them doubled
        # a repaint)
        text, foreground, background, uid = index.model().cell(index.row(), column)
        selected = bool(option.state & QtWidgets.QStyle.State_Selected)
        if selected:
            painter.fillRect(rect, option.palette.highlight())
        elif background is not None:     # a row's own (Variants: its song's)
            painter.fillRect(rect, background)
        if column == self._art_column:
            # the top of the art, fitted to the column's width
            dpr = painter.device().devicePixelRatio() or 1.0
            pm = self._art_pixmap(uid, rect.width(), dpr)
            if pm is not None:
                painter.save()
                painter.setClipRect(rect)
                painter.drawPixmap(rect.topLeft(), pm)
                painter.restore()
            return
        if not text:
            return
        color = foreground.color() if foreground is not None else None
        key = (text, rect.width(), rect.height(), selected, color.rgba() if color is not None else None)
        pm = self._cache.get(key)
        if pm is None:
            if len(self._cache) > self._CACHE_LIMIT:
                self._cache.clear()
            dpr = painter.device().devicePixelRatio() or 1.0
            pm = QtGui.QPixmap(max(1, round(rect.width() * dpr)), max(1, round(rect.height() * dpr)))
            pm.setDevicePixelRatio(dpr)
            pm.fill(QtCore.Qt.transparent)
            p = QtGui.QPainter(pm)
            p.setFont(option.font)
            if color is not None:
                p.setPen(color)
            else:
                p.setPen(option.palette.highlightedText().color() if selected else option.palette.text().color())
            text_rect = QtCore.QRect(0, 0, rect.width(), rect.height()).adjusted(4, 0, -4, 0)
            p.drawText(text_rect, QtCore.Qt.AlignVCenter | QtCore.Qt.TextSingleLine, text)
            p.end()
            self._cache[key] = pm
        painter.drawPixmap(rect.topLeft(), pm)


class _TrackTable(QtWidgets.QTableView):
    """Library table (its rows: ui.library.rows.TrackRows) whose rows drag out as their audio files (dropped on the
    deck, the window loads the track); files dropped on it from elsewhere go into the playlist it shows, or into the
    library (filesDropped: LibraryWidget._files_dropped_on_tracks); an analysis file (ANALYSIS_SUFFIXES: JAMS, MIDI)
    dropped alone on a track's row goes into that track (analysisDropped: LibraryWidget._import_analysis_dropped),
    the row outlined while it is over it."""

    playlistRowsDropped = QtCore.Signal(object, object)
    filesDropped = QtCore.Signal(object)   # paths dropped from elsewhere: a file manager, the track info onto a playlist
    analysisDropped = QtCore.Signal(str, int)   # an analysis file's path, the row it was dropped on

    def __init__(self, rows: TrackRows, index_column: int, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.rows = rows
        self.setModel(rows)
        # the header on a selection of its own, always empty: Qt's header asks at each paint whether its sections'
        # neighbours are selected (the style option's selected position, highlightSections off or not), a column
        # asked of every selected row's cells through the model's Python, 0.65 s a paint with 10,000 tracks selected
        self.horizontalHeader().setSelectionModel(QtCore.QItemSelectionModel(rows, self.horizontalHeader()))
        self._index_column = int(index_column)
        self._playlist_reorder_enabled = False
        self._drop_line_y: Optional[int] = None
        self._drop_row: Optional[int] = None
        self.takes_analysis: Callable[[int], bool] = lambda row: True   # a row an analysis file may go into
        self.setDragEnabled(True)
        self.setAcceptDrops(True)
        self.setDragDropMode(QtWidgets.QAbstractItemView.DragDrop)
        self.setDefaultDropAction(QtCore.Qt.MoveAction)
        self.setDropIndicatorShown(True)

    def rowCount(self) -> int:
        return self.rows.rowCount()

    def currentRow(self) -> int:
        return self.currentIndex().row()

    def track(self, row: int) -> Track:
        return self.rows.track(row)

    def selected_rows(self) -> list[int]:
        """The selected rows, from the selection's ranges (whole rows: SelectRows, every cell selectable). Never
        `selectedRows()`: it asks every cell of every row its flags, the model's Python, 1.6 million calls for
        50,000 tracks selected."""
        spans = self.selectionModel().selection()
        if len(spans) == 1:     # one range (select all, a Shift range): its rows as they are
            return list(range(spans[0].top(), spans[0].bottom() + 1))
        rows: set[int] = set()
        for span in spans:
            rows.update(range(span.top(), span.bottom() + 1))
        return sorted(rows)

    def setPlaylistReorderEnabled(self, enabled: bool) -> None:
        self._playlist_reorder_enabled = bool(enabled)

    def _entry_position(self, row: int) -> Optional[int]:
        """The playlist position of the table row (a playlist entry's identity)."""
        position = self.rows.track(row).playlist_index
        return int(position) if position is not None else None

    def drag_data(self, rows) -> QtCore.QMimeData:
        """What the rows drag out: their files, and in a playlist their entries by position."""
        data = QtCore.QMimeData()
        urls = []
        positions = []
        for row in sorted(set(rows)):
            path = self.rows.track(row).path
            if path:
                urls.append(QtCore.QUrl.fromLocalFile(path))
                positions.append(self._entry_position(row))
        if urls:
            data.setUrls(urls)
        if self._playlist_reorder_enabled and positions:
            # the entries by position: a track may be in the playlist more than once
            data.setData(
                _PLAYLIST_TRACKS_MIME,
                QtCore.QByteArray(json.dumps(positions).encode("utf-8")),
            )
        return data

    def startDrag(self, supported_actions):
        if self._playlist_reorder_enabled:
            self.sortByColumn(self._index_column, QtCore.Qt.AscendingOrder)
        data = self.drag_data(self.selected_rows())
        if not data.hasUrls():
            return
        # Do not use QAbstractItemView.startDrag here. When an internal drop is
        # accepted as a move, its default cleanup removes the source rows even
        # though the DB-backed table has already been rebuilt by our handler.
        drag = QtGui.QDrag(self)
        drag.setMimeData(data)
        drag.exec(
            QtCore.Qt.CopyAction | QtCore.Qt.MoveAction,
            QtCore.Qt.CopyAction,
        )

    def _drop_boundary(self, pos: QtCore.QPoint) -> tuple[int, int]:
        index = self.indexAt(pos)
        if index.isValid():
            rect = self.visualRect(index)
            after = pos.y() >= rect.center().y()
            return index.row() + int(after), rect.bottom() + 1 if after else rect.top()
        count = self.rowCount()
        if pos.y() <= 0 or not count:
            return 0, 0
        return count, self.visualRect(self.model().index(count - 1, 0)).bottom() + 1

    def _set_drop_line(self, y: Optional[int]) -> None:
        if self._drop_line_y != y:
            self._drop_line_y = y
            self.viewport().update()

    def _analysis_file(self, event) -> Optional[str]:
        """The analysis file dragged in from another program, alone; None for anything else."""
        data = event.mimeData()
        if event.source() is not None or not data.hasUrls() or len(data.urls()) != 1:
            return None
        url = data.urls()[0]
        path = url.toLocalFile() if url.isLocalFile() else ""
        return path if path.lower().endswith(ANALYSIS_SUFFIXES) else None

    def _analysis_row(self, event) -> Optional[int]:
        """The shown row an analysis file dragged in would go into (None: not over one that takes it)."""
        if self._analysis_file(event) is None:
            return None
        row = self.indexAt(event.position().toPoint()).row()
        return row if row >= 0 and self.takes_analysis(row) else None

    def _set_drop_row(self, row: Optional[int]) -> None:
        if self._drop_row != row:
            self._drop_row = row
            self.viewport().update()

    def _drag_analysis(self, event) -> bool:
        """An analysis file dragged in: the row under it outlined and the drop accepted there (True), else refused
        (True too: such a file is never taken as an audio file); False for any other drag."""
        if self._analysis_file(event) is None:
            self._set_drop_row(None)
            return False
        row = self._analysis_row(event)
        self._set_drop_row(row)
        if row is None:
            event.ignore()
        else:
            event.acceptProposedAction()
        return True

    def paintEvent(self, event):
        super().paintEvent(event)
        if self._drop_row is not None:
            painter = QtGui.QPainter(self.viewport())
            pen = QtGui.QPen(self.palette().highlight().color(), 2)
            painter.setPen(pen)
            top = self.rowViewportPosition(self._drop_row)
            painter.drawRoundedRect(QtCore.QRectF(2, top + 1, self.viewport().width() - 5, self.rowHeight(self._drop_row) - 2),
                                    3, 3)
            painter.end()
        if self._drop_line_y is None:
            return
        painter = QtGui.QPainter(self.viewport())
        pen = QtGui.QPen(self.palette().highlight().color(), 3)
        pen.setCapStyle(QtCore.Qt.RoundCap)
        painter.setPen(pen)
        y = max(1, min(self.viewport().height() - 2, self._drop_line_y))
        painter.drawLine(4, y, self.viewport().width() - 5, y)

    def dragEnterEvent(self, event):
        if self._drag_analysis(event):
            return
        if (
            self._playlist_reorder_enabled
            and event.source() is self
            and event.mimeData().hasFormat(_PLAYLIST_TRACKS_MIME)
        ):
            self._set_drop_line(self._drop_boundary(event.position().toPoint())[1])
            event.setDropAction(QtCore.Qt.MoveAction)
            event.accept()
            return
        if self._external_files(event):
            event.acceptProposedAction()
            return
        self._set_drop_line(None)
        event.ignore()

    def _external_files(self, event) -> bool:
        """Files dragged from another program, or with a playlist shown from anywhere else in the app (the loaded track
        out of the track info). The app's own drags carry their files too: into the whole library not taken (the
        track is in it), and this table's rows are moved, not added."""
        if not event.mimeData().hasUrls():
            return False
        source = event.source()
        return source is None or (self._playlist_reorder_enabled and source is not self)

    def dragLeaveEvent(self, event):
        self._set_drop_line(None)
        self._set_drop_row(None)
        event.accept()

    def dragMoveEvent(self, event):
        if self._drag_analysis(event):
            return
        if (
            self._playlist_reorder_enabled
            and event.source() is self
            and event.mimeData().hasFormat(_PLAYLIST_TRACKS_MIME)
        ):
            self._set_drop_line(self._drop_boundary(event.position().toPoint())[1])
            event.setDropAction(QtCore.Qt.MoveAction)
            event.accept()
            return
        if self._external_files(event):
            event.acceptProposedAction()
            return
        self._set_drop_line(None)
        event.ignore()

    def dropEvent(self, event):
        path, row = self._analysis_file(event), self._analysis_row(event)
        self._set_drop_row(None)
        if path is not None:
            if row is None:
                event.ignore()
                return
            self.analysisDropped.emit(path, row)
            event.acceptProposedAction()
            return
        if self._external_files(event):
            self._set_drop_line(None)
            paths = [url.toLocalFile() for url in event.mimeData().urls() if url.isLocalFile()]
            self.filesDropped.emit(paths)     # files and folders: their audio files taken by the library
            event.acceptProposedAction()
            return
        if not (
            self._playlist_reorder_enabled
            and event.source() is self
            and event.mimeData().hasFormat(_PLAYLIST_TRACKS_MIME)
        ):
            self._set_drop_line(None)
            event.ignore()
            return
        try:
            moved = [int(position) for position in json.loads(
                bytes(event.mimeData().data(_PLAYLIST_TRACKS_MIME)).decode("utf-8")
            )]
        except (UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
            self._set_drop_line(None)
            event.ignore()
            return
        pos = event.position().toPoint()
        boundary, _line_y = self._drop_boundary(pos)
        before_position = None
        for row in range(boundary, self.rowCount()):
            position = self._entry_position(row)
            if position is not None and position not in moved:
                before_position = position
                break
        self._set_drop_line(None)
        self.playlistRowsDropped.emit(moved, before_position)
        event.setDropAction(QtCore.Qt.MoveAction)
        event.accept()
