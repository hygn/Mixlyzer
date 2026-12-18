"""The track table's rows: the tracks shown, each cell read from its track when the view asks (only the rows in sight
are read: a source of thousands of tracks makes nothing per row), sorted and filtered by moving the rows, the selection
and the current row following their tracks."""
from __future__ import annotations

import enum
from typing import Callable, Optional, Sequence
from PySide6 import QtCore, QtGui
from ui.library.common import Track, key_order
from ui.theme import current_theme

# every cell's flags, made once: Qt asks them per cell (a selection's rows: every column of every row)
_FLAGS = QtCore.Qt.ItemIsEnabled | QtCore.Qt.ItemIsSelectable | QtCore.Qt.ItemIsDragEnabled

# a column's text, by its key (ui.library.common.COLUMNS)
_TEXT: dict[str, Callable[[Track], str]] = {
    "Art": lambda t: "",
    "#": lambda t: t._disp_playlist_index,
    "Title": lambda t: t.title,
    "Artist": lambda t: t.artist,
    "Album": lambda t: t.album,
    "Tie-up": lambda t: t.tieup,
    "BPM": lambda t: t._disp_bpm,
    "Key": lambda t: t._disp_key,
    "Duration": lambda t: t._disp_duration,
    "Loudness": lambda t: t._disp_loudness,
    "Rating": lambda t: t._disp_rating,
    "Added": lambda t: t._disp_added,
    "Path": lambda t: t.path,
    "Comment": lambda t: t.comment,
    "Album Artist": lambda t: t.album_artist,
    "Disc": lambda t: str(t.disc_no or ""),
    "Track": lambda t: str(t.track_no or ""),
    "Date": lambda t: t.date,
    "Genre": lambda t: t.genre,
    "Composer": lambda t: t.composer,
    "Grouping": lambda t: t.grouping,
    "Label": lambda t: t.label,
    "Remixer": lambda t: t.remixer,
    "Description": lambda t: t.description,
    "ISRC": lambda t: t.isrc,
}
# the columns sorted by their names' readings (Settings > Search, Sort Names: Track.sort_keys), else as written
_NAME_FIELDS = {"Title": "title", "Artist": "artist", "Tie-up": "tieup"}


def _in_album(t: Track) -> list:
    """An album's tracks in their order: by disc, then track (none first)."""
    return [int(t.disc_no or 0), int(t.track_no or 0)]


def sort_key(column: str) -> Callable[[Track], object]:
    """What a column sorts its tracks by: BPM, Loudness and # as numbers, Key in the Alphanumeric order (as text, 10A came before
    2A), the names by their readings, an album by its name then disc and track; the rest by its text, case folded."""
    if column == "BPM":
        return lambda t: float(t.bpm or -1)
    if column == "Loudness":       # none known first, then the quietest
        return lambda t: (t.loudness is not None, t.loudness if t.loudness is not None else 0.0)
    if column == "#":
        return lambda t: int(t.playlist_index or 0)
    if column == "Key":
        return lambda t: key_order(t.key)
    if column == "Album":
        return lambda t: [t.sort_keys.get("album") if t.sort_keys.get("album") is not None else t.album.casefold(),
                          *_in_album(t)]
    if column == "Disc":
        return lambda t: int(t.disc_no or 0)
    if column == "Track":
        return _in_album
    text = _TEXT[column]
    field = _NAME_FIELDS.get(column)
    if field is not None:
        return lambda t: t.sort_keys.get(field) if t.sort_keys.get(field) is not None else text(t).casefold()
    return lambda t: text(t).casefold()


class Order(enum.Enum):
    """The rows' order: by the sort column; by how well a typed query matches (the best first, then by the column), a
    query typed; by the column again once a column is chosen while a query is typed, until the query is cleared."""
    COLUMN = "column"
    RELEVANCE = "relevance"
    COLUMN_CHOSEN = "column chosen"


class TrackRows(QtCore.QAbstractTableModel):
    """The tracks of the source shown (set_tracks), sorted by a column (sort, stable: tracks alike keep their order) and
    the ones the search leaves out taken away (set_allowed), the best matches of a typed query first (Order). A cell's text, its colour (green the deck's track, dim one
    not analyzed: set_loaded) and its row's mark (a tooltip and a background: the Variants' songs, Search by Music's
    matches, the Mix Candidates') are read from the track when the view asks; UserRole is the track's uid."""

    def __init__(self, columns: Sequence[str], names: Sequence[str], parent=None):
        """``columns``: the columns' keys (ui.library.common.COLUMNS), ``names`` their headers."""
        super().__init__(parent)
        self._columns = tuple(columns)
        self._names = list(names)
        self._text = [_TEXT[c] for c in self._columns]
        self._all: list[Track] = []           # as given
        self._sorted: list[Track] = []        # sorted by _sort
        self._rows: list[Track] = []          # the ones shown, sorted
        self._marks: dict = {}                # uid -> (tooltip, background brush or None)
        self._allowed: Optional[set] = None   # the paths the search leaves (None: every track)
        self._sort: tuple[int, QtCore.Qt.SortOrder] = (-1, QtCore.Qt.SortOrder.AscendingOrder)
        self._order = Order.COLUMN
        self._relevance: dict = {}            # path -> how well the query matches it (higher first), in RELEVANCE
        self._loaded: Optional[str] = None
        self._brushes()

    def _brushes(self) -> None:
        theme = current_theme()
        self._green = QtGui.QBrush(QtGui.QColor(theme.success))
        self._dim = QtGui.QBrush(QtGui.QColor(theme.text_dim))

    # ---- the model ----
    def rowCount(self, parent=QtCore.QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._rows)

    def columnCount(self, parent=QtCore.QModelIndex()) -> int:
        return 0 if parent.isValid() else len(self._columns)

    def headerData(self, section, orientation, role=QtCore.Qt.DisplayRole):
        if orientation == QtCore.Qt.Horizontal and role == QtCore.Qt.DisplayRole and 0 <= section < len(self._names):
            return self._names[section]
        return None

    def flags(self, index):
        if not index.isValid():
            return QtCore.Qt.NoItemFlags
        return _FLAGS

    def data(self, index, role=QtCore.Qt.DisplayRole):
        row = index.row()
        if not 0 <= row < len(self._rows):
            return None
        t = self._rows[row]
        if role == QtCore.Qt.DisplayRole:
            return self._text[index.column()](t)
        if role == QtCore.Qt.ForegroundRole:
            if self._loaded is not None and t.uid == self._loaded:
                return self._green
            return None if t.analyzed else self._dim
        if role == QtCore.Qt.UserRole:
            return t.uid
        if role in (QtCore.Qt.ToolTipRole, QtCore.Qt.BackgroundRole):
            mark = self._marks.get(t.uid) if t.uid else None
            if mark is not None:
                return mark[0] if role == QtCore.Qt.ToolTipRole else mark[1]
        return None

    def cell(self, row: int, column: int) -> tuple:
        """A cell as the delegate paints it: (text, foreground brush or None, background brush or None, uid); data()'s
        roles in one call."""
        t = self._rows[row]
        mark = self._marks.get(t.uid) if t.uid else None
        if self._loaded is not None and t.uid == self._loaded:
            foreground = self._green
        else:
            foreground = None if t.analyzed else self._dim
        return self._text[column](t), foreground, mark[1] if mark is not None else None, t.uid

    def sort(self, column: int, order=QtCore.Qt.SortOrder.AscendingOrder) -> None:
        chosen = self._order is Order.RELEVANCE
        if (column, order) == self._sort and not chosen:
            return
        if chosen:
            self._order = Order.COLUMN_CHOSEN
        self._sort = (column, order)
        self._relayout(self._sorted_tracks(), self._allowed)

    def order(self) -> Order:
        return self._order

    # ---- the tracks ----
    def track(self, row: int) -> Track:
        return self._rows[row]

    def tracks(self, rows: Sequence[int]) -> list[Track]:
        """The tracks of ``rows`` (rows of the table), in one call: a whole library's selection read per row through
        `track` was a tenth of a second."""
        shown = self._rows
        return [shown[row] for row in rows]

    def shown(self) -> list[Track]:
        return list(self._rows)

    def set_tracks(self, tracks: Sequence[Track], marks: Optional[dict], column: int,
                   order: QtCore.Qt.SortOrder) -> None:
        """The rows made anew: ``tracks`` sorted by ``column`` in ``order``, every one shown; ``marks``: uid ->
        (tooltip, background brush or None) of the rows that have them."""
        self.beginResetModel()
        self._brushes()
        self._all = list(tracks)
        self._marks = dict(marks or {})
        self._allowed = None
        self._order = Order.COLUMN
        self._relevance = {}
        self._sort = (column, order)
        self._sorted = self._sorted_tracks()
        self._rows = self._sorted
        self.endResetModel()

    def clear(self) -> None:
        self.set_tracks([], None, *self._sort)

    def replace_tracks(self, tracks: Sequence[Track]) -> None:
        """The same source's tracks again (a library update: some added, changed or removed), each in its sorted
        place, the search's choice kept; the selection and the current row follow their tracks by uid (``tracks``
        holds each uid once)."""
        self._all = list(tracks)
        self._relayout(self._sorted_tracks(), self._allowed, key=lambda t: t.uid)

    def set_allowed(self, paths: Optional[set], relevance: Optional[dict] = None) -> None:
        """The tracks of ``paths`` shown, the others taken away (None: all); a row taken away leaves the selection.
        ``relevance``: a typed query's matches, path -> how well (higher first; a path without one after them), the
        rows in that order unless a column was chosen since the query was typed; None: no query, the column's order."""
        if relevance is None:
            order, relevance = Order.COLUMN, {}
        else:
            order = Order.COLUMN_CHOSEN if self._order is Order.COLUMN_CHOSEN else Order.RELEVANCE
        if paths != self._allowed or order is not self._order or (order is Order.RELEVANCE
                                                                  and relevance != self._relevance):
            self._order, self._relevance = order, dict(relevance)
            self._relayout(self._sorted, None if paths is None else set(paths))

    def all_left_out(self) -> bool:
        """The source has tracks and the search and filters leave none of them."""
        return bool(self._sorted) and self._allowed is not None and not self._rows

    def set_loaded(self, uid: Optional[str]) -> None:
        """The deck's track: its rows green, the ones green before as they were."""
        if uid == self._loaded:
            return
        self._loaded = uid
        if self._rows:
            self.dataChanged.emit(self.index(0, 0), self.index(len(self._rows) - 1, len(self._columns) - 1),
                                  [QtCore.Qt.ForegroundRole])

    def _sorted_tracks(self) -> list[Track]:
        column, order = self._sort
        if not 0 <= column < len(self._columns):
            return list(self._all)
        return sorted(self._all, key=sort_key(self._columns[column]),
                      reverse=order == QtCore.Qt.SortOrder.DescendingOrder)

    def _relayout(self, sorted_tracks: list[Track], allowed: Optional[set], key=id) -> None:
        """The rows moved to ``sorted_tracks`` (the ones in ``allowed``), the view's persistent indexes (the selection,
        the current row) moved with their tracks (found by ``key``), a track taken away's let go."""
        self.layoutAboutToBeChanged.emit()
        before = self._rows
        self._sorted = sorted_tracks
        self._allowed = allowed
        self._rows = sorted_tracks if allowed is None else [t for t in sorted_tracks if t.path in allowed]
        if self._order is Order.RELEVANCE:
            relevance = self._relevance
            self._rows = sorted(self._rows, key=lambda t: -relevance.get(t.path, -1))   # stable: the column's after
        where = {key(t): r for r, t in enumerate(self._rows)}
        old = self.persistentIndexList()
        new = []
        for index in old:
            r = where.get(key(before[index.row()])) if 0 <= index.row() < len(before) else None
            new.append(self.index(r, index.column()) if r is not None else QtCore.QModelIndex())
        self.changePersistentIndexList(old, new)
        self.layoutChanged.emit()
