"""What an action would change, before it does: each track, under it each field that changes, checked, its name, its
value now, an arrow, the value after; a box per field over the tree checks it in every track. Reload Tags' (the
files' tags over the library's), Import Analysis' (a file's marks over the track's) and Write Tags' (the library's
values into the file's places) confirmation; the tracks may come as they are read, the dialog shown before
(``pending``, ``set_read``)."""

from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets

from system.i18n import tr
from system.resource_paths import resource_path
from ui.theme import current_theme
from ui.widgets import tooltips
from ui.widgets.live_label import LiveLabel
from ui.widgets.pager import Pager

_FIELD_ROLE = QtCore.Qt.UserRole
_UID_ROLE = QtCore.Qt.UserRole + 1
_PLACE_ROLE = QtCore.Qt.UserRole + 2
_SKIPPED_ROLE = QtCore.Qt.UserRole + 3
_TRACK_ROLE = QtCore.Qt.UserRole + 4
_ROW_ROLE = QtCore.Qt.UserRole + 5


def note_area(text: str, theme) -> QtWidgets.QScrollArea:
    """Warning lines in the theme's warning colour, wrapped, scrolling past six lines: what is under them keeps its
    room however many there are (its label: the area's ``widget()``)."""
    label = QtWidgets.QLabel(text)
    label.setWordWrap(True)
    label.setStyleSheet(f"color: {theme.warning};")
    label.setAlignment(QtCore.Qt.AlignLeft | QtCore.Qt.AlignTop)
    label.setAutoFillBackground(False)
    area = QtWidgets.QScrollArea()
    area.setWidget(label)
    area.setWidgetResizable(True)
    area.setFrameShape(QtWidgets.QFrame.NoFrame)
    area.setHorizontalScrollBarPolicy(QtCore.Qt.ScrollBarAlwaysOff)
    area.viewport().setAutoFillBackground(False)
    area.setMaximumHeight(label.fontMetrics().lineSpacing() * 6 + 8)
    return area


def check_room(view: QtWidgets.QAbstractItemView) -> QtGui.QIcon:
    """A blank icon taking a check box's room, the view's icon size made as wide: a row without a check box (a
    track left out, one being read) keeps its text where the checkable rows' is. Measured with the view's own
    style (its style sheet's indicator included)."""
    style = view.style()
    size = view.iconSize()
    if not size.isValid():
        side = style.pixelMetric(QtWidgets.QStyle.PM_SmallIconSize, None, view)
        size = QtCore.QSize(side, side)
    option = QtWidgets.QStyleOptionViewItem()
    option.initFrom(view)
    option.rect = QtCore.QRect(0, 0, 400, view.fontMetrics().height() + 8)
    option.text = "x"
    option.features = (QtWidgets.QStyleOptionViewItem.HasCheckIndicator
                       | QtWidgets.QStyleOptionViewItem.HasDisplay)
    checked = style.subElementRect(QtWidgets.QStyle.SE_ItemViewItemText, option, view).x()
    option.features = (QtWidgets.QStyleOptionViewItem.HasDecoration
                       | QtWidgets.QStyleOptionViewItem.HasDisplay)
    option.decorationSize = size
    decorated = style.subElementRect(QtWidgets.QStyle.SE_ItemViewItemText, option, view).x()
    width = max(1, size.width() + checked - decorated)
    view.setIconSize(QtCore.QSize(width, size.height()))
    blank = QtGui.QPixmap(width, size.height())
    blank.fill(QtCore.Qt.transparent)
    return QtGui.QIcon(blank)


class ChangesDialog(QtWidgets.QDialog):
    """A track's row, its fields that change under it: each checked, its name, the value now, an arrow, the value
    after. Over the tree a box per field checks it in every track (partly: some)."""

    # one track: its row and its fields always shown, nothing to fold
    FLAT = False

    # the tracks of the page shown: [start, end) (the tracks being read: those first)
    shown_changed = QtCore.Signal(int, int)
    # the button clicked with ``keep_open``: the action runs with the dialog open (start_action, finish_action)
    action_requested = QtCore.Signal()

    def __init__(self, changes: list[tuple[str, str, list[tuple[str, str, str]]]], *, title: str, action: str,
                 fields: list[tuple[str, str]], now_header: str, after_header: str, note: str = "",
                 header: Optional[QtWidgets.QWidget] = None, footer: Optional[QtWidgets.QWidget] = None,
                 parent: Optional[QtWidgets.QWidget] = None, skipped: Optional[list[tuple[str, str]]] = None,
                 pending: Optional[list[tuple[str, str]]] = None, keep_open: bool = False):
        """``changes``: (a track's key (its uid), its title, its fields that change: (the field, the value now, the
        value after), or with the place it is in and its name: (field, now, after, place, place's name), a row per
        place), the tracks without one left out; ``fields``: (field, its name shown) in the order shown; ``action``
        the button's text; ``note``: a line over the tree (none: ""); ``header``: a widget over it all, ``footer``
        one under the tree (none: None); ``skipped``: (a track left out, why), greyed at the tree's end, a click
        unfolding why; ``pending``: (a track's key, its title) still being read, each a row saying so until
        ``set_read`` gives it its changes or why it is left out (the button waits for all of them); ``keep_open``: the
        button asks for the action (``action_requested``) and the dialog stays open with its progress and outcome
        until it is closed."""
        super().__init__(parent)
        self.setWindowTitle(title)
        self.setModal(True)
        theme = current_theme()
        self._fields = list(fields)
        self._names = dict(fields)
        self._field_boxes: dict[str, QtWidgets.QCheckBox] = {}
        self._grid = QtWidgets.QGridLayout()

        self._arrow = QtGui.QIcon(QtGui.QPixmap(str(resource_path("assets/icons/arrow_down.png")))
                                  .transformed(QtGui.QTransform().rotate(-90), QtCore.Qt.SmoothTransformation))
        self._dim = QtGui.QBrush(QtGui.QColor(theme.text_dim))
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels([tr("Field"), now_header, "", after_header])
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        tree_header = self.tree.header()
        tree_header.setStretchLastSection(True)
        tree_header.setSectionResizeMode(2, QtWidgets.QHeaderView.Fixed)
        self._room = check_room(self.tree)
        self.tree.itemChanged.connect(self._item_changed)
        self.tree.itemClicked.connect(self._unfold_skipped)
        # a hundred tracks a page, made when shown; the checks held apart (a field's box checks every page's)
        self._pager = Pager()
        self._pager.page_changed.connect(self._page_changed)
        self._unfolded: set[int] = set()        # the tracks left out whose why is unfolded

        self._keep_open = keep_open
        self._locked = False        # the action taken (or being): the checks held as they were
        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.btn_ok = buttons.addButton(action, QtWidgets.QDialogButtonBox.AcceptRole)
        self._cancel = buttons.button(QtWidgets.QDialogButtonBox.Cancel)
        buttons.accepted.connect(self._accepted)
        buttons.rejected.connect(self.reject)

        self._note_area = note_area("", theme)
        self.note: QtWidgets.QLabel = self._note_area.widget()
        self._status = LiveLabel()      # the read's progress, while the tracks are read
        self._status.setStyleSheet(f"color: {theme.text_dim};")
        self._outcome = QtWidgets.QLabel()      # the action's outcome
        self._outcome.setWordWrap(True)
        self._outcome.setVisible(False)
        root = QtWidgets.QVBoxLayout(self)
        if header is not None:
            root.addWidget(header)
        root.addWidget(self._note_area)
        root.addLayout(self._grid)
        root.addWidget(self.tree, 1)
        root.addWidget(self._pager)
        root.addWidget(self._status)
        root.addWidget(self._outcome)
        if footer is not None:
            root.addWidget(footer)
        root.addWidget(buttons)
        self.set_changes(changes, note, skipped, pending)
        self.resize(780, 560)

    def set_changes(self, changes: list[tuple[str, str, list[tuple[str, str, str]]]], note: str = "",
                    skipped: Optional[list[tuple[str, str]]] = None,
                    pending: Optional[list[tuple[str, str]]] = None) -> None:
        """The fields' boxes, the note and the tracks made again for ``changes`` (as ``__init__`` takes them, with
        ``skipped`` and ``pending``), every field checked, the first page shown. The checks are held here, a row per
        field and place of each track; the tree holds the page shown only (any number of tracks: a page's rows made,
        never all). FLAT: the one track's row with its fields, not folded or foldable."""
        self.set_note(note)
        # each track: (its key, its title, its rows: None while it is read), why it is left out ("" it is not)
        self._tracks = ([(uid, title, self._normal(rows)) for uid, title, rows in changes]
                        + [("", title, []) for title, _why in skipped or ()]
                        + [(uid, title, None) for uid, title in pending or ()])
        self._why = [""] * len(changes) + [why for _title, why in skipped or ()] + [""] * len(pending or ())
        self._unread = len(pending or ())
        self._checks = [[True] * len(rows or ()) for _uid, _title, rows in self._tracks]
        self._defaults: dict[str, bool] = {}       # a field's box clicked: the rows read after it checked so
        self._counts: dict[str, list[int]] = {}     # a field's rows: [checked, all]
        for _uid, _title, rows in self._tracks:
            for field, *_rest in rows or ():
                count = self._counts.setdefault(field, [0, 0])
                count[0] += 1
                count[1] += 1
        self._unfolded.clear()
        self._make_boxes()
        flat = self.FLAT and len(self._tracks) == 1 and not skipped and not pending
        self.tree.setRootIsDecorated(not flat)
        self.tree.setItemsExpandable(not flat)
        self._pager.set_total(len(self._tracks))
        self._show_page()
        self._rows_changed()
        self._update_status()

    @staticmethod
    def _normal(rows: Optional[list]) -> Optional[list]:
        """A track's rows as held: (field, now, after, place, place's name)."""
        if rows is None:
            return None
        return [(field, now, after, *(where if where else ("", ""))) for field, now, after, *where in rows]

    def set_note(self, note: str) -> None:
        """The line(s) over the tree (none: "")."""
        self.note.setText(note)
        self._note_area.setVisible(bool(note))

    def set_read(self, results: list[tuple[int, Optional[list], str]]) -> None:
        """Tracks read (``pending``'s, by their place in the list): (the place, its rows as ``changes`` gives them,
        why it is left out: "" none); a row checked unless its field's box was unchecked meanwhile. The page shown
        made again only when one of its tracks came."""
        start, end = self._pager.bounds()
        boxes, page = len(self._counts), []
        for k, rows, why in results:
            if not 0 <= k < len(self._tracks) or self._tracks[k][2] is not None:
                continue
            uid, title, _none = self._tracks[k]
            rows = [] if why else self._normal(rows or [])
            self._tracks[k] = (uid, title, rows)
            self._why[k] = why
            self._checks[k] = [self._defaults.get(field, True) for field, *_rest in rows]
            for (field, *_rest), checked in zip(rows, self._checks[k]):
                count = self._counts.setdefault(field, [0, 0])
                count[0] += int(checked)
                count[1] += 1
            self._unread -= 1
            if start <= k < end:
                page.append(k)
        if len(self._counts) != boxes:
            self._make_boxes()
        if page:        # only their rows made again (a page made whole each time held the GUI ~50 ms)
            self.tree.blockSignals(True)
            for k in page:
                self.tree.takeTopLevelItem(k - start)
                self._add_track(k, k - start)
            self.tree.blockSignals(False)
            self._fit_columns()
        self._rows_changed()
        self._update_status()

    def _accepted(self) -> None:
        if self._keep_open:
            self.action_requested.emit()
        else:
            self.accept()

    def start_action(self, text: str) -> None:
        """The action begun: the checks held as they are, its progress shown (``text``, then set_progress)."""
        self._locked = True
        self.btn_ok.setEnabled(False)
        for box in self._field_boxes.values():
            box.setEnabled(False)
        self._show_page(keep_scroll=True)
        self.set_progress(text)

    def set_progress(self, text: str) -> None:
        self._status.setText(text)
        self._status.setVisible(bool(text))

    def finish_action(self, failed: dict[int, str], lines: list[str]) -> None:
        """The action done: the tracks it failed on (their place, why) greyed, its outcome (``lines``) shown,
        Cancel now Close."""
        for k, why in failed.items():
            if 0 <= k < len(self._tracks):
                self._why[k] = why
        self.btn_ok.setVisible(False)
        self._cancel.setText(tr("Close"))
        self.set_progress("")
        self._outcome.setText("\n".join(lines))
        self._outcome.setVisible(bool(lines))
        self._show_page(keep_scroll=True)

    def reading(self) -> bool:
        """Whether tracks are still being read."""
        return self._unread > 0

    def has_changes(self) -> bool:
        """Whether a track has a change to show (checked or not)."""
        return bool(self._counts)

    def _update_status(self) -> None:
        if self._locked:
            return
        total = len(self._tracks)
        if self._unread:
            self._status.setText(tr("Reading the files' tags... {done} / {total}").format(
                done=total - self._unread, total=total))
        else:
            self._status.setText(tr("Nothing to write.") if not self._counts else "")
        self._status.setVisible(bool(self._status.text()))

    def _make_boxes(self) -> None:
        """A box per field some track changes, in the fields' order."""
        for box in self._field_boxes.values():
            self._grid.removeWidget(box)
            box.deleteLater()
        self._field_boxes.clear()
        for i, field in enumerate(f for f, _name in self._fields if f in self._counts):
            box = QtWidgets.QCheckBox(self._names[field])
            box.setChecked(True)
            box.clicked.connect(lambda _checked=False, field=field: self._check_field(field))
            self._field_boxes[field] = box
            self._grid.addWidget(box, i // 5, i % 5)

    def _page_changed(self, _page: int) -> None:
        self._show_page()
        self.shown_changed.emit(*self._pager.bounds())

    def _show_page(self, keep_scroll: bool = False) -> None:
        """The tree made for the pager's page: its tracks' rows checked as held, its tracks left out (not checkable,
        greyed, folded: a click unfolds why) and those being read (a row saying so) in their places."""
        start, end = self._pager.bounds()
        scroll = self.tree.verticalScrollBar().value()
        self.tree.blockSignals(True)
        self.tree.clear()
        for k in range(start, end):
            self._add_track(k)
        self.tree.blockSignals(False)
        self._fit_columns()
        if keep_scroll:
            self.tree.verticalScrollBar().setValue(scroll)
        else:
            self.tree.scrollToTop()

    def _fit_columns(self) -> None:
        self.tree.setColumnWidth(2, 28)
        for column, most in ((0, 200), (1, 320)):     # as wide as their texts, up to a bound (the rest the after's)
            self.tree.resizeColumnToContents(column)
            self.tree.setColumnWidth(column, min(self.tree.columnWidth(column) + 12, most))

    def _add_track(self, k: int, at: Optional[int] = None) -> None:
        """Track ``k``'s row with its rows under it, at the tree's end or at ``at``: checked as held, left out
        (greyed, why folded under it) or being read (a row saying so)."""
        uid, track_title, rows = self._tracks[k]
        if self._why[k]:
            top = QtWidgets.QTreeWidgetItem([track_title])
            top.setFlags(QtCore.Qt.ItemIsEnabled)
            top.setData(0, _SKIPPED_ROLE, True)
            top.setData(0, _TRACK_ROLE, k)
            top.setForeground(0, self._dim)
            top.setToolTip(0, tooltips.plain(self._why[k]))
            top.setIcon(0, self._room)
            reason = QtWidgets.QTreeWidgetItem([self._why[k]])
            reason.setFlags(QtCore.Qt.ItemIsEnabled)
            reason.setForeground(0, self._dim)
            reason.setToolTip(0, tooltips.plain(self._why[k]))
            top.addChild(reason)
            self._insert(top, at)
            reason.setFirstColumnSpanned(True)
            top.setExpanded(k in self._unfolded)
            return
        if rows is None:
            top = QtWidgets.QTreeWidgetItem([tr("{title}: reading the file...").format(title=track_title)])
            top.setFlags(QtCore.Qt.ItemIsEnabled)
            top.setForeground(0, self._dim)
            top.setIcon(0, self._room)
            self._insert(top, at)
            return
        top = QtWidgets.QTreeWidgetItem([track_title])
        if self._locked:        # what was chosen shown, no longer changed
            top.setFlags(top.flags() & ~QtCore.Qt.ItemIsUserCheckable)
        else:
            top.setFlags(top.flags() | QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsAutoTristate)
        font = top.font(0)
        font.setBold(True)
        top.setFont(0, font)
        for j, (field, now, after, place, place_name) in enumerate(rows):
            name = self._names.get(field, field)
            if place_name:
                name = tr("{field} ({place})").format(field=name, place=place_name)
            item = QtWidgets.QTreeWidgetItem([name, now or tr("(empty)"), "", after or tr("(empty)")])
            item.setFlags(item.flags() & ~QtCore.Qt.ItemIsUserCheckable if self._locked else
                          item.flags() | QtCore.Qt.ItemIsUserCheckable)
            item.setCheckState(0, QtCore.Qt.Checked if self._checks[k][j] else QtCore.Qt.Unchecked)
            item.setData(0, _FIELD_ROLE, field)
            item.setData(0, _UID_ROLE, uid)
            item.setData(0, _PLACE_ROLE, place)
            item.setData(0, _TRACK_ROLE, k)
            item.setData(0, _ROW_ROLE, j)
            item.setIcon(2, self._arrow)
            for column, text in ((1, now), (3, after)):
                item.setToolTip(column, tooltips.plain(text))
                if not text:
                    item.setForeground(column, self._dim)
            top.addChild(item)
        self._insert(top, at)
        top.setExpanded(True)

    def _insert(self, top: QtWidgets.QTreeWidgetItem, at: Optional[int]) -> None:
        if at is None:
            self.tree.addTopLevelItem(top)
        else:
            self.tree.insertTopLevelItem(at, top)
        top.setFirstColumnSpanned(True)

    def _rows(self):
        """The fields' rows of the page shown (a track's row aside)."""
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            if top.data(0, _SKIPPED_ROLE):
                continue
            for j in range(top.childCount()):
                yield top.child(j)

    def _unfold_skipped(self, item: QtWidgets.QTreeWidgetItem, _column: int) -> None:
        """A track left out clicked: why it was, unfolded under it (folded again on the next click)."""
        if item.data(0, _SKIPPED_ROLE):
            item.setExpanded(not item.isExpanded())
            self._unfolded.symmetric_difference_update({item.data(0, _TRACK_ROLE)})

    def _item_changed(self, item: QtWidgets.QTreeWidgetItem, _column: int) -> None:
        """A row checked or unchecked on the page (a track's row checks its rows: each comes here): held."""
        k, j = item.data(0, _TRACK_ROLE), item.data(0, _ROW_ROLE)
        if k is None or j is None:
            return
        checked = item.checkState(0) == QtCore.Qt.Checked
        if self._checks[k][j] != checked:
            self._checks[k][j] = checked
            self._counts[item.data(0, _FIELD_ROLE)][0] += 1 if checked else -1
        self._rows_changed()

    def _check_field(self, field: str) -> None:
        """A field's box clicked: its rows of every track checked, or unchecked when all were (every page's; the
        tracks read after it so too)."""
        checked, total = self._counts.get(field, (0, 0))
        state = checked != total
        self._defaults[field] = state
        for k, (_uid, _title, rows) in enumerate(self._tracks):
            for j, row in enumerate(rows or ()):
                if row[0] == field:
                    self._checks[k][j] = state
        if field in self._counts:
            self._counts[field][0] = total if state else 0
        self._show_page(keep_scroll=True)
        self._rows_changed()

    def _rows_changed(self, *_args) -> None:
        """The fields' boxes and the button follow the rows held (a field checked in some tracks: its box
        partly); the button waits for every track to be read."""
        for field, box in self._field_boxes.items():
            checked, total = self._counts.get(field, (0, 0))
            box.setCheckState(QtCore.Qt.PartiallyChecked if 0 < checked < total else
                              QtCore.Qt.Checked if total and checked == total else QtCore.Qt.Unchecked)
        self.btn_ok.setEnabled(not self._locked and self._ready() and not self._unread
                               and any(checked for checked, _total in self._counts.values()))

    def _ready(self) -> bool:
        """Whether the action may be taken, a field being checked (a subclass waiting on something: False)."""
        return True

    def chosen(self) -> dict[str, list[str]]:
        """The fields checked, by track key (a track with none left out)."""
        out: dict[str, list[str]] = {}
        for (uid, _title, rows), checks in zip(self._tracks, self._checks):
            for (field, *_rest), checked in zip(rows or (), checks):
                if checked:
                    out.setdefault(str(uid), []).append(str(field))
        return out

    def chosen_places(self) -> dict[str, dict[str, list[str]]]:
        """The places checked, by track key, then field (a row without a place: none listed for it)."""
        out: dict[str, dict[str, list[str]]] = {}
        for (uid, _title, rows), checks in zip(self._tracks, self._checks):
            for (field, _now, _after, place, _name), checked in zip(rows or (), checks):
                if checked:
                    places = out.setdefault(str(uid), {}).setdefault(str(field), [])
                    if place:
                        places.append(str(place))
        return out
