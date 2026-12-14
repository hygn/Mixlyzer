"""What an action would change, before it does: each track, under it each field that changes, checked, its name, its
value now, an arrow, the value after; a box per field over the tree checks it in every track. Reload Tags' (the
files' tags over the library's), Import Analysis' (a file's marks over the track's) and Write Tags' (the library's
values into the file's places) confirmation."""

from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets

from system.i18n import tr
from system.resource_paths import resource_path
from ui.theme import current_theme
from ui.widgets import tooltips

_FIELD_ROLE = QtCore.Qt.UserRole
_UID_ROLE = QtCore.Qt.UserRole + 1
_PLACE_ROLE = QtCore.Qt.UserRole + 2


class ChangesDialog(QtWidgets.QDialog):
    """A track's row, its fields that change under it: each checked, its name, the value now, an arrow, the value
    after. Over the tree a box per field checks it in every track (partly: some)."""

    # one track: its row and its fields always shown, nothing to fold
    FLAT = False

    def __init__(self, changes: list[tuple[str, str, list[tuple[str, str, str]]]], *, title: str, action: str,
                 fields: list[tuple[str, str]], now_header: str, after_header: str, note: str = "",
                 header: Optional[QtWidgets.QWidget] = None, footer: Optional[QtWidgets.QWidget] = None,
                 parent: Optional[QtWidgets.QWidget] = None):
        """``changes``: (a track's key (its uid), its title, its fields that change: (the field, the value now, the
        value after), or with the place it is in and its name: (field, now, after, place, place's name), a row per
        place), the tracks without one left out; ``fields``: (field, its name shown) in the order shown; ``action``
        the button's text; ``note``: a line over the tree (none: ""); ``header``: a widget over it all, ``footer``
        one under the tree (none: None)."""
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
        self.tree.itemChanged.connect(self._rows_changed)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.btn_ok = buttons.addButton(action, QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        self.note = QtWidgets.QLabel()
        self.note.setWordWrap(True)
        self.note.setStyleSheet(f"color: {theme.warning};")
        root = QtWidgets.QVBoxLayout(self)
        if header is not None:
            root.addWidget(header)
        root.addWidget(self.note)
        root.addLayout(self._grid)
        root.addWidget(self.tree, 1)
        if footer is not None:
            root.addWidget(footer)
        root.addWidget(buttons)
        self.set_changes(changes, note)
        self.resize(780, 560)

    def set_changes(self, changes: list[tuple[str, str, list[tuple[str, str, str]]]], note: str = "") -> None:
        """The tree, the fields' boxes and the note made again for ``changes`` (as ``__init__`` takes them), every
        field checked. FLAT: the one track's row with its fields, not folded or foldable."""
        self.note.setText(note)
        self.note.setVisible(bool(note))
        for box in self._field_boxes.values():
            self._grid.removeWidget(box)
            box.deleteLater()
        self._field_boxes.clear()
        shown = {row[0] for _uid, _title, rows in changes for row in rows}
        for i, field in enumerate(f for f, _name in self._fields if f in shown):
            box = QtWidgets.QCheckBox(self._names[field])
            box.setChecked(True)
            box.clicked.connect(lambda _checked=False, field=field: self._check_field(field))
            self._field_boxes[field] = box
            self._grid.addWidget(box, i // 5, i % 5)

        self.tree.blockSignals(True)
        self.tree.clear()
        flat = self.FLAT and len(changes) == 1
        self.tree.setRootIsDecorated(not flat)
        self.tree.setItemsExpandable(not flat)
        for uid, track_title, rows in changes:
            top = QtWidgets.QTreeWidgetItem([track_title])
            top.setFlags(top.flags() | QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsAutoTristate)
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            self.tree.addTopLevelItem(top)
            top.setFirstColumnSpanned(True)
            for field, now, after, *where in rows:
                place, place_name = where if where else ("", "")
                name = self._names.get(field, field)
                if place_name:
                    name = tr("{field} ({place})").format(field=name, place=place_name)
                item = QtWidgets.QTreeWidgetItem([name, now or tr("(empty)"), "", after or tr("(empty)")])
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(0, QtCore.Qt.Checked)
                item.setData(0, _FIELD_ROLE, field)
                item.setData(0, _UID_ROLE, uid)
                item.setData(0, _PLACE_ROLE, place)
                item.setIcon(2, self._arrow)
                for column, text in ((1, now), (3, after)):
                    item.setToolTip(column, tooltips.plain(text))
                    if not text:
                        item.setForeground(column, self._dim)
                top.addChild(item)
            top.setExpanded(True)
        self.tree.blockSignals(False)
        self.tree.setColumnWidth(2, 28)
        for column, most in ((0, 200), (1, 320)):     # as wide as their texts, up to a bound (the rest the after's)
            self.tree.resizeColumnToContents(column)
            self.tree.setColumnWidth(column, min(self.tree.columnWidth(column) + 12, most))
        self._rows_changed()

    def _rows(self):
        """The fields' rows (a track's row aside)."""
        for i in range(self.tree.topLevelItemCount()):
            top = self.tree.topLevelItem(i)
            for j in range(top.childCount()):
                yield top.child(j)

    def _check_field(self, field: str) -> None:
        """A field's box clicked: its rows of every track checked, or unchecked when all were."""
        rows = [item for item in self._rows() if item.data(0, _FIELD_ROLE) == field]
        state = QtCore.Qt.Unchecked if all(r.checkState(0) == QtCore.Qt.Checked for r in rows) else QtCore.Qt.Checked
        for item in rows:
            item.setCheckState(0, state)       # the tracks' rows follow (auto tristate)
        self._rows_changed()

    def _rows_changed(self, *_args) -> None:
        """The fields' boxes and the button follow the rows (a field checked in some tracks: its box partly)."""
        states: dict[str, set] = {}
        for item in self._rows():
            states.setdefault(item.data(0, _FIELD_ROLE), set()).add(item.checkState(0) == QtCore.Qt.Checked)
        for field, box in self._field_boxes.items():
            seen = states.get(field, set())
            box.setCheckState(QtCore.Qt.PartiallyChecked if len(seen) > 1 else
                              QtCore.Qt.Checked if True in seen else QtCore.Qt.Unchecked)
        self.btn_ok.setEnabled(self._ready() and any(True in seen for seen in states.values()))

    def _ready(self) -> bool:
        """Whether the action may be taken, a field being checked (a subclass waiting on something: False)."""
        return True

    def chosen(self) -> dict[str, list[str]]:
        """The fields checked, by track key (a track with none left out)."""
        out: dict[str, list[str]] = {}
        for item in self._rows():
            if item.checkState(0) == QtCore.Qt.Checked:
                out.setdefault(str(item.data(0, _UID_ROLE)), []).append(str(item.data(0, _FIELD_ROLE)))
        return out

    def chosen_places(self) -> dict[str, dict[str, list[str]]]:
        """The places checked, by track key, then field (a row without a place: none listed for it)."""
        out: dict[str, dict[str, list[str]]] = {}
        for item in self._rows():
            if item.checkState(0) == QtCore.Qt.Checked:
                places = out.setdefault(str(item.data(0, _UID_ROLE)), {}).setdefault(str(item.data(0, _FIELD_ROLE)), [])
                if item.data(0, _PLACE_ROLE):
                    places.append(str(item.data(0, _PLACE_ROLE)))
        return out
