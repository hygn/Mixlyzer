"""Reload Tags: what the selected tracks' files hold that the library does not, each value as it is in the library and
as the file has it, checked to be read again (unchecked: the library's kept)."""

from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtGui, QtWidgets

from system.i18n import tr
from system.resource_paths import resource_path
from ui.theme import current_theme

# the fields read again (core.library.records.TAG_FIELDS) by the library's column showing each (named as it is there)
FIELDS = (("Title", "title"), ("Artist", "artist"), ("Album", "album"), ("Comment", "comment"),
          ("Album Artist", "album_artist"), ("Disc", "disc"), ("Track", "track"), ("Date", "date"),
          ("Genre", "genre"), ("Composer", "composer"), ("Grouping", "grouping"), ("Label", "label"),
          ("Remixer", "remixer"), ("Description", "description"), ("ISRC", "isrc"))
_NAMES = {field: column for column, field in FIELDS}
_FIELD_ROLE = QtCore.Qt.UserRole
_UID_ROLE = QtCore.Qt.UserRole + 1


class ReloadTagsDialog(QtWidgets.QDialog):
    """A track's row, its fields that change under it: each checked, its name, the library's value, an arrow, the
    file's value. Over the tree a box per field checks it in every track (partly: some)."""

    def __init__(self, changes: list[tuple[str, str, list[tuple[str, str, str]]]],
                 parent: Optional[QtWidgets.QWidget] = None):
        """``changes``: (a track's uid, its title, its fields that differ: (the field, the library's value, the
        file's value)), the tracks without one left out."""
        super().__init__(parent)
        # imported here: ui.library imports this dialog (its actions), so ui.library at the top would be a cycle
        from ui.library.common import column_name
        self.setWindowTitle(tr("Reload Tags"))
        self.setModal(True)
        theme = current_theme()

        shown = {field for _uid, _title, fields in changes for field, _now, _after in fields}
        self._field_boxes: dict[str, QtWidgets.QCheckBox] = {}
        grid = QtWidgets.QGridLayout()
        for i, field in enumerate(f for _column, f in FIELDS if f in shown):
            box = QtWidgets.QCheckBox(column_name(_NAMES[field]))
            box.setChecked(True)
            box.clicked.connect(lambda _checked=False, field=field: self._check_field(field))
            self._field_boxes[field] = box
            grid.addWidget(box, i // 5, i % 5)

        arrow = QtGui.QIcon(QtGui.QPixmap(str(resource_path("assets/icons/arrow_down.png")))
                            .transformed(QtGui.QTransform().rotate(-90), QtCore.Qt.SmoothTransformation))
        dim = QtGui.QBrush(QtGui.QColor(theme.text_dim))
        self.tree = QtWidgets.QTreeWidget()
        self.tree.setColumnCount(4)
        self.tree.setHeaderLabels([tr("Field"), tr("In the library"), "", tr("In the file")])
        self.tree.setUniformRowHeights(True)
        self.tree.setSelectionMode(QtWidgets.QAbstractItemView.NoSelection)
        for uid, title, fields in changes:
            top = QtWidgets.QTreeWidgetItem([title])
            top.setFlags(top.flags() | QtCore.Qt.ItemIsUserCheckable | QtCore.Qt.ItemIsAutoTristate)
            font = top.font(0)
            font.setBold(True)
            top.setFont(0, font)
            self.tree.addTopLevelItem(top)
            top.setFirstColumnSpanned(True)
            for field, now, after in fields:
                item = QtWidgets.QTreeWidgetItem([column_name(_NAMES[field]), now or tr("(empty)"), "",
                                                  after or tr("(empty)")])
                item.setFlags(item.flags() | QtCore.Qt.ItemIsUserCheckable)
                item.setCheckState(0, QtCore.Qt.Checked)
                item.setData(0, _FIELD_ROLE, field)
                item.setData(0, _UID_ROLE, uid)
                item.setIcon(2, arrow)
                for column, text in ((1, now), (3, after)):
                    item.setToolTip(column, text)
                    if not text:
                        item.setForeground(column, dim)
                top.addChild(item)
            top.setExpanded(True)
        header = self.tree.header()
        header.setStretchLastSection(True)
        header.setSectionResizeMode(2, QtWidgets.QHeaderView.Fixed)
        self.tree.setColumnWidth(2, 28)
        for column, most in ((0, 200), (1, 320)):     # as wide as their texts, up to a bound (the rest the file's)
            self.tree.resizeColumnToContents(column)
            self.tree.setColumnWidth(column, min(self.tree.columnWidth(column) + 12, most))
        self.tree.itemChanged.connect(self._rows_changed)

        buttons = QtWidgets.QDialogButtonBox(QtWidgets.QDialogButtonBox.Cancel)
        self.btn_ok = buttons.addButton(tr("Reload Tags"), QtWidgets.QDialogButtonBox.AcceptRole)
        buttons.accepted.connect(self.accept)
        buttons.rejected.connect(self.reject)

        root = QtWidgets.QVBoxLayout(self)
        root.addLayout(grid)
        root.addWidget(self.tree, 1)
        root.addWidget(buttons)
        self.resize(780, 560)

    def _rows(self):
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
        self.btn_ok.setEnabled(any(True in seen for seen in states.values()))

    def chosen(self) -> dict[str, list[str]]:
        """The fields checked, by track uid (a track with none left out)."""
        out: dict[str, list[str]] = {}
        for item in self._rows():
            if item.checkState(0) == QtCore.Qt.Checked:
                out.setdefault(str(item.data(0, _UID_ROLE)), []).append(str(item.data(0, _FIELD_ROLE)))
        return out
