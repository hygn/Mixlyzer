"""CUE page widgets, laid out like rekordbox's cue list: a side strip (list tabs,
pages) and 4 x 2 cue slots, each a colour squircle | name | SET / DEL | action
(JumpCUEs: SET / JUMP in one button). A slot with drag and drop on is dragged by
its squircle, letter or name onto another slot (the drag carries the cue's slot
letter as SLOT_MIME); a page arrow hovered with one turns the page."""
from __future__ import annotations

from PySide6 import QtCore, QtGui, QtWidgets

from ui.edit_panel.icons import icon
from ui.theme import current_theme
from system.i18n import tr

SLOT_ROWS = 4
SLOT_COLS = 2
SLOTS_PER_PAGE = SLOT_ROWS * SLOT_COLS
SLOT_MIME = "application/x-mixlyzer-cue-slot"   # a dragged cue: its slot letter (ASCII)
PAGE_TURN_MS = 600       # a page arrow hovered by a dragged cue turns the page this often


def color_swatch_icon(rgb: tuple[int, int, int], size: int = 14) -> QtGui.QIcon:
    """A squircle in ``rgb`` (for colour menus)."""
    pix = QtGui.QPixmap(size, size)
    pix.fill(QtCore.Qt.transparent)
    p = QtGui.QPainter(pix)
    p.setRenderHint(QtGui.QPainter.Antialiasing)
    p.setPen(QtCore.Qt.NoPen)
    p.setBrush(QtGui.QColor(*rgb))
    p.drawRoundedRect(QtCore.QRectF(0.5, 0.5, size - 1, size - 1), size * 0.3, size * 0.3)
    p.end()
    return QtGui.QIcon(pix)


def slot_letter(index: int) -> str:
    """Letter of the ``index``-th cue: A..Z, then AA, AB, ..."""
    out = ""
    n = int(index) + 1
    while n > 0:
        n, r = divmod(n - 1, 26)
        out = chr(ord("A") + r) + out
    return out


class _NameLabel(QtWidgets.QLabel):
    double_clicked = QtCore.Signal()

    def mouseDoubleClickEvent(self, event) -> None:
        self.double_clicked.emit()


class CueSlot(QtWidgets.QFrame):
    """One cue slot: colour squircle | letter | name | SET / DEL | action (JUMP / CALL).
    With ``set_in_action`` there is no SET / DEL button: the action button reads SET
    on an empty slot (``action_clicked`` either way). Double-clicking the name edits
    it (Enter keeps it, Esc cancels): ``renamed(str)``. With drag and drop on
    (``set_drag_and_drop``) a filled slot pressed on its squircle, letter or name and
    moved is ``drag_started(the press point)`` (the owner starts the drag: ``drag``),
    and a cue dropped on the slot is ``dropped(its slot letter)``."""

    squircle_clicked = QtCore.Signal()
    set_del_clicked = QtCore.Signal()
    action_clicked = QtCore.Signal()
    renamed = QtCore.Signal(str)
    drag_started = QtCore.Signal(QtCore.QPoint)
    dropped = QtCore.Signal(str)

    def __init__(self, action_text: str, height: int, parent=None, set_in_action: bool = False):
        super().__init__(parent)
        self._action_text = action_text
        self._set_in_action = bool(set_in_action)
        self.setObjectName("cueSlot")
        self.setFixedHeight(height)
        lay = QtWidgets.QHBoxLayout(self)
        lay.setContentsMargins(4, 1, 2, 1)
        lay.setSpacing(4)
        side = height - 6
        self.squircle = QtWidgets.QToolButton()
        self.squircle.setFixedSize(side, side)
        self.squircle.setCursor(QtCore.Qt.PointingHandCursor)
        font = self.font()
        font.setPointSize(9)
        self.letter = QtWidgets.QLabel()
        bold = QtGui.QFont(font)
        bold.setBold(True)
        self.letter.setFont(bold)
        self.letter.setFixedWidth(QtGui.QFontMetrics(bold).horizontalAdvance("WW"))
        self.name = _NameLabel()
        self.name.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.name.setFont(font)
        self.name_edit = QtWidgets.QLineEdit()
        self.name_edit.setFont(font)
        self.name_edit.setFixedHeight(height - 4)
        self.name_edit.setStyleSheet("QLineEdit { padding: 0 2px; }")
        self.name_stack = QtWidgets.QStackedWidget()
        self.name_stack.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.name_stack.addWidget(self.name)
        self.name_stack.addWidget(self.name_edit)
        self.name.double_clicked.connect(self._start_rename)
        self.name_edit.editingFinished.connect(self._finish_rename)
        self.name_edit.installEventFilter(self)
        self._raw_name = ""
        self._renamable = True
        self.btn_set = QtWidgets.QToolButton()
        self.btn_action = QtWidgets.QToolButton()
        self.btn_action.setText(action_text)
        action_w = 34 + 4 + 40 if self._set_in_action else 40  # also takes the SET / DEL place
        for b, w in ((self.btn_set, 34), (self.btn_action, action_w)):
            b.setFixedSize(w, height - 4)
            f = b.font()
            f.setPointSize(8)
            f.setBold(True)
            b.setFont(f)
            b.setStyleSheet("QToolButton { padding: 0; }")
        lay.addWidget(self.squircle)
        lay.addWidget(self.letter)
        lay.addWidget(self.name_stack, 1)
        lay.addWidget(self.btn_set)
        lay.addWidget(self.btn_action)
        self.btn_set.setVisible(not self._set_in_action)
        self.squircle.clicked.connect(self.squircle_clicked)
        self.btn_set.clicked.connect(self.set_del_clicked)
        self.btn_action.clicked.connect(self.action_clicked)
        self._dnd = False
        self._press: QtCore.QPoint | None = None      # where a press that may become a drag was (slot coordinates)
        self.squircle.installEventFilter(self)        # the button takes its presses: its moves are watched here
        self._show_drop_target(False)
        self.show_cue(None)

    def _show_drop_target(self, on: bool) -> None:
        theme = current_theme()
        border = theme.accent if on else theme.border
        self.setStyleSheet(
            f"QFrame#cueSlot {{ background: {theme.base}; border: 1px solid {border}; border-radius: 2px; }}"
        )

    # ---- drag and drop ----

    def set_drag_and_drop(self, on: bool) -> None:
        """Whether a filled slot can be dragged and a cue dropped on this one."""
        self._dnd = bool(on)
        self.setAcceptDrops(self._dnd)
        if not self._dnd:
            self._press = None
            self._show_drop_target(False)

    def _draggable(self) -> bool:
        return self._dnd and getattr(self, "_filled", False)

    def _far_enough(self, pos: QtCore.QPoint) -> bool:
        """A press moved far enough from where it was to be a drag."""
        return self._press is not None and \
            (pos - self._press).manhattanLength() >= QtWidgets.QApplication.startDragDistance()

    def _start_drag(self) -> None:
        press, self._press = self._press, None
        self.drag_started.emit(press)

    def drag(self, letter: str, hotspot: QtCore.QPoint) -> None:
        """Drag the cue in slot ``letter`` (its picture under the pointer at ``hotspot``) until it is dropped."""
        mime = QtCore.QMimeData()
        mime.setData(SLOT_MIME, QtCore.QByteArray(letter.encode("ascii")))
        drag = QtGui.QDrag(self)
        drag.setMimeData(mime)
        drag.setPixmap(self.grab())
        drag.setHotSpot(hotspot)
        drag.exec(QtCore.Qt.MoveAction)

    def mousePressEvent(self, event) -> None:
        # the letter and the name labels leave their presses to the slot
        if event.button() == QtCore.Qt.LeftButton and self._draggable():
            self._press = event.position().toPoint()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event) -> None:
        if event.buttons() & QtCore.Qt.LeftButton and self._far_enough(event.position().toPoint()):
            self._start_drag()
            return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event) -> None:
        self._press = None
        super().mouseReleaseEvent(event)

    def _accepts(self, event) -> bool:
        return self._dnd and event.mimeData().hasFormat(SLOT_MIME)

    def dragEnterEvent(self, event) -> None:
        if self._accepts(event):
            event.acceptProposedAction()
            self._show_drop_target(True)
        else:
            event.ignore()

    def dragMoveEvent(self, event) -> None:
        if self._accepts(event):
            event.acceptProposedAction()
        else:
            event.ignore()

    def dragLeaveEvent(self, event) -> None:
        self._show_drop_target(False)

    def dropEvent(self, event) -> None:
        self._show_drop_target(False)
        if not self._accepts(event):
            event.ignore()
            return
        event.acceptProposedAction()
        self.dropped.emit(bytes(event.mimeData().data(SLOT_MIME)).decode("ascii", "replace"))

    def show_cue(self, rgb: tuple[int, int, int] | None, letter: str = "", name: str = "", detail: str = "") -> None:
        """A cue (its colour, slot letter, name and a dim detail such as the time,
        shown when it has no name), or an empty slot."""
        theme = current_theme()
        self._cancel_rename()
        self._raw_name = name
        filled = rgb is not None
        side = self.squircle.width()
        radius = max(2, int(side * 0.3))
        if filled:
            color = "rgb({}, {}, {})".format(*rgb)
            self.squircle.setStyleSheet(
                f"QToolButton {{ background: {color}; border: 1px solid {color}; border-radius: {radius}px; }}"
                f"QToolButton:hover {{ border-color: {theme.text}; }}"
            )
        else:
            self.squircle.setStyleSheet(
                f"QToolButton {{ background: transparent; border: 1px solid {theme.border}; border-radius: {radius}px; }}"
            )
        self.squircle.setEnabled(filled)
        self.letter.setText(letter if filled else "")
        if name:
            self.name.setText(name)
            self.name.setStyleSheet("")
        else:
            self.name.setText(detail)
            self.name.setStyleSheet(f"color: {theme.text_dim};")
        self.name.setToolTip(tr("Double-click to rename.") if filled else "")
        self.btn_set.setText("DEL" if filled else "SET")
        if self._set_in_action:
            self.btn_action.setText(self._action_text if filled else "SET")
        else:
            self.btn_action.setEnabled(filled)
        self._filled = filled

    # ---- renaming ----

    def set_renamable(self, on: bool) -> None:
        """Whether double-clicking the name edits it (off: editing is off); a rename under
        way is cancelled."""
        self._renamable = bool(on)
        if not self._renamable:
            self._cancel_rename()

    def _start_rename(self) -> None:
        if not getattr(self, "_filled", False) or not self._renamable:
            return
        self.name_edit.setText(self._raw_name)
        self.name_stack.setCurrentWidget(self.name_edit)
        self.name_edit.setFocus()
        self.name_edit.selectAll()

    def _finish_rename(self) -> None:
        if self.name_stack.currentWidget() is not self.name_edit:
            return
        self.name_stack.setCurrentWidget(self.name)
        text = self.name_edit.text().strip()
        if text != self._raw_name:
            self.renamed.emit(text)

    def _cancel_rename(self) -> None:
        self.name_stack.setCurrentWidget(self.name)

    def eventFilter(self, obj, event) -> bool:
        if obj is self.squircle:
            kind = event.type()
            if kind == QtCore.QEvent.MouseButtonPress and event.button() == QtCore.Qt.LeftButton and self._draggable():
                self._press = self.squircle.mapTo(self, event.position().toPoint())
            elif kind == QtCore.QEvent.MouseMove and event.buttons() & QtCore.Qt.LeftButton \
                    and self._far_enough(self.squircle.mapTo(self, event.position().toPoint())):
                self.squircle.setDown(False)   # dragged, not clicked: no menu when it is let go
                self._start_drag()
                return True
            elif kind == QtCore.QEvent.MouseButtonRelease:
                self._press = None
            return False
        if obj is self.name_edit and event.type() == QtCore.QEvent.ShortcutOverride \
                and event.key() == QtCore.Qt.Key_Escape:
            event.accept()  # Esc cancels the rename, not the window's shortcut
            return True
        if obj is self.name_edit and event.type() == QtCore.QEvent.KeyPress and event.key() == QtCore.Qt.Key_Escape:
            self._cancel_rename()
            return True
        return super().eventFilter(obj, event)

    def set_action_lit(self, lit: bool) -> None:
        theme = current_theme()
        self.btn_action.setStyleSheet(
            f"QToolButton {{ padding: 0; background: {theme.accent}; border-color: {theme.accent}; color: {theme.on_accent}; }}"
            if lit else "QToolButton { padding: 0; }"
        )


class CuePageWidget(QtWidgets.QWidget):
    """Side strip (JumpCUE / CUE as two squares joined, the list's tool under them, page arrows and number)
    and a 4 x 2 slot grid per list. ``list_changed(int)``: 0 = JumpCUE, 1 = CUE."""

    list_changed = QtCore.Signal(int)
    page_changed = QtCore.Signal()

    def __init__(self, height: int, parent=None):
        super().__init__(parent)
        self.setFixedHeight(height)
        root = QtWidgets.QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(4)
        gap = 3
        row_h = (height - gap * (SLOT_ROWS - 1)) // SLOT_ROWS

        side = QtWidgets.QGridLayout()
        side.setContentsMargins(0, 0, 0, 0)
        side.setHorizontalSpacing(2)
        side.setVerticalSpacing(gap)
        half = 21

        def _side_btn(name: str, tip: str, w: int, checkable: bool = False) -> QtWidgets.QToolButton:
            b = QtWidgets.QToolButton()
            b.setIcon(icon(name))
            b.setIconSize(QtCore.QSize(14, 14))
            b.setToolTip(tip)
            b.setCheckable(checkable)
            b.setFixedSize(w, row_h)
            return b

        whole = half * 2 + 2
        self.tab_jump = _side_btn("cue_tab_jump", "JumpCUEs", whole // 2, checkable=True)
        self.tab_cue = _side_btn("cue_tab_memory", tr("CUE points"), whole // 2, checkable=True)
        self.tab_jump.setStyleSheet("QToolButton { border-top-right-radius: 0; border-bottom-right-radius: 0; }")
        self.tab_cue.setStyleSheet("QToolButton { border-left: none; border-top-left-radius: 0;"
                                   " border-bottom-left-radius: 0; }")
        self.tab_jump.setChecked(True)
        tabs = QtWidgets.QButtonGroup(self)
        tabs.setExclusive(True)
        tabs.addButton(self.tab_jump, 0)
        tabs.addButton(self.tab_cue, 1)
        tabs.idClicked.connect(self._on_tab)
        self.btn_prev = _side_btn("cue_page_prev", tr("Previous page"), half)
        self.btn_next = _side_btn("cue_page_next", tr("Next page"), half)
        self.page_label = QtWidgets.QLabel("1")
        self.page_label.setAlignment(QtCore.Qt.AlignCenter)
        self.page_label.setFixedSize(whole, row_h)
        f = self.page_label.font()
        f.setPointSize(9)
        self.page_label.setFont(f)
        self.page_label.setToolTip(tr("Page"))
        self.tool_slot = QtWidgets.QStackedWidget()  # per-list tool (JumpCUE: reanalyze, CUE: MEMORY)
        self.tool_slot.setFixedSize(whole, row_h)
        tab_row = QtWidgets.QHBoxLayout()
        tab_row.setSpacing(0)
        tab_row.addWidget(self.tab_jump)
        tab_row.addWidget(self.tab_cue)
        side.addLayout(tab_row, 0, 0, 1, 2)
        side.addWidget(self.tool_slot, 1, 0, 1, 2)
        side.addWidget(self.btn_prev, 2, 0)
        side.addWidget(self.btn_next, 2, 1)
        side.addWidget(self.page_label, 3, 0, 1, 2)
        root.addLayout(side)

        self.lists = QtWidgets.QStackedWidget()
        self.slots: list[list[CueSlot]] = []
        for action in ("JUMP", "CALL"):
            page = QtWidgets.QWidget()
            grid = QtWidgets.QGridLayout(page)
            grid.setContentsMargins(0, 0, 0, 0)
            grid.setHorizontalSpacing(4)
            grid.setVerticalSpacing(gap)
            slots = []
            for i in range(SLOTS_PER_PAGE):
                # no SET / DEL button: a cue is deleted from its squircle's menu (JumpCUEs:
                # SET in the JUMP button; CUE points: set with MEMORY)
                slot = CueSlot(action, row_h, set_in_action=True)
                grid.addWidget(slot, i % SLOT_ROWS, i // SLOT_ROWS)  # A-D left, E-H right
                slots.append(slot)
            self.lists.addWidget(page)
            self.slots.append(slots)
        root.addWidget(self.lists, 1)

        self.pages = [0, 0]
        self.btn_prev.clicked.connect(lambda: self._step_page(-1))
        self.btn_next.clicked.connect(lambda: self._step_page(1))
        # a dragged cue held over a page arrow turns the page (now, then every PAGE_TURN_MS while it stays)
        self._turn_step = 0
        self._turn_timer = QtCore.QTimer(self)
        self._turn_timer.setInterval(PAGE_TURN_MS)
        self._turn_timer.timeout.connect(self._turn_page)
        for b in (self.btn_prev, self.btn_next):
            b.setAcceptDrops(True)
            b.installEventFilter(self)

    def eventFilter(self, obj, event) -> bool:
        if obj in (self.btn_prev, self.btn_next):
            kind = event.type()
            if kind == QtCore.QEvent.DragEnter and event.mimeData().hasFormat(SLOT_MIME):
                event.acceptProposedAction()      # to be told when it leaves; no drop here (DragMove)
                self._turn_step = -1 if obj is self.btn_prev else 1
                self._turn_page()
                self._turn_timer.start()
                return True
            if kind == QtCore.QEvent.DragMove:
                event.ignore()
                return True
            if kind in (QtCore.QEvent.DragLeave, QtCore.QEvent.Drop):
                self._turn_timer.stop()
                return True
        return super().eventFilter(obj, event)

    def _turn_page(self) -> None:
        button = self.btn_prev if self._turn_step < 0 else self.btn_next
        if button.isEnabled():
            self._step_page(self._turn_step)
        else:                                    # the first or the last page
            self._turn_timer.stop()

    @property
    def current_list(self) -> int:
        return self.lists.currentIndex()

    def _on_tab(self, idx: int) -> None:
        self.lists.setCurrentIndex(idx)
        if idx < self.tool_slot.count():
            self.tool_slot.setCurrentIndex(idx)
        self.list_changed.emit(idx)
        self.page_changed.emit()

    def show_list(self, idx: int, page: int | None = None) -> None:
        """Show list ``idx`` (0 = JumpCUE, 1 = CUE), at ``page`` when given."""
        (self.tab_jump if idx == 0 else self.tab_cue).setChecked(True)
        if page is not None:
            self.pages[idx] = max(0, int(page))
        if idx != self.current_list:
            self._on_tab(idx)
        else:
            self.page_changed.emit()

    def _step_page(self, step: int) -> None:
        i = self.current_list
        self.pages[i] = max(0, self.pages[i] + step)
        self.page_changed.emit()

    def update_pager(self, list_idx: int, n_items: int, max_items: int | None = None) -> None:
        """Keep list ``list_idx``'s page in range for ``n_items`` slots in use (one
        spare page for a new cue once the last is full, up to ``max_items`` slots);
        the shown list's page is displayed."""
        i = int(list_idx)
        n_pages = n_items // SLOTS_PER_PAGE + 1
        if max_items is not None:
            n_pages = min(n_pages, -(-int(max_items) // SLOTS_PER_PAGE))
        self.pages[i] = min(self.pages[i], n_pages - 1)
        if i != self.current_list:
            return
        self.page_label.setText(str(self.pages[i] + 1))
        self.page_label.setToolTip(tr("Page {page} of {pages}").format(page=self.pages[i] + 1, pages=n_pages))
        self.btn_prev.setEnabled(self.pages[i] > 0)
        self.btn_next.setEnabled(self.pages[i] < n_pages - 1)

    def page_start(self, list_idx: int) -> int:
        return self.pages[list_idx] * SLOTS_PER_PAGE
