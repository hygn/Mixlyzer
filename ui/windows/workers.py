from typing import Optional, Dict
from PySide6.QtCore import Signal, QSize
from PySide6.QtWidgets import (
    QDialog, QWidget, QVBoxLayout,
    QLabel, QListWidget, QListWidgetItem, QProgressBar,
    QDialogButtonBox, QTabWidget
)
from core.workflows.event_bus import EventBus
from system.i18n import tr, tr_mark, tr_n
from core.workflows.taskmanager import ANALYSIS, TIEUP_LOOKUP
from ui.widgets.elided_label import ElidedLabel
from ui.widgets.empty_note import EmptyNote

BAR_HEIGHT = 6      # a task's progress bar: a line under its title and status


class WorkersDialog(QDialog):
    """Subwindow showing the tasks in progress, a tab per kind (core.workflows.taskmanager): the analyses, and the tie-ups looked
    up on the web in the background (core.workflows.tieup_web), each tab's title with its count."""

    # Public signals (Dialog re-emits with same payload)
    sig_task_started = Signal(int, object)          # task_id, metadata
    sig_task_progress = Signal(int, float, str)     # task_id, progress(0..1), message
    sig_task_finished = Signal(int, str)    # task_id, error

    TABS = ((ANALYSIS, tr_mark("Analysis")), (TIEUP_LOOKUP, tr_mark("Tie-up Lookup")))
    ROWS = 50       # a tab's rows made at most for the tasks waiting: the others counted under them (a folder's drop
                    # made a row per file, ~1 ms and 36 KB each); a task being worked on always has its row

    def __init__(self):
        super().__init__()
        self.setWindowTitle(tr("Workers"))
        self.setModal(False)
        self.resize(500, 700)

        self._items: Dict[int, QListWidgetItem] = {}
        # a task's row's status label and bar, kept here: a widget put in an item's data comes back as a plain
        # QWidget / QObject, without its methods
        self._row_widgets: Dict[int, tuple] = {}
        self._lists: Dict[int, QListWidget] = {}     # a task's list (its tab's)
        # each tab's tasks without a row, in their order (the task itself: its status and progress as updated)
        self._unshown: Dict[str, Dict[int, object]] = {kind: {} for kind, _name in self.TABS}
        self._bus = None

        # UI: a list per kind, the tasks without a row counted under it
        root = QVBoxLayout(self)
        self.tabs = QTabWidget()
        self.lists = {kind: QListWidget() for kind, _name in self.TABS}
        self.left = {kind: QLabel() for kind, _name in self.TABS}
        for kind, _name in self.TABS:
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.addWidget(self.lists[kind], 1)
            EmptyNote(self.lists[kind], tr("No tasks in progress."))
            self.left[kind].setStyleSheet("color: gray;")
            self.left[kind].setContentsMargins(8, 2, 8, 2)
            self.left[kind].hide()
            lay.addWidget(self.left[kind])
            self.tabs.addTab(page, "")
        self._retitle()

        # Button box
        self.btn_box = QDialogButtonBox(QDialogButtonBox.Close)

        self.btn_box.rejected.connect(self.reject)

        root.addWidget(self.tabs)
        root.addWidget(self.btn_box)

    def _retitle(self) -> None:
        """Each tab's title with its tasks' count, and the tasks without a row counted under its list."""
        for i, (kind, name) in enumerate(self.TABS):
            left = len(self._unshown[kind])
            n = self.lists[kind].count() + left
            self.tabs.setTabText(i, tr("{name} ({n})").format(name=tr(name), n=n) if n else tr(name))
            self.left[kind].setText(tr_n("{n} track left", "{n} tracks left", left).format(n=left))
            self.left[kind].setVisible(left > 0)

    # EventBus wiring
    def set_bus(self, bus) -> None:
        # Disconnect previous bus
        if getattr(self, "_bus", None) is not None:
            self._disconnect_bus_signals(self._bus)
        self._bus = bus
        if bus is None:
            return
        # Connect new bus (signals assumed to exist)
        self._connect_bus_signals(bus)

    def _connect_bus_signals(self, bus:EventBus) -> None:
        bus.sig_task_created.connect(self._on_created)
        bus.sig_task_progress.connect(self._on_progress)
        bus.sig_task_finished.connect(self._on_finished)

    def _disconnect_bus_signals(self, bus) -> None:
        try:
            bus.sig_task_created.disconnect(self._on_created)
        except Exception:
            pass
        try:
            bus.sig_task_progress.disconnect(self._on_progress)
        except Exception:
            pass
        try:
            bus.sig_task_finished.disconnect(self._on_finished)
        except Exception:
            pass

    # Bus handlers
    def _on_created(self, task_id: int, metadata: Optional[object]):
        # Create UI entry and re-emit
        if task_id in self._items:
            return
        kind = self._kind(metadata)
        if self.lists[kind].count() >= self.ROWS:      # counted, its row made when it is worked on or room is made
            self._unshown[kind][task_id] = metadata
            self._retitle()
            self.sig_task_started.emit(task_id, metadata)
            return
        self._add_item(task_id, metadata)
        # Apply initial status/progress from task dataclass
        init_status = getattr(metadata, 'status', None)
        init_prog = getattr(metadata, 'progress', None)
        if init_status is not None or init_prog is not None:
            self._on_progress(task_id, float(init_prog or 0.0), str(init_status or ""))
        self.sig_task_started.emit(task_id, metadata)

    def _on_progress(self, task_id: int, progress: float, message: str):
        item = self._items.get(task_id)
        if not item:
            # a task without a row: being worked on now (a deck's track ahead of the others), its row at the top
            for unshown in self._unshown.values():
                metadata = unshown.get(task_id)
                if metadata is not None and not getattr(metadata, "waiting", False):
                    del unshown[task_id]
                    self._add_item(task_id, metadata, at=0)
                    item = self._items.get(task_id)
                    break
        if not item:
            self.sig_task_progress.emit(task_id, float(progress), message or "")
            return
        lbl_status, bar = self._row_widgets.get(task_id, (None, None))
        if bar is not None:
            p = max(0.0, min(1.0, float(progress)))
            bar.setValue(int(p * 100))
        if message and lbl_status is not None:
            lbl_status.setText(message)
        self.sig_task_progress.emit(task_id, float(progress), message or "")

    def _on_finished(self, task_id: int, error: Optional[str] = None):
        item = self._items.pop(task_id, None)
        self._row_widgets.pop(task_id, None)
        tasks = self._lists.pop(task_id, None)
        if item is not None and tasks is not None:
            tasks.takeItem(tasks.row(item))
            # its room to the next task without a row
            kind = next(k for k, lst in self.lists.items() if lst is tasks)
            unshown = self._unshown[kind]
            while unshown and tasks.count() < self.ROWS:
                next_id = next(iter(unshown))
                self._add_item(next_id, unshown.pop(next_id))
            self._retitle()
        elif any(self._unshown[kind].pop(task_id, None) is not None for kind in self._unshown):
            self._retitle()
        self.sig_task_finished.emit(task_id, error or "")

    def _kind(self, metadata: Optional[object]) -> str:
        """The tab a task is listed in (an unknown kind: the analyses')."""
        kind = getattr(metadata, "kind", ANALYSIS)
        return kind if kind in self.lists else ANALYSIS

    # Internal UI build
    def _add_item(self, task_id: int, metadata: Optional[object], at: Optional[int] = None):
        """The task's row, last in its tab (``at``: in that place)."""
        w = QWidget()
        lay = QVBoxLayout(w)
        lay.setContentsMargins(8, 6, 8, 8)
        lay.setSpacing(2)

        name = self._extract_name(metadata) or tr("Task {id}").format(id=task_id)
        # a long title or message is cut to the row (ElidedLabel), never widening it
        name_lbl = ElidedLabel(name)
        # Initial status text (task.status)
        init_status = getattr(metadata, 'status', '')
        status_lbl = ElidedLabel(str(init_status) if init_status is not None else '')
        status_lbl.setStyleSheet("color: gray;")

        # Progress bar: a thin line under the text, no percent (the status says what is done)
        bar = QProgressBar(); bar.setRange(0, 100); bar.setValue(0)
        bar.setTextVisible(False)
        bar.setFixedHeight(BAR_HEIGHT)
        # Initial progress (task.progress)
        pv = getattr(metadata, 'progress', None)
        if pv is not None:
            p = max(0.0, min(1.0, float(pv)))
            bar.setValue(int(p * 100))

        lay.addWidget(name_lbl)
        lay.addWidget(status_lbl)
        lay.addSpacing(4)
        lay.addWidget(bar)

        item = QListWidgetItem()
        item.setSizeHint(QSize(0, w.sizeHint().height()))
        tasks = self.lists[self._kind(metadata)]
        if at is None:
            tasks.addItem(item)
        else:
            tasks.insertItem(at, item)
        tasks.setItemWidget(item, w)
        self._items[task_id] = item
        self._row_widgets[task_id] = (status_lbl, bar)
        self._lists[task_id] = tasks
        self._retitle()

    def _extract_name(self, metadata: Optional[object]) -> Optional[str]:
        if metadata is None:
            return None
        v = getattr(metadata, 'songname', None)
        return str(v) if v is not None else None


