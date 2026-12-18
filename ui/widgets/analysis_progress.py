"""The status bar's analysis progress: a bar counted in tracks and how many of the batch are left, from the task
list's analysis tasks (core.workflows.taskmanager, the Workers window's Analysis tab). A batch is the tasks made
while one runs: it ends when the last one finishes, and the widget hides."""

from __future__ import annotations

from typing import Optional

from PySide6 import QtWidgets

from core.workflows.event_bus import EventBus
from core.workflows.taskmanager import ANALYSIS
from system.i18n import tr, tr_n
from ui.widgets.live_label import LiveLabel


class AnalysisProgress(QtWidgets.QWidget):
    STEPS = 1000        # the bar's range: a track's own progress shows within its step
    BAR_WIDTH = 140

    def __init__(self, bus: EventBus, parent: Optional[QtWidgets.QWidget] = None):
        super().__init__(parent)
        self._running: dict[int, float] = {}   # the batch's tasks not finished -> their progress (0..1)
        self._done = 0                         # the batch's tasks finished (or failed)
        self.label = LiveLabel()
        self.bar = QtWidgets.QProgressBar()
        self.bar.setRange(0, self.STEPS)
        self.bar.setTextVisible(False)
        self.bar.setFixedSize(self.BAR_WIDTH, self.label.fontMetrics().height())
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 6, 0)
        row.addWidget(self.label)
        row.addWidget(self.bar)
        # its own width only (the status bar gives the room left to its widgets): the message keeps the rest
        self.setSizePolicy(QtWidgets.QSizePolicy.Fixed, QtWidgets.QSizePolicy.Fixed)
        self.setToolTip(tr("Shows the progress of this batch's analyses. Workers lists each one."))
        self.hide()
        bus.sig_task_created.connect(self._on_created)
        bus.sig_task_progress.connect(self._on_progress)
        bus.sig_task_finished.connect(self._on_finished)

    def _on_created(self, task_id: int, task: object) -> None:
        if getattr(task, "kind", ANALYSIS) != ANALYSIS:
            return
        self._running[task_id] = float(getattr(task, "progress", 0.0) or 0.0)
        self._show()

    def _on_progress(self, task_id: int, progress: float, _message: str) -> None:
        if task_id in self._running:
            self._running[task_id] = float(progress)
            self._show()

    def _on_finished(self, task_id: int, _error: Optional[str]) -> None:
        if self._running.pop(task_id, None) is None:
            return
        self._done += 1
        if not self._running:      # the batch is over
            self._done = 0
            self.hide()
            return
        self._show()

    def _show(self) -> None:
        total = self._done + len(self._running)
        left = len(self._running)
        progress = self._done + sum(max(0.0, min(1.0, p)) for p in self._running.values())
        self.bar.setValue(int(self.STEPS * progress / total))
        self.label.setText(tr_n("{left} of {total} track left", "{left} of {total} tracks left", total).format(
            left=left, total=total))
        if not self.isVisible():
            self.show()
