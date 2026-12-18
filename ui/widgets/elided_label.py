"""A one-line label that never widens its window: a text longer than the room the layout gives it is cut with "…"
(the whole text in its tooltip). For titles, paths and messages, whose length has no bound."""

from __future__ import annotations

from PySide6 import QtCore, QtWidgets

from ui.widgets import tooltips


class ElidedLabel(QtWidgets.QLabel):
    def __init__(self, text: str = "", parent: QtWidgets.QWidget | None = None, *,
                 mode: QtCore.Qt.TextElideMode = QtCore.Qt.ElideRight):
        """``mode``: where the text is cut (ElideMiddle for a path: its file name stays)."""
        super().__init__(parent)
        self._full = ""
        self._template = ""      # setTemplate's: the text around the part cut
        self._part = ""
        self._mode = mode
        self.setTextFormat(QtCore.Qt.PlainText)      # a title, a path: never read as rich text
        self.setSizePolicy(QtWidgets.QSizePolicy.Ignored, QtWidgets.QSizePolicy.Preferred)
        self.setText(text)

    def setText(self, text: str) -> None:
        self._full = str(text or "")
        self._template = self._part = ""
        self._elide()

    def setTemplate(self, template: str, part: str) -> None:
        """``template`` with ``part`` at its "{part}", only ``part`` cut (the rest always shown: "A long title… and
        3 more")."""
        self._template, self._part = str(template), str(part or "")
        self._full = self._template.replace("{part}", self._part)
        self._elide()

    def text(self) -> str:
        return self._full

    def minimumSizeHint(self) -> QtCore.QSize:
        return QtCore.QSize(0, super().minimumSizeHint().height())

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        self._elide()

    def _elide(self) -> None:
        metrics, room = self.fontMetrics(), max(0, self.contentsRect().width())
        if self._template:
            around = self._template.replace("{part}", "")
            part = metrics.elidedText(self._part, self._mode, max(0, room - metrics.horizontalAdvance(around)))
            part = part or ("…" if self._part else "")      # no room left: the cut still shown
            shown = self._template.replace("{part}", part)
        else:
            shown = metrics.elidedText(self._full, self._mode, room)
        super().setText(shown)
        self.setToolTip(tooltips.plain(self._full) if shown != self._full else "")
