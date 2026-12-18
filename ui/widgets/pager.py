"""Pages over a long list: a previous and a next arrow with "first–last of total" between them, hidden while
everything fits on one page. The list shows the rows of ``bounds()`` (the others hidden, not dropped: what they
hold, a check included, stays)."""

from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtWidgets

from system.i18n import tr

PAGE_SIZE = 100


class Pager(QtWidgets.QWidget):
    """``page_changed`` (the page, from 0) when an arrow moves it; ``set_total`` starts again on the first page."""

    page_changed = QtCore.Signal(int)

    def __init__(self, size: int = PAGE_SIZE, parent: Optional[QtWidgets.QWidget] = None) -> None:
        super().__init__(parent)
        self._size = max(1, int(size))
        self._total = 0
        self._page = 0
        self._prev = QtWidgets.QToolButton()
        self._prev.setArrowType(QtCore.Qt.LeftArrow)
        self._prev.setAutoRaise(True)
        self._prev.setToolTip(tr("Previous page"))
        self._next = QtWidgets.QToolButton()
        self._next.setArrowType(QtCore.Qt.RightArrow)
        self._next.setAutoRaise(True)
        self._next.setToolTip(tr("Next page"))
        self._label = QtWidgets.QLabel()
        self._prev.clicked.connect(lambda: self.set_page(self._page - 1))
        self._next.clicked.connect(lambda: self.set_page(self._page + 1))
        row = QtWidgets.QHBoxLayout(self)
        row.setContentsMargins(0, 0, 0, 0)
        row.addStretch(1)
        row.addWidget(self._prev)
        row.addWidget(self._label)
        row.addWidget(self._next)
        row.addStretch(1)
        self.setVisible(False)

    def pages(self) -> int:
        return max(1, -(-self._total // self._size))

    def page(self) -> int:
        return self._page

    def bounds(self) -> tuple[int, int]:
        """The rows of the page shown: [start, end)."""
        start = self._page * self._size
        return start, min(start + self._size, self._total)

    def set_total(self, total: int) -> None:
        """``total`` rows, the first page shown (no ``page_changed``: the list shows it itself)."""
        self._total = max(0, int(total))
        self._page = 0
        self._update()

    def set_page(self, page: int) -> None:
        page = min(max(0, int(page)), self.pages() - 1)
        if page == self._page:
            return
        self._page = page
        self._update()
        self.page_changed.emit(page)

    def _update(self) -> None:
        start, end = self.bounds()
        self._label.setText(tr("{first}–{last} of {total}").format(first=start + 1, last=end, total=self._total))
        self._prev.setEnabled(self._page > 0)
        self._next.setEnabled(self._page < self.pages() - 1)
        self.setVisible(self._total > self._size)
