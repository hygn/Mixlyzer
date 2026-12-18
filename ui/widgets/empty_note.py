"""A view's note while it has no rows ("No tasks in progress.", "No tracks match the search."): a label over its viewport,
shown only while the model is empty, so an empty list says why instead of showing a blank area."""

from __future__ import annotations

from typing import Callable, Union

from PySide6 import QtCore, QtWidgets

from ui.theme import current_theme


class EmptyNote(QtWidgets.QLabel):
    """Over ``view``'s viewport while its model has no rows: ``text`` (or what it returns, read each time the rows
    change; "" shows nothing), centred, dimmed, letting the mouse through to the view."""

    def __init__(self, view: QtWidgets.QAbstractItemView, text: Union[str, Callable[[], str]]):
        super().__init__(view.viewport())
        self._view = view
        self._text = text
        self.setAlignment(QtCore.Qt.AlignCenter)
        self.setWordWrap(True)
        self.setMargin(16)
        self.setAttribute(QtCore.Qt.WA_TransparentForMouseEvents)
        self.setStyleSheet(f"color: {current_theme().text_dim}; background: transparent;")
        view.viewport().installEventFilter(self)
        model = view.model()
        for signal in (model.rowsInserted, model.rowsRemoved, model.modelReset, model.layoutChanged):
            signal.connect(self.refresh)
        self.refresh()

    def refresh(self, *_args) -> None:
        """Shown or hidden as the rows are now, with the text for now."""
        empty = self._view.model().rowCount() == 0
        text = (self._text() if callable(self._text) else self._text) if empty else ""
        if text != self.text():
            self.setText(text)
        self.setGeometry(self._view.viewport().rect())
        self.setVisible(bool(text))

    def eventFilter(self, watched, event) -> bool:
        if event.type() == QtCore.QEvent.Resize:
            self.setGeometry(self._view.viewport().rect())
        return False
