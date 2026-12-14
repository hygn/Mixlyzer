"""Labels show their text as it is, app-wide (installed once at the start, ``install``): a QLabel left at Qt's
default (AutoText) reads a text holding a tag as rich text, so a title such as ``<3`` or ``a <b> c`` is shown
otherwise than it is written. A track's title, a file's name or a sender's text is data, never markup, so no label
guesses: every label is made plain text before it is first sized (polished, or given its parent),
a message box's labels too; a label whose own text is written as rich text says so (``setTextFormat(RichText)``),
and whatever data goes into it is escaped (``html.escape``). Tooltips are their own (ui.widgets.tooltips: ``plain``
for a tooltip showing data)."""
from __future__ import annotations

from typing import Optional

from PySide6 import QtCore, QtWidgets

_filter: Optional[QtCore.QObject] = None
_TOOLTIP_LABEL = "QTipLabel"      # Qt's tooltip window: a label too, its text ui.widgets.tooltips'


def make_plain(label: QtWidgets.QLabel) -> None:
    """``label`` at Qt's default made plain text (one set to rich or plain text is left)."""
    if label.textFormat() == QtCore.Qt.AutoText:
        label.setTextFormat(QtCore.Qt.PlainText)


_FIRST = (QtCore.QEvent.Polish, QtCore.QEvent.ParentChange)     # before a label is first sized or drawn


class _PlainLabels(QtCore.QObject):
    def eventFilter(self, obj, event) -> bool:
        if (event.type() in _FIRST and isinstance(obj, QtWidgets.QLabel)
                and obj.metaObject().className() != _TOOLTIP_LABEL):
            make_plain(obj)
        return False


def install() -> None:
    """Every label plain text from now on (the application made)."""
    global _filter
    if _filter is None:
        _filter = _PlainLabels()
        QtWidgets.QApplication.instance().installEventFilter(_filter)
