"""A question whose buttons say what each one does, never Yes / No (the Windows dialog guidelines: each commit
button a specific answer to the question). Callers reach these through the module (``ask.confirm(...)``), so a test
patches them in one place."""
from __future__ import annotations

from typing import Any, Optional, Sequence

from PySide6 import QtWidgets


def choose(parent: Optional[QtWidgets.QWidget], title: str, text: str, actions: Sequence[tuple[str, Any]], *,
           default: Optional[int] = None, cancel: bool = True, escape: Optional[int] = None,
           informative: str = "", icon: QtWidgets.QMessageBox.Icon = QtWidgets.QMessageBox.Question) -> Any:
    """The value of the action pressed, each action a button labelled with what it does, in order; None for Cancel.
    ``default``: the index of the action Enter presses (None: Cancel, else the first action). Without Cancel, Esc and
    the close button press the action at ``escape``."""
    box = QtWidgets.QMessageBox(icon, title, text, QtWidgets.QMessageBox.NoButton, parent)
    if informative:
        box.setInformativeText(informative)
    buttons = [box.addButton(label, QtWidgets.QMessageBox.AcceptRole) for label, _value in actions]
    cancel_button = box.addButton(QtWidgets.QMessageBox.Cancel) if cancel else None
    if default is not None:
        box.setDefaultButton(buttons[default])
    else:
        box.setDefaultButton(cancel_button if cancel_button is not None else buttons[0])
    if cancel_button is not None:
        box.setEscapeButton(cancel_button)
    elif escape is not None:
        box.setEscapeButton(buttons[escape])
    box.exec()
    clicked = box.clickedButton()
    for button, (_label, value) in zip(buttons, actions):
        if clicked is button:
            return value
    if cancel_button is None and escape is not None:
        return actions[escape][1]
    return None


def text(parent: Optional[QtWidgets.QWidget], title: str, label: str, action: str, value: str = "") -> Optional[str]:
    """A line of text typed, its OK button ``action`` (Create, Rename); None for Cancel."""
    dialog = QtWidgets.QInputDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setTextValue(value)
    dialog.setOkButtonText(action)
    return dialog.textValue() if dialog.exec() == QtWidgets.QDialog.Accepted else None


def item(parent: Optional[QtWidgets.QWidget], title: str, label: str, items: Sequence[str], action: str) -> Optional[str]:
    """One of ``items`` picked from a list, its OK button ``action``; None for Cancel."""
    dialog = QtWidgets.QInputDialog(parent)
    dialog.setWindowTitle(title)
    dialog.setLabelText(label)
    dialog.setComboBoxItems(list(items))
    dialog.setComboBoxEditable(False)
    dialog.setOkButtonText(action)
    return dialog.textValue() if dialog.exec() == QtWidgets.QDialog.Accepted else None


def confirm(parent: Optional[QtWidgets.QWidget], title: str, text: str, action: str, *, default: bool = False,
            icon: QtWidgets.QMessageBox.Icon = QtWidgets.QMessageBox.Question) -> bool:
    """True when the user pressed ``action`` (a verb naming what it does), False for Cancel. ``default``: Enter presses
    the action (else Cancel)."""
    return choose(parent, title, text, [(action, True)], default=0 if default else None, icon=icon) is True
