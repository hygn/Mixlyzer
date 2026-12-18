"""A path setting's field with Browse… beside it: the path typed, or picked in the system's file dialog (started where
the field points). A file or folder picked inside the app's resources or its folder is written relative to them, as the
shipped settings are (assets/sound/click.wav: the package's folder may move), any other as it is."""

from __future__ import annotations

import enum
import os
from pathlib import Path

from PySide6 import QtWidgets

from system.i18n import tr
from system.os_support import path_key
from system.resource_paths import app_folder, project_root


class PathKind(enum.Enum):
    OPEN = "open"       # a file that exists (a model, a sound, an image)
    SAVE = "save"       # a file written (a log, the Rekordbox XML): may not exist yet
    FOLDER = "folder"   # a folder (the library)


def path_row(edit: QtWidgets.QLineEdit, kind: PathKind, caption: str, file_filter: str = "") -> QtWidgets.QWidget:
    """``edit`` and a Browse… button on one row (the row to put in the form in its place). ``caption``: the file
    dialog's title; ``file_filter``: its file types (Qt's "Name (*.ext)")."""
    row = QtWidgets.QWidget()
    layout = QtWidgets.QHBoxLayout(row)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.addWidget(edit, 1)
    button = QtWidgets.QPushButton(tr("Browse…"))
    button.setToolTip(tr("Opens a dialog to choose the path. The path can also be typed in the field."))
    layout.addWidget(button)

    def browse() -> None:
        start = _start(edit.text())
        if kind is PathKind.FOLDER:
            picked = QtWidgets.QFileDialog.getExistingDirectory(row, caption, start)
        elif kind is PathKind.SAVE:
            # the app writes the file itself, appending or replacing: no question about one already there
            picked, _ = QtWidgets.QFileDialog.getSaveFileName(row, caption, start, file_filter, "",
                                                              QtWidgets.QFileDialog.DontConfirmOverwrite)
        else:
            picked, _ = QtWidgets.QFileDialog.getOpenFileName(row, caption, start, file_filter)
        if picked:
            edit.setText(setting_text(picked))

    button.clicked.connect(browse)
    return row


def _start(text: str) -> str:
    """Where the dialog opens: the path the field names (a relative one from the app's folder, else its resources),
    or the nearest folder of it that exists, else the app's folder."""
    text = text.strip()
    if text:
        path = Path(text)
        for root in ((None,) if path.is_absolute() else (app_folder(), project_root())):
            candidate = path if root is None else root / path
            for place in (candidate, *candidate.parents):
                if place.exists():
                    return str(place)
    return str(app_folder())


def setting_text(picked: str) -> str:
    """A picked path as the setting writes it: relative (with /) inside the app's resources or its folder, else
    absolute as the user picked it: links and drives are not followed (a mapped drive stays its letter, not the
    share's UNC path; a subst drive or a link stays as spelled). Whether it is inside is asked of the path as picked
    and of where it leads (the app's root is resolved: run from a subst drive, the picked spelling is not its)."""
    path = os.path.abspath(picked)
    for root in (project_root(), app_folder()):
        for inside, base in ((path, os.path.abspath(root)), (os.path.realpath(path), os.path.realpath(root))):
            rest = _under(inside, base)
            if rest is not None:
                return rest
    return path


def _under(path: str, root: str) -> str | None:
    """``path`` relative to ``root`` with /, when it is in it (compared by ``path_key``: Windows' case, macOS'
    NFC / NFD alike); else None."""
    key, root_key = path_key(path), path_key(root)
    if key == root_key:
        return "."
    if not key.startswith(root_key.rstrip(os.sep) + os.sep):
        return None
    return Path(*Path(path).parts[len(Path(root_key).parts):]).as_posix()
