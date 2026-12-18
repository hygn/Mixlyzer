"""A path setting's field with Browse… beside it: the path typed, or picked in the system's file dialog (started where
the field points). A file or folder picked inside the app's resources or its folder is written relative to them, as the
shipped settings are (assets/sound/click.wav: the package's folder may move), any other as it is."""

from __future__ import annotations

import enum
from pathlib import Path

from PySide6 import QtWidgets

from system.i18n import tr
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
    absolute."""
    path = Path(picked).resolve()
    for root in (project_root(), app_folder()):
        try:
            return path.relative_to(Path(root).resolve()).as_posix()
        except ValueError:
            continue
    return str(path)
