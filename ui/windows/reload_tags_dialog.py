"""Reload Tags: what the selected tracks' files hold that the library does not, each value as it is in the library and
as the file has it, checked to be read again (unchecked: the library's kept)."""

from __future__ import annotations

from typing import Optional

from PySide6 import QtWidgets

from system.i18n import tr
from ui.windows.changes_dialog import ChangesDialog

# the fields read again (core.library.records.TAG_FIELDS) by the library's column showing each (named as it is there)
FIELDS = (("Title", "title"), ("Artist", "artist"), ("Album", "album"), ("Comment", "comment"),
          ("Album Artist", "album_artist"), ("Disc", "disc"), ("Track", "track"), ("Date", "date"),
          ("Genre", "genre"), ("Composer", "composer"), ("Grouping", "grouping"), ("Label", "label"),
          ("Remixer", "remixer"), ("Description", "description"), ("ISRC", "isrc"))


class ReloadTagsDialog(ChangesDialog):
    """A track's row, its fields that change under it: each checked, its name, the library's value, an arrow, the
    file's value. Over the tree a box per field checks it in every track (partly: some)."""

    def __init__(self, changes: list[tuple[str, str, list[tuple[str, str, str]]]],
                 parent: Optional[QtWidgets.QWidget] = None):
        """``changes``: (a track's uid, its title, its fields that differ: (the field, the library's value, the
        file's value)), the tracks without one left out."""
        # imported here: ui.library imports this dialog (its actions), so ui.library at the top would be a cycle
        from ui.library.common import column_name
        super().__init__(changes, title=tr("Reload Tags"), action=tr("Reload Tags"),
                         fields=[(field, column_name(column)) for column, field in FIELDS],
                         now_header=tr("In the library"), after_header=tr("In the file"), parent=parent)
