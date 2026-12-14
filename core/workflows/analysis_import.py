"""Import Analysis to a file: an analysis file's marks written over a track's stored analysis (core.library.jobs
.import_marks). The file goes through the analysis queue (AnalysisWorkflow.analyze_files: looked up on its thread,
a file the library does not hold analyzed into it first), the marks written once it is in the library (its uid, the
request's ``then``), dropped when it is not; then, as for a library track, the Rekordbox XML synced and the deck told
(``sig_track_analysis_replaced``)."""

from __future__ import annotations

import os
from typing import Callable

from PySide6 import QtCore

from core.library import jobs
from core.settings import store as settings_store
from system.i18n import tr


class AnalysisImport(QtCore.QObject):
    def __init__(self, *, workflow, library, bus, status_callback: Callable[[str], None],
                 parent: QtCore.QObject | None = None) -> None:
        super().__init__(parent)
        self._workflow = workflow            # core.workflows.analysis.AnalysisWorkflow
        self._library = library              # core.library.service.LibraryService
        self._bus = bus
        self._status = status_callback

    def request(self, path: str, marks: dict) -> None:
        """``marks`` (import_marks') over the file ``path``'s analysis: a library track's at once, else once the file
        is analyzed into the library."""
        def in_library(uid) -> None:
            if not uid:
                self._status(tr("Not imported: {file} could not be analyzed.").format(file=os.path.basename(path)))
                return
            self._write(uid, marks)

        self._workflow.analyze_files([path], in_library)

    def _write(self, uid: str, marks: dict) -> None:
        def written(analysis) -> None:
            self._bus.sig_rekordbox_sync_track_requested.emit(uid)
            self._bus.sig_track_analysis_replaced.emit(uid, analysis)

        self._library.write(jobs.import_marks, uid, marks,
                            bool(settings_store.current().libconfig.sync_stored_analysis), done=written,
                            failed=lambda exc: self._status(tr("The file could not be imported: {error}").format(
                                error=exc)))
