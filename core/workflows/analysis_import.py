"""Import Analysis to a file: an analysis file's marks written over a track's stored analysis (core.library.jobs
.import_marks). A file the library does not hold is analyzed into it first (AnalysisWorkflow: its analysis id
kept with the marks, the marks written when that analysis ends stored, dropped when it fails); then, as for a library
track, the Rekordbox XML synced and the deck told (``sig_track_analysis_replaced``)."""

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
        self._waiting: dict[str, tuple[str, dict]] = {}     # an analysis id -> (its file, the marks to write)
        workflow.ended.connect(self._ended)

    def request(self, path: str, marks: dict) -> None:
        """``marks`` (import_marks') over the file ``path``'s analysis: a library track's at once, else once the file
        is analyzed into the library."""
        track = self._workflow.library_track(path)
        if track is not None and track.uid:
            self._write(track.uid, marks)
            return
        analysis_id = self._workflow.analyze(path)
        if analysis_id is None:      # not analyzed (the status bar says why)
            self._status(tr("Not imported: {file} was not analyzed.").format(file=os.path.basename(path)))
            return
        self._waiting[analysis_id] = (path, marks)

    def _ended(self, analysis_id: str, result, error: str) -> None:
        waiting = self._waiting.pop(str(analysis_id), None)
        if waiting is None:
            return
        path, marks = waiting
        uid = str(dict((result or {}).get("properties") or {}).get("uid") or "")
        if error or not uid:
            self._status(tr("Not imported: {file} could not be analyzed.").format(file=os.path.basename(path)))
            return
        self._write(uid, marks)

    def _write(self, uid: str, marks: dict) -> None:
        def written(analysis) -> None:
            self._bus.sig_rekordbox_sync_track_requested.emit(uid)
            self._bus.sig_track_analysis_replaced.emit(uid, analysis)

        self._library.write(jobs.import_marks, uid, marks,
                            bool(settings_store.current().libconfig.sync_stored_analysis), done=written,
                            failed=lambda exc: self._status(tr("The file could not be imported: {error}").format(
                                error=exc)))
