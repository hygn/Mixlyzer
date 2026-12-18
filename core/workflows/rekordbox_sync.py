from __future__ import annotations

import dataclasses
from pathlib import Path
from typing import Callable, Iterable

from PySide6 import QtCore

from core.library.records import TrackRow
from core.workers.rekordbox_sync import (
    RekordboxSyncRequest,
    RekordboxSyncResult,
    RekordboxSyncWorker,
)


PLAYLISTS_SYNC_DELAY_MS = 1000


def _same_settings(a: RekordboxSyncRequest, b: RekordboxSyncRequest) -> bool:
    """The same XML written the same way (whether it is rebuilt whole and its progress shown aside)."""
    return (dataclasses.replace(a, full_rebuild=False, show_progress=False)
            == dataclasses.replace(b, full_rebuild=False, show_progress=False))


def _playlist_parts(snapshot) -> tuple | None:
    if snapshot is None:
        return None
    return (snapshot.playlists, snapshot.folders, snapshot.entries)


class RekordboxXmlSync(QtCore.QObject):
    """Queue Rekordbox sync requests and own each worker thread."""

    started = QtCore.Signal(object)
    progress = QtCore.Signal(object, int, str)
    finished = QtCore.Signal(object, object)
    failed = QtCore.Signal(object, str)

    def __init__(self, *, cfg_getter: Callable[[], object], library, parent=None) -> None:
        """``library``: the library's owner (core.library.service), which the sync's thread asks for the library."""
        super().__init__(parent)
        self._cfg_getter = cfg_getter
        self._library = library
        self._queue: list[RekordboxSyncRequest] = []
        self._active_request: RekordboxSyncRequest | None = None
        self._thread: QtCore.QThread | None = None
        self._worker: RekordboxSyncWorker | None = None
        # the playlists written again once they rest after a change (a drag, a rename, tracks added or removed)
        self._playlists_seen = _playlist_parts(getattr(library, "snapshot", None))
        self._playlists_timer = QtCore.QTimer(self)
        self._playlists_timer.setSingleShot(True)
        self._playlists_timer.setInterval(PLAYLISTS_SYNC_DELAY_MS)
        self._playlists_timer.timeout.connect(self.sync_playlists_requested)
        updated = getattr(library, "updated", None)
        if updated is not None:
            updated.connect(self._on_library_updated)

    @QtCore.Slot(object)
    def _on_library_updated(self, snapshot) -> None:
        """The library's snapshot read again: the playlists written again when they differ (a job of no marked parts,
        an edit's save or an analysis stored, reads them again unchanged: compared by value, not identity)."""
        seen = _playlist_parts(snapshot)
        if self._playlists_seen is not None and seen is not None and seen != self._playlists_seen:
            self._playlists_timer.start()
        self._playlists_seen = seen

    @QtCore.Slot()
    def sync_playlists_requested(self) -> None:
        """The XML's playlists written again (a whole sync waiting writes them too)."""
        if any(r.mode in ("playlists", "library") for r in self._queue):
            return
        request = self._request_from_config(mode="playlists")
        if request is not None:
            self._enqueue(request)

    @QtCore.Slot(object)
    def sync_requested(self, payload: object) -> None:
        if isinstance(payload, dict):
            full_rebuild = bool(payload.get("full_rebuild", True))
            show_progress = bool(payload.get("show_progress", False))
        else:
            full_rebuild = bool(payload)
            show_progress = False
        request = self._request_from_config(
            mode="library",
            full_rebuild=full_rebuild,
            show_progress=show_progress,
        )
        if request is not None:
            self._enqueue(request)

    @QtCore.Slot(str)
    def sync_track_requested(self, uid: str) -> None:
        track_uid = str(uid or "").strip()
        if not track_uid:
            return
        request = self._request_from_config(mode="track", uid=track_uid)
        if request is not None:
            self._enqueue(request)

    def _request_from_config(
        self, *, mode: str, **kwargs
    ) -> RekordboxSyncRequest | None:
        cfg = self._cfg_getter()
        libcfg = getattr(cfg, "libconfig", None) if cfg is not None else None
        if libcfg is None or not bool(
            getattr(libcfg, "rekordbox_sync_enabled", False)
        ):
            return None
        xml_path_text = str(
            getattr(libcfg, "rekordbox_xml_path", "") or ""
        ).strip()
        if not xml_path_text:
            return None
        return RekordboxSyncRequest(
            library_dir=Path(str(libcfg.libpath)).expanduser(),
            xml_path=Path(xml_path_text).expanduser(),
            mode=mode,
            ramp_tolerance_ms=float(libcfg.rekordbox_ramp_tolerance_ms),
            comment_tieups=bool(getattr(libcfg, "rekordbox_comment_tieups", False)),
            tieup_language=str(getattr(libcfg, "export_tieup_language", "") or ""),
            tieup_parts=tuple(getattr(libcfg, "export_tieup_parts", ("role",))),
            **kwargs,
        )

    def _enqueue(self, request: RekordboxSyncRequest) -> None:
        """A request queued; a whole sync with a whole sync of the same settings waiting is that one (asked by a
        settings save and by Sync Now: one XML written, its progress shown when either asks)."""
        if request.mode == "library":
            for i, waiting in enumerate(self._queue):
                if waiting.mode == "library" and _same_settings(waiting, request):
                    self._queue[i] = dataclasses.replace(
                        waiting, full_rebuild=waiting.full_rebuild or request.full_rebuild,
                        show_progress=waiting.show_progress or request.show_progress)
                    return
        self._queue.append(request)
        if self._thread is None:
            self._start_next()

    def _start_next(self) -> None:
        if self._thread is not None or not self._queue:
            return
        request = self._queue.pop(0)
        thread = QtCore.QThread(self)
        worker = RekordboxSyncWorker(request, self._library)
        worker.moveToThread(thread)
        worker.progress.connect(self._relay_progress)
        worker.finished.connect(self._job_finished)
        worker.failed.connect(self._job_failed)
        worker.finished.connect(thread.quit)
        worker.failed.connect(thread.quit)
        worker.finished.connect(worker.deleteLater)
        worker.failed.connect(worker.deleteLater)
        thread.finished.connect(thread.deleteLater)
        thread.finished.connect(self._thread_finished)
        thread.started.connect(worker.run)
        self._active_request = request
        self._thread = thread
        self._worker = worker
        self.started.emit(request)
        thread.start()

    @QtCore.Slot(int, str)
    def _relay_progress(self, value: int, message: str) -> None:
        if self._active_request is not None:
            self.progress.emit(self._active_request, int(value), str(message))

    @QtCore.Slot(object)
    def _job_finished(self, result: RekordboxSyncResult) -> None:
        if self._active_request is not None:
            self.finished.emit(self._active_request, result)

    @QtCore.Slot(str)
    def _job_failed(self, message: str) -> None:
        if self._active_request is not None:
            self.failed.emit(self._active_request, str(message))

    @QtCore.Slot()
    def _thread_finished(self) -> None:
        self._thread = None
        self._worker = None
        self._active_request = None
        QtCore.QTimer.singleShot(0, self._start_next)

    @staticmethod
    def _coerce_rows(rows: object) -> list[TrackRow] | None:
        if rows is None:
            return []
        result: list[TrackRow] = []
        try:
            iterator: Iterable = iter(rows)
        except TypeError:
            return None
        for row in iterator:
            if isinstance(row, TrackRow):
                result.append(row)
            elif isinstance(row, dict):
                try:
                    result.append(TrackRow(**row))
                except Exception:
                    continue
        return result
